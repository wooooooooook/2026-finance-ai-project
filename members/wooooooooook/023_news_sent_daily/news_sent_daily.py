"""
news_sent_daily.py: 023 실험 — 022의 일별 버전. 일별 flowmom 31개 feature(baseline)에 종목별 뉴스 감성
feature 4개(감성 확률 3개의 종목×거래일 평균 + 기사 수)를 더했을 때 일별 Rank IC가 오르는지 확인한다.
타깃은 t일 종가 → 다음 거래일 종가 수익률이고, 뉴스는 t일보다 앞선 날짜의 기사만 쓴다.

실행 순서 (단계별 캐시, 끝난 단계는 건너뜀):
  panel  : 일별 baseline feature 패널 (015의 23개 + flowmom 8개)
  news   : 기사 ↔ 종목 연결 + 021 감성 확률을 종목×거래일로 집계
  cv     : walk-forward CV — baseline, 뉴스 모델, placebo N_PLACEBO개 (연도 × 모델 단위로 이어서 실행)
  report : 요약표·플롯
  bench  : 가장 큰 fold의 baseline 학습 1회 시간 측정 (직접 지정할 때만 실행, panel 필요)

2001-01 ~ 2021-12만 사용한다.

사용법 (프로젝트 루트에서):
    uv run python members/wooooooooook/023_news_sent_daily/news_sent_daily.py
    uv run python members/wooooooooook/023_news_sent_daily/news_sent_daily.py panel bench
    uv run python members/wooooooooook/023_news_sent_daily/news_sent_daily.py report
    옵션: --device cuda|cpu (기본 cuda)
"""

import os
import re
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
from matplotlib import font_manager
from tqdm import tqdm

# ===========================================================================
# 설정
# ===========================================================================

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parents[2]
RAW = PROJECT_ROOT / "raw"
NEWS_DIR = RAW / "news"
SENT_DIR = BASE_DIR.parent / "021_news_sentiment_dist" / "features" / "sent"   # 날짜별 [부정, 중립, 긍정] 확률

FEATURES_DIR = BASE_DIR / "features"
RESULTS_DIR = BASE_DIR / "results"
FOLDS_DIR = RESULTS_DIR / "folds"
IMAGES_DIR = BASE_DIR / "images"
PANEL_PATH = FEATURES_DIR / "panel.npz"
NEWS_PATH = FEATURES_DIR / "news_daily.csv.gz"
TOTALS_PATH = FEATURES_DIR / "news_day_totals.csv"

DATA_START, DATA_END = "2001-01-01", "2021-12-31"
CV_YEARS = list(range(2009, 2022))
EXCLUDED_CODES = {"004730", "217590"}
N_CORES = os.cpu_count() or 1
N_WORKERS = min(N_CORES, 32)

# --- 매칭 규칙 v2 (019·020·022와 동일) ---
MONTH_TOLERANCE = 1
MIN_NAME_LEN = 3
ALLOW_SHORT_NAMES = {"kt"}
MAX_CODES_PER_ARTICLE = 4
MARKET_REPORT_KEYWORDS = ("시황", "매매동향", "동시호가", "거래소공시", "시세표")
PARTICLES = ("에서", "에게", "으로", "까지", "부터", "보다", "처럼", "은", "는", "이", "가", "을", "를",
             "의", "에", "도", "와", "과", "로", "만", "께", "측", "발")
BROKERS = ["신한", "메리츠", "하나", "대신", "삼성", "한화", "현대", "교보", "동양", "대우", "lg", "sk", "굿모닝",
           "동부", "우리", "nh", "kb", "유진", "이트레이드", "키움", "한투", "미래에셋", "ibk", "하이", "부국",
           "신영", "cj", "한양", "동원", "서울", "bnk", "dgb", "푸르덴셜", "리딩", "유화", "한국"]
BROKER_TAIL = re.compile(
    r"\s*[-–—]\s*(?:" + "|".join(map(re.escape, BROKERS)) + r")(?:증권|투자증권|투자|금융투자|종금|리서치)?\s*$")
ASCII_CONT = re.compile(r"\s[a-z0-9]")

# --- feature (015의 일별 23개 + 017 flowmom 8개의 일별 버전) ---
TD_1M, TD_3M, TD_6M, TD_12M = 21, 63, 126, 252   # 거래일 근사
MACRO_COLS = ["base_rate", "fx_change", "term_spread", "cpi_yoy", "kospi_rv"]
FEATURES_023 = [
    "ret_1m", "ret_3m", "mom_12_2", "vol_12m",
    "log_mktcap", "log_price", "share_issuance_12m",
    "turnover_1m", "abnormal_turnover", "amihud_illiq",
    "individual_net_intensity", "individual_trade_intensity",
    "foreign_net_intensity", "foreign_trade_intensity",
    "foreign_own_ratio", "foreign_own_chg_1m", "foreign_own_chg_3m", "foreign_limit_exhaustion",
    *MACRO_COLS,
]
FLOW_MOM_COLS = [
    f"{tag}_{name}"
    for tag in ("individual", "foreign")
    for name in ("net_3m", "net_12m", "net_accel", "trade_abnormal")
]
BASE_FEATURES = FEATURES_023 + FLOW_MOM_COLS
NEWS_FEATURES = ["news_cnt", "news_p_neg", "news_p_neu", "news_p_pos"]

# --- 모델 (022와 동일) ---
N_TREES, DEPTH, LR, SEED = 500, 4, 0.05, 42
N_PLACEBO = 20
T_THRESHOLD = 2.0                # 채택 기준(결과 보기 전에 정함): 월평균 ΔIC의 t ≥ 2.0 이고 모든 placebo보다 큼
MODEL_NAMES = ["base", "news"] + [f"placebo_{s:02d}" for s in range(N_PLACEBO)]

INK, INK2, GRID = "#0b0b0b", "#52514e", "#e3e2de"
C_BASE, C_NEWS, C_PLACEBO = "#8a8985", "#2a78d6", "#c3c2b7"


def header(title: str) -> None:
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


def norm_text(s: str) -> str:
    return s.replace("&", "").replace("㈜", "").replace("(주)", "").lower()


# ===========================================================================
# 단계 1: 일별 baseline feature 패널
# ===========================================================================

def _load_tickers() -> list:
    cols = pd.read_csv(RAW / "returns" / "train_2001_2021__adjusted_monthly_return.csv", nrows=0).columns
    return sorted(str(c) for c in cols if c != "month" and str(c) not in EXCLUDED_CODES)


def _load_ticker_wide(folder: str, cols: list, tickers: list) -> dict:
    """raw/{folder}/{종목코드}.csv들을 {col: 날짜×종목}으로 읽는다. DATA_END 이후 행은 읽은 즉시 버린다."""
    def read(t: str):
        path = RAW / folder / f"{t}.csv"
        if not path.exists():
            return t, None
        d = pd.read_csv(path, usecols=["날짜", *cols], dtype={"날짜": str})
        d = d[d["날짜"] <= DATA_END].drop_duplicates("날짜").set_index("날짜")
        return t, d[cols].apply(pd.to_numeric, errors="coerce")

    with ThreadPoolExecutor(max_workers=N_WORKERS) as pool:
        loaded = dict(tqdm(pool.map(read, tickers), total=len(tickers), desc=f"load {folder}"))
    loaded = {t: d for t, d in loaded.items() if d is not None and len(d)}
    dates = sorted(set().union(*(d.index for d in loaded.values())))
    return {c: pd.DataFrame({t: d[c] for t, d in loaded.items()}).reindex(index=dates, columns=tickers)
            for c in cols}


def _pos(df: pd.DataFrame) -> pd.DataFrame:
    return df.where(df > 0)


def _ecos_series(name: str, dates: list) -> pd.Series:
    d = pd.read_csv(RAW / "daily_macro" / f"{name}.csv", dtype={"TIME": str})
    d.index = d["TIME"].str[:4] + "-" + d["TIME"].str[4:6] + "-" + d["TIME"].str[6:8]
    s = pd.to_numeric(d["DATA_VALUE"], errors="coerce")
    return s[~s.index.duplicated()].reindex(dates)


def _load_macro_daily(dates: list) -> pd.DataFrame:
    """환율·금리는 일별, cpi_yoy는 raw/macro의 그 달 값을 그 달 모든 거래일에 적용."""
    out = pd.DataFrame(index=pd.Index(dates, name="date"))
    out["base_rate"] = _ecos_series("base_rate", dates)
    out["fx_change"] = _ecos_series("fx_usd_krw", dates).pct_change(fill_method=None)
    out["term_spread"] = _ecos_series("treasury_10y", dates) - _ecos_series("treasury_3y", dates)
    monthly = pd.read_csv(RAW / "macro" / "train.csv", dtype={"ym": str}).set_index("ym")["cpi_yoy"]
    out["cpi_yoy"] = [monthly.get(d[:4] + d[5:7], np.nan) for d in dates]
    return out


def stage_panel(device: str) -> None:
    header("[panel] 일별 baseline feature 패널 (31개)")
    if PANEL_PATH.exists():
        print(f"이미 존재 -> {PANEL_PATH}")
        return
    tickers = _load_tickers()
    price = _load_ticker_wide("daily_price_adjusted", ["수정종가", "거래량"], tickers)
    adj_close, volume = price["수정종가"], price["거래량"]
    dates = list(adj_close.index)
    print(f"거래일 {dates[0]} ~ {dates[-1]} ({len(dates)}일), 종목 {len(tickers)}개")

    def align(wide: dict) -> dict:
        return {c: v.reindex(index=dates, columns=tickers) for c, v in wide.items()}

    raw_close = align(_load_ticker_wide("daily_price", ["종가"], tickers))["종가"]
    mc = align(_load_ticker_wide("daily_marketcap", ["시가총액", "상장주식수", "거래대금"], tickers))
    inv = align(_load_ticker_wide(
        "daily_investor_flow",
        ["개인_매수거래대금", "개인_매도거래대금", "외국인합계_매수거래대금", "외국인합계_매도거래대금"], tickers))
    fh = align(_load_ticker_wide("daily_foreign_holding", ["상장주식수", "보유수량", "한도소진률"], tickers))
    mcap, shares, value = mc["시가총액"], mc["상장주식수"], mc["거래대금"]

    f = {}
    # PREPROCESSING.md 9번: 거래정지 전후와 가격제한폭(±30%) 초과 수익률은 결측
    daily_ret = adj_close.pct_change(fill_method=None)
    halted = (volume == 0) | (volume.shift(1) == 0)
    daily_ret = daily_ret.where(~halted & (daily_ret.abs() <= 0.30))
    log_ret = np.log1p(daily_ret)
    f["ret_1m"] = np.exp(log_ret.rolling(TD_1M, min_periods=TD_1M).sum()) - 1
    f["ret_3m"] = np.exp(log_ret.rolling(TD_3M, min_periods=TD_3M).sum()) - 1
    f["mom_12_2"] = np.exp(log_ret.shift(TD_1M).rolling(TD_12M - TD_1M, min_periods=TD_12M - TD_1M).sum()) - 1
    f["vol_12m"] = daily_ret.rolling(TD_12M, min_periods=TD_3M).std()
    f["log_mktcap"] = np.log(_pos(mcap))
    f["log_price"] = np.log(_pos(raw_close))
    f["share_issuance_12m"] = np.log(_pos(shares) / _pos(shares.shift(TD_12M)))
    f["turnover_1m"] = value / _pos(mcap)
    f["abnormal_turnover"] = f["turnover_1m"] / _pos(
        f["turnover_1m"].shift(TD_1M).rolling(TD_12M, min_periods=TD_3M).mean())
    f["amihud_illiq"] = daily_ret.abs() / _pos(value / 1e8)

    for tag, col in (("individual", "개인"), ("foreign", "외국인합계")):
        buy, sell = inv[f"{col}_매수거래대금"], inv[f"{col}_매도거래대금"]
        f[f"{tag}_net_intensity"] = (buy - sell) / _pos(mcap)
        f[f"{tag}_trade_intensity"] = (buy + sell) / _pos(mcap)

    # PREPROCESSING.md 8번: 비정상 보유 비율은 결측
    own = fh["보유수량"] / _pos(fh["상장주식수"])
    own = own.where((own >= 0) & (own <= 2))
    f["foreign_own_ratio"] = own
    f["foreign_own_chg_1m"] = own - own.shift(TD_1M)
    f["foreign_own_chg_3m"] = own - own.shift(TD_3M)
    f["foreign_limit_exhaustion"] = fh["한도소진률"].where((fh["한도소진률"] >= 0) & (fh["한도소진률"] <= 200))

    # flowmom 8개: 022의 3·12개월 창을 63·252거래일로 바꿈. net_accel의 "당월"은 일별에서 당일
    for tag in ("individual", "foreign"):
        net, trade = f[f"{tag}_net_intensity"], f[f"{tag}_trade_intensity"]
        f[f"{tag}_net_3m"] = net.rolling(TD_3M, min_periods=TD_3M).sum()
        f[f"{tag}_net_12m"] = net.rolling(TD_12M, min_periods=TD_12M).sum()
        f[f"{tag}_net_accel"] = net - net.shift(1).rolling(TD_3M, min_periods=TD_3M).mean()
        f[f"{tag}_trade_abnormal"] = trade / _pos(trade.shift(1).rolling(TD_12M, min_periods=TD_6M).mean())

    macro = _load_macro_daily(dates)
    macro["kospi_rv"] = daily_ret.mean(axis=1).rolling(TD_1M, min_periods=TD_1M).std()

    # 데이터를 DATA_END에서 잘랐으므로 마지막 거래일의 타깃은 NaN이 되어 test 기간 값이 들어가지 않는다
    target = daily_ret.shift(-1).to_numpy().ravel()
    all_dates = np.repeat(np.asarray(dates), len(tickers))
    keep = (all_dates >= DATA_START) & mcap.notna().to_numpy().ravel() & np.isfinite(target)

    X = np.empty((int(keep.sum()), len(BASE_FEATURES)), dtype=np.float32)
    for j, name in enumerate(tqdm(BASE_FEATURES, desc="stack")):
        if name in MACRO_COLS:
            col = np.repeat(macro[name].to_numpy(dtype=float), len(tickers))
        else:
            col = f[name].to_numpy(dtype=float).ravel()
        X[:, j] = col[keep]
    X[~np.isfinite(X)] = np.nan

    FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    tmp = FEATURES_DIR / "panel.tmp.npz"
    np.savez(tmp, date=all_dates[keep], code=np.tile(np.asarray(tickers), len(dates))[keep],
             X=X, y=target[keep].astype(np.float32),
             calendar=np.asarray([d for d in dates if d >= DATA_START]),
             features=np.asarray(BASE_FEATURES))
    tmp.replace(PANEL_PATH)
    print(f"저장 완료 -> {PANEL_PATH}, 행수={len(X):,}")
    print(pd.Series(np.isfinite(X).mean(axis=0), index=BASE_FEATURES, name="coverage").to_string())


# ===========================================================================
# 단계 2: 기사 ↔ 종목 연결 + 감성 확률 종목×거래일 집계
# ===========================================================================

def build_alias() -> dict:
    """alias[정규화된 종목명][월] = 종목코드 (그 달 그 이름을 쓴 종목이 하나일 때만)."""
    names = pd.read_csv(RAW / "returns" / "train_2001_2021__company_name.csv", dtype=str, keep_default_na=False)
    names = names.set_index("month")
    names = names[(names.index >= DATA_START[:7]) & (names.index <= DATA_END[:7])]
    months = list(names.index)
    by_name: dict = defaultdict(lambda: defaultdict(set))
    for code in names.columns:
        if code in EXCLUDED_CODES:
            continue
        for i, nm in enumerate(names[code].tolist()):
            n = norm_text(nm.strip())
            if len(n) < MIN_NAME_LEN and n not in ALLOW_SHORT_NAMES:
                continue
            for j in range(i - MONTH_TOLERANCE, i + MONTH_TOLERANCE + 1):
                if 0 <= j < len(months):
                    by_name[n][months[j]].add(code)
    return {n: {m: next(iter(cs)) for m, cs in bm.items() if len(cs) == 1} for n, bm in by_name.items()}


def _trie_regex(node: dict) -> str:
    branches = [re.escape(ch) + _trie_regex(node[ch]) for ch in sorted(k for k in node if k != "")]
    if not branches:
        return ""
    body = branches[0] if len(branches) == 1 else "(?:" + "|".join(branches) + ")"
    return f"(?:{body})?" if "" in node else body


def build_pattern(names) -> str:
    trie: dict = {}
    for name in names:
        node = trie
        for ch in name:
            node = node.setdefault(ch, {})
        node[""] = {}
    suffix = r"(?=(?:" + "|".join(PARTICLES) + r")?(?![0-9A-Za-z가-힣]))"
    return r"(?<![0-9A-Za-z가-힣])" + _trie_regex(trie) + suffix


_PATTERN = None
_ALIAS: dict = {}


def _init_worker(pattern: str, alias: dict) -> None:
    global _PATTERN, _ALIAS
    _PATTERN = re.compile(pattern)
    _ALIAS = alias


def _find_names(text: str, month_alias: dict) -> set:
    found = set()
    for m in _PATTERN.finditer(text):
        name = m.group(0)
        if name not in month_alias:
            continue
        if name[-1].isascii() and ASCII_CONT.match(text, m.end()):
            continue
        found.add(name)
    return found


def day_of(path: Path) -> str:
    return path.name.removesuffix(".csv.gz").replace("bigkinds_", "")


def process_day(path_str: str):
    """하루치: 021과 같은 필터(→ 감성 확률 행 순서가 일치) → v2 연결 → 종목별 [기사 수, 확률 합 3개]."""
    path = Path(path_str)
    date = day_of(path)
    month = date[:7]
    d = pd.read_csv(path, usecols=["제목", "본문", "기관", "분석제외 여부"], dtype=str,
                    keep_default_na=False, encoding="utf-8-sig")
    d = d[(d["제목"].str.strip() != "") & (d["본문"].str.strip() != "")]
    d = d[d["분석제외 여부"].str.strip() == ""]
    d = d.drop_duplicates(["제목", "본문"])
    vc = d["제목"].value_counts()
    d = d[~d["제목"].isin(vc[(vc >= 10) & (vc >= 0.01 * len(d))].index)]
    with np.load(SENT_DIR / f"{date}.npz") as z:
        probs = z["probs"]
    if len(probs) != len(d):
        raise ValueError(f"{date}: 감성 확률 {len(probs)}행 ≠ 필터링 기사 {len(d)}건 (행 순서 대응이 깨짐)")

    month_alias = {n: bm[month] for n, bm in _ALIAS.items() if month in bm}
    acc: dict = defaultdict(lambda: np.zeros(4))      # code -> [기사 수, Σ부정, Σ중립, Σ긍정]
    for i, (title, org) in enumerate(zip(d["제목"].tolist(), d["기관"].tolist())):
        tn = norm_text(title)
        if any(k in tn for k in MARKET_REPORT_KEYWORDS):
            continue
        codes = {month_alias[n] for n in _find_names(BROKER_TAIL.sub("", tn), month_alias)}
        codes |= {month_alias[n] for n in (norm_text(t.strip()) for t in org.split(",")) if n in month_alias}
        if not codes or len(codes) >= MAX_CODES_PER_ARTICLE:
            continue
        for c in codes:
            row = acc[c]
            row[0] += 1
            row[1:] += probs[i]
    return date, len(d), dict(acc)


def stage_news(device: str) -> None:
    header("[news] 기사 ↔ 종목 연결(v2) + 감성 확률 종목×거래일 집계")
    if NEWS_PATH.exists() and TOTALS_PATH.exists():
        print(f"이미 존재 -> {NEWS_PATH}")
        return
    if not PANEL_PATH.exists():
        raise SystemExit("거래일 달력이 필요함 → panel 단계를 먼저 실행하세요.")
    with np.load(PANEL_PATH) as z:
        calendar = z["calendar"]

    # 기사 날짜 d는 "d보다 뒤인 첫 거래일"에 배정 (당일 기사는 다음 거래일부터 사용, 휴일 기사도 같은 규칙)
    files = sorted(p for p in NEWS_DIR.glob("bigkinds_*.csv.gz")
                   if DATA_START <= day_of(p) <= DATA_END and day_of(p) < calendar[-1])
    missing = [day_of(p) for p in files if not (SENT_DIR / f"{day_of(p)}.npz").exists()]
    if missing:
        raise SystemExit(f"021 감성 점수가 {len(missing)}일 부족함(첫 {missing[0]}, 끝 {missing[-1]}).")
    alias = build_alias()
    print(f"기사 파일 {len(files)}개, 종목명 {len(alias)}개")

    total: dict = defaultdict(int)
    acc: dict = defaultdict(lambda: np.zeros(4))
    with ProcessPoolExecutor(max_workers=N_WORKERS, initializer=_init_worker,
                             initargs=(build_pattern(alias), alias)) as pool:
        for news_date, n, day_acc in tqdm(pool.map(process_day, map(str, files), chunksize=8),
                                          total=len(files), desc="news files"):
            trade_date = str(calendar[np.searchsorted(calendar, news_date, side="right")])
            assert trade_date > news_date
            total[trade_date] += n
            for code, row in day_acc.items():
                acc[(trade_date, code)] += row

    FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    pd.Series(total, name="n_articles").rename_axis("date").sort_index().to_csv(TOTALS_PATH)
    out = pd.DataFrame(
        [(d, c, int(r[0]), *(r[1:] / r[0])) for (d, c), r in acc.items()],
        columns=["date", "code", "n", "news_p_neg", "news_p_neu", "news_p_pos"],
    ).sort_values(["date", "code"])
    out.to_csv(NEWS_PATH, index=False)
    print(f"저장 완료 -> {NEWS_PATH} (뉴스가 있는 종목×거래일 {len(out):,}행, 기사-종목 연결 {out['n'].sum():,}건)")


# ===========================================================================
# 단계 3: walk-forward CV
# ===========================================================================

def load_panel() -> tuple:
    with np.load(PANEL_PATH) as z:
        if list(z["features"]) != BASE_FEATURES:
            raise SystemExit("패널의 feature 목록이 코드와 다름 → panel.npz를 지우고 다시 만드세요.")
        df = pd.DataFrame({"date": z["date"], "code": z["code"], "target": z["y"]})
        X = z["X"]
    return df, X


def load_dataset() -> tuple:
    """패널 + 뉴스 feature(행 순서 유지). 기사가 없으면 news_cnt=0, 감성 확률은 NaN."""
    df, X = load_panel()
    df["target_rank"] = df.groupby("date")["target"].rank(pct=True) - 0.5
    news = pd.read_csv(NEWS_PATH, dtype={"date": str, "code": str})
    n_rows = len(df)
    df = df.merge(news, on=["date", "code"], how="left", validate="one_to_one")
    assert len(df) == n_rows
    totals = pd.read_csv(TOTALS_PATH, dtype={"date": str}).set_index("date")["n_articles"]
    df["has_news"] = df["n"].notna()
    ratio = df["n"].fillna(0) / df["date"].map(totals)
    df["news_cnt"] = np.log1p(ratio.fillna(0) * 1e4)
    pct = pd.Series(X[:, BASE_FEATURES.index("log_mktcap")]).groupby(df["date"]).rank(pct=True)
    size_t = pd.cut(pct, [0, 1 / 3, 2 / 3, 1.0], labels=[0, 1, 2], include_lowest=True)
    df["size_t"] = size_t.astype(float).fillna(1).astype(int)
    return df, X


def daily_ic(dates: np.ndarray, pred: np.ndarray, actual: np.ndarray) -> pd.Series:
    """날짜별 Spearman 상관(Rank IC). 종목이 10개 미만인 날은 제외."""
    tmp = pd.DataFrame({"date": dates, "pred": np.asarray(pred, dtype=float),
                        "actual": np.asarray(actual, dtype=float)}).dropna()
    g = tmp.groupby("date")
    tmp["p"] = g["pred"].rank()
    tmp["a"] = g["actual"].rank()
    tmp["p"] -= tmp.groupby("date")["p"].transform("mean")
    tmp["a"] -= tmp.groupby("date")["a"].transform("mean")
    tmp["pa"], tmp["pp"], tmp["aa"] = tmp["p"] * tmp["a"], tmp["p"] ** 2, tmp["a"] ** 2
    s = tmp.groupby("date")[["pa", "pp", "aa"]].sum()
    s = s[tmp.groupby("date").size() >= 10]
    return (s["pa"] / np.sqrt(s["pp"] * s["aa"])).replace([np.inf, -np.inf], np.nan).dropna()


def make_model(device: str) -> xgb.XGBRegressor:
    return xgb.XGBRegressor(n_estimators=N_TREES, max_depth=DEPTH, learning_rate=LR, tree_method="hist",
                            device=device, n_jobs=N_CORES, missing=np.nan, random_state=SEED)


def fit_predict(X_tr, y_tr, X_te, device: str) -> np.ndarray:
    model = make_model(device)
    model.fit(X_tr, y_tr)
    return np.asarray(model.predict(X_te), dtype=float)


def stage_bench(device: str) -> None:
    header(f"[bench] 가장 큰 fold({CV_YEARS[-1]})의 baseline 학습 1회 시간 (device={device})")
    df, X = load_panel()
    df["target_rank"] = df.groupby("date")["target"].rank(pct=True) - 0.5
    dates = df["date"].to_numpy().astype(str)
    tr = dates <= f"{CV_YEARS[-1] - 1}-12-31"
    te = np.char.startswith(dates, str(CV_YEARS[-1]))
    start = time.time()
    fit_predict(X[tr], df["target_rank"].to_numpy()[tr], X[te], device)
    sec = time.time() - start
    n_fit = len(CV_YEARS) * len(MODEL_NAMES)
    print(f"train {tr.sum():,}행, 학습+예측 {sec:.1f}초")
    print(f"전체 {n_fit}회가 모두 이 시간일 때(상한 추정): {sec * n_fit / 3600:.1f}시간 (IC 계산·뉴스 feature 4개 추가분 제외)")


def stage_cv(device: str) -> None:
    header(f"[cv] walk-forward CV (baseline, news, placebo {N_PLACEBO}개, device={device})")
    df, X_base = load_dataset()
    print(f"행수 {len(df):,}, 뉴스가 있는 종목×거래일 {df['has_news'].mean():.1%}")
    news = df[NEWS_FEATURES].to_numpy(dtype=np.float32)
    dates = df["date"].to_numpy().astype(str)
    actual = df["target"].to_numpy()
    y_rank = df["target_rank"].to_numpy()
    covered = df["has_news"].to_numpy()
    groups = list(df.groupby(["date", "size_t"]).indices.values())
    FOLDS_DIR.mkdir(parents=True, exist_ok=True)

    bar = tqdm(total=len(CV_YEARS) * len(MODEL_NAMES), desc="fits")
    for year in CV_YEARS:
        tr = np.flatnonzero(dates <= f"{year - 1}-12-31")
        te = np.flatnonzero(np.char.startswith(dates, str(year)))
        means = {}
        for name in MODEL_NAMES:
            out_path = FOLDS_DIR / f"{year}__{name}.csv"
            if out_path.exists():
                means[name] = pd.read_csv(out_path)["ic"].mean()
                bar.update()
                continue
            if name == "base":
                X_tr, X_te = X_base[tr], X_base[te]
            else:
                block = news
                if name.startswith("placebo"):
                    # 같은 날짜·같은 시총 3분위 안에서 뉴스 4개 열을 묶음째 종목 사이에 섞음(분포·결측 패턴 유지)
                    rng = np.random.default_rng(SEED + 10_000 * int(name[-2:]) + year)
                    perm = np.arange(len(df))
                    for g in groups:
                        perm[g] = rng.permutation(g)
                    block = news[perm]
                X_tr, X_te = np.hstack([X_base[tr], block[tr]]), np.hstack([X_base[te], block[te]])
            pred = fit_predict(X_tr, y_rank[tr], X_te, device)
            ic = daily_ic(dates[te], pred, actual[te])
            cov = covered[te]
            ic_cov = daily_ic(dates[te][cov], pred[cov], actual[te][cov])
            res = pd.DataFrame({"model": name, "date": ic.index, "ic": ic.to_numpy(),
                                "ic_cov": ic_cov.reindex(ic.index).to_numpy()})
            tmp = out_path.with_suffix(".tmp")
            res.to_csv(tmp, index=False)
            tmp.replace(out_path)
            means[name] = ic.mean()
            bar.update()
        pl = [v for k, v in means.items() if k.startswith("placebo")]
        tqdm.write(f"  {year}: base={means['base']:.4f} news={means['news']:.4f} "
                   f"placebo 평균={np.mean(pl):.4f} (범위 {min(pl):.4f}~{max(pl):.4f})")
    bar.close()

    cv = pd.concat([pd.read_csv(FOLDS_DIR / f"{y}__{m}.csv", dtype={"date": str})
                    for y in CV_YEARS for m in MODEL_NAMES], ignore_index=True)
    cv.to_csv(RESULTS_DIR / "cv_daily.csv", index=False)
    print(f"저장 완료 -> {RESULTS_DIR}/cv_daily.csv")


# ===========================================================================
# 단계 4: 요약 + 플롯
# ===========================================================================

def _setup_korean_font() -> str | None:
    for path in font_manager.findSystemFonts():
        if any(k in path.lower() for k in ("nanum", "cjk", "malgun")):
            font_manager.fontManager.addfont(path)
    installed = {f.name for f in font_manager.fontManager.ttflist}
    name = next((c for c in ("NanumGothic", "Noto Sans CJK KR", "Malgun Gothic", "AppleGothic") if c in installed), None)
    if name:
        plt.rcParams["font.family"] = name
    plt.rcParams["axes.unicode_minus"] = False
    return name


def _style(ax) -> None:
    ax.set_facecolor("white")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color(GRID)
    ax.spines["bottom"].set_color(INK2)
    ax.tick_params(colors=INK2)


def _paired(a: pd.Series, b: pd.Series):
    """(b - a)의 평균, t, 플러스 비율. 판정에는 일별 IC를 월평균한 값을 넣는다."""
    d = (b - a).dropna()
    return d.mean(), d.mean() / (d.std() / np.sqrt(len(d))), (d > 0).mean()


def stage_report(device: str) -> None:
    header("[report] baseline vs news vs placebo")
    cv = pd.read_csv(RESULTS_DIR / "cv_daily.csv", dtype={"date": str})
    day = cv.pivot_table(index="date", columns="model", values="ic")
    day_cov = cv.pivot_table(index="date", columns="model", values="ic_cov")
    # 일별 IC는 날짜끼리 상관이 있을 수 있어, 월평균을 낸 뒤 월 단위로 비교한다
    ic = day.groupby(day.index.str[:7]).mean()
    icc = day_cov.groupby(day_cov.index.str[:7]).mean()
    placebos = [c for c in ic.columns if c.startswith("placebo")]
    yearly = ic.groupby(ic.index.str[:4]).mean()

    delta, t, months_up = _paired(ic["base"], ic["news"])
    pl_delta = (ic[placebos].mean() - ic["base"].mean()).to_numpy()
    n_ge = int((pl_delta >= delta).sum())
    nd, nt, _ = _paired(ic[placebos].mean(axis=1), ic["news"])
    cd, ct, _ = _paired(icc["base"], icc["news"])
    ydiff = yearly["news"] - yearly["base"]
    best_year = ydiff.idxmax()
    d_wo_best = (ic["news"] - ic["base"])[~ic.index.str.startswith(best_year)].mean()
    passed = bool(t >= T_THRESHOLD and n_ge == 0)

    summary = {
        "n_days": len(day), "n_months": len(ic),
        "base_ic_daily_mean": day["base"].mean(), "news_ic_daily_mean": day["news"].mean(),
        "delta_daily_mean": (day["news"] - day["base"]).mean(),
        "base_ic": ic["base"].mean(), "news_ic": ic["news"].mean(), "delta": delta, "delta_t": t,
        "months_up": months_up, "years_up": (ydiff > 0).mean(),
        "delta_excl_best_year": d_wo_best, "best_year": int(best_year),
        "n_placebo": len(placebos), "placebo_delta_mean": pl_delta.mean(), "placebo_delta_std": pl_delta.std(ddof=1),
        "placebo_delta_min": pl_delta.min(), "placebo_delta_max": pl_delta.max(),
        "n_placebo_ge_news": n_ge, "empirical_p": (1 + n_ge) / (1 + len(placebos)),
        "news_minus_placebo_mean": nd, "news_minus_placebo_t": nt,
        "covered_base_ic": icc["base"].mean(), "covered_news_ic": icc["news"].mean(),
        "covered_delta": cd, "covered_delta_t": ct, "pass_rule": passed,
    }
    pd.Series(summary, name="value").rename_axis("metric").to_csv(RESULTS_DIR / "summary.csv")
    pd.DataFrame({"base": yearly["base"], "news": yearly["news"], "delta": ydiff,
                  "placebo_mean": yearly[placebos].mean(axis=1)}).rename_axis("year").to_csv(RESULTS_DIR / "yearly.csv")
    ic.rename_axis("month").to_csv(RESULTS_DIR / "cv_monthly.csv")
    for k, v in summary.items():
        print(f"  {k:26s} {v:.5f}" if isinstance(v, float) else f"  {k:26s} {v}")
    print(f"\n채택 기준(월평균 ΔIC의 t ≥ {T_THRESHOLD} 이고 모든 placebo보다 큼): {'통과' if passed else '미통과'}")

    ko = _setup_korean_font()
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    news_label = "baseline + 뉴스 감성 4개" if ko else "baseline + news sentiment (4)"
    x = pd.to_datetime(ic.index, format="%Y-%m")
    d = ic["news"] - ic["base"]

    # 플롯 1: 일별 IC의 월평균과 그 차이
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 8.5), sharex=True, gridspec_kw={"height_ratios": [1.5, 1]})
    fig.patch.set_facecolor("white")
    for col, color, label in (("base", C_BASE, "baseline"), ("news", C_NEWS, news_label)):
        ax1.plot(x, ic[col], color=color, lw=0.8, alpha=0.5)
        ax1.plot(x, ic[col].rolling(12, min_periods=12).mean(), color=color, lw=2.2, label=label)
    ax1.axhline(0, color=INK2, lw=1)
    ax1.set_ylabel("일별 Rank IC의 월평균" if ko else "Monthly mean of daily Rank IC", color=INK2)
    ax1.set_title("일별 Rank IC (가는 선: 월평균, 굵은 선: 12개월 평균)" if ko
                  else "Daily Rank IC (thin: monthly mean, thick: 12-month mean)", loc="left", fontsize=13, color=INK)
    ax1.legend(frameon=False, fontsize=10, loc="upper right")
    _style(ax1)
    ax2.bar(x, d.to_numpy(), width=25, color=C_NEWS, label="월평균 차이" if ko else "monthly mean difference")
    ax2.plot(x, d.rolling(12, min_periods=12).mean(), color=INK, lw=2, label="12개월 평균" if ko else "12-month mean")
    ax2.axhline(0, color=INK2, lw=1)
    ax2.set_ylabel("차이 (뉴스 - baseline)" if ko else "news - baseline", color=INK2)
    ax2.set_title(f"월평균 차이: 평균 {delta:+.5f}, t = {t:.2f}, 플러스 {int((d > 0).sum())}/{len(d)}개월" if ko
                  else f"Difference: mean {delta:+.5f}, t = {t:.2f}, {int((d > 0).sum())}/{len(d)} positive",
                  loc="left", fontsize=12, color=INK)
    ax2.legend(frameon=False, fontsize=9, loc="upper right")
    _style(ax2)
    fig.tight_layout()
    fig.savefig(IMAGES_DIR / "cv_monthly.png", dpi=180)
    plt.close(fig)

    # 플롯 2: 연도별 IC와 연도별 차이
    years = [int(y) for y in yearly.index]
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10.5, 7.4), sharex=True, gridspec_kw={"height_ratios": [2, 1.1]})
    fig.patch.set_facecolor("white")
    ax1.plot(years, yearly["base"], color=C_BASE, lw=2, marker="o", ms=5, label="baseline")
    ax1.plot(years, yearly["news"], color=C_NEWS, lw=2, marker="o", ms=5, label=news_label)
    ax1.axhline(0, color=INK2, lw=1)
    ax1.set_ylabel("연도별 평균 Rank IC" if ko else "Yearly mean Rank IC", color=INK2)
    ax1.set_title("연도별 일별 Rank IC (walk-forward CV 2009-2021)" if ko else "Yearly daily Rank IC (walk-forward CV)",
                  loc="left", fontsize=13, color=INK)
    ax1.legend(frameon=False, fontsize=9, loc="upper right")
    _style(ax1)
    ax2.bar(years, ydiff, 0.6, color=C_NEWS)
    for yx, v in zip(years, ydiff):
        ax2.text(yx, v, f"{v:+.4f}", ha="center", va="bottom" if v >= 0 else "top", fontsize=8, color=INK)
    ax2.axhline(0, color=INK2, lw=1)
    ax2.set_xticks(years)
    ax2.set_ylabel("차이 (뉴스 - baseline)" if ko else "news - baseline", color=INK2)
    ax2.margins(y=0.25)
    _style(ax2)
    fig.tight_layout()
    fig.savefig(IMAGES_DIR / "cv_yearly.png", dpi=200)
    plt.close(fig)

    # 플롯 3: placebo 분포와 뉴스 모델의 위치
    fig, ax = plt.subplots(figsize=(10, 4.2))
    fig.patch.set_facecolor("white")
    jitter = np.random.default_rng(0).uniform(-0.12, 0.12, len(pl_delta))
    ax.scatter(pl_delta, jitter, s=60, color=C_PLACEBO, edgecolor=INK2, label=f"placebo {len(pl_delta)}")
    ax.scatter([delta], [0], s=170, marker="D", color=C_NEWS, zorder=5, label="뉴스 모델" if ko else "news model")
    ax.axvline(0, color=INK2, lw=1)
    ax.set_yticks([])
    ax.set_ylim(-0.5, 0.5)
    ax.set_xlabel(f"baseline 대비 ΔRank IC (CV {len(ic)}개월 평균)" if ko
                  else f"ΔRank IC vs baseline ({len(ic)}-month mean)", color=INK2)
    ax.set_title(f"뉴스 모델 vs placebo: 뉴스 이상인 placebo {n_ge}/{len(pl_delta)}개" if ko
                 else f"News vs placebo: {n_ge}/{len(pl_delta)} placebos at or above news",
                 loc="left", fontsize=13, color=INK)
    ax.legend(frameon=False, fontsize=10, loc="upper left")
    _style(ax)
    fig.tight_layout()
    fig.savefig(IMAGES_DIR / "placebo_dist.png", dpi=200)
    plt.close(fig)
    print(f"\n저장 완료 -> {RESULTS_DIR}/, {IMAGES_DIR}/")


# ===========================================================================
# main
# ===========================================================================

STEPS = {"panel": stage_panel, "news": stage_news, "cv": stage_cv, "report": stage_report}


def main() -> None:
    args = sys.argv[1:]
    device = "cuda"
    if "--device" in args:
        i = args.index("--device")
        device = args[i + 1]
        args = args[:i] + args[i + 2:]
    steps = {**STEPS, "bench": stage_bench}
    unknown = [a for a in args if a not in steps]
    if unknown:
        raise SystemExit(f"알 수 없는 인자: {unknown} (가능: {list(steps)}, --device cuda|cpu)")
    for name in args or list(STEPS):
        steps[name](device)


if __name__ == "__main__":
    main()
