"""
news_kfdeberta_mlp_5d.py: 030 실험 — 029에서 인코더만 SKT KoBERT를 KF-DeBERTa(kakaobank/kf-deberta-base)로 바꾼 실험.
최근 5거래일 기사의 KF-DeBERTa 임베딩 평균(인코더는 고정)을 작은 MLP에 넣어 다음 거래일 수익률 순위 점수 1개를
만들고, 일별 flowmom 31개 feature(baseline)에 이 점수와 기사 수를 더했을 때 일별 Rank IC가 오르는지 확인한다.
타깃은 t일 종가 → 다음 거래일 종가 수익률이고, 뉴스는 t일보다 앞선 날짜의 기사만 쓴다.
y년의 MLP 점수는 y−1년까지 학습한 MLP로만 만든다(XGBoost 학습 구간의 점수도 모두 out-of-sample).

실행 순서 (단계별 캐시, 끝난 단계는 건너뜀):
  panel  : 일별 baseline feature 패널 (015의 23개 + flowmom 8개)
  links  : 기사 ↔ 종목 연결(v2)
  embed  : 연결된 모든 기사를 KF-DeBERTa에 통과시키고 (기사 날짜, 종목)별 768차원 평균을 저장 (중단 후 이어서 실행)
  news   : 종목×거래일(최근 5거래일 누적) 평균 임베딩
  mlp    : 2002~2021 각 연도의 점수를 직전 연도까지 학습한 MLP로 예측 (연도 단위로 이어서 실행)
  cv     : walk-forward CV — baseline, 뉴스 모델, placebo N_PLACEBO개 (연도 × 모델 단위로 이어서 실행)
  report : 요약표·플롯
  bench  : 가장 큰 fold의 baseline 학습 1회 시간 측정 (직접 지정할 때만 실행, panel 필요)

2001-01 ~ 2021-12만 사용한다.

사용법 (프로젝트 루트에서):
    uv run python members/wooooooooook/030_news_kfdeberta_mlp_5d/news_kfdeberta_mlp_5d.py
    uv run python members/wooooooooook/030_news_kfdeberta_mlp_5d/news_kfdeberta_mlp_5d.py panel links check
    uv run python members/wooooooooook/030_news_kfdeberta_mlp_5d/news_kfdeberta_mlp_5d.py report
    옵션: --device cuda|cpu (기본 cuda)
    check: 직접 지정할 때만 실행. 모델을 받아 기사 일부를 임베딩해 동작과 속도를 확인한다(links 필요)
"""

import os
import re
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")      # DataLoader 워커에서 토큰화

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

FEATURES_DIR = BASE_DIR / "features"
RESULTS_DIR = BASE_DIR / "results"
FOLDS_DIR = RESULTS_DIR / "folds"
IMAGES_DIR = BASE_DIR / "images"
PANEL_PATH = FEATURES_DIR / "panel.npz"
INDEX_PATH = FEATURES_DIR / "news_5d_index.csv.gz"   # (거래일, 종목, 기사 수) — EMB_5D_PATH와 행 순서가 같음
EMB_5D_PATH = FEATURES_DIR / "news_5d_emb.npy"       # float16, (행, 768)
SCORE_PATH = FEATURES_DIR / "mlp_score.csv.gz"
MLP_DIR = FEATURES_DIR / "mlp_pred"                  # 연도별 MLP 예측 캐시
TOTALS_PATH = FEATURES_DIR / "news_5d_totals.csv"
NEWS_WINDOW = 5                  # 거래일 t의 뉴스 feature에 넣는 거래일 수(t 포함, 직전 4거래일까지)
LINKS_PATH = FEATURES_DIR / "links.csv.gz"          # (기사 날짜, 필터링 후 행 번호, 종목)
DAYS_PATH = FEATURES_DIR / "news_days.csv"          # 날짜별 필터링 후 전체 기사 수
EMB_DIR = FEATURES_DIR / "emb_day"                  # 기사 날짜별 (종목, 기사 수, 768차원 평균)

# --- 임베딩 ---
ENCODER_NAME = "kakaobank/kf-deberta-base"
MAX_LEN = 256
BODY_CHARS = 200
EMB_BATCH = 128
TOKENIZER_EXAMPLE = "삼성전자, 3분기 영업이익 10조원 돌파"    # 시작할 때 토큰화 결과를 출력해 확인

# --- MLP (결과를 보기 전에 고정, 튜닝하지 않음) ---
MLP_YEARS = list(range(2002, 2022))     # 2001년은 앞선 학습 데이터가 없어 점수가 없음
MLP_HIDDEN = 32
MLP_INPUT_DROPOUT, MLP_DROPOUT = 0.2, 0.5
MLP_LR, MLP_WEIGHT_DECAY = 1e-3, 1e-2
MLP_BATCH, MLP_EPOCHS = 2048, 5
MLP_SEEDS = (0, 1, 2, 3, 4)             # 예측은 평균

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
NEWS_FEATURES = ["news_cnt", "news_mlp"]

# --- 모델 (022와 동일) ---
N_TREES, DEPTH, LR, SEED = 500, 4, 0.05, 42
N_PLACEBO = 20
T_THRESHOLD = 2.0                # 채택 기준(결과 보기 전에 정함): 월평균 ΔIC의 t ≥ 2.0 이고 모든 placebo보다 큼
MODEL_NAMES = ["base", "news"] + [f"placebo_{s:02d}" for s in range(N_PLACEBO)]

INK, INK2, GRID = "#0b0b0b", "#52514e", "#e3e2de"
C_BASE, C_NEWS = "#8a8985", "#2a78d6"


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
# 단계 2: 기사 ↔ 종목 연결 → KF-DeBERTa 임베딩 → 종목×거래일 집계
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


def filtered_day(path: Path) -> pd.DataFrame:
    """PREPROCESSING.md 1~4·6번 필터. links와 embed가 같은 함수를 써서 행 번호가 일치한다."""
    d = pd.read_csv(path, usecols=["제목", "본문", "기관", "분석제외 여부"], dtype=str,
                    keep_default_na=False, encoding="utf-8-sig")
    d = d[(d["제목"].str.strip() != "") & (d["본문"].str.strip() != "")]
    d = d[d["분석제외 여부"].str.strip() == ""]
    d = d.drop_duplicates(["제목", "본문"])
    vc = d["제목"].value_counts()
    return d[~d["제목"].isin(vc[(vc >= 10) & (vc >= 0.01 * len(d))].index)]


def model_texts(d: pd.DataFrame, rows) -> list:
    """모델 입력 "제목. 본문 앞 200자"(021과 같은 구성)."""
    s = d.iloc[rows]
    text = s["제목"].str.strip() + ". " + s["본문"].str.slice(0, BODY_CHARS).str.replace(r"\s+", " ", regex=True)
    return text.tolist()


def process_day(path_str: str):
    """하루치: 필터 → v2 연결 → (날짜, 필터링 후 기사 수, [(행 번호, 종목)])."""
    path = Path(path_str)
    date = day_of(path)
    month = date[:7]
    d = filtered_day(path)

    month_alias = {n: bm[month] for n, bm in _ALIAS.items() if month in bm}
    links = []
    for i, (title, org) in enumerate(zip(d["제목"].tolist(), d["기관"].tolist())):
        tn = norm_text(title)
        if any(k in tn for k in MARKET_REPORT_KEYWORDS):
            continue
        codes = {month_alias[n] for n in _find_names(BROKER_TAIL.sub("", tn), month_alias)}
        codes |= {month_alias[n] for n in (norm_text(t.strip()) for t in org.split(",")) if n in month_alias}
        if not codes or len(codes) >= MAX_CODES_PER_ARTICLE:
            continue
        links.extend((i, c) for c in sorted(codes))
    return date, len(d), links


def load_calendar() -> np.ndarray:
    if not PANEL_PATH.exists():
        raise SystemExit("거래일 달력이 필요함 → panel 단계를 먼저 실행하세요.")
    with np.load(PANEL_PATH) as z:
        return z["calendar"]


def news_path(date: str) -> Path:
    return NEWS_DIR / f"bigkinds_{date}.csv.gz"


def stage_links(device: str) -> None:
    header("[links] 기사 ↔ 종목 연결(v2)")
    if LINKS_PATH.exists() and DAYS_PATH.exists():
        print(f"이미 존재 -> {LINKS_PATH}")
        return
    calendar = load_calendar()
    files = sorted(p for p in NEWS_DIR.glob("bigkinds_*.csv.gz")
                   if DATA_START <= day_of(p) <= DATA_END and day_of(p) < calendar[-1])
    alias = build_alias()
    print(f"기사 파일 {len(files)}개, 종목명 {len(alias)}개")

    days, links = [], []
    with ProcessPoolExecutor(max_workers=N_WORKERS, initializer=_init_worker,
                             initargs=(build_pattern(alias), alias)) as pool:
        for date, n, day_links in tqdm(pool.map(process_day, map(str, files), chunksize=8),
                                       total=len(files), desc="news files"):
            days.append((date, n))
            links.extend((date, row, code) for row, code in day_links)

    FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(days, columns=["date", "n_articles"]).to_csv(DAYS_PATH, index=False)
    out = pd.DataFrame(links, columns=["date", "row", "code"])
    out.to_csv(LINKS_PATH, index=False)
    print(f"저장 완료 -> {LINKS_PATH} (기사-종목 연결 {len(out):,}건, "
          f"고유 기사 {len(out.drop_duplicates(['date', 'row'])):,}건)")


def load_unique_articles() -> dict:
    """{날짜: 임베딩할 행 번호(오름차순, 중복 없음)}."""
    if not LINKS_PATH.exists():
        raise SystemExit("links 단계를 먼저 실행하세요.")
    links = pd.read_csv(LINKS_PATH, usecols=["date", "row"], dtype={"date": str})
    links = links.drop_duplicates().sort_values(["date", "row"])
    return {d: g["row"].to_numpy() for d, g in links.groupby("date")}


# ===========================================================================
# KF-DeBERTa 임베딩 (인코더는 학습하지 않음)
# ===========================================================================

def token_ids(tokenizer, texts: list) -> list:
    """[CLS] 토큰들 [SEP]의 id. MAX_LEN을 넘으면 자른다(패딩은 encode에서)."""
    return tokenizer(texts, truncation=True, max_length=MAX_LEN)["input_ids"]


def load_encoder(device: str) -> tuple:
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(ENCODER_NAME)
    ids = token_ids(tokenizer, [TOKENIZER_EXAMPLE])[0]
    print(f"토크나이저 확인: {TOKENIZER_EXAMPLE!r} -> {tokenizer.convert_ids_to_tokens(ids)}")
    if tokenizer.pad_token_id is None or ids[0] != tokenizer.cls_token_id or ids[-1] != tokenizer.sep_token_id \
            or tokenizer.unk_token_id in ids:
        raise SystemExit("토크나이저 결과가 예상과 다름([CLS]/[SEP]/[PAD] 또는 UNK) → 위 출력을 확인하세요.")
    model, info = AutoModel.from_pretrained(ENCODER_NAME, output_loading_info=True)
    # 본체 가중치가 일부라도 빠지면 무작위 값으로 채워지므로 중단한다
    if info["missing_keys"]:
        raise SystemExit(f"불러오지 못한 가중치 {len(info['missing_keys'])}개: {sorted(info['missing_keys'])[:5]}")
    model = model.float().eval().to(device)
    return tokenizer, model


def encode(model, device: str, ids: list, pad_id: int) -> np.ndarray:
    """기사별 임베딩 = 마지막 층 토큰 벡터의 평균(패딩 제외). 길이순으로 묶고 원래 순서로 되돌린다."""
    import torch

    out = np.empty((len(ids), model.config.hidden_size), dtype=np.float32)
    by_len = np.argsort([len(x) for x in ids], kind="stable")
    for s in range(0, len(ids), EMB_BATCH):
        idx = by_len[s:s + EMB_BATCH]
        width = max(len(ids[i]) for i in idx)
        input_ids = np.full((len(idx), width), pad_id, dtype=np.int64)
        mask = np.zeros((len(idx), width), dtype=np.int64)
        for r, i in enumerate(idx):
            input_ids[r, :len(ids[i])] = ids[i]
            mask[r, :len(ids[i])] = 1
        mask_t = torch.from_numpy(mask).to(device)
        with torch.inference_mode():
            with torch.autocast(device_type=device, dtype=torch.float16, enabled=device == "cuda"):
                hidden = model(input_ids=torch.from_numpy(input_ids).to(device),
                               attention_mask=mask_t).last_hidden_state
            weight = mask_t.unsqueeze(-1).float()
            pooled = (hidden.float() * weight).sum(1) / weight.sum(1)
        out[idx] = pooled.cpu().numpy()
    if not np.isfinite(out).all():
        raise SystemExit("임베딩에 NaN/inf가 있음 → float16 추론 문제일 수 있음. 저장하지 않고 중단합니다.")
    return out


class DayArticles:
    """DataLoader용: 하루치 연결 기사를 읽어 토큰 id까지 워커에서 만든다."""

    def __init__(self, items: list, tokenizer):
        self.items, self.tokenizer = items, tokenizer      # items = [(날짜, 행 번호 배열)]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        date, rows = self.items[i]
        texts = model_texts(filtered_day(news_path(date)), rows)
        return date, rows, token_ids(self.tokenizer, texts)


def iter_days(items: list, tokenizer):
    from torch.utils.data import DataLoader

    return DataLoader(DayArticles(items, tokenizer), batch_size=None, num_workers=min(N_WORKERS, 8),
                      prefetch_factor=2, collate_fn=lambda x: x)


def stage_check(device: str) -> None:
    header("[check] KF-DeBERTa 로딩·임베딩 동작과 속도 확인 (저장하지 않음)")
    articles = load_unique_articles()
    days = sorted(articles)
    picked = [days[i] for i in np.linspace(0, len(days) - 1, 20).astype(int)]
    tokenizer, model = load_encoder(device)
    start, n = time.time(), 0
    for _, _, ids in iter_days([(d, articles[d]) for d in picked], tokenizer):
        emb = encode(model, device, ids, tokenizer.pad_token_id)
        n += len(emb)
    sec = time.time() - start
    total = sum(len(r) for r in articles.values())
    print(f"{n:,}건 {sec:.1f}초 (차원 {emb.shape[1]}) → 전체 {total:,}건 약 {sec * total / n / 3600:.1f}시간 추정")


def stage_embed(device: str) -> None:
    header("[embed] 연결 기사 KF-DeBERTa 임베딩 → (기사 날짜, 종목)별 평균 저장")
    articles = load_unique_articles()
    links = pd.read_csv(LINKS_PATH, dtype={"date": str, "code": str})
    by_day = {d: g for d, g in links.groupby("date")}
    EMB_DIR.mkdir(parents=True, exist_ok=True)
    todo = [(d, rows) for d, rows in sorted(articles.items()) if not (EMB_DIR / f"{d}.npz").exists()]
    print(f"대상 {len(articles)}일, 계산 필요 {len(todo)}일 ({sum(len(r) for _, r in todo):,}건)")
    if not todo:
        return

    tokenizer, model = load_encoder(device)
    for date, rows, ids in tqdm(iter_days(todo, tokenizer), total=len(todo), desc="days"):
        emb = encode(model, device, ids, tokenizer.pad_token_id)
        g = by_day[date]
        pos = np.searchsorted(rows, g["row"].to_numpy())
        group, codes = pd.factorize(g["code"], sort=True)
        total = np.zeros((len(codes), emb.shape[1]), dtype=np.float32)
        np.add.at(total, group, emb[pos])
        n = np.bincount(group, minlength=len(codes))
        tmp = EMB_DIR / f"{date}.tmp.npz"      # 임시 파일에 쓴 뒤 이름을 바꿔, 중단돼도 깨진 캐시가 남지 않게 함
        np.savez(tmp, codes=np.asarray(codes, dtype=str), n=n, mean=(total / n[:, None]).astype(np.float16))
        tmp.replace(EMB_DIR / f"{date}.npz")
    if device == "cuda":
        import torch

        del model
        torch.cuda.empty_cache()


def stage_news(device: str) -> None:
    header(f"[news] 종목×거래일(최근 {NEWS_WINDOW}거래일 누적) 평균 임베딩")
    if INDEX_PATH.exists() and EMB_5D_PATH.exists() and TOTALS_PATH.exists():
        print(f"이미 존재 -> {EMB_5D_PATH}")
        return
    calendar = load_calendar()
    linked_days = set(pd.read_csv(LINKS_PATH, usecols=["date"], dtype={"date": str})["date"])
    days = pd.read_csv(DAYS_PATH, dtype={"date": str})

    # 기사 날짜 d는 "d보다 뒤인 첫 거래일"에 배정 (당일 기사는 다음 거래일부터 사용, 휴일 기사도 같은 규칙)
    assigned: dict = defaultdict(dict)       # 배정 거래일 번호 -> {종목: [기사 수, 임베딩 합]}
    assigned_total: dict = defaultdict(int)  # 배정 거래일 번호 -> 전체 기사 수
    files_by_first: dict = defaultdict(list)
    for news_date, n in zip(days["date"], days["n_articles"]):
        first = int(np.searchsorted(calendar, news_date, side="right"))
        assert str(calendar[first]) > news_date
        assigned_total[first] += int(n)
        if news_date in linked_days:
            files_by_first[first].append(news_date)

    index, vectors, totals = [], [], {}
    for t in tqdm(range(len(calendar)), desc="trading days"):
        for news_date in files_by_first.get(t, []):
            path = EMB_DIR / f"{news_date}.npz"
            if not path.exists():
                raise SystemExit(f"{news_date}의 임베딩이 없음 → embed 단계를 먼저 끝내세요.")
            with np.load(path) as z:
                for code, n, mean in zip(z["codes"], z["n"], z["mean"].astype(np.float32)):
                    row = assigned[t].setdefault(str(code), [0, 0.0])
                    row[0] += int(n)
                    row[1] = row[1] + mean * n
        window = range(max(0, t - NEWS_WINDOW + 1), t + 1)
        total = sum(assigned_total.get(i, 0) for i in window)
        if total:
            totals[str(calendar[t])] = total
        acc: dict = {}
        for i in window:
            for code, (n, vec) in assigned.get(i, {}).items():
                row = acc.setdefault(code, [0, 0.0])
                row[0] += n
                row[1] = row[1] + vec         # 합을 쌓은 뒤 나누므로 5일 평균은 기사 수 가중
        for code in sorted(acc):
            n, vec = acc[code]
            index.append((str(calendar[t]), code, n))
            vectors.append((vec / n).astype(np.float16))
        assigned.pop(t - NEWS_WINDOW + 1, None)

    FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    pd.Series(totals, name="n_articles").rename_axis("date").sort_index().to_csv(TOTALS_PATH)
    np.save(EMB_5D_PATH, np.stack(vectors))
    pd.DataFrame(index, columns=["date", "code", "n"]).to_csv(INDEX_PATH, index=False)
    print(f"저장 완료 -> {EMB_5D_PATH} (뉴스가 있는 종목×거래일 {len(index):,}행)")


# ===========================================================================
# 단계 3: MLP — 평균 임베딩 → 다음 거래일 수익률 순위 점수 (연도별 expanding window)
# ===========================================================================

def fit_mlp(X, y, tr, te, seed: int):
    """tr 행으로 학습해 te 행의 점수를 돌려준다. X는 float16 텐서, 표준화 통계도 tr에서만 구한다."""
    import torch
    from torch import nn

    device = X.device
    total = torch.zeros(X.shape[1], device=device, dtype=torch.float64)
    square = torch.zeros_like(total)
    for s in range(0, len(tr), 65536):
        xb = X[tr[s:s + 65536]].double()
        total += xb.sum(0)
        square += (xb ** 2).sum(0)
    mean = total / len(tr)
    std = (square / len(tr) - mean ** 2).clamp_min(1e-12).sqrt()
    mean, std = mean.float(), std.float()

    torch.manual_seed(seed)
    net = nn.Sequential(nn.Dropout(MLP_INPUT_DROPOUT), nn.Linear(X.shape[1], MLP_HIDDEN), nn.ReLU(),
                        nn.Dropout(MLP_DROPOUT), nn.Linear(MLP_HIDDEN, 1)).to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=MLP_LR, weight_decay=MLP_WEIGHT_DECAY)
    generator = torch.Generator().manual_seed(seed)
    for _ in range(MLP_EPOCHS):
        order = tr[torch.randperm(len(tr), generator=generator).to(device)]
        for s in range(0, len(order), MLP_BATCH):
            b = order[s:s + MLP_BATCH]
            loss = nn.functional.mse_loss(net((X[b].float() - mean) / std).squeeze(1), y[b])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    net.eval()
    with torch.inference_mode():
        return torch.cat([net((X[te[s:s + 65536]].float() - mean) / std).squeeze(1)
                          for s in range(0, len(te), 65536)]).cpu().numpy()


def stage_mlp(device: str) -> None:
    header(f"[mlp] {MLP_YEARS[0]}~{MLP_YEARS[-1]}: 각 연도를 직전 연도까지 학습한 MLP {len(MLP_SEEDS)}개 평균으로 예측")
    if SCORE_PATH.exists():
        print(f"이미 존재 -> {SCORE_PATH}")
        return
    import torch

    panel, _ = load_panel()
    panel["target_rank"] = panel.groupby("date")["target"].rank(pct=True) - 0.5
    index = pd.read_csv(INDEX_PATH, dtype={"date": str, "code": str})
    index = index.merge(panel, on=["date", "code"], how="left", validate="one_to_one")
    emb = np.load(EMB_5D_PATH)
    assert len(emb) == len(index)

    usable = index["target_rank"].notna().to_numpy()       # 패널에 있는 행만 학습·예측
    dates = index["date"].to_numpy().astype(str)
    X = torch.from_numpy(emb).to(device)
    y = torch.from_numpy(index["target_rank"].fillna(0).to_numpy(dtype=np.float32)).to(device)
    MLP_DIR.mkdir(parents=True, exist_ok=True)

    for year in tqdm(MLP_YEARS, desc="years"):
        out_path = MLP_DIR / f"{year}.npz"
        if out_path.exists():
            continue
        tr = np.flatnonzero(usable & (dates <= f"{year - 1}-12-31"))
        te = np.flatnonzero(usable & np.char.startswith(dates, str(year)))
        assert max(dates[tr]) < min(dates[te])     # numpy 문자열 배열에는 .max()가 없어 내장 함수 사용
        tr_t, te_t = torch.from_numpy(tr).to(device), torch.from_numpy(te).to(device)
        score = np.mean([fit_mlp(X, y, tr_t, te_t, seed) for seed in MLP_SEEDS], axis=0)
        tmp = MLP_DIR / f"{year}.tmp.npz"
        np.savez(tmp, rows=te, score=score.astype(np.float32))
        tmp.replace(out_path)
        ic = daily_ic(dates[te], score, index["target"].to_numpy()[te])
        tqdm.write(f"  {year}: train {len(tr):,}행, 예측 {len(te):,}행, 뉴스 종목 안의 점수 단독 일별 IC {ic.mean():+.4f}")

    parts = []
    for year in MLP_YEARS:
        with np.load(MLP_DIR / f"{year}.npz") as z:
            part = index.iloc[z["rows"]][["date", "code"]].copy()
            part["score"] = z["score"]
        parts.append(part)
    pd.concat(parts, ignore_index=True).to_csv(SCORE_PATH, index=False)
    print(f"저장 완료 -> {SCORE_PATH}")
    if device == "cuda":
        del X, y
        torch.cuda.empty_cache()


# ===========================================================================
# 단계 4: walk-forward CV
# ===========================================================================

def load_panel() -> tuple:
    with np.load(PANEL_PATH) as z:
        if list(z["features"]) != BASE_FEATURES:
            raise SystemExit("패널의 feature 목록이 코드와 다름 → panel.npz를 지우고 다시 만드세요.")
        df = pd.DataFrame({"date": z["date"], "code": z["code"], "target": z["y"]})
        X = z["X"]
    return df, X


def load_dataset() -> tuple:
    """패널 + 뉴스 feature(행 순서 유지). 기사가 없으면 news_cnt=0, news_mlp는 NaN(2001년도 NaN)."""
    df, X = load_panel()
    df["target_rank"] = df.groupby("date")["target"].rank(pct=True) - 0.5
    index = pd.read_csv(INDEX_PATH, dtype={"date": str, "code": str})
    score = pd.read_csv(SCORE_PATH, dtype={"date": str, "code": str})
    n_rows = len(df)
    df = df.merge(index, on=["date", "code"], how="left", validate="one_to_one")
    df = df.merge(score, on=["date", "code"], how="left", validate="one_to_one")
    assert len(df) == n_rows
    totals = pd.read_csv(TOTALS_PATH, dtype={"date": str}).set_index("date")["n_articles"]
    df["has_news"] = df["n"].notna()
    ratio = df["n"].fillna(0) / df["date"].map(totals)
    df["news_cnt"] = np.log1p(ratio.fillna(0) * 1e4)
    # 연도마다 MLP가 달라 점수 크기가 다를 수 있으므로, 그날 뉴스가 있는 종목 안의 순위로 바꾼다
    df["news_mlp"] = df.groupby("date")["score"].rank(pct=True) - 0.5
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
    print(f"전체 {n_fit}회가 모두 이 시간일 때(상한 추정): {sec * n_fit / 3600:.1f}시간 (IC 계산·뉴스 feature 추가분 제외)")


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
                    # 같은 날짜·같은 시총 3분위 안에서 뉴스 2개 열을 묶음째 종목 사이에 섞음(분포·결측 패턴 유지)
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
# 단계 5: 요약 + 플롯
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
    # 참고 진단: XGBoost 없이 MLP 점수만의 IC (뉴스가 있는 종목 안에서, CV 연도). 증분 효과의 근거는 아님
    panel, _ = load_panel()
    score = pd.read_csv(SCORE_PATH, dtype={"date": str, "code": str})
    score = score.merge(panel, on=["date", "code"], validate="one_to_one")
    score = score[score["date"] >= f"{CV_YEARS[0]}-01-01"]
    alone = daily_ic(score["date"].to_numpy(), score["score"].to_numpy(), score["target"].to_numpy())
    alone = alone.groupby(alone.index.str[:7]).mean()
    summary["mlp_alone_ic"] = alone.mean()
    summary["mlp_alone_ic_t"] = alone.mean() / (alone.std() / np.sqrt(len(alone)))
    pd.Series(summary, name="value").rename_axis("metric").to_csv(RESULTS_DIR / "summary.csv")
    pd.DataFrame({"base": yearly["base"], "news": yearly["news"], "delta": ydiff,
                  "placebo_mean": yearly[placebos].mean(axis=1)}).rename_axis("year").to_csv(RESULTS_DIR / "yearly.csv")
    ic.rename_axis("month").to_csv(RESULTS_DIR / "cv_monthly.csv")
    for k, v in summary.items():
        print(f"  {k:26s} {v:.5f}" if isinstance(v, float) else f"  {k:26s} {v}")
    print(f"\n채택 기준(월평균 ΔIC의 t ≥ {T_THRESHOLD} 이고 모든 placebo보다 큼): {'통과' if passed else '미통과'}")

    ko = _setup_korean_font()
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    news_label = "baseline + KF-DeBERTa MLP 점수·기사 수" if ko else "baseline + KF-DeBERTa MLP score, count"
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
    print(f"\n저장 완료 -> {RESULTS_DIR}/, {IMAGES_DIR}/")


# ===========================================================================
# main
# ===========================================================================

STEPS = {"panel": stage_panel, "links": stage_links, "embed": stage_embed, "news": stage_news,
         "mlp": stage_mlp, "cv": stage_cv, "report": stage_report}


def main() -> None:
    args = sys.argv[1:]
    device = "cuda"
    if "--device" in args:
        i = args.index("--device")
        device = args[i + 1]
        args = args[:i] + args[i + 2:]
    steps = {**STEPS, "bench": stage_bench, "check": stage_check}
    unknown = [a for a in args if a not in steps]
    if unknown:
        raise SystemExit(f"알 수 없는 인자: {unknown} (가능: {list(steps)}, --device cuda|cpu)")
    for name in args or list(STEPS):
        steps[name](device)


if __name__ == "__main__":
    main()
