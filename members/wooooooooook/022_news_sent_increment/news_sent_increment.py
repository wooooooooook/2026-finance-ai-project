"""
news_sent_increment.py: 022 실험 — flowmom 31개 feature(baseline)에 종목별 뉴스 감성 feature 4개
(감성 확률 3개의 종목×월 평균 + 기사 수)를 더했을 때 월별 Rank IC가 오르는지 확인한다.

뉴스 연결은 019/020의 v2 규칙(제목 ∪ 기관 태그)을 이 파일에 복사해 쓰고, 기사별 감성 확률은 021이 저장한
결과(원문을 KR-FinBert-SC에 직접 통과시킨 값)를 데이터로만 읽는다(코드 import 없음).

실행 순서 (단계별 캐시, 끝난 단계는 건너뜀):
  news   : 기사 ↔ 종목 연결 + 021 감성 확률을 종목×월로 집계
  panel  : baseline feature 패널 (flowmom 31개)
  cv     : walk-forward CV — baseline, 뉴스 모델, placebo N_PLACEBO개
  report : 요약표·플롯

2001-01 ~ 2021-12만 사용한다.

사용법 (프로젝트 루트에서):
    uv run python members/wooooooooook/022_news_sent_increment/news_sent_increment.py
    uv run python members/wooooooooook/022_news_sent_increment/news_sent_increment.py report
"""

import os
import re
import sys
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
IMAGES_DIR = BASE_DIR / "images"
NEWS_PATH = FEATURES_DIR / "news_monthly.csv.gz"
TOTALS_PATH = FEATURES_DIR / "news_month_totals.csv"
PANEL_PATH = FEATURES_DIR / "panel.csv.gz"

MONTH_START, MONTH_END = "2001-01", "2021-12"
TRAIN_START = "2001-01"
CV_YEARS = list(range(2009, 2022))
RETURN_PERIODS = ["warmup_2000", "train_2001_2021", "test_2022_2025"]
EXCLUDED_CODES = {"004730", "217590"}
N_CORES = os.cpu_count() or 1
N_WORKERS = min(N_CORES, 32)

# --- 매칭 규칙 v2 (019·020과 동일) ---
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

# --- feature / 모델 (018의 017_flowmom과 동일) ---
MACRO_COLS = ["base_rate", "fx_change", "term_spread", "cpi_yoy", "kospi_rv"]
FEATURES_006 = [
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
BASE_FEATURES = FEATURES_006 + FLOW_MOM_COLS
NEWS_FEATURES = ["news_cnt", "news_p_neg", "news_p_neu", "news_p_pos"]
TARGET = "target_next"
TARGET_RANK = "target_rank"
N_TREES, DEPTH, LR, SEED = 500, 4, 0.05, 42
N_PLACEBO = 20
T_THRESHOLD = 2.0                # 채택 기준(결과 보기 전에 정함): t ≥ 2.0 이고 모든 placebo보다 큼
REF_BASE_CV = 0.1089             # 017 flowmom CV IC(재현 확인용)

INK, INK2, GRID = "#0b0b0b", "#52514e", "#e3e2de"
C_BASE, C_NEWS, C_PLACEBO = "#8a8985", "#2a78d6", "#c3c2b7"


def header(title: str) -> None:
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


def norm_text(s: str) -> str:
    return s.replace("&", "").replace("㈜", "").replace("(주)", "").lower()


# ===========================================================================
# 단계 1: 기사 ↔ 종목 연결 + 감성 확률 종목×월 집계
# ===========================================================================

def build_alias() -> dict:
    """alias[정규화된 종목명][월] = 종목코드 (그 달 그 이름을 쓴 종목이 하나일 때만)."""
    names = pd.read_csv(RAW / "returns" / "train_2001_2021__company_name.csv", dtype=str, keep_default_na=False)
    names = names.set_index("month")
    names = names[(names.index >= MONTH_START) & (names.index <= MONTH_END)]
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
    return month, len(d), dict(acc)


def stage_news() -> None:
    header("[news] 기사 ↔ 종목 연결(v2) + 감성 확률 종목×월 집계")
    if NEWS_PATH.exists() and TOTALS_PATH.exists():
        print(f"이미 존재 -> {NEWS_PATH}")
        return
    files = sorted(p for p in NEWS_DIR.glob("bigkinds_*.csv.gz") if MONTH_START <= day_of(p)[:7] <= MONTH_END)
    missing = [day_of(p) for p in files if not (SENT_DIR / f"{day_of(p)}.npz").exists()]
    if missing:
        raise SystemExit(f"021 감성 점수가 {len(missing)}일 부족함(첫 {missing[0]}, 끝 {missing[-1]}). "
                         "021_news_sentiment_dist의 score 단계가 2021-12-31까지 끝난 뒤 실행하세요.")
    alias = build_alias()
    print(f"기사 파일 {len(files)}개, 종목명 {len(alias)}개")

    total: dict = defaultdict(int)
    acc: dict = defaultdict(lambda: np.zeros(4))
    with ProcessPoolExecutor(max_workers=N_WORKERS, initializer=_init_worker,
                             initargs=(build_pattern(alias), alias)) as pool:
        for month, n, day_acc in tqdm(pool.map(process_day, map(str, files), chunksize=8),
                                      total=len(files), desc="news files"):
            total[month] += n
            for code, row in day_acc.items():
                acc[(month, code)] += row

    FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    pd.Series(total, name="n_articles").rename_axis("month").sort_index().to_csv(TOTALS_PATH)
    out = pd.DataFrame(
        [(m, c, int(r[0]), *(r[1:] / r[0])) for (m, c), r in acc.items()],
        columns=["month", "code", "n", "news_p_neg", "news_p_neu", "news_p_pos"],
    ).sort_values(["month", "code"])
    out.to_csv(NEWS_PATH, index=False)
    print(f"저장 완료 -> {NEWS_PATH} (뉴스가 있는 종목×월 {len(out):,}행, 기사-종목 연결 {out['n'].sum():,}건)")


# ===========================================================================
# 단계 2: baseline feature 패널 (flowmom 31개)
# ===========================================================================

def _load_returns_wide(var: str) -> pd.DataFrame:
    frames = [
        pd.read_csv(RAW / "returns" / f"{p}__{var}.csv", dtype={"month": str}).set_index("month")
        for p in RETURN_PERIODS
    ]
    df = pd.concat(frames).sort_index().astype(float)
    df.columns = df.columns.astype(str)
    return df


def _read_krx_month(folder: str, cols: list, month: str) -> pd.DataFrame:
    path = RAW / "trading_flow" / folder / f"{month.replace('-', '')}.csv"
    d = pd.read_csv(path, dtype={"티커": str}, encoding="utf-8-sig")
    d = d.drop_duplicates("티커").set_index("티커")
    return d[cols].apply(pd.to_numeric, errors="coerce")


def _load_krx_wide(folder: str, cols: list, months: list, codes: list) -> dict:
    with ThreadPoolExecutor(max_workers=N_CORES) as pool:
        frames = list(tqdm(pool.map(lambda m: _read_krx_month(folder, cols, m), months),
                           total=len(months), desc=f"krx {folder}"))
    per_col = {c: {m: d[c] for m, d in zip(months, frames)} for c in cols}
    return {c: pd.DataFrame(per_col[c]).T.reindex(index=months, columns=codes).astype(float) for c in cols}


def _pos(df: pd.DataFrame) -> pd.DataFrame:
    return df.where(df > 0)


def stage_panel() -> None:
    header("[panel] baseline feature 패널 (flowmom 31개)")
    if PANEL_PATH.exists():
        print(f"이미 존재 -> {PANEL_PATH}")
        return
    ret = _load_returns_wide("adjusted_monthly_return")
    months, codes = list(ret.index), list(ret.columns)
    idx = pd.PeriodIndex(months, freq="M")
    assert (idx == pd.period_range(idx[0], idx[-1], freq="M")).all(), "월 인덱스가 연속이 아님"
    mcap, price, shares = (
        _load_returns_wide(v).reindex(index=months, columns=codes)
        for v in ("raw_month_end_market_cap", "raw_month_end_price", "raw_month_end_shares_outstanding")
    )
    pc = _load_krx_wide("price_change", ["거래대금"], months, codes)
    ind = _load_krx_wide("net_individual", ["매도거래대금", "매수거래대금"], months, codes)
    frn = _load_krx_wide("net_foreign", ["매도거래대금", "매수거래대금"], months, codes)
    fh = _load_krx_wide("foreign_holding", ["상장주식수", "보유수량", "한도소진률"], months, codes)

    f = {}
    log_gross = np.log(_pos(1 + ret))
    f["ret_1m"] = ret
    f["ret_3m"] = np.exp(log_gross.rolling(3, min_periods=3).sum()) - 1
    f["mom_12_2"] = np.exp(log_gross.shift(1).rolling(11, min_periods=11).sum()) - 1
    f["vol_12m"] = ret.rolling(12, min_periods=6).std()
    f["log_mktcap"] = np.log(_pos(mcap))
    f["log_price"] = np.log(_pos(price))
    f["share_issuance_12m"] = np.log(_pos(shares) / _pos(shares.shift(12)))
    value = pc["거래대금"]
    f["turnover_1m"] = value / _pos(mcap)
    f["abnormal_turnover"] = f["turnover_1m"] / _pos(f["turnover_1m"].shift(1).rolling(12, min_periods=6).mean())
    f["amihud_illiq"] = ret.abs() / _pos(value / 1e8)
    f["individual_net_intensity"] = (ind["매수거래대금"] - ind["매도거래대금"]) / _pos(mcap)
    f["individual_trade_intensity"] = (ind["매수거래대금"] + ind["매도거래대금"]) / _pos(mcap)
    f["foreign_net_intensity"] = (frn["매수거래대금"] - frn["매도거래대금"]) / _pos(mcap)
    f["foreign_trade_intensity"] = (frn["매수거래대금"] + frn["매도거래대금"]) / _pos(mcap)
    own = fh["보유수량"] / _pos(fh["상장주식수"])
    f["foreign_own_ratio"] = own
    f["foreign_own_chg_1m"] = own - own.shift(1)
    f["foreign_own_chg_3m"] = own - own.shift(3)
    f["foreign_limit_exhaustion"] = fh["한도소진률"]
    for tag in ("individual", "foreign"):     # 017 flowmom: 외국인 결측은 채우지 않고 NaN 전파
        net, trade = f[f"{tag}_net_intensity"], f[f"{tag}_trade_intensity"]
        f[f"{tag}_net_3m"] = net.rolling(3, min_periods=3).sum()
        f[f"{tag}_net_12m"] = net.rolling(12, min_periods=12).sum()
        f[f"{tag}_net_accel"] = net - net.shift(1).rolling(3, min_periods=3).mean()
        f[f"{tag}_trade_abnormal"] = trade / _pos(trade.shift(1).rolling(12, min_periods=6).mean())
    f[TARGET] = ret.shift(-1)

    mi = pd.MultiIndex.from_product([months, codes], names=["month", "code"])
    data = {name: w.to_numpy().ravel() for name, w in f.items()}
    data["_mcap"] = mcap.to_numpy().ravel()
    long = pd.DataFrame(data, index=mi).reset_index().replace([np.inf, -np.inf], np.nan)
    long = long[(long["month"] >= MONTH_START) & (long["month"] <= MONTH_END)]
    long = long[~long["code"].isin(EXCLUDED_CODES) & long["_mcap"].notna() & long[TARGET].notna()]
    macro = pd.concat([pd.read_csv(RAW / "macro" / p, dtype={"ym": str}) for p in ("train.csv", "test.csv")],
                      ignore_index=True)
    macro["month"] = macro["ym"].str[:4] + "-" + macro["ym"].str[4:]
    panel = long.merge(macro[["month"] + MACRO_COLS], on="month", how="left")
    FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    panel[["month", "code"] + BASE_FEATURES + [TARGET]].to_csv(PANEL_PATH, index=False)
    print(f"저장 완료 -> {PANEL_PATH}, 행수={len(panel)}")


def load_dataset() -> pd.DataFrame:
    """패널 + 뉴스 feature. 기사가 없으면 news_cnt=0, 감성 확률은 NaN."""
    df = pd.read_csv(PANEL_PATH, dtype={"month": str, "code": str})
    df[TARGET_RANK] = df.groupby("month")[TARGET].rank(pct=True) - 0.5
    news = pd.read_csv(NEWS_PATH, dtype={"month": str, "code": str})
    df = df.merge(news, on=["month", "code"], how="left")
    totals = pd.read_csv(TOTALS_PATH, dtype={"month": str}).set_index("month")["n_articles"]
    df["has_news"] = df["n"].notna()
    # 월별 전체 기사 수가 시기에 따라 3배 이상 달라서, 그 달 전체 기사 수로 나눈 뒤 로그
    df["news_cnt"] = np.log1p(df["n"].fillna(0) / df["month"].map(totals) * 1e4)
    pct = df.groupby("month")["log_mktcap"].rank(pct=True)
    df["size_t"] = pd.cut(pct, [0, 1 / 3, 2 / 3, 1.0], labels=[0, 1, 2], include_lowest=True)
    df["size_t"] = df["size_t"].astype(float).fillna(1).astype(int)
    return df


# ===========================================================================
# 단계 3: walk-forward CV
# ===========================================================================

def monthly_ic(months, pred, actual) -> pd.Series:
    tmp = pd.DataFrame({
        "month": np.asarray(months),
        "pred": np.asarray(pred, dtype=float),
        "actual": np.asarray(actual, dtype=float),
    }).dropna()
    tmp["pred_r"] = tmp.groupby("month")["pred"].rank()
    tmp["actual_r"] = tmp.groupby("month")["actual"].rank()
    ic = tmp.groupby("month")[["pred_r", "actual_r"]].apply(
        lambda g: g["pred_r"].corr(g["actual_r"]) if len(g) >= 10 else np.nan
    )
    return ic.dropna()


def fit_predict(X_tr, y_tr, X_te) -> np.ndarray:
    model = xgb.XGBRegressor(n_estimators=N_TREES, max_depth=DEPTH, learning_rate=LR,
                             n_jobs=N_CORES, missing=np.nan, random_state=SEED)
    model.fit(X_tr, y_tr)
    return np.asarray(model.predict(X_te), dtype=float)


def stage_cv() -> None:
    header(f"[cv] walk-forward CV (baseline, news, placebo {N_PLACEBO}개)")
    df = load_dataset()
    print(f"행수 {len(df):,}, 뉴스가 있는 종목×월 {df['has_news'].mean():.1%}")
    X_base = df[BASE_FEATURES].to_numpy(dtype=np.float32)
    news = df[NEWS_FEATURES].to_numpy(dtype=np.float32)
    months = df["month"].to_numpy().astype(str)
    actual = df[TARGET].to_numpy()
    y_rank = df[TARGET_RANK].to_numpy()
    covered = df["has_news"].to_numpy()
    groups = list(df.groupby(["month", "size_t"]).indices.values())

    rows = []
    for year in tqdm(CV_YEARS, desc="cv fold"):
        tr = months <= f"{year - 1}-12"
        te = np.char.startswith(months, str(year))

        def run(name: str, X: np.ndarray) -> None:
            pred = fit_predict(X[tr], y_rank[tr], X[te])
            ic = monthly_ic(months[te], pred, actual[te])
            cov = covered[te]
            ic_cov = monthly_ic(months[te][cov], pred[cov], actual[te][cov])
            rows.extend({"model": name, "month": m, "ic": ic[m], "ic_cov": ic_cov.get(m, np.nan)} for m in ic.index)

        run("base", X_base)
        run("news", np.hstack([X_base, news]))
        for s in range(N_PLACEBO):
            # 같은 달·같은 시총 3분위 안에서 뉴스 4개 열을 묶음째 종목 사이에 섞음(분포·결측 패턴 유지)
            rng = np.random.default_rng(SEED + 10_000 * s + year)
            perm = np.arange(len(df))
            for g in groups:
                perm[g] = rng.permutation(g)
            run(f"placebo_{s:02d}", np.hstack([X_base, news[perm]]))
        fold = pd.DataFrame(rows)
        fold = fold[fold["month"].str.startswith(str(year))].groupby("model")["ic"].mean()
        pl = fold[fold.index.str.startswith("placebo")]
        print(f"  {year}: base={fold['base']:.4f} news={fold['news']:.4f} "
              f"placebo 평균={pl.mean():.4f} (범위 {pl.min():.4f}~{pl.max():.4f})")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(RESULTS_DIR / "cv_monthly.csv", index=False)
    print(f"저장 완료 -> {RESULTS_DIR}/cv_monthly.csv")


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
    """(b - a)의 월별 paired 평균, t, 개선된 월 비율."""
    d = (b - a).dropna()
    return d.mean(), d.mean() / (d.std() / np.sqrt(len(d))), (d > 0).mean()


def stage_report() -> None:
    header("[report] baseline vs news vs placebo")
    cv = pd.read_csv(RESULTS_DIR / "cv_monthly.csv", dtype={"month": str})
    ic = cv.pivot_table(index="month", columns="model", values="ic")
    icc = cv.pivot_table(index="month", columns="model", values="ic_cov")
    placebos = [c for c in ic.columns if c.startswith("placebo")]
    yearly = ic.groupby(ic.index.str[:4]).mean()

    delta, t, months_up = _paired(ic["base"], ic["news"])
    pl_delta = (ic[placebos].mean() - ic["base"].mean()).to_numpy()
    n_ge = int((pl_delta >= delta).sum())
    pl_mean_series = ic[placebos].mean(axis=1)
    nd, nt, _ = _paired(pl_mean_series, ic["news"])
    cd, ct, _ = _paired(icc["base"], icc["news"])
    ydiff = yearly["news"] - yearly["base"]
    best_year = ydiff.idxmax()
    d_wo_best = (ic["news"] - ic["base"])[~ic.index.str.startswith(best_year)].mean()
    passed = bool(t >= T_THRESHOLD and n_ge == 0)

    summary = {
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
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    pd.Series(summary, name="value").rename_axis("metric").to_csv(RESULTS_DIR / "summary.csv")
    pd.DataFrame({"base": yearly["base"], "news": yearly["news"], "delta": ydiff,
                  "placebo_mean": yearly[placebos].mean(axis=1)}).rename_axis("year").to_csv(RESULTS_DIR / "yearly.csv")
    for k, v in summary.items():
        print(f"  {k:26s} {v:.4f}" if isinstance(v, float) else f"  {k:26s} {v}")
    print(f"\n재현 확인: baseline CV IC {summary['base_ic']:.4f} (017 flowmom {REF_BASE_CV:.4f})")
    print(f"채택 기준(t ≥ {T_THRESHOLD} 이고 모든 placebo보다 큼): {'통과' if passed else '미통과'}")

    ko = _setup_korean_font()
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    news_label = "baseline + 뉴스 감성 4개" if ko else "baseline + news sentiment (4)"
    x = pd.to_datetime(ic.index, format="%Y-%m")
    d = ic["news"] - ic["base"]

    # 플롯 1: 월별 IC와 월별 차이
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 8.5), sharex=True, gridspec_kw={"height_ratios": [1.5, 1]})
    fig.patch.set_facecolor("white")
    for col, color, label in (("base", C_BASE, "baseline"), ("news", C_NEWS, news_label)):
        ax1.plot(x, ic[col], color=color, lw=0.8, alpha=0.5)
        ax1.plot(x, ic[col].rolling(12, min_periods=12).mean(), color=color, lw=2.2, label=label)
    ax1.axhline(0, color=INK2, lw=1)
    ax1.set_ylabel("월별 Rank IC" if ko else "Monthly Rank IC", color=INK2)
    ax1.set_title(("월별 Rank IC (가는 선: 월별, 굵은 선: 12개월 평균)" if ko
                   else "Monthly Rank IC (thin: monthly, thick: 12-month mean)"), loc="left", fontsize=13, color=INK)
    ax1.legend(frameon=False, fontsize=10, loc="upper right")
    _style(ax1)
    ax2.bar(x, d.to_numpy(), width=25, color=C_NEWS, label="월별 차이" if ko else "monthly difference")
    ax2.plot(x, d.rolling(12, min_periods=12).mean(), color=INK, lw=2, label="12개월 평균" if ko else "12-month mean")
    ax2.axhline(0, color=INK2, lw=1)
    ax2.set_ylabel("차이 (뉴스 - baseline)" if ko else "news - baseline", color=INK2)
    ax2.set_title(f"월별 차이: 평균 {delta:+.4f}, t = {t:.2f}, 플러스 {int((d > 0).sum())}/{len(d)}개월" if ko
                  else f"Monthly difference: mean {delta:+.4f}, t = {t:.2f}, {int((d > 0).sum())}/{len(d)} positive",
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
    ax1.set_ylabel("연도별 월별 Rank IC 평균" if ko else "Yearly mean Rank IC", color=INK2)
    ax1.set_title("연도별 Rank IC (walk-forward CV 2009-2021)" if ko else "Yearly Rank IC (walk-forward CV)",
                  loc="left", fontsize=13, color=INK)
    ax1.legend(frameon=False, fontsize=9, loc="upper right")
    _style(ax1)
    ax2.bar(years, ydiff, 0.6, color=C_NEWS)
    for yx, v in zip(years, ydiff):
        ax2.text(yx, v, f"{v:+.3f}", ha="center", va="bottom" if v >= 0 else "top", fontsize=8, color=INK)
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
    ax.set_xlabel("baseline 대비 ΔRank IC (CV 156개월 평균)" if ko else "ΔRank IC vs baseline (156-month mean)",
                  color=INK2)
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

STEPS = {"news": stage_news, "panel": stage_panel, "cv": stage_cv, "report": stage_report}


def main() -> None:
    chosen = [a for a in sys.argv[1:] if a in STEPS] or list(STEPS)
    for name in STEPS:
        if name in chosen:
            STEPS[name]()


if __name__ == "__main__":
    main()
