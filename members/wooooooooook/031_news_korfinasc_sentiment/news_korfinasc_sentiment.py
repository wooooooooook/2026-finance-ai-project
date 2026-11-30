"""
news_korfinasc_sentiment.py: 031 실험 — KF-DeBERTa를 KorFin-ASC(회사별 금융 감성 라벨)로 파인튜닝해, 매칭된
(기사, 회사) 쌍마다 "그 회사에 대한" 긍정·중립·부정 확률을 만든다. 이 점수가 기존 KR-FinBert-SC(기사 전체 감성)와
비교해 (1) 라벨 데이터의 정확도, (2) 일별 Rank IC의 증분(026과 같은 설계), (3) 감성 그룹별 초과수익률(028과 같은
설계)에서 어떻게 다른지 본다.

실행 순서 (단계별 캐시, 끝난 단계는 건너뜀):
  train  : KF-DeBERTa 파인튜닝 + KorFin-ASC 평가(KR-FinBert-SC와 비교)
  panel  : 일별 baseline feature 패널 (015의 23개 + flowmom 8개)
  links  : 기사 ↔ 종목 연결(v2)
  score  : 매칭된 (기사, 회사) 쌍 전체의 감성 확률 (날짜 단위로 이어서 실행)
  news   : 종목×거래일(최근 5거래일 누적) 평균 — 026과 같은 정의
  cv     : walk-forward CV — baseline, 뉴스 모델, placebo N_PLACEBO개 (연도 × 모델 단위로 이어서 실행)
  report : CV 요약표·플롯
  event  : 이벤트 스터디, 028 결과가 있으면 나란히 비교
  check  : (직접 지정할 때만) 20일치 판정으로 속도 추정과 예시 출력 (train, links 필요)
  bench  : (직접 지정할 때만) 가장 큰 fold의 baseline 학습 1회 시간 측정 (panel 필요)

뉴스·가격은 2001-01 ~ 2021-12만 사용한다.

사용법 (프로젝트 루트에서):
    uv run python members/wooooooooook/031_news_korfinasc_sentiment/news_korfinasc_sentiment.py train panel links check
    uv run python members/wooooooooook/031_news_korfinasc_sentiment/news_korfinasc_sentiment.py
    옵션: --device cuda|cpu (기본 cuda)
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
NEWS_PATH = FEATURES_DIR / "news_5d.csv.gz"
MODEL_DIR = FEATURES_DIR / "model"                   # 파인튜닝한 감성 모델
SENT_ASC_DIR = FEATURES_DIR / "sent_asc"             # 기사 날짜별 (행 번호, 종목, 주가 언급, 확률 3개)
OLD_EVENT_PATH = BASE_DIR.parent / "028_news_event_study" / "results" / "event_ar.csv"
TOTALS_PATH = FEATURES_DIR / "news_5d_totals.csv"
NEWS_WINDOW = 5                  # 거래일 t의 뉴스 feature에 넣는 거래일 수(t 포함, 직전 4거래일까지)
LINKS_PATH = FEATURES_DIR / "links.csv.gz"          # (기사 날짜, 필터링 후 행 번호, 종목)
DAYS_PATH = FEATURES_DIR / "news_days.csv"          # 날짜별 필터링 후 전체 기사 수

# --- 감성 모델 (결과를 보기 전에 고정, 튜닝하지 않음) ---
ENCODER_NAME = "kakaobank/kf-deberta-base"
OLD_MODEL_NAME = "snunlp/KR-FinBert-SC"              # 비교 대상(021~028)
DATASET_NAME = "amphora/korfin-asc"                  # CC-BY-SA-4.0
DATASET_FILE = "data/train-00000-of-00001-44ba6365e50c2c0a.parquet"
LABELS = ["NEGATIVE", "NEUTRAL", "POSITIVE"]         # 확률 열 순서(021과 같음)
TEST_FRACTION = 0.2                                  # 문장 단위 분할
TRAIN_EPOCHS, TRAIN_BATCH = 3, 32
TRAIN_LR, TRAIN_WEIGHT_DECAY, WARMUP_FRACTION = 2e-5, 0.01, 0.1
MAX_LEN = 256
BODY_CHARS = 200
PRED_BATCH = 128

# --- 이벤트 스터디 (028과 동일) ---
PRICE_WORDS = re.compile(
    r"주가|상한가|하한가|급등|급락|폭등|폭락|강세|약세|신고가|신저가|상승\s?마감|하락\s?마감|오름세|내림세|"
    r"거래를\s?마|장중|장\s?마감|종가")
SCORE_CUT = 0.5
GROUPS = ["pos", "mid", "neg"]
OFFSETS = list(range(-5, 6))
CAR_WINDOWS = {"car[-5,-1]": (-5, -1), "car[+1,+5]": (1, 5)}
WINDOWS = [f"d{k:+d}" if k else "d0" for k in OFFSETS] + list(CAR_WINDOWS)
SAMPLES = {                      # 이름 -> (휴장일 여부 필터, 주가 언급 필터). None은 전체
    "all": (None, None),
    "no_price": (None, 0),
    "price": (None, 1),
    "trading_day": (0, None),
    "holiday": (1, None),
    "holiday_no_price": (1, 0),
}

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
# 단계 2: 기사 ↔ 종목 연결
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
    """PREPROCESSING.md 1~4·6번 필터. links와 score가 같은 함수를 써서 행 번호가 일치한다."""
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


# ===========================================================================
# 회사별 감성 모델: KorFin-ASC로 KF-DeBERTa 파인튜닝
# ===========================================================================

def pair_encode(tokenizer, texts: list, aspects: list) -> dict:
    """[CLS] 글 [SEP] 회사명 [SEP]. MAX_LEN을 넘으면 글 쪽만 자른다. aspects가 None이면 글만."""
    second = None if aspects is None else aspects
    return dict(tokenizer(texts, second, truncation="only_first" if second is not None else True,
                          max_length=MAX_LEN))


def pad_batch(enc: dict, idx, pad_id: int, device: str) -> dict:
    import torch

    width = max(len(enc["input_ids"][i]) for i in idx)
    out = {}
    for key, values in enc.items():
        arr = np.full((len(idx), width), pad_id if key == "input_ids" else 0, dtype=np.int64)
        for r, i in enumerate(idx):
            arr[r, :len(values[i])] = values[i]
        out[key] = torch.from_numpy(arr).to(device)
    return out


def autocast(device: str):
    import torch

    return torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=device == "cuda")


def predict(model, device: str, enc: dict, pad_id: int) -> np.ndarray:
    """클래스 확률 (N, 3). 길이순으로 묶고 원래 순서로 되돌린다."""
    import torch

    n = len(enc["input_ids"])
    out = np.empty((n, 3), dtype=np.float32)
    by_len = np.argsort([len(x) for x in enc["input_ids"]], kind="stable")
    model.eval()
    for s in range(0, n, PRED_BATCH):
        idx = by_len[s:s + PRED_BATCH]
        with torch.inference_mode(), autocast(device):
            logits = model(**pad_batch(enc, idx, pad_id, device)).logits
        out[idx] = torch.softmax(logits.float(), dim=-1).cpu().numpy()
    if not np.isfinite(out).all():
        raise SystemExit("예측 확률에 NaN/inf가 있음 → 저장하지 않고 중단합니다.")
    return out


def load_asc_data() -> pd.DataFrame:
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(DATASET_NAME, DATASET_FILE, repo_type="dataset")
    df = pd.read_parquet(path)
    need = {"SID", "TYPE", "SRC", "ASPECT", "SENTIMENT"}
    if not need <= set(df.columns) or set(df["SENTIMENT"]) != set(LABELS):
        raise SystemExit(f"데이터 형식이 예상과 다름: 열 {list(df.columns)}, 라벨 {set(df.get('SENTIMENT', []))}")
    df = df.reset_index(drop=True)
    df["label"] = df["SENTIMENT"].map({name: i for i, name in enumerate(LABELS)})
    return df


def split_by_sentence(df: pd.DataFrame) -> np.ndarray:
    """테스트 여부. 같은 문장이 회사별로 여러 행이므로 문장 단위로 나눈다."""
    sentences = df["SRC"].str.strip()
    unique = sentences.unique()
    rng = np.random.default_rng(SEED)
    test = set(rng.permutation(unique)[:int(round(len(unique) * TEST_FRACTION))])
    return sentences.isin(test).to_numpy()


def evaluate(test: pd.DataFrame, preds: dict) -> pd.DataFrame:
    from sklearn.metrics import accuracy_score, f1_score

    # mixed: 같은 문장에서 회사에 따라 정답이 다른 행 — 회사를 구분해야 모두 맞힐 수 있다
    mixed = test.groupby("SRC")["label"].transform("nunique") > 1
    subsets = {"all": np.ones(len(test), bool), "single_ent": (test["TYPE"] == "SINGLE_ENT").to_numpy(),
               "multi_ent": (test["TYPE"] == "MULTIPLE_ENT").to_numpy(), "mixed_label": mixed.to_numpy()}
    rows = []
    for subset, mask in subsets.items():
        y = test["label"].to_numpy()[mask]
        for name, pred in preds.items():
            p = pred[mask]
            rows.append((subset, name, int(mask.sum()), accuracy_score(y, p),
                         f1_score(y, p, labels=[0, 1, 2], average="macro", zero_division=0)))
    return pd.DataFrame(rows, columns=["subset", "model", "n", "accuracy", "macro_f1"])


def stage_train(device: str) -> None:
    header(f"[train] {ENCODER_NAME}를 {DATASET_NAME}로 파인튜닝하고 평가")
    metrics_path = RESULTS_DIR / "asc_metrics.csv"
    if (MODEL_DIR / "config.json").exists() and metrics_path.exists():
        print(f"이미 존재 -> {MODEL_DIR}")
        return
    import torch
    from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                              get_linear_schedule_with_warmup)

    df = load_asc_data()
    is_test = split_by_sentence(df)
    train, test = df[~is_test].reset_index(drop=True), df[is_test].reset_index(drop=True)
    assert not set(train["SRC"].str.strip()) & set(test["SRC"].str.strip())
    print(f"전체 {len(df):,}행 / 학습 {len(train):,}행 / 평가 {len(test):,}행 (문장 단위 분할)")
    print(train["SENTIMENT"].value_counts().to_string())

    torch.manual_seed(SEED)
    tokenizer = AutoTokenizer.from_pretrained(ENCODER_NAME)
    model, info = AutoModelForSequenceClassification.from_pretrained(
        ENCODER_NAME, num_labels=3, id2label=dict(enumerate(LABELS)),
        label2id={name: i for i, name in enumerate(LABELS)}, output_loading_info=True)
    # 새로 만드는 분류층(classifier, pooler) 외의 본체 가중치가 빠지면 중단
    bad = [k for k in info["missing_keys"] if not k.startswith(("classifier.", "pooler."))]
    if bad:
        raise SystemExit(f"불러오지 못한 본체 가중치 {len(bad)}개: {sorted(bad)[:5]}")
    model = model.float().to(device)

    enc = pair_encode(tokenizer, train["SRC"].tolist(), train["ASPECT"].tolist())
    first = tokenizer.convert_ids_to_tokens(enc["input_ids"][0])
    print(f"입력 예시: {first}")
    labels = torch.from_numpy(train["label"].to_numpy(dtype=np.int64)).to(device)
    steps = TRAIN_EPOCHS * int(np.ceil(len(train) / TRAIN_BATCH))
    optimizer = torch.optim.AdamW(model.parameters(), lr=TRAIN_LR, weight_decay=TRAIN_WEIGHT_DECAY)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(steps * WARMUP_FRACTION), steps)
    rng = np.random.default_rng(SEED)
    for epoch in range(TRAIN_EPOCHS):
        model.train()
        order = rng.permutation(len(train))
        total = 0.0
        for s in tqdm(range(0, len(order), TRAIN_BATCH), desc=f"epoch {epoch + 1}/{TRAIN_EPOCHS}"):
            idx = order[s:s + TRAIN_BATCH]
            batch = pad_batch(enc, idx, tokenizer.pad_token_id, device)
            with autocast(device):
                loss = model(**batch, labels=labels[torch.from_numpy(idx).to(device)]).loss
            if not torch.isfinite(loss):
                raise SystemExit("학습 손실이 NaN/inf → 중단합니다.")
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            total += loss.item() * len(idx)
        print(f"  epoch {epoch + 1}: 평균 학습 손실 {total / len(train):.4f}")

    asc = predict(model, device, pair_encode(tokenizer, test["SRC"].tolist(), test["ASPECT"].tolist()),
                  tokenizer.pad_token_id)

    # 비교: 기존 KR-FinBert-SC는 회사명을 입력받지 않아 문장만 넣는다
    kr_tok = AutoTokenizer.from_pretrained(OLD_MODEL_NAME)
    kr = AutoModelForSequenceClassification.from_pretrained(OLD_MODEL_NAME).to(device)
    if [kr.config.id2label[i].lower() for i in range(3)] != ["negative", "neutral", "positive"]:
        raise SystemExit(f"KR-FinBert-SC 라벨 순서가 예상과 다름: {kr.config.id2label}")
    old = predict(kr, device, pair_encode(kr_tok, test["SRC"].tolist(), None), kr_tok.pad_token_id)
    del kr

    majority = int(train["label"].mode().iloc[0])
    preds = {"kf-deberta-asc": asc.argmax(1), "kr-finbert-sc": old.argmax(1),
             "majority": np.full(len(test), majority)}
    metrics = evaluate(test, preds)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = test[["SID", "TYPE", "SRC", "ASPECT", "SENTIMENT"]].copy()
    for name, p in preds.items():
        out[name] = [LABELS[i] for i in p]
    out.to_csv(RESULTS_DIR / "asc_test_pred.csv", index=False)

    model.save_pretrained(MODEL_DIR)
    tokenizer.save_pretrained(MODEL_DIR)
    metrics.to_csv(metrics_path, index=False)
    header("KorFin-ASC 평가 (문장 단위로 분리한 20%)")
    print(metrics.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"저장 완료 -> {MODEL_DIR}")
    if device == "cuda":
        del model, labels
        torch.cuda.empty_cache()


# ===========================================================================
# 매칭 기사에 회사별 감성 점수 부여 → 종목×거래일 집계
# ===========================================================================

def load_company_names() -> dict:
    """{(월, 종목코드): 회사명}. 그 달 이름이 비어 있으면 앞뒤 1개월, 그래도 없으면 마지막으로 쓴 이름."""
    names = pd.read_csv(RAW / "returns" / "train_2001_2021__company_name.csv", dtype=str, keep_default_na=False)
    names = names.set_index("month").replace("", np.nan)
    names = names[(names.index >= DATA_START[:7]) & (names.index <= DATA_END[:7])]
    names = names.fillna(names.ffill(limit=1)).fillna(names.bfill(limit=1))
    last = names.ffill().iloc[-1]
    names = names.fillna(last.dropna().to_dict())
    return {(m, c): v.strip() for c in names.columns for m, v in names[c].dropna().items()}


def load_links() -> dict:
    """{날짜: [(행 번호, 종목)] 표}."""
    if not LINKS_PATH.exists():
        raise SystemExit("links 단계를 먼저 실행하세요.")
    links = pd.read_csv(LINKS_PATH, dtype={"date": str, "code": str})
    return {d: g.sort_values(["row", "code"]).reset_index(drop=True) for d, g in links.groupby("date")}


class DayPairs:
    """DataLoader용: 하루치 (기사, 회사) 쌍을 읽어 토큰 id와 주가 언급 여부까지 워커에서 만든다."""

    def __init__(self, items: list, tokenizer, names: dict):
        self.items, self.tokenizer, self.names = items, tokenizer, names      # items = [(날짜, 연결표)]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        date, g = self.items[i]
        d = filtered_day(news_path(date))
        rows, codes = g["row"].to_numpy(), g["code"].tolist()
        texts = model_texts(d, rows)
        aspects = [self.names[(date[:7], c)] for c in codes]
        picked = d.iloc[rows]
        price = np.asarray([bool(PRICE_WORDS.search(f"{t} {b[:BODY_CHARS]}"))
                            for t, b in zip(picked["제목"], picked["본문"])], dtype=np.int8)
        return date, rows, codes, price, pair_encode(self.tokenizer, texts, aspects)


def iter_pairs(items: list, tokenizer, names: dict):
    from torch.utils.data import DataLoader

    return DataLoader(DayPairs(items, tokenizer, names), batch_size=None, num_workers=min(N_WORKERS, 8),
                      prefetch_factor=2, collate_fn=lambda x: x)


def load_asc_model(device: str) -> tuple:
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    if not (MODEL_DIR / "config.json").exists():
        raise SystemExit("train 단계를 먼저 실행하세요.")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR).float().eval().to(device)
    return tokenizer, model


def stage_check(device: str) -> None:
    header("[check] 파인튜닝 모델의 매칭 기사 판정 속도와 예시 (저장하지 않음)")
    links = load_links()
    days = sorted(links)
    picked = [days[i] for i in np.linspace(0, len(days) - 1, 20).astype(int)]
    tokenizer, model = load_asc_model(device)
    names = load_company_names()
    start, n, example = time.time(), 0, None
    for date, rows, codes, _, enc in iter_pairs([(d, links[d]) for d in picked], tokenizer, names):
        probs = predict(model, device, enc, tokenizer.pad_token_id)
        n += len(probs)
        if example is None:
            example = (date, rows, codes, probs)
    sec = time.time() - start
    total = sum(len(g) for g in links.values())
    print(f"{n:,}쌍 {sec:.1f}초 → 전체 {total:,}쌍 약 {sec * total / n / 3600:.1f}시간 추정")
    date, rows, codes, probs = example
    texts = model_texts(filtered_day(news_path(date)), rows[:10])
    for text, code, p in zip(texts, codes[:10], probs[:10]):
        print(f"  [{names[(date[:7], code)]}] {LABELS[p.argmax()]} {p.max():.2f} | {text[:90]}")


def stage_score(device: str) -> None:
    header("[score] 매칭된 (기사, 회사) 쌍 전체에 회사별 감성 확률 (날짜 단위로 이어서 실행)")
    links = load_links()
    SENT_ASC_DIR.mkdir(parents=True, exist_ok=True)
    todo = [(d, g) for d, g in sorted(links.items()) if not (SENT_ASC_DIR / f"{d}.npz").exists()]
    print(f"대상 {len(links)}일, 계산 필요 {len(todo)}일 ({sum(len(g) for _, g in todo):,}쌍)")
    if not todo:
        return
    tokenizer, model = load_asc_model(device)
    names = load_company_names()
    for date, rows, codes, price, enc in tqdm(iter_pairs(todo, tokenizer, names), total=len(todo), desc="days"):
        probs = predict(model, device, enc, tokenizer.pad_token_id)
        tmp = SENT_ASC_DIR / f"{date}.tmp.npz"      # 임시 파일에 쓴 뒤 이름을 바꿔, 중단돼도 깨진 캐시가 남지 않게 함
        np.savez(tmp, rows=rows, codes=np.asarray(codes, dtype=str), price=price, probs=probs)
        tmp.replace(SENT_ASC_DIR / f"{date}.npz")
    if device == "cuda":
        import torch

        del model
        torch.cuda.empty_cache()


def load_scored_day(date: str) -> tuple:
    path = SENT_ASC_DIR / f"{date}.npz"
    if not path.exists():
        raise SystemExit(f"{date}의 감성 점수가 없음 → score 단계를 먼저 끝내세요.")
    with np.load(path) as z:
        return z["codes"], z["price"], z["probs"].astype(float)


def stage_news(device: str) -> None:
    header(f"[news] 회사별 감성을 종목×거래일로 집계(최근 {NEWS_WINDOW}거래일 누적, 026과 같은 정의)")
    if NEWS_PATH.exists() and TOTALS_PATH.exists():
        print(f"이미 존재 -> {NEWS_PATH}")
        return
    calendar = load_calendar()
    linked_days = set(load_links())
    days = pd.read_csv(DAYS_PATH, dtype={"date": str})

    # 기사 날짜 d는 "d보다 뒤인 첫 거래일"에 배정 (당일 기사는 다음 거래일부터 사용, 휴일 기사도 같은 규칙).
    # 배정일부터 NEWS_WINDOW거래일 동안의 feature에 들어간다
    total: dict = defaultdict(int)
    acc: dict = defaultdict(lambda: np.zeros(4))      # (거래일, 종목) -> [기사 수, Σ부정, Σ중립, Σ긍정]
    for news_date, n in tqdm(zip(days["date"], days["n_articles"]), total=len(days), desc="aggregate"):
        day_acc: dict = {}
        if news_date in linked_days:
            codes, _, probs = load_scored_day(news_date)
            for code, p in zip(codes, probs):
                row = day_acc.setdefault(str(code), np.zeros(4))
                row[0] += 1
                row[1:] += p
        first = int(np.searchsorted(calendar, news_date, side="right"))
        assert str(calendar[first]) > news_date
        for trade_date in map(str, calendar[first:first + NEWS_WINDOW]):
            total[trade_date] += int(n)
            for code, row in day_acc.items():
                acc[(trade_date, code)] += row      # 합을 쌓은 뒤 나누므로 5일 평균은 기사 수 가중

    pd.Series(total, name="n_articles").rename_axis("date").sort_index().to_csv(TOTALS_PATH)
    out = pd.DataFrame(
        [(d, c, int(r[0]), *(r[1:] / r[0])) for (d, c), r in acc.items()],
        columns=["date", "code", "n", "news_p_neg", "news_p_neu", "news_p_pos"],
    ).sort_values(["date", "code"])
    out.to_csv(NEWS_PATH, index=False)
    print(f"저장 완료 -> {NEWS_PATH} (뉴스가 있는 종목×거래일 {len(out):,}행)")


# ===========================================================================
# 단계: walk-forward CV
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
    pd.Series(summary, name="value").rename_axis("metric").to_csv(RESULTS_DIR / "summary.csv")
    pd.DataFrame({"base": yearly["base"], "news": yearly["news"], "delta": ydiff,
                  "placebo_mean": yearly[placebos].mean(axis=1)}).rename_axis("year").to_csv(RESULTS_DIR / "yearly.csv")
    ic.rename_axis("month").to_csv(RESULTS_DIR / "cv_monthly.csv")
    for k, v in summary.items():
        print(f"  {k:26s} {v:.5f}" if isinstance(v, float) else f"  {k:26s} {v}")
    print(f"\n채택 기준(월평균 ΔIC의 t ≥ {T_THRESHOLD} 이고 모든 placebo보다 큼): {'통과' if passed else '미통과'}")

    ko = _setup_korean_font()
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    news_label = "baseline + 회사별 감성 4개" if ko else "baseline + aspect sentiment (4)"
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
# 단계: 이벤트 스터디 (028과 같은 정의, 감성 점수만 회사별 모델)
# ===========================================================================

def load_abnormal_returns() -> pd.DataFrame:
    """초과수익률 = 종목 일간 수익률 − 같은 날 같은 시총 3분위(전 거래일 시총 기준) 종목의 동일가중 평균."""
    tickers = _load_tickers()
    price = _load_ticker_wide("daily_price_adjusted", ["수정종가", "거래량"], tickers)
    adj_close, volume = price["수정종가"], price["거래량"]
    mcap = _load_ticker_wide("daily_marketcap", ["시가총액"], tickers)["시가총액"]
    mcap = mcap.reindex(index=adj_close.index, columns=tickers)

    # PREPROCESSING.md 9번: 거래정지 전후와 가격제한폭(±30%) 초과 수익률은 결측
    ret = adj_close.pct_change(fill_method=None)
    halted = (volume == 0) | (volume.shift(1) == 0)
    ret = ret.where(~halted & (ret.abs() <= 0.30))

    size_pct = mcap.where(mcap > 0).shift(1).rank(axis=1, pct=True)
    tercile = np.ceil(size_pct * 3)
    abnormal = pd.DataFrame(np.nan, index=ret.index, columns=ret.columns)
    for k in (1, 2, 3):
        part = ret.where(tercile == k)
        abnormal = abnormal.fillna(part.sub(part.mean(axis=1), axis=0))
    return abnormal


def collect_event_links() -> pd.DataFrame:
    """(day0, 종목, 휴장일, 주가 언급)별 [기사 수, 점수 합]. day0는 기사 날짜가 거래일이면 그날, 아니면 다음 거래일."""
    calendar = load_calendar()
    acc: dict = defaultdict(lambda: np.zeros(2))
    for date in tqdm(sorted(load_links()), desc="event links"):
        codes, price, probs = load_scored_day(date)
        day0 = str(calendar[np.searchsorted(calendar, date, side="left")])
        holiday = int(day0 != date)
        for code, flag, p in zip(codes, price, probs):
            row = acc[(day0, str(code), holiday, int(flag))]
            row[0] += 1
            row[1] += p[2] - p[0]
    return pd.DataFrame([(*k, int(v[0]), v[1]) for k, v in acc.items()],
                        columns=["day0", "code", "holiday", "price", "n", "score_sum"])


def build_events(links: pd.DataFrame, holiday, price) -> pd.DataFrame:
    """표본 조건에 맞는 기사만 모아 (day0, 종목) 이벤트를 만들고 감성 그룹을 붙인다."""
    if holiday is not None:
        links = links[links["holiday"] == holiday]
    if price is not None:
        links = links[links["price"] == price]
    ev = links.groupby(["day0", "code"], as_index=False)[["n", "score_sum"]].sum()
    score = ev["score_sum"] / ev["n"]
    ev["group"] = np.select([score >= SCORE_CUT, score <= -SCORE_CUT], ["pos", "neg"], default="mid")
    return ev


def attach_returns(ev: pd.DataFrame, abnormal: pd.DataFrame) -> pd.DataFrame:
    values = abnormal.to_numpy()
    row = abnormal.index.get_indexer(ev["day0"])
    col = abnormal.columns.get_indexer(ev["code"])
    keep = (row >= 0) & (col >= 0)
    ev, row, col = ev[keep].reset_index(drop=True), row[keep], col[keep]

    mat = np.full((len(ev), len(OFFSETS)), np.nan)
    for j, k in enumerate(OFFSETS):
        i = row + k
        ok = (i >= 0) & (i < len(values))
        mat[ok, j] = values[i[ok], col[ok]]
    for j, name in enumerate(WINDOWS[:len(OFFSETS)]):
        ev[name] = mat[:, j]
    for name, (a, b) in CAR_WINDOWS.items():
        ev[name] = mat[:, OFFSETS.index(a):OFFSETS.index(b) + 1].sum(axis=1)      # 결측이 하나라도 있으면 NaN
    return ev


def mean_t(daily: pd.Series) -> tuple:
    """날짜별 값 → 월평균 → 월평균의 평균과 t."""
    daily = daily.dropna()
    monthly = daily.groupby(daily.index.str[:7]).mean()
    if len(monthly) < 2:
        return np.nan, np.nan, len(monthly)
    return monthly.mean(), monthly.mean() / (monthly.std() / np.sqrt(len(monthly))), len(monthly)


def stage_event(device: str) -> None:
    header("[event] 회사별 감성 그룹별 초과수익률 (028과 비교)")
    links = collect_event_links()
    abnormal = load_abnormal_returns()
    rows, counts = [], []
    for sample, (holiday, price) in SAMPLES.items():
        ev = attach_returns(build_events(links, holiday, price), abnormal)
        counts += [(sample, g, int((ev["group"] == g).sum())) for g in GROUPS]
        for window in WINDOWS:
            wide = ev.groupby(["day0", "group"])[window].mean().unstack("group").reindex(columns=GROUPS)
            series = {g: wide[g] for g in GROUPS}
            series["pos-neg"] = wide["pos"] - wide["neg"]
            for group, s in series.items():
                rows.append((sample, window, group, *mean_t(s)))

    table = pd.DataFrame(rows, columns=["sample", "window", "group", "mean", "t", "n_months"])
    counts = pd.DataFrame(counts, columns=["sample", "group", "n_events"])
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(RESULTS_DIR / "event_ar.csv", index=False)
    counts.to_csv(RESULTS_DIR / "event_counts.csv", index=False)
    header("이벤트 수")
    print(counts.pivot(index="sample", columns="group", values="n_events").reindex(
        index=list(SAMPLES), columns=GROUPS).to_string())

    diff = table[table["group"] == "pos-neg"][["sample", "window", "mean", "t"]]
    columns = ["asc"]
    diff = diff.rename(columns={"mean": "asc_mean", "t": "asc_t"})
    if OLD_EVENT_PATH.exists():       # 028(KR-FinBert-SC)의 결과를 나란히 놓는다
        old = pd.read_csv(OLD_EVENT_PATH)
        old = old[old["group"] == "pos-neg"][["sample", "window", "mean", "t"]]
        diff = diff.merge(old.rename(columns={"mean": "kr_mean", "t": "kr_t"}), on=["sample", "window"], how="left")
        columns = ["kr", "asc"]
    diff.to_csv(RESULTS_DIR / "event_compare.csv", index=False)
    for sample in SAMPLES:
        header(f"긍정 − 부정 초과수익률 차이 %p (월평균 t) — {sample}  [kr: 028 KR-FinBert-SC, asc: 이번 모델]")
        s = diff[diff["sample"] == sample].set_index("window").reindex(WINDOWS)
        text = pd.DataFrame({c: [f"{m * 100:+.3f} ({t:+.1f})" for m, t in zip(s[f"{c}_mean"], s[f"{c}_t"])]
                             for c in columns}, index=s.index)
        print(text.to_string())
    print(f"\n저장 완료 -> {RESULTS_DIR}/")


# ===========================================================================
# main
# ===========================================================================

STEPS = {"train": stage_train, "panel": stage_panel, "links": stage_links, "score": stage_score,
         "news": stage_news, "cv": stage_cv, "report": stage_report, "event": stage_event}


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
