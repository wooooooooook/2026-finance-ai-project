"""
news_stock_model.py: 020 실험 — 종목별로 연결한 뉴스를 feature로 넣었을 때 베이스라인(006, 23개 feature)
대비 월별 Rank IC가 오르는지, 매칭 방식 3가지 × 뉴스 입력 3단계 = 9개 모델로 비교한다.

매칭 방식 (019에서 만든 규칙을 이 파일에 복사해 사용):
  v1  : 제목 ∪ 기관 태그 ∪ 본문, 이름 규칙 느슨(2글자 이상, 뒤 경계·바이라인·나열 기사 제외 없음)
  v2  : 제목 ∪ 기관 태그, 이름 규칙 엄격(3글자 이상, 뒤 경계, 바이라인 제거, 시황·나열 기사 제외)
  org : v2 규칙에서 제목 매칭 없이 기관 태그로만 걸린 기사

뉴스 입력 3단계 (베이스라인 23개에 추가):
  A: 종목×월 기사 수  log1p(기사 수 / 그 달 전체 기사 수 × 1e4)
  B: A + 연결된 기사의 감성(KR-FinBert-SC 감성 확률로 계산한 평균 pos−neg, 부정 비율)
  C: A + 어텐션 풀링 8차원(연결된 기사 임베딩을 종목×월로 풀링, fold마다 그 시점까지의 train으로 재학습)

모든 모델은 xgb_rank_target(월별 순위 타깃) + walk-forward CV(2009~2021, 156개월), 설정 고정.
뉴스가 없는 종목×월: 기사 수 feature는 0, 감성·어텐션 feature는 NaN(XGBoost 결측 처리).
대조군(placebo): 같은 달·같은 시총 3분위 안에서 뉴스 feature 묶음을 종목 사이에 섞은 모델.

실행 순서 (단계별 캐시, 끝난 단계는 건너뜀):
  links  : 기사 ↔ 종목 연결표(기사 단위) 생성
  panel  : 베이스라인 feature 패널 생성
  embed  : 연결된 기사의 임베딩(016 캐시)·감성 확률 추출
  cv     : walk-forward CV (베이스라인 + 뉴스 9 + placebo 9 = fold마다 19개 모델)
  report : 요약표·플롯

2001-01 ~ 2021-12만 사용한다(test 2022~2025는 방법 선택에 쓰지 않는다는 규칙).

사용법:
    uv run python members/wooooooooook/020_news_stock_model/news_stock_model.py            # 전 단계
    uv run python members/wooooooooook/020_news_stock_model/news_stock_model.py cv report  # 선택 단계만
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
# 016의 임베딩 캐시는 "데이터"로만 읽는다(코드 import 아님). 일별 npz, 행 순서 = 필터링된 기사 순서
EMB_DIR = BASE_DIR.parent / "016_news_full_embedding" / "news_cache"

FEATURES_DIR = BASE_DIR / "features"
RESULTS_DIR = BASE_DIR / "results"
IMAGES_DIR = BASE_DIR / "images"

MONTH_START, MONTH_END = "2001-01", "2021-12"
TRAIN_START = "2001-01"
CV_YEARS = list(range(2009, 2022))
RETURN_PERIODS = ["warmup_2000", "train_2001_2021", "test_2022_2025"]
EXCLUDED_CODES = {"004730", "217590"}
MONTH_TOLERANCE = 1
N_WORKERS = min(os.cpu_count() or 1, 48)
N_CORES = os.cpu_count() or 1

# --- 매칭 규칙 (019와 동일) ---
MIN_NAME_LEN_V1, MIN_NAME_LEN_V2 = 2, 3
ALLOW_SHORT_V2 = {"kt"}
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
FLAG_T, FLAG_O, FLAG_B = 1, 2, 4      # 제목 / 기관 태그 / 본문
ROW_KEY = 200_000                     # 기사 키 = 날짜 인덱스 × ROW_KEY + 그 날 필터링 후 행 번호

# --- 뉴스 feature / 모델 ---
METHODS = ["v1", "v2", "org"]
STAGES = ["A", "B", "C"]
METHOD_LABEL = {"v1": "제목+기관+본문 (v1)", "v2": "제목+기관 태그 (v2)", "org": "기관 태그만 (제목 제외)"}
METHOD_LABEL_EN = {"v1": "title+org+body (v1)", "v2": "title+org tag (v2)", "org": "org tag only"}
STAGE_LABEL = {"A": "A: 기사 수", "B": "B: A + 감성", "C": "C: A + 어텐션 8차원"}
STAGE_LABEL_EN = {"A": "A: article count", "B": "B: A + sentiment", "C": "C: A + attention 8-d"}
STAGE_COLORS = {"A": "#2a78d6", "B": "#eb6834", "C": "#1baf7a"}
SENT_MODEL = "snunlp/KR-FinBert-SC"
EMB_DIM = 768
ATT_DIM = 8
ATT_MAX_ARTICLES = 256    # 종목×월당 어텐션 풀링에 쓰는 최대 기사 수. 넘으면 제목 매칭 기사를 먼저 채우고 남는 자리는 고정 시드 무작위
ATT_EPOCHS, ATT_PATIENCE, ATT_BATCH, ATT_LR, ATT_WD = 10, 2, 512, 1e-3, 1e-4
SEED = 42
T_THRESHOLD = 2.8         # 9개 모델을 베이스라인과 비교하므로 다중비교를 감안한 기준(양측 α≈0.05/9)
N_TREES, DEPTH, LR = 500, 4, 0.05

MACRO_COLS = ["base_rate", "fx_change", "term_spread", "cpi_yoy", "kospi_rv"]
BASE_FEATURES = [
    "ret_1m", "ret_3m", "mom_12_2", "vol_12m",
    "log_mktcap", "log_price", "share_issuance_12m",
    "turnover_1m", "abnormal_turnover", "amihud_illiq",
    "individual_net_intensity", "individual_trade_intensity",
    "foreign_net_intensity", "foreign_trade_intensity",
    "foreign_own_ratio", "foreign_own_chg_1m", "foreign_own_chg_3m", "foreign_limit_exhaustion",
    *MACRO_COLS,
]
TARGET = "target_next"
TARGET_RANK = "target_rank"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e3e2de"


def header(title: str) -> None:
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


def norm_text(s: str) -> str:
    """종목명·기사 텍스트 공통 정규화(KRX 종목명엔 '&'가 없어서 양쪽에서 지움)."""
    return s.replace("&", "").replace("㈜", "").replace("(주)", "").lower()


# ===========================================================================
# 평가 함수 (018과 동일)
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


def monthly_long_short(months, pred, actual, q: float = 0.1) -> pd.Series:
    tmp = pd.DataFrame({
        "month": np.asarray(months),
        "pred": np.asarray(pred, dtype=float),
        "actual": np.asarray(actual, dtype=float),
    }).dropna()
    tmp["pct"] = tmp.groupby("month")["pred"].rank(pct=True)
    top = tmp[tmp["pct"] > 1 - q].groupby("month")["actual"].mean()
    bottom = tmp[tmp["pct"] <= q].groupby("month")["actual"].mean()
    return (top - bottom).dropna()


# ===========================================================================
# 단계 1: 기사 ↔ 종목 연결표 (기사 단위)
# ===========================================================================

def build_alias(min_len: int, allow_short: set) -> dict:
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
            if len(n) < min_len and n not in allow_short:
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


def build_pattern(names, strict_suffix: bool) -> str:
    trie: dict = {}
    for name in names:
        node = trie
        for ch in name:
            node = node.setdefault(ch, {})
        node[""] = {}
    suffix = r"(?=(?:" + "|".join(PARTICLES) + r")?(?![0-9A-Za-z가-힣]))" if strict_suffix else ""
    return r"(?<![0-9A-Za-z가-힣])" + _trie_regex(trie) + suffix


_P1 = _P2 = None
_A1: dict = {}
_A2: dict = {}
_CODE_INDEX: dict = {}


def _init_worker(p1: str, a1: dict, p2: str, a2: dict, code_index: dict) -> None:
    global _P1, _P2, _A1, _A2, _CODE_INDEX
    _P1, _P2 = re.compile(p1), re.compile(p2)
    _A1, _A2, _CODE_INDEX = a1, a2, code_index


def _find_names(text: str, month_alias: dict, pattern, check_ascii: bool) -> set:
    found = set()
    for m in pattern.finditer(text):
        name = m.group(0)
        if name not in month_alias:
            continue
        if check_ascii and name[-1].isascii() and ASCII_CONT.match(text, m.end()):
            continue
        found.add(name)
    return found


def process_day(args):
    di, path_str = args
    path = Path(path_str)
    date = path.name.removesuffix(".csv.gz").replace("bigkinds_", "")
    month = date[:7]
    d = pd.read_csv(path, usecols=["제목", "본문", "기관", "분석제외 여부"], dtype=str,
                    keep_default_na=False, encoding="utf-8-sig")
    # PREPROCESSING.md 1~4·6번 (016 임베딩과 같은 필터 → 행 순서가 임베딩 행과 대응)
    d = d[(d["제목"].str.strip() != "") & (d["본문"].str.strip() != "")]
    d = d[d["분석제외 여부"].str.strip() == ""]
    d = d.drop_duplicates(["제목", "본문"])
    vc = d["제목"].value_counts()
    bad = vc[(vc >= 10) & (vc >= 0.01 * len(d))].index
    d = d[~d["제목"].isin(bad)]

    ma1 = {n: bm[month] for n, bm in _A1.items() if month in bm}
    ma2 = {n: bm[month] for n, bm in _A2.items() if month in bm}
    r1, c1, f1, r2, c2, f2 = [], [], [], [], [], []
    for i, (title, body, org) in enumerate(zip(d["제목"].tolist(), d["본문"].tolist(), d["기관"].tolist())):
        tn, bn = norm_text(title), norm_text(body)
        orgn = [norm_text(t.strip()) for t in org.split(",")]

        # v1: 제목 ∪ 기관 태그 ∪ 본문, 느슨한 이름 규칙
        fl: dict = {}
        for n in _find_names(tn, ma1, _P1, False):
            fl[ma1[n]] = fl.get(ma1[n], 0) | FLAG_T
        for n in {n for n in orgn if n in ma1}:
            fl[ma1[n]] = fl.get(ma1[n], 0) | FLAG_O
        for n in _find_names(bn, ma1, _P1, False):
            fl[ma1[n]] = fl.get(ma1[n], 0) | FLAG_B
        for c, f in fl.items():
            r1.append(i)
            c1.append(_CODE_INDEX[c])
            f1.append(f)

        # v2: 제목 ∪ 기관 태그, 엄격한 이름 규칙 + 시황 키워드·바이라인·나열 기사 처리
        if any(k in tn for k in MARKET_REPORT_KEYWORDS):
            continue
        t_codes = {ma2[n] for n in _find_names(BROKER_TAIL.sub("", tn), ma2, _P2, True)}
        o_codes = {ma2[n] for n in orgn if n in ma2}
        core = t_codes | o_codes
        if not core or len(core) >= MAX_CODES_PER_ARTICLE:
            continue
        for c in core:
            r2.append(i)
            c2.append(_CODE_INDEX[c])
            f2.append((FLAG_T if c in t_codes else 0) | (FLAG_O if c in o_codes else 0))
    arr = lambda x, dt: np.asarray(x, dtype=dt)
    return (di, len(d), (arr(r1, np.int32), arr(c1, np.int16), arr(f1, np.uint8)),
            (arr(r2, np.int32), arr(c2, np.int16), arr(f2, np.uint8)))


def stage_links() -> None:
    header("[links] 기사 ↔ 종목 연결표 (기사 단위, v1·v2)")
    if (FEATURES_DIR / "links_v2.npz").exists():
        print("이미 존재 -> features/links_*.npz (다시 만들려면 파일 삭제)")
        return
    FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    files = sorted(
        p for p in NEWS_DIR.glob("bigkinds_*.csv.gz")
        if MONTH_START <= p.name.removesuffix(".csv.gz").replace("bigkinds_", "")[:7] <= MONTH_END
    )
    days = [p.name.removesuffix(".csv.gz").replace("bigkinds_", "") for p in files]
    alias1 = build_alias(MIN_NAME_LEN_V1, set())
    alias2 = build_alias(MIN_NAME_LEN_V2, ALLOW_SHORT_V2)
    codes = sorted({c for a in (alias1, alias2) for bm in a.values() for c in bm.values()})
    code_index = {c: i for i, c in enumerate(codes)}
    print(f"기사 파일 {len(files)}개, 종목명 v1 {len(alias1)}개 / v2 {len(alias2)}개, 종목 {len(codes)}개")

    day_n = np.zeros(len(files), dtype=np.int64)
    acc = {"v1": [[], [], [], []], "v2": [[], [], [], []]}
    init = (build_pattern(alias1, False), alias1, build_pattern(alias2, True), alias2, code_index)
    with ProcessPoolExecutor(max_workers=N_WORKERS, initializer=_init_worker, initargs=init) as pool:
        for di, n, l1, l2 in tqdm(pool.map(process_day, list(enumerate(map(str, files))), chunksize=8),
                                  total=len(files), desc="news files"):
            day_n[di] = n
            for key, (r, c, f) in (("v1", l1), ("v2", l2)):
                acc[key][0].append(np.full(len(r), di, dtype=np.int16))
                acc[key][1].append(r)
                acc[key][2].append(c)
                acc[key][3].append(f)
    # 완료 표지인 links_v2.npz를 맨 마지막에 저장(중간에 끊기면 다음 실행에서 다시 만듦)
    pd.DataFrame({"date": days, "n_filtered": day_n}).to_csv(FEATURES_DIR / "days.csv", index=False)
    pd.Series(codes, name="code").to_csv(FEATURES_DIR / "codes.csv", index=False)
    for key, (dd, rr, cc, ff) in acc.items():
        np.savez_compressed(FEATURES_DIR / f"links_{key}.npz", day=np.concatenate(dd), row=np.concatenate(rr),
                            code=np.concatenate(cc), flag=np.concatenate(ff))
        print(f"{key}: 연결 {sum(len(x) for x in rr):,}건")
    print(f"저장 완료 -> {FEATURES_DIR}")


# ===========================================================================
# 단계 2: 베이스라인 feature 패널 (006, 018과 동일 정의)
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
    header("[panel] 베이스라인 feature 패널")
    path = FEATURES_DIR / "panel.csv.gz"
    if path.exists():
        print(f"이미 존재 -> {path}")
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
    panel = panel[["month", "code"] + BASE_FEATURES + [TARGET]]
    FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    panel.to_csv(path, index=False)
    print(f"저장 완료 -> {path}, 행수={len(panel)}")


def load_panel() -> pd.DataFrame:
    df = pd.read_csv(FEATURES_DIR / "panel.csv.gz", dtype={"month": str, "code": str})
    df[TARGET_RANK] = df.groupby("month")[TARGET].rank(pct=True) - 0.5
    pct = df.groupby("month")["log_mktcap"].rank(pct=True)
    df["size_t"] = pd.cut(pct, [0, 1 / 3, 2 / 3, 1.0], labels=[0, 1, 2], include_lowest=True).astype(float).fillna(1).astype(int)
    return df


# ===========================================================================
# 단계 3: 연결된 기사의 임베딩·감성 추출 (016 캐시 사용)
# ===========================================================================

def emb_path(date: str) -> Path:
    for suffix in (".csv.npz", ".npz"):
        p = EMB_DIR / f"emb_{date}{suffix}"
        if p.exists():
            return p
    raise FileNotFoundError(f"임베딩 캐시 없음: {date}")


def _filtered_texts(date: str, n: int) -> list:
    """016과 같은 방식으로 필터링한 그 날 기사 텍스트 앞 n개(정렬·감성 머리 검증용)."""
    d = pd.read_csv(NEWS_DIR / f"bigkinds_{date}.csv.gz", usecols=["제목", "본문", "분석제외 여부"], dtype=str,
                    keep_default_na=False, encoding="utf-8-sig")
    d = d[(d["제목"].str.strip() != "") & (d["본문"].str.strip() != "")]
    d = d[d["분석제외 여부"].str.strip() == ""]
    d = d.drop_duplicates(["제목", "본문"])
    vc = d["제목"].value_counts()
    d = d[~d["제목"].isin(vc[(vc >= 10) & (vc >= 0.01 * len(d))].index)]
    text = d["제목"].str.strip() + ". " + d["본문"].str.slice(0, 200).str.replace(r"\s+", " ", regex=True)
    return text.tolist()[:n]


def stage_embed() -> None:
    header("[embed] 연결된 기사 임베딩·감성 추출")
    keys_path, emb_out, sent_out = (FEATURES_DIR / "article_keys.npy", FEATURES_DIR / "article_emb.npy",
                                    FEATURES_DIR / "article_sent.npy")
    if keys_path.exists() and emb_out.exists() and sent_out.exists():
        print("이미 존재 -> features/article_*.npy")
        return
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    days = pd.read_csv(FEATURES_DIR / "days.csv")
    parts = []
    for key in ("v1", "v2"):
        z = np.load(FEATURES_DIR / f"links_{key}.npz")
        parts.append(z["day"].astype(np.int64) * ROW_KEY + z["row"].astype(np.int64))
    uniq = np.unique(np.concatenate(parts))
    n_art = len(uniq)
    day_of, row_of = uniq // ROW_KEY, uniq % ROW_KEY
    starts = np.r_[0, np.flatnonzero(np.diff(day_of)) + 1]
    ends = np.r_[starts[1:], n_art]
    print(f"고유 연결 기사 {n_art:,}건, 날짜 {len(starts)}일")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(SENT_MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(SENT_MODEL).eval().to(device)
    assert getattr(model.bert, "pooler", None) is not None, "pooler가 없어 CLS에서 감성 계산 불가"
    pooler_dense, classifier = model.bert.pooler.dense, model.classifier
    id2label = {int(k): str(v).lower() for k, v in model.config.id2label.items()}
    print("감성 모델 라벨:", id2label)

    def head_probs(cls_np: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            x = torch.from_numpy(cls_np).to(device)
            return torch.softmax(classifier(torch.tanh(pooler_dense(x))), dim=-1).cpu().numpy()

    # 검증: (1) 저장된 임베딩이 이 파일의 기사 순서와 같은지 (2) CLS에 pooler+classifier를 적용한 값이 전체 모델 결과와 같은지
    check_date = "2010-03-10"
    texts = _filtered_texts(check_date, 64)
    cls = np.load(emb_path(check_date))["embeddings"][:len(texts)]
    enc = tokenizer(texts, padding=True, truncation=True, max_length=256, return_tensors="pt").to(device)
    with torch.no_grad():
        full = torch.softmax(model(**enc).logits, dim=-1).cpu().numpy()
    diff = float(np.abs(full - head_probs(cls)).max())
    print(f"검증 {check_date}: 전체 모델 vs CLS+머리 확률 최대 차이 = {diff:.2e}")
    assert diff < 1e-2, "임베딩 행 순서가 기사와 안 맞거나 CLS 정의가 다름 → 정렬 가정 재확인 필요"

    E = np.lib.format.open_memmap(emb_out, mode="w+", dtype=np.float16, shape=(n_art, EMB_DIM))
    S = np.zeros((n_art, len(id2label)), dtype=np.float32)

    def load(k: int):
        di = int(day_of[starts[k]])
        z = np.load(emb_path(days.loc[di, "date"]))["embeddings"]
        if z.shape[0] != int(days.loc[di, "n_filtered"]):
            raise ValueError(f"{days.loc[di, 'date']}: 임베딩 {z.shape[0]}행 ≠ 필터링 기사 {days.loc[di, 'n_filtered']}건")
        return k, z[row_of[starts[k]:ends[k]]]

    with ThreadPoolExecutor(max_workers=16) as pool:
        for chunk_start in tqdm(range(0, len(starts), 64), desc="embeddings"):
            for k, emb in pool.map(load, range(chunk_start, min(chunk_start + 64, len(starts)))):
                sl = slice(starts[k], ends[k])
                E[sl] = emb.astype(np.float16)
                S[sl] = head_probs(emb.astype(np.float32))
    E.flush()
    np.save(keys_path, uniq)
    np.save(sent_out, S)
    (FEATURES_DIR / "sent_labels.txt").write_text("\n".join(f"{k}\t{v}" for k, v in sorted(id2label.items())))
    print(f"저장 완료 -> {emb_out} ({n_art:,} × {EMB_DIM}, float16), {sent_out}")


# ===========================================================================
# 단계 4: 뉴스 feature 구성 + 어텐션 풀링 + walk-forward CV
# ===========================================================================

def _method_links(method: str, v1: dict, v2: dict):
    if method == "v1":
        return v1["day"], v1["row"], v1["code"], v1["flag"]
    flag = v2["flag"]
    ok = np.ones(len(flag), dtype=bool) if method == "v2" else ((flag & FLAG_O) > 0) & ((flag & FLAG_T) == 0)
    return v2["day"][ok], v2["row"][ok], v2["code"][ok], flag[ok]


def build_news_state(panel: pd.DataFrame, method: str, ctx: dict) -> dict:
    """방식별 종목×월 기사 집합, A·B feature(패널 행 정렬), 어텐션용 기사 id 행렬."""
    day, row, code, flag = _method_links(method, ctx["v1"], ctx["v2"])
    aid = np.searchsorted(ctx["keys"], day.astype(np.int64) * ROW_KEY + row.astype(np.int64))
    t = pd.DataFrame({"month": ctx["day_month"][day], "code": ctx["codes"][code], "aid": aid,
                      "pri": np.where((flag & FLAG_T) > 0, 0, 1)})   # 상한을 넘으면 제목 매칭 기사(0)를 먼저 채움
    t["s"] = ctx["sent_score"][aid]
    t["neg"] = ctx["neg_flag"][aid]

    agg = t.groupby(["month", "code"]).agg(n=("aid", "size"), sent=("s", "mean"), neg=("neg", "mean")).reset_index()
    m = panel[["month", "code"]].merge(agg, on=["month", "code"], how="left")
    n = m["n"].fillna(0).to_numpy()
    total = panel["month"].map(ctx["month_total"]).to_numpy()
    feats = pd.DataFrame({
        f"{method}_cnt": np.log1p(n / total * 1e4),
        f"{method}_sent": m["sent"].to_numpy(),
        f"{method}_neg": m["neg"].to_numpy(),
    })

    # 어텐션용: 종목×월당 최대 K개 기사를 id 행렬로(제목 매칭 우선, 같은 우선순위 안에서는 고정 시드 무작위)
    rng = np.random.default_rng(SEED)
    t["sm"] = t.groupby(["month", "code"], sort=True).ngroup()
    t["r"] = rng.random(len(t))
    t = t.sort_values(["sm", "pri", "r"])
    t["rk"] = t.groupby("sm").cumcount()
    t = t[t["rk"] < ATT_MAX_ARTICLES]
    n_sm = int(t["sm"].max()) + 1
    ids = np.full((n_sm, ATT_MAX_ARTICLES), -1, dtype=np.int64)
    ids[t["sm"].to_numpy(), t["rk"].to_numpy()] = t["aid"].to_numpy()
    sm_key = t.drop_duplicates("sm").set_index("sm")[["month", "code"]].sort_index()
    pidx = pd.MultiIndex.from_frame(panel[["month", "code"]]).get_indexer(pd.MultiIndex.from_frame(sm_key))
    return {"feats": feats, "has_news": n > 0, "ids": ids, "sm_month": sm_key["month"].to_numpy(), "pidx": pidx}


def make_attention_net(torch):
    nn = torch.nn

    class AttnPool(nn.Module):
        def __init__(self, d=EMB_DIM, h=32, out=ATT_DIM):
            super().__init__()
            self.score = nn.Sequential(nn.Linear(d, h), nn.Tanh(), nn.Linear(h, 1))
            self.proj = nn.Linear(d, out)
            self.head = nn.Linear(out, 1)

        def encode(self, x, mask):
            s = self.score(x).squeeze(-1).masked_fill(~mask, -1e9)
            a = torch.softmax(s, dim=1)
            return torch.tanh(self.proj((a.unsqueeze(-1) * x).sum(1)))

        def forward(self, x, mask):
            return self.head(self.encode(x, mask)).squeeze(-1)

    return AttnPool()


def attention_features(state: dict, E: np.ndarray, target: np.ndarray, cut_month: str, n_panel: int, device) -> np.ndarray:
    """cut_month까지의 train만으로 어텐션 풀링을 학습하고, 모든 종목×월의 8차원 값을 (n_panel, 8)로 반환."""
    import torch
    torch.manual_seed(SEED)
    pidx, sm_month, ids = state["pidx"], state["sm_month"], state["ids"]
    valid = pidx >= 0
    y_all = np.full(len(pidx), np.nan)
    y_all[valid] = target[pidx[valid]]
    train = np.flatnonzero(valid & (sm_month <= cut_month) & np.isfinite(y_all))
    months_u = np.unique(sm_month[train])
    monitor_from = months_u[max(len(months_u) - 12, 0)]     # train 마지막 12개월은 조기종료 감시용
    fit_idx = train[sm_month[train] < monitor_from]
    mon_idx = train[sm_month[train] >= monitor_from]

    net = make_attention_net(torch).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=ATT_LR, weight_decay=ATT_WD)

    counts = (ids >= 0).sum(axis=1)     # 종목×월별 어텐션에 쓰는 기사 수(왼쪽부터 채워져 있음)

    def batch(idx):
        b = ids[idx]
        b = b[:, :max(int((b >= 0).sum(axis=1).max()), 1)]     # 이 배치에서 가장 긴 집합 길이까지만 사용(패딩 낭비 방지)
        mask = b >= 0
        x = torch.from_numpy(np.asarray(E[np.where(mask, b, 0)], dtype=np.float32)).to(device)
        return x, torch.from_numpy(mask).to(device)

    def mean_loss(idx):
        net.eval()
        idx = idx[np.argsort(counts[idx], kind="stable")]       # 길이가 비슷한 집합끼리 한 배치로
        tot = 0.0
        with torch.no_grad():
            for i in range(0, len(idx), ATT_BATCH):
                sub = idx[i:i + ATT_BATCH]
                x, mask = batch(sub)
                y = torch.from_numpy(y_all[sub].astype(np.float32)).to(device)
                tot += float(((net(x, mask) - y) ** 2).sum())
        return tot / max(len(idx), 1)

    rng = np.random.default_rng(SEED)
    best, best_state, bad = np.inf, None, 0
    for _ in range(ATT_EPOCHS):
        net.train()
        perm = rng.permutation(fit_idx)
        order = perm[np.argsort(counts[perm], kind="stable")]   # 길이 순으로 묶어 배치를 만들고 배치 순서만 섞음
        batches = [order[i:i + ATT_BATCH] for i in range(0, len(order), ATT_BATCH)]
        for bi in rng.permutation(len(batches)):
            sub = batches[bi]
            x, mask = batch(sub)
            y = torch.from_numpy(y_all[sub].astype(np.float32)).to(device)
            loss = ((net(x, mask) - y) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        mon = mean_loss(mon_idx)
        if mon < best - 1e-6:
            best, bad = mon, 0
            best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= ATT_PATIENCE:
                break
    net.load_state_dict(best_state)
    net.eval()
    out = np.full((n_panel, ATT_DIM), np.nan, dtype=np.float32)
    with torch.no_grad():
        order_all = np.argsort(counts, kind="stable")
        for i in range(0, len(order_all), ATT_BATCH):
            sub = order_all[i:i + ATT_BATCH]
            x, mask = batch(sub)
            z = net.encode(x, mask).cpu().numpy()
            ok = valid[sub]
            out[pidx[sub][ok]] = z[ok]
    return out


def fit_predict(X_tr, y_tr, X_te) -> np.ndarray:
    model = xgb.XGBRegressor(n_estimators=N_TREES, max_depth=DEPTH, learning_rate=LR,
                             n_jobs=N_CORES, missing=np.nan, random_state=SEED)
    model.fit(X_tr, y_tr)
    return np.asarray(model.predict(X_te), dtype=float)


def stage_cv() -> None:
    header("[cv] walk-forward CV (베이스라인 + 뉴스 9 + placebo 9)")
    import torch
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    panel = load_panel()
    n_panel = len(panel)
    days = pd.read_csv(FEATURES_DIR / "days.csv")
    codes = pd.read_csv(FEATURES_DIR / "codes.csv", dtype=str)["code"].to_numpy()
    S = np.load(FEATURES_DIR / "article_sent.npy")
    labels = dict(line.split("\t") for line in (FEATURES_DIR / "sent_labels.txt").read_text().splitlines())
    pos = next(int(k) for k, v in labels.items() if "pos" in v)
    neg = next(int(k) for k, v in labels.items() if "neg" in v)
    ctx = {
        "v1": dict(np.load(FEATURES_DIR / "links_v1.npz")), "v2": dict(np.load(FEATURES_DIR / "links_v2.npz")),
        "keys": np.load(FEATURES_DIR / "article_keys.npy"), "codes": codes,
        "day_month": days["date"].str[:7].to_numpy(),
        "month_total": days.groupby(days["date"].str[:7])["n_filtered"].sum().to_dict(),
        "sent_score": (S[:, pos] - S[:, neg]).astype(np.float32),
        "neg_flag": (S.argmax(axis=1) == neg).astype(np.float32),
    }
    E = np.load(FEATURES_DIR / "article_emb.npy", mmap_mode="r")
    state = {m: build_news_state(panel, m, ctx) for m in METHODS}
    for m in METHODS:
        print(f"{m}: 뉴스 있는 종목×월 {state[m]['has_news'].sum():,} / {n_panel:,} "
              f"({state[m]['has_news'].mean():.1%}), 어텐션 학습용 집합 {len(state[m]['pidx']):,}")

    X_base = panel[BASE_FEATURES].to_numpy(dtype=np.float32)
    months_arr = panel["month"].to_numpy()
    actual = panel[TARGET].to_numpy()
    y_rank = panel[TARGET_RANK].to_numpy()
    target_for_att = y_rank
    group_idx = list(panel.groupby(["month", "size_t"]).indices.values())

    rows = []
    for year in tqdm(CV_YEARS, desc="cv fold"):
        tr = months_arr <= f"{year - 1}-12"
        te = np.char.startswith(months_arr.astype(str), str(year))
        te_months, te_actual = months_arr[te], actual[te]

        blocks = {}           # 방식별 뉴스 feature 블록(열 이름 → 값)
        for m in METHODS:
            att = attention_features(state[m], E, target_for_att, f"{year - 1}-12", n_panel, device)
            cols = {c: state[m]["feats"][c].to_numpy(dtype=np.float32) for c in state[m]["feats"]}
            for j in range(ATT_DIM):
                cols[f"{m}_att{j + 1}"] = att[:, j]
            blocks[m] = cols

        rng = np.random.default_rng(SEED + year)
        placebo = {}
        for m in METHODS:     # 같은 달·같은 시총 3분위 안에서 뉴스 블록 전체를 종목 사이에 섞음
            perm = np.arange(n_panel)
            for g in group_idx:
                perm[g] = rng.permutation(g)
            placebo[m] = {c: v[perm] for c, v in blocks[m].items()}

        def evaluate(name: str, pred: np.ndarray, cov_mask: np.ndarray | None = None) -> None:
            ic = monthly_ic(te_months, pred, te_actual)
            ls = monthly_long_short(te_months, pred, te_actual)
            ic_cov = monthly_ic(te_months[cov_mask], pred[cov_mask], te_actual[cov_mask]) if cov_mask is not None else None
            for month in ic.index:
                rows.append({"model": name, "month": month, "ic": ic[month], "ls": ls.get(month, np.nan),
                             "ic_cov": np.nan if ic_cov is None else ic_cov.get(month, np.nan)})

        pred_base = fit_predict(X_base[tr], y_rank[tr], X_base[te])
        evaluate("base", pred_base)
        for m in METHODS:     # 베이스라인의 "뉴스 있는 종목" 부분 표본 IC (뉴스 모델과 같은 표본으로 비교)
            ic_cov = monthly_ic(te_months[state[m]["has_news"][te]], pred_base[state[m]["has_news"][te]],
                                te_actual[state[m]["has_news"][te]])
            for month, v in ic_cov.items():
                rows.append({"model": f"base@{m}", "month": month, "ic": np.nan, "ls": np.nan, "ic_cov": v})

        for m in METHODS:
            cov = state[m]["has_news"][te]
            stage_cols = {
                "A": [f"{m}_cnt"],
                "B": [f"{m}_cnt", f"{m}_sent", f"{m}_neg"],
                "C": [f"{m}_cnt"] + [f"{m}_att{j + 1}" for j in range(ATT_DIM)],
            }
            for s in STAGES:
                for suffix, src in (("", blocks[m]), ("_placebo", placebo[m])):
                    X = np.column_stack([X_base] + [src[c] for c in stage_cols[s]])
                    pred = fit_predict(X[tr], y_rank[tr], X[te])
                    evaluate(f"{m}_{s}{suffix}", pred, cov)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(RESULTS_DIR / "cv_monthly.csv", index=False)
    print(f"저장 완료 -> {RESULTS_DIR}/cv_monthly.csv")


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


def _paired(tbl: pd.DataFrame, a: str, b: str):
    """(b − a)의 월별 paired 평균, 표준오차, t, 개선된 월 비율."""
    d = (tbl[b] - tbl[a]).dropna()
    se = d.std() / np.sqrt(len(d)) if len(d) > 1 else np.nan
    return d.mean(), se, d.mean() / se, (d > 0).mean()


def stage_report() -> None:
    header("[report] 9개 모델 요약")
    cv = pd.read_csv(RESULTS_DIR / "cv_monthly.csv", dtype={"month": str})
    ic = cv.pivot_table(index="month", columns="model", values="ic")
    icc = cv.pivot_table(index="month", columns="model", values="ic_cov")
    yearly = ic.groupby(ic.index.str[:4]).mean()

    rows = []
    for m in METHODS:
        for s in STAGES:
            name, pl = f"{m}_{s}", f"{m}_{s}_placebo"
            d, se, t, up = _paired(ic, "base", name)
            pd_, pse, pt, _ = _paired(ic, "base", pl)
            nd, nse, nt, nup = _paired(ic, pl, name)
            cd, cse, ct, _ = _paired(icc, f"base@{m}", name)
            rows.append({
                "method": m, "stage": s, "model": name, "cv_ic": ic[name].mean(),
                "delta_vs_base": d, "delta_se": se, "delta_t": t, "months_up": up,
                "years_up": ((yearly[name] - yearly["base"]) > 0).mean(),
                "placebo_delta": pd_, "placebo_t": pt,
                "news_vs_placebo": nd, "news_vs_placebo_se": nse, "news_vs_placebo_t": nt,
                "covered_delta": cd, "covered_se": cse, "covered_t": ct,
                "pass_rule": bool(t >= T_THRESHOLD and nt >= T_THRESHOLD),
            })
    summary = pd.DataFrame(rows)
    summary.insert(3, "base_ic", ic["base"].mean())
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    summary.to_csv(RESULTS_DIR / "summary.csv", index=False)
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"\n채택 기준: 베이스라인 대비 t ≥ {T_THRESHOLD} 이고 placebo 대비 t ≥ {T_THRESHOLD} → "
          f"통과 {int(summary['pass_rule'].sum())}개 / 9개")

    ko = _setup_korean_font()
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    mlabel = METHOD_LABEL if ko else METHOD_LABEL_EN
    slabel = STAGE_LABEL if ko else STAGE_LABEL_EN

    def grouped(val: str, se: str, tcol: str, title: str, ylabel: str, fname: str, placebo_col: str | None = None):
        fig, ax = plt.subplots(figsize=(10.5, 5.4))
        fig.patch.set_facecolor("white")
        width = 0.26
        for si, s in enumerate(STAGES):
            xs, vals, ses, ts, pls = [], [], [], [], []
            for gi, m in enumerate(METHODS):
                r = summary[(summary["method"] == m) & (summary["stage"] == s)].iloc[0]
                xs.append(gi + (si - 1) * (width + 0.03))
                vals.append(r[val]); ses.append(r[se]); ts.append(r[tcol])
                if placebo_col:
                    pls.append(r[placebo_col])
            ax.bar(xs, vals, width, color=STAGE_COLORS[s], label=slabel[s])
            ax.errorbar(xs, vals, yerr=1.96 * np.asarray(ses), fmt="none", ecolor=INK, capsize=3, lw=1)
            for x, v, e, t in zip(xs, vals, ses, ts):
                ax.text(x, v + (1.96 * e + 0.0004 if v >= 0 else -(1.96 * e + 0.0004)), f"t={t:.1f}",
                        ha="center", va="bottom" if v >= 0 else "top", fontsize=8, color=INK)
            if placebo_col:
                ax.scatter(xs, pls, marker="D", s=36, facecolor="white", edgecolor=INK, zorder=5,
                           label="placebo" if si == 0 else None)
        ax.axhline(0, color=INK2, lw=1)
        ax.set_xticks(range(len(METHODS)), [mlabel[m] for m in METHODS], fontsize=10)
        ax.set_ylabel(ylabel, color=INK2)
        ax.set_title(title, loc="left", fontsize=13, color=INK)
        ax.legend(frameon=False, fontsize=9, loc="upper right")
        ax.set_facecolor("white")
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.spines["left"].set_color(GRID)
        ax.spines["bottom"].set_color(INK2)
        ax.tick_params(colors=INK2)
        fig.tight_layout()
        fig.savefig(IMAGES_DIR / fname, dpi=200)
        plt.close(fig)

    grouped("delta_vs_base", "delta_se", "delta_t",
            "뉴스 feature 추가 효과: 베이스라인(006) 대비 ΔRank IC (CV 2009-2021, 95% CI)" if ko
            else "News effect: ΔRank IC vs baseline (006), CV 2009-2021, 95% CI",
            "ΔRank IC (뉴스 모델 − 베이스라인)" if ko else "ΔRank IC (news − baseline)",
            "delta_vs_base.png", placebo_col="placebo_delta")
    grouped("news_vs_placebo", "news_vs_placebo_se", "news_vs_placebo_t",
            "뉴스 vs placebo: 같은 달·시총 구간 안에서 섞은 뉴스 대비 ΔRank IC" if ko
            else "News vs placebo (shuffled within month × size tercile)",
            "ΔRank IC (뉴스 모델 − placebo)" if ko else "ΔRank IC (news − placebo)", "news_vs_placebo.png")
    grouped("covered_delta", "covered_se", "covered_t",
            "뉴스가 있는 종목만의 ΔRank IC (같은 표본에서 베이스라인 대비)" if ko
            else "ΔRank IC on stocks with news only (same subset, vs baseline)",
            "ΔRank IC (뉴스 있는 종목 표본)" if ko else "ΔRank IC (covered subset)", "covered_subset_delta.png")
    plot_monthly_ic(ic, ko, mlabel, slabel)
    print(f"이미지 저장 완료 -> {IMAGES_DIR}")


def plot_monthly_ic(ic: pd.DataFrame, ko, mlabel: dict, slabel: dict) -> None:
    """모델별 월별 예측 IC 시계열. 3(매칭 방식) × 3(입력 단계) 패널마다 해당 모델과 베이스라인을 겹쳐 그린다.
    가는 선은 월별 IC, 굵은 선은 최근 12개월 이동평균. 월별 값은 results/monthly_ic_by_model.csv에도 저장."""
    names = ["base"] + [f"{m}_{s}" for m in METHODS for s in STAGES]
    ic[names].rename_axis("month").to_csv(RESULTS_DIR / "monthly_ic_by_model.csv")
    x = pd.to_datetime(ic.index, format="%Y-%m")
    base_roll = ic["base"].rolling(12, min_periods=12).mean()
    base_color = "#8a8985"

    fig, axes = plt.subplots(len(METHODS), len(STAGES), figsize=(18, 10.5), sharex=True, sharey=True)
    fig.patch.set_facecolor("white")
    for i, m in enumerate(METHODS):
        for j, s in enumerate(STAGES):
            ax, name = axes[i, j], f"{m}_{s}"
            ax.plot(x, ic["base"], color=base_color, lw=0.8, alpha=0.55,
                    label="baseline 월별 IC" if ko else "baseline, monthly")
            ax.plot(x, ic[name], color=STAGE_COLORS[s], lw=0.8, alpha=0.55,
                    label="뉴스 모델 월별 IC" if ko else "news model, monthly")
            ax.plot(x, base_roll, color=base_color, lw=2.2,
                    label="baseline 12개월 평균" if ko else "baseline, 12m mean")
            ax.plot(x, ic[name].rolling(12, min_periods=12).mean(), color=STAGE_COLORS[s], lw=2.2,
                    label="뉴스 모델 12개월 평균" if ko else "news model, 12m mean")
            ax.axhline(0, color=INK2, lw=1)
            ax.set_title(f"{mlabel[m]} · {slabel[s]}\n"
                         + (f"평균 IC {ic[name].mean():.4f} (baseline {ic['base'].mean():.4f})" if ko
                            else f"mean IC {ic[name].mean():.4f} (baseline {ic['base'].mean():.4f})"),
                         loc="left", fontsize=10, color=INK)
            ax.set_facecolor("white")
            ax.grid(axis="y", color=GRID, lw=0.8)
            ax.set_axisbelow(True)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            ax.spines["left"].set_color(GRID)
            ax.spines["bottom"].set_color(INK2)
            ax.tick_params(colors=INK2, labelsize=8.5)
        axes[i, 0].set_ylabel("월별 Rank IC" if ko else "Monthly Rank IC", color=INK2)
    for j, s in enumerate(STAGES):   # 단계마다 색이 달라 열별로 범례를 둠
        axes[0, j].legend(frameon=False, fontsize=8, ncol=2, loc="lower left")
    fig.suptitle("모델별 월별 예측 Rank IC (walk-forward CV 2009-2021, 156개월)" if ko
                 else "Monthly Rank IC by model (walk-forward CV 2009-2021, 156 months)",
                 x=0.01, ha="left", fontsize=14, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(IMAGES_DIR / "monthly_ic_by_model.png", dpi=180)
    plt.close(fig)


# ===========================================================================
# main
# ===========================================================================

STEPS = {"links": stage_links, "panel": stage_panel, "embed": stage_embed, "cv": stage_cv, "report": stage_report}


def main() -> None:
    chosen = [a for a in sys.argv[1:] if a in STEPS] or list(STEPS)
    for name in STEPS:
        if name in chosen:
            STEPS[name]()


if __name__ == "__main__":
    main()
