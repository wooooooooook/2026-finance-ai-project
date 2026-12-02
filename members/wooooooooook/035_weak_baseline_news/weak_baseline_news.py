"""
weak_baseline_news.py: 035 실험 — 약한 baseline(5개 가격 기반 특성)에서 뉴스의 증분 Rank IC가 나타나는지, 예측
기간(1, 5, 21거래일)에 따라 달라지는지 확인한다. 034의 강한 baseline(31개)에서 증분이 없었던 이유가 baseline이
강해서인지 뉴스 feature가 약해서인지 구분하려는 탐색 실험이다.

약한 baseline 5개: beta_252, log_mcap, mom_12_1, rev_21, vol_60. 타깃, 공통 표본, 학습 경계, CV, XGBoost 설정은
034와 같고 placebo는 하지 않는다. 행 단위 예측값을 저장해 036에서 재사용한다.

뉴스 입력은 두 가지다 (--news 옵션). 결과는 서로 다른 폴더에 저장되어 섞이지 않는다.
  --news sent (기본): 026의 KR-FinBert-SC 감성 확률 3개 + 기사 수 (최근 5거래일). 결과: results/, images/
  --news mlp        : 최근 5거래일 기사의 KF-DeBERTa(kakaobank/kf-deberta-base) 임베딩 평균(768차원, 인코더 고정)을
                      768-8-8-1 MLP에 넣어 얻은 점수 + 기사 수. 결과: results_mlp/, images_mlp/
                      MLP는 예측 기간 h마다 해당 타깃으로 학습하며, y년의 점수는 y−1년 말까지 확정된 행으로
                      학습한 MLP로만 만든다(XGBoost 학습 구간의 점수도 모두 out-of-sample).

뉴스 집계 창은 --window로 바꾼다(--news mlp에서만).
  --window td5 (기본): 거래일 t까지 최근 5거래일에 배정된 기사
  --window cal4      : 거래일 t의 기사 날짜 t−4 ~ t−1(달력일 4일, 당일 제외). 주말·휴일의 기사도 달력 기준으로 센다.
                       030의 날짜별 임베딩(emb_day)에서 새로 집계하며 임베딩은 다시 계산하지 않는다.
                       결과: results_mlp_cal4/, images_mlp_cal4/

저장 결과를 데이터로 읽는다(034의 targets.npz는 쓰지 않고 가격에서 다시 계산).
  - 026_news_sent_daily_5d/features: panel.npz, news_5d.csv.gz, news_5d_totals.csv
  - 030_news_kfdeberta_mlp_5d/features: news_5d_emb.npy, news_5d_index.csv.gz, news_5d_totals.csv (--news mlp)
  - 034_news_horizon/results: summary.csv, cv_daily.csv (비교용)

실행 순서 (단계별 캐시, 끝난 단계는 건너뜀):
  feature : beta_252, vol_60, 예측 기간별 타깃, 공통 표본, 패널 변수와의 정의 일치 확인 (두 방식이 공유)
  mlp     : (--news mlp) 예측 기간 × 연도별 MLP 점수 (이어서 실행)
  cv      : 모델 2개 × 기간 3개 × 연도 13개 = 78회 학습, 행 단위 예측값 저장 (이어서 실행)
  report  : 증분, 기간 사이의 차이, 034와의 비교

2001-01 ~ 2021-12만 사용한다.

사용법 (프로젝트 루트에서):
    uv run python members/wooooooooook/035_weak_baseline_news/weak_baseline_news.py
    uv run python members/wooooooooook/035_weak_baseline_news/weak_baseline_news.py --news mlp
    uv run python members/wooooooooook/035_weak_baseline_news/weak_baseline_news.py --news mlp mlp cv report
    옵션: --device cuda|cpu (기본 cuda)
"""

import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
from matplotlib import font_manager
from tqdm import tqdm


def _option(name: str, default: str, allowed: tuple) -> str:
    """sys.argv에서 `name 값`을 읽는다. main()이 같은 옵션을 인자 목록에서 뺀다."""
    if name not in sys.argv:
        return default
    value = sys.argv[sys.argv.index(name) + 1] if sys.argv.index(name) + 1 < len(sys.argv) else ""
    if value not in allowed:
        raise SystemExit(f"{name}의 값은 {allowed} 중 하나여야 함: {value!r}")
    return value


NEWS_MODE = _option("--news", "sent", ("sent", "mlp"))
WINDOW = _option("--window", "td5", ("td5", "cal4"))     # 뉴스 집계 창: td5 = 최근 5거래일, cal4 = 최근 4달력일
if WINDOW == "cal4" and NEWS_MODE != "mlp":
    raise SystemExit("--window cal4는 --news mlp에서만 지원합니다.")
SUFFIX = "" if NEWS_MODE == "sent" else ("_mlp" if WINDOW == "td5" else "_mlp_cal4")
CAL_DAYS = 4          # cal4: 거래일 t의 feature는 기사 날짜 t−4 ~ t−1(달력일, 당일 제외)의 기사로 만든다

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parents[2]
RAW = PROJECT_ROOT / "raw"
SRC_DIR = BASE_DIR.parent / "026_news_sent_daily_5d" / "features"
PANEL_PATH = SRC_DIR / "panel.npz"
NEWS_PATH = SRC_DIR / "news_5d.csv.gz"
TOTALS_PATH = SRC_DIR / "news_5d_totals.csv"
EMB_DIR = BASE_DIR.parent / "030_news_kfdeberta_mlp_5d" / "features"      # --news mlp: 030의 저장 결과
if WINDOW == "td5":       # 030이 만든 5거래일 집계를 그대로 읽는다
    EMB_PATH = EMB_DIR / "news_5d_emb.npy"
    EMB_INDEX_PATH = EMB_DIR / "news_5d_index.csv.gz"
    EMB_TOTALS_PATH = EMB_DIR / "news_5d_totals.csv"
else:                     # cal4: agg 단계가 030의 날짜별 임베딩(emb_day)에서 새로 집계한다
    EMB_PATH = BASE_DIR / "features" / "cal4_emb.npy"
    EMB_INDEX_PATH = BASE_DIR / "features" / "cal4_index.csv.gz"
    EMB_TOTALS_PATH = BASE_DIR / "features" / "cal4_totals.csv"
T034_DIR = BASE_DIR.parent / "034_news_horizon" / "results"

FEATURES_DIR = BASE_DIR / "features"
RESULTS_DIR = BASE_DIR / f"results{SUFFIX}"
FOLDS_DIR = RESULTS_DIR / "folds"
PRED_DIR = RESULTS_DIR / "preds"
IMAGES_DIR = BASE_DIR / f"images{SUFFIX}"
FEATURE_PATH = FEATURES_DIR / "features.npz"     # 두 방식이 공유
MLP_DIR = FEATURES_DIR / ("mlp_scores" if WINDOW == "td5" else "mlp_scores_cal4")

DATA_END = "2021-12-31"
CV_YEARS = list(range(2009, 2022))
N_CORES = os.cpu_count() or 1
N_WORKERS = min(N_CORES, 32)

# --- 설계 (결과를 보기 전에 정함) ---
HORIZONS = [1, 5, 21]
MAX_H = max(HORIZONS)       # 학습 경계와 공통 표본은 모든 기간에 가장 긴 기간을 적용 (034와 동일)
EXPECTED_COMMON_ROWS = 3_536_034      # 034의 공통 표본 행수. 다르면 중단한다
NW_LAG = 42
NW_LAG_CHECK = [21, 63]
TD_BETA, MIN_BETA_OBS = 252, 200      # 252거래일 창에서 시장 수익률과 짝이 되는 유효 관측치가 200일 미만이면 결측
TD_VOL, MIN_VOL_OBS = 60, 40          # 60거래일 창에서 유효 수익률이 40일 미만이면 결측
WEAK_FEATURES = ["beta_252", "log_mcap", "mom_12_1", "rev_21", "vol_60"]
REUSED = {"log_mcap": "log_mktcap", "mom_12_1": "mom_12_2", "rev_21": "ret_1m"}      # 026 패널의 같은 정의 변수
SENT_FEATURES = ["news_cnt", "news_p_neg", "news_p_neu", "news_p_pos"]
MODEL_NAMES = ["weak", "weak_news"]

# --- MLP (--news mlp, 결과를 보기 전에 고정, 튜닝하지 않음) ---
MLP_YEARS = list(range(2002, 2022))     # 2001년은 앞선 학습 데이터가 없어 점수가 없음
MLP_LAYERS = (768, 8, 8, 1)              # 임베딩 768 → 은닉 8 → 은닉 8 → 점수 1개(해당 h의 수익률 순위)
MLP_INPUT_DROPOUT = 0.2
MLP_LR, MLP_WEIGHT_DECAY = 1e-3, 1e-2
MLP_BATCH, MLP_EPOCHS = 2048, 5
MLP_SEEDS = (0, 1, 2, 3, 4)             # 예측은 평균

# --- 모델 (034와 동일) ---
N_TREES, DEPTH, LR, SEED = 500, 4, 0.05, 42
T_THRESHOLD = 2.0

H_COLORS = {1: "#2a78d6", 5: "#8a8985", 21: "#d6542a"}
BASELINE_LABELS = {"weak": "약한 baseline 5개 (035)", "reduced": "수급 16개 제외 15개 (034)", "full": "전체 31개 (034)"}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e3e2de"
C_BASE, C_NEWS = "#8a8985", "#2a78d6"      # 031의 cv_monthly와 같은 색


def header(title: str) -> None:
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


def load_source_panel() -> dict:
    missing = [p for p in (PANEL_PATH, NEWS_PATH, TOTALS_PATH) if not p.exists()]
    if missing:
        raise SystemExit("026의 결과가 없음:\n" + "\n".join(map(str, missing)))
    with np.load(PANEL_PATH) as z:
        return {k: z[k] for k in ("date", "code", "X", "y", "features", "calendar")}


# ===========================================================================
# 단계 1: 가격 기반 특성, 예측 기간별 타깃
# ===========================================================================

def load_wide(folder: str, cols: list, tickers: list) -> dict:
    """raw/{folder}/{종목코드}.csv들을 {col: 날짜×종목}으로 읽는다. DATA_END 이후 행은 읽은 즉시 버린다."""
    def read(code: str):
        d = pd.read_csv(RAW / folder / f"{code}.csv", usecols=["날짜", *cols], dtype={"날짜": str})
        d = d[d["날짜"] <= DATA_END].drop_duplicates("날짜").set_index("날짜")
        return code, d.apply(pd.to_numeric, errors="coerce")

    with ThreadPoolExecutor(max_workers=N_WORKERS) as pool:
        loaded = dict(tqdm(pool.map(read, tickers), total=len(tickers), desc=f"load {folder}"))
    dates = sorted(set().union(*(d.index for d in loaded.values())))
    return {c: pd.DataFrame({k: d[c] for k, d in loaded.items()}).reindex(index=dates, columns=tickers)
            for c in cols}


def daily_returns(tickers: list) -> tuple:
    """(날짜×종목 일간 수익률, 날짜×종목 시가총액). PREPROCESSING.md 9번: 거래정지 전후와 ±30% 초과는 결측."""
    price = load_wide("daily_price_adjusted", ["수정종가", "거래량"], tickers)
    close, volume = price["수정종가"], price["거래량"]
    cap = load_wide("daily_marketcap", ["시가총액"], tickers)["시가총액"].reindex(index=close.index, columns=tickers)
    ret = close.pct_change(fill_method=None)
    halted = (volume == 0) | (volume.shift(1) == 0)
    return ret.where(~halted & (ret.abs() <= 0.30)), cap


def rolling_beta(ret: pd.DataFrame, market: pd.Series) -> pd.DataFrame:
    """각 종목의 최근 252거래일 일별 수익률을 시장 수익률에 회귀한 기울기. 종목과 시장이 모두 있는 날만 쓴다."""
    valid = ret.notna().mul(market.notna(), axis=0)
    m0 = market.fillna(0.0)
    r0 = ret.where(valid, 0.0)
    v = valid.astype(float)
    mv = v.mul(m0, axis=0)
    roll = lambda df: df.rolling(TD_BETA, min_periods=1).sum()
    n, sx, sy = roll(v), roll(mv), roll(r0)
    sxy, sxx = roll(r0.mul(m0, axis=0)), roll(mv.mul(m0, axis=0))
    cov = sxy - sx * sy / n
    var = sxx - sx ** 2 / n
    return (cov / var).where((n >= MIN_BETA_OBS) & (var > 1e-12))


def stage_feature(device: str) -> None:
    header("[feature] beta_252, vol_60, 예측 기간별 타깃")
    if FEATURE_PATH.exists() and FEATURE_PATH.stat().st_size > 0:
        print(f"이미 존재 -> {FEATURE_PATH}")
        return
    panel = load_source_panel()
    dates, codes = panel["date"].astype(str), panel["code"].astype(str)
    names = [str(f) for f in panel["features"]]
    tickers = sorted(set(codes))
    ret, cap = daily_returns(tickers)
    row, col = ret.index.get_indexer(dates), ret.columns.get_indexer(codes)
    assert (row >= 0).all() and (col >= 0).all()
    pick = lambda frame: frame.to_numpy()[row, col].astype(np.float32)

    # 시장 수익률: 패널 전 종목의 시가총액 가중 일별 수익률. 가중치는 전 거래일 시가총액(그날 수익률의 영향 배제)
    weight = cap.shift(1).where(ret.notna() & (cap.shift(1) > 0))
    market = (ret * weight).sum(axis=1, min_count=1) / weight.sum(axis=1, min_count=1)
    beta = pick(rolling_beta(ret, market))
    vol = pick(ret.rolling(TD_VOL, min_periods=MIN_VOL_OBS).std())

    # 패널의 같은 이름 변수가 이 계산과 같은 정의인지 확인 (rev_21 = ret_1m, mom_12_1 = mom_12_2)
    log_ret = np.log1p(ret)
    rev = pick(np.expm1(log_ret.rolling(21, min_periods=21).sum()))
    mom = pick(np.expm1(log_ret.shift(21).rolling(231, min_periods=231).sum()))
    for label, mine, theirs in (("rev_21", rev, panel["X"][:, names.index("ret_1m")]),
                                ("mom_12_1", mom, panel["X"][:, names.index("mom_12_2")])):
        ok = np.isfinite(mine) & np.isfinite(theirs)
        gap = np.abs(mine[ok] - theirs[ok]).max()
        print(f"확인: {label} 직접 계산과 패널 변수의 최대 차이 {gap:.2e} (겹치는 {ok.sum():,}행, "
              f"패널 결측만 {int((~np.isfinite(theirs)).sum()):,}행)")
        if not gap < 1e-4:
            raise SystemExit(f"{label}이 패널 변수와 다름 -> 정의를 확인하세요.")

    # 예측 기간별 누적 수익률 (034와 같은 정의): t+1 ~ t+h의 일간 수익률이 모두 있어야 한다
    targets = {h: pick(np.expm1(log_ret.rolling(h, min_periods=h).sum()).shift(-h)) for h in HORIZONS}
    gap = np.nanmax(np.abs(targets[1] - panel["y"]))
    print(f"확인: 1거래일 타깃과 026 패널 타깃의 최대 차이 {gap:.2e}")
    if not gap < 1e-4:
        raise SystemExit("1거래일 타깃이 026과 다름 -> 가격 데이터나 전처리를 확인하세요.")
    common = np.logical_and.reduce([np.isfinite(targets[h]) for h in HORIZONS])
    print(f"공통 표본 {common.sum():,} / {len(common):,}행 ({common.mean():.1%}), 034의 {EXPECTED_COMMON_ROWS:,}행과 "
          f"{'일치' if common.sum() == EXPECTED_COMMON_ROWS else '다름'}")
    if common.sum() != EXPECTED_COMMON_ROWS:
        raise SystemExit("공통 표본이 034와 다름 -> 034와 같은 행으로 비교할 수 없으므로 중단합니다.")

    cover = {"beta_252": beta, "vol_60": vol, "rev_21": rev, "mom_12_1": mom}
    for name, v in cover.items():
        print(f"  {name:9s} 유효 비율(공통 표본) {np.isfinite(v[common]).mean():.1%}")
    FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    tmp = FEATURES_DIR / "features.tmp.npz"
    np.savez(tmp, beta_252=beta, vol_60=vol, common=common, **{f"y{h}": targets[h] for h in HORIZONS})
    tmp.replace(FEATURE_PATH)
    print(f"저장 완료 -> {FEATURE_PATH}")


# ===========================================================================
# 데이터 읽기 (두 방식 공통)
# ===========================================================================

def load_dataset() -> tuple:
    """공통 표본의 (표, 약한 baseline 행렬, 거래일 달력). 표에는 기간별 타깃·순위와 뉴스 관련 열이 있다."""
    if not FEATURE_PATH.exists() or FEATURE_PATH.stat().st_size == 0:
        raise SystemExit("feature 단계를 먼저 실행하세요.")
    panel = load_source_panel()
    names = [str(f) for f in panel["features"]]
    with np.load(FEATURE_PATH) as z:
        common = z["common"]
        extra = {k: z[k] for k in ("beta_252", "vol_60")}
        targets = {h: z[f"y{h}"] for h in HORIZONS}

    df = pd.DataFrame({"date": panel["date"][common].astype(str), "code": panel["code"][common].astype(str)})
    for h in HORIZONS:
        df[f"y{h}"] = targets[h][common]
        df[f"rank{h}"] = df.groupby("date")[f"y{h}"].rank(pct=True) - 0.5
    columns = {"beta_252": extra["beta_252"][common], "vol_60": extra["vol_60"][common],
               **{new: panel["X"][common, names.index(old)] for new, old in REUSED.items()}}
    X_weak = np.column_stack([columns[f] for f in WEAK_FEATURES]).astype(np.float32)
    X_weak[~np.isfinite(X_weak)] = np.nan

    if NEWS_MODE == "sent":
        news_path, totals_path = NEWS_PATH, TOTALS_PATH
        news = pd.read_csv(news_path, dtype={"date": str, "code": str})
    else:
        missing = [p for p in (EMB_PATH, EMB_INDEX_PATH, EMB_TOTALS_PATH) if not p.exists() or p.stat().st_size == 0]
        if missing:
            raise SystemExit("030의 임베딩 결과가 없음:\n" + "\n".join(map(str, missing)))
        totals_path = EMB_TOTALS_PATH
        news = pd.read_csv(EMB_INDEX_PATH, dtype={"date": str, "code": str})
        news["emb_row"] = np.arange(len(news))           # news_5d_emb.npy의 행 번호
        if WINDOW == "td5" and len(news) != len(pd.read_csv(NEWS_PATH, usecols=["date"])):
            raise SystemExit("030의 뉴스 행수가 026과 다름 -> 같은 기사 연결인지 확인하세요.")
    n_rows = len(df)
    df = df.merge(news, on=["date", "code"], how="left", validate="one_to_one")
    assert len(df) == n_rows
    totals = pd.read_csv(totals_path, dtype={"date": str}).set_index("date")["n_articles"]
    df["has_news"] = df["n"].notna()
    ratio = df["n"].fillna(0) / df["date"].map(totals)
    df["news_cnt"] = np.log1p(ratio.fillna(0) * 1e4)
    return df, X_weak, panel["calendar"].astype(str)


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


# ===========================================================================
# 단계 2a (--news mlp --window cal4): 최근 4달력일 기사의 평균 임베딩
# ===========================================================================

def stage_agg(device: str) -> None:
    header(f"[agg] 거래일 t마다 기사 날짜 t−{CAL_DAYS} ~ t−1(달력일)의 임베딩 평균")
    if WINDOW != "cal4":
        raise SystemExit("agg 단계는 --window cal4에서만 실행합니다.")
    outputs = (EMB_PATH, EMB_INDEX_PATH, EMB_TOTALS_PATH)
    if all(p.exists() and p.stat().st_size > 0 for p in outputs):
        print(f"이미 존재 -> {EMB_PATH}")
        return
    day_dir = EMB_DIR / "emb_day"
    files = sorted(day_dir.glob("*.npz"))
    if not files:
        raise SystemExit(f"030의 날짜별 임베딩이 없음 -> {day_dir}")
    n_articles = pd.read_csv(EMB_DIR / "news_days.csv", dtype={"date": str}).set_index("date")["n_articles"]
    with np.load(PANEL_PATH) as z:
        calendar = z["calendar"].astype(str)

    # 날짜별 (종목, 그 날짜의 기사 연결 수, 기사 임베딩 평균)을 메모리에 올린다 (약 1GB)
    daily = {}
    for p in tqdm(files, desc="load emb_day"):
        with np.load(p) as z:
            daily[p.stem] = (z["codes"].astype(str), z["n"].astype(np.int64), z["mean"])

    index, vectors, totals = [], [], {}
    for t in tqdm([str(d) for d in calendar], desc="trading days"):      # numpy 문자열을 파이썬 문자열로
        t0 = pd.Timestamp(t)
        window = [(t0 - pd.Timedelta(days=k)).strftime("%Y-%m-%d") for k in range(CAL_DAYS, 0, -1)]
        total = int(sum(n_articles.get(d, 0) for d in window))
        if total:
            totals[t] = total
        acc: dict = {}
        for d in window:
            if d not in daily:
                continue
            codes, n, mean = daily[d]
            for code, cnt, vec in zip(codes, n, mean):
                row = acc.get(code)
                value = vec.astype(np.float32) * cnt          # 합을 쌓은 뒤 나누므로 기사 수 가중 평균
                if row is None:
                    acc[code] = [int(cnt), value]
                else:
                    row[0] += int(cnt)
                    row[1] = row[1] + value
        for code in sorted(acc):
            cnt, value = acc[code]
            index.append((t, code, cnt))
            vectors.append((value / cnt).astype(np.float16))

    EMB_PATH.parent.mkdir(parents=True, exist_ok=True)
    pd.Series(totals, name="n_articles").rename_axis("date").sort_index().to_csv(EMB_TOTALS_PATH)
    pd.DataFrame(index, columns=["date", "code", "n"]).to_csv(EMB_INDEX_PATH, index=False)
    np.save(EMB_PATH, np.stack(vectors))
    first_days = [d for d in calendar[:3]]
    print(f"저장 완료 -> {EMB_PATH} (뉴스가 있는 종목×거래일 {len(index):,}행). 030의 5거래일 집계는 1,145,189행")
    print(f"주의: 030의 날짜별 임베딩은 2001-01-01부터라 {first_days[0]} 등 2001년 첫 며칠은 창이 짧다")


# ===========================================================================
# 단계 2b (--news mlp): 임베딩 → 768-8-8-1 MLP 점수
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
    layers = [nn.Dropout(MLP_INPUT_DROPOUT)]
    for i, (a, b) in enumerate(zip(MLP_LAYERS[:-1], MLP_LAYERS[1:])):
        layers.append(nn.Linear(a, b))
        if i < len(MLP_LAYERS) - 2:
            layers.append(nn.ReLU())
    net = nn.Sequential(*layers).to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=MLP_LR, weight_decay=MLP_WEIGHT_DECAY)
    generator = torch.Generator().manual_seed(seed)
    for _ in range(MLP_EPOCHS):
        net.train()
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
    header(f"[mlp] 임베딩 {MLP_LAYERS} MLP: 기간 {HORIZONS} × 연도 {MLP_YEARS[0]}~{MLP_YEARS[-1]} × 시드 {len(MLP_SEEDS)}개")
    if NEWS_MODE != "mlp":
        raise SystemExit("mlp 단계는 --news mlp에서만 실행합니다.")
    import torch

    df, _, calendar = load_dataset()
    dates = df["date"].to_numpy().astype(str)
    day_index = np.searchsorted(calendar, dates)
    covered = np.flatnonzero(df["has_news"].to_numpy())      # df 안에서 뉴스가 있는 행의 위치
    emb = np.load(EMB_PATH)
    if emb.shape[1] != MLP_LAYERS[0]:
        raise SystemExit(f"임베딩 차원 {emb.shape[1]} != {MLP_LAYERS[0]}")
    X = torch.from_numpy(np.ascontiguousarray(emb[df["emb_row"].to_numpy()[covered].astype(np.int64)])).to(device)
    del emb
    cov_dates, cov_day = dates[covered], day_index[covered]
    MLP_DIR.mkdir(parents=True, exist_ok=True)
    alone = []

    for h in HORIZONS:
        y = torch.from_numpy(df[f"rank{h}"].to_numpy()[covered].astype(np.float32)).to(device)
        actual = df[f"y{h}"].to_numpy()[covered]
        for year in tqdm(MLP_YEARS, desc=f"h={h}"):
            out_path = MLP_DIR / f"h{h}__{year}.npz"
            te = np.flatnonzero(np.char.startswith(cov_dates, str(year)))
            if out_path.exists():
                with np.load(out_path) as z:
                    score = z["score"]
            else:
                # 학습 경계: 034와 같다. 평가 연도의 첫 거래일 s까지 21일 타깃이 확정된 행만 쓴다
                first = np.searchsorted(calendar, f"{year}-01-01")
                tr = np.flatnonzero(cov_day + MAX_H <= first)
                assert cov_day[tr].max() + MAX_H <= first <= cov_day[te].min()
                tr_t, te_t = torch.from_numpy(tr).to(device), torch.from_numpy(te).to(device)
                score = np.mean([fit_mlp(X, y, tr_t, te_t, seed) for seed in MLP_SEEDS], axis=0).astype(np.float32)
                tmp = MLP_DIR / f"h{h}__{year}.tmp.npz"
                np.savez(tmp, rows=covered[te], score=score)      # df 안의 위치
                tmp.replace(out_path)
            ic = daily_ic(cov_dates[te], score, actual[te]).mean()
            alone.append((h, year, ic))
            tqdm.write(f"  h={h} {year}: 뉴스가 있는 종목 안의 점수 단독 일별 IC {ic:+.4f}")
        del y
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(alone, columns=["horizon", "year", "mlp_alone_ic"]).to_csv(RESULTS_DIR / "mlp_alone_ic.csv", index=False)
    if device == "cuda":
        del X
        torch.cuda.empty_cache()


def load_mlp_scores(df: pd.DataFrame, h: int) -> np.ndarray:
    """df 행마다 기간 h의 MLP 점수를 그날 뉴스가 있는 종목 안의 순위(pct rank − 0.5)로 돌려준다. 없으면 NaN."""
    raw = np.full(len(df), np.nan, dtype=np.float32)
    for year in MLP_YEARS:
        path = MLP_DIR / f"h{h}__{year}.npz"
        if not path.exists():
            raise SystemExit(f"{path.name}이 없음 -> mlp 단계를 먼저 끝내세요.")
        with np.load(path) as z:
            raw[z["rows"]] = z["score"]
    return (pd.Series(raw).groupby(df["date"].to_numpy()).rank(pct=True) - 0.5).to_numpy(dtype=np.float32)


# ===========================================================================
# 단계 3: walk-forward CV
# ===========================================================================

def fit_predict(X_tr, y_tr, X_te, device: str) -> np.ndarray:
    model = xgb.XGBRegressor(n_estimators=N_TREES, max_depth=DEPTH, learning_rate=LR, tree_method="hist",
                             device=device, n_jobs=N_CORES, missing=np.nan, random_state=SEED)
    model.fit(X_tr, y_tr)
    return np.asarray(model.predict(X_te), dtype=float)


def stage_cv(device: str) -> None:
    header(f"[cv] 모델 {MODEL_NAMES} × 예측 기간 {HORIZONS}, 뉴스 입력 {NEWS_MODE} (device={device})")
    df, X_weak, calendar = load_dataset()
    print(f"공통 표본 {len(df):,}행, 뉴스가 있는 종목×거래일 {df['has_news'].mean():.1%}")
    print("약한 baseline 유효 비율: " + ", ".join(
        f"{f} {np.isfinite(X_weak[:, i]).mean():.1%}" for i, f in enumerate(WEAK_FEATURES)))
    # 예측 기간별 뉴스 block. sent: 모든 기간에 같음. mlp: 기사 수 + 그 기간 타깃으로 학습한 MLP 점수
    if NEWS_MODE == "sent":
        news = {h: df[SENT_FEATURES].to_numpy(dtype=np.float32) for h in HORIZONS}
    else:
        count = df["news_cnt"].to_numpy(dtype=np.float32)
        news = {h: np.column_stack([count, load_mlp_scores(df, h)]) for h in HORIZONS}
    print(f"뉴스 feature 수: {news[HORIZONS[0]].shape[1]}")
    dates = df["date"].to_numpy().astype(str)
    day_index = np.searchsorted(calendar, dates)
    assert (calendar[day_index] == dates).all()
    covered = df["has_news"].to_numpy()
    FOLDS_DIR.mkdir(parents=True, exist_ok=True)
    PRED_DIR.mkdir(parents=True, exist_ok=True)

    bar = tqdm(total=len(MODEL_NAMES) * len(HORIZONS) * len(CV_YEARS), desc="fits")
    for year in CV_YEARS:
        te = np.flatnonzero(np.char.startswith(dates, str(year)))
        first = day_index[te].min()      # 첫 평가일: 이날 종가에 첫 예측
        # 학습 경계 (034와 동일): i + MAX_H <= 첫 평가일인 행만 쓴다. 모든 기간에 같은 학습 행
        tr = np.flatnonzero(day_index + MAX_H <= first)
        assert day_index[tr].max() + MAX_H <= first < day_index[te].max()
        for name in MODEL_NAMES:
            for h in HORIZONS:
                out_path = FOLDS_DIR / f"{name}__h{h}__{year}.csv"
                if out_path.exists():
                    bar.update()
                    continue
                if name == "weak":
                    X_tr, X_te = X_weak[tr], X_weak[te]
                else:
                    X_tr, X_te = np.hstack([X_weak[tr], news[h][tr]]), np.hstack([X_weak[te], news[h][te]])
                pred = fit_predict(X_tr, df[f"rank{h}"].to_numpy()[tr], X_te, device)
                actual = df[f"y{h}"].to_numpy()[te]
                # 행 단위 예측값 (036에서 재사용). 행이 완성된 뒤에 아래 IC 파일을 써서 이어서 실행해도 안전
                preds = pd.DataFrame({"date": dates[te], "code": df["code"].to_numpy()[te], "h": np.int8(h),
                                      "model": name, "pred": pred.astype(np.float32),
                                      "target": actual.astype(np.float32),
                                      "target_rank": df[f"rank{h}"].to_numpy()[te].astype(np.float32),
                                      "has_news": covered[te]})
                preds.to_parquet(PRED_DIR / f"{name}__h{h}__{year}.parquet", index=False)
                ic = daily_ic(dates[te], pred, actual)
                cov = covered[te]
                ic_cov = daily_ic(dates[te][cov], pred[cov], actual[cov])
                res = pd.DataFrame({"model": name, "horizon": h, "date": ic.index, "ic": ic.to_numpy(),
                                    "ic_cov": ic_cov.reindex(ic.index).to_numpy()})
                tmp = out_path.with_suffix(".tmp")
                res.to_csv(tmp, index=False)
                tmp.replace(out_path)
                bar.update()
        tqdm.write(f"  {year}: 학습 {dates[tr[0]]} ~ {dates[tr[-1]]} ({len(tr):,}행), 평가 {len(te):,}행")
    bar.close()

    cv = pd.concat([pd.read_csv(FOLDS_DIR / f"{m}__h{h}__{y}.csv", dtype={"date": str})
                    for m in MODEL_NAMES for h in HORIZONS for y in CV_YEARS], ignore_index=True)
    cv.to_csv(RESULTS_DIR / "cv_daily.csv", index=False)
    print(f"저장 완료 -> {RESULTS_DIR}/cv_daily.csv, {PRED_DIR}/")


# ===========================================================================
# 단계 4: 요약
# ===========================================================================

def newey_west(x: pd.Series, lag: int) -> tuple:
    """일별 계열의 평균과, 자기상관을 반영한(Bartlett 가중) 표준오차의 t."""
    v = x.dropna().to_numpy(dtype=float)
    n = len(v)
    e = v - v.mean()
    var = e @ e / n
    for k in range(1, min(lag, n - 1) + 1):
        var += 2 * (1 - k / (lag + 1)) * (e[k:] @ e[:-k]) / n
    return v.mean(), v.mean() / np.sqrt(var / n)


def monthly_t(x: pd.Series) -> float:
    x = x.dropna()
    m = x.groupby(x.index.str[:7]).mean()
    return m.mean() / (m.std() / np.sqrt(len(m)))


def _setup_font() -> bool:
    for path in font_manager.findSystemFonts():
        if any(k in path.lower() for k in ("nanum", "cjk", "malgun")):
            font_manager.fontManager.addfont(path)
    installed = {f.name for f in font_manager.fontManager.ttflist}
    name = next((c for c in ("NanumGothic", "Noto Sans CJK KR", "Malgun Gothic", "AppleGothic") if c in installed), None)
    if name:
        plt.rcParams["font.family"] = name
    plt.rcParams["axes.unicode_minus"] = False
    return name is not None


def _style(ax) -> None:
    ax.set_facecolor("white")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color(GRID)
    ax.spines["bottom"].set_color(INK2)
    ax.tick_params(colors=INK2)


def stage_report(device: str) -> None:
    header(f"[report] 약한 baseline에서 뉴스의 증분과 기간 사이의 차이 (뉴스 입력 {NEWS_MODE})")
    cv = pd.read_csv(RESULTS_DIR / "cv_daily.csv", dtype={"date": str})
    rows, yearly, deltas, ics = [], [], {}, {}
    for h in HORIZONS:
        part = cv[cv["horizon"] == h]
        ic = part.pivot_table(index="date", columns="model", values="ic").sort_index()
        icc = part.pivot_table(index="date", columns="model", values="ic_cov").sort_index()
        delta = ic["weak_news"] - ic["weak"]
        deltas[h] = delta
        ics[h] = ic
        mean, t = newey_west(delta, NW_LAG)
        cov, cov_t = newey_west(icc["weak_news"] - icc["weak"], NW_LAG)
        rows.append({
            "horizon": h, "n_days": len(delta), "weak_ic": ic["weak"].mean(), "weak_news_ic": ic["weak_news"].mean(),
            "delta": mean, "delta_nw_t": t,
            **{f"delta_nw_t_lag{L}": newey_west(delta, L)[1] for L in NW_LAG_CHECK},
            "delta_monthly_t": monthly_t(delta), "covered_delta": cov, "covered_delta_nw_t": cov_t,
            "increment_found": bool(t >= T_THRESHOLD)})
        for year, v in delta.groupby(delta.index.str[:4]).mean().items():
            yearly.append((h, int(year), v))
    summary = pd.DataFrame(rows)
    if NEWS_MODE == "mlp" and (RESULTS_DIR / "mlp_alone_ic.csv").exists():
        alone = pd.read_csv(RESULTS_DIR / "mlp_alone_ic.csv")
        alone = alone[alone["year"] >= CV_YEARS[0]].groupby("horizon")["mlp_alone_ic"].mean()
        summary["mlp_alone_ic"] = summary["horizon"].map(alone)       # 참고: CV 연도의 연도별 값의 평균

    diffs = []
    for a, b in ((1, 21), (1, 5), (5, 21)):
        x = deltas[a] - deltas[b]
        mean, t = newey_west(x, NW_LAG)
        diffs.append((f"Δ(h={a}) - Δ(h={b})", mean, t, newey_west(x, NW_LAG_CHECK[0])[1],
                      newey_west(x, NW_LAG_CHECK[1])[1], monthly_t(x)))
    diffs = pd.DataFrame(diffs, columns=["comparison", "mean", "nw_t", "nw_t_lag21", "nw_t_lag63", "monthly_t"])
    yearly = pd.DataFrame(yearly, columns=["horizon", "year", "delta"])

    # 034의 full·reduced와 나란히 (같은 표본·기간·CV. 뉴스 feature는 방식에 따라 다름)
    comparison = [dict(baseline="weak", horizon=r["horizon"], base_ic=r["weak_ic"], news_ic=r["weak_news_ic"],
                       delta=r["delta"], delta_nw_t=r["delta_nw_t"], covered_delta=r["covered_delta"],
                       covered_delta_nw_t=r["covered_delta_nw_t"], n_placebo_ge_news=np.nan)
                  for r in rows]
    path_034 = T034_DIR / "summary.csv"
    if path_034.exists():
        old = pd.read_csv(path_034)
        for baseline in ("reduced", "full"):
            for _, r in old[old["baseline"] == baseline].sort_values("horizon").iterrows():
                comparison.append({k: r[k] for k in ("baseline", "horizon", "base_ic", "news_ic", "delta", "delta_nw_t",
                                                     "covered_delta", "covered_delta_nw_t", "n_placebo_ge_news")})
    else:
        print(f"주의: 034의 요약이 없어 비교표에서 제외 -> {path_034}")
    comparison = pd.DataFrame(comparison)
    comparison["baseline"] = pd.Categorical(comparison["baseline"], ["weak", "reduced", "full"])
    comparison = comparison.sort_values(["baseline", "horizon"])

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    summary.to_csv(RESULTS_DIR / "summary.csv", index=False)
    diffs.to_csv(RESULTS_DIR / "differences.csv", index=False)
    yearly.to_csv(RESULTS_DIR / "yearly.csv", index=False)
    comparison.to_csv(RESULTS_DIR / "comparison_034.csv", index=False)

    # --news mlp: 같은 약한 baseline에 다른 뉴스 feature를 넣은 이전 실행과 비교.
    # td5: 감성 feature(기본 실행의 results/). cal4: 감성 feature와 5거래일 임베딩 MLP(results_mlp/)
    references = [("sent", "감성 feature(035 기본 실행)", BASE_DIR / "results" / "cv_daily.csv")]
    if WINDOW == "cal4":
        references.append(("mlp_td5", "5거래일 임베딩 MLP(035 --news mlp)", BASE_DIR / "results_mlp" / "cv_daily.csv"))
    for ref_name, ref_label, ref_path in references:
        if NEWS_MODE != "mlp" or not ref_path.exists():
            continue
        ref = pd.read_csv(ref_path, dtype={"date": str})
        vs = []
        for h in HORIZONS:
            s_ic = ref[ref["horizon"] == h].pivot_table(index="date", columns="model", values="ic").sort_index()
            gap = ics[h]["weak_news"] - s_ic["weak_news"]           # 이번 실행 모델 IC − 비교 대상 모델 IC (같은 날짜)
            mean, t = newey_west(gap, NW_LAG)
            vs.append((h, deltas[h].mean(), (s_ic["weak_news"] - s_ic["weak"]).mean(), mean, t, monthly_t(gap),
                       float(np.abs(ics[h]["weak"] - s_ic["weak"]).max())))
        vs = pd.DataFrame(vs, columns=["horizon", "delta_this", f"delta_{ref_name}", "news_ic_gap", "nw_t", "monthly_t",
                                       "max_abs_weak_ic_gap"])
        vs.to_csv(RESULTS_DIR / f"comparison_035_{ref_name}.csv", index=False)
        header(f"{ref_label}와 비교: news_ic_gap = IC(이번 실행) − IC(비교 대상). weak 모델은 두 실행에서 같아야 함")
        print(vs.to_string(index=False, float_format=lambda v: f"{v:+.5f}"))

    header("뉴스의 증분 (약한 baseline)")
    print(summary.set_index("horizon").T.to_string())
    header(f"기간 사이의 차이 (Newey-West lag {NW_LAG})")
    print(diffs.to_string(index=False, float_format=lambda v: f"{v:+.5f}"))
    header("연도별 Δ")
    print(yearly.pivot(index="year", columns="horizon", values="delta").to_string(float_format=lambda v: f"{v:+.4f}"))
    header("034의 baseline과 비교 (같은 표본, CV. 약한 baseline은 placebo 없음)")
    print(comparison.to_string(index=False, float_format=lambda v: f"{v:+.5f}"))

    d = diffs.set_index("comparison")
    diff_t = d.at["Δ(h=1) - Δ(h=21)", "nw_t"]
    print("\n기간별 증분 (Newey-West t ≥ 2.0): " + ", ".join(
        f"h={r['horizon']} {'있음' if r['increment_found'] else '확인하지 못함'}(t={r['delta_nw_t']:.2f})" for r in rows))
    print(f"가설 '1일 증분이 21일보다 크다': 차이의 t={diff_t:.2f} -> "
          f"{'확인' if diff_t >= T_THRESHOLD else '확인하지 못함'}")

    # 플롯 1: 031과 같은 형식(cv_monthly). 예측 기간마다 한 장: (위) 일별 IC의 월평균과 12개월 평균,
    # (아래) 뉴스 모델 − baseline의 월평균 차이. 제목의 t는 031과 같은 월평균 기준 paired t
    ko = _setup_font()
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    news_label = {"sent": "약한 baseline + 뉴스 4개", "mlp": "약한 baseline + 뉴스(임베딩 MLP) 2개"}[NEWS_MODE]
    for h in HORIZONS:
        monthly = ics[h].groupby(ics[h].index.str[:7]).mean()
        x = pd.to_datetime(monthly.index, format="%Y-%m")
        d = monthly["weak_news"] - monthly["weak"]
        delta, t = d.mean(), d.mean() / (d.std() / np.sqrt(len(d)))
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 8.5), sharex=True, gridspec_kw={"height_ratios": [1.5, 1]})
        fig.patch.set_facecolor("white")
        for col, color, label in (("weak", C_BASE, "약한 baseline 5개" if ko else "weak baseline (5)"),
                                  ("weak_news", C_NEWS, news_label if ko else f"weak baseline + news ({NEWS_MODE})")):
            ax1.plot(x, monthly[col], color=color, lw=0.8, alpha=0.5)
            ax1.plot(x, monthly[col].rolling(12, min_periods=12).mean(), color=color, lw=2.2, label=label)
        ax1.axhline(0, color=INK2, lw=1)
        ax1.set_ylabel("일별 Rank IC의 월평균" if ko else "Monthly mean of daily Rank IC", color=INK2)
        ax1.set_title((f"{h}거래일 예측: 일별 Rank IC (가는 선: 월평균, 굵은 선: 12개월 평균)" if ko
                       else f"{h}-day horizon: daily Rank IC (thin: monthly mean, thick: 12-month mean)"),
                      loc="left", fontsize=13, color=INK)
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
        fig.savefig(IMAGES_DIR / f"cv_monthly_h{h}.png", dpi=180)
        plt.close(fig)

    # 플롯 2: 034와 같은 형식. 기간별 Δ의 최근 252거래일 평균 (약한 baseline, 034의 reduced·full)
    series = {"weak": deltas}
    path_cv = T034_DIR / "cv_daily.csv"
    if path_cv.exists():
        old_cv = pd.read_csv(path_cv, dtype={"date": str})
        for baseline in ("reduced", "full"):
            series[baseline] = {}
            for h in HORIZONS:
                p = old_cv[(old_cv["baseline"] == baseline) & (old_cv["horizon"] == h)]
                ic = p.pivot_table(index="date", columns="model", values="ic").sort_index()
                series[baseline][h] = ic["news"] - ic["base"]
    fig, axes = plt.subplots(len(series), 1, figsize=(14, 4 * len(series)), sharex=True, sharey=True, squeeze=False)
    fig.patch.set_facecolor("white")
    for ax, (baseline, by_h) in zip(axes[:, 0], series.items()):
        for h in HORIZONS:
            delta = by_h[h]
            ax.plot(pd.to_datetime(delta.index), delta.rolling(252, min_periods=252).mean(), color=H_COLORS[h],
                    lw=1.8, label=f"{h}거래일")
        ax.axhline(0, color=INK2, lw=1)
        ax.set_title(f"{BASELINE_LABELS[baseline]}: 뉴스의 증분 ΔRank IC (최근 252거래일 평균)", loc="left",
                     fontsize=12, color=INK)
        ax.set_ylabel("news - base", color=INK2)
        ax.legend(frameon=False, fontsize=9, ncol=3, loc="upper left")
        _style(ax)
    fig.tight_layout()
    fig.savefig(IMAGES_DIR / "delta_vs_034.png", dpi=180)
    plt.close(fig)
    print(f"\n저장 완료 -> {RESULTS_DIR}/, {IMAGES_DIR}/")


# ===========================================================================
# main
# ===========================================================================

STEPS = {"feature": stage_feature, "agg": stage_agg, "mlp": stage_mlp, "cv": stage_cv, "report": stage_report}


def main() -> None:
    args = sys.argv[1:]
    device = "cuda"
    if "--device" in args:
        i = args.index("--device")
        device = args[i + 1]
        args = args[:i] + args[i + 2:]
    for option in ("--news", "--window"):     # 값은 모듈 시작 시 읽었다
        if option in args:
            i = args.index(option)
            args = args[:i] + args[i + 2:]
    unknown = [a for a in args if a not in STEPS]
    if unknown:
        raise SystemExit(f"알 수 없는 인자: {unknown} (가능: {list(STEPS)}, --news sent|mlp, "
                         f"--window td5|cal4, --device cuda|cpu)")
    default = {("sent", "td5"): ["feature", "cv", "report"], ("mlp", "td5"): ["feature", "mlp", "cv", "report"],
               ("mlp", "cal4"): ["feature", "agg", "mlp", "cv", "report"]}[(NEWS_MODE, WINDOW)]
    for name in args or default:
        STEPS[name](device)


if __name__ == "__main__":
    main()
