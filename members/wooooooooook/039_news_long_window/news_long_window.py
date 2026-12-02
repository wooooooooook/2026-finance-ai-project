"""
news_long_window.py: 039 실험 — 뉴스 집계 기간을 4일 → 14일 → 28일(달력일)로 늘렸을 때, 오래된 기사를 더하면 성능이
낮아지는지(희석) 확인한다. 이 파일 하나가 4일 창까지 포함해 모든 결과(변수 계산, 임베딩 집계, MLP, XGBoost, 요약)를
만든다. 약한 baseline, 타깃, 표본, MLP, XGBoost, CV는 035와 같고 placebo는 없다.

세 버전(고정 표본, masked) — 거래일 t의 창 W는 기사 날짜 t−W ~ t−1(달력일, 당일 제외), W = 4, 14, 28.
  뉴스가 있는 행을 4일 창과 똑같이 고정한다. 4일 안에 기사가 있는 행만 W일 평균 임베딩으로 MLP 점수를 만들고, 4일 안에
  기사가 없는 행은 W일 안에 기사가 있어도 점수는 결측, news_cnt는 0이다. news_cnt는 4일 창의 값을 그대로 쓴다
  → 4일 창과 달라지는 것은 평균에 들어가는 기사뿐이다.
모델: weak(약한 baseline 5개), masked4, masked14, masked28(weak + 뉴스 feature 2개).

저장 결과를 데이터로 읽는다 (임베딩은 다시 계산하지 않는다).
  - 026_news_sent_daily_5d/features/panel.npz
  - 030_news_kfdeberta_mlp_5d/features/emb_day/, news_days.csv
  - 비교·재현 확인에만 사용(있으면): 035의 cal4 임베딩·results_mlp*/cv_daily.csv, 038의 results/cv_daily.csv

실행 순서 (단계별 캐시, 끝난 단계는 건너뜀):
  feature : beta_252, vol_60, 예측 기간별 타깃, 공통 표본, 패널 변수와의 정의 일치 확인
  agg     : 4일·14일·28일 창의 평균 임베딩 (4일 창은 035의 저장 결과가 있으면 대조)
  mlp     : 버전 3개 × 예측 기간 3개 × 연도 20개 × 시드 5개 (이어서 실행)
  cv      : (weak + 버전 3개) × 기간 3개 × 연도 13개 = 156회 학습 (이어서 실행)
  report  : 증분, 4일 창과의 직접 비교, 창 전체 비교표, 035와의 재현 확인, 그래프

2001-01 ~ 2021-12만 사용한다.

사용법 (프로젝트 루트에서):
    uv run python members/wooooooooook/039_news_long_window/news_long_window.py
    uv run python members/wooooooooook/039_news_long_window/news_long_window.py report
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

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parents[2]
RAW = PROJECT_ROOT / "raw"
S026 = BASE_DIR.parent / "026_news_sent_daily_5d" / "features"
S030 = BASE_DIR.parent / "030_news_kfdeberta_mlp_5d" / "features"
S035 = BASE_DIR.parent / "035_weak_baseline_news"        # 대조·비교에만 사용
S038 = BASE_DIR.parent / "038_news_cal5_mlp"             # 비교에만 사용
PANEL_PATH = S026 / "panel.npz"

FEATURES_DIR = BASE_DIR / "features"
FEATURE_PATH = FEATURES_DIR / "features.npz"
MLP_DIR = FEATURES_DIR / "mlp_scores"
RESULTS_DIR = BASE_DIR / "results"
FOLDS_DIR = RESULTS_DIR / "folds"
IMAGES_DIR = BASE_DIR / "images"

DATA_END = "2021-12-31"
CV_YEARS = list(range(2009, 2022))
N_CORES = os.cpu_count() or 1
N_WORKERS = min(N_CORES, 32)

# --- 설계 (결과를 보기 전에 정함) ---
REF_DAYS = 4                                  # 기준 창
LONG_WINDOWS = [14, 28]                       # 늘려 보는 창
ALL_WINDOWS = [REF_DAYS, *LONG_WINDOWS]
VARIANTS = [f"masked{w}" for w in ALL_WINDOWS]
REF_VARIANT = f"masked{REF_DAYS}"
HORIZONS = [1, 5, 21]
MAX_H = max(HORIZONS)
EXPECTED_COMMON_ROWS = 3_536_034              # 034·035의 공통 표본 행수. 다르면 중단한다
MAIN_VARIANT, MAIN_H = "masked28", 1          # 주 판정: IC(masked28) − IC(masked4), h=1
NW_LAG = 42
NW_LAG_CHECK = [21, 63]
T_THRESHOLD = 2.0
TD_BETA, MIN_BETA_OBS = 252, 200
TD_VOL, MIN_VOL_OBS = 60, 40
WEAK_FEATURES = ["beta_252", "log_mcap", "mom_12_1", "rev_21", "vol_60"]
REUSED = {"log_mcap": "log_mktcap", "mom_12_1": "mom_12_2", "rev_21": "ret_1m"}
CHECK_EVERY = 250             # 4일 창 대조에 쓰는 거래일 간격
CHECK_TOL = 0.02              # float16 저장 오차를 감안한 임베딩 원소별 허용 차이

# --- MLP (035와 동일) ---
MLP_YEARS = list(range(2002, 2022))
MLP_LAYERS = (768, 8, 8, 1)
MLP_INPUT_DROPOUT = 0.2
MLP_LR, MLP_WEIGHT_DECAY = 1e-3, 1e-2
MLP_BATCH, MLP_EPOCHS = 2048, 5
MLP_SEEDS = (0, 1, 2, 3, 4)

# --- XGBoost (035와 동일) ---
N_TREES, DEPTH, LR, SEED = 500, 4, 0.05, 42

C_BASE, C_NEWS = "#8a8985", "#2a78d6"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e3e2de"
H_COLORS = {1: "#2a78d6", 5: "#8a8985", 21: "#d6542a"}


def header(title: str) -> None:
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")




def window_of(variant: str) -> int:
    return int(variant.removeprefix("masked"))


def emb_paths(days: int) -> tuple:
    """(임베딩, 색인, 전체 기사 수)."""
    return FEATURES_DIR / f"cal{days}_emb.npy", FEATURES_DIR / f"cal{days}_index.csv.gz", FEATURES_DIR / f"cal{days}_totals.csv"


def require(paths: list) -> None:
    missing = [p for p in paths if not p.exists() or (p.is_file() and p.stat().st_size == 0)]
    if missing:
        raise SystemExit("필요한 파일이 없음:\n" + "\n".join(map(str, missing)))


def load_source_panel() -> dict:
    if not PANEL_PATH.exists():
        raise SystemExit(f"026의 패널이 없음 -> {PANEL_PATH}")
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
# 단계 2: 평균 임베딩 (4일, 14일, 28일)
# ===========================================================================

def aggregate(parts: list) -> tuple:
    """parts = [(종목 배열, 기사 수 배열, 기사 수×평균 임베딩)]. 종목별로 합쳐 (종목, 기사 수, 기사 수 가중 평균)."""
    codes = np.concatenate([p[0] for p in parts])
    n = np.concatenate([p[1] for p in parts])
    weighted = np.concatenate([p[2] for p in parts])
    order = np.argsort(codes, kind="stable")
    unique, start = np.unique(codes[order], return_index=True)
    total_n = np.add.reduceat(n[order], start)
    total = np.add.reduceat(weighted[order], start, axis=0)
    return unique, total_n, total / total_n[:, None].astype(np.float32)




def window_dates(t: str, days: int) -> list:
    """거래일 t의 창: 달력일 t−days ~ t−1."""
    t0 = pd.Timestamp(t)
    return [(t0 - pd.Timedelta(days=k)).strftime("%Y-%m-%d") for k in range(days, 0, -1)]




def stage_agg(device: str) -> None:
    header(f"[agg] 최근 {ALL_WINDOWS}달력일의 평균 임베딩")
    todo = [w for w in ALL_WINDOWS if not all(p.exists() and p.stat().st_size > 0 for p in emb_paths(w))]
    if not todo:
        print("이미 존재 -> " + ", ".join(str(emb_paths(w)[0]) for w in ALL_WINDOWS))
        return
    require([PANEL_PATH, S030 / "emb_day", S030 / "news_days.csv"])
    files = sorted((S030 / "emb_day").glob("*.npz"))
    n_articles = dict(pd.read_csv(S030 / "news_days.csv", dtype={"date": str}).itertuples(index=False, name=None))
    with np.load(PANEL_PATH) as z:
        calendar = [str(d) for d in z["calendar"]]

    daily = {}
    for p in tqdm(files, desc="load emb_day"):
        with np.load(p) as z:
            n = z["n"].astype(np.int64)
            daily[p.stem] = (z["codes"].astype("U6"), n, z["mean"].astype(np.float32) * n[:, None].astype(np.float32))

    # 이 코드의 4일 창 집계가 035가 저장한 결과와 같은지 일부 거래일에서 대조 (035의 파일이 있을 때)
    ref_emb, ref_index, _ = (S035 / "features" / f"cal{REF_DAYS}_emb.npy", S035 / "features" / f"cal{REF_DAYS}_index.csv.gz",
                             S035 / "features" / f"cal{REF_DAYS}_totals.csv")
    if ref_emb.exists() and ref_index.exists():
        ref = pd.read_csv(ref_index, dtype={"date": str, "code": str})
        ref["row"] = np.arange(len(ref))
        stored = np.load(ref_emb, mmap_mode="r")
        by_day = {d: g for d, g in ref[ref["date"].isin(calendar[5::CHECK_EVERY])].groupby("date")}
        worst = 0.0
        for t, g in by_day.items():
            codes, n, mean = aggregate([daily[d] for d in window_dates(t, REF_DAYS) if d in daily])
            if not (np.array_equal(codes, g["code"].to_numpy().astype("U6")) and np.array_equal(n, g["n"].to_numpy())):
                raise SystemExit(f"{t}: 4일 창의 종목·기사 수가 035와 다름 -> 집계 코드를 확인하세요.")
            worst = max(worst, float(np.abs(mean.astype(np.float16).astype(np.float32)
                                            - stored[g["row"].to_numpy()].astype(np.float32)).max()))
        print(f"035와 대조: {len(by_day)}개 거래일의 종목·기사 수 일치, 임베딩 원소의 최대 차이 {worst:.5f}")
        if not worst < CHECK_TOL:
            raise SystemExit("4일 창의 임베딩이 035와 다름 -> 중단합니다.")
    else:
        print("035의 4일 창 저장 결과가 없어 대조를 건너뜀")

    FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    for days in todo:
        index_parts, vectors, totals = [], [], {}
        for t in tqdm(calendar, desc=f"{days}일 창"):
            dates = window_dates(t, days)
            total = sum(n_articles.get(d, 0) for d in dates)
            if total:
                totals[t] = int(total)
            parts = [daily[d] for d in dates if d in daily]
            if not parts:
                continue
            codes, n, mean = aggregate(parts)
            index_parts.append(pd.DataFrame({"date": t, "code": codes, "n": n}))
            vectors.append(mean.astype(np.float16))
        emb_out, index_out, totals_out = emb_paths(days)
        index = pd.concat(index_parts, ignore_index=True)
        pd.Series(totals, name="n_articles").rename_axis("date").sort_index().to_csv(totals_out)
        index.to_csv(index_out, index=False)
        np.save(emb_out, np.concatenate(vectors))
        print(f"저장 완료 -> {emb_out} (뉴스가 있는 종목×거래일 {len(index):,}행)")
        del vectors


# ===========================================================================
# 데이터
# ===========================================================================

def news_count(n: pd.Series, dates: pd.Series, totals_path: Path) -> np.ndarray:
    totals = pd.read_csv(totals_path, dtype={"date": str}).set_index("date")["n_articles"]
    ratio = n.fillna(0) / dates.map(totals)
    return np.log1p(ratio.fillna(0) * 1e4).to_numpy(dtype=np.float32)




def merge_index(df: pd.DataFrame, days: int) -> pd.DataFrame:
    """df 행 순서에 맞춘 (n, emb_row). 그 창에 기사가 없는 행은 NaN."""
    index = pd.read_csv(emb_paths(days)[1], dtype={"date": str, "code": str})
    index["emb_row"] = np.arange(len(index))
    merged = df[["date", "code"]].merge(index, on=["date", "code"], how="left", validate="one_to_one")
    assert len(merged) == len(df)
    return merged




def load_base() -> tuple:
    """공통 표본의 (표, 약한 baseline 행렬, 거래일 달력). 표에는 타깃·순위와 4일 창의 뉴스 여부·news_cnt가 있다."""
    require([PANEL_PATH, FEATURE_PATH, *emb_paths(REF_DAYS)])
    panel = load_source_panel()
    names = [str(f) for f in panel["features"]]
    with np.load(FEATURE_PATH) as z:
        common = z["common"]
        extra = {k: z[k] for k in ("beta_252", "vol_60")}
        targets = {h: z[f"y{h}"] for h in HORIZONS}
    if common.sum() != EXPECTED_COMMON_ROWS or len(common) != len(panel["date"]):
        raise SystemExit("features.npz가 예상과 다름 -> feature 단계를 다시 실행하세요.")
    df = pd.DataFrame({"date": panel["date"][common].astype(str), "code": panel["code"][common].astype(str)})
    for h in HORIZONS:
        df[f"y{h}"] = targets[h][common]
        df[f"rank{h}"] = df.groupby("date")[f"y{h}"].rank(pct=True) - 0.5
    columns = {"beta_252": extra["beta_252"][common], "vol_60": extra["vol_60"][common],
               **{new: panel["X"][common, names.index(old)] for new, old in REUSED.items()}}
    X_weak = np.column_stack([columns[f] for f in WEAK_FEATURES]).astype(np.float32)
    X_weak[~np.isfinite(X_weak)] = np.nan

    ref = merge_index(df, REF_DAYS)
    df["has_ref"] = ref["n"].notna()
    df["cnt_ref"] = news_count(ref["n"], df["date"], emb_paths(REF_DAYS)[2])
    return df, X_weak, panel["calendar"].astype(str)


def variant_news(df: pd.DataFrame, variant: str) -> tuple:
    """버전별 (뉴스가 있는 행, news_cnt, 임베딩 행 번호). 모든 버전에서 뉴스가 있는 행과 news_cnt는 4일 창의 것이다."""
    days = window_of(variant)
    require(list(emb_paths(days)))
    long = merge_index(df, days)
    has = df["has_ref"].to_numpy()
    # 긴 창은 4일 창을 포함하므로, 4일에 기사가 있는 행은 긴 창에도 있어야 한다
    if not long["n"].notna().to_numpy()[has].all():
        raise SystemExit(f"{variant}: 4일 창에는 있는데 {days}일 창에 없는 행이 있음 -> agg 결과를 확인하세요.")
    return has, df["cnt_ref"].to_numpy(dtype=np.float32), long["emb_row"].to_numpy()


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
# 단계 3: MLP 점수 (035와 같은 방식)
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




def score_path(variant: str, h: int, year: int) -> Path:
    return MLP_DIR / variant / f"h{h}__{year}.npz"




def stage_mlp(device: str) -> None:
    header(f"[mlp] 버전 {VARIANTS} × 기간 {HORIZONS} × 연도 {MLP_YEARS[0]}~{MLP_YEARS[-1]} × 시드 {len(MLP_SEEDS)}개")
    import torch

    df, _, calendar = load_base()
    dates = df["date"].to_numpy().astype(str)
    day_index = np.searchsorted(calendar, dates)
    alone = []
    for variant in VARIANTS:
        has, _, emb_row = variant_news(df, variant)
        covered = np.flatnonzero(has)
        print(f"{variant}: 뉴스가 있는 행 {len(covered):,} ({has.mean():.1%})")
        emb = np.load(emb_paths(window_of(variant))[0], mmap_mode="r")
        if emb.shape[1] != MLP_LAYERS[0]:
            raise SystemExit(f"임베딩 차원 {emb.shape[1]} != {MLP_LAYERS[0]}")
        X = torch.from_numpy(np.ascontiguousarray(emb[emb_row[covered].astype(np.int64)])).to(device)
        del emb
        cov_dates, cov_day = dates[covered], day_index[covered]
        (MLP_DIR / variant).mkdir(parents=True, exist_ok=True)
        for h in HORIZONS:
            y = torch.from_numpy(df[f"rank{h}"].to_numpy()[covered].astype(np.float32)).to(device)
            actual = df[f"y{h}"].to_numpy()[covered]
            for year in tqdm(MLP_YEARS, desc=f"{variant} h={h}"):
                out_path = score_path(variant, h, year)
                te = np.flatnonzero(np.char.startswith(cov_dates, str(year)))
                if out_path.exists():
                    with np.load(out_path) as z:
                        score = z["score"]
                else:
                    # 학습 경계: 평가 연도의 첫 거래일까지 21일 타깃이 확정된 행(그 전까지 누적)
                    first = np.searchsorted(calendar, f"{year}-01-01")
                    tr = np.flatnonzero(cov_day + MAX_H <= first)
                    assert cov_day[tr].max() + MAX_H <= first <= cov_day[te].min()
                    tr_t, te_t = torch.from_numpy(tr).to(device), torch.from_numpy(te).to(device)
                    score = np.mean([fit_mlp(X, y, tr_t, te_t, s) for s in MLP_SEEDS], axis=0).astype(np.float32)
                    tmp = out_path.with_name(f"{out_path.stem}.tmp.npz")
                    np.savez(tmp, rows=covered[te], score=score)       # df 안의 위치
                    tmp.replace(out_path)
                alone.append((variant, h, year, daily_ic(cov_dates[te], score, actual[te]).mean()))
            del y
        del X
        if device == "cuda":
            torch.cuda.empty_cache()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(alone, columns=["variant", "horizon", "year", "mlp_alone_ic"]).to_csv(
        RESULTS_DIR / "mlp_alone_ic.csv", index=False)


def load_mlp_scores(df: pd.DataFrame, variant: str, h: int) -> np.ndarray:
    """df 행마다 점수를 그날 뉴스가 있는 종목 안의 순위(pct rank − 0.5)로 돌려준다. 없으면 NaN."""
    raw = np.full(len(df), np.nan, dtype=np.float32)
    for year in MLP_YEARS:
        path = score_path(variant, h, year)
        if not path.exists():
            raise SystemExit(f"{variant}/{path.name}이 없음 -> mlp 단계를 먼저 끝내세요.")
        with np.load(path) as z:
            raw[z["rows"]] = z["score"]
    return (pd.Series(raw).groupby(df["date"].to_numpy()).rank(pct=True) - 0.5).to_numpy(dtype=np.float32)




# ===========================================================================
# 단계 4: walk-forward CV (weak와 버전별 뉴스 모델)
# ===========================================================================

def fit_predict(X_tr, y_tr, X_te, device: str) -> np.ndarray:
    model = xgb.XGBRegressor(n_estimators=N_TREES, max_depth=DEPTH, learning_rate=LR, tree_method="hist",
                             device=device, n_jobs=N_CORES, missing=np.nan, random_state=SEED)
    model.fit(X_tr, y_tr)
    return np.asarray(model.predict(X_te), dtype=float)




def stage_cv(device: str) -> None:
    models = ["weak", *VARIANTS]
    header(f"[cv] 모델 {models} × 기간 {len(HORIZONS)}개 × 연도 {len(CV_YEARS)}개 (device={device})")
    df, X_weak, calendar = load_base()
    dates = df["date"].to_numpy().astype(str)
    day_index = np.searchsorted(calendar, dates)
    assert (calendar[day_index] == dates).all()
    covered = df["has_ref"].to_numpy()       # IC를 따로 내는 "뉴스가 있는 행"은 모든 모델에서 4일 창의 행이다
    FOLDS_DIR.mkdir(parents=True, exist_ok=True)

    bar = tqdm(total=len(models) * len(HORIZONS) * len(CV_YEARS), desc="fits")
    for model in models:
        for h in HORIZONS:
            todo = [y for y in CV_YEARS if not (FOLDS_DIR / f"{model}__h{h}__{y}.csv").exists()]
            bar.update(len(CV_YEARS) - len(todo))
            if not todo:
                continue
            if model == "weak":
                X = X_weak
            else:
                _, count, _ = variant_news(df, model)
                X = np.hstack([X_weak, np.column_stack([count, load_mlp_scores(df, model, h)]).astype(np.float32)])
            for year in todo:
                te = np.flatnonzero(np.char.startswith(dates, str(year)))
                first = day_index[te].min()
                tr = np.flatnonzero(day_index + MAX_H <= first)
                assert day_index[tr].max() + MAX_H <= first < day_index[te].max()
                pred = fit_predict(X[tr], df[f"rank{h}"].to_numpy()[tr], X[te], device)
                actual = df[f"y{h}"].to_numpy()[te]
                ic = daily_ic(dates[te], pred, actual)
                cov = covered[te]
                ic_cov = daily_ic(dates[te][cov], pred[cov], actual[cov])
                res = pd.DataFrame({"variant": model, "horizon": h, "date": ic.index, "ic": ic.to_numpy(),
                                    "ic_cov": ic_cov.reindex(ic.index).to_numpy()})
                out_path = FOLDS_DIR / f"{model}__h{h}__{year}.csv"
                tmp = out_path.with_suffix(".tmp")
                res.to_csv(tmp, index=False)
                tmp.replace(out_path)
                bar.update()
    bar.close()
    cv = pd.concat([pd.read_csv(FOLDS_DIR / f"{m}__h{h}__{y}.csv", dtype={"date": str})
                    for m in models for h in HORIZONS for y in CV_YEARS], ignore_index=True)
    cv.to_csv(RESULTS_DIR / "cv_daily.csv", index=False)
    print(f"저장 완료 -> {RESULTS_DIR}/cv_daily.csv")


# ===========================================================================
# 단계 5: 요약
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




def by_date(table: pd.DataFrame, value: str = "ic") -> pd.Series:
    return table.set_index("date")[value].sort_index()




def plot_monthly(base: pd.Series, news: pd.Series, h: int, label: str, path: Path, ko: bool) -> None:
    """031의 cv_monthly와 같은 형식. 제목의 t는 월평균 차이의 paired t."""
    monthly = pd.DataFrame({"weak": base, "news": news})
    monthly = monthly.groupby(monthly.index.str[:7]).mean()
    x = pd.to_datetime(monthly.index, format="%Y-%m")
    d = monthly["news"] - monthly["weak"]
    delta, t = d.mean(), d.mean() / (d.std() / np.sqrt(len(d)))
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 8.5), sharex=True, gridspec_kw={"height_ratios": [1.5, 1]})
    fig.patch.set_facecolor("white")
    for col, color, text in (("weak", C_BASE, "약한 baseline 5개"), ("news", C_NEWS, label)):
        ax1.plot(x, monthly[col], color=color, lw=0.8, alpha=0.5)
        ax1.plot(x, monthly[col].rolling(12, min_periods=12).mean(), color=color, lw=2.2, label=text if ko else col)
    ax1.axhline(0, color=INK2, lw=1)
    ax1.set_ylabel("일별 Rank IC의 월평균" if ko else "Monthly mean of daily Rank IC", color=INK2)
    ax1.set_title(f"{h}거래일 예측: 일별 Rank IC (가는 선: 월평균, 굵은 선: 12개월 평균)" if ko
                  else f"{h}-day horizon: daily Rank IC", loc="left", fontsize=13, color=INK)
    ax1.legend(frameon=False, fontsize=10, loc="upper right")
    _style(ax1)
    ax2.bar(x, d.to_numpy(), width=25, color=C_NEWS, label="월평균 차이" if ko else "monthly mean difference")
    ax2.plot(x, d.rolling(12, min_periods=12).mean(), color=INK, lw=2, label="12개월 평균" if ko else "12-month mean")
    ax2.axhline(0, color=INK2, lw=1)
    ax2.set_ylabel("차이 (뉴스 - baseline)" if ko else "news - baseline", color=INK2)
    ax2.set_title(f"월평균 차이: 평균 {delta:+.5f}, t = {t:.2f}, 플러스 {int((d > 0).sum())}/{len(d)}개월" if ko
                  else f"Difference: mean {delta:+.5f}, t = {t:.2f}", loc="left", fontsize=12, color=INK)
    ax2.legend(frameon=False, fontsize=9, loc="upper right")
    _style(ax2)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)




def stage_report(device: str) -> None:
    header("[report] 긴 창의 증분과 4일 창과의 직접 비교")
    require([RESULTS_DIR / "cv_daily.csv"])
    cv = pd.read_csv(RESULTS_DIR / "cv_daily.csv", dtype={"date": str})
    df, _, _ = load_base()
    coverage = float(df["has_ref"].mean())
    alone = None
    if (RESULTS_DIR / "mlp_alone_ic.csv").exists():
        a = pd.read_csv(RESULTS_DIR / "mlp_alone_ic.csv")
        alone = a[a["year"] >= CV_YEARS[0]].groupby(["variant", "horizon"])["mlp_alone_ic"].mean()

    rows, yearly, series, cov_series = [], [], {}, {}
    for h in HORIZONS:
        part = cv[(cv["variant"] == "weak") & (cv["horizon"] == h)]
        weak, weak_cov = by_date(part), by_date(part, "ic_cov")
        series[("weak", h)], cov_series[("weak", h)] = weak, weak_cov
        for variant in VARIANTS:
            part = cv[(cv["variant"] == variant) & (cv["horizon"] == h)]
            series[(variant, h)], cov_series[(variant, h)] = by_date(part), by_date(part, "ic_cov")
            if not series[(variant, h)].index.equals(weak.index):
                raise SystemExit(f"{variant} h={h}: 평가 날짜가 weak와 다름 -> cv 결과를 확인하세요.")
        ref_news, ref_cov = series[(REF_VARIANT, h)], cov_series[(REF_VARIANT, h)]
        for variant in VARIANTS:
            news, news_cov = series[(variant, h)], cov_series[(variant, h)]
            delta = news - weak
            mean, t = newey_west(delta, NW_LAG)
            cov_mean, cov_t = newey_west(news_cov - weak_cov, NW_LAG)
            row = {"variant": variant, "window_days": window_of(variant), "horizon": h, "coverage": coverage,
                   "weak_ic": weak.mean(), "news_ic": news.mean(), "delta": mean, "delta_nw_t": t,
                   **{f"delta_nw_t_lag{L}": newey_west(delta, L)[1] for L in NW_LAG_CHECK},
                   "delta_monthly_t": monthly_t(delta), "increment_found": bool(t >= T_THRESHOLD),
                   "covered_delta": cov_mean, "covered_delta_nw_t": cov_t}
            if variant != REF_VARIANT:           # 직접 비교의 기준은 4일 창이므로 기준 자신은 비워 둔다
                gap = news - ref_news
                gap_mean, gap_t = newey_west(gap, NW_LAG)
                row.update({"gap_vs_cal4": gap_mean, "gap_nw_t": gap_t,
                            **{f"gap_nw_t_lag{L}": newey_west(gap, L)[1] for L in NW_LAG_CHECK},
                            "gap_monthly_t": monthly_t(gap)})
                row["covered_gap_vs_cal4"], row["covered_gap_nw_t"] = newey_west(news_cov - ref_cov, NW_LAG)
            if alone is not None:
                row["mlp_alone_ic"] = alone.get((variant, h), np.nan)
            rows.append(row)
            for year, v in delta.groupby(delta.index.str[:4]).mean().items():
                yearly.append((variant, h, int(year), v))
    summary = pd.DataFrame(rows)
    yearly = pd.DataFrame(yearly, columns=["variant", "horizon", "year", "delta"])

    # 4 → 14 → 28일 순서
    steps = []
    for h in HORIZONS:
        ics = [series[(f"masked{w}", h)] for w in ALL_WINDOWS]
        means = [s.mean() for s in ics]
        gap_mean, gap_t = newey_west(ics[2] - ics[1], NW_LAG)
        steps.append((h, *means, bool(means[0] > means[1] > means[2]), gap_mean, gap_t))
    steps = pd.DataFrame(steps, columns=["horizon", "ic_4d", "ic_14d", "ic_28d", "monotone_decrease",
                                         "gap_28_minus_14", "gap_28_minus_14_nw_t"])

    # 다른 실험의 창(038의 5달력일, 035의 5거래일)까지 한 표에. 직접 비교의 기준은 4달력일 창
    others = (("5달력일 (038)", S038 / "results" / "cv_daily.csv"), ("5거래일 (035)", S035 / "results_mlp" / "cv_daily.csv"))
    table = []
    for h in HORIZONS:
        entries = [(f"{w}달력일 (039)", coverage, series[("weak", h)], series[(f"masked{w}", h)]) for w in ALL_WINDOWS]
        for label, path in others:
            if path.exists():
                o = pd.read_csv(path, dtype={"date": str})
                o = o[o["horizon"] == h]
                entries.append((label, np.nan, by_date(o[o["model"] == "weak"]), by_date(o[o["model"] == "weak_news"])))
        for label, cov, weak, news in entries:
            mean, t = newey_west(news - weak, NW_LAG)
            gap_mean, gap_t = newey_west(news - series[(REF_VARIANT, h)], NW_LAG)
            table.append((h, label, cov, mean, t, gap_mean, gap_t))
    table = pd.DataFrame(table, columns=["horizon", "window", "coverage", "delta", "delta_nw_t",
                                         "gap_vs_cal4", "gap_nw_t"])

    # 035(cal4)의 저장 결과와의 재현 확인: 같은 설정이면 4일 창의 IC가 거의 같아야 한다
    repro = None
    path_035 = S035 / "results_mlp_cal4" / "cv_daily.csv"
    if path_035.exists():
        o = pd.read_csv(path_035, dtype={"date": str})
        repro = []
        for h in HORIZONS:
            o_h = o[o["horizon"] == h]
            weak_gap = (series[("weak", h)] - by_date(o_h[o_h["model"] == "weak"])).abs().max()
            news_gap = (series[(REF_VARIANT, h)] - by_date(o_h[o_h["model"] == "weak_news"])).abs().max()
            repro.append((h, weak_gap, news_gap))
        repro = pd.DataFrame(repro, columns=["horizon", "max_abs_weak_ic_gap", "max_abs_news_ic_gap"])

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    summary.to_csv(RESULTS_DIR / "summary.csv", index=False)
    steps.to_csv(RESULTS_DIR / "window_steps.csv", index=False)
    table.to_csv(RESULTS_DIR / "all_windows.csv", index=False)
    yearly.to_csv(RESULTS_DIR / "yearly.csv", index=False)
    if repro is not None:
        repro.to_csv(RESULTS_DIR / "repro_035.csv", index=False)

    header(f"뉴스의 증분(delta)과 4일 창과의 직접 비교(gap_vs_cal4 = IC(해당 버전) − IC(4일)). 뉴스가 있는 행 {coverage:.1%}")
    for variant in VARIANTS:
        print(f"\n[{variant}]")
        print(summary[summary["variant"] == variant].set_index("horizon").drop(columns="variant").T.to_string())
    header("4 → 14 → 28일")
    print(steps.to_string(index=False, float_format=lambda v: f"{v:+.5f}"))
    header("창 전체 비교")
    print(table.to_string(index=False, float_format=lambda v: f"{v:+.4f}"))
    if repro is not None:
        header("035(cal4)의 저장 결과와의 재현 확인 (일별 IC의 최대 절대 차이)")
        print(repro.to_string(index=False, float_format=lambda v: f"{v:.6f}"))
    main_row = summary[(summary["variant"] == MAIN_VARIANT) & (summary["horizon"] == MAIN_H)].iloc[0]
    verdict = ("28일이 유의하게 낮음 -> 희석 가설을 지지하는 근거" if main_row["gap_nw_t"] <= -T_THRESHOLD else
               "28일이 유의하게 높음 -> 희석 가설과 반대" if main_row["gap_nw_t"] >= T_THRESHOLD else
               "4일과의 차이를 확인하지 못함")
    print(f"\n[주 판정] {MAIN_VARIANT}, h={MAIN_H}: IC(28일) − IC(4일) = {main_row['gap_vs_cal4']:+.5f}, "
          f"Newey-West t = {main_row['gap_nw_t']:.2f} -> {verdict}")

    ko = _setup_font()
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    for variant in VARIANTS:
        for h in HORIZONS:
            plot_monthly(series[("weak", h)], series[(variant, h)], h,
                         f"약한 baseline + 뉴스(임베딩 MLP, {window_of(variant)}달력일, 고정 표본)",
                         IMAGES_DIR / f"cv_monthly_{variant}_h{h}.png", ko)

    # 그래프: 4일 창과의 IC 차이와 대략적인 95% 구간(Newey-West)
    fig, axes = plt.subplots(1, len(HORIZONS), figsize=(13, 4.6), sharey=True)
    fig.patch.set_facecolor("white")
    longs = [f"masked{w}" for w in LONG_WINDOWS]
    for ax, h in zip(axes, HORIZONS):
        s = summary[summary["horizon"] == h].set_index("variant").loc[longs]
        err = 1.96 * (s["gap_vs_cal4"] / s["gap_nw_t"]).abs()
        ax.errorbar(range(len(longs)), s["gap_vs_cal4"], yerr=err, fmt="o", color=H_COLORS[h], capsize=4, ms=7)
        ax.axhline(0, color=INK2, lw=1)
        ax.set_xticks(range(len(longs)), [f"{w}일" if ko else str(w) for w in LONG_WINDOWS], fontsize=10)
        ax.set_xlim(-0.5, len(longs) - 0.5)
        ax.set_title(f"{h}거래일 예측" if ko else f"{h}-day", loc="left", fontsize=12, color=INK)
        _style(ax)
    axes[0].set_ylabel("IC(해당 창) - IC(4일 창)" if ko else "IC gap vs 4 days", color=INK2)
    fig.tight_layout()
    fig.savefig(IMAGES_DIR / "window_gap_vs_4d.png", dpi=180)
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
    unknown = [a for a in args if a not in STEPS]
    if unknown:
        raise SystemExit(f"알 수 없는 인자: {unknown} (가능: {list(STEPS)}, --device cuda|cpu)")
    for name in args or list(STEPS):
        STEPS[name](device)


if __name__ == "__main__":
    main()
