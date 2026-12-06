"""
monthly_news.py: 040 실험 — 월말 시점의 최근 28달력일 기사 임베딩 MLP 점수와 기사 수가, 다음 달 수익률 순위 예측에서
baseline에 증분 월별 Rank IC를 주는가? 매월 마지막 거래일의 행만 쓰는 월별 설계이고, 037·039의 함수를 복사해 쓴다.

- 행: 026 패널에서 매월 마지막 거래일의 (날짜, 종목). 타깃: 그 날 종가 → 다음 달 마지막 거래일 종가의 누적 수익률의
  날짜별 순위(pct rank − 0.5). 사이의 거래일 수익률이 하나라도 결측이면 제외(PREPROCESSING.md 9번: 거래정지·±30% 결측).
- 뉴스: 월말 거래일 t의 기사 날짜 t−W ~ t−1(달력일, 당일 제외) 기사의 기사 수 가중 평균 임베딩. W = 28(주), 14·4(보조).
- baseline 2개: weak(beta_252, log_mcap, mom_12_1, rev_21, vol_60), full(026의 31개). 뉴스 모델은 + news_cnt, news_mlp.
- walk-forward: 처음부터 누적, 평가 연도 2009~2021, 학습은 타깃이 평가 연도 첫 월말까지 확정된 행만. XGBoost와 MLP는
  연 1회 다시 학습한다. placebo(cs): 같은 월말 날짜·시총 3분위 안에서 뉴스 feature 2개를 묶음째 섞는다(W=28만, 20개).

저장 결과를 데이터로 읽는다 (코드 import 없음).
  - 026_news_sent_daily_5d/features/panel.npz
  - 035_weak_baseline_news/features/features.npz (beta_252, vol_60)
  - 030_news_kfdeberta_mlp_5d/features/emb_day/, news_days.csv

실행 순서 (단계별 캐시, 끝난 단계는 건너뜀):
  feature : 월말 행과 다음 달 수익률 타깃
  agg     : 월말 날짜의 4·14·28일 창 평균 임베딩
  mlp     : 창 3개 × 연도 20개 × 시드 5개 (이어서 실행)
  cv      : baseline 2 × (base, 뉴스 모델 3, placebo 20) × 연도 13 (이어서 실행)
  report  : 증분, placebo 비교, 연도별, 그래프

2001-01 ~ 2021-12만 사용한다.

사용법 (프로젝트 루트에서):
    uv run python members/wooooooooook/040_monthly_news/monthly_news.py
    uv run python members/wooooooooook/040_monthly_news/monthly_news.py report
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
S035 = BASE_DIR.parent / "035_weak_baseline_news" / "features"
PANEL_PATH = S026 / "panel.npz"
BETA_VOL_PATH = S035 / "features.npz"

FEATURES_DIR = BASE_DIR / "features"
MONTHLY_PATH = FEATURES_DIR / "monthly.npz"
MLP_DIR = FEATURES_DIR / "mlp_scores"
RESULTS_DIR = BASE_DIR / "results"
FOLDS_DIR = RESULTS_DIR / "folds"
IMAGES_DIR = BASE_DIR / "images"

DATA_END = "2021-12-31"
CV_YEARS = list(range(2009, 2022))
N_CORES = os.cpu_count() or 1
N_WORKERS = min(N_CORES, 32)

# --- 설계 (결과를 보기 전에 정함) ---
MAIN_WINDOW = 28
WINDOWS = [28, 14, 4]                          # 28이 주, 나머지는 보조(placebo 없음)
BASELINES = {"weak": "약한 baseline 5개", "full": "전체 baseline 31개"}
WEAK_FEATURES = ["beta_252", "log_mcap", "mom_12_1", "rev_21", "vol_60"]
WEAK_FROM_PANEL = {"log_mcap": "log_mktcap", "mom_12_1": "mom_12_2", "rev_21": "ret_1m"}
N_PLACEBO = 20
NW_LAG = 3                                     # 월별 계열의 Newey-West lag. 1과 6도 함께 보고
NW_LAG_CHECK = [1, 6]
T_THRESHOLD = 2.0
MIN_STOCKS = 10                                # 한 달의 종목이 이보다 적으면 그 달 IC는 제외
NEWS_MODELS = [f"news_w{w}" for w in WINDOWS]
MODEL_NAMES = ["base", *NEWS_MODELS] + [f"placebo_cs_{i:02d}" for i in range(N_PLACEBO)]
MAIN_MODEL = f"news_w{MAIN_WINDOW}"

# --- MLP (035·037과 동일, 튜닝하지 않음) ---
MLP_YEARS = list(range(2002, 2022))
MLP_LAYERS = (768, 8, 8, 1)
MLP_INPUT_DROPOUT = 0.2
MLP_LR, MLP_WEIGHT_DECAY = 1e-3, 1e-2
MLP_BATCH, MLP_EPOCHS = 2048, 5
MLP_SEEDS = (0, 1, 2, 3, 4)

# --- XGBoost (034·035·037과 동일) ---
N_TREES, DEPTH, LR, SEED = 500, 4, 0.05, 42

C_BASE, C_NEWS = "#8a8985", "#2a78d6"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e3e2de"


def header(title: str) -> None:
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


def require(paths: list) -> None:
    missing = [p for p in paths if not p.exists() or (p.is_file() and p.stat().st_size == 0)]
    if missing:
        raise SystemExit("필요한 파일이 없음:\n" + "\n".join(map(str, missing)))


def emb_paths(days: int) -> tuple:
    """(임베딩, 색인, 전체 기사 수)."""
    return (FEATURES_DIR / f"w{days}_emb.npy", FEATURES_DIR / f"w{days}_index.csv.gz",
            FEATURES_DIR / f"w{days}_totals.csv")


def mlp_score_path(days: int, year: int) -> Path:
    return MLP_DIR / f"w{days}" / f"{year}.npz"


# ===========================================================================
# 단계 1: 월말 행과 다음 달 수익률 타깃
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


def daily_returns(tickers: list) -> pd.DataFrame:
    """날짜×종목 일간 수익률. PREPROCESSING.md 9번: 거래정지 전후와 ±30% 초과는 결측."""
    price = load_wide("daily_price_adjusted", ["수정종가", "거래량"], tickers)
    close, volume = price["수정종가"], price["거래량"]
    ret = close.pct_change(fill_method=None)
    halted = (volume == 0) | (volume.shift(1) == 0)
    return ret.where(~halted & (ret.abs() <= 0.30))


def stage_feature(device: str) -> None:
    header("[feature] 월말 행과 다음 달 수익률 타깃")
    if MONTHLY_PATH.exists() and MONTHLY_PATH.stat().st_size > 0:
        try:
            with np.load(MONTHLY_PATH) as z:
                for k in z.files:
                    z[k]                      # object 배열이 들어 있는 이전 형식이면 여기서 ValueError
            print(f"이미 존재 -> {MONTHLY_PATH}")
            return
        except ValueError:
            print(f"{MONTHLY_PATH}가 이전 형식(object 배열) -> 다시 만듭니다")
    require([PANEL_PATH, BETA_VOL_PATH])
    with np.load(PANEL_PATH) as z:
        dates, codes = z["date"].astype(str), z["code"].astype(str)
        calendar = z["calendar"].astype(str)
        names = [str(f) for f in z["features"]]
        X_full = z["X"]
    with np.load(BETA_VOL_PATH) as z:
        beta, vol = z["beta_252"], z["vol_60"]
    if len(beta) != len(dates):
        raise SystemExit("035의 beta/vol와 026 패널의 행수가 다름 -> 같은 패널인지 확인하세요.")

    # 월말 거래일: 패널 달력에서 달마다 마지막 날
    cal = pd.Series(calendar)
    month_end = cal.groupby(cal.str[:7]).max().to_numpy().astype(str)
    month_end = month_end[month_end <= DATA_END]
    next_end = dict(zip(month_end[:-1], month_end[1:]))        # 마지막 달(2021-12)은 다음 월말이 없어 타깃 없음
    print(f"월말 거래일 {len(month_end)}개 ({month_end[0]} ~ {month_end[-1]})")

    ret = daily_returns(sorted(set(codes)))
    if not set(month_end) <= set(ret.index):
        raise SystemExit("월말 거래일 일부가 가격 데이터의 날짜에 없음 -> 달력을 확인하세요.")
    log_ret = np.log1p(ret)
    cum = log_ret.fillna(0.0).cumsum()
    miss = log_ret.isna().astype(int).cumsum()
    row_of = {d: i for i, d in enumerate(ret.index)}

    keep = np.flatnonzero(np.isin(dates, month_end))
    d_k, c_k = dates[keep], codes[keep]
    col = ret.columns.get_indexer(c_k)
    assert (col >= 0).all()
    end = np.array([next_end.get(d, "") for d in d_k])
    target = np.full(len(keep), np.nan, dtype=np.float64)
    has_end = end != ""
    a = np.array([row_of[d] for d in d_k[has_end]])
    b = np.array([row_of[d] for d in end[has_end]])
    cm, ms = cum.to_numpy(), miss.to_numpy()
    c_he = col[has_end]
    ok = (ms[b, c_he] - ms[a, c_he]) == 0                      # 사이 거래일 수익률이 모두 있어야 함
    value = np.expm1(cm[b, c_he] - cm[a, c_he])
    target[np.flatnonzero(has_end)[ok]] = value[ok]
    print(f"월말 행 {len(keep):,}개, 다음 달 타깃이 있는 행 {np.isfinite(target).sum():,}개 ({np.isfinite(target).mean():.1%})")

    columns = {"beta_252": beta[keep], "vol_60": vol[keep],
               **{k: X_full[keep, names.index(v)] for k, v in WEAK_FROM_PANEL.items()}}
    X_weak = np.column_stack([columns[f] for f in WEAK_FEATURES]).astype(np.float32)
    X_weak[~np.isfinite(X_weak)] = np.nan
    X31 = X_full[keep].astype(np.float32)
    size = X_full[keep, names.index("log_mktcap")]

    FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    tmp = FEATURES_DIR / "monthly.tmp.npz"
    np.savez(tmp, date=d_k, code=c_k, target=target, target_end=end, X_weak=X_weak, X_full=X31,
             size=size.astype(np.float32), calendar=calendar, month_end=month_end,
             feature_names=np.array(names))
    tmp.replace(MONTHLY_PATH)
    print(f"저장 완료 -> {MONTHLY_PATH}")


# ===========================================================================
# 단계 2: 월말 날짜의 평균 임베딩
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
    header(f"[agg] 월말 날짜의 최근 {WINDOWS}달력일 평균 임베딩")
    todo = [w for w in WINDOWS if not all(p.exists() and p.stat().st_size > 0 for p in emb_paths(w))]
    if not todo:
        print("이미 존재 -> " + ", ".join(str(emb_paths(w)[0]) for w in WINDOWS))
        return
    require([MONTHLY_PATH, S030 / "emb_day", S030 / "news_days.csv"])
    with np.load(MONTHLY_PATH) as z:
        month_end = [str(d) for d in z["month_end"]]
    n_articles = dict(pd.read_csv(S030 / "news_days.csv", dtype={"date": str}).itertuples(index=False, name=None))
    need = sorted({d for t in month_end for w in todo for d in window_dates(t, w)})
    files = {p.stem: p for p in (S030 / "emb_day").glob("*.npz")}
    daily = {}
    for d in tqdm([d for d in need if d in files], desc="load emb_day"):
        with np.load(files[d]) as z:
            n = z["n"].astype(np.int64)
            daily[d] = (z["codes"].astype("U6"), n, z["mean"].astype(np.float32) * n[:, None].astype(np.float32))

    FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    for days in todo:
        index_parts, vectors, totals = [], [], {}
        for t in tqdm(month_end, desc=f"{days}일 창"):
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
        print(f"저장 완료 -> {emb_out} (뉴스가 있는 종목×월말 {len(index):,}행)")


# ===========================================================================
# 데이터
# ===========================================================================

def load_dataset() -> tuple:
    """(표, weak 행렬, full 행렬, 거래일 달력). 표: 타깃이 있는 월말 행, 타깃 순위, 학습 경계용 day_index·end_index."""
    require([MONTHLY_PATH])
    with np.load(MONTHLY_PATH) as z:
        d = {k: z[k] for k in z.files}
    calendar = d["calendar"].astype(str)
    df = pd.DataFrame({"date": d["date"].astype(str), "code": d["code"].astype(str), "y": d["target"],
                       "target_end": d["target_end"].astype(str), "size": d["size"]})
    keep = np.isfinite(df["y"].to_numpy())
    df = df[keep].reset_index(drop=True)
    X_weak, X_full = d["X_weak"][keep], d["X_full"][keep]
    df["rank"] = df.groupby("date")["y"].rank(pct=True) - 0.5
    df["day_index"] = np.searchsorted(calendar, df["date"].to_numpy())
    df["end_index"] = np.searchsorted(calendar, df["target_end"].to_numpy())
    pct = df.groupby("date")["size"].rank(pct=True)
    df["size_t"] = pd.cut(pct, [0, 1 / 3, 2 / 3, 1.0], labels=[0, 1, 2], include_lowest=True).astype(float).fillna(1).astype(int)
    return df, X_weak, X_full, calendar


def news_columns(df: pd.DataFrame, days: int) -> pd.DataFrame:
    """df 행마다 (n, emb_row, news_cnt). 그 창에 기사가 없으면 n·emb_row는 NaN, news_cnt는 0."""
    require(list(emb_paths(days)))
    index = pd.read_csv(emb_paths(days)[1], dtype={"date": str, "code": str})
    index["emb_row"] = np.arange(len(index))
    merged = df[["date", "code"]].merge(index, on=["date", "code"], how="left", validate="one_to_one")
    totals = pd.read_csv(emb_paths(days)[2], dtype={"date": str}).set_index("date")["n_articles"]
    ratio = merged["n"].fillna(0) / merged["date"].map(totals)
    merged["news_cnt"] = np.log1p(ratio.fillna(0) * 1e4).to_numpy(dtype=np.float32)
    return merged


def daily_ic(dates: np.ndarray, pred: np.ndarray, actual: np.ndarray) -> pd.Series:
    """날짜별 Spearman 상관(Rank IC). 종목이 MIN_STOCKS개 미만인 날은 제외."""
    tmp = pd.DataFrame({"date": dates, "pred": np.asarray(pred, dtype=float),
                        "actual": np.asarray(actual, dtype=float)}).dropna()
    g = tmp.groupby("date")
    tmp["p"] = g["pred"].rank()
    tmp["a"] = g["actual"].rank()
    tmp["p"] -= tmp.groupby("date")["p"].transform("mean")
    tmp["a"] -= tmp.groupby("date")["a"].transform("mean")
    tmp["pa"], tmp["pp"], tmp["aa"] = tmp["p"] * tmp["a"], tmp["p"] ** 2, tmp["a"] ** 2
    s = tmp.groupby("date")[["pa", "pp", "aa"]].sum()
    s = s[tmp.groupby("date").size() >= MIN_STOCKS]
    return (s["pa"] / np.sqrt(s["pp"] * s["aa"])).replace([np.inf, -np.inf], np.nan).dropna()


def train_rows(df: pd.DataFrame, year: int, pool: np.ndarray = None) -> tuple:
    """(학습 행 위치, 평가 행 위치). 학습: 타깃이 평가 연도 첫 월말까지 확정된 행(end_index ≤ 첫 평가 월말). pool로 후보 제한."""
    dates = df["date"].to_numpy()
    idx = np.arange(len(df)) if pool is None else pool
    te = idx[np.char.startswith(dates[idx].astype(str), str(year))]
    first = df["day_index"].to_numpy()[te].min()
    tr = idx[df["end_index"].to_numpy()[idx] <= first]
    assert df["end_index"].to_numpy()[tr].max() <= first <= df["day_index"].to_numpy()[te].min()
    return tr, te


# ===========================================================================
# 단계 3: 임베딩 → 768-8-8-1 MLP 점수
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
    header(f"[mlp] 창 {WINDOWS} × 연도 {MLP_YEARS[0]}~{MLP_YEARS[-1]} × 시드 {len(MLP_SEEDS)}개 (월말 행만 학습)")
    import torch

    df, _, _, _ = load_dataset()
    dates = df["date"].to_numpy().astype(str)
    alone = []
    for days in WINDOWS:
        news = news_columns(df, days)
        covered = np.flatnonzero(news["n"].notna().to_numpy())     # df에서 뉴스가 있는 행의 위치
        print(f"[{days}일 창] 뉴스가 있는 월말 행 {len(covered):,} / {len(df):,} ({len(covered) / len(df):.1%})")
        emb = np.load(emb_paths(days)[0])
        X = torch.from_numpy(np.ascontiguousarray(emb[news["emb_row"].to_numpy()[covered].astype(np.int64)])).to(device)
        del emb
        y = torch.from_numpy(df["rank"].to_numpy()[covered].astype(np.float32)).to(device)
        actual = df["y"].to_numpy()[covered]
        sub = df.iloc[covered].reset_index(drop=True)
        for year in tqdm(MLP_YEARS, desc=f"w{days} years"):
            out_path = mlp_score_path(days, year)
            tr, te = train_rows(sub, year)
            if out_path.exists():
                with np.load(out_path) as z:
                    score = z["score"]
            else:
                tr_t, te_t = torch.from_numpy(tr).to(device), torch.from_numpy(te).to(device)
                score = np.mean([fit_mlp(X, y, tr_t, te_t, seed) for seed in MLP_SEEDS], axis=0).astype(np.float32)
                out_path.parent.mkdir(parents=True, exist_ok=True)
                tmp = out_path.with_suffix(".tmp.npz")
                np.savez(tmp, rows=covered[te], score=score)      # df 안의 위치
                tmp.replace(out_path)
            ic = daily_ic(dates[covered[te]], score, actual[te])
            alone.append((days, year, len(tr), len(te), ic.mean(), len(ic)))
            tqdm.write(f"  w{days} {year}: 학습 {len(tr):,}행, 예측 {len(te):,}행, 뉴스가 있는 종목 안의 점수 단독 월별 IC {ic.mean():+.4f} ({len(ic)}개월)")
        if device == "cuda":
            del X, y
            torch.cuda.empty_cache()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(alone, columns=["window", "year", "n_train", "n_eval", "mlp_alone_ic", "n_months"]).to_csv(
        RESULTS_DIR / "mlp_alone_ic.csv", index=False)


def load_news_block(df: pd.DataFrame, days: int) -> np.ndarray:
    """(news_cnt, news_mlp) 열. news_mlp는 그 월말에 뉴스가 있는 종목 안의 MLP 점수 순위(pct rank − 0.5), 없으면 NaN."""
    raw = np.full(len(df), np.nan, dtype=np.float32)
    for year in MLP_YEARS:
        path = mlp_score_path(days, year)
        if not path.exists():
            raise SystemExit(f"{path}이 없음 -> mlp 단계를 먼저 끝내세요.")
        with np.load(path) as z:
            raw[z["rows"]] = z["score"]
    rank = (pd.Series(raw).groupby(df["date"].to_numpy()).rank(pct=True) - 0.5).to_numpy(dtype=np.float32)
    return np.column_stack([news_columns(df, days)["news_cnt"].to_numpy(dtype=np.float32), rank])


# ===========================================================================
# 단계 4: walk-forward CV
# ===========================================================================

def fit_predict(X_tr, y_tr, X_te, device: str) -> np.ndarray:
    model = xgb.XGBRegressor(n_estimators=N_TREES, max_depth=DEPTH, learning_rate=LR, tree_method="hist",
                             device=device, n_jobs=N_CORES, missing=np.nan, random_state=SEED)
    model.fit(X_tr, y_tr)
    return np.asarray(model.predict(X_te), dtype=float)


def stage_cv(device: str) -> None:
    header(f"[cv] baseline {list(BASELINES)} × 모델 {len(MODEL_NAMES)}개 × 연도 {len(CV_YEARS)}개 (device={device})")
    df, X_weak, X_full, _ = load_dataset()
    blocks = {f"news_w{w}": load_news_block(df, w) for w in WINDOWS}
    main_block = blocks[MAIN_MODEL]
    print(f"월말 행 {len(df):,}, 월 {df['date'].nunique()}개, 28일 창에서 뉴스가 있는 행 {np.isfinite(main_block[:, 1]).mean():.1%}")
    X_by = {"weak": X_weak, "full": X_full}
    dates = df["date"].to_numpy().astype(str)
    actual, y_rank = df["y"].to_numpy(), df["rank"].to_numpy()
    covered = np.isfinite(main_block[:, 1])
    groups_cs = list(df.groupby(["date", "size_t"]).indices.values())
    FOLDS_DIR.mkdir(parents=True, exist_ok=True)

    bar = tqdm(total=len(BASELINES) * len(MODEL_NAMES) * len(CV_YEARS), desc="fits")
    for year in CV_YEARS:
        tr, te = train_rows(df, year)
        for name in MODEL_NAMES:
            todo = [b for b in BASELINES if not (FOLDS_DIR / f"{b}__{name}__{year}.csv").exists()]
            bar.update(len(BASELINES) - len(todo))
            if not todo:
                continue
            block = None
            if name in blocks:
                block = blocks[name]
            elif name.startswith("placebo"):
                k = int(name.rsplit("_", 1)[1])
                rng = np.random.default_rng(SEED + 10_000 * k + year)
                perm = np.arange(len(df))
                for g in groups_cs:
                    perm[g] = rng.permutation(g)
                block = main_block[perm]
            for baseline in todo:
                X = X_by[baseline] if block is None else np.hstack([X_by[baseline], block])
                pred = fit_predict(X[tr], y_rank[tr], X[te], device)
                ic = daily_ic(dates[te], pred, actual[te])
                cov = covered[te]
                ic_cov = daily_ic(dates[te][cov], pred[cov], actual[te][cov])
                res = pd.DataFrame({"baseline": baseline, "model": name, "date": ic.index, "ic": ic.to_numpy(),
                                    "ic_cov": ic_cov.reindex(ic.index).to_numpy()})
                out_path = FOLDS_DIR / f"{baseline}__{name}__{year}.csv"
                tmp = out_path.with_suffix(".tmp")
                res.to_csv(tmp, index=False)
                tmp.replace(out_path)
                bar.update()
        tqdm.write(f"  {year}: 학습 {min(dates[tr])} ~ {max(dates[tr])} ({len(tr):,}행), 평가 {len(te):,}행")
    bar.close()

    cv = pd.concat([pd.read_csv(FOLDS_DIR / f"{b}__{m}__{y}.csv", dtype={"date": str})
                    for b in BASELINES for m in MODEL_NAMES for y in CV_YEARS], ignore_index=True)
    cv.to_csv(RESULTS_DIR / "cv_monthly.csv", index=False)
    print(f"저장 완료 -> {RESULTS_DIR}/cv_monthly.csv")


# ===========================================================================
# 단계 5: 요약
# ===========================================================================

def newey_west(x: pd.Series, lag: int) -> tuple:
    """월별 계열의 평균과, 자기상관을 반영한(Bartlett 가중) 표준오차의 t."""
    v = x.dropna().to_numpy(dtype=float)
    n = len(v)
    e = v - v.mean()
    var = e @ e / n
    for k in range(1, min(lag, n - 1) + 1):
        var += 2 * (1 - k / (lag + 1)) * (e[k:] @ e[:-k]) / n
    return v.mean(), v.mean() / np.sqrt(var / n)


def plain_t(x: pd.Series) -> float:
    x = x.dropna()
    return x.mean() / (x.std() / np.sqrt(len(x)))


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
    header("[report] 월별 예측에서 뉴스의 증분과 placebo")
    require([RESULTS_DIR / "cv_monthly.csv"])
    cv = pd.read_csv(RESULTS_DIR / "cv_monthly.csv", dtype={"date": str})
    rows, yearly, ics = [], [], {}
    for baseline in BASELINES:
        part = cv[cv["baseline"] == baseline]
        ic = part.pivot_table(index="date", columns="model", values="ic").sort_index()
        icc = part.pivot_table(index="date", columns="model", values="ic_cov").sort_index()
        ics[baseline] = ic
        pl_cols = [c for c in ic.columns if c.startswith("placebo_cs_")]
        pl_delta = ic[pl_cols].sub(ic["base"], axis=0).mean().to_numpy()
        for model in NEWS_MODELS:
            delta = ic[model] - ic["base"]
            mean, t = newey_west(delta, NW_LAG)
            cov, cov_t = newey_west(icc[model] - icc["base"], NW_LAG)
            row = {"baseline": baseline, "model": model, "n_months": len(delta), "base_ic": ic["base"].mean(),
                   "news_ic": ic[model].mean(), "delta": mean, "delta_nw_t": t,
                   **{f"delta_nw_t_lag{L}": newey_west(delta, L)[1] for L in NW_LAG_CHECK},
                   "delta_plain_t": plain_t(delta), "positive_months": int((delta > 0).sum()),
                   "covered_delta": cov, "covered_delta_nw_t": cov_t}
            if model == MAIN_MODEL:                          # placebo는 28일 창만
                n_ge = int((pl_delta >= mean).sum())
                vs, vs_t = newey_west(ic[model] - ic[pl_cols].mean(axis=1), NW_LAG)
                row.update({"placebo_delta_mean": pl_delta.mean(), "placebo_delta_min": pl_delta.min(),
                            "placebo_delta_max": pl_delta.max(), "placebo_n_ge_news": n_ge,
                            "news_minus_placebo": vs, "news_minus_placebo_nw_t": vs_t,
                            "pass_rule": bool(t >= T_THRESHOLD and n_ge == 0)})
            rows.append(row)
            for year, v in delta.groupby(delta.index.str[:4]).mean().items():
                yearly.append((baseline, model, int(year), v))
    summary = pd.DataFrame(rows)
    yearly = pd.DataFrame(yearly, columns=["baseline", "model", "year", "delta"])
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    summary.to_csv(RESULTS_DIR / "summary.csv", index=False)
    yearly.to_csv(RESULTS_DIR / "yearly.csv", index=False)

    header(f"뉴스의 증분 (Δ = 월별 IC(뉴스 모델) − IC(base), Newey-West t lag {NW_LAG}). 주: {MAIN_MODEL}")
    for baseline, label in BASELINES.items():
        print(f"\n[{label}]")
        print(summary[summary["baseline"] == baseline].set_index("model").drop(columns="baseline").T.to_string())
    header("연도별 Δ (주 모델)")
    print(yearly[yearly["model"] == MAIN_MODEL].pivot(index="year", columns="baseline", values="delta")
          .to_string(float_format=lambda v: f"{v:+.4f}"))
    if (RESULTS_DIR / "mlp_alone_ic.csv").exists():
        header("MLP 점수 단독 월별 IC (뉴스가 있는 종목 안, 2009~2021 평균)")
        a = pd.read_csv(RESULTS_DIR / "mlp_alone_ic.csv")
        print(a[a["year"] >= CV_YEARS[0]].groupby("window")["mlp_alone_ic"].mean().to_string(float_format=lambda v: f"{v:+.4f}"))
    for r in summary[summary["model"] == MAIN_MODEL].to_dict("records"):
        print(f"\n[{BASELINES[r['baseline']]}] 채택 기준(Newey-West t ≥ {T_THRESHOLD} 이고 cs placebo {N_PLACEBO}개 전부보다 큼): "
              f"{'통과' if r['pass_rule'] else '미통과'} (t = {r['delta_nw_t']:.2f}, 뉴스 이상인 placebo {r['placebo_n_ge_news']}/{N_PLACEBO})")

    ko = _setup_font()
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    # 그래프 1: 월별 Δ의 누적과 12개월 이동평균 (baseline마다)
    fig, axes = plt.subplots(len(BASELINES), 1, figsize=(13, 3.8 * len(BASELINES)), sharex=True, squeeze=False)
    fig.patch.set_facecolor("white")
    for ax, (baseline, label) in zip(axes[:, 0], BASELINES.items()):
        d = ics[baseline][MAIN_MODEL] - ics[baseline]["base"]
        x = pd.to_datetime(d.index)
        ax.bar(x, d.to_numpy(), width=25, color=C_NEWS, alpha=0.6)
        ax.plot(x, d.rolling(12, min_periods=12).mean(), color=INK, lw=2, label="12개월 평균" if ko else "12-month mean")
        ax.axhline(0, color=INK2, lw=1)
        r = summary[(summary["baseline"] == baseline) & (summary["model"] == MAIN_MODEL)].iloc[0]
        ax.set_title(f"{label}: 월별 ΔRank IC (평균 {r['delta']:+.4f}, NW t = {r['delta_nw_t']:.2f}, 플러스 {r['positive_months']}/{r['n_months']}개월)"
                     if ko else f"{baseline}: monthly delta IC", loc="left", fontsize=12, color=INK)
        ax.legend(frameon=False, fontsize=9, loc="upper right")
        _style(ax)
    fig.tight_layout()
    fig.savefig(IMAGES_DIR / "delta_monthly.png", dpi=180)
    plt.close(fig)

    # 그래프 2: placebo의 Δ 분포와 뉴스 모델의 위치
    fig, axes = plt.subplots(len(BASELINES), 1, figsize=(10, 3.8 * len(BASELINES)), squeeze=False)
    fig.patch.set_facecolor("white")
    for ax, (baseline, label) in zip(axes[:, 0], BASELINES.items()):
        ic = ics[baseline]
        pl = ic[[c for c in ic.columns if c.startswith("placebo_cs_")]].sub(ic["base"], axis=0).mean().to_numpy()
        ax.scatter(pl, np.random.default_rng(0).uniform(-0.12, 0.12, len(pl)), s=55, color="#c3c2b7", edgecolor=INK2,
                   label=f"placebo cs {len(pl)}개 (종목 섞기)" if ko else "placebo")
        ax.scatter([(ic[MAIN_MODEL] - ic["base"]).mean()], [0], s=170, marker="D", color=C_NEWS, zorder=5,
                   label="뉴스 모델 (28일 창)" if ko else "news")
        ax.axvline(0, color=INK2, lw=1)
        ax.set_yticks([])
        ax.set_xlabel("baseline 대비 ΔRank IC (CV 평균)" if ko else "delta Rank IC", color=INK2)
        ax.set_title(f"{label}: 뉴스 모델과 placebo" if ko else baseline, loc="left", fontsize=12, color=INK)
        ax.legend(frameon=False, fontsize=9, loc="upper left")
        _style(ax)
    fig.tight_layout()
    fig.savefig(IMAGES_DIR / "placebo_dist.png", dpi=180)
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
