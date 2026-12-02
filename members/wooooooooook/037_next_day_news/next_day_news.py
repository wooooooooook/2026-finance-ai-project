"""
next_day_news.py: 037 실험 — 다음 거래일 수익률 순위(h=1) 예측에서, 거래일 t의 기사 날짜 t−4 ~ t−1(달력일 4일, 당일 제외)
기사의 KF-DeBERTa 임베딩 평균을 768-8-8-1 MLP에 넣은 점수와 기사 수가 baseline에 증분 Rank IC를 주는지 확인한다.
035에서 예측 기간 3개·뉴스 표현 3개·창 2개로 늘어난 설계를 단순화한 최종 설계다.

- walk-forward는 직전 10년만 쓴다(XGBoost와 MLP 모두). 평가 연도 Y의 학습 구간: Y−10년 1월 ~ Y−1년 12월(2001년 이전
  자료가 없어 2009~2011년은 10년보다 짧다).
- baseline 2개: weak(035의 가격 기반 5개), full(026의 31개). 각각 뉴스 모델과 placebo 20개와 비교한다.
- placebo: 같은 날짜·같은 시총 3분위 안에서 뉴스 feature 2개(기사 수, MLP 점수 순위)를 묶음째 종목 사이에 섞는다.
  --placebo both이면 같은 종목의 뉴스 feature를 다른 날짜로 옮기는(시간 이동) placebo도 함께 실행한다.

저장 결과를 데이터로 읽는다.
  - 026_news_sent_daily_5d/features/panel.npz (31개 feature, 1일 타깃)
  - 035_weak_baseline_news/features/features.npz (beta_252, vol_60), cal4_emb.npy·cal4_index.csv.gz·cal4_totals.csv

실행 순서 (단계별 캐시, 끝난 단계는 건너뜀):
  mlp    : 평가 연도별 MLP 점수 (2002~2021, 시드 5개 평균, 이어서 실행)
  cv     : baseline 2 × (base, news, placebo 20[×2종류]) × 연도 13 (이어서 실행)
  report : 증분, placebo 비교, 연도별, 그래프

2001-01 ~ 2021-12만 사용한다.

사용법 (프로젝트 루트에서):
    uv run python members/wooooooooook/037_next_day_news/next_day_news.py
    uv run python members/wooooooooook/037_next_day_news/next_day_news.py --placebo both
    uv run python members/wooooooooook/037_next_day_news/next_day_news.py report
    옵션: --device cuda|cpu (기본 cuda)
"""

import os
import sys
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
    i = sys.argv.index(name)
    value = sys.argv[i + 1] if i + 1 < len(sys.argv) else ""
    if value not in allowed:
        raise SystemExit(f"{name}의 값은 {allowed} 중 하나여야 함: {value!r}")
    return value


PLACEBO_MODE = _option("--placebo", "cs", ("cs", "both"))

BASE_DIR = Path(__file__).resolve().parent
S026 = BASE_DIR.parent / "026_news_sent_daily_5d" / "features"
S035 = BASE_DIR.parent / "035_weak_baseline_news" / "features"
PANEL_PATH = S026 / "panel.npz"
BETA_VOL_PATH = S035 / "features.npz"
EMB_PATH = S035 / "cal4_emb.npy"
EMB_INDEX_PATH = S035 / "cal4_index.csv.gz"
EMB_TOTALS_PATH = S035 / "cal4_totals.csv"

FEATURES_DIR = BASE_DIR / "features"
RESULTS_DIR = BASE_DIR / "results"
FOLDS_DIR = RESULTS_DIR / "folds"
IMAGES_DIR = BASE_DIR / "images"
MLP_DIR = FEATURES_DIR / "mlp_scores"

CV_YEARS = list(range(2009, 2022))
N_CORES = os.cpu_count() or 1

# --- 설계 (결과를 보기 전에 정함) ---
TRAIN_YEARS = 10             # 직전 몇 년만 학습에 쓰는가 (XGBoost와 MLP 모두)
EMBARGO = 1                  # 타깃이 하루 뒤 종가에 확정되므로, 첫 평가일까지 확정된 행만 학습에 쓴다 (i + 1 <= 첫 평가일)
NW_LAG = 42
NW_LAG_CHECK = [21, 63]
T_THRESHOLD = 2.0
N_PLACEBO = 20
WEAK_FEATURES = ["beta_252", "log_mcap", "mom_12_1", "rev_21", "vol_60"]
WEAK_FROM_PANEL = {"log_mcap": "log_mktcap", "mom_12_1": "mom_12_2", "rev_21": "ret_1m"}   # 035가 같은 정의임을 확인함
BASELINES = {"weak": "약한 baseline 5개", "full": "전체 baseline 31개"}
PLACEBO_KINDS = ["cs"] if PLACEBO_MODE == "cs" else ["cs", "ts"]
TS_SHIFT_RANGE = (63, 252)    # ts placebo: 종목별 뉴스 feature를 이 범위의 임의의 거래일 수만큼 이동(순환)
MODEL_NAMES = ["base", "news"] + [f"placebo_{k}_{i:02d}" for k in PLACEBO_KINDS for i in range(N_PLACEBO)]

# --- MLP (결과를 보기 전에 고정, 튜닝하지 않음) ---
MLP_YEARS = list(range(2002, 2022))      # 2001년은 앞선 학습 데이터가 없어 점수가 없음
MLP_LAYERS = (768, 8, 8, 1)
MLP_INPUT_DROPOUT = 0.2
MLP_LR, MLP_WEIGHT_DECAY = 1e-3, 1e-2
MLP_BATCH, MLP_EPOCHS = 2048, 5
MLP_SEEDS = (0, 1, 2, 3, 4)

# --- XGBoost (034·035와 동일) ---
N_TREES, DEPTH, LR, SEED = 500, 4, 0.05, 42

C_BASE, C_NEWS = "#8a8985", "#2a78d6"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e3e2de"


def header(title: str) -> None:
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


# ===========================================================================
# 데이터
# ===========================================================================

def load_dataset() -> tuple:
    """(표, weak feature 행렬, full feature 행렬, 거래일 달력). 표에는 날짜별 타깃 순위와 뉴스 관련 열이 있다."""
    missing = [p for p in (PANEL_PATH, BETA_VOL_PATH, EMB_PATH, EMB_INDEX_PATH, EMB_TOTALS_PATH)
               if not p.exists() or p.stat().st_size == 0]
    if missing:
        raise SystemExit("입력 결과가 없음:\n" + "\n".join(map(str, missing)))
    with np.load(PANEL_PATH) as z:
        names = [str(f) for f in z["features"]]
        df = pd.DataFrame({"date": z["date"].astype(str), "code": z["code"].astype(str), "y": z["y"]})
        X_full = z["X"]
        calendar = z["calendar"].astype(str)
    with np.load(BETA_VOL_PATH) as z:
        beta, vol = z["beta_252"], z["vol_60"]
    if len(beta) != len(df):
        raise SystemExit("035의 beta/vol와 026 패널의 행수가 다름 -> 같은 패널인지 확인하세요.")
    df["rank1"] = df.groupby("date")["y"].rank(pct=True) - 0.5

    columns = {"beta_252": beta, "vol_60": vol, **{k: X_full[:, names.index(v)] for k, v in WEAK_FROM_PANEL.items()}}
    X_weak = np.column_stack([columns[f] for f in WEAK_FEATURES]).astype(np.float32)
    X_weak[~np.isfinite(X_weak)] = np.nan

    news = pd.read_csv(EMB_INDEX_PATH, dtype={"date": str, "code": str})
    news["emb_row"] = np.arange(len(news))          # cal4_emb.npy의 행 번호
    n_rows = len(df)
    df = df.merge(news, on=["date", "code"], how="left", validate="one_to_one")
    assert len(df) == n_rows
    totals = pd.read_csv(EMB_TOTALS_PATH, dtype={"date": str}).set_index("date")["n_articles"]
    df["has_news"] = df["n"].notna()
    ratio = df["n"].fillna(0) / df["date"].map(totals)
    df["news_cnt"] = np.log1p(ratio.fillna(0) * 1e4)
    pct = pd.Series(X_full[:, names.index("log_mktcap")]).groupby(df["date"].to_numpy()).rank(pct=True)
    df["size_t"] = pd.cut(pct, [0, 1 / 3, 2 / 3, 1.0], labels=[0, 1, 2], include_lowest=True).astype(float).fillna(1).astype(int)
    df["day_index"] = np.searchsorted(calendar, df["date"].to_numpy().astype(str))
    assert (calendar[df["day_index"].to_numpy()] == df["date"].to_numpy()).all()
    return df, X_weak, X_full, calendar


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


def train_rows(df: pd.DataFrame, year: int) -> tuple:
    """(학습 행 위치, 평가 행 위치). 학습: 평가 연도 직전 TRAIN_YEARS년, 첫 평가일까지 타깃이 확정된 행."""
    dates = df["date"].to_numpy().astype(str)
    te = np.flatnonzero(np.char.startswith(dates, str(year)))
    first = df["day_index"].to_numpy()[te].min()
    tr = np.flatnonzero((dates >= f"{year - TRAIN_YEARS}-01-01") & (df["day_index"].to_numpy() + EMBARGO <= first))
    assert df["day_index"].to_numpy()[tr].max() + EMBARGO <= first < df["day_index"].to_numpy()[te].max()
    return tr, te


# ===========================================================================
# 단계 1: 임베딩 → 768-8-8-1 MLP 점수 (평가 연도마다 직전 10년으로 학습)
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
    header(f"[mlp] 임베딩 {MLP_LAYERS} MLP: 연도 {MLP_YEARS[0]}~{MLP_YEARS[-1]} × 시드 {len(MLP_SEEDS)}개, 직전 {TRAIN_YEARS}년 학습")
    import torch

    df, _, _, calendar = load_dataset()
    dates = df["date"].to_numpy().astype(str)
    covered = np.flatnonzero(df["has_news"].to_numpy())      # df에서 뉴스가 있는 행의 위치
    emb = np.load(EMB_PATH)
    if emb.shape[1] != MLP_LAYERS[0]:
        raise SystemExit(f"임베딩 차원 {emb.shape[1]} != {MLP_LAYERS[0]}")
    X = torch.from_numpy(np.ascontiguousarray(emb[df["emb_row"].to_numpy()[covered].astype(np.int64)])).to(device)
    del emb
    y = torch.from_numpy(df["rank1"].to_numpy()[covered].astype(np.float32)).to(device)
    actual = df["y"].to_numpy()[covered]
    cov_dates, cov_day = dates[covered], df["day_index"].to_numpy()[covered]
    MLP_DIR.mkdir(parents=True, exist_ok=True)
    alone = []
    for year in tqdm(MLP_YEARS, desc="years"):
        out_path = MLP_DIR / f"{year}.npz"
        te = np.flatnonzero(np.char.startswith(cov_dates, str(year)))
        if out_path.exists():
            with np.load(out_path) as z:
                score = z["score"]
        else:
            first = np.searchsorted(calendar, f"{year}-01-01")
            tr = np.flatnonzero((cov_dates >= f"{year - TRAIN_YEARS}-01-01") & (cov_day + EMBARGO <= first))
            assert cov_day[tr].max() + EMBARGO <= first <= cov_day[te].min()
            tr_t, te_t = torch.from_numpy(tr).to(device), torch.from_numpy(te).to(device)
            score = np.mean([fit_mlp(X, y, tr_t, te_t, seed) for seed in MLP_SEEDS], axis=0).astype(np.float32)
            tmp = MLP_DIR / f"{year}.tmp.npz"
            np.savez(tmp, rows=covered[te], score=score)      # df 안의 위치
            tmp.replace(out_path)
        ic = daily_ic(cov_dates[te], score, actual[te]).mean()
        alone.append((year, ic))
        tqdm.write(f"  {year}: 예측 {len(te):,}행, 뉴스가 있는 종목 안의 점수 단독 일별 IC {ic:+.4f}")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(alone, columns=["year", "mlp_alone_ic"]).to_csv(RESULTS_DIR / "mlp_alone_ic.csv", index=False)
    if device == "cuda":
        del X, y
        torch.cuda.empty_cache()


def load_mlp_scores(df: pd.DataFrame) -> np.ndarray:
    """df 행마다 MLP 점수를 그날 뉴스가 있는 종목 안의 순위(pct rank − 0.5)로 돌려준다. 없으면 NaN."""
    raw = np.full(len(df), np.nan, dtype=np.float32)
    for year in MLP_YEARS:
        path = MLP_DIR / f"{year}.npz"
        if not path.exists():
            raise SystemExit(f"{path.name}이 없음 -> mlp 단계를 먼저 끝내세요.")
        with np.load(path) as z:
            raw[z["rows"]] = z["score"]
    return (pd.Series(raw).groupby(df["date"].to_numpy()).rank(pct=True) - 0.5).to_numpy(dtype=np.float32)


# ===========================================================================
# 단계 2: walk-forward CV (직전 10년, placebo)
# ===========================================================================

def fit_predict(X_tr, y_tr, X_te, device: str) -> np.ndarray:
    model = xgb.XGBRegressor(n_estimators=N_TREES, max_depth=DEPTH, learning_rate=LR, tree_method="hist",
                             device=device, n_jobs=N_CORES, missing=np.nan, random_state=SEED)
    model.fit(X_tr, y_tr)
    return np.asarray(model.predict(X_te), dtype=float)


def placebo_permutation(kind: str, df: pd.DataFrame, groups_cs: list, groups_code: list, seed: int) -> np.ndarray:
    """뉴스 feature 행을 바꿔 놓을 위치. cs: 같은 날짜·시총 3분위 안에서 종목끼리 섞기. ts: 같은 종목의 다른 날짜로 이동."""
    rng = np.random.default_rng(seed)
    perm = np.arange(len(df))
    if kind == "cs":
        for g in groups_cs:
            perm[g] = rng.permutation(g)
    else:
        for g in groups_code:                     # g는 날짜순으로 정렬된 한 종목의 행 위치
            if len(g) < 2:
                continue
            lo, hi = TS_SHIFT_RANGE
            shift = int(rng.integers(lo, hi + 1)) % len(g) or len(g) // 2
            perm[g] = np.roll(g, shift)
    return perm


def stage_cv(device: str) -> None:
    header(f"[cv] baseline {list(BASELINES)} × 모델 {len(MODEL_NAMES)}개 × 연도 {len(CV_YEARS)}개, 직전 {TRAIN_YEARS}년 (device={device})")
    df, X_weak, X_full, _ = load_dataset()
    news = np.column_stack([df["news_cnt"].to_numpy(dtype=np.float32), load_mlp_scores(df)])
    print(f"행수 {len(df):,}, 뉴스가 있는 종목×거래일 {df['has_news'].mean():.1%}, 뉴스 feature {news.shape[1]}개, placebo {PLACEBO_KINDS}")
    X_by = {"weak": X_weak, "full": X_full}
    dates = df["date"].to_numpy().astype(str)
    actual, y_rank, covered = df["y"].to_numpy(), df["rank1"].to_numpy(), df["has_news"].to_numpy()
    groups_cs = list(df.groupby(["date", "size_t"]).indices.values())
    groups_code = list(df.groupby("code").indices.values())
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
            if name != "base":
                block = news
                if name.startswith("placebo"):
                    _, kind, k = name.split("_")
                    perm = placebo_permutation(kind, df, groups_cs, groups_code, SEED + 10_000 * int(k) + year)
                    block = news[perm]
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
        tqdm.write(f"  {year}: 학습 {dates[tr[0]]} ~ {dates[tr[-1]]} ({len(tr):,}행), 평가 {len(te):,}행")
    bar.close()

    cv = pd.concat([pd.read_csv(FOLDS_DIR / f"{b}__{m}__{y}.csv", dtype={"date": str})
                    for b in BASELINES for m in MODEL_NAMES for y in CV_YEARS], ignore_index=True)
    cv.to_csv(RESULTS_DIR / "cv_daily.csv", index=False)
    print(f"저장 완료 -> {RESULTS_DIR}/cv_daily.csv")


# ===========================================================================
# 단계 3: 요약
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
    header("[report] 뉴스의 증분과 placebo")
    cv = pd.read_csv(RESULTS_DIR / "cv_daily.csv", dtype={"date": str})
    kinds = [k for k in ("cs", "ts") if f"placebo_{k}_00" in set(cv["model"])]
    rows, yearly, ics = [], [], {}
    for baseline in BASELINES:
        part = cv[cv["baseline"] == baseline]
        ic = part.pivot_table(index="date", columns="model", values="ic").sort_index()
        icc = part.pivot_table(index="date", columns="model", values="ic_cov").sort_index()
        ics[baseline] = ic
        delta = ic["news"] - ic["base"]
        mean, t = newey_west(delta, NW_LAG)
        cov, cov_t = newey_west(icc["news"] - icc["base"], NW_LAG)
        row = {"baseline": baseline, "n_days": len(delta), "base_ic": ic["base"].mean(), "news_ic": ic["news"].mean(),
               "delta": mean, "delta_nw_t": t,
               **{f"delta_nw_t_lag{L}": newey_west(delta, L)[1] for L in NW_LAG_CHECK},
               "delta_monthly_t": monthly_t(delta), "covered_delta": cov, "covered_delta_nw_t": cov_t}
        passed = t >= T_THRESHOLD
        for kind in kinds:
            cols = [c for c in ic.columns if c.startswith(f"placebo_{kind}_")]
            pl_delta = (ic[cols].sub(ic["base"], axis=0)).mean().to_numpy()
            n_ge = int((pl_delta >= mean).sum())
            vs, vs_t = newey_west(ic["news"] - ic[cols].mean(axis=1), NW_LAG)
            row.update({f"placebo_{kind}_delta_mean": pl_delta.mean(), f"placebo_{kind}_delta_min": pl_delta.min(),
                        f"placebo_{kind}_delta_max": pl_delta.max(), f"placebo_{kind}_n_ge_news": n_ge,
                        f"news_minus_placebo_{kind}": vs, f"news_minus_placebo_{kind}_nw_t": vs_t})
            if kind == "cs":
                passed = passed and n_ge == 0                  # 판정은 cs placebo 기준
        row["pass_rule"] = bool(passed)
        rows.append(row)
        for year, v in delta.groupby(delta.index.str[:4]).mean().items():
            yearly.append((baseline, int(year), v))
    summary = pd.DataFrame(rows)
    yearly = pd.DataFrame(yearly, columns=["baseline", "year", "delta"])
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    summary.to_csv(RESULTS_DIR / "summary.csv", index=False)
    yearly.to_csv(RESULTS_DIR / "yearly.csv", index=False)

    header("뉴스의 증분 (Δ = IC(뉴스 모델) − IC(base), Newey-West t lag 42)")
    print(summary.set_index("baseline").T.to_string())
    header("연도별 Δ")
    print(yearly.pivot(index="year", columns="baseline", values="delta").to_string(float_format=lambda v: f"{v:+.4f}"))
    for r in rows:
        print(f"\n[{BASELINES[r['baseline']]}] 채택 기준(Newey-West t ≥ {T_THRESHOLD} 이고 cs placebo 20개 전부보다 큼): "
              f"{'통과' if r['pass_rule'] else '미통과'} (t = {r['delta_nw_t']:.2f}, 뉴스 이상인 cs placebo {r['placebo_cs_n_ge_news']}/{N_PLACEBO})")

    # 그래프 1: 031과 같은 형식(baseline마다 한 장). 제목의 t는 031과 같은 월평균 기준 paired t
    ko = _setup_font()
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    for baseline, label in BASELINES.items():
        monthly = ics[baseline].groupby(ics[baseline].index.str[:7]).mean()
        x = pd.to_datetime(monthly.index, format="%Y-%m")
        d = monthly["news"] - monthly["base"]
        delta, t = d.mean(), d.mean() / (d.std() / np.sqrt(len(d)))
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 8.5), sharex=True, gridspec_kw={"height_ratios": [1.5, 1]})
        fig.patch.set_facecolor("white")
        for col, color, text in (("base", C_BASE, label), ("news", C_NEWS, f"{label} + 뉴스(임베딩 MLP 점수, 기사 수)")):
            ax1.plot(x, monthly[col], color=color, lw=0.8, alpha=0.5)
            ax1.plot(x, monthly[col].rolling(12, min_periods=12).mean(), color=color, lw=2.2, label=text if ko else col)
        ax1.axhline(0, color=INK2, lw=1)
        ax1.set_ylabel("일별 Rank IC의 월평균" if ko else "Monthly mean of daily Rank IC", color=INK2)
        ax1.set_title("다음 거래일 예측: 일별 Rank IC (가는 선: 월평균, 굵은 선: 12개월 평균)" if ko
                      else "Next-day: daily Rank IC (thin: monthly mean, thick: 12-month mean)", loc="left", fontsize=13, color=INK)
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
        fig.savefig(IMAGES_DIR / f"cv_monthly_{baseline}.png", dpi=180)
        plt.close(fig)

    # 그래프 2: placebo의 Δ 분포와 뉴스 모델의 위치 (baseline마다 한 칸)
    fig, axes = plt.subplots(len(BASELINES), 1, figsize=(10, 3.8 * len(BASELINES)), squeeze=False)
    fig.patch.set_facecolor("white")
    colors = {"cs": "#c3c2b7", "ts": "#e0b070"}
    for ax, (baseline, label) in zip(axes[:, 0], BASELINES.items()):
        ic = ics[baseline]
        mean = (ic["news"] - ic["base"]).mean()
        for j, kind in enumerate(kinds):
            cols = [c for c in ic.columns if c.startswith(f"placebo_{kind}_")]
            pl = (ic[cols].sub(ic["base"], axis=0)).mean().to_numpy()
            jitter = np.random.default_rng(0).uniform(-0.12, 0.12, len(pl)) + (0.4 if j else 0)
            ax.scatter(pl, jitter, s=55, color=colors[kind], edgecolor=INK2,
                       label=f"placebo {kind} {len(pl)}개" + (" (종목 섞기)" if kind == "cs" else " (같은 종목, 날짜 이동)"))
        ax.scatter([mean], [0.2 if len(kinds) > 1 else 0], s=170, marker="D", color=C_NEWS, zorder=5, label="뉴스 모델")
        ax.axvline(0, color=INK2, lw=1)
        ax.set_yticks([])
        ax.set_xlabel("baseline 대비 ΔRank IC (CV 평균)", color=INK2)
        ax.set_title(f"{label}: 뉴스 모델과 placebo", loc="left", fontsize=12, color=INK)
        ax.legend(frameon=False, fontsize=9, loc="upper left")
        _style(ax)
    fig.tight_layout()
    fig.savefig(IMAGES_DIR / "placebo_dist.png", dpi=180)
    plt.close(fig)
    print(f"\n저장 완료 -> {RESULTS_DIR}/, {IMAGES_DIR}/")


# ===========================================================================
# main
# ===========================================================================

STEPS = {"mlp": stage_mlp, "cv": stage_cv, "report": stage_report}


def main() -> None:
    args = sys.argv[1:]
    device = "cuda"
    if "--device" in args:
        i = args.index("--device")
        device = args[i + 1]
        args = args[:i] + args[i + 2:]
    if "--placebo" in args:                 # 값은 모듈 시작 시 읽었다
        i = args.index("--placebo")
        args = args[:i] + args[i + 2:]
    unknown = [a for a in args if a not in STEPS]
    if unknown:
        raise SystemExit(f"알 수 없는 인자: {unknown} (가능: {list(STEPS)}, --placebo cs|both, --device cuda|cpu)")
    for name in args or list(STEPS):
        STEPS[name](device)


if __name__ == "__main__":
    main()
