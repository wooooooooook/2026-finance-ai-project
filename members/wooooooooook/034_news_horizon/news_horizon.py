"""
news_horizon.py: 034 실험 — 같은 baseline, 같은 뉴스 feature, 같은 학습·평가 행에서 타깃의 예측 기간만 1, 5,
21거래일(t 종가 → t+h 종가 누적 수익률)로 바꿔, 뉴스의 증분 Rank IC가 예측 기간에 따라 다른지 확인한다.
뉴스 입력은 026과 같다(KR-FinBert-SC 확률 3개 + 기사 수, t까지의 최근 5거래일 몫, 당일 기사는 쓰지 않음).

026의 저장 결과를 데이터로 읽는다: features/panel.npz, news_5d.csv.gz, news_5d_totals.csv

실행 순서 (단계별 캐시, 끝난 단계는 건너뜀):
  target : 예측 기간별 누적 수익률과 공통 표본
  cv     : baseline 2개 × 기간 3개 × 연도 13개 × 모델 22개 = 1,716회 학습 (이어서 실행)
  report : 증분, placebo 비교, 기간 사이의 차이(Newey-West)

2001-01 ~ 2021-12만 사용한다.

사용법 (프로젝트 루트에서):
    uv run python members/wooooooooook/034_news_horizon/news_horizon.py
    uv run python members/wooooooooook/034_news_horizon/news_horizon.py report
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
SRC_DIR = BASE_DIR.parent / "026_news_sent_daily_5d" / "features"
PANEL_PATH = SRC_DIR / "panel.npz"
NEWS_PATH = SRC_DIR / "news_5d.csv.gz"
TOTALS_PATH = SRC_DIR / "news_5d_totals.csv"

FEATURES_DIR = BASE_DIR / "features"
RESULTS_DIR = BASE_DIR / "results"
FOLDS_DIR = RESULTS_DIR / "folds"
IMAGES_DIR = BASE_DIR / "images"
TARGET_PATH = FEATURES_DIR / "targets.npz"

DATA_END = "2021-12-31"
CV_YEARS = list(range(2009, 2022))
N_CORES = os.cpu_count() or 1
N_WORKERS = min(N_CORES, 32)

# --- 설계 (결과를 보기 전에 정함) ---
HORIZONS = [1, 5, 21]
MAX_H = max(HORIZONS)       # 학습 경계와 공통 표본은 모든 기간에 가장 긴 기간을 적용
NW_LAG = 42                 # 판정에 쓰는 Newey-West lag (일). 겹치는 타깃(20일)보다 넉넉하게
NW_LAG_CHECK = [21, 63]     # 민감도 보고용
# 투자자 거래·보유에서 나온 변수 16개. reduced baseline은 이것을 모두 뺀 15개
INVESTOR_FEATURES = [
    "individual_net_intensity", "individual_trade_intensity", "foreign_net_intensity", "foreign_trade_intensity",
    "foreign_own_ratio", "foreign_own_chg_1m", "foreign_own_chg_3m", "foreign_limit_exhaustion",
    *[f"{who}_{name}" for who in ("individual", "foreign")
      for name in ("net_3m", "net_12m", "net_accel", "trade_abnormal")],
]
BASELINES = {"full": "전체 31개 (주 분석)", "reduced": "수급 16개 제외 15개 (보조)"}
NEWS_FEATURES = ["news_cnt", "news_p_neg", "news_p_neu", "news_p_pos"]

# --- 모델·placebo (026과 동일) ---
N_TREES, DEPTH, LR, SEED = 500, 4, 0.05, 42
N_PLACEBO = 20
T_THRESHOLD = 2.0
MODEL_NAMES = ["base", "news"] + [f"placebo_{s:02d}" for s in range(N_PLACEBO)]

H_COLORS = {1: "#2a78d6", 5: "#8a8985", 21: "#d6542a"}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e3e2de"


def header(title: str) -> None:
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


def load_source_panel() -> dict:
    missing = [p for p in (PANEL_PATH, NEWS_PATH, TOTALS_PATH) if not p.exists()]
    if missing:
        raise SystemExit("026의 결과가 없음:\n" + "\n".join(map(str, missing)))
    with np.load(PANEL_PATH) as z:
        return {k: z[k] for k in ("date", "code", "X", "y", "features", "calendar")}


# ===========================================================================
# 단계 1: 예측 기간별 타깃
# ===========================================================================

def load_daily_returns(codes: list) -> pd.DataFrame:
    """날짜×종목 일간 수익률. DATA_END 이후는 읽은 즉시 버린다. PREPROCESSING.md 9번 적용."""
    def read(code: str):
        d = pd.read_csv(RAW / "daily_price_adjusted" / f"{code}.csv", usecols=["날짜", "수정종가", "거래량"],
                        dtype={"날짜": str})
        d = d[d["날짜"] <= DATA_END].drop_duplicates("날짜").set_index("날짜")
        return code, d.apply(pd.to_numeric, errors="coerce")

    with ThreadPoolExecutor(max_workers=N_WORKERS) as pool:
        loaded = dict(tqdm(pool.map(read, codes), total=len(codes), desc="load prices"))
    dates = sorted(set().union(*(d.index for d in loaded.values())))
    close, volume = [pd.DataFrame({c: d[col] for c, d in loaded.items()}).reindex(index=dates, columns=codes)
                     for col in ("수정종가", "거래량")]
    ret = close.pct_change(fill_method=None)
    halted = (volume == 0) | (volume.shift(1) == 0)
    return ret.where(~halted & (ret.abs() <= 0.30))


def stage_target(device: str) -> None:
    header(f"[target] {HORIZONS}거래일 누적 수익률과 공통 표본")
    if TARGET_PATH.exists():
        print(f"이미 존재 -> {TARGET_PATH}")
        return
    panel = load_source_panel()
    dates, codes = panel["date"].astype(str), panel["code"].astype(str)
    # 패널의 종목 목록으로 읽는다. 수익률 계산에는 2000년 행도 쓰인다
    ret = load_daily_returns(sorted(set(codes)))
    row = ret.index.get_indexer(dates)
    col = ret.columns.get_indexer(codes)
    assert (row >= 0).all() and (col >= 0).all()

    log_ret = np.log1p(ret)
    targets = {}
    for h in HORIZONS:
        # t+1 ~ t+h의 일간 수익률이 모두 있어야 한다. 가격을 DATA_END에서 잘라 마지막 h거래일은 NaN
        cumulative = np.expm1(log_ret.rolling(h, min_periods=h).sum()).shift(-h)
        targets[h] = cumulative.to_numpy()[row, col].astype(np.float32)

    gap = np.nanmax(np.abs(targets[1] - panel["y"]))
    print(f"확인: 1거래일 타깃과 026 패널 타깃의 최대 차이 {gap:.2e}")
    if not gap < 1e-4:
        raise SystemExit("1거래일 타깃이 026과 다름 -> 가격 데이터나 전처리를 확인하세요.")
    common = np.logical_and.reduce([np.isfinite(targets[h]) for h in HORIZONS])
    for h in HORIZONS:
        print(f"  h={h:2d}: 타깃이 있는 행 {np.isfinite(targets[h]).sum():,}")
    print(f"공통 표본 {common.sum():,} / {len(common):,}행 ({common.mean():.1%}), 마지막 날짜 {dates[common].tolist()[-1]}")

    FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    tmp = FEATURES_DIR / "targets.tmp.npz"
    np.savez(tmp, common=common, **{f"y{h}": targets[h] for h in HORIZONS})
    tmp.replace(TARGET_PATH)
    print(f"저장 완료 -> {TARGET_PATH}")


# ===========================================================================
# 단계 2: walk-forward CV
# ===========================================================================

def load_dataset() -> tuple:
    """공통 표본의 (표, baseline별 X, 뉴스 블록, 거래일 달력). 표에는 기간별 타깃과 날짜별 순위가 있다."""
    if not TARGET_PATH.exists():
        raise SystemExit("target 단계를 먼저 실행하세요.")
    panel = load_source_panel()
    features = [str(f) for f in panel["features"]]
    if not set(INVESTOR_FEATURES) <= set(features) or len(features) != 31:
        raise SystemExit(f"026 패널의 feature가 예상과 다름: {features}")
    with np.load(TARGET_PATH) as z:
        common = z["common"]
        targets = {h: z[f"y{h}"] for h in HORIZONS}

    df = pd.DataFrame({"date": panel["date"][common].astype(str), "code": panel["code"][common].astype(str)})
    X = panel["X"][common]
    for h in HORIZONS:
        df[f"y{h}"] = targets[h][common]
        df[f"rank{h}"] = df.groupby("date")[f"y{h}"].rank(pct=True) - 0.5

    news = pd.read_csv(NEWS_PATH, dtype={"date": str, "code": str})
    n_rows = len(df)
    df = df.merge(news, on=["date", "code"], how="left", validate="one_to_one")
    assert len(df) == n_rows
    totals = pd.read_csv(TOTALS_PATH, dtype={"date": str}).set_index("date")["n_articles"]
    df["has_news"] = df["n"].notna()
    ratio = df["n"].fillna(0) / df["date"].map(totals)
    df["news_cnt"] = np.log1p(ratio.fillna(0) * 1e4)
    pct = pd.Series(X[:, features.index("log_mktcap")]).groupby(df["date"]).rank(pct=True)
    size_t = pd.cut(pct, [0, 1 / 3, 2 / 3, 1.0], labels=[0, 1, 2], include_lowest=True)
    df["size_t"] = size_t.astype(float).fillna(1).astype(int)

    keep = [i for i, f in enumerate(features) if f not in INVESTOR_FEATURES]
    X_by = {"full": X, "reduced": X[:, keep]}
    print(f"baseline feature 수: {', '.join(f'{k} {v.shape[1]}' for k, v in X_by.items())}")
    return df, X_by, df[NEWS_FEATURES].to_numpy(dtype=np.float32), panel["calendar"].astype(str)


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


def fit_predict(X_tr, y_tr, X_te, device: str) -> np.ndarray:
    model = xgb.XGBRegressor(n_estimators=N_TREES, max_depth=DEPTH, learning_rate=LR, tree_method="hist",
                             device=device, n_jobs=N_CORES, missing=np.nan, random_state=SEED)
    model.fit(X_tr, y_tr)
    return np.asarray(model.predict(X_te), dtype=float)


def stage_cv(device: str) -> None:
    header(f"[cv] baseline {list(BASELINES)} × 예측 기간 {HORIZONS} (device={device})")
    df, X_by, news, calendar = load_dataset()
    print(f"공통 표본 {len(df):,}행, 뉴스가 있는 종목×거래일 {df['has_news'].mean():.1%}")
    dates = df["date"].to_numpy().astype(str)     # pandas는 object 배열을 주므로 문자열 배열로 바꿈
    day_index = np.searchsorted(calendar, dates)
    assert (calendar[day_index] == dates).all()
    covered = df["has_news"].to_numpy()
    groups = list(df.groupby(["date", "size_t"]).indices.values())
    FOLDS_DIR.mkdir(parents=True, exist_ok=True)

    bar = tqdm(total=len(BASELINES) * len(HORIZONS) * len(CV_YEARS) * len(MODEL_NAMES), desc="fits")
    for year in CV_YEARS:
        te = np.flatnonzero(np.char.startswith(dates, str(year)))
        first = day_index[te].min()      # 첫 평가일: 이날 종가에 첫 예측
        # 학습 경계: 행 i의 타깃은 i+h일 종가에 확정된다. i + MAX_H <= 첫 평가일인 행만 쓴다.
        # 세 기간에 같은 학습 행을 써서, 기간 사이에 타깃만 다르게 한다
        tr = np.flatnonzero(day_index + MAX_H <= first)
        assert day_index[tr].max() + MAX_H <= first < day_index[te].max()
        for baseline, X_base in X_by.items():
            # placebo의 섞인 순서는 026과 같은 시드이고, 세 기간과 두 baseline에서 같다
            for name in MODEL_NAMES:
                todo = [h for h in HORIZONS if not (FOLDS_DIR / f"{baseline}__h{h}__{year}__{name}.csv").exists()]
                bar.update(len(HORIZONS) - len(todo))
                if not todo:
                    continue
                if name == "base":
                    X_tr, X_te = X_base[tr], X_base[te]
                else:
                    block = news
                    if name.startswith("placebo"):
                        # 같은 날짜·같은 시총 3분위 안에서 뉴스 4개 열을 묶음째 종목 사이에 섞음
                        rng = np.random.default_rng(SEED + 10_000 * int(name[-2:]) + year)
                        perm = np.arange(len(df))
                        for g in groups:
                            perm[g] = rng.permutation(g)
                        block = news[perm]
                    X_tr, X_te = np.hstack([X_base[tr], block[tr]]), np.hstack([X_base[te], block[te]])
                for h in todo:
                    pred = fit_predict(X_tr, df[f"rank{h}"].to_numpy()[tr], X_te, device)
                    actual = df[f"y{h}"].to_numpy()[te]
                    ic = daily_ic(dates[te], pred, actual)
                    cov = covered[te]
                    ic_cov = daily_ic(dates[te][cov], pred[cov], actual[cov])
                    res = pd.DataFrame({"baseline": baseline, "horizon": h, "model": name, "date": ic.index,
                                        "ic": ic.to_numpy(), "ic_cov": ic_cov.reindex(ic.index).to_numpy()})
                    out_path = FOLDS_DIR / f"{baseline}__h{h}__{year}__{name}.csv"
                    tmp = out_path.with_suffix(".tmp")
                    res.to_csv(tmp, index=False)
                    tmp.replace(out_path)
                    bar.update()
        tqdm.write(f"  {year}: 학습 {dates[tr[0]]} ~ {dates[tr[-1]]} ({len(tr):,}행), 평가 {len(te):,}행")
    bar.close()

    cv = pd.concat([pd.read_csv(FOLDS_DIR / f"{b}__h{h}__{y}__{m}.csv", dtype={"date": str})
                    for b in BASELINES for h in HORIZONS for y in CV_YEARS for m in MODEL_NAMES], ignore_index=True)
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
    m = x.dropna().groupby(x.dropna().index.str[:7]).mean()
    return m.mean() / (m.std() / np.sqrt(len(m)))


def _setup_font() -> None:
    for path in font_manager.findSystemFonts():
        if any(k in path.lower() for k in ("nanum", "cjk", "malgun")):
            font_manager.fontManager.addfont(path)
    installed = {f.name for f in font_manager.fontManager.ttflist}
    name = next((c for c in ("NanumGothic", "Noto Sans CJK KR", "Malgun Gothic", "AppleGothic") if c in installed), None)
    if name:
        plt.rcParams["font.family"] = name
    plt.rcParams["axes.unicode_minus"] = False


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
    header("[report] 예측 기간별 뉴스의 증분과 기간 사이의 차이")
    cv = pd.read_csv(RESULTS_DIR / "cv_daily.csv", dtype={"date": str})
    rows, yearly, deltas = [], [], {}
    for baseline in BASELINES:
        for h in HORIZONS:
            part = cv[(cv["baseline"] == baseline) & (cv["horizon"] == h)]
            ic = part.pivot_table(index="date", columns="model", values="ic").sort_index()
            icc = part.pivot_table(index="date", columns="model", values="ic_cov").sort_index()
            placebos = [c for c in ic.columns if c.startswith("placebo")]
            delta = ic["news"] - ic["base"]
            deltas[(baseline, h)] = delta
            mean, t = newey_west(delta, NW_LAG)
            pl_delta = (ic[placebos].sub(ic["base"], axis=0)).mean().to_numpy()
            n_ge = int((pl_delta >= mean).sum())
            vs_pl, vs_pl_t = newey_west(ic["news"] - ic[placebos].mean(axis=1), NW_LAG)
            cov, cov_t = newey_west(icc["news"] - icc["base"], NW_LAG)
            rows.append({
                "baseline": baseline, "horizon": h, "n_days": len(delta),
                "base_ic": ic["base"].mean(), "news_ic": ic["news"].mean(), "delta": mean, "delta_nw_t": t,
                **{f"delta_nw_t_lag{L}": newey_west(delta, L)[1] for L in NW_LAG_CHECK},
                "delta_monthly_t": monthly_t(delta),
                "placebo_delta_mean": pl_delta.mean(), "placebo_delta_min": pl_delta.min(),
                "placebo_delta_max": pl_delta.max(), "n_placebo_ge_news": n_ge,
                "news_minus_placebo": vs_pl, "news_minus_placebo_nw_t": vs_pl_t,
                "covered_delta": cov, "covered_delta_nw_t": cov_t,
                "pass_rule": bool(t >= T_THRESHOLD and n_ge == 0),
            })
            for year, v in delta.groupby(delta.index.str[:4]).mean().items():
                yearly.append((baseline, h, int(year), v))
    summary = pd.DataFrame(rows)

    # 기간 사이의 차이: 같은 날짜의 Δ(짧은 기간) − Δ(긴 기간). baseline 사이의 차이: reduced − full
    diffs = []
    for baseline in BASELINES:
        for a, b in ((1, 21), (1, 5), (5, 21)):
            x = deltas[(baseline, a)] - deltas[(baseline, b)]
            mean, t = newey_west(x, NW_LAG)
            diffs.append((f"{baseline}: Δ(h={a}) - Δ(h={b})", mean, t, monthly_t(x)))
    for h in HORIZONS:
        x = deltas[("reduced", h)] - deltas[("full", h)]
        mean, t = newey_west(x, NW_LAG)
        diffs.append((f"h={h}: Δ(reduced) - Δ(full)", mean, t, monthly_t(x)))
    diffs = pd.DataFrame(diffs, columns=["comparison", "mean", "nw_t", "monthly_t"])

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    summary.to_csv(RESULTS_DIR / "summary.csv", index=False)
    diffs.to_csv(RESULTS_DIR / "differences.csv", index=False)
    yearly = pd.DataFrame(yearly, columns=["baseline", "horizon", "year", "delta"])
    yearly.to_csv(RESULTS_DIR / "yearly.csv", index=False)

    for baseline, label in BASELINES.items():
        header(f"뉴스의 증분 — {label}")
        print(summary[summary["baseline"] == baseline].set_index("horizon").drop(columns="baseline").T.to_string())
    header(f"차이 검정 (Newey-West lag {NW_LAG})")
    print(diffs.to_string(index=False, float_format=lambda v: f"{v:+.5f}"))
    header("연도별 Δ")
    print(yearly.pivot(index="year", columns=["baseline", "horizon"], values="delta")
          .to_string(float_format=lambda v: f"{v:+.4f}"))

    # 사전 가설 판정: 주 분석(full)에서 1일 증분이 채택 기준을 통과하고, 21일 증분보다 큰가
    s = summary.set_index(["baseline", "horizon"])
    d = diffs.set_index("comparison")
    for baseline, label in BASELINES.items():
        passed = bool(s.at[(baseline, 1), "pass_rule"])
        diff_t = d.at[f"{baseline}: Δ(h=1) - Δ(h=21)", "nw_t"]
        print(f"\n[{label}] 가설 'h=1의 뉴스 증분이 h=21보다 크다': "
              f"h=1 채택 기준 {'통과' if passed else '미통과'}, 차이의 t={diff_t:.2f} "
              f"-> {'지지' if passed and diff_t >= T_THRESHOLD else '확인하지 못함'}")

    # 플롯: baseline별 Δ의 최근 252일 평균
    _setup_font()
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(len(BASELINES), 1, figsize=(14, 8), sharex=True, sharey=True)
    fig.patch.set_facecolor("white")
    for ax, (baseline, label) in zip(axes, BASELINES.items()):
        for h in HORIZONS:
            delta = deltas[(baseline, h)]
            ax.plot(pd.to_datetime(delta.index), delta.rolling(252, min_periods=252).mean(), color=H_COLORS[h],
                    lw=1.8, label=f"{h}거래일")
        ax.axhline(0, color=INK2, lw=1)
        ax.set_title(f"{label}: 뉴스의 증분 ΔRank IC (최근 252거래일 평균)", loc="left", fontsize=12, color=INK)
        ax.set_ylabel("news - base", color=INK2)
        ax.legend(frameon=False, fontsize=9, ncol=3, loc="upper left")
        _style(ax)
    fig.tight_layout()
    fig.savefig(IMAGES_DIR / "cv_monthly.png", dpi=180)
    plt.close(fig)
    print(f"\n저장 완료 -> {RESULTS_DIR}/, {IMAGES_DIR}/")


# ===========================================================================
# main
# ===========================================================================

STEPS = {"target": stage_target, "cv": stage_cv, "report": stage_report}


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
