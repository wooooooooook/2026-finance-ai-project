"""
rolling_window.py: 033 실험 — 031의 walk-forward CV에서 XGBoost 학습 구간만 "처음부터 누적"에서 "최근 10년",
"최근 5년"으로 바꿔 비교한다. 패널, 뉴스 feature(031 회사별 감성), XGBoost 설정, placebo는 031과 같다.

031의 저장 결과를 데이터로 읽는다(031의 cv 단계까지 완료 필요).
  - features/panel.npz, news_5d.csv.gz, news_5d_totals.csv
  - results/cv_daily.csv (누적 학습의 결과. 다시 학습하지 않음)

실행 순서 (단계별 캐시, 끝난 단계는 건너뜀):
  cv     : 학습 구간 2개 × 연도 13개 × 모델 22개 = 572회 학습 (구간 × 연도 × 모델 단위로 이어서 실행)
  report : 누적 학습과 비교한 요약표·플롯

사용법 (프로젝트 루트에서):
    uv run python members/wooooooooook/033_rolling_window/rolling_window.py
    uv run python members/wooooooooook/033_rolling_window/rolling_window.py report
    옵션: --device cuda|cpu (기본 cuda. 031과 같은 장치를 쓸 것)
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

BASE_DIR = Path(__file__).resolve().parent
SRC_DIR = BASE_DIR.parent / "031_news_korfinasc_sentiment"
PANEL_PATH = SRC_DIR / "features" / "panel.npz"
NEWS_PATH = SRC_DIR / "features" / "news_5d.csv.gz"
TOTALS_PATH = SRC_DIR / "features" / "news_5d_totals.csv"
EXPANDING_PATH = SRC_DIR / "results" / "cv_daily.csv"
RESULTS_DIR = BASE_DIR / "results"
FOLDS_DIR = RESULTS_DIR / "folds"
IMAGES_DIR = BASE_DIR / "images"

WINDOWS = [10, 5]                    # 학습에 쓰는 최근 연수 (평가 연도 직전까지)
CV_YEARS = list(range(2009, 2022))
FULL_10Y_FROM = 2012                 # 데이터가 2001년부터라 10년 구간은 2012년 평가부터 누적 학습과 달라진다
NEWS_FEATURES = ["news_cnt", "news_p_neg", "news_p_neu", "news_p_pos"]
N_CORES = os.cpu_count() or 1

# --- 모델·placebo (031과 동일) ---
N_TREES, DEPTH, LR, SEED = 500, 4, 0.05, 42
N_PLACEBO = 20
T_THRESHOLD = 2.0
MODEL_NAMES = ["base", "news"] + [f"placebo_{s:02d}" for s in range(N_PLACEBO)]

LABELS = {"expanding": ("누적(031)", "#8a8985"), "10y": ("최근 10년", "#2a78d6"), "5y": ("최근 5년", "#d6542a")}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e3e2de"


def header(title: str) -> None:
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


def require_inputs() -> None:
    missing = [p for p in (PANEL_PATH, NEWS_PATH, TOTALS_PATH, EXPANDING_PATH) if not p.exists()]
    if missing:
        raise SystemExit("031의 결과가 없음 -> 031을 cv 단계까지 실행하세요:\n" + "\n".join(map(str, missing)))


# ===========================================================================
# 데이터·모델 (031과 같은 정의)
# ===========================================================================

def load_dataset() -> tuple:
    """패널 + 뉴스 feature(행 순서 유지). 기사가 없으면 news_cnt=0, 감성 확률은 NaN."""
    with np.load(PANEL_PATH) as z:
        features = list(z["features"])
        df = pd.DataFrame({"date": z["date"], "code": z["code"], "target": z["y"]})
        X = z["X"]
    df["target_rank"] = df.groupby("date")["target"].rank(pct=True) - 0.5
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


def fit_predict(X_tr, y_tr, X_te, device: str) -> np.ndarray:
    model = xgb.XGBRegressor(n_estimators=N_TREES, max_depth=DEPTH, learning_rate=LR, tree_method="hist",
                             device=device, n_jobs=N_CORES, missing=np.nan, random_state=SEED)
    model.fit(X_tr, y_tr)
    return np.asarray(model.predict(X_te), dtype=float)


# ===========================================================================
# 단계 1: 최근 N년 walk-forward CV
# ===========================================================================

def stage_cv(device: str) -> None:
    header(f"[cv] 최근 {WINDOWS}년 walk-forward CV (device={device})")
    require_inputs()
    df, X_base = load_dataset()
    print(f"행수 {len(df):,}, 뉴스가 있는 종목×거래일 {df['has_news'].mean():.1%}")
    news = df[NEWS_FEATURES].to_numpy(dtype=np.float32)
    dates = df["date"].to_numpy().astype(str)
    actual = df["target"].to_numpy()
    y_rank = df["target_rank"].to_numpy()
    covered = df["has_news"].to_numpy()
    groups = list(df.groupby(["date", "size_t"]).indices.values())
    FOLDS_DIR.mkdir(parents=True, exist_ok=True)

    bar = tqdm(total=len(WINDOWS) * len(CV_YEARS) * len(MODEL_NAMES), desc="fits")
    for window in WINDOWS:
        for year in CV_YEARS:
            start, end = f"{year - window}-01-01", f"{year - 1}-12-31"
            tr = np.flatnonzero((dates >= start) & (dates <= end))
            te = np.flatnonzero(np.char.startswith(dates, str(year)))
            means = {}
            for name in MODEL_NAMES:
                out_path = FOLDS_DIR / f"{window}y__{year}__{name}.csv"
                if out_path.exists():
                    means[name] = pd.read_csv(out_path)["ic"].mean()
                    bar.update()
                    continue
                if name == "base":
                    X_tr, X_te = X_base[tr], X_base[te]
                else:
                    block = news
                    if name.startswith("placebo"):
                        # 031과 같은 시드: 같은 날짜·같은 시총 3분위 안에서 뉴스 4개 열을 묶음째 종목 사이에 섞음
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
                res = pd.DataFrame({"window": f"{window}y", "model": name, "date": ic.index, "ic": ic.to_numpy(),
                                    "ic_cov": ic_cov.reindex(ic.index).to_numpy()})
                tmp = out_path.with_suffix(".tmp")
                res.to_csv(tmp, index=False)
                tmp.replace(out_path)
                means[name] = ic.mean()
                bar.update()
            pl = [v for k, v in means.items() if k.startswith("placebo")]
            tqdm.write(f"  {window}y {year} (학습 {dates[tr[0]]} ~ {dates[tr[-1]]}, {len(tr):,}행): "   # 패널은 날짜순
                       f"base={means['base']:.4f} news={means['news']:.4f} "
                       f"placebo 평균={np.mean(pl):.4f} (범위 {min(pl):.4f}~{max(pl):.4f})")
    bar.close()

    cv = pd.concat([pd.read_csv(FOLDS_DIR / f"{w}y__{y}__{m}.csv", dtype={"date": str})
                    for w in WINDOWS for y in CV_YEARS for m in MODEL_NAMES], ignore_index=True)
    cv.to_csv(RESULTS_DIR / "cv_daily.csv", index=False)
    print(f"저장 완료 -> {RESULTS_DIR}/cv_daily.csv")


# ===========================================================================
# 단계 2: 누적 학습과 비교
# ===========================================================================

def _paired(a: pd.Series, b: pd.Series) -> tuple:
    """(b - a)의 평균, t, 플러스 비율. 일별 IC를 월평균한 값을 넣는다."""
    d = (b - a).dropna()
    return d.mean(), d.mean() / (d.std() / np.sqrt(len(d))), (d > 0).mean()


def _monthly(cv: pd.DataFrame, value: str) -> pd.DataFrame:
    day = cv.pivot_table(index="date", columns="model", values=value)
    return day.groupby(day.index.str[:7]).mean()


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
    header("[report] 누적(031) vs 최근 10년 vs 최근 5년")
    require_inputs()
    rolled = pd.read_csv(RESULTS_DIR / "cv_daily.csv", dtype={"date": str})
    expanding = pd.read_csv(EXPANDING_PATH, dtype={"date": str}).assign(window="expanding")
    cvs = {"expanding": expanding, **{f"{w}y": rolled[rolled["window"] == f"{w}y"] for w in WINDOWS}}
    ic = {k: _monthly(v, "ic") for k, v in cvs.items()}
    icc = {k: _monthly(v, "ic_cov") for k, v in cvs.items()}
    for k in ic:
        if not ic[k].index.equals(ic["expanding"].index) or set(ic[k].columns) != set(MODEL_NAMES):
            raise SystemExit(f"{k}의 월 또는 모델 구성이 누적 결과와 다름 -> cv 단계를 확인하세요.")

    # 재현 확인: 10년 구간은 2009~2011년 학습 행이 누적과 같으므로 IC도 거의 같아야 한다
    key = ["model", "date"]
    same = expanding.merge(cvs["10y"], on=key, suffixes=("_exp", "_10y"))
    same = same[same["date"] < f"{FULL_10Y_FROM}-01-01"]
    gap = (same["ic_exp"] - same["ic_10y"]).abs().max()
    print(f"재현 확인(2009~{FULL_10Y_FROM - 1}, 누적 vs 10년): 일별 IC 최대 차이 {gap:.6f}")
    if gap > 1e-3:
        print("  주의: 학습 데이터가 같은데 차이가 큼 -> 031과 장치·코드·패널이 같은지 확인하세요.")

    periods = {"2009-2021": f"{CV_YEARS[0]}-01", f"{FULL_10Y_FROM}-2021": f"{FULL_10Y_FROM}-01"}
    rows = []
    for period, first in periods.items():
        base_exp = ic["expanding"]["base"].loc[first:]
        news_exp = ic["expanding"]["news"].loc[first:]
        for k in ic:
            t_ic, t_icc = ic[k].loc[first:], icc[k].loc[first:]
            placebos = [c for c in t_ic.columns if c.startswith("placebo")]
            delta, t, up = _paired(t_ic["base"], t_ic["news"])
            pl_delta = (t_ic[placebos].mean() - t_ic["base"].mean()).to_numpy()
            n_ge = int((pl_delta >= delta).sum())
            nd, nt, _ = _paired(t_ic[placebos].mean(axis=1), t_ic["news"])
            cd, ct, _ = _paired(t_icc["base"], t_icc["news"])
            row = {"period": period, "window": k, "n_months": len(t_ic),
                   "base_ic": t_ic["base"].mean(), "news_ic": t_ic["news"].mean(),
                   "news_delta": delta, "news_delta_t": t, "months_up": up,
                   "placebo_delta_mean": pl_delta.mean(), "placebo_delta_min": pl_delta.min(),
                   "placebo_delta_max": pl_delta.max(), "n_placebo_ge_news": n_ge,
                   "news_minus_placebo": nd, "news_minus_placebo_t": nt,
                   "covered_delta": cd, "covered_delta_t": ct,
                   "pass_rule": bool(t >= T_THRESHOLD and n_ge == 0)}
            if k != "expanding":
                for col, ref, series in (("base_vs_expanding_base", base_exp, t_ic["base"]),
                                         ("news_vs_expanding_news", news_exp, t_ic["news"]),
                                         ("news_vs_expanding_base", base_exp, t_ic["news"])):
                    row[col], row[f"{col}_t"], _ = _paired(ref, series)
            rows.append(row)
    summary = pd.DataFrame(rows)
    summary.to_csv(RESULTS_DIR / "summary.csv", index=False)
    for period in periods:
        header(f"요약 {period} (일별 IC의 월평균 기준)")
        s = summary[summary["period"] == period].set_index("window").drop(columns="period").T
        print(s.to_string())

    yearly = pd.concat({k: v[["base", "news"]].groupby(v.index.str[:4]).mean() for k, v in ic.items()}, axis=1)
    yearly.columns = [f"{k}_{m}" for k, m in yearly.columns]
    yearly.rename_axis("year").to_csv(RESULTS_DIR / "yearly.csv")
    header("연도별 IC")
    print(yearly.to_string(float_format=lambda v: f"{v:.4f}"))
    monthly = pd.concat({k: v[["base", "news"]] for k, v in ic.items()}, axis=1)
    monthly.columns = [f"{k}_{m}" for k, m in monthly.columns]
    monthly.rename_axis("month").to_csv(RESULTS_DIR / "cv_monthly.csv")

    # 플롯: (위) 학습 구간별 baseline의 12개월 평균, (가운데) 누적 baseline 대비 차이, (아래) 구간별 뉴스 증분
    _setup_font()
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    x = pd.to_datetime(ic["expanding"].index, format="%Y-%m")
    fig, axes = plt.subplots(3, 1, figsize=(14, 11), sharex=True, gridspec_kw={"height_ratios": [1.4, 1, 1]})
    fig.patch.set_facecolor("white")
    for k, (label, color) in LABELS.items():
        axes[0].plot(x, ic[k]["base"].rolling(12, min_periods=12).mean(), color=color, lw=2, label=label)
        if k != "expanding":
            diff = ic[k]["base"] - ic["expanding"]["base"]
            axes[1].plot(x, diff.rolling(12, min_periods=12).mean(), color=color, lw=2, label=f"{label} - 누적")
        inc = ic[k]["news"] - ic[k]["base"]
        axes[2].plot(x, inc.rolling(12, min_periods=12).mean(), color=color, lw=2, label=label)
    titles = ["baseline의 일별 Rank IC (최근 12개월 평균)", "학습 구간의 효과: 누적 baseline과의 차이 (최근 12개월 평균)",
              "뉴스의 증분: 같은 학습 구간의 news - base (최근 12개월 평균)"]
    for ax, title in zip(axes, titles):
        ax.set_title(title, loc="left", fontsize=12, color=INK)
        ax.legend(frameon=False, fontsize=9, loc="upper right")
        _style(ax)
    for ax in axes[1:]:
        ax.axhline(0, color=INK2, lw=1)
    fig.tight_layout()
    fig.savefig(IMAGES_DIR / "cv_monthly.png", dpi=180)
    plt.close(fig)
    print(f"\n저장 완료 -> {RESULTS_DIR}/, {IMAGES_DIR}/")


# ===========================================================================
# main
# ===========================================================================

STEPS = {"cv": stage_cv, "report": stage_report}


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
