"""
retail_news.py: 036 실험 — "개인 거래 비중이 높은 종목에서 뉴스의 증분 Rank IC가 더 크다"를 035의 저장된 행 단위
예측값으로 검정한다. 새로 학습하지 않는다. 날짜마다 종목을 시가총액 대비 개인 거래 비중이 높은/낮은 그룹으로 나누고,
그룹 안에서 IC(뉴스 모델) − IC(base 모델)을 계산해 D = Δ_high − Δ_low의 평균이 0보다 큰지 본다.

입력(저장 결과를 데이터로 읽음):
  - 035_weak_baseline_news/results/preds/{weak,weak_news}__h{h}__{연도}.parquet  (행 단위 예측값, 기본 실행)
  - 026_news_sent_daily_5d/features/panel.npz  (log_mcap)
  - raw/daily_investor_flow/  (개인·전체 투자자의 매수·매도 거래대금)
034는 행 단위 예측값을 저장하지 않아(IC만 저장) 034 보조 분석은 하지 않는다.

실행 순서 (단계별 캐시, 끝난 단계는 건너뜀):
  group : retail_share_20, 시가총액 잔차, high/low 그룹
  eval  : 분석별 Δ_high, Δ_low, D와 검정, 그룹 통계, 연도별, 그래프

2009-01 ~ 2021-12(035의 CV 연도)만 사용한다. test 구간(2022~2025)은 쓰지 않는다.

사용법 (프로젝트 루트에서):
    uv run python members/wooooooooook/036_retail_news/retail_news.py
    uv run python members/wooooooooook/036_retail_news/retail_news.py group
    uv run python members/wooooooooook/036_retail_news/retail_news.py eval
"""

import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from tqdm import tqdm

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parents[2]
RAW = PROJECT_ROOT / "raw"
PRED_DIR = BASE_DIR.parent / "035_weak_baseline_news" / "results" / "preds"
PANEL_PATH = BASE_DIR.parent / "026_news_sent_daily_5d" / "features" / "panel.npz"
PRED034_DIR = BASE_DIR.parent / "034_news_horizon" / "results" / "preds"

FEATURES_DIR = BASE_DIR / "features"
RESULTS_DIR = BASE_DIR / "results"
IMAGES_DIR = BASE_DIR / "images"
GROUP_PATH = FEATURES_DIR / "groups.parquet"

DATA_END = "2021-12-31"
CV_YEARS = list(range(2009, 2022))
HORIZONS = [1, 5, 21]
MODELS = ("weak", "weak_news")        # base 모델, 뉴스 모델
N_WORKERS = 16

# --- 설계 (결과를 보기 전에 정함) ---
TD_RETAIL, MIN_RETAIL_OBS = 20, 16      # 20거래일 창에서 유효한 날이 16일(80%) 미만이면 결측
MIN_GROUP_STOCKS = 30                   # 그룹 하나라도 종목이 30개 미만인 날짜는 제외
NW_LAG = 42
NW_LAG_CHECK = [21, 63]
T_THRESHOLD = 2.0
# 분석 목록: (이름, 예측 기간, 표본). 판정은 main만, 나머지는 표로만 보고
ANALYSES = [("main", 1, "all"), ("aux_h5", 5, "all"), ("aux_h21", 21, "all"), ("aux_news_h1", 1, "news")]

INK, INK2, GRID = "#0b0b0b", "#52514e", "#e3e2de"
COLORS = {"main": "#2a78d6", "aux_h5": "#8a8985", "aux_h21": "#d6542a", "aux_news_h1": "#4a9d5b"}
LABELS = {"main": "h=1 (주 분석)", "aux_h5": "h=5 (보조)", "aux_h21": "h=21 (보조)", "aux_news_h1": "h=1, 뉴스가 있는 행만 (보조)"}


def header(title: str) -> None:
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


# ===========================================================================
# 단계 1: 개인 참여도와 그룹
# ===========================================================================

def load_pred_keys() -> pd.DataFrame:
    """035 예측값의 (날짜, 종목, 뉴스 유무). 평가 행은 모든 기간·모델에서 같다."""
    files = [PRED_DIR / f"weak__h1__{y}.parquet" for y in CV_YEARS]
    missing = [p for p in files if not p.exists()]
    if missing:
        raise SystemExit("035의 행 단위 예측값이 없음 -> 035를 cv 단계까지 실행하세요:\n" + "\n".join(map(str, missing[:3])))
    return pd.concat([pd.read_parquet(p, columns=["date", "code", "has_news"]) for p in files], ignore_index=True)


def retail_share(tickers: list) -> pd.DataFrame:
    """날짜×종목 retail_share_20 = 최근 20거래일(t 포함) 개인 매수+매도 거래대금 합 ÷ 전체 투자자 매수+매도 합."""
    cols = ["개인_매수거래대금", "개인_매도거래대금", "전체_매수거래대금", "전체_매도거래대금"]

    def read(code: str):
        d = pd.read_csv(RAW / "daily_investor_flow" / f"{code}.csv", usecols=["날짜", *cols], dtype={"날짜": str})
        d = d[d["날짜"] <= DATA_END].drop_duplicates("날짜").set_index("날짜")
        return code, d.apply(pd.to_numeric, errors="coerce")

    with ThreadPoolExecutor(max_workers=N_WORKERS) as pool:
        loaded = dict(tqdm(pool.map(read, tickers), total=len(tickers), desc="load investor flow"))
    dates = sorted(set().union(*(d.index for d in loaded.values())))
    wide = {c: pd.DataFrame({k: d[c] for k, d in loaded.items()}).reindex(index=dates, columns=tickers) for c in cols}
    retail = wide[cols[0]] + wide[cols[1]]
    total = wide[cols[2]] + wide[cols[3]]
    ok = retail.notna() & total.notna() & (total > 0)       # 개인·전체가 모두 있고 거래가 있는 날만 합에 넣음
    num = retail.where(ok).rolling(TD_RETAIL, min_periods=MIN_RETAIL_OBS).sum()
    den = total.where(ok).rolling(TD_RETAIL, min_periods=MIN_RETAIL_OBS).sum()
    return (num / den).where(den > 0)


def split_groups(df: pd.DataFrame) -> pd.DataFrame:
    """날짜마다 retail_share_20을 log_mcap에 횡단면 OLS하고, 잔차를 그날 잔차의 중앙값으로 high/low로 나눈다."""
    use = df[np.isfinite(df["retail_share_20"]) & np.isfinite(df["log_mcap"])].copy()
    g = use.groupby("date")
    dx = use["log_mcap"] - g["log_mcap"].transform("mean")
    dy = use["retail_share_20"] - g["retail_share_20"].transform("mean")
    sxy = (dx * dy).groupby(use["date"]).transform("sum")
    sxx = (dx ** 2).groupby(use["date"]).transform("sum")
    use["resid"] = dy - (sxy / sxx) * dx
    median = use.groupby("date")["resid"].transform("median")
    use["group"] = np.where(use["resid"] >= median, "high", "low")
    return df.merge(use[["date", "code", "resid", "group"]], on=["date", "code"], how="left")


def stage_group(device: str = "") -> None:
    header("[group] retail_share_20, 시가총액 잔차, high/low 그룹")
    if GROUP_PATH.exists() and GROUP_PATH.stat().st_size > 0:
        print(f"이미 존재 -> {GROUP_PATH}")
        return
    keys = load_pred_keys()
    print(f"035 평가 행 {len(keys):,} ({keys['date'].min()} ~ {keys['date'].max()}), 뉴스가 있는 행 {keys['has_news'].mean():.1%}")
    with np.load(PANEL_PATH) as z:
        names = [str(f) for f in z["features"]]
        panel = pd.DataFrame({"date": z["date"].astype(str), "code": z["code"].astype(str),
                              "log_mcap": z["X"][:, names.index("log_mktcap")]})
    panel = panel[panel["date"] >= f"{CV_YEARS[0]}-01-01"]

    share = retail_share(sorted(set(keys["code"])))
    row, col = share.index.get_indexer(keys["date"]), share.columns.get_indexer(keys["code"])
    assert (row >= 0).all() and (col >= 0).all()
    keys["retail_share_20"] = share.to_numpy()[row, col].astype(np.float32)
    keys = keys.merge(panel, on=["date", "code"], how="left", validate="one_to_one")
    print(f"retail_share_20 유효 {np.isfinite(keys['retail_share_20']).mean():.1%}, log_mcap 유효 {np.isfinite(keys['log_mcap']).mean():.1%}")
    s = keys["retail_share_20"].describe(percentiles=[.05, .5, .95])
    print("retail_share_20 분포: " + ", ".join(f"{k} {v:.3f}" for k, v in s.items() if k in ("mean", "5%", "50%", "95%")))
    if not (0 <= s["min"] and s["max"] <= 1 + 1e-6):
        raise SystemExit("retail_share_20이 0~1 범위가 아님 -> 데이터를 확인하세요.")

    out = split_groups(keys)
    print(f"그룹 배정 행 {out['group'].notna().mean():.1%} (high {(out['group'] == 'high').mean():.1%}, "
          f"low {(out['group'] == 'low').mean():.1%})")
    FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    tmp = GROUP_PATH.with_suffix(".tmp")
    out.to_parquet(tmp, index=False)
    tmp.replace(GROUP_PATH)
    print(f"저장 완료 -> {GROUP_PATH}")


# ===========================================================================
# 단계 2: 그룹별 증분과 D 검정
# ===========================================================================

def load_preds(model: str, h: int) -> pd.DataFrame:
    parts = [pd.read_parquet(PRED_DIR / f"{model}__h{h}__{y}.parquet", columns=["date", "code", "pred", "target", "has_news"])
             for y in CV_YEARS]
    return pd.concat(parts, ignore_index=True)


def ic_by_group(df: pd.DataFrame) -> pd.Series:
    """(날짜, 그룹)별 Spearman 상관(Rank IC)."""
    tmp = df[["date", "group", "pred", "target"]].copy()
    g = tmp.groupby(["date", "group"], observed=True)
    tmp["p"], tmp["a"] = g["pred"].rank(), g["target"].rank()
    g = tmp.groupby(["date", "group"], observed=True)
    tmp["p"] -= g["p"].transform("mean")
    tmp["a"] -= g["a"].transform("mean")
    tmp["pa"], tmp["pp"], tmp["aa"] = tmp["p"] * tmp["a"], tmp["p"] ** 2, tmp["a"] ** 2
    s = tmp.groupby(["date", "group"], observed=True)[["pa", "pp", "aa"]].sum()
    return (s["pa"] / np.sqrt(s["pp"] * s["aa"])).replace([np.inf, -np.inf], np.nan)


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


def run_analysis(groups: pd.DataFrame, h: int, subset: str) -> dict:
    """한 분석의 날짜별 Δ_high, Δ_low, D와 사용한 표본 정보."""
    ic, used = {}, None
    for model in MODELS:
        df = load_preds(model, h).merge(groups[["date", "code", "group"]], on=["date", "code"], how="left")
        df = df[df["group"].notna()]
        if subset == "news":
            df = df[df["has_news"]]
        df = df.assign(group=df["group"].astype("category"))
        ic[model] = ic_by_group(df)
        if used is None:
            used = df
    # 그룹 하나라도 종목이 30개 미만인 날짜는 제외 (두 모델의 평가 행은 같다)
    size = used.groupby(["date", "group"], observed=True).size().unstack("group")
    ok_dates = size.index[(size["high"] >= MIN_GROUP_STOCKS) & (size["low"] >= MIN_GROUP_STOCKS)]
    delta = {}
    for g in ("high", "low"):
        delta[g] = (ic["weak_news"].xs(g, level="group") - ic["weak"].xs(g, level="group")).reindex(ok_dates)
    series = pd.DataFrame({"delta_high": delta["high"], "delta_low": delta["low"]})
    series["D"] = series["delta_high"] - series["delta_low"]
    return {"series": series.dropna(), "n_dates_all": len(size), "n_dates_used": len(ok_dates),
            "ic": {m: ic[m].unstack("group").reindex(ok_dates) for m in MODELS}, "rows": used}


def stage_eval(device: str = "") -> None:
    header("[eval] 그룹별 뉴스의 증분과 D = Δ_high − Δ_low")
    if not GROUP_PATH.exists():
        raise SystemExit("group 단계를 먼저 실행하세요.")
    groups = pd.read_parquet(GROUP_PATH)
    if not PRED034_DIR.exists():
        print("참고: 034는 행 단위 예측값을 저장하지 않아(IC만 저장) 034 보조 분석은 하지 않는다.")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    summary, yearly, daily, stats = [], [], [], []
    for name, h, subset in ANALYSES:
        res = run_analysis(groups, h, subset)
        s = res["series"]
        row = {"analysis": name, "horizon": h, "sample": subset, "n_dates": len(s),
               "n_dates_excluded": res["n_dates_all"] - res["n_dates_used"]}
        for g in ("high", "low"):
            row[f"ic_base_{g}"] = res["ic"]["weak"][g].reindex(s.index).mean()
            row[f"ic_news_{g}"] = res["ic"]["weak_news"][g].reindex(s.index).mean()
        row.update(delta_high=s["delta_high"].mean(), delta_low=s["delta_low"].mean(),
                   delta_high_nw_t=newey_west(s["delta_high"], NW_LAG)[1],
                   delta_low_nw_t=newey_west(s["delta_low"], NW_LAG)[1],
                   D=s["D"].mean(), D_nw_t=newey_west(s["D"], NW_LAG)[1],
                   **{f"D_nw_t_lag{L}": newey_west(s["D"], L)[1] for L in NW_LAG_CHECK},
                   D_monthly_t=monthly_t(s["D"]))
        if name == "main":
            row["verdict"] = ("지지" if row["D_nw_t"] >= T_THRESHOLD else
                              "반대 방향" if row["D_nw_t"] <= -T_THRESHOLD else "확인하지 못함")
        summary.append(row)
        for year, v in s.groupby(s.index.str[:4]).mean().iterrows():
            yearly.append((name, h, subset, int(year), v["delta_high"], v["delta_low"], v["D"]))
        daily.append(s.reset_index().rename(columns={"index": "date"}).assign(analysis=name))

        # 그룹 통계: 판정 분석(main)이면 모든 행 기준으로 전체, 뉴스 표본이면 뉴스가 있는 행 기준
        rows = res["rows"][res["rows"]["date"].isin(s.index)]
        rows = rows.merge(groups[["date", "code", "log_mcap", "retail_share_20"]], on=["date", "code"], how="left")
        for g in ("high", "low"):
            r = rows[rows["group"] == g]
            n_days = r["date"].nunique()
            stats.append({"analysis": name, "group": g, "n_dates": n_days,
                          "avg_stocks_per_day": len(r) / n_days, "news_row_share": r["has_news"].mean(),
                          "avg_news_stocks_per_day": r["has_news"].sum() / n_days,
                          "avg_mktcap_won": float(np.exp(r["log_mcap"]).mean()),
                          "median_mktcap_won": float(np.exp(r["log_mcap"]).median()),
                          "avg_retail_share_20": r["retail_share_20"].mean()})
    summary = pd.DataFrame(summary)
    yearly = pd.DataFrame(yearly, columns=["analysis", "horizon", "sample", "year", "delta_high", "delta_low", "D"])
    stats = pd.DataFrame(stats)
    daily = pd.concat(daily, ignore_index=True)
    summary.to_csv(RESULTS_DIR / "summary.csv", index=False)
    stats.to_csv(RESULTS_DIR / "group_stats.csv", index=False)
    yearly.to_csv(RESULTS_DIR / "yearly.csv", index=False)
    daily.to_csv(RESULTS_DIR / "daily_D.csv", index=False)

    header("분석별 요약 (Δ = IC(뉴스 모델) − IC(base 모델), 그룹 안에서 계산)")
    print(summary.set_index("analysis").T.to_string())
    header("그룹 통계 (main은 모든 행 기준)")
    print(stats.to_string(index=False, float_format=lambda v: f"{v:,.4g}"))
    m = stats[stats["analysis"] == "main"].set_index("group")
    gap = m.at["high", "news_row_share"] - m.at["low", "news_row_share"]
    print(f"\n뉴스 커버리지 차이(high − low): {gap:+.1%}p" + (" -> 5%p 이상이라 '뉴스가 있는 행만' 보조 결과를 우선해서 읽을 것" if abs(gap) >= 0.05 else ""))
    main = summary[summary["analysis"] == "main"].iloc[0]
    print(f"\n[판정] 주 분석(035 weak, h=1): D = {main['D']:+.5f}, Newey-West t = {main['D_nw_t']:.2f} -> 가설 {main['verdict']}")

    header("연도별 Δ_high, Δ_low, D")
    print(yearly[yearly["analysis"] == "main"].set_index("year")[["delta_high", "delta_low", "D"]].to_string(
        float_format=lambda v: f"{v:+.4f}"))
    plot(daily)
    print(f"\n저장 완료 -> {RESULTS_DIR}/, {IMAGES_DIR}/")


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


def plot(daily: pd.DataFrame) -> None:
    """D의 최근 252거래일 이동평균. (위) 모든 행, 예측 기간 3개 (아래) h=1에서 모든 행과 뉴스가 있는 행만."""
    _setup_font()
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True, sharey=True)
    fig.patch.set_facecolor("white")
    panels = [(axes[0], ["main", "aux_h5", "aux_h21"], "D = Δ_high − Δ_low (모든 행): 예측 기간별"),
              (axes[1], ["main", "aux_news_h1"], "D = Δ_high − Δ_low (h=1): 모든 행과 뉴스가 있는 행만")]
    for ax, names, title in panels:
        for name in names:
            s = daily[daily["analysis"] == name].set_index("date")["D"]
            ax.plot(pd.to_datetime(s.index), s.rolling(252, min_periods=252).mean(), color=COLORS[name], lw=1.8,
                    label=LABELS[name])
        ax.axhline(0, color=INK2, lw=1)
        ax.set_title(f"{title} (최근 252거래일 평균)", loc="left", fontsize=12, color=INK)
        ax.set_ylabel("D", color=INK2)
        ax.legend(frameon=False, fontsize=9, loc="upper left", ncol=3)
        _style(ax)
    fig.tight_layout()
    fig.savefig(IMAGES_DIR / "d_monthly.png", dpi=180)
    plt.close(fig)


# ===========================================================================
# main
# ===========================================================================

STEPS = {"group": stage_group, "eval": stage_eval}


def main() -> None:
    args = sys.argv[1:]
    unknown = [a for a in args if a not in STEPS]
    if unknown:
        raise SystemExit(f"알 수 없는 인자: {unknown} (가능: {list(STEPS)})")
    for name in args or list(STEPS):
        STEPS[name]()


if __name__ == "__main__":
    main()
