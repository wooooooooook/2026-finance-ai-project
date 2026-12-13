"""056 발표 16·17·18번 슬라이드용 일회성 실험 (코드는 그림을 다시 뽑을 때 쓰므로 지우지 않는다).

최종 모델(053·055)과 같은 설정으로 입력만 바꾼 4개 시리즈를 개발 구간 2009~2021(156개월)에서 평가한다.
  - base39 : 최종 44개에서 is_jan과 시장 상태 4개를 뺀 39개           (17·18번)
  - full44 : 최종 모델 44개                                          (16·17·18번 기준)
  - flow5  : full44 + 12개월 순매수 5유형(ind, for, trust, fin, ofin)  (16번)
  - flow12 : full44 + 12개월 순매수 12유형 전부                         (16번)
공통: XGBoost, 깊이 5, 학습률 0.05, subsample 0.8, colsample 0.8, min_child_weight 100, 확장 창(2001-02부터),
평가 연도 Y마다 라벨 ≤ (Y-1)-12로 재학습, 트리 수는 직전 2년 검증 + 조기 종료(최대 3000), 난수 시드 42 고정,
결측은 NaN 그대로, 라벨·feature는 월별 횡단면 순위. 2022-01 이후 파일은 읽지 않는다. 채택 판정은 하지 않는다(보고용).

실행:   uv run python members/wooooooooook/056_slide_support/slide-support.py
그림만: uv run python members/wooooooooook/056_slide_support/slide-support.py --plot-only   (outputs/ic_monthly.csv 필요)
"""

from pathlib import Path
import sys
import time

print(f"[{time.strftime('%H:%M:%S')}] 패키지(numpy, pandas, xgboost)를 불러오는 중입니다...", flush=True)

import numpy as np
import pandas as pd
import xgboost as xgb

# ---------------------------------------------------------------- 설정 (실행 전에 확정, 결과를 보고 바꾸지 않는다)
EXP_DIR = Path(__file__).resolve().parent
ROOT = next(p for p in [EXP_DIR, *EXP_DIR.parents] if (p / "raw").is_dir())
RAW = ROOT / "raw"
OUT = EXP_DIR / "outputs"

EXCLUDE = {"004730", "217590"}
LAST_FILE_YM = 202112          # 2022-01 이후 데이터는 읽지 않는다
FIRST_T = 200101
LAST_T = 202111                # 마지막 feature 월 (라벨 = 2021-12)
EVAL_YEARS = list(range(2009, 2022))
SEED = 42
MAX_DEPTH = 5
MAX_TREES = 3000
EARLY_STOP = 100
XGB_PARAMS = dict(
    objective="reg:squarederror",
    tree_method="hist",
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    min_child_weight=100,
    n_jobs=-1,
    random_state=SEED,
)
NW_LAG = 4
REPRO_IC_055 = 0.1247          # 055_dev_period의 전체 IC. full44가 이 값과 같아야 한다.

FLOW_TYPES = {
    "ind": "net_individual",
    "inst": "net_institution_total",
    "pen": "net_pension",
    "fin": "net_financial_investment",
    "insu": "net_insurance",
    "trust": "net_trust",
    "pe": "net_private_equity",
    "bank": "net_bank",
    "ofin": "net_other_finance",
    "ocorp": "net_other_corporation",
    "ofor": "net_other_foreign",
    "for": "net_foreign",
}
PAPER5 = ["ind", "for", "trust", "fin", "ofin"]
JAN_COL = "is_jan"
MKT_COLS = ["mkt_ret_1", "mkt_ret_3", "mkt_ret_12", "mkt_disp"]
PERIODS = ["warmup_2000", "train_2001_2021"]
N_MONTHS = 264  # 2000-01 ~ 2021-12


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------- 데이터 로드
def load_returns(var):
    frames = [
        pd.read_csv(RAW / "returns" / f"{period}__{var}.csv", index_col="month", encoding="utf-8-sig")
        for period in PERIODS
    ]
    for fr in frames[1:]:
        assert list(fr.columns) == list(frames[0].columns), f"{var}: 기간 간 종목 열 불일치"
    df = pd.concat(frames)
    df.index = [int(str(m).replace("-", "")) for m in df.index]
    df.columns = [str(c) for c in df.columns]
    df = df.drop(columns=[c for c in df.columns if c in EXCLUDE]).sort_index()
    assert df.index.is_unique and df.index.max() == LAST_FILE_YM
    return df.astype(float)


def load_month_folder(folder, cols, months, tickers):
    files = sorted(p for p in folder.glob("*.csv") if p.stem.isdigit() and int(p.stem) <= LAST_FILE_YM)
    parts = []
    for p in files:
        df = pd.read_csv(p, encoding="utf-8-sig", dtype={"티커": str}, usecols=["티커"] + cols)
        df["ym"] = int(p.stem)
        parts.append(df)
    long = pd.concat(parts, ignore_index=True)
    dup = long.duplicated(["ym", "티커"]).sum()
    if dup:
        log(f"  경고: {folder.name} (월, 티커) 중복 {dup}행 → 마지막 행 사용")
        long = long.drop_duplicates(["ym", "티커"], keep="last")
    return {
        c: long.pivot(index="ym", columns="티커", values=c).reindex(index=months, columns=tickers).astype(float)
        for c in cols
    }


def null_all_zero_months(w, name):
    zero = w.notna().any(axis=1) & (w.fillna(0) == 0).all(axis=1)
    if zero.any():
        log(f"  {name}: 전 종목 0인 달 {zero.sum()}개 → NaN ({zero[zero].index.min()}~{zero[zero].index.max()})")
    return w.mask(zero, np.nan)


# ---------------------------------------------------------------- feature
def build_features():
    log("returns 로드 (warmup + train, 2021-12까지)")
    ret = load_returns("adjusted_monthly_return")
    mcap = load_returns("raw_month_end_market_cap").reindex_like(ret)
    price = load_returns("raw_month_end_price").reindex_like(ret)
    months, tickers = ret.index, ret.columns
    assert list(months) == sorted(months) and len(months) == N_MONTHS, "월 인덱스가 2000-01~2021-12 연속이 아님"

    tf = RAW / "trading_flow"
    log("trading_flow 로드")
    pc = load_month_folder(tf / "price_change", ["거래대금"], months, tickers)
    fhd = load_month_folder(tf / "foreign_holding", ["상장주식수", "보유수량"], months, tickers)
    flows = {k: load_month_folder(tf / v, ["순매수거래대금", "순매수거래량"], months, tickers) for k, v in FLOW_TYPES.items()}
    log("fundamental 로드")
    fd = load_month_folder(RAW / "fundamental", ["PER", "PBR", "EPS", "DIV"], months, tickers)

    f = {}
    r = ret
    f["rev_1"] = r
    logr = np.log1p(r.where(r > -1))
    f["mom_12_2"] = np.expm1(logr.shift(1).rolling(11, min_periods=8).sum())
    f["vol_12"] = r.rolling(12, min_periods=8).std()
    mcap_pos = mcap.where(mcap > 0)
    f["log_mcap"] = np.log(mcap_pos)
    f["log_price"] = np.log(price.where(price > 0))
    tv = pc["거래대금"]
    turnover = tv / mcap_pos
    f["turnover_1"] = turnover
    f["abn_turnover"] = np.log(turnover / turnover.shift(1).rolling(11, min_periods=6).mean())
    f["illiq"] = r.abs() / tv.where(tv > 0)
    shares = fhd["상장주식수"].where(fhd["상장주식수"] > 0)
    fh = fhd["보유수량"] / shares
    if "016880" in fh.columns and 200705 in fh.index:
        fh.loc[200705, "016880"] = np.nan
    f["fh_ratio"] = fh
    f["fh_d1"] = fh - fh.shift(1)
    f["fh_d3"] = fh - fh.shift(3)
    for k, d in flows.items():
        net = d["순매수거래대금"]
        f[f"flow_{k}_1"] = net / mcap_pos
        f[f"flow_{k}_3"] = net.rolling(3, min_periods=3).sum() / mcap_pos
    per = null_all_zero_months(fd["PER"], "PER")
    pbr = null_all_zero_months(fd["PBR"], "PBR")
    eps = null_all_zero_months(fd["EPS"], "EPS")
    div = null_all_zero_months(fd["DIV"], "DIV")
    f["bm"] = 1.0 / pbr.where(pbr > 0)
    f["ep"] = 1.0 / per.where(per > 0)
    f["eps_pos"] = (eps > 0).astype(float).where(eps.notna())
    f["div_yield"] = div
    base_cols = list(f.keys())
    assert len(base_cols) == 39, len(base_cols)

    # 12개월 순매수(16번용): t-12 ~ t-1의 월별 (순매수거래량 ÷ 상장주식수) 합. 가장 최근 달(t)은 제외, 9개월 미만이면 NaN.
    flowv_cols = []
    for k, d in flows.items():
        ratio = d["순매수거래량"] / shares
        f[f"flowv_{k}_12"] = ratio.shift(1).rolling(12, min_periods=9).sum()
        flowv_cols.append(f"flowv_{k}_12")

    for k, w in f.items():
        assert w.index.equals(months) and w.columns.equals(tickers), k
        f[k] = w.replace([np.inf, -np.inf], np.nan)

    r_univ = r.where(mcap_pos.notna())
    mkt_1 = r_univ.mean(axis=1)
    log_mkt = np.log1p(mkt_1)
    mkt = pd.DataFrame({
        "mkt_ret_1": mkt_1,
        "mkt_ret_3": np.expm1(log_mkt.rolling(3, min_periods=3).sum()),
        "mkt_ret_12": np.expm1(log_mkt.rolling(12, min_periods=12).sum()),
        "mkt_disp": r_univ.std(axis=1),
    }, index=months)
    mkt[JAN_COL] = (months.to_numpy() % 100 == 12).astype(float)  # t가 12월 = 라벨 월이 1월

    label = ret.shift(-1)  # 다음 달 수익률 (평가·학습 라벨에만 사용, feature에는 쓰지 않음)
    m_arr = months.to_numpy()
    in_range = (m_arr >= FIRST_T) & (m_arr <= LAST_T)
    mask = mcap_pos.notna().to_numpy() & in_range[:, None]
    ii, jj = np.nonzero(mask)
    long = pd.DataFrame({"ym": m_arr[ii], "ticker": tickers.to_numpy()[jj]})
    for k, w in f.items():
        long[k] = w.to_numpy()[ii, jj]
    long["ret_next"] = label.to_numpy()[ii, jj]
    return long, base_cols, flowv_cols, mkt


def to_rank(df, cols, by):
    g = df.groupby(by)[cols]
    rk = g.rank(method="average")
    n = g.transform("count")
    return (rk - 0.5) / n - 0.5


def build_dataset():
    long, base_cols, flowv_cols, mkt = build_features()
    log(f"유니버스 행 {len(long):,} (t월 시가총액 있음, t = 2001-01 ~ 2021-11)")
    rank_cols = base_cols + flowv_cols
    ranked = to_rank(long, rank_cols, long["ym"])
    data = pd.concat([long[["ym", "ticker", "ret_next"]], ranked], axis=1)
    data["y"] = to_rank(data, ["ret_next"], data["ym"])["ret_next"]  # 라벨이 없는 행은 NaN
    ym = data["ym"]
    data["lm"] = np.where(ym % 100 == 12, (ym // 100 + 1) * 100 + 1, ym + 1)  # 목표(라벨) 월
    for c in [JAN_COL] + MKT_COLS:
        data[c] = data["ym"].map(mkt[c])
    assert data[[JAN_COL] + MKT_COLS].notna().all().all(), "시장 상태 feature 결측"

    full44 = base_cols + [JAN_COL] + MKT_COLS
    series = {
        "base39": list(base_cols),
        "full44": full44,
        "flow5": full44 + [f"flowv_{k}_12" for k in PAPER5],
        "flow12": full44 + flowv_cols,
    }
    assert [len(series[s]) for s in series] == [39, 44, 49, 56], {s: len(c) for s, c in series.items()}
    log(f"표본 행 {len(data):,}, feature 월 {data['ym'].nunique()}개, 시리즈 입력 수 " + ", ".join(f"{s} {len(c)}" for s, c in series.items()))
    return data, series


# ---------------------------------------------------------------- 평가
def monthly_ic(lm, pred, ret, min_n=20):
    d = pd.DataFrame({"lm": np.asarray(lm), "p": np.asarray(pred, dtype=float), "r": np.asarray(ret, dtype=float)})
    d = d.dropna()
    out = {}
    for k, s in d.groupby("lm"):
        if len(s) < min_n or s["p"].nunique() < 2:
            continue
        out[k] = np.corrcoef(s["p"].rank().to_numpy(), s["r"].rank().to_numpy())[0, 1]
    return pd.Series(out, dtype=float).sort_index()


def nw_mean_t(x, lag=NW_LAG):
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    T = len(x)
    if T <= lag + 1:
        return (x.mean() if T else np.nan), np.nan
    m = x.mean()
    e = x - m
    s = e @ e / T
    for k in range(1, lag + 1):
        s += 2 * (1 - k / (lag + 1)) * (e[k:] @ e[:-k]) / T
    return m, m / np.sqrt(s / T)


def decile_ls(pred):
    d = pred[["lm", "prediction", "ret_next"]].dropna().copy()
    d["dec"] = d.groupby("lm")["prediction"].transform(lambda s: pd.qcut(s.rank(method="first"), 10, labels=False))
    m = d.groupby(["lm", "dec"])["ret_next"].mean().unstack()
    return nw_mean_t(m[9] - m[0])


# ---------------------------------------------------------------- walk-forward
def run_series(data, cols, name):
    outs, hps = [], []
    lm = data["lm"]
    for Y in EVAL_YEARS:
        fit_end = (Y - 1) * 100 + 12  # 학습 라벨은 직전 연말까지
        tr = data[(lm <= (Y - 3) * 100 + 12) & data["y"].notna()]
        va = data[(lm >= (Y - 2) * 100 + 1) & (lm <= fit_end) & data["y"].notna()]
        fit = data[(lm <= fit_end) & data["y"].notna()]
        te = data[(lm >= Y * 100 + 1) & (lm <= Y * 100 + 12)]
        # 미래정보 차단 확인
        assert fit["lm"].max() <= fit_end < te["lm"].min()
        assert (te["ym"] < te["lm"]).all()
        assert te["lm"].min() == Y * 100 + 1 and te["lm"].max() == Y * 100 + 12
        m = xgb.XGBRegressor(max_depth=MAX_DEPTH, n_estimators=MAX_TREES, early_stopping_rounds=EARLY_STOP,
                             eval_metric="rmse", **XGB_PARAMS)
        m.fit(tr[cols], tr["y"], eval_set=[(va[cols], va["y"])], verbose=False)
        n_trees = m.best_iteration + 1
        b = xgb.XGBRegressor(max_depth=MAX_DEPTH, n_estimators=n_trees, **XGB_PARAMS)
        b.fit(fit[cols], fit["y"])
        out = te[["ym", "lm", "ticker", "ret_next"]].copy()
        out["prediction"] = b.predict(te[cols])
        outs.append(out)
        hps.append({"series": name, "year": Y, "trees": n_trees})
        ic = monthly_ic(out["lm"], out["prediction"], out["ret_next"]).mean()
        log(f"  [{name}] {Y}: 학습 행 {len(fit):,}, 예측 행 {len(te):,}, 트리 {n_trees}, 참고 IC {ic:.4f}")
    return pd.concat(outs, ignore_index=True), pd.DataFrame(hps)


# ---------------------------------------------------------------- 요약 표
def market_regimes(pred):
    """그 달 표본 종목의 다음 달 수익률 동일가중 평균으로 국면을 나눈다(상위·하위 20% = 급등·급락)."""
    mkt = pred.groupby("lm")["ret_next"].mean()
    hi, lo = mkt.quantile(0.8), mkt.quantile(0.2)
    reg = {
        "전체": pd.Series(True, index=mkt.index),
        "상승달": mkt > 0,
        "하락달": mkt <= 0,
        "급등달": mkt >= hi,
        "급락달": mkt <= lo,
        "1월": pd.Series(mkt.index % 100 == 1, index=mkt.index),
        "1월 외": pd.Series(mkt.index % 100 != 1, index=mkt.index),
    }
    return reg, hi, lo


def summarize(preds, ics, n_feat):
    ref = next(iter(preds.values()))
    reg, hi, lo = market_regimes(ref)
    log(f"국면 기준: 급등달 시장 수익률 ≥ {hi:.2%}, 급락달 ≤ {lo:.2%}")
    rows, reg_rows = [], []
    for s, ic in ics.items():
        m, t = nw_mean_t(ic)
        ls_m, ls_t = decile_ls(preds[s])
        rows.append({"series": s, "n_features": n_feat[s], "months": len(ic), "ic_mean": m, "nw_t": t,
                     "ic_ir": m / ic.std(), "ic_pos_rate": float(np.mean(ic > 0)), "ls_monthly": ls_m, "ls_nw_t": ls_t})
        for name, flag in reg.items():
            sel = ic[flag.reindex(ic.index).fillna(False).to_numpy()]
            reg_rows.append({"series": s, "regime": name, "n": len(sel), "ic_mean": sel.mean()})
    summary = pd.DataFrame(rows)
    by_regime = pd.DataFrame(reg_rows).pivot(index="regime", columns="series", values="ic_mean")
    n_regime = pd.DataFrame(reg_rows).groupby("regime")["n"].first()
    by_regime.insert(0, "n", n_regime)
    by_regime = by_regime.reindex(list(reg.keys()))
    return summary, by_regime


def pair_tests(ics):
    rows = []
    for a, b in [("flow5", "full44"), ("flow12", "full44"), ("full44", "base39")]:
        d = (ics[a] - ics[b]).dropna()
        m, t = nw_mean_t(d)
        yr = d.groupby(d.index // 100).mean()
        rows.append({"a": a, "b": b, "diff_mean": m, "nw_t": t, "years_a_better": int((yr > 0).sum()), "years": len(yr)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 그림 (17번)
def plot_calendar_month(ic_monthly):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.family"] = "AppleGothic"
    plt.rcParams["axes.unicode_minus"] = False
    df = ic_monthly[["base39", "full44"]].dropna().copy()
    df["m"] = df.index % 100
    g = df.groupby("m")[["base39", "full44"]].mean()
    n_pos_jan = int((df.loc[df["m"] == 1, "base39"] > 0).sum())
    n_jan = int((df["m"] == 1).sum())

    fig, ax = plt.subplots(figsize=(10, 4.8))
    x = np.arange(12)
    ax.bar(x - 0.2, g["base39"], 0.4, color="#9e9e9e", label=f"기본 모델 (39개, 전체 평균 {df['base39'].mean():.3f})")
    ax.bar(x + 0.2, g["full44"], 0.4, color="#2166ac", label=f"최종 모델 (44개, 전체 평균 {df['full44'].mean():.3f})")
    ax.axhline(0, color="black", lw=0.8)
    jan_base = g.loc[1, "base39"]
    if jan_base < 0:
        ax.bar([-0.2], [jan_base], 0.4, color="#b2182b")  # 기본 모델 1월 강조
        ax.annotate(f"1월 IC 음수\n({n_jan}번 중 {n_pos_jan}번만 양수)", xy=(-0.2, jan_base),
                    xytext=(0.6, min(jan_base - 0.04, -0.06)), fontsize=9, color="#b2182b",
                    arrowprops=dict(arrowstyle="->", color="#b2182b"))
    ax.set_xticks(x)
    ax.set_xticklabels([f"{m}월" for m in range(1, 13)])
    ax.set_ylabel("평균 순위 IC (예측 월 기준)")
    lo = min(-0.08, float(g.min().min()) - 0.05)
    hi = max(0.22, float(g.max().max()) + 0.03)
    ax.set_ylim(lo, hi)
    ax.set_title("달력 월별 예측 성능 — 표본외 2009~2021 (월별 13개 평균)")
    ax.legend(fontsize=9, loc="upper left")
    fig.tight_layout()
    path = OUT / "fig_ic_by_calendar_month.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    log(f"그림 저장: {path}")
    print(g.round(3).T.to_string())


def main():
    OUT.mkdir(exist_ok=True)
    if "--plot-only" in sys.argv:
        ic_monthly = pd.read_csv(OUT / "ic_monthly.csv", index_col="lm")
        plot_calendar_month(ic_monthly)
        return

    import numpy, pandas, xgboost
    log(f"버전: numpy {numpy.__version__}, pandas {pandas.__version__}, xgboost {xgboost.__version__}, 시드 {SEED}")
    data, series = build_dataset()

    preds, hps, ics = {}, [], {}
    for name, cols in series.items():
        log(f"시리즈 {name} ({len(cols)}개) 학습·예측 시작")
        preds[name], hp = run_series(data, cols, name)
        hps.append(hp)
        ics[name] = monthly_ic(preds[name]["lm"], preds[name]["prediction"], preds[name]["ret_next"])
        assert len(ics[name]) == 156, (name, len(ics[name]))
    pd.concat(hps, ignore_index=True).to_csv(OUT / "hparams.csv", index=False)

    ic_monthly = pd.DataFrame(ics)
    ic_monthly.index.name = "lm"
    ic_monthly.to_csv(OUT / "ic_monthly.csv")

    summary, by_regime = summarize(preds, ics, {s: len(c) for s, c in series.items()})
    summary.to_csv(OUT / "summary.csv", index=False)
    by_regime.to_csv(OUT / "ic_by_regime.csv", index_label="regime")

    by_year = ic_monthly.groupby(ic_monthly.index // 100).mean()
    by_year.index.name = "year"
    by_year.to_csv(OUT / "ic_by_year.csv")

    cal = ic_monthly.groupby(ic_monthly.index % 100).mean()
    cal.index.name = "calendar_month"
    pos = (ic_monthly > 0).groupby(ic_monthly.index % 100).sum().add_suffix("_n_pos")
    cal.join(pos).to_csv(OUT / "ic_by_calendar_month.csv")

    diffs = pair_tests(ics)
    diffs.to_csv(OUT / "diff_tests.csv", index=False)

    pd.set_option("display.width", 200)
    log("요약 (개발 구간 2009~2021, 156개월):\n" + summary.round(4).to_string(index=False))
    log("국면별 IC:\n" + by_regime.round(4).to_string())
    log("연도별 IC:\n" + by_year.round(4).to_string())
    log("월별 차이 검정 (a − b):\n" + diffs.round(4).to_string(index=False))

    full_ic = float(summary.loc[summary["series"] == "full44", "ic_mean"].iloc[0])
    ok = abs(full_ic - REPRO_IC_055) < 0.0005
    log(f"full44 재현(055 {REPRO_IC_055}): {'일치' if ok else '불일치'} ({full_ic:.4f})")
    if not ok:
        log("경고: 055와 다르다. 슬라이드에 쓰기 전에 원인을 먼저 찾을 것.")

    plot_calendar_month(ic_monthly)
    log(f"출력: {OUT}")


if __name__ == "__main__":
    main()
