"""041 월별 순위 예측 기준 실험: Ridge vs XGBoost vs 두 모델 평균 앙상블.

설계는 같은 폴더 README.md 참고. 2022-01 이후 데이터는 읽지 않는다(테스트 구간 미사용).
"""

from pathlib import Path
import time

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.linear_model import Ridge

# ---------------------------------------------------------------- 설정
EXP_DIR = Path(__file__).resolve().parent
ROOT = EXP_DIR.parents[2]
RAW = ROOT / "raw"
OUT = EXP_DIR / "outputs"

EXCLUDE = {"004730", "217590"}           # PREPROCESSING.md 1번
LAST_FILE_YM = 202112                    # 2022-01 이후 파일은 읽지 않는다
FIRST_T, LAST_T = 200101, 202111         # feature 월 t (라벨 월 t+1 = 200102 ~ 202112)
EVAL_YEARS = range(2009, 2022)           # 라벨 연도 기준 표본외 평가
SEED = 41

RIDGE_ALPHAS = [0.1, 1, 10, 100, 1000]
XGB_DEPTHS = [3, 5]
XGB_MAX_TREES = 2000
XGB_EARLY_STOP = 100
XGB_PARAMS = dict(
    objective="reg:squarederror",
    tree_method="hist",
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    min_child_weight=100,
    random_state=SEED,
    n_jobs=-1,
)
NW_LAG = 4  # floor(4 * (156/100)^(2/9))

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
MACRO_COLS = ["base_rate", "fx_change", "term_spread", "cpi_yoy", "kospi_rv"]


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------- 데이터 로드
def load_returns(var):
    """returns/의 warmup_2000 + train_2001_2021 → 행=YYYYMM(int), 열=종목코드(str)."""
    frames = [
        pd.read_csv(RAW / "returns" / f"{period}__{var}.csv", index_col="month", encoding="utf-8-sig")
        for period in ["warmup_2000", "train_2001_2021"]
    ]
    df = pd.concat(frames)
    df.index = [int(str(m).replace("-", "")) for m in df.index]
    df.columns = [str(c) for c in df.columns]
    df = df.drop(columns=[c for c in df.columns if c in EXCLUDE]).sort_index()
    assert df.index.max() <= LAST_FILE_YM
    return df.astype(float)


def load_month_folder(folder, cols, months, tickers):
    """`YYYYMM.csv` 폴더 → {컬럼: 행=월, 열=종목 wide}. 2022-01 이후 파일은 건너뛴다."""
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
    """그 달 값이 전부 0이면 데이터 없음 → NaN (PREPROCESSING.md 7번)."""
    zero = w.notna().any(axis=1) & (w.fillna(0) == 0).all(axis=1)
    if zero.any():
        log(f"  {name}: 전 종목 0인 달 {zero.sum()}개 → NaN ({zero[zero].index.min()}~{zero[zero].index.max()})")
    return w.mask(zero, np.nan)


# ---------------------------------------------------------------- feature
def build_features():
    log("returns 로드")
    ret = load_returns("adjusted_monthly_return")
    mcap = load_returns("raw_month_end_market_cap").reindex_like(ret)
    price = load_returns("raw_month_end_price").reindex_like(ret)
    months, tickers = ret.index, ret.columns
    assert list(months) == sorted(months) and len(months) == 264, "월 인덱스가 2000-01~2021-12 연속이 아님"
    log(f"  종목 {len(tickers)}개, 월 {months.min()}~{months.max()}")

    tf = RAW / "trading_flow"
    log("trading_flow 로드")
    pc = load_month_folder(tf / "price_change", ["거래대금"], months, tickers)
    fhd = load_month_folder(tf / "foreign_holding", ["상장주식수", "보유수량"], months, tickers)
    flows = {k: load_month_folder(tf / v, ["순매수거래대금"], months, tickers)["순매수거래대금"] for k, v in FLOW_TYPES.items()}
    log("fundamental 로드")
    fd = load_month_folder(RAW / "fundamental", ["PER", "PBR", "EPS", "DIV"], months, tickers)

    f = {}
    # 가격
    r = ret
    f["rev_1"] = r
    logr = np.log1p(r.where(r > -1))
    f["mom_12_2"] = np.expm1(logr.shift(1).rolling(11, min_periods=8).sum())
    f["vol_12"] = r.rolling(12, min_periods=8).std()
    mcap_pos = mcap.where(mcap > 0)
    f["log_mcap"] = np.log(mcap_pos)
    f["log_price"] = np.log(price.where(price > 0))
    # 거래
    tv = pc["거래대금"]
    turnover = tv / mcap_pos
    f["turnover_1"] = turnover
    f["abn_turnover"] = np.log(turnover / turnover.shift(1).rolling(11, min_periods=6).mean())
    f["illiq"] = r.abs() / tv.where(tv > 0)
    # 외국인 보유
    fh = fhd["보유수량"] / fhd["상장주식수"].where(fhd["상장주식수"] > 0)
    if "016880" in fh.columns and 200705 in fh.index:
        fh.loc[200705, "016880"] = np.nan  # 감자 과도기 행 (PREPROCESSING.md 5번)
    f["fh_ratio"] = fh
    f["fh_d1"] = fh - fh.shift(1)
    f["fh_d3"] = fh - fh.shift(3)
    # 투자자 유형별 순매수강도 (행 없음 = NaN, 0으로 채우지 않음)
    for k, net in flows.items():
        f[f"flow_{k}_1"] = net / mcap_pos
        f[f"flow_{k}_3"] = net.rolling(3, min_periods=3).sum() / mcap_pos
    # 펀더멘털 (0 = 결측/적자)
    per = null_all_zero_months(fd["PER"], "PER")
    pbr = null_all_zero_months(fd["PBR"], "PBR")
    eps = null_all_zero_months(fd["EPS"], "EPS")
    div = null_all_zero_months(fd["DIV"], "DIV")
    f["bm"] = 1.0 / pbr.where(pbr > 0)
    f["ep"] = 1.0 / per.where(per > 0)
    f["eps_pos"] = (eps > 0).astype(float).where(eps.notna())
    f["div_yield"] = div

    for k, w in f.items():
        assert w.index.equals(months) and w.columns.equals(tickers), k
        f[k] = w.replace([np.inf, -np.inf], np.nan)

    label = ret.shift(-1)  # r(t+1)

    # 종목 유니버스 = t월 시가총액이 있는 종목 (t 시점에 알 수 있는 정보만으로 정함)
    m_arr = months.to_numpy()
    in_range = (m_arr >= FIRST_T) & (m_arr <= LAST_T)
    mask = mcap_pos.notna().to_numpy() & in_range[:, None]
    ii, jj = np.nonzero(mask)
    long = pd.DataFrame({"ym": m_arr[ii], "ticker": tickers.to_numpy()[jj]})
    for k, w in f.items():
        long[k] = w.to_numpy()[ii, jj]
    long["ret_next"] = label.to_numpy()[ii, jj]
    return long, list(f.keys())


def to_rank(df, cols, by):
    """그룹(월) 안에서 순위 → [-0.5, 0.5]. NaN은 NaN 유지."""
    g = df.groupby(by)[cols]
    rk = g.rank(method="average")
    n = g.transform("count")
    return (rk - 0.5) / n - 0.5


def build_dataset():
    long, feat_cols = build_features()
    log(f"유니버스 행 {len(long):,} (t월 시가총액 있음)")

    na_flag_src = [c for c in feat_cols if c not in ("rev_1", "log_mcap", "log_price", "turnover_1")]
    flags = long[na_flag_src].isna().astype(float).add_suffix("_na")

    ranked = to_rank(long, feat_cols, long["ym"])
    data = pd.concat([long[["ym", "ticker", "ret_next"]], ranked, flags], axis=1)

    # 라벨이 있는 행만 학습·평가 대상
    data = data[data["ret_next"].notna()].reset_index(drop=True)
    data["y"] = to_rank(data, ["ret_next"], data["ym"])["ret_next"]
    ym = data["ym"]
    data["lm"] = np.where(ym % 100 == 12, (ym // 100 + 1) * 100 + 1, ym + 1)

    macro = pd.read_csv(RAW / "macro" / "train.csv")
    assert macro["ym"].max() <= LAST_FILE_YM
    data = data.merge(macro[["ym"] + MACRO_COLS], on="ym", how="left")
    assert data[MACRO_COLS].notna().all().all(), "macro 결측"

    flag_cols = list(flags.columns)
    log(f"표본 행 {len(data):,}, 월 {data['ym'].nunique()}개, 월별 종목 수 "
        f"{data.groupby('ym').size().min()}~{data.groupby('ym').size().max()}")
    log(f"feature: 순위 {len(feat_cols)} + 결측 플래그 {len(flag_cols)} + 거시 {len(MACRO_COLS)}")
    return data, feat_cols, flag_cols


# ---------------------------------------------------------------- 평가 함수
def monthly_ic(lm, pred, ret):
    d = pd.DataFrame({"lm": np.asarray(lm), "p": np.asarray(pred), "r": np.asarray(ret)})
    out = {}
    for k, s in d.groupby("lm"):
        out[k] = np.corrcoef(s["p"].rank().to_numpy(), s["r"].rank().to_numpy())[0, 1]
    return pd.Series(out).sort_index()


def nw_mean_t(x, lag=NW_LAG):
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    T = len(x)
    m = x.mean()
    e = x - m
    s = e @ e / T
    for k in range(1, lag + 1):
        s += 2 * (1 - k / (lag + 1)) * (e[k:] @ e[:-k]) / T
    return m, m / np.sqrt(s / T)


def decile_returns(df, col):
    d = df[["lm", col, "ret_next"]].copy()
    d["dec"] = d.groupby("lm")[col].transform(lambda s: pd.qcut(s.rank(method="first"), 10, labels=False))
    return d.groupby(["lm", "dec"])["ret_next"].mean().unstack()


# ---------------------------------------------------------------- 모델
def ridge_matrix(df, feat_cols, flag_cols, mu, sd):
    macro_z = (df[MACRO_COLS] - mu) / sd
    return pd.concat([df[feat_cols].fillna(0.0), df[flag_cols], macro_z], axis=1)


def xgb_matrix(df, feat_cols, flag_cols):
    return df[feat_cols + flag_cols + MACRO_COLS]


def macro_stats(df):
    return df[MACRO_COLS].mean(), df[MACRO_COLS].std(ddof=0).replace(0, 1.0)


def run_walk_forward(data, feat_cols, flag_cols):
    preds, hp = [], []
    last_ridge, last_xgb, last_ridge_cols = None, None, None
    for Y in EVAL_YEARS:
        lm = data["lm"]
        tr = data[lm <= (Y - 3) * 100 + 12]
        va = data[(lm >= (Y - 2) * 100 + 1) & (lm <= (Y - 1) * 100 + 12)]
        fit = data[lm <= (Y - 1) * 100 + 12]
        te = data[(lm >= Y * 100 + 1) & (lm <= Y * 100 + 12)]
        t0 = time.time()

        # Ridge: alpha 선택 (학습 구간 통계로 거시 표준화)
        mu, sd = macro_stats(tr)
        Xtr, Xva = ridge_matrix(tr, feat_cols, flag_cols, mu, sd), ridge_matrix(va, feat_cols, flag_cols, mu, sd)
        ridge_val = {}
        for a in RIDGE_ALPHAS:
            m = Ridge(alpha=a).fit(Xtr, tr["y"])
            ridge_val[a] = monthly_ic(va["lm"], m.predict(Xva), va["ret_next"]).mean()
        best_a = max(ridge_val, key=ridge_val.get)
        mu, sd = macro_stats(fit)
        Xfit = ridge_matrix(fit, feat_cols, flag_cols, mu, sd)
        ridge = Ridge(alpha=best_a).fit(Xfit, fit["y"])
        p_ridge = ridge.predict(ridge_matrix(te, feat_cols, flag_cols, mu, sd))

        # XGBoost: depth·트리 수 선택
        Xtr, Xva = xgb_matrix(tr, feat_cols, flag_cols), xgb_matrix(va, feat_cols, flag_cols)
        xgb_val = {}
        for d in XGB_DEPTHS:
            m = xgb.XGBRegressor(max_depth=d, n_estimators=XGB_MAX_TREES, early_stopping_rounds=XGB_EARLY_STOP,
                                 eval_metric="rmse", **XGB_PARAMS)
            m.fit(Xtr, tr["y"], eval_set=[(Xva, va["y"])], verbose=False)
            ic = monthly_ic(va["lm"], m.predict(Xva), va["ret_next"]).mean()
            xgb_val[d] = (ic, m.best_iteration + 1)
        best_d = max(xgb_val, key=lambda k: xgb_val[k][0])
        n_trees = xgb_val[best_d][1]
        booster = xgb.XGBRegressor(max_depth=best_d, n_estimators=n_trees, **XGB_PARAMS)
        booster.fit(xgb_matrix(fit, feat_cols, flag_cols), fit["y"])
        p_xgb = booster.predict(xgb_matrix(te, feat_cols, flag_cols))

        out = te[["ym", "lm", "ticker", "ret_next"]].copy()
        out["pred_ridge"] = p_ridge
        out["pred_xgb"] = p_xgb
        preds.append(out)

        hp.append({
            "year": Y, "n_train": len(tr), "n_val": len(va), "n_fit": len(fit), "n_test": len(te),
            "ridge_alpha": best_a, "ridge_val_ic": ridge_val[best_a],
            "xgb_depth": best_d, "xgb_trees": n_trees, "xgb_val_ic": xgb_val[best_d][0],
            **{f"ridge_val_ic_a{a}": v for a, v in ridge_val.items()},
            **{f"xgb_val_ic_d{d}": v[0] for d, v in xgb_val.items()},
            **{f"xgb_trees_d{d}": v[1] for d, v in xgb_val.items()},
        })
        test_ic_r = monthly_ic(out["lm"], p_ridge, out["ret_next"]).mean()
        test_ic_x = monthly_ic(out["lm"], p_xgb, out["ret_next"]).mean()
        log(f"{Y}: ridge alpha={best_a} (val IC {ridge_val[best_a]:.4f}) → 표본외 IC {test_ic_r:.4f} | "
            f"xgb depth={best_d} trees={n_trees} (val IC {xgb_val[best_d][0]:.4f}) → 표본외 IC {test_ic_x:.4f} "
            f"| {time.time() - t0:.0f}s")
        last_ridge, last_xgb, last_ridge_cols = ridge, booster, Xfit.columns

    pred = pd.concat(preds, ignore_index=True)
    g = pred.groupby("lm")
    pred["pred_ens"] = (g["pred_ridge"].rank(pct=True) + g["pred_xgb"].rank(pct=True)) / 2
    return pred, pd.DataFrame(hp), (last_ridge, last_ridge_cols), last_xgb


# ---------------------------------------------------------------- 요약
MODELS = {"ridge": "pred_ridge", "xgb": "pred_xgb", "ens": "pred_ens"}
PERIODS = [(2009, 2013), (2014, 2017), (2018, 2021)]


def summarize(pred):
    ics = pd.DataFrame({name: monthly_ic(pred["lm"], pred[col], pred["ret_next"]) for name, col in MODELS.items()})
    rows = []
    for name in MODELS:
        x = ics[name]
        mean, t = nw_mean_t(x)
        row = {"model": name, "ic_mean": mean, "ic_std": x.std(), "ic_ir": mean / x.std(), "ic_nw_t": t,
               "ic_hit": (x > 0).mean(), "n_months": x.notna().sum()}
        for a, b in PERIODS:
            sel = (x.index // 100 >= a) & (x.index // 100 <= b)
            row[f"ic_{a}_{b}"] = x[sel].mean()
        dec = decile_returns(pred, MODELS[name])
        ls = dec[9] - dec[0]
        ls_mean, ls_t = nw_mean_t(ls)
        row.update({"ls_mean": ls_mean, "ls_nw_t": ls_t, "d1_mean": dec[0].mean(), "d10_mean": dec[9].mean()})
        rows.append(row)
    summary = pd.DataFrame(rows)

    diffs = []
    for name in ["xgb", "ens"]:
        m, t = nw_mean_t(ics[name] - ics["ridge"])
        diffs.append({"compare": f"{name} - ridge", "ic_diff_mean": m, "ic_diff_nw_t": t})
    diffs = pd.DataFrame(diffs)

    deciles = pd.DataFrame({name: decile_returns(pred, col).mean() for name, col in MODELS.items()})
    deciles.index = [f"D{i + 1}" for i in deciles.index]
    return ics, summary, diffs, deciles


def pick_model(summary, diffs):
    best = summary.loc[summary["ic_mean"].idxmax(), "model"]
    if best == "ridge":
        return "ridge", "표본외 IC 평균 최고"
    t = diffs.loc[diffs["compare"] == f"{best} - ridge", "ic_diff_nw_t"].iloc[0]
    if t < 2:
        return "ridge", f"{best}가 IC 평균은 높지만 ridge 대비 차이 NW t={t:.2f} < 2 → 단순한 ridge"
    return best, f"표본외 IC 평균 최고, ridge 대비 차이 NW t={t:.2f}"


def main():
    np.random.seed(SEED)
    OUT.mkdir(exist_ok=True)
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 30)

    data, feat_cols, flag_cols = build_dataset()

    cov = data[feat_cols].notna().groupby(data["lm"] // 100).mean().T
    cov.to_csv(OUT / "feature_coverage_by_year.csv")
    log("feature 커버리지(라벨 연도별 비결측 비율, 일부 연도):")
    print(cov[[2001, 2005, 2009, 2013, 2017, 2021]].round(2).to_string(), flush=True)

    pred, hp, (ridge, ridge_cols), booster = run_walk_forward(data, feat_cols, flag_cols)
    ics, summary, diffs, deciles = summarize(pred)
    choice, reason = pick_model(summary, diffs)

    pred.to_csv(OUT / "predictions.csv", index=False)
    hp.to_csv(OUT / "hparams.csv", index=False)
    ics.to_csv(OUT / "ic_monthly.csv", index_label="lm")
    summary.to_csv(OUT / "summary.csv", index=False)
    diffs.to_csv(OUT / "ic_diff.csv", index=False)
    deciles.to_csv(OUT / "decile_returns.csv", index_label="decile")
    coef = pd.Series(ridge.coef_, index=ridge_cols).sort_values(key=np.abs, ascending=False)
    coef.to_csv(OUT / "ridge_coef.csv", header=["coef"], index_label="feature")
    imp = pd.Series(booster.get_booster().get_score(importance_type="gain")).sort_values(ascending=False)
    imp.to_csv(OUT / "xgb_importance.csv", header=["gain"], index_label="feature")

    log("===== 표본외 결과 (라벨 2009-01 ~ 2021-12) =====")
    print(summary.round(4).to_string(index=False), flush=True)
    print("\n모델 간 월별 IC 차이:", flush=True)
    print(diffs.round(4).to_string(index=False), flush=True)
    print("\n10분위 평균 월수익률 (D1=예측 최하위, D10=최상위):", flush=True)
    print(deciles.round(4).to_string(), flush=True)
    print("\nRidge 계수 상위 15 (2021 학습):", flush=True)
    print(coef.head(15).round(4).to_string(), flush=True)
    print("\nXGBoost gain 상위 15 (2021 학습):", flush=True)
    print(imp.head(15).round(2).to_string(), flush=True)
    log(f"기본 모델 선택: {choice} ({reason})")
    log(f"출력: {OUT}")


if __name__ == "__main__":
    main()
