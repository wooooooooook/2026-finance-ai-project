"""049 투자자별 수급 변화(가속) feature: 최근 1개월 순매수가 과거 3·6개월 평균보다 늘었는가.

설계는 같은 폴더 README.md 참고. 데이터 로드·feature는 043(`rally-conditioning.py`)을 048에서 거쳐 복사했다(실험 폴더끼리
import 하지 않음). 2022-01 이후 데이터는 읽지 않는다. 모델 설정은 최종 설정으로 고정한다(깊이 5, 학습률 0.05, 확장 창,
트리 수만 매년 검증 조기 종료).

시리즈(같은 평가 연도 2009~2021):
  A base : 043 D와 같은 79개 (047 exp와 같은 설정이므로 IC 0.1242 재현)
  B acc3 : A + 12개 유형 `facc_<k>_3` = flow_1(t) - mean(flow_1(t-3..t-1))        = 91개
  C acc6 : A + 12개 유형 `facc_<k>_6` = flow_1(t) - mean(flow_1(t-6..t-1), 4개월 이상) = 91개
  (flow_1 = 순매수거래대금 / 시가총액. 새 feature는 매월 순위로 바꾸고, 결측은 NaN 그대로 두며 `_na` 플래그는 만들지 않는다)
"""

from pathlib import Path
import time

import numpy as np
import pandas as pd
import xgboost as xgb

# ---------------------------------------------------------------- 설정
EXP_DIR = Path(__file__).resolve().parent
ROOT = EXP_DIR.parents[2]
RAW = ROOT / "raw"
OUT = EXP_DIR / "outputs"

EXCLUDE = {"004730", "217590"}
LAST_FILE_YM = 202112
FIRST_T, LAST_T = 200101, 202111
EVAL_YEARS = range(2009, 2022)

MAX_TREES = 3000
EARLY_STOP = 100
BASE_PARAMS = dict(objective="reg:squarederror", tree_method="hist", random_state=41, n_jobs=-1)  # 041~047과 같은 시드
FIRST_LM = 200102                 # 첫 라벨 월 (확장 창 시작)
MODEL_PARAMS = dict(learning_rate=0.05, max_depth=5, subsample=0.8, colsample_bytree=0.8, min_child_weight=100)  # 최종 설정
HALF1, HALF2 = range(2009, 2016), range(2016, 2022)  # 판정 3(두 구간 부호 확인)용
NW_LAG = 4
REGIME_Q = 0.2  # 급등/급락 = 평가 기간 실현 시장수익률 상·하위 20%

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
JAN_COL = "is_jan"
MKT_COLS = ["mkt_ret_1", "mkt_ret_3", "mkt_ret_12", "mkt_disp"]

REF_047_EXP = 0.1242  # 047 README: exp(깊이 5·학습률 0.05 고정, 확장 창) 표본외 IC 평균 (재현 비교용)


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------- 데이터 로드 (042와 동일)
def load_returns(var):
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
    log("returns 로드")
    ret = load_returns("adjusted_monthly_return")
    mcap = load_returns("raw_month_end_market_cap").reindex_like(ret)
    price = load_returns("raw_month_end_price").reindex_like(ret)
    months, tickers = ret.index, ret.columns
    assert list(months) == sorted(months) and len(months) == 264, "월 인덱스가 2000-01~2021-12 연속이 아님"

    tf = RAW / "trading_flow"
    log("trading_flow 로드")
    pc = load_month_folder(tf / "price_change", ["거래대금"], months, tickers)
    fhd = load_month_folder(tf / "foreign_holding", ["상장주식수", "보유수량"], months, tickers)
    flows = {k: load_month_folder(tf / v, ["순매수거래대금"], months, tickers)["순매수거래대금"] for k, v in FLOW_TYPES.items()}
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
    fh = fhd["보유수량"] / fhd["상장주식수"].where(fhd["상장주식수"] > 0)
    if "016880" in fh.columns and 200705 in fh.index:
        fh.loc[200705, "016880"] = np.nan
    f["fh_ratio"] = fh
    f["fh_d1"] = fh - fh.shift(1)
    f["fh_d3"] = fh - fh.shift(3)
    g = {}  # 신규: 수급 변화(가속). 기존 79개 입력과 분리해 둔다
    for k, net in flows.items():
        ratio = net / mcap_pos
        f[f"flow_{k}_1"] = ratio
        f[f"flow_{k}_3"] = net.rolling(3, min_periods=3).sum() / mcap_pos
        g[f"facc_{k}_3"] = ratio - ratio.shift(1).rolling(3, min_periods=3).mean()
        g[f"facc_{k}_6"] = ratio - ratio.shift(1).rolling(6, min_periods=4).mean()
    per = null_all_zero_months(fd["PER"], "PER")
    pbr = null_all_zero_months(fd["PBR"], "PBR")
    eps = null_all_zero_months(fd["EPS"], "EPS")
    div = null_all_zero_months(fd["DIV"], "DIV")
    f["bm"] = 1.0 / pbr.where(pbr > 0)
    f["ep"] = 1.0 / per.where(per > 0)
    f["eps_pos"] = (eps > 0).astype(float).where(eps.notna())
    f["div_yield"] = div

    for d in (f, g):
        for k, w in d.items():
            assert w.index.equals(months) and w.columns.equals(tickers), k
            d[k] = w.replace([np.inf, -np.inf], np.nan)

    # 043 신규: 시장 상태 (t월 말에 알 수 있는 값, 유니버스 = t월 시가총액 있는 종목)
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

    label = ret.shift(-1)
    m_arr = months.to_numpy()
    in_range = (m_arr >= FIRST_T) & (m_arr <= LAST_T)
    mask = mcap_pos.notna().to_numpy() & in_range[:, None]
    ii, jj = np.nonzero(mask)
    long = pd.DataFrame({"ym": m_arr[ii], "ticker": tickers.to_numpy()[jj]})
    for k, w in {**f, **g}.items():
        long[k] = w.to_numpy()[ii, jj]
    long["ret_next"] = label.to_numpy()[ii, jj]
    return long, list(f.keys()), list(g.keys()), mkt


def to_rank(df, cols, by):
    g = df.groupby(by)[cols]
    rk = g.rank(method="average")
    n = g.transform("count")
    return (rk - 0.5) / n - 0.5


def build_dataset():
    long, feat_cols, new_cols, mkt = build_features()
    log(f"유니버스 행 {len(long):,} (t월 시가총액 있음)")
    na_flag_src = [c for c in feat_cols if c not in ("rev_1", "log_mcap", "log_price", "turnover_1")]
    flags = long[na_flag_src].isna().astype(float).add_suffix("_na")
    ranked = to_rank(long, feat_cols + new_cols, long["ym"])
    data = pd.concat([long[["ym", "ticker", "ret_next"]], ranked, flags], axis=1)
    data = data[data["ret_next"].notna()].reset_index(drop=True)
    data["y"] = to_rank(data, ["ret_next"], data["ym"])["ret_next"]
    ym = data["ym"]
    data["lm"] = np.where(ym % 100 == 12, (ym // 100 + 1) * 100 + 1, ym + 1)
    for c in [JAN_COL] + MKT_COLS:
        data[c] = data["ym"].map(mkt[c])
    assert data[[JAN_COL] + MKT_COLS].notna().all().all(), "시장 상태 feature 결측"
    flag_cols = list(flags.columns)
    log(f"표본 행 {len(data):,}, 월 {data['ym'].nunique()}개, 종목 feature {len(feat_cols)} + 플래그 {len(flag_cols)} + 신규 {len(new_cols)}")
    return data, feat_cols, flag_cols, new_cols, mkt


# ---------------------------------------------------------------- 평가 함수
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


def ic_stats(x):
    m, t = nw_mean_t(x)
    return {"ic_mean": m, "ic_std": x.std(), "ic_ir": m / x.std(), "ic_nw_t": t,
            "ic_hit": (x > 0).mean(), "n_months": int(x.notna().sum())}


def decile_ls(pred, col):
    d = pred[["lm", col, "ret_next"]].copy()
    d["dec"] = d.groupby("lm")[col].transform(lambda s: pd.qcut(s.rank(method="first"), 10, labels=False))
    m = d.groupby(["lm", "dec"])["ret_next"].mean().unstack()
    return nw_mean_t(m[9] - m[0])




# ---------------------------------------------------------------- walk-forward (최종 설정 고정)
def run_walk(data, cols, tag):
    """연도 Y마다: 학습(~(Y-3)-12) → 검증(Y-2~Y-1) 조기 종료로 트리 수 → 최종 학습(~(Y-1)-12) → Y년 예측."""
    preds, rows, last = [], [], None
    for Y in EVAL_YEARS:
        lm = data["lm"]
        tr = data[(lm >= FIRST_LM) & (lm <= (Y - 3) * 100 + 12)]
        va = data[(lm >= (Y - 2) * 100 + 1) & (lm <= (Y - 1) * 100 + 12)]
        fit = data[(lm >= FIRST_LM) & (lm <= (Y - 1) * 100 + 12)]
        te = data[(lm >= Y * 100 + 1) & (lm <= Y * 100 + 12)]
        m = xgb.XGBRegressor(**BASE_PARAMS, **MODEL_PARAMS, n_estimators=MAX_TREES,
                             early_stopping_rounds=EARLY_STOP, eval_metric="rmse")
        m.fit(tr[cols], tr["y"], eval_set=[(va[cols], va["y"])], verbose=False)
        n_trees = m.best_iteration + 1
        val_ic = monthly_ic(va["lm"], m.predict(va[cols]), va["ret_next"]).mean()
        m2 = xgb.XGBRegressor(**BASE_PARAMS, **MODEL_PARAMS, n_estimators=n_trees)
        m2.fit(fit[cols], fit["y"])
        out = te[["ym", "lm", "ticker", "ret_next"]].copy()
        out["pred"] = m2.predict(te[cols])
        ic = monthly_ic(out["lm"], out["pred"], out["ret_next"]).mean()
        preds.append(out)
        rows.append({"series": tag, "year": Y, "trees": n_trees, "val_ic": val_ic, "oos_ic": ic})
        log(f"[{tag}] {Y}: 트리 {n_trees} 검증 {val_ic:.4f} → IC {ic:.4f}")
        last = m2
    return pd.concat(preds, ignore_index=True), pd.DataFrame(rows), last


# ---------------------------------------------------------------- 진단: 단독 IC
def univariate_table(data, types):
    ev = data[(data["lm"] >= 200901) & (data["lm"] <= 202112)]
    rows = []
    for k in types:
        for kind, col in [("flow_1(기존)", f"flow_{k}_1"), ("facc_3", f"facc_{k}_3"), ("facc_6", f"facc_{k}_6")]:
            s = monthly_ic(ev["lm"], ev[col], ev["ret_next"])
            m, t = nw_mean_t(s)
            rows.append({"type": k, "feature": kind, "ic_mean": m, "nw_t": t, "n_months": len(s)})
    return pd.DataFrame(rows)


def period_mask(index, years):
    y = index // 100
    return (y >= years.start) & (y < years.stop)


# ---------------------------------------------------------------- 메인
def main():
    OUT.mkdir(exist_ok=True)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)

    data, feat_cols, flag_cols, new_cols, mkt = build_dataset()
    base_cols = feat_cols + flag_cols + [JAN_COL] + MKT_COLS
    assert len(base_cols) == 79, len(base_cols)
    types = list(FLOW_TYPES)
    acc3 = [f"facc_{k}_3" for k in types]
    acc6 = [f"facc_{k}_6" for k in types]
    assert sorted(acc3 + acc6) == sorted(new_cols)
    series_cols = {"A": base_cols, "B": base_cols + acc3, "C": base_cols + acc6}
    log("신규 feature 평가 구간 결측률(순위 변환 전 기준 NaN 비율):")
    ev = data[(data["lm"] >= 200901) & (data["lm"] <= 202112)]
    print(ev[acc3 + acc6].isna().mean().round(3).to_string(), flush=True)

    uni = univariate_table(data, types)
    uni.to_csv(OUT / "univariate_ic.csv", index=False)

    preds, hps, models = {}, [], {}
    for tag, cols in series_cols.items():
        t0 = time.time()
        preds[tag], hp, models[tag] = run_walk(data, cols, tag)
        hps.append(hp)
        log(f"[{tag}] 완료 {time.time() - t0:.0f}s, 입력 {len(cols)}개")
    pd.concat(hps, ignore_index=True).to_csv(OUT / "hparams.csv", index=False)

    # ---- 월별 IC, 요약
    ic_df = pd.DataFrame({k: monthly_ic(p["lm"], p["pred"], p["ret_next"]) for k, p in preds.items()})
    realized = preds["A"].groupby("lm")["ret_next"].mean().reindex(ic_df.index)
    ic_df["realized_mkt"] = realized
    ic_df.to_csv(OUT / "ic_monthly.csv", index_label="lm")
    names = list(series_cols)
    rows = []
    for k in names:
        row = {"series": k, "n_features": len(series_cols[k]), **ic_stats(ic_df[k])}
        row["ls_mean"], row["ls_nw_t"] = decile_ls(preds[k].rename(columns={"pred": "p"}), "p")
        rows.append(row)
    summary = pd.DataFrame(rows)
    summary.to_csv(OUT / "summary.csv", index=False)
    yr = ic_df.groupby(ic_df.index // 100)[names].mean()
    yr.to_csv(OUT / "ic_by_year.csv", index_label="year")

    # ---- 국면별 IC
    hi, lo = realized.quantile(1 - REGIME_Q), realized.quantile(REGIME_Q)
    is_jan = pd.Series(ic_df.index % 100 == 1, index=ic_df.index)
    regimes = {"상승달": realized > 0, "하락달": realized <= 0, "급등달": realized >= hi, "급락달": realized <= lo,
               "1월": is_jan, "1월 외": ~is_jan}
    reg = pd.DataFrame([{"regime": g, "n": int(sel.sum()), **{k: ic_df.loc[sel.to_numpy(), k].mean() for k in names}}
                        for g, sel in regimes.items()])
    reg.to_csv(OUT / "ic_by_regime.csv", index=False)

    # ---- 판정 (README 규칙): B, C 각각 A 대비
    judg = []
    for b in ["B", "C"]:
        d = ic_df[b] - ic_df["A"]
        m, t = nw_mean_t(d)
        m1 = d[period_mask(d.index, HALF1)].mean()
        m2 = d[period_mask(d.index, HALF2)].mean()
        rally = d[(realized >= hi).to_numpy()].mean()
        c1, c2, c3 = (m > 0 and t >= 2.0), rally > -0.02, (m1 > 0 and m2 > 0)
        judg.append({"series": b, "diff_mean": m, "diff_nw_t": t, "diff_2009_15": m1, "diff_2016_21": m2,
                     "diff_rally": rally, "years_better": f"{int((yr[b] > yr['A']).sum())}/{len(yr)}",
                     "c1_overall": c1, "c2_rally": c2, "c3_both_halves": c3, "pass": bool(c1 and c2 and c3)})
    judg = pd.DataFrame(judg)
    passed = judg[judg["pass"]]
    if passed.empty:
        final = "A (미채택)"
    else:
        best = passed.set_index("series")["diff_mean"]
        final = "B" if (best.get("B", -9) >= best.max() - 0.002 and "B" in best.index) else best.idxmax()
    judg["final"] = final
    judg.to_csv(OUT / "judgments.csv", index=False)

    # ---- 신규 feature 중요도 (마지막 학습 모델, gain)
    imp = []
    for b in ["B", "C"]:
        sc = models[b].get_booster().get_score(importance_type="gain")
        tot = sum(sc.values())
        for c in [c for c in series_cols[b] if c in new_cols]:
            imp.append({"series": b, "feature": c, "gain": sc.get(c, 0.0), "gain_share": sc.get(c, 0.0) / tot})
    imp = pd.DataFrame(imp).sort_values(["series", "gain"], ascending=[True, False])
    imp.to_csv(OUT / "new_feature_importance.csv", index=False)

    # ---- 출력
    log("===== 표본외 결과 (라벨 2009-01 ~ 2021-12) =====")
    print(summary.round(4).to_string(index=False), flush=True)
    print("\n연도별 IC 평균:", flush=True)
    print(yr.round(4).to_string(), flush=True)
    print("\n국면별 IC:", flush=True)
    print(reg.round(4).to_string(index=False), flush=True)
    print("\n판정 (B, C vs A):", flush=True)
    print(judg.round(4).to_string(index=False), flush=True)
    print("\n단독 IC (평가 구간, 다음 달 수익률과의 Spearman):", flush=True)
    print(uni.pivot(index="type", columns="feature", values="ic_mean").round(4).to_string(), flush=True)
    print(uni.pivot(index="type", columns="feature", values="nw_t").round(2).to_string(), flush=True)
    print("\n신규 feature 중요도 상위 (마지막 학습 모델):", flush=True)
    print(imp.groupby("series").head(6).round(4).to_string(index=False), flush=True)
    a = ic_df["A"].mean()
    repro = "일치" if abs(a - REF_047_EXP) < 5e-4 else f"불일치({a:.4f} vs 047 exp {REF_047_EXP})"
    log(f"A 재현(047 exp {REF_047_EXP}): {repro} ({a:.4f})")
    log(f"최종 판정: {final}")


if __name__ == "__main__":
    main()
