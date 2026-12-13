"""052 부채 feature 추가 효과 (임시 점검 실험): 기준 44개 vs 기준 + 부채 feature 3개.

설계는 같은 폴더 README.md 참고. 데이터 로드·feature·walk-forward는 043(`rally-conditioning.py`)을 복사해
결측 플래그와 Ridge를 뺀 형태로 고쳤다(실험 폴더끼리 import 하지 않음). 2022-01 이후 데이터는 읽지 않는다.

  A base : 043 D와 같은 44개 (종목 39 + is_jan + 시장 상태 4)
  B debt : A + 부채 feature 3개 (lev_assets, lev_chg4, neg_equity) = 47개
부채는 공시일(`usable_from_ym`) 월부터만 쓴다(분기말 기준으로 붙이면 미래 정보 누출).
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
DEBT_FILE = RAW / "debt_raw.csv"
DISC_FILE = RAW / "debt_disclosure" / "debt_disclosure_dates.csv"

EXCLUDE = {"004730", "217590"}
LAST_FILE_YM = 202112
FIRST_T, LAST_T = 200101, 202111
EVAL_YEARS = range(2009, 2022)
DEBT_STALE_LIMIT = 12  # 마지막 공시 이후 최대 12개월까지만 값을 이어 쓴다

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
    random_state=41,
    n_jobs=-1,
)
NW_LAG = 4
REGIME_Q = 0.2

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
DEBT_COLS = ["lev_assets", "lev_chg4", "neg_equity"]

REF_A_XGB = 0.12233  # 043 D (feature 44개) XGBoost IC (재현 비교용)
JUDGE_T_MIN = 2.0


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------- 데이터 로드 (043과 동일)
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


def load_debt_panels(months, tickers):
    """부채 feature 월 패널 3개. 값은 usable_from_ym(공시 반영 가능 월)부터만 나타난다."""
    d = pd.read_csv(DEBT_FILE, encoding="utf-8-sig", dtype={"종목코드": str})
    disc = pd.read_csv(DISC_FILE, encoding="utf-8-sig", dtype={"종목코드": str},
                       usecols=["종목코드", "결산기", "usable_from_ym"])
    assert len(d) == len(disc) and (d["종목코드"].to_numpy() == disc["종목코드"].to_numpy()).all() \
        and (d["결산기"].to_numpy() == disc["결산기"].to_numpy()).all(), "부채·공시일 행 순서 불일치"
    d["usable"] = disc["usable_from_ym"].to_numpy()
    d = d[~d["종목코드"].isin(EXCLUDE)].copy()
    d["lev_assets"] = d["부채총계"] / d["부채및자본총계"].where(d["부채및자본총계"] > 0)
    d["neg_equity"] = (d["자본총계"] <= 0).astype(float).where(d["자본총계"].notna())
    d = d.sort_values(["종목코드", "회계연도", "분기"])
    d["lev_chg4"] = d["lev_assets"] - d.groupby("종목코드")["lev_assets"].shift(4)  # 같은 분기 전년 대비
    v = d[d["usable"].notna() & d["lev_assets"].notna()].copy()
    v["usable"] = v["usable"].astype(int)
    v = v[v["usable"] <= LAST_FILE_YM]
    v = v.sort_values(["종목코드", "usable", "회계연도", "분기"]).drop_duplicates(["종목코드", "usable"], keep="last")
    log(f"부채 행(공시 반영 가능, 2021 이하) {len(v):,}, 공시 지연 중앙값 확인용 최초 usable {v['usable'].min()}")
    out = {}
    for c in DEBT_COLS:
        w = v.pivot(index="usable", columns="종목코드", values=c).reindex(index=months, columns=tickers)
        out[c] = w.ffill(limit=DEBT_STALE_LIMIT).astype(float)
    return out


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
    for k, net in flows.items():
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
    n_base = len(f)

    debt = load_debt_panels(months, tickers)
    f.update(debt)  # 신규 3개는 맨 뒤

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
    mkt[JAN_COL] = (months.to_numpy() % 100 == 12).astype(float)

    label = ret.shift(-1)
    m_arr = months.to_numpy()
    in_range = (m_arr >= FIRST_T) & (m_arr <= LAST_T)
    mask = mcap_pos.notna().to_numpy() & in_range[:, None]
    ii, jj = np.nonzero(mask)
    long = pd.DataFrame({"ym": m_arr[ii], "ticker": tickers.to_numpy()[jj]})
    for k, w in f.items():
        long[k] = w.to_numpy()[ii, jj]
    long["ret_next"] = label.to_numpy()[ii, jj]
    keys = list(f.keys())
    return long, keys[:n_base], keys[n_base:], mkt


def to_rank(df, cols, by):
    g = df.groupby(by)[cols]
    rk = g.rank(method="average")
    n = g.transform("count")
    return (rk - 0.5) / n - 0.5


def build_dataset():
    long, base_feats, debt_feats, mkt = build_features()
    log(f"유니버스 행 {len(long):,} (t월 시가총액 있음)")
    ranked = to_rank(long, base_feats + debt_feats, long["ym"])
    data = pd.concat([long[["ym", "ticker", "ret_next"]], ranked], axis=1)
    data = data[data["ret_next"].notna()].reset_index(drop=True)
    data["y"] = to_rank(data, ["ret_next"], data["ym"])["ret_next"]
    ym = data["ym"]
    data["lm"] = np.where(ym % 100 == 12, (ym // 100 + 1) * 100 + 1, ym + 1)
    for c in [JAN_COL] + MKT_COLS:
        data[c] = data["ym"].map(mkt[c])
    assert data[[JAN_COL] + MKT_COLS].notna().all().all(), "시장 상태 feature 결측"
    ev = data[data["lm"] >= 200901]
    log(f"표본 행 {len(data):,}, 월 {data['ym'].nunique()}개, 기본 종목 feature {len(base_feats)}, 부채 {len(debt_feats)}")
    log("부채 feature 결측률(평가 구간): " + ", ".join(f"{c} {ev[c].isna().mean():.3f}" for c in debt_feats))
    return data, base_feats, debt_feats


# ---------------------------------------------------------------- 평가 함수 (043과 동일)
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


# ---------------------------------------------------------------- 모델 (XGBoost만, 결측은 NaN 그대로)
def run_walk_forward(data, cols, tag):
    preds, hp = [], []
    booster = None
    for Y in EVAL_YEARS:
        lm = data["lm"]
        tr = data[lm <= (Y - 3) * 100 + 12]
        va = data[(lm >= (Y - 2) * 100 + 1) & (lm <= (Y - 1) * 100 + 12)]
        fit = data[lm <= (Y - 1) * 100 + 12]
        te = data[(lm >= Y * 100 + 1) & (lm <= Y * 100 + 12)]
        out = te[["ym", "lm", "ticker", "ret_next"]].copy()
        val = {}
        for d in XGB_DEPTHS:
            m = xgb.XGBRegressor(max_depth=d, n_estimators=XGB_MAX_TREES, early_stopping_rounds=XGB_EARLY_STOP,
                                 eval_metric="rmse", **XGB_PARAMS)
            m.fit(tr[cols], tr["y"], eval_set=[(va[cols], va["y"])], verbose=False)
            val[d] = (monthly_ic(va["lm"], m.predict(va[cols]), va["ret_next"]).mean(), m.best_iteration + 1)
        best_d = max(val, key=lambda k: val[k][0])
        n_trees = val[best_d][1]
        booster = xgb.XGBRegressor(max_depth=best_d, n_estimators=n_trees, **XGB_PARAMS)
        booster.fit(fit[cols], fit["y"])
        out["pred_xgb"] = booster.predict(te[cols])
        hp.append({"variant": tag, "year": Y, "xgb_depth": best_d, "xgb_trees": n_trees, "xgb_val_ic": val[best_d][0]})
        preds.append(out)
        log(f"[{tag}] {Y}: d={best_d} trees={n_trees} IC {monthly_ic(out['lm'], out['pred_xgb'], out['ret_next']).mean():.4f}")
    return pd.concat(preds, ignore_index=True), pd.DataFrame(hp), booster


# ---------------------------------------------------------------- 메인
def main():
    OUT.mkdir(exist_ok=True)
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 30)

    data, base_feats, debt_feats = build_dataset()
    base_cols = base_feats + [JAN_COL] + MKT_COLS
    variants = {"A_base": base_cols, "B_debt": base_cols + debt_feats}
    assert [len(v) for v in variants.values()] == [44, 47]
    log("입력 개수: " + ", ".join(f"{k} {len(v)}" for k, v in variants.items()))

    preds, hps, boosters = {}, [], {}
    for tag, cols in variants.items():
        t0 = time.time()
        preds[tag], hp, boosters[tag] = run_walk_forward(data, cols, tag)
        hps.append(hp)
        log(f"[{tag}] 완료 {time.time() - t0:.0f}s")
    pd.concat(hps, ignore_index=True).to_csv(OUT / "hparams.csv", index=False)

    series = {"A_xgb": "A_base", "B_xgb": "B_debt"}
    ic_df = pd.DataFrame({k: monthly_ic(preds[v]["lm"], preds[v]["pred_xgb"], preds[v]["ret_next"]) for k, v in series.items()})
    realized = preds["A_base"].groupby("lm")["ret_next"].mean().reindex(ic_df.index)
    ic_df["realized_mkt"] = realized
    ic_df.to_csv(OUT / "ic_monthly.csv", index_label="lm")

    hi, lo = realized.quantile(1 - REGIME_Q), realized.quantile(REGIME_Q)
    is_jan = ic_df.index % 100 == 1
    rally_key = f"급등달(상위 {int(REGIME_Q * 100)}%)"
    regimes = {
        "전체": np.ones(len(ic_df), dtype=bool),
        "상승달": (realized > 0).to_numpy(),
        "하락달": (realized <= 0).to_numpy(),
        rally_key: (realized >= hi).to_numpy(),
        "1월": is_jan,
        "1월 외": ~is_jan,
    }

    rows = []
    for k, v in series.items():
        ls_m, ls_t = decile_ls(preds[v], "pred_xgb")
        rows.append({"series": k, **ic_stats(ic_df[k]), "ls_mean": ls_m, "ls_nw_t": ls_t})
    summary = pd.DataFrame(rows)
    summary.to_csv(OUT / "summary.csv", index=False)

    reg_rows = []
    for g, sel in regimes.items():
        row = {"regime": g, "n_months": int(sel.sum())}
        for k in series:
            row[k] = ic_df.loc[sel, k].mean()
        reg_rows.append(row)
    regime_df = pd.DataFrame(reg_rows)
    regime_df.to_csv(OUT / "ic_by_regime.csv", index=False)

    d = ic_df["B_xgb"] - ic_df["A_xgb"]
    m_all, t_all = nw_mean_t(d)
    m_r, t_r = nw_mean_t(d[regimes[rally_key]])
    yr = d.groupby(d.index // 100).mean()
    judg = pd.DataFrame([{"series": "B_xgb", "diff_all": m_all, "t_all": t_all, "diff_rally": m_r, "t_rally": t_r,
                          "years_better": int((yr > 0).sum()), "n_years": len(yr),
                          "result": "채택 후보" if (m_all > 0 and t_all >= JUDGE_T_MIN) else "미채택"}])
    judg.to_csv(OUT / "judgments.csv", index=False)

    gain = boosters["B_debt"].get_booster().get_score(importance_type="gain")
    ranks = pd.Series(gain).rank(ascending=False)
    imp = pd.DataFrame([{"feature": c, "gain": gain.get(c, 0.0), "rank": ranks.get(c, np.nan), "n_used": len(gain)}
                        for c in debt_feats])
    imp.to_csv(OUT / "new_feature_importance.csv", index=False)

    log("===== 표본외 결과 (라벨 2009-01 ~ 2021-12) =====")
    print(summary.round(4).to_string(index=False), flush=True)
    print("\n국면별 IC 평균:", flush=True)
    print(regime_df.round(4).to_string(index=False), flush=True)
    print("\nB − A 차이:", flush=True)
    print(judg.round(4).to_string(index=False), flush=True)
    print("\n연도별 B − A:", flush=True)
    print(yr.round(4).to_string(), flush=True)
    print("\n부채 feature 중요도 (2021 학습 모델, gain 순위):", flush=True)
    print(imp.round(3).to_string(index=False), flush=True)
    a_ic = ic_df["A_xgb"].mean()
    log(f"A 재현(043 D {REF_A_XGB}): {'일치' if abs(a_ic - REF_A_XGB) < 5e-4 else '불일치'} ({a_ic:.4f})")
    log(f"판정(전체 차이 > 0, NW t ≥ {JUDGE_T_MIN}): {judg.loc[0, 'result']} (diff {m_all:+.4f}, t {t_all:.2f})")
    log(f"출력: {OUT}")


if __name__ == "__main__":
    main()
