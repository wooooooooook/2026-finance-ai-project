"""043 급등장·1월 신호 반전 대응: 시장 상태·1월 feature를 XGBoost에 추가.

설계는 같은 폴더 README.md 참고. 데이터 로드·feature·walk-forward는 042(`issuance-checks.py`)를 복사해
수정했다(실험 폴더끼리 import 하지 않음). 2022-01 이후 데이터는 읽지 않는다.

실행 변형(같은 walk-forward):
  A base     : 042 nomacro와 같은 74개           → XGBoost + Ridge(참고)
  B jan      : A + is_jan                        → XGBoost
  C mkt      : A + 시장 상태 4개                  → XGBoost
  D jan_mkt  : A + is_jan + 시장 상태 4개         → XGBoost
  E riskneutral (진단): A XGBoost 예측을 매월 vol_12·log_mcap·turnover_1에 회귀한 잔차
평가: 전체 지표 + 실현 시장수익률 기준 국면별 IC(상승/하락, 급등/급락/그 외, 1월/1월 외).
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

EXCLUDE = {"004730", "217590"}
LAST_FILE_YM = 202112
FIRST_T, LAST_T = 200101, 202111
EVAL_YEARS = range(2009, 2022)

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
    random_state=41,  # 041·042와 같은 시드
    n_jobs=-1,
)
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
NEUTRAL_COLS = ["vol_12", "log_mcap", "turnover_1"]  # E 진단에서 빼는 노출

REF_042_NOMACRO_XGB = 0.1073  # 042 README: nomacro XGBoost 표본외 IC 평균 (재현 비교용)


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

    for k, w in f.items():
        assert w.index.equals(months) and w.columns.equals(tickers), k
        f[k] = w.replace([np.inf, -np.inf], np.nan)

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
    for k, w in f.items():
        long[k] = w.to_numpy()[ii, jj]
    long["ret_next"] = label.to_numpy()[ii, jj]
    return long, list(f.keys()), mkt


def to_rank(df, cols, by):
    g = df.groupby(by)[cols]
    rk = g.rank(method="average")
    n = g.transform("count")
    return (rk - 0.5) / n - 0.5


def build_dataset():
    long, feat_cols, mkt = build_features()
    log(f"유니버스 행 {len(long):,} (t월 시가총액 있음)")
    na_flag_src = [c for c in feat_cols if c not in ("rev_1", "log_mcap", "log_price", "turnover_1")]
    flags = long[na_flag_src].isna().astype(float).add_suffix("_na")
    ranked = to_rank(long, feat_cols, long["ym"])
    data = pd.concat([long[["ym", "ticker", "ret_next"]], ranked, flags], axis=1)
    data = data[data["ret_next"].notna()].reset_index(drop=True)
    data["y"] = to_rank(data, ["ret_next"], data["ym"])["ret_next"]
    ym = data["ym"]
    data["lm"] = np.where(ym % 100 == 12, (ym // 100 + 1) * 100 + 1, ym + 1)
    for c in [JAN_COL] + MKT_COLS:
        data[c] = data["ym"].map(mkt[c])
    assert data[[JAN_COL] + MKT_COLS].notna().all().all(), "시장 상태 feature 결측"
    flag_cols = list(flags.columns)
    log(f"표본 행 {len(data):,}, 월 {data['ym'].nunique()}개, 종목 feature {len(feat_cols)} + 플래그 {len(flag_cols)}")
    return data, feat_cols, flag_cols, mkt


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


# ---------------------------------------------------------------- 모델
def run_walk_forward(data, cols, models, tag, ridge_feat=None, ridge_flags=None):
    """cols: XGBoost 입력 컬럼. Ridge는 ridge_feat(NaN→0) + ridge_flags로 학습."""
    preds, hp = [], []
    booster = None
    for Y in EVAL_YEARS:
        lm = data["lm"]
        tr = data[lm <= (Y - 3) * 100 + 12]
        va = data[(lm >= (Y - 2) * 100 + 1) & (lm <= (Y - 1) * 100 + 12)]
        fit = data[lm <= (Y - 1) * 100 + 12]
        te = data[(lm >= Y * 100 + 1) & (lm <= Y * 100 + 12)]
        out = te[["ym", "lm", "ticker", "ret_next"] + NEUTRAL_COLS].copy()
        row = {"variant": tag, "year": Y}
        msg = [f"[{tag}] {Y}:"]

        if "ridge" in models:
            def rx(df):
                return pd.concat([df[ridge_feat].fillna(0.0), df[ridge_flags]], axis=1)
            val = {a: monthly_ic(va["lm"], Ridge(alpha=a).fit(rx(tr), tr["y"]).predict(rx(va)), va["ret_next"]).mean()
                   for a in RIDGE_ALPHAS}
            best_a = max(val, key=val.get)
            ridge = Ridge(alpha=best_a).fit(rx(fit), fit["y"])
            out["pred_ridge"] = ridge.predict(rx(te))
            row.update({"ridge_alpha": best_a, "ridge_val_ic": val[best_a]})
            msg.append(f"ridge a={best_a} IC {monthly_ic(out['lm'], out['pred_ridge'], out['ret_next']).mean():.4f}")

        if "xgb" in models:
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
            row.update({"xgb_depth": best_d, "xgb_trees": n_trees, "xgb_val_ic": val[best_d][0]})
            msg.append(f"xgb d={best_d} trees={n_trees} IC {monthly_ic(out['lm'], out['pred_xgb'], out['ret_next']).mean():.4f}")

        preds.append(out)
        hp.append(row)
        log(" | ".join(msg))
    return pd.concat(preds, ignore_index=True), pd.DataFrame(hp), booster


def risk_neutralize(pred, col):
    """매월 예측값을 [1, vol_12, log_mcap, turnover_1](순위, NaN→0)에 OLS 회귀한 잔차."""
    out = pd.Series(np.nan, index=pred.index)
    for _, s in pred.groupby("lm"):
        X = np.column_stack([np.ones(len(s)), s[NEUTRAL_COLS].fillna(0.0).to_numpy()])
        y = s[col].to_numpy()
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        out.loc[s.index] = y - X @ beta
    return out


# ---------------------------------------------------------------- 메인
def main():
    OUT.mkdir(exist_ok=True)
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 30)

    data, feat_cols, flag_cols, mkt = build_dataset()
    base_cols = feat_cols + flag_cols
    mkt.to_csv(OUT / "market_state_monthly.csv", index_label="ym")

    variants = {
        "A_base": (base_cols, ("xgb", "ridge")),
        "B_jan": (base_cols + [JAN_COL], ("xgb",)),
        "C_mkt": (base_cols + MKT_COLS, ("xgb",)),
        "D_jan_mkt": (base_cols + [JAN_COL] + MKT_COLS, ("xgb",)),
    }
    log(f"입력 개수: " + ", ".join(f"{k} {len(v[0])}" for k, v in variants.items()))

    preds, hps, boosters = {}, [], {}
    for tag, (cols, models) in variants.items():
        t0 = time.time()
        preds[tag], hp, boosters[tag] = run_walk_forward(data, cols, models, tag, feat_cols, flag_cols)
        hps.append(hp)
        log(f"[{tag}] 완료 {time.time() - t0:.0f}s")
    pd.concat(hps, ignore_index=True).to_csv(OUT / "hparams.csv", index=False)

    # E: A XGBoost 예측의 위험 노출 제거 (진단)
    pa = preds["A_base"]
    pa["pred_riskneutral"] = risk_neutralize(pa, "pred_xgb")

    # ---- 월별 IC 시계열
    series = {
        "A_ridge": ("A_base", "pred_ridge"),
        "A_xgb": ("A_base", "pred_xgb"),
        "B_xgb": ("B_jan", "pred_xgb"),
        "C_xgb": ("C_mkt", "pred_xgb"),
        "D_xgb": ("D_jan_mkt", "pred_xgb"),
        "E_riskneutral": ("A_base", "pred_riskneutral"),
    }
    ic_df = pd.DataFrame({k: monthly_ic(preds[v]["lm"], preds[v][c], preds[v]["ret_next"]) for k, (v, c) in series.items()})

    # 실현 시장수익률(라벨 월 동일가중) — 평가 구분에만 사용
    realized = pa.groupby("lm")["ret_next"].mean().reindex(ic_df.index)
    ic_df["realized_mkt"] = realized
    ic_df.to_csv(OUT / "ic_monthly.csv", index_label="lm")

    hi, lo = realized.quantile(1 - REGIME_Q), realized.quantile(REGIME_Q)
    is_jan = ic_df.index % 100 == 1
    regimes = {
        "전체": np.ones(len(ic_df), dtype=bool),
        "상승달": (realized > 0).to_numpy(),
        "하락달": (realized <= 0).to_numpy(),
        f"급등달(상위 {int(REGIME_Q * 100)}%)": (realized >= hi).to_numpy(),
        f"급락달(하위 {int(REGIME_Q * 100)}%)": (realized <= lo).to_numpy(),
        "그 외": ((realized < hi) & (realized > lo)).to_numpy(),
        "1월": is_jan,
        "1월 외": ~is_jan,
    }
    rally_key = f"급등달(상위 {int(REGIME_Q * 100)}%)"

    # ---- 전체 요약
    rows = []
    for k, (v, c) in series.items():
        ls_m, ls_t = decile_ls(preds[v], c)
        rows.append({"series": k, **ic_stats(ic_df[k]), "ls_mean": ls_m, "ls_nw_t": ls_t})
    summary = pd.DataFrame(rows)
    summary.to_csv(OUT / "summary.csv", index=False)

    # ---- 국면별 IC
    reg_rows = []
    for g, sel in regimes.items():
        row = {"regime": g, "n_months": int(sel.sum()), "mkt_mean": realized[sel].mean()}
        for k in series:
            row[k] = ic_df.loc[sel, k].mean()
        reg_rows.append(row)
    regime_df = pd.DataFrame(reg_rows)
    regime_df.to_csv(OUT / "ic_by_regime.csv", index=False)

    # ---- 판정: B·C·D vs A (전체 차이 > 0 그리고 급등달 차이 > 0)
    judg = []
    rally = regimes[rally_key]
    for k in ["B_xgb", "C_xgb", "D_xgb", "E_riskneutral"]:
        d = ic_df[k] - ic_df["A_xgb"]
        m_all, t_all = nw_mean_t(d)
        m_r, t_r = nw_mean_t(d[rally])
        m_dn, t_dn = nw_mean_t(d[regimes["하락달"]])
        cand = (m_all > 0) and (m_r > 0)
        judg.append({"series": k, "diff_all": m_all, "t_all": t_all, "diff_rally": m_r, "t_rally": t_r,
                     "diff_down": m_dn, "t_down": t_dn,
                     "result": ("진단(채택 대상 아님)" if k.startswith("E") else ("채택 후보" if cand else "미채택"))})
    judg = pd.DataFrame(judg)
    cands = judg[judg["result"] == "채택 후보"]
    if len(cands):
        best = summary.set_index("series").loc[cands["series"], "ic_mean"].idxmax()
        choice = f"{best} (전체·급등달 모두 A보다 높음, 후보 중 전체 IC 최고)"
    else:
        choice = "A_base 유지 (조건을 만족한 변형 없음)"
    a_ic = ic_df["A_xgb"].mean()
    repro = "일치" if abs(a_ic - REF_042_NOMACRO_XGB) < 5e-4 else f"불일치({a_ic:.4f} vs 042 {REF_042_NOMACRO_XGB})"
    judg.to_csv(OUT / "judgments.csv", index=False)

    # ---- 신규 feature 중요도 (각 변형 마지막 학습 모델, gain)
    imp_rows = []
    for tag in ["B_jan", "C_mkt", "D_jan_mkt"]:
        gain = boosters[tag].get_booster().get_score(importance_type="gain")
        ranks = pd.Series(gain).rank(ascending=False)
        for c in [JAN_COL] + MKT_COLS:
            if c in variants[tag][0]:
                imp_rows.append({"variant": tag, "feature": c, "gain": gain.get(c, 0.0),
                                 "rank": ranks.get(c, np.nan), "n_used": len(gain)})
    imp = pd.DataFrame(imp_rows)
    imp.to_csv(OUT / "new_feature_importance.csv", index=False)

    # ---- 출력
    log("===== 표본외 결과 (라벨 2009-01 ~ 2021-12) =====")
    print(summary.round(4).to_string(index=False), flush=True)
    print(f"\n국면별 IC 평균 (실현 시장수익률 기준, 급등 ≥ {hi:.3f}, 급락 ≤ {lo:.3f}):", flush=True)
    print(regime_df.round(4).to_string(index=False), flush=True)
    print("\nA 대비 IC 차이 (전체 / 급등달 / 하락달):", flush=True)
    print(judg.round(4).to_string(index=False), flush=True)
    print("\n신규 feature 중요도 (2021 학습 모델, gain 순위):", flush=True)
    print(imp.round(3).to_string(index=False), flush=True)
    log(f"A 재현(042 nomacro XGBoost {REF_042_NOMACRO_XGB}): {repro} ({a_ic:.4f})")
    log(f"판정: {choice}")
    log(f"출력: {OUT}")


if __name__ == "__main__":
    main()
