"""042 순발행 feature 추가 + 041 결과 신뢰성 점검.

설계는 같은 폴더 README.md 참고. 데이터 로드·feature·walk-forward는 041(`ridge-xgb.py`)을 복사해 확장했다
(실험 폴더끼리 import 하지 않음). 2022-01 이후 데이터는 읽지 않는다.

실행 변형(같은 walk-forward):
  base     : 041 feature 그대로 (재현)                       → XGBoost + Ridge(참고)
  issue    : base + net_issue_12                             → XGBoost + Ridge(참고)
  nomacro  : base에서 거시 5개 제외                          → XGBoost
  placebo  : base, 라벨을 월 안에서 무작위로 섞음            → XGBoost + Ridge
진단(학습 없음): base 예측의 규모별 IC, 1월 제외/1월만 IC, feature별 단독 IC.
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
SEED = 42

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
    random_state=41,  # 041과 같은 시드(재현 확인용)
    n_jobs=-1,
)
NW_LAG = 4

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
NEW_FEAT = "net_issue_12"

REF_041 = {"ridge": 0.0936, "xgb": 0.1054}  # 041 README 표본외 IC 평균 (재현 비교용)


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------- 데이터 로드 (041과 동일)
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
    # 042 신규: 순발행 = log(시총_t / 시총_t-12) − Σ log(1+r), t-11~t (12개월 수익률 모두 있을 때)
    f[NEW_FEAT] = np.log(mcap_pos / mcap_pos.shift(12)) - logr.rolling(12, min_periods=12).sum()

    for k, w in f.items():
        assert w.index.equals(months) and w.columns.equals(tickers), k
        f[k] = w.replace([np.inf, -np.inf], np.nan)

    label = ret.shift(-1)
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
    data = data[data["ret_next"].notna()].reset_index(drop=True)
    data["y"] = to_rank(data, ["ret_next"], data["ym"])["ret_next"]
    ym = data["ym"]
    data["lm"] = np.where(ym % 100 == 12, (ym // 100 + 1) * 100 + 1, ym + 1)
    macro = pd.read_csv(RAW / "macro" / "train.csv")
    assert macro["ym"].max() <= LAST_FILE_YM
    data = data.merge(macro[["ym"] + MACRO_COLS], on="ym", how="left")
    assert data[MACRO_COLS].notna().all().all(), "macro 결측"
    flag_cols = list(flags.columns)
    log(f"표본 행 {len(data):,}, 월 {data['ym'].nunique()}개")
    return data, feat_cols, flag_cols


# ---------------------------------------------------------------- 평가 함수
def monthly_ic(lm, pred, ret, min_n=20):
    """월별 Spearman IC. 예측이 NaN인 행은 빼고, 남은 종목이 min_n 미만인 달은 제외."""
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
        return np.nan, np.nan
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
def macro_stats(df, macro_cols):
    if not macro_cols:
        return None, None
    return df[macro_cols].mean(), df[macro_cols].std(ddof=0).replace(0, 1.0)


def ridge_matrix(df, feat_cols, flag_cols, macro_cols, mu, sd):
    parts = [df[feat_cols].fillna(0.0), df[flag_cols]]
    if macro_cols:
        parts.append((df[macro_cols] - mu) / sd)
    return pd.concat(parts, axis=1)


def xgb_matrix(df, feat_cols, flag_cols, macro_cols):
    return df[feat_cols + flag_cols + macro_cols]


def run_walk_forward(data, feat_cols, flag_cols, macro_cols, models, tag):
    preds, hp = [], []
    for Y in EVAL_YEARS:
        lm = data["lm"]
        tr = data[lm <= (Y - 3) * 100 + 12]
        va = data[(lm >= (Y - 2) * 100 + 1) & (lm <= (Y - 1) * 100 + 12)]
        fit = data[lm <= (Y - 1) * 100 + 12]
        te = data[(lm >= Y * 100 + 1) & (lm <= Y * 100 + 12)]
        out = te[["ym", "lm", "ticker", "ret_next", "log_mcap"]].copy()
        row = {"variant": tag, "year": Y}
        msg = [f"[{tag}] {Y}:"]

        if "ridge" in models:
            mu, sd = macro_stats(tr, macro_cols)
            Xtr = ridge_matrix(tr, feat_cols, flag_cols, macro_cols, mu, sd)
            Xva = ridge_matrix(va, feat_cols, flag_cols, macro_cols, mu, sd)
            val = {a: monthly_ic(va["lm"], Ridge(alpha=a).fit(Xtr, tr["y"]).predict(Xva), va["ret_next"]).mean()
                   for a in RIDGE_ALPHAS}
            best_a = max(val, key=val.get)
            mu, sd = macro_stats(fit, macro_cols)
            ridge = Ridge(alpha=best_a).fit(ridge_matrix(fit, feat_cols, flag_cols, macro_cols, mu, sd), fit["y"])
            out["pred_ridge"] = ridge.predict(ridge_matrix(te, feat_cols, flag_cols, macro_cols, mu, sd))
            row.update({"ridge_alpha": best_a, "ridge_val_ic": val[best_a]})
            msg.append(f"ridge a={best_a} IC {monthly_ic(out['lm'], out['pred_ridge'], out['ret_next']).mean():.4f}")

        if "xgb" in models:
            Xtr, Xva = xgb_matrix(tr, feat_cols, flag_cols, macro_cols), xgb_matrix(va, feat_cols, flag_cols, macro_cols)
            val = {}
            for d in XGB_DEPTHS:
                m = xgb.XGBRegressor(max_depth=d, n_estimators=XGB_MAX_TREES, early_stopping_rounds=XGB_EARLY_STOP,
                                     eval_metric="rmse", **XGB_PARAMS)
                m.fit(Xtr, tr["y"], eval_set=[(Xva, va["y"])], verbose=False)
                val[d] = (monthly_ic(va["lm"], m.predict(Xva), va["ret_next"]).mean(), m.best_iteration + 1)
            best_d = max(val, key=lambda k: val[k][0])
            n_trees = val[best_d][1]
            booster = xgb.XGBRegressor(max_depth=best_d, n_estimators=n_trees, **XGB_PARAMS)
            booster.fit(xgb_matrix(fit, feat_cols, flag_cols, macro_cols), fit["y"])
            out["pred_xgb"] = booster.predict(xgb_matrix(te, feat_cols, flag_cols, macro_cols))
            row.update({"xgb_depth": best_d, "xgb_trees": n_trees, "xgb_val_ic": val[best_d][0]})
            msg.append(f"xgb d={best_d} trees={n_trees} IC {monthly_ic(out['lm'], out['pred_xgb'], out['ret_next']).mean():.4f}")

        preds.append(out)
        hp.append(row)
        log(" | ".join(msg))
    return pd.concat(preds, ignore_index=True), pd.DataFrame(hp)


def make_placebo(data):
    """월 안에서 라벨(r(t+1))을 종목 간 무작위로 섞는다. feature는 그대로."""
    rng = np.random.default_rng(SEED)
    d = data.copy()
    d["ret_next"] = d.groupby("ym")["ret_next"].transform(lambda s: rng.permutation(s.to_numpy()))
    d["y"] = to_rank(d, ["ret_next"], d["ym"])["ret_next"]
    return d


# ---------------------------------------------------------------- 메인
def main():
    OUT.mkdir(exist_ok=True)
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 30)

    data, feat_all, flag_all = build_dataset()
    base_feats = [c for c in feat_all if c != NEW_FEAT]
    base_flags = [c for c in flag_all if c != f"{NEW_FEAT}_na"]
    log(f"base feature: 순위 {len(base_feats)} + 플래그 {len(base_flags)} + 거시 {len(MACRO_COLS)}, "
        f"issue에 {NEW_FEAT} (+플래그) 추가")

    # 신규 feature 분포 점검 (2001~2021 학습 구간, 순위 변환 전 값은 저장 안 했으므로 결측률만)
    cov = data[NEW_FEAT].notna().groupby(data["lm"] // 100).mean()
    log(f"{NEW_FEAT} 비결측 비율(라벨 연도별): " + ", ".join(f"{y}:{v:.2f}" for y, v in cov.items()))

    variants = {
        "base": (base_feats, base_flags, MACRO_COLS, ("ridge", "xgb"), data),
        "issue": (base_feats + [NEW_FEAT], base_flags + [f"{NEW_FEAT}_na"], MACRO_COLS, ("ridge", "xgb"), data),
        "nomacro": (base_feats, base_flags, [], ("xgb",), data),
        "placebo": (base_feats, base_flags, MACRO_COLS, ("ridge", "xgb"), make_placebo(data)),
    }
    preds, hps = {}, []
    for tag, (fc, fl, mc, models, d) in variants.items():
        t0 = time.time()
        preds[tag], hp = run_walk_forward(d, fc, fl, mc, models, tag)
        hps.append(hp)
        log(f"[{tag}] 완료 {time.time() - t0:.0f}s")
    pd.concat(hps, ignore_index=True).to_csv(OUT / "hparams.csv", index=False)

    # ---- 변형별 요약
    ics, rows = {}, []
    for tag, p in preds.items():
        for model in ("ridge", "xgb"):
            col = f"pred_{model}"
            if col not in p:
                continue
            x = monthly_ic(p["lm"], p[col], p["ret_next"])
            ics[f"{tag}_{model}"] = x
            ls_m, ls_t = decile_ls(p, col)
            rows.append({"variant": tag, "model": model, **ic_stats(x), "ls_mean": ls_m, "ls_nw_t": ls_t})
    summary = pd.DataFrame(rows)
    ic_df = pd.DataFrame(ics)
    ic_df.to_csv(OUT / "ic_monthly.csv", index_label="lm")
    summary.to_csv(OUT / "summary.csv", index=False)

    # ---- 판정
    def diff(a, b):
        m, t = nw_mean_t(ic_df[a] - ic_df[b])
        return m, t

    judg = []
    m, t = diff("issue_xgb", "base_xgb")
    judg.append({"check": "순발행 추가 (issue−base, xgb)", "diff_mean": m, "nw_t": t,
                 "result": "채택" if (m > 0 and t >= 2) else "미채택", "rule": "차이>0 & NW t≥2"})
    m, t = diff("issue_ridge", "base_ridge")
    judg.append({"check": "순발행 추가 (issue−base, ridge 참고)", "diff_mean": m, "nw_t": t, "result": "참고", "rule": "-"})
    # 거시 제외: 전체 평균 + 고변동성 달(모델이 보는 kospi_rv 상위 20%) 모두에서 손해가 없을 때만 제외
    rv = data.groupby("lm")["kospi_rv"].first().reindex(ic_df.index)
    high_vol = rv >= rv.quantile(0.8)
    d_macro = ic_df["nomacro_xgb"] - ic_df["base_xgb"]
    m_all, t_all = nw_mean_t(d_macro)
    m_hi, t_hi = nw_mean_t(d_macro[high_vol])
    drop_macro = (m_all >= 0) and (m_hi >= 0)
    judg.append({"check": "거시 제외 (nomacro−base, xgb, 전체)", "diff_mean": m_all, "nw_t": t_all,
                 "result": "거시 제외" if drop_macro else "거시 유지", "rule": "전체·고변동성 모두 차이≥0이면 제외"})
    judg.append({"check": f"거시 제외 (고변동성 {int(high_vol.sum())}개월)", "diff_mean": m_hi, "nw_t": t_hi,
                 "result": "↑ 위 판정에 포함", "rule": "kospi_rv 상위 20%"})
    for model in ("xgb", "ridge"):
        m, t = nw_mean_t(ic_df[f"placebo_{model}"])
        judg.append({"check": f"플라시보 IC ({model})", "diff_mean": m, "nw_t": t,
                     "result": "통과" if abs(t) < 2 else "실패(누출 의심)", "rule": "|NW t|<2"})
    for model in ("ridge", "xgb"):
        got = ic_df[f"base_{model}"].mean()
        judg.append({"check": f"041 재현 ({model})", "diff_mean": got - REF_041[model], "nw_t": np.nan,
                     "result": "일치" if abs(got - REF_041[model]) < 5e-4 else f"불일치(042 {got:.4f} vs 041 {REF_041[model]})",
                     "rule": "|차이|<0.0005"})
    judg = pd.DataFrame(judg)
    judg.to_csv(OUT / "judgments.csv", index=False)

    # ---- 진단 1: 규모별 IC (base 예측, 매월 t월 시총 순위 기준)
    p = preds["base"].copy()
    p["size_rank_desc"] = p.groupby("lm")["log_mcap"].rank(ascending=False)
    p["size_pct"] = p.groupby("lm")["log_mcap"].rank(pct=True)
    groups = {
        "전체": p.index == p.index,
        "시총 상위 200": p["size_rank_desc"] <= 200,
        "시총 상위 50%": p["size_pct"] > 0.5,
        "시총 하위 50%": p["size_pct"] <= 0.5,
        "시총 하위 30%": p["size_pct"] <= 0.3,
    }
    size_rows = []
    for g, mask in groups.items():
        s = p[mask]
        for model in ("ridge", "xgb"):
            x = monthly_ic(s["lm"], s[f"pred_{model}"], s["ret_next"])
            size_rows.append({"group": g, "model": model, "avg_n": s.groupby("lm").size().mean(), **ic_stats(x)})
    size_df = pd.DataFrame(size_rows)
    size_df.to_csv(OUT / "ic_by_size.csv", index=False)

    # ---- 진단 2: 1월 제외 / 1월만
    jan_rows = []
    for model in ("ridge", "xgb"):
        x = ic_df[f"base_{model}"]
        is_jan = x.index % 100 == 1
        for g, sel in {"1월 제외": ~is_jan, "1월만": is_jan}.items():
            jan_rows.append({"group": g, "model": model, **ic_stats(x[sel])})
    jan_df = pd.DataFrame(jan_rows)
    jan_df.to_csv(OUT / "ic_january.csv", index=False)

    # ---- 진단: 시장 국면별 IC (거시 유무 비교)
    covid = (ic_df.index >= 202002) & (ic_df.index <= 202006)
    regime_rows = []
    for g, sel in {"고변동성(kospi_rv 상위 20%)": high_vol.to_numpy(), "그 외": ~high_vol.to_numpy(),
                   "코로나(라벨 2020-02~06)": covid}.items():
        for col in ("base_xgb", "nomacro_xgb", "base_ridge"):
            x = ic_df.loc[sel, col]
            regime_rows.append({"regime": g, "series": col, "n_months": len(x), "ic_mean": x.mean()})
    regime_df = pd.DataFrame(regime_rows)
    regime_df.to_csv(OUT / "ic_by_regime.csv", index=False)
    ic_df.loc[covid, ["base_xgb", "nomacro_xgb", "base_ridge"]].to_csv(OUT / "ic_covid_months.csv", index_label="lm")

    # ---- 진단 3: feature별 단독 IC (순위값 vs r(t+1), 학습 없음)
    uni_rows = []
    for c in feat_all:
        for period, sel in {"2001-2021": data["lm"] > 0, "2009-2021": data["lm"] >= 200901}.items():
            s = data[sel]
            x = monthly_ic(s["lm"], s[c], s["ret_next"])
            uni_rows.append({"feature": c, "period": period, **ic_stats(x)})
    uni = pd.DataFrame(uni_rows)
    uni.to_csv(OUT / "ic_univariate.csv", index=False)

    # ---- 출력
    log("===== 변형별 표본외 결과 (라벨 2009-01 ~ 2021-12) =====")
    print(summary.round(4).to_string(index=False), flush=True)
    print("\n판정:", flush=True)
    print(judg.round(4).to_string(index=False), flush=True)
    print("\n규모별 IC (base 예측):", flush=True)
    print(size_df.round(4).to_string(index=False), flush=True)
    print("\n시장 국면별 IC (거시 유무):", flush=True)
    print(regime_df.round(4).to_string(index=False), flush=True)
    print("\n코로나 구간 월별 IC:", flush=True)
    print(ic_df.loc[covid, ["base_xgb", "nomacro_xgb", "base_ridge"]].round(4).to_string(), flush=True)
    print("\n1월 효과 (base 예측):", flush=True)
    print(jan_df.round(4).to_string(index=False), flush=True)
    u = uni[uni["period"] == "2009-2021"].sort_values("ic_mean", key=np.abs, ascending=False)
    print("\nfeature별 단독 IC (2009-2021, |IC| 큰 순):", flush=True)
    print(u[["feature", "ic_mean", "ic_nw_t", "ic_hit", "n_months"]].round(4).to_string(index=False), flush=True)
    log(f"출력: {OUT}")


if __name__ == "__main__":
    main()
