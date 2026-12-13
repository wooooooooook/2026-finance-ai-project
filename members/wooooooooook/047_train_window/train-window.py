"""047 학습 창 길이 비교: 확장 창 vs 롤링 창(10·7·5년), 하이퍼파라미터는 고정.

설계는 같은 폴더 README.md 참고. 데이터 로드·feature는 043(`rally-conditioning.py`)을 복사했다(실험 폴더끼리
import 하지 않음). 2022-01 이후 데이터는 읽지 않는다. 입력은 043 D와 같은 79개로 고정한다.

시리즈(같은 평가 연도 2009~2021):
  ref043 : 043 D 재현. 확장 창, depth ∈ {3, 5}를 매년 검증으로 선택
  exp    : 확장 창, depth 5 고정
  w10 / w7 / w5 : 롤링 창(학습 라벨 최근 10·7·5년), depth 5 고정
창 선택은 2009~2015 평가 연도 성적만으로 하고, 2016~2021은 확인용으로만 쓴다(README 판정 규칙).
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
BASE_PARAMS = dict(objective="reg:squarederror", tree_method="hist", random_state=41, n_jobs=-1)  # 041~043과 같은 시드
FIXED_PARAMS = dict(learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, min_child_weight=100)  # 041~043과 같음
FIXED_DEPTH = 5
FIRST_LM = 200102                 # 첫 라벨 월
SEARCH_YEARS = range(2009, 2016)  # 창 선택에 쓰는 평가 연도
HOLD_YEARS = range(2016, 2022)    # 확인용 평가 연도
WINDOWS = {"exp": None, "w10": 10, "w7": 7, "w5": 5}  # 학습 라벨 길이(년). None = 확장 창
EPS_PICK = 0.002                  # 탐색 구간 IC 차이가 이보다 작으면 확장 창 유지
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

REF_043_D_XGB = 0.1240  # 043 README: D(jan_mkt) XGBoost 표본외 IC 평균 (재현 비교용)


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


# ---------------------------------------------------------------- walk-forward (창 길이 가변)
def window_starts(Y, N):
    """(조기 종료용 학습 시작, 최종 학습 시작) 라벨 월. N = 학습 라벨 길이(년), None = 확장 창.
    조기 종료 단계 학습은 (Y-3)-12에서 끝나고 N년 길이, 최종 학습은 (Y-1)-12에서 끝나고 N년 길이다."""
    if N is None:
        return FIRST_LM, FIRST_LM
    return max((Y - 2 - N) * 100 + 1, FIRST_LM), max((Y - N) * 100 + 1, FIRST_LM)


def run_walk(data, cols, N, depths, tag):
    """연도 Y마다: 학습 → 검증(Y-2~Y-1)으로 depth(후보가 여럿일 때)와 트리 수 선택 → 최종 학습 → Y년 예측."""
    preds, rows = [], []
    for Y in range(2009, 2022):
        lm = data["lm"]
        tr_s, fit_s = window_starts(Y, N)
        tr = data[(lm >= tr_s) & (lm <= (Y - 3) * 100 + 12)]
        va = data[(lm >= (Y - 2) * 100 + 1) & (lm <= (Y - 1) * 100 + 12)]
        fit = data[(lm >= fit_s) & (lm <= (Y - 1) * 100 + 12)]
        te = data[(lm >= Y * 100 + 1) & (lm <= Y * 100 + 12)]

        val = {}
        for d in depths:
            m = xgb.XGBRegressor(**BASE_PARAMS, **FIXED_PARAMS, max_depth=d, n_estimators=MAX_TREES,
                                 early_stopping_rounds=EARLY_STOP, eval_metric="rmse")
            m.fit(tr[cols], tr["y"], eval_set=[(va[cols], va["y"])], verbose=False)
            val[d] = (monthly_ic(va["lm"], m.predict(va[cols]), va["ret_next"]).mean(), m.best_iteration + 1)
        best_d = max(val, key=lambda k: val[k][0])
        n_trees = val[best_d][1]
        m = xgb.XGBRegressor(**BASE_PARAMS, **FIXED_PARAMS, max_depth=best_d, n_estimators=n_trees)
        m.fit(fit[cols], fit["y"])
        out = te[["ym", "lm", "ticker", "ret_next"]].copy()
        out["pred"] = m.predict(te[cols])
        ic = monthly_ic(out["lm"], out["pred"], out["ret_next"]).mean()
        preds.append(out)
        rows.append({"series": tag, "year": Y, "depth": best_d, "trees": n_trees, "val_ic": val[best_d][0],
                     "oos_ic": ic, "fit_start": fit_s, "fit_months": fit["lm"].nunique(), "fit_rows": len(fit)})
        log(f"[{tag}] {Y}: depth {best_d} trees {n_trees} 검증 {val[best_d][0]:.4f} → IC {ic:.4f} "
            f"(학습 {fit_s}~{(Y - 1) * 100 + 12}, {fit['lm'].nunique()}개월, {len(fit):,}행)")
    return pd.concat(preds, ignore_index=True), pd.DataFrame(rows)


# ---------------------------------------------------------------- 메인
def period_mask(index, years):
    y = index // 100
    return (y >= years.start) & (y < years.stop)


def main():
    OUT.mkdir(exist_ok=True)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)

    data, feat_cols, flag_cols, mkt = build_dataset()
    cols = feat_cols + flag_cols + [JAN_COL] + MKT_COLS
    assert len(cols) == 79, len(cols)
    log(f"모델 입력 {len(cols)}개 (043 D와 같음)")

    runs = {"ref043": (None, [3, 5])}
    runs.update({k: (n, [FIXED_DEPTH]) for k, n in WINDOWS.items()})
    preds, hps = {}, []
    for tag, (N, depths) in runs.items():
        t0 = time.time()
        preds[tag], hp = run_walk(data, cols, N, depths, tag)
        hps.append(hp)
        log(f"[{tag}] 완료 {time.time() - t0:.0f}s")
    hp_all = pd.concat(hps, ignore_index=True)
    hp_all.to_csv(OUT / "hparams.csv", index=False)

    # ---- 월별 IC
    ic_df = pd.DataFrame({k: monthly_ic(p["lm"], p["pred"], p["ret_next"]) for k, p in preds.items()})
    realized = preds["exp"].groupby("lm")["ret_next"].mean().reindex(ic_df.index)
    ic_df["realized_mkt"] = realized
    ic_df.to_csv(OUT / "ic_monthly.csv", index_label="lm")
    names = list(runs)
    periods = {"전체": np.ones(len(ic_df), dtype=bool),
               "탐색(2009~2015)": period_mask(ic_df.index, SEARCH_YEARS),
               "확인(2016~2021)": period_mask(ic_df.index, HOLD_YEARS)}

    # ---- 요약: 시리즈 × 구간
    rows = []
    for k in names:
        for g, sel in periods.items():
            st = ic_stats(ic_df.loc[sel, k])
            row = {"series": k, "period": g, **st}
            if g == "전체":
                row["ls_mean"], row["ls_nw_t"] = decile_ls(preds[k].rename(columns={"pred": "p"}), "p")
            rows.append(row)
    summary = pd.DataFrame(rows)
    summary.to_csv(OUT / "summary.csv", index=False)

    # ---- 연도별 IC
    yr = ic_df.groupby(ic_df.index // 100)[names].mean()
    yr.to_csv(OUT / "ic_by_year.csv", index_label="year")

    # ---- 비교: 각 시리즈 − 기준(exp), exp − ref043
    comp = []
    pairs = [(k, "exp") for k in ["w10", "w7", "w5"]] + [("exp", "ref043")]
    for a, b in pairs:
        for g, sel in periods.items():
            d = (ic_df[a] - ic_df[b])[sel]
            m, t = nw_mean_t(d)
            yrs = yr.loc[[y for y in yr.index if sel[(ic_df.index // 100) == y].any()]]
            comp.append({"a": a, "b": b, "period": g, "diff_mean": m, "diff_nw_t": t,
                         "years_better": f"{int((yrs[a] > yrs[b]).sum())}/{len(yrs)}"})
    comp = pd.DataFrame(comp)
    comp.to_csv(OUT / "comparisons.csv", index=False)

    # ---- 창 선택 (탐색 구간 성적만 사용) → 확인 구간에서 한 번 확인
    s_ic = summary[summary["period"] == "탐색(2009~2015)"].set_index("series")["ic_mean"].reindex(list(WINDOWS))
    best = s_ic.idxmax()
    if best != "exp" and s_ic[best] - s_ic["exp"] <= EPS_PICK:
        pick, why = "exp", f"탐색 구간 최고 {best}와 exp의 IC 차이 {s_ic[best] - s_ic['exp']:+.4f} ≤ {EPS_PICK} → 확장 창 유지"
    else:
        pick, why = best, f"탐색 구간 IC 최고 {best} ({s_ic[best]:.4f}, exp {s_ic['exp']:.4f})"
    if pick == "exp":
        final, verdict = "exp", "확장 창 유지 (확인 단계 불필요)"
    else:
        c = comp[(comp["a"] == pick) & (comp["b"] == "exp") & (comp["period"] == "확인(2016~2021)")].iloc[0]
        ok = c["diff_mean"] > 0 and c["diff_nw_t"] >= 2.0
        final = pick if ok else "exp"
        verdict = (f"확인 구간 {pick} − exp = {c['diff_mean']:+.4f} (NW t {c['diff_nw_t']:.2f}) → "
                   + (f"{pick} 채택" if ok else "미통과, 확장 창 유지"))
    pd.DataFrame([{"탐색 구간 후보": pick, "선택 근거": why, "확인 결과": verdict, "최종": final}]).to_csv(
        OUT / "judgment.csv", index=False)

    # ---- 국면별 IC (참고)
    hi, lo = realized.quantile(1 - REGIME_Q), realized.quantile(REGIME_Q)
    is_jan = ic_df.index % 100 == 1
    regimes = {"상승달": realized > 0, "하락달": realized <= 0, "급등달": realized >= hi, "급락달": realized <= lo,
               "1월": pd.Series(is_jan, index=ic_df.index), "1월 외": pd.Series(~is_jan, index=ic_df.index)}
    reg = pd.DataFrame([{"regime": g, "n": int(sel.sum()), **{k: ic_df.loc[sel.to_numpy(), k].mean() for k in names}}
                        for g, sel in regimes.items()])
    reg.to_csv(OUT / "ic_by_regime.csv", index=False)

    # ---- 출력
    log("===== 표본외 결과 (라벨 2009-01 ~ 2021-12) =====")
    print(summary.round(4).to_string(index=False), flush=True)
    print("\n연도별 IC 평균:", flush=True)
    print(yr.round(4).to_string(), flush=True)
    print("\n비교 (a − b):", flush=True)
    print(comp.round(4).to_string(index=False), flush=True)
    print("\n국면별 IC:", flush=True)
    print(reg.round(4).to_string(index=False), flush=True)
    print("\n연도별 학습 구간 (최종 학습 시작 월, 행 수):", flush=True)
    piv = hp_all.pivot(index="year", columns="series", values="fit_start")
    print(piv.to_string(), flush=True)
    print("\n연도별 선택된 depth / 트리 수:", flush=True)
    print(hp_all.pivot(index="year", columns="series", values="depth").to_string(), flush=True)
    print(hp_all.pivot(index="year", columns="series", values="trees").to_string(), flush=True)
    a_ic = ic_df["ref043"].mean()
    repro = "일치" if abs(a_ic - REF_043_D_XGB) < 5e-4 else f"불일치({a_ic:.4f} vs 043 D {REF_043_D_XGB})"
    log(f"ref043 재현(043 D XGBoost {REF_043_D_XGB}): {repro} ({a_ic:.4f})")
    log(f"창 선택: {why}")
    log(f"확인: {verdict}")
    log(f"최종: {final}")
    log(f"출력: {OUT}")


if __name__ == "__main__":
    main()
