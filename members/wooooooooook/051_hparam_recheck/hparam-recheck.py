"""051 하이퍼파라미터 재확인(feature 44개): 플래그를 뺀 최종 입력에서도 설정을 고정해도 되는가.

048(feature 79개)과 같은 설계다. 050에서 결측 플래그 35개를 제거하기로 해서(44개), 같은 후보 격자·같은 방식으로 한 번 더 돌려
깊이 5·학습률 0.05 고정이 여전히 충분한지 확인한다(설정 변경은 사전 규칙을 통과할 때만). 설계는 같은 폴더 README.md 참고.
데이터 로드·feature는 048에서 복사했다(실험 폴더끼리 import 하지 않음). 2022-01 이후 데이터는 읽지 않는다.

평가 연도 Y마다(2009~2021):
  1. 후보 18개(depth 6 × learning_rate 3) 각각을 학습(~(Y-3)-12) → 검증(Y-2~Y-1)으로 조기 종료(트리 수 결정)
  2. 검증 구간 월별 IC 평균이 가장 높은 후보를 고른다(GKX와 같이 유의성 규칙 없음)
  3. 후보별로 최종 학습(~(Y-1)-12) 후 Y년을 예측한다. 시리즈 grid = 고른 후보, fixed = depth 5·lr 0.05 고정.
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
GRID = dict(depth=[1, 2, 3, 4, 5, 6], lr=[0.01, 0.05, 0.1])  # 후보 18개
FIXED_CFG = (5, 0.05)             # (depth, lr) 047 exp와 같은 고정 설정
OTHER_PARAMS = dict(subsample=0.8, colsample_bytree=0.8, min_child_weight=100)  # 041~047과 같음, 탐색 안 함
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

REF_050_B = 0.1228  # 050 README: B(44개, 깊이 5·학습률 0.05 고정, 시드 41) 표본외 IC 평균 (재현 비교용)
CHANGE_DIFF = 0.002  # 설정 변경 규칙: grid - fixed 가 이 값 이상이고
CHANGE_T = 2.0       # NW t 가 이 값 이상일 때만 바꾼다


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
    ranked = to_rank(long, feat_cols, long["ym"])
    data = pd.concat([long[["ym", "ticker", "ret_next"]], ranked], axis=1)
    data = data[data["ret_next"].notna()].reset_index(drop=True)
    data["y"] = to_rank(data, ["ret_next"], data["ym"])["ret_next"]
    ym = data["ym"]
    data["lm"] = np.where(ym % 100 == 12, (ym // 100 + 1) * 100 + 1, ym + 1)
    for c in [JAN_COL] + MKT_COLS:
        data[c] = data["ym"].map(mkt[c])
    assert data[[JAN_COL] + MKT_COLS].notna().all().all(), "시장 상태 feature 결측"
    log(f"표본 행 {len(data):,}, 월 {data['ym'].nunique()}개, 종목 feature {len(feat_cols)} (결측 플래그 없음)")
    return data, feat_cols, mkt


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




# ---------------------------------------------------------------- walk-forward (매년 후보 전체 학습)
def run_walk(data, cols):
    cfgs = [(d, lr) for d in GRID["depth"] for lr in GRID["lr"]]
    preds = {c: [] for c in cfgs}
    rows = []
    for Y in range(2009, 2022):
        lm = data["lm"]
        tr = data[(lm >= FIRST_LM) & (lm <= (Y - 3) * 100 + 12)]
        va = data[(lm >= (Y - 2) * 100 + 1) & (lm <= (Y - 1) * 100 + 12)]
        fit = data[(lm >= FIRST_LM) & (lm <= (Y - 1) * 100 + 12)]
        te = data[(lm >= Y * 100 + 1) & (lm <= Y * 100 + 12)]
        t0 = time.time()
        for (d, lr) in cfgs:
            kw = dict(**BASE_PARAMS, **OTHER_PARAMS, max_depth=d, learning_rate=lr)
            m = xgb.XGBRegressor(**kw, n_estimators=MAX_TREES, early_stopping_rounds=EARLY_STOP, eval_metric="rmse")
            m.fit(tr[cols], tr["y"], eval_set=[(va[cols], va["y"])], verbose=False)
            val_ic = monthly_ic(va["lm"], m.predict(va[cols]), va["ret_next"]).mean()
            n_trees = m.best_iteration + 1
            m2 = xgb.XGBRegressor(**kw, n_estimators=n_trees)
            m2.fit(fit[cols], fit["y"])
            out = te[["ym", "lm", "ticker", "ret_next"]].copy()
            out["pred"] = m2.predict(te[cols])
            preds[(d, lr)].append(out)
            rows.append({"year": Y, "depth": d, "lr": lr, "trees": n_trees, "val_ic": val_ic,
                         "oos_ic": monthly_ic(out["lm"], out["pred"], out["ret_next"]).mean()})
        r = pd.DataFrame(rows[-len(cfgs):])
        b = r.loc[r["val_ic"].idxmax()]
        log(f"{Y}: 선택 depth {int(b['depth'])} lr {b['lr']} trees {int(b['trees'])} 검증 {b['val_ic']:.4f} "
            f"→ IC {b['oos_ic']:.4f} (후보 평균 {r['oos_ic'].mean():.4f}, {time.time() - t0:.0f}s)")
    return {c: pd.concat(v, ignore_index=True) for c, v in preds.items()}, pd.DataFrame(rows)


# ---------------------------------------------------------------- 메인
def main():
    OUT.mkdir(exist_ok=True)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)

    data, feat_cols, mkt = build_dataset()
    cols = feat_cols + [JAN_COL] + MKT_COLS
    assert len(cols) == 44, len(cols)
    log(f"모델 입력 {len(cols)}개 (050 B: 결측 플래그 제외), 후보 {len(GRID['depth']) * len(GRID['lr'])}개")

    cand_preds, hp = run_walk(data, cols)
    hp.to_csv(OUT / "candidates.csv", index=False)

    # ---- 연도별 선택 (검증 IC 최대)
    sel = hp.loc[hp.groupby("year")["val_ic"].idxmax()].set_index("year")
    sel.to_csv(OUT / "selected.csv")

    # ---- 시리즈: grid(매년 선택), fixed(고정), 후보 평균(참고)
    frames = []
    for Y in range(2009, 2022):
        c = (int(sel.loc[Y, "depth"]), float(sel.loc[Y, "lr"]))
        p = cand_preds[c]
        frames.append(p[(p["lm"] >= Y * 100 + 1) & (p["lm"] <= Y * 100 + 12)])
    preds = {"grid": pd.concat(frames, ignore_index=True), "fixed": cand_preds[FIXED_CFG]}
    ic_df = pd.DataFrame({k: monthly_ic(p["lm"], p["pred"], p["ret_next"]) for k, p in preds.items()})
    cand_ic = pd.DataFrame({f"d{d}_lr{lr}": monthly_ic(p["lm"], p["pred"], p["ret_next"])
                            for (d, lr), p in cand_preds.items()})
    ic_df["cand_mean"] = cand_ic.mean(axis=1)  # 매달 18개 후보 IC의 평균 = 무작위로 고른 후보의 기대 IC
    ic_df["realized_mkt"] = preds["fixed"].groupby("lm")["ret_next"].mean().reindex(ic_df.index)
    ic_df.to_csv(OUT / "ic_monthly.csv", index_label="lm")
    cand_ic.to_csv(OUT / "ic_monthly_candidates.csv", index_label="lm")
    names = ["grid", "fixed", "cand_mean"]

    # ---- 요약
    rows = []
    for k in names:
        row = {"series": k, **ic_stats(ic_df[k])}
        if k in preds:
            row["ls_mean"], row["ls_nw_t"] = decile_ls(preds[k].rename(columns={"pred": "p"}), "p")
        rows.append(row)
    summary = pd.DataFrame(rows)
    summary.to_csv(OUT / "summary.csv", index=False)

    yr = ic_df.groupby(ic_df.index // 100)[names].mean()
    yr.to_csv(OUT / "ic_by_year.csv", index_label="year")

    # ---- 비교: grid − fixed, grid − 후보 평균
    comp = []
    for b in ["fixed", "cand_mean"]:
        d = ic_df["grid"] - ic_df[b]
        m, t = nw_mean_t(d)
        comp.append({"a": "grid", "b": b, "diff_mean": m, "diff_nw_t": t,
                     "years_better": f"{int((yr['grid'] > yr[b]).sum())}/{len(yr)}"})
    comp = pd.DataFrame(comp)
    comp.to_csv(OUT / "comparisons.csv", index=False)

    # ---- 진단: 연도별로 검증 IC 순위와 표본외 IC 순위의 상관, 후보 간 표본외 IC 범위
    recs = []
    for y, g in hp.groupby("year"):
        i = g["val_ic"].idxmax()
        recs.append({"year": y, "rank_corr_val_oos": g["val_ic"].rank().corr(g["oos_ic"].rank()),
                     "oos_min": g["oos_ic"].min(), "oos_max": g["oos_ic"].max(), "oos_sel": g.loc[i, "oos_ic"],
                     "oos_sel_rank": int(g["oos_ic"].rank(ascending=False)[i])})
    diag = pd.DataFrame(recs).set_index("year")
    diag.to_csv(OUT / "diagnostics.csv")

    # ---- 후보별 전체 표본외 IC (참고: 사후 최고 후보는 선택에 쓸 수 없음)
    cand_tab = cand_ic.mean().rename("oos_ic").to_frame()
    cand_tab.to_csv(OUT / "candidate_oos_ic.csv")

    # ---- 출력
    log("===== 표본외 결과 (라벨 2009-01 ~ 2021-12) =====")
    print(summary.round(4).to_string(index=False), flush=True)
    print("\n연도별 IC 평균:", flush=True)
    print(yr.round(4).to_string(), flush=True)
    print("\n비교 (a − b):", flush=True)
    print(comp.round(4).to_string(index=False), flush=True)
    print("\n연도별 선택 설정 (depth, lr, trees, 검증 IC, 표본외 IC):", flush=True)
    print(sel[["depth", "lr", "trees", "val_ic", "oos_ic"]].round(4).to_string(), flush=True)
    print("\n진단 (검증 순위 vs 표본외 순위):", flush=True)
    print(diag.round(4).to_string(), flush=True)
    print("\n후보별 전체 표본외 IC (사후, 참고):", flush=True)
    print(cand_tab.round(4).T.to_string(), flush=True)
    a = ic_df["fixed"].mean()
    repro = "일치" if abs(a - REF_050_B) < 5e-4 else f"불일치({a:.4f} vs 050 B {REF_050_B})"
    log(f"fixed 재현(050 B 시드 41 {REF_050_B}): {repro} ({a:.4f})")
    c = comp[comp["b"] == "fixed"].iloc[0]
    change = c["diff_mean"] >= CHANGE_DIFF and c["diff_nw_t"] >= CHANGE_T
    verdict = ("설정 변경 후보(규칙 통과: 별도 검토)" if change
               else "깊이 5·학습률 0.05 유지 (규칙 미통과)")
    pd.DataFrame([{"grid_minus_fixed": c["diff_mean"], "nw_t": c["diff_nw_t"], "years_better": c["years_better"],
                   "rule_diff": CHANGE_DIFF, "rule_t": CHANGE_T, "verdict": verdict}]).to_csv(OUT / "judgment.csv", index=False)
    log(f"판정: grid − fixed = {c['diff_mean']:+.4f} (NW t {c['diff_nw_t']:.2f}) → {verdict}")


if __name__ == "__main__":
    main()
