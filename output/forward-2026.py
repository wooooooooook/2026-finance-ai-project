"""054 forward 예측: 053과 같은 고정 모델을 처음부터 다시 학습해 2022~2025 + 2026-01~06을 예측한다(독립 실행).
2026 구간은 보조 자료이며 모델 선택에 쓰지 않는다. 공식 점수 기준은 2022~2025 48개월 IC.

고정한 모델(개발 구간 2001~2021에서만 선택, 이 실험에서는 아무것도 다시 고르지 않는다):
  - XGBoost, feature 44개(종목 39 + is_jan + 시장 상태 4), 결측은 NaN 그대로
  - 깊이 5, 학습률 0.05, subsample 0.8, colsample_bytree 0.8, min_child_weight 100
  - 확장 창(2001-02부터), 평가 연도 Y마다 재학습: 라벨 ≤ (Y-1)-12로 학습, 트리 수는 직전 2년 검증 + 조기 종료로 결정
  - 난수 시드 42 고정(random_state=42), 단일 모델
  - 라벨 = 다음 달 수정 월수익률의 월별 횡단면 순위 [-0.5, 0.5], feature = 월별 횡단면 순위
각 목표 월 lm의 예측은 feature 월 t = lm의 직전 달 말까지의 정보만 쓰고, 학습 라벨은 목표 연도 직전 연말까지만 쓴다.
산출물: outputs/predictions.csv (2026-01~06). 모델은 라벨 ≤ 2025-12로 학습한다(2026 라벨은 학습에 쓰지 않음).
"""

from pathlib import Path
import time

print(f"[{time.strftime('%H:%M:%S')}] 패키지(numpy, pandas, xgboost)를 불러오는 중입니다...", flush=True)

import numpy as np
import pandas as pd
import xgboost as xgb

# ---------------------------------------------------------------- 설정 (실행 전에 확정, 결과를 보고 바꾸지 않는다)
EXP_DIR = Path(__file__).resolve().parent
ROOT = next(p for p in [EXP_DIR, *EXP_DIR.parents] if (p / "raw").is_dir())  # raw/ 폴더가 있는 가장 가까운 상위 폴더
RAW = ROOT / "raw"
OUT = EXP_DIR / "outputs_forward_2026"

EXCLUDE = {"004730", "217590"}
LAST_FILE_YM = 202606
FIRST_T = 200101
EVAL_YEARS = [2022, 2023, 2024, 2025, 2026]
LAST_TARGET = {2022: 202212, 2023: 202312, 2024: 202412, 2025: 202512, 2026: 202606}
FORWARD_FROM = 202601  # 이 월부터가 forward 구간 (predictions.csv)
SEEDS = [42]  # 난수 시드 고정 (random_state=42)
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
JAN_COL = "is_jan"
MKT_COLS = ["mkt_ret_1", "mkt_ret_3", "mkt_ret_12", "mkt_disp"]
PERIODS = ["warmup_2000", "train_2001_2021", "test_2022_2025", "forward_2026"]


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
    log("returns 로드 (warmup + train + test + forward)")
    ret = load_returns("adjusted_monthly_return")
    mcap = load_returns("raw_month_end_market_cap").reindex_like(ret)
    price = load_returns("raw_month_end_price").reindex_like(ret)
    months, tickers = ret.index, ret.columns
    assert list(months) == sorted(months) and len(months) == 318, "월 인덱스가 2000-01~2026-06 연속이 아님"

    tf = RAW / "trading_flow"
    log("trading_flow 로드")
    pc = load_month_folder(tf / "price_change", ["거래대금"], months, tickers)
    fhd = load_month_folder(tf / "foreign_holding", ["상장주식수", "보유수량"], months, tickers)
    flows = {k: load_month_folder(tf / v, ["순매수거래대금"], months, tickers)["순매수거래대금"] for k, v in FLOW_TYPES.items()}
    log("fundamental 로드")
    fd = load_month_folder(RAW / "fundamental", ["PER", "PBR", "EPS", "DIV"], months, tickers)

    # forward 구간: 그 달 KOSPI 목록(price_change)에 없는 종목의 returns 값은 빈 칸 처리
    fw = months >= FORWARD_FROM
    absent = ~pc["거래대금"].notna().to_numpy()[fw]
    n_cells = 0
    for w in (ret, mcap, price):
        blk = w.to_numpy()[fw]
        n_cells += int((~np.isnan(blk) & absent).sum())
        blk[absent] = np.nan
        w.iloc[np.flatnonzero(fw)] = blk
    log(f"forward 구간 KOSPI 목록 밖 종목-월 값 {n_cells}개를 빈 칸 처리 (returns)")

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
    in_range = (m_arr >= FIRST_T) & (m_arr <= 202605)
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
    log(f"유니버스 행 {len(long):,} (t월 시가총액 있음, t = 2001-01 ~ 2026-05)")
    ranked = to_rank(long, feat_cols, long["ym"])
    data = pd.concat([long[["ym", "ticker", "ret_next"]], ranked], axis=1)
    data["y"] = to_rank(data, ["ret_next"], data["ym"])["ret_next"]  # 라벨이 없는 행은 NaN
    ym = data["ym"]
    data["lm"] = np.where(ym % 100 == 12, (ym // 100 + 1) * 100 + 1, ym + 1)  # 목표(라벨) 월
    for c in [JAN_COL] + MKT_COLS:
        data[c] = data["ym"].map(mkt[c])
    assert data[[JAN_COL] + MKT_COLS].notna().all().all(), "시장 상태 feature 결측"
    cols = feat_cols + [JAN_COL] + MKT_COLS
    assert len(cols) == 44
    log(f"표본 행 {len(data):,}, feature 월 {data['ym'].nunique()}개, 입력 {len(cols)}개")
    return data, cols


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


def decile_ls(pred, col):
    d = pred[["lm", col, "ret_next"]].dropna().copy()
    d["dec"] = d.groupby("lm")[col].transform(lambda s: pd.qcut(s.rank(method="first"), 10, labels=False))
    m = d.groupby(["lm", "dec"])["ret_next"].mean().unstack()
    return nw_mean_t(m[9] - m[0])


# ---------------------------------------------------------------- walk-forward (연도마다 재학습, 시드 평균)
def run(data, cols):
    outs, hps = [], []
    lm = data["lm"]
    for Y in EVAL_YEARS:
        fit_end = (Y - 1) * 100 + 12  # 학습 라벨은 직전 연말까지
        tr = data[(lm <= (Y - 3) * 100 + 12) & data["y"].notna()]
        va = data[(lm >= (Y - 2) * 100 + 1) & (lm <= fit_end) & data["y"].notna()]
        fit = data[(lm <= fit_end) & data["y"].notna()]
        te = data[(lm >= Y * 100 + 1) & (lm <= LAST_TARGET[Y])]
        # 미래정보 차단 확인: 학습 라벨 월 < 예측 월, feature 월 < 목표 월
        assert fit["lm"].max() <= fit_end < te["lm"].min()
        assert (te["ym"] < te["lm"]).all() and (te["ym"] < Y * 100 + 13).all()
        assert te["lm"].min() == Y * 100 + 1 and te["lm"].max() == LAST_TARGET[Y]
        out = te[["ym", "lm", "ticker", "ret_next"]].copy()
        seed_preds = []
        for s in SEEDS:
            params = dict(XGB_PARAMS, random_state=s)
            m = xgb.XGBRegressor(max_depth=MAX_DEPTH, n_estimators=MAX_TREES, early_stopping_rounds=EARLY_STOP,
                                 eval_metric="rmse", **params)
            m.fit(tr[cols], tr["y"], eval_set=[(va[cols], va["y"])], verbose=False)
            n_trees = m.best_iteration + 1
            b = xgb.XGBRegressor(max_depth=MAX_DEPTH, n_estimators=n_trees, **params)
            b.fit(fit[cols], fit["y"])
            p = b.predict(te[cols])
            seed_preds.append(p)
            out[f"pred_s{s}"] = p
            hps.append({"year": Y, "seed": s, "trees": n_trees})
        out["prediction"] = np.mean(seed_preds, axis=0)
        outs.append(out)
        ic = monthly_ic(out["lm"], out["prediction"], out["ret_next"]).mean()
        log(f"{Y}: 학습 행 {len(fit):,}, 예측 행 {len(te):,}, 트리 수(시드별) "
            f"{[h['trees'] for h in hps if h['year'] == Y]}, 참고 IC {ic:.4f}")
    return pd.concat(outs, ignore_index=True), pd.DataFrame(hps)


def report(pred, name):
    ic = monthly_ic(pred["lm"], pred["prediction"], pred["ret_next"])
    m, t = nw_mean_t(ic)
    ls_m, ls_t = decile_ls(pred, "prediction")
    seed_ic = {c: monthly_ic(pred["lm"], pred[c], pred["ret_next"]).mean() for c in pred.columns if c.startswith("pred_s")}
    log(f"[{name}] 월 {len(ic)}개 | IC 평균 {m:.4f} (NW t {t:.2f}) | IC_IR {m / ic.std():.2f} | IC>0 {np.mean(ic > 0):.1%} | "
        f"롱숏 월평균 {ls_m:.2%} (NW t {ls_t:.2f})")
    log(f"[{name}] 시드별 IC 평균: " + ", ".join(f"{k[-2:]} {v:.4f}" for k, v in seed_ic.items()))
    return ic


def main():
    OUT.mkdir(exist_ok=True)
    import numpy, pandas, xgboost
    log(f"버전: numpy {numpy.__version__}, pandas {pandas.__version__}, xgboost {xgboost.__version__}, 시드 {SEEDS}")
    data, cols = build_dataset()
    pred, hp = run(data, cols)
    hp.to_csv(OUT / "hparams.csv", index=False)

    def fmt(df):
        s = df[["lm", "ticker", "prediction"]].copy()
        s["month"] = s["lm"].astype(str).str[:4] + "-" + s["lm"].astype(str).str[4:]
        return s[["month", "ticker", "prediction"]].sort_values(["month", "ticker"]).reset_index(drop=True)

    self_test = pred[(pred["lm"] >= 202201) & (pred["lm"] <= 202512)]
    forward = pred[pred["lm"] >= FORWARD_FROM]
    assert self_test["lm"].nunique() == 48 and forward["lm"].nunique() == 6
    fmt(forward).to_csv(OUT / "predictions.csv", index=False)

    ic_st = report(self_test, "2022~2025 자체 테스트(공식 기준)")
    ic_fw = report(forward, "2026-01~06 forward(참고)")
    ic_comb = pd.concat([ic_st, ic_fw])
    m_c, t_c = nw_mean_t(ic_comb)
    log(f"[참고: 2022-01~2026-06 합친 54개월] IC 평균 {m_c:.4f} (NW t {t_c:.2f}), IC>0 {np.mean(ic_comb > 0):.1%}")
    ic_comb.rename("ic").to_csv(OUT / "ic_monthly.csv", header=True, index_label="month")
    log(f"예측 행 수: 자체 테스트 {len(self_test):,}, forward {len(forward):,}")
    log(f"출력: {OUT}")


if __name__ == "__main__":
    main()
