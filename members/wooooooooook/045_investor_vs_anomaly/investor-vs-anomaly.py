"""045 투자자 유형별 매매와 고평가·저평가(Misp) 방향 분석 (예측 실험 아님).

설계는 같은 폴더 README.md 참고. 데이터 로드·feature·043 D walk-forward는 044(`long-horizon-flow.py`)를 복사해
수정했다(실험 폴더끼리 import 하지 않음). 2022-01 이후 데이터는 읽지 않는다.

Misp(높을수록 고평가):
  A: vol_12·turnover_1·net_issue_12·rev_1(+), bm·ep·illiq(−) 순위 평균 (7개 중 4개 이상)
  B: 043 D XGBoost 표본외 예측의 부호 반전 (이 스크립트에서 재학습)
투자자 매매: ratio_k = 순매수거래량_k / 상장주식수, past12 = t-11~t 합, next1 = t+1.
분석: (1) Misp 5분위 다음 달 수익률 (2) 유형 × 분위 매매 평균 (3) Q5−Q1 NW t
      (4) 규모 통제: Fama-MacBeth [1, Misp, log_mcap], 시총 상·하위 50% 따로 (5) 그래프.
"""

from pathlib import Path
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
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
MAIN_T = (200812, 202111)  # 라벨 월 2009-01~2021-12 (044 평가 구간과 같은 156개월)
PRE2020_T = (200812, 201911)  # 강건성: 2020~2021(동학개미 시기) 제외
FULL_T = (200101, 202111)  # 강건성 확인 (Misp-A만)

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
    random_state=41,  # 041~044와 같은 시드
    n_jobs=-1,
)
NW_LAG = {"next1": 4, "past12": 12, "ret": 4, "fm_next1": 4, "fm_past12": 12}
N_Q = 5
PAST_MIN = 9  # past12: 12개월 중 최소 관측 달 수
MISP_MIN = 4  # Misp-A: 7개 특성 중 최소 개수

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
TYPE_KO = {"ind": "개인", "inst": "기관합계", "pen": "연기금", "fin": "금융투자", "insu": "보험", "trust": "투신",
           "pe": "사모", "bank": "은행", "ofin": "기타금융", "ocorp": "기타법인", "ofor": "기타외국인", "for": "외국인"}
EXPLOIT_TYPES = ["for", "fin", "trust", "ofin"]  # 논문이 "이용한다"고 지목한 유형 (판정 대상)
PLOT_TYPES = ["ind", "for", "fin", "trust", "pen", "ocorp"]

# Misp-A 구성: (특성, 고평가 방향 부호)
MISP_A_PARTS = {"vol_12": 1, "turnover_1": 1, "net_issue_12": 1, "rev_1": 1, "bm": -1, "ep": -1, "illiq": -1}

JAN_COL = "is_jan"
MKT_COLS = ["mkt_ret_1", "mkt_ret_3", "mkt_ret_12", "mkt_disp"]
REF_043_D_XGB = 0.12402  # 043 outputs/summary.csv D_xgb (Misp-B 재현 비교용)
T_CRIT = 2.0


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------- 데이터 로드 (044와 동일)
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
    flows, netvol = {}, {}
    for k, v in FLOW_TYPES.items():
        d = load_month_folder(tf / v, ["순매수거래대금", "순매수거래량"], months, tickers)
        flows[k], netvol[k] = d["순매수거래대금"], d["순매수거래량"]
    log("fundamental 로드")
    fd = load_month_folder(RAW / "fundamental", ["PER", "PBR", "EPS", "DIV"], months, tickers)

    # ---- 043 D와 같은 종목 feature (순서 유지: Misp-B 재현용)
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

    # ---- 분석 전용 (모델 입력 아님)
    extra = {}
    # 순발행 (042와 같은 정의): log(시총_t / 시총_t-12) − Σ_{t-11..t} log(1+r)
    extra["net_issue_12"] = np.log(mcap_pos / mcap_pos.shift(12)) - logr.rolling(12, min_periods=12).sum()
    for k in FLOW_TYPES:
        ratio = netvol[k] / shares
        if "016880" in ratio.columns and 200705 in ratio.index:
            ratio.loc[200705, "016880"] = np.nan  # raw/README: 감자 직후 불일치 행
        extra[f"past12_{k}"] = ratio.rolling(12, min_periods=PAST_MIN).sum()  # t-11~t
        extra[f"next1_{k}"] = ratio.shift(-1)  # t+1 (분석용, 예측에 쓰지 않음). t ≤ 202111이라 202112까지만 읽음

    for dct in (f, extra):
        for k, w in dct.items():
            assert w.index.equals(months) and w.columns.equals(tickers), k
            dct[k] = w.replace([np.inf, -np.inf], np.nan)

    # 043: 시장 상태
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
    cols = {}
    for dct in (f, extra):
        for k, w in dct.items():
            cols[k] = w.to_numpy()[ii, jj]
    long = pd.concat([long, pd.DataFrame(cols)], axis=1)
    long["ret_next"] = label.to_numpy()[ii, jj]
    return long, list(f.keys()), list(extra.keys()), mkt


def to_rank(df, cols, by):
    g = df.groupby(by)[cols]
    rk = g.rank(method="average")
    n = g.transform("count")
    return (rk - 0.5) / n - 0.5


def build_model_data(long, feat_cols, mkt):
    """043 D와 같은 학습 데이터 (순위 + 결측 플래그 + 1월·시장 상태)."""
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
    cols = feat_cols + list(flags.columns) + [JAN_COL] + MKT_COLS
    return data, cols


# ---------------------------------------------------------------- 통계 함수
def monthly_ic(lm, pred, ret, min_n=20):
    d = pd.DataFrame({"lm": np.asarray(lm), "p": np.asarray(pred, dtype=float), "r": np.asarray(ret, dtype=float)})
    d = d.dropna()
    out = {}
    for k, s in d.groupby("lm"):
        if len(s) < min_n or s["p"].nunique() < 2:
            continue
        out[k] = np.corrcoef(s["p"].rank().to_numpy(), s["r"].rank().to_numpy())[0, 1]
    return pd.Series(out, dtype=float).sort_index()


def nw_mean_t(x, lag):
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


def winsor_bp(s):
    lo, hi = s.quantile(0.01), s.quantile(0.99)
    return s.clip(lo, hi) * 1e4


# ---------------------------------------------------------------- Misp-B: 043 D walk-forward (XGBoost만)
def misp_b(data, cols):
    preds = []
    for Y in EVAL_YEARS:
        lm = data["lm"]
        tr = data[lm <= (Y - 3) * 100 + 12]
        va = data[(lm >= (Y - 2) * 100 + 1) & (lm <= (Y - 1) * 100 + 12)]
        fit = data[lm <= (Y - 1) * 100 + 12]
        te = data[(lm >= Y * 100 + 1) & (lm <= Y * 100 + 12)]
        val = {}
        for d in XGB_DEPTHS:
            m = xgb.XGBRegressor(max_depth=d, n_estimators=XGB_MAX_TREES, early_stopping_rounds=XGB_EARLY_STOP,
                                 eval_metric="rmse", **XGB_PARAMS)
            m.fit(tr[cols], tr["y"], eval_set=[(va[cols], va["y"])], verbose=False)
            val[d] = (monthly_ic(va["lm"], m.predict(va[cols]), va["ret_next"]).mean(), m.best_iteration + 1)
        best_d = max(val, key=lambda k: val[k][0])
        booster = xgb.XGBRegressor(max_depth=best_d, n_estimators=val[best_d][1], **XGB_PARAMS)
        booster.fit(fit[cols], fit["y"])
        out = te[["ym", "ticker", "lm", "ret_next"]].copy()
        out["pred"] = booster.predict(te[cols])
        preds.append(out)
        log(f"  [Misp-B] {Y}: d={best_d} trees={val[best_d][1]} "
            f"IC {monthly_ic(out['lm'], out['pred'], out['ret_next']).mean():.4f}")
    p = pd.concat(preds, ignore_index=True)
    ic = monthly_ic(p["lm"], p["pred"], p["ret_next"]).mean()
    return p[["ym", "ticker", "pred"]], ic


# ---------------------------------------------------------------- 분석
def add_quintile(df, col, by):
    """by 그룹(월, 또는 월×규모) 안에서 col 5분위 (0=저평가 … 4=고평가)."""
    ok = df[col].notna()
    q = pd.Series(np.nan, index=df.index)
    def cut(s):
        if len(s) < N_Q * 4:
            return pd.Series(np.nan, index=s.index)
        return pd.Series(pd.qcut(s.rank(method="first"), N_Q, labels=False), index=s.index).astype(float)

    sub = df[ok]
    keys = [k[ok] for k in by] if isinstance(by, list) else by[ok]
    q[ok] = sub.groupby(keys)[col].transform(cut)
    return q


def quintile_series(df, qcol, val):
    """월 × 분위 평균 (행: ym, 열: 분위 0..4)."""
    d = df[["ym", qcol, val]].dropna()
    return d.groupby(["ym", qcol])[val].mean().unstack()


def fm_coef(df, ycol, xcol, ctrl, lag):
    co = {}
    for ym, s in df[["ym", ycol, xcol, ctrl]].dropna().groupby("ym"):
        if len(s) < 50:
            continue
        X = np.column_stack([np.ones(len(s)), s[xcol].to_numpy(), s[ctrl].to_numpy()])
        beta, *_ = np.linalg.lstsq(X, s[ycol].to_numpy(), rcond=None)
        co[ym] = beta[1]
    co = pd.Series(co)
    m, t = nw_mean_t(co, lag)
    return m, t, len(co)


def analyze(df, misp_name, period_name, rows_q, rows_hl, rows_fm, rows_ret, do_size=True):
    qcol = f"q_{misp_name}"
    mcol = f"misp_{misp_name}"
    df = df.copy()
    df[qcol] = add_quintile(df, mcol, df["ym"])

    # (1) 분위별 다음 달 수익률
    rq = quintile_series(df, qcol, "ret_next")
    m, t = nw_mean_t(rq[N_Q - 1] - rq[0], NW_LAG["ret"])
    rows_ret.append({"misp": misp_name, "period": period_name, **{f"Q{i + 1}": rq[i].mean() for i in range(N_Q)},
                     "Q5_minus_Q1": m, "nw_t": t, "n_months": len(rq)})

    # 규모 구간: 월마다 log_mcap 중앙값 기준, 구간 안에서 분위 다시 나눔
    if do_size:
        med = df.groupby("ym")["log_mcap"].transform("median")
        df["size_half"] = np.where(df["log_mcap"] >= med, "large", "small")
        df[qcol + "_s"] = add_quintile(df, mcol, [df["ym"], df["size_half"]])

    for w in ["past12", "next1"]:
        for k in FLOW_TYPES:
            raw = f"{w}_{k}"
            for metric in ["rank", "bp"]:
                vcol = f"{raw}__{metric}"
                if metric == "rank":
                    df[vcol] = to_rank(df, [raw], df["ym"])[raw]
                else:
                    df[vcol] = df.groupby("ym")[raw].transform(winsor_bp)
                qs = quintile_series(df, qcol, vcol)
                m, t = nw_mean_t(qs[N_Q - 1] - qs[0], NW_LAG[w])
                rows_q.append({"misp": misp_name, "period": period_name, "window": w, "metric": metric, "type": k,
                               "type_ko": TYPE_KO[k], **{f"Q{i + 1}": qs[i].mean() for i in range(N_Q)}})
                rows_hl.append({"misp": misp_name, "period": period_name, "window": w, "metric": metric, "type": k,
                                "type_ko": TYPE_KO[k], "size": "all", "Q5_minus_Q1": m, "nw_t": t,
                                "n_months": len(qs)})
                if do_size and metric == "rank":
                    for half in ["large", "small"]:
                        sub = df[df["size_half"] == half]
                        qs2 = quintile_series(sub, qcol + "_s", vcol)
                        m2, t2 = nw_mean_t(qs2[N_Q - 1] - qs2[0], NW_LAG[w])
                        rows_hl.append({"misp": misp_name, "period": period_name, "window": w, "metric": metric,
                                        "type": k, "type_ko": TYPE_KO[k], "size": half, "Q5_minus_Q1": m2,
                                        "nw_t": t2, "n_months": len(qs2)})
            # (4) Fama-MacBeth: 매매 순위 ~ 1 + Misp 순위 + log_mcap 순위
            m, t, n = fm_coef(df, f"{raw}__rank", "misp_rank", "size_rank", NW_LAG[f"fm_{w}"])
            rows_fm.append({"misp": misp_name, "period": period_name, "window": w, "type": k, "type_ko": TYPE_KO[k],
                            "misp_coef": m, "nw_t": t, "n_months": n})
    return df


# ---------------------------------------------------------------- 그래프
def plot_flow(qdf, path):
    plt.rcParams["font.family"] = "AppleGothic"
    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
    colors = ["#2166ac", "#92c5de", "#9e9e9e", "#f4a582", "#b2182b"]  # Q1 파랑(저평가) → Q3 회색 → Q5 빨강(고평가)  # Q1 파랑(저평가) → Q5 빨강(고평가)
    titles = {"past12": "과거 12개월 순매수 (t-11~t): 누가 사 모았나", "next1": "다음 달 순매수 (t+1): 그다음 누가 샀나"}
    x = np.arange(len(PLOT_TYPES))
    width = 0.16
    for ax, w in zip(axes, ["past12", "next1"]):
        sub = qdf[(qdf["window"] == w)].set_index("type").loc[PLOT_TYPES]
        for i in range(N_Q):
            label = f"Q{i + 1}" + (" (저평가)" if i == 0 else " (고평가)" if i == N_Q - 1 else "")
            ax.bar(x + (i - 2) * width, sub[f"Q{i + 1}"], width, color=colors[i], label=label)
        ax.axhline(0, color="black", lw=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels([TYPE_KO[k] for k in PLOT_TYPES])
        ax.set_title(titles[w])
    axes[0].set_ylabel("순매수 횡단면 순위 평균 (-0.5 ~ 0.5)")
    axes[1].legend(fontsize=8)
    fig.suptitle("Misp(이상현상 종합 점수) 5분위별 투자자 유형 순매수 — KOSPI, 2009~2021")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_return(rdf, path):
    plt.rcParams["font.family"] = "AppleGothic"
    plt.rcParams["axes.unicode_minus"] = False
    sub = rdf[rdf["period"] == "main"].set_index("misp")
    fig, ax = plt.subplots(figsize=(7, 4.5))
    x = np.arange(N_Q)
    names = {"A": "Misp-A (이상현상 종합)", "B": "Misp-B (모델 예측 반전)"}
    for j, mname in enumerate([m for m in ["A", "B"] if m in sub.index]):
        vals = [sub.loc[mname, f"Q{i + 1}"] * 100 for i in range(N_Q)]
        ax.bar(x + (j - 0.5) * 0.38, vals, 0.38, label=names[mname])
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(["Q1\n(저평가)", "Q2", "Q3", "Q4", "Q5\n(고평가)"])
    ax.set_ylabel("다음 달 평균 수익률 (%, 동일가중)")
    ax.set_title("Misp 5분위별 다음 달 수익률 — KOSPI, 2009~2021")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_flow_pct(qdf, hl, path):
    """과거 12개월 순매수를 상장주식 대비 %로 (bp 지표 ÷ 100). 발표용: 막대 길이 = 실제 규모."""
    plt.rcParams["font.family"] = "AppleGothic"
    plt.rcParams["axes.unicode_minus"] = False
    sub = qdf.set_index("type").loc[PLOT_TYPES]
    h = hl.set_index("type")
    fig, ax = plt.subplots(figsize=(11, 5.2))
    colors = ["#2166ac", "#92c5de", "#9e9e9e", "#f4a582", "#b2182b"]  # Q1 파랑(저평가) → Q3 회색 → Q5 빨강(고평가)
    x = np.arange(len(PLOT_TYPES))
    width = 0.16
    for i in range(N_Q):
        label = f"Q{i + 1}" + (" (저평가)" if i == 0 else " (고평가)" if i == N_Q - 1 else "")
        ax.bar(x + (i - 2) * width, sub[f"Q{i + 1}"] / 100, width, color=colors[i], label=label)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(x)
    ticks = []
    for k in PLOT_TYPES:
        t = h.loc[k, "nw_t"]
        star = "**" if abs(t) >= 2.58 else "*" if abs(t) >= T_CRIT else ""
        ticks.append(f"{TYPE_KO[k]}\nQ5-Q1 {h.loc[k, 'Q5_minus_Q1'] / 100:+.2f}%p{star}\n(t {t:+.1f})")
    ax.set_xticklabels(ticks, fontsize=9)
    ax.set_ylabel("12개월 순매수 ÷ 상장주식수 (%)")
    ax.set_title("고평가·저평가 그룹별 투자자 유형 순매수 (과거 12개월) — KOSPI, 2009~2021")
    ax.legend(fontsize=8, ncol=5, loc="lower left")
    fig.text(0.01, 0.005, "월별 상하위 1% winsorize 후 그룹 평균의 156개월 평균. * |t| ≥ 2, ** |t| ≥ 2.58 (Newey-West).",
             fontsize=7, color="gray")
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- 메인
def main():
    OUT.mkdir(exist_ok=True)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)

    long, feat_cols, extra_cols, mkt = build_features()
    log(f"유니버스 행 {len(long):,} (t월 시가총액 있음, t = {FIRST_T}~{LAST_T})")

    # ---- Misp-A
    parts = list(MISP_A_PARTS)
    rk = to_rank(long, parts, long["ym"])
    signed = pd.concat([rk[c] * s for c, s in MISP_A_PARTS.items()], axis=1)
    cnt = signed.notna().sum(axis=1)
    long["misp_A"] = signed.mean(axis=1).where(cnt >= MISP_MIN)
    log(f"Misp-A 계산 비율 {long['misp_A'].notna().mean():.3f}")

    # ---- Misp-B (043 D 재학습)
    log("Misp-B: 043 D walk-forward 재학습")
    data, cols = build_model_data(long, feat_cols, mkt)
    assert len(cols) == 79, len(cols)
    pb, ic_b = misp_b(data, cols)
    repro = "일치" if abs(ic_b - REF_043_D_XGB) < 5e-4 else f"불일치({ic_b:.4f} vs {REF_043_D_XGB})"
    log(f"Misp-B 재현 (043 D XGBoost IC {REF_043_D_XGB}): {repro} ({ic_b:.4f})")
    long = long.merge(pb, on=["ym", "ticker"], how="left")
    long["misp_B"] = -long["pred"]

    long["size_rank"] = to_rank(long, ["log_mcap"], long["ym"])["log_mcap"]

    rows_q, rows_hl, rows_fm, rows_ret = [], [], [], []
    runs = [("A", "main", MAIN_T), ("A", "full", FULL_T), ("A", "pre2020", PRE2020_T), ("B", "main", MAIN_T)]
    for mname, pname, (t0, t1) in runs:
        log(f"분석: Misp-{mname}, {pname} (t {t0}~{t1})")
        df = long[(long["ym"] >= t0) & (long["ym"] <= t1)].copy()
        df["misp_rank"] = to_rank(df, [f"misp_{mname}"], df["ym"])[f"misp_{mname}"]
        analyze(df, mname, pname, rows_q, rows_hl, rows_fm, rows_ret)

    qdf, hl, fm, rdf = map(pd.DataFrame, (rows_q, rows_hl, rows_fm, rows_ret))
    rdf.to_csv(OUT / "misp_return_by_quintile.csv", index=False)
    qdf.to_csv(OUT / "flow_by_quintile.csv", index=False)
    hl.to_csv(OUT / "flow_hl_test.csv", index=False)
    fm.to_csv(OUT / "flow_fama_macbeth.csv", index=False)

    plot_flow(qdf[(qdf["misp"] == "A") & (qdf["period"] == "main") & (qdf["metric"] == "rank")],
              OUT / "fig_flow_by_misp.png")
    plot_return(rdf, OUT / "fig_return_by_misp.png")
    sel = lambda d: (d["misp"] == "A") & (d["period"] == "main") & (d["window"] == "past12") & (d["metric"] == "bp")
    plot_flow_pct(qdf[sel(qdf)], hl[sel(hl) & (hl["size"] == "all")], OUT / "fig_flow_pct_past12.png")

    # ---- 판정 (README "판정 기준", Misp-A·main·순위 지표)
    r_a = rdf[(rdf["misp"] == "A") & (rdf["period"] == "main")].iloc[0]
    valid = (r_a["Q5_minus_Q1"] < 0) and (r_a["nw_t"] <= -T_CRIT)
    base = hl[(hl["misp"] == "A") & (hl["period"] == "main") & (hl["metric"] == "rank") & (hl["size"] == "all")]
    fm_a = fm[(fm["misp"] == "A") & (fm["period"] == "main")]
    ind_hl = base[(base["window"] == "past12") & (base["type"] == "ind")].iloc[0]
    ind_fm = fm_a[(fm_a["window"] == "past12") & (fm_a["type"] == "ind")].iloc[0]
    creates = (ind_hl["Q5_minus_Q1"] > 0 and ind_hl["nw_t"] >= T_CRIT
               and ind_fm["misp_coef"] > 0 and ind_fm["nw_t"] >= T_CRIT)
    nx = base[base["window"] == "next1"].set_index("type")
    exploit = [k for k in EXPLOIT_TYPES if nx.loc[k, "Q5_minus_Q1"] < 0 and nx.loc[k, "nw_t"] <= -T_CRIT]
    exploit_other = [k for k in FLOW_TYPES if k not in EXPLOIT_TYPES and k != "ind"
                     and nx.loc[k, "Q5_minus_Q1"] < 0 and nx.loc[k, "nw_t"] <= -T_CRIT]

    # ---- 출력
    def show(title, d):
        print(f"\n{title}", flush=True)
        print(d.round(4).to_string(index=False), flush=True)

    log("===== 결과 =====")
    show("(1) Misp 5분위별 다음 달 수익률 (동일가중)", rdf)
    for mname, pname in [("A", "main"), ("B", "main"), ("A", "full"), ("A", "pre2020")]:
        for w in ["past12", "next1"]:
            sub = qdf[(qdf["misp"] == mname) & (qdf["period"] == pname) & (qdf["window"] == w) & (qdf["metric"] == "rank")]
            h = hl[(hl["misp"] == mname) & (hl["period"] == pname) & (hl["window"] == w) & (hl["metric"] == "rank")]
            h = h.pivot(index="type", columns="size", values=["Q5_minus_Q1", "nw_t"])
            h.columns = [f"{a}_{b}" for a, b in h.columns]
            f_ = fm[(fm["misp"] == mname) & (fm["period"] == pname) & (fm["window"] == w)].set_index("type")
            tab = sub.set_index("type")[["type_ko"] + [f"Q{i + 1}" for i in range(N_Q)]].join(h).join(
                f_[["misp_coef", "nw_t"]].rename(columns={"misp_coef": "fm_coef", "nw_t": "fm_t"}))
            show(f"(2)(3)(4) Misp-{mname} {pname} {w} — 순매수 순위 분위 평균, Q5−Q1(전체/대형/소형), FM(규모 통제)",
                 tab.reset_index())
    for pname in ["main", "pre2020"]:
        sub = qdf[(qdf["misp"] == "A") & (qdf["period"] == pname) & (qdf["window"] == "past12") & (qdf["metric"] == "bp")]
        h = hl[(hl["misp"] == "A") & (hl["period"] == pname) & (hl["window"] == "past12") & (hl["metric"] == "bp")
               & (hl["size"] == "all")].set_index("type")[["Q5_minus_Q1", "nw_t"]]
        tab = sub.set_index("type")[["type_ko"] + [f"Q{i + 1}" for i in range(N_Q)]].join(h)
        tab[[f"Q{i + 1}" for i in range(N_Q)] + ["Q5_minus_Q1"]] /= 100  # bp → %
        show(f"Misp-A {pname} past12 — 상장주식 대비 순매수 % (winsorize 1%), Q5−Q1 %p", tab.reset_index())
    log(f"Misp-B 재현: {repro} ({ic_b:.4f})")
    log(f"판정 ① 점수 타당성 (Q5−Q1 수익률 < 0, t ≤ −{T_CRIT}): {'확인' if valid else '확인 안 됨'} "
        f"({r_a['Q5_minus_Q1'] * 100:.2f}%/월, t {r_a['nw_t']:.2f})")
    log(f"판정 ② 개인이 만든다 (past12 Q5−Q1 > 0 t ≥ {T_CRIT}, FM 계수 > 0 t ≥ {T_CRIT}): "
        f"{'확인' if creates else '확인 안 됨'} (Q5−Q1 {ind_hl['Q5_minus_Q1']:+.4f} t {ind_hl['nw_t']:.2f}, "
        f"FM {ind_fm['misp_coef']:+.4f} t {ind_fm['nw_t']:.2f})")
    log(f"판정 ③ 이용한다 (next1 Q5−Q1 < 0, t ≤ −{T_CRIT}) — 논문 지목 유형 {len(exploit)}/{len(EXPLOIT_TYPES)}: "
        f"{', '.join(TYPE_KO[k] for k in exploit) or '없음'} | 그 밖의 유형(참고): "
        f"{', '.join(TYPE_KO[k] for k in exploit_other) or '없음'}")
    log(f"출력: {OUT}")


if __name__ == "__main__":
    main()
