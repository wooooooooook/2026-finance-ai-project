"""046 기타법인 순매수는 "회사가 자기 주가를 안다"는 신호인가 (분석 실험, 모델 학습 없음).

설계는 같은 폴더 README.md 참고. 데이터 로드·feature 정의는 045(`investor-vs-anomaly.py`)를 복사해 수정했다
(실험 폴더끼리 import 하지 않음). 2022-01 이후 데이터는 읽지 않는다.

신호: <k>_1 / _3 / _12 = 순매수거래량_k ÷ 상장주식수의 t / t-2~t / t-11~t 합 (k = ocorp, 비교: ind, for, fin)
평가: fwd_h = t+1~t+h 누적수익률 (h = 1, 3, 6, 12)
분석: (1) 예측 기간별 IC·5분위 롱숏 (2) 통제 9개 Fama-MacBeth (3) 타이밍 (4) 나눠 보기 (5) 비교 유형 (6) 그래프
"""

from pathlib import Path
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ---------------------------------------------------------------- 설정
EXP_DIR = Path(__file__).resolve().parent
ROOT = EXP_DIR.parents[2]
RAW = ROOT / "raw"
OUT = EXP_DIR / "outputs"

EXCLUDE = {"004730", "217590"}
LAST_FILE_YM = 202112
FIRST_T, LAST_T = 200101, 202111
PERIODS = {"main": 200812, "full": 200101}  # 시작 t. 끝은 fwd_h가 있는 마지막 달(t+h ≤ 2021-12)

HORIZONS = [1, 3, 6, 12]
CUM_MONTHS = 12  # 누적수익률 곡선 길이
N_Q = 5
FLOW12_MIN = 9
SIGNALS = ["1", "3", "12"]
MAIN_SIGNAL = "3"  # 판정 대표 신호 (README)

TYPES = {"ocorp": "net_other_corporation", "ind": "net_individual", "for": "net_foreign", "fin": "net_financial_investment"}
TYPE_KO = {"ocorp": "기타법인", "ind": "개인", "for": "외국인", "fin": "금융투자"}
CONTROLS = ["log_mcap", "bm", "ep", "vol_12", "turnover_1", "illiq", "rev_1", "mom_12_2", "net_issue_12"]
T_CRIT = 2.0
TIMING_LOSER_Q = 0.3  # 3(b): rev_1 하위 30%


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def nw_lag(h):
    return max(4, h)


# ---------------------------------------------------------------- 데이터 로드 (045와 동일)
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


# ---------------------------------------------------------------- 데이터
def build_long():
    log("returns 로드")
    ret = load_returns("adjusted_monthly_return")
    mcap = load_returns("raw_month_end_market_cap").reindex_like(ret)
    months, tickers = ret.index, ret.columns
    assert list(months) == sorted(months) and len(months) == 264, "월 인덱스가 2000-01~2021-12 연속이 아님"

    tf = RAW / "trading_flow"
    log("trading_flow 로드")
    pc = load_month_folder(tf / "price_change", ["거래대금"], months, tickers)
    fhd = load_month_folder(tf / "foreign_holding", ["상장주식수"], months, tickers)
    netvol = {k: load_month_folder(tf / v, ["순매수거래량"], months, tickers)["순매수거래량"] for k, v in TYPES.items()}
    log("fundamental 로드")
    fd = load_month_folder(RAW / "fundamental", ["PER", "PBR"], months, tickers)

    w = {}
    r = ret
    logr = np.log1p(r.where(r > -1))
    mcap_pos = mcap.where(mcap > 0)
    tv = pc["거래대금"]
    # 통제 변수 (041~045와 같은 정의)
    w["log_mcap"] = np.log(mcap_pos)
    pbr = null_all_zero_months(fd["PBR"], "PBR")
    per = null_all_zero_months(fd["PER"], "PER")
    w["bm"] = 1.0 / pbr.where(pbr > 0)
    w["ep"] = 1.0 / per.where(per > 0)
    w["vol_12"] = r.rolling(12, min_periods=8).std()
    w["turnover_1"] = tv / mcap_pos
    w["illiq"] = r.abs() / tv.where(tv > 0)
    w["rev_1"] = r
    w["mom_12_2"] = np.expm1(logr.shift(1).rolling(11, min_periods=8).sum())
    w["net_issue_12"] = np.log(mcap_pos / mcap_pos.shift(12)) - logr.rolling(12, min_periods=12).sum()
    # 신호
    shares = fhd["상장주식수"].where(fhd["상장주식수"] > 0)
    for k in TYPES:
        ratio = netvol[k] / shares
        if "016880" in ratio.columns and 200705 in ratio.index:
            ratio.loc[200705, "016880"] = np.nan  # raw/README: 감자 직후 불일치 행
        w[f"{k}_1"] = ratio
        w[f"{k}_3"] = ratio.rolling(3, min_periods=3).sum()
        w[f"{k}_12"] = ratio.rolling(12, min_periods=FLOW12_MIN).sum()
    # 미래 누적수익률 fwd_h (t+1 ~ t+h, 모두 있어야 함). 2021-12 이후 데이터는 없으므로 자동으로 NaN
    for h in range(1, CUM_MONTHS + 1):
        s = sum(logr.shift(-j) for j in range(1, h + 1))
        w[f"fwd_{h}"] = np.expm1(s)

    for k, v in w.items():
        assert v.index.equals(months) and v.columns.equals(tickers), k
        w[k] = v.replace([np.inf, -np.inf], np.nan)

    m_arr = months.to_numpy()
    in_range = (m_arr >= FIRST_T) & (m_arr <= LAST_T)
    mask = mcap_pos.notna().to_numpy() & in_range[:, None]
    ii, jj = np.nonzero(mask)
    long = pd.DataFrame({"ym": m_arr[ii], "ticker": tickers.to_numpy()[jj]})
    long = pd.concat([long, pd.DataFrame({k: v.to_numpy()[ii, jj] for k, v in w.items()})], axis=1)
    return long


def to_rank(df, cols, by):
    g = df.groupby(by)[cols]
    rk = g.rank(method="average")
    n = g.transform("count")
    return (rk - 0.5) / n - 0.5


# ---------------------------------------------------------------- 통계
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


def monthly_spearman(df, a, b, min_n=30):
    out = {}
    for ym, s in df[["ym", a, b]].dropna().groupby("ym"):
        if len(s) < min_n or s[a].nunique() < 2:
            continue
        out[ym] = np.corrcoef(s[a].rank().to_numpy(), s[b].rank().to_numpy())[0, 1]
    return pd.Series(out, dtype=float).sort_index()


def quintile_means(df, sig, vals, min_n=N_Q * 4):
    """월별 sig 5분위(0..4) × vals 평균. 반환: {val: DataFrame(ym × 분위)}."""
    d = df[["ym", sig] + vals].dropna(subset=[sig])
    d = d[d.groupby("ym")[sig].transform("count") >= min_n].copy()
    d["q"] = d.groupby("ym")[sig].transform(lambda s: pd.qcut(s.rank(method="first"), N_Q, labels=False))
    return {v: d.groupby(["ym", "q"])[v].mean().unstack() for v in vals}


def fm_coef(df, ycol, xcol, ctrls, lag, min_n=50):
    co = {}
    d = df[["ym", ycol, xcol] + ctrls].dropna(subset=[ycol, xcol])
    for ym, s in d.groupby("ym"):
        if len(s) < min_n:
            continue
        X = np.column_stack([np.ones(len(s)), s[xcol].to_numpy(), s[ctrls].fillna(0.0).to_numpy()])
        beta, *_ = np.linalg.lstsq(X, s[ycol].to_numpy(), rcond=None)
        co[ym] = beta[1]
    co = pd.Series(co, dtype=float)
    m, t = nw_mean_t(co, lag)
    return m, t, len(co)


# ---------------------------------------------------------------- 분석
def run_period(long, pname, t0):
    df = long[long["ym"] >= t0].copy()
    sig_cols = [f"{k}_{s}" for k in TYPES for s in SIGNALS]
    rk = to_rank(df, sig_cols + CONTROLS, df["ym"])
    for c in sig_cols + CONTROLS:
        df[f"r_{c}"] = rk[c]
    for h in HORIZONS:
        df[f"r_fwd_{h}"] = to_rank(df, [f"fwd_{h}"], df["ym"])[f"fwd_{h}"]

    rows_ic, rows_q, rows_fm = [], [], []
    for k in TYPES:
        for s in SIGNALS:
            sig = f"{k}_{s}"
            qm = quintile_means(df, sig, [f"fwd_{h}" for h in HORIZONS])
            for h in HORIZONS:
                lag = nw_lag(h)
                ic = monthly_spearman(df, sig, f"fwd_{h}")
                m, t = nw_mean_t(ic, lag)
                q = qm[f"fwd_{h}"].dropna()
                ls_m, ls_t = nw_mean_t(q[N_Q - 1] - q[0], lag)
                rows_ic.append({"period": pname, "type": k, "type_ko": TYPE_KO[k], "signal": sig, "h": h,
                                "ic_mean": m, "ic_nw_t": t, "n_months": len(ic), "ls_q5_q1": ls_m, "ls_nw_t": ls_t})
                rows_q.append({"period": pname, "type": k, "signal": sig, "h": h,
                               **{f"Q{i + 1}": q[i].mean() for i in range(N_Q)}})
            for h in HORIZONS:
                m, t, n = fm_coef(df, f"r_fwd_{h}", f"r_{sig}", [f"r_{c}" for c in CONTROLS], nw_lag(h))
                rows_fm.append({"period": pname, "type": k, "type_ko": TYPE_KO[k], "signal": sig, "h": h,
                                "coef": m, "nw_t": t, "n_months": n})

    # (3) 타이밍
    rows_tm = []
    for k in TYPES:
        sig = f"{k}_1"
        for past in ["rev_1", "mom_12_2"]:
            c = monthly_spearman(df, sig, past)
            m, t = nw_mean_t(c, 4)
            rows_tm.append({"period": pname, "type": k, "type_ko": TYPE_KO[k], "test": f"corr({sig}, {past})",
                            "value": m, "nw_t": t, "n_months": len(c)})
        # (b) 이번 달 많이 떨어진 종목(rev_1 하위 30%) 안에서 sig 상위 1/3 − 하위 1/3의 이후 수익률
        d = df[["ym", "rev_1", sig, "fwd_1", "fwd_6"]].dropna(subset=["rev_1", sig])
        cut = d.groupby("ym")["rev_1"].transform(lambda s: s.quantile(TIMING_LOSER_Q))
        d = d[d["rev_1"] <= cut].copy()
        d = d[d.groupby("ym")[sig].transform("count") >= 30]
        d["t3"] = d.groupby("ym")[sig].transform(lambda s: pd.qcut(s.rank(method="first"), 3, labels=False))
        for h in [1, 6]:
            g = d.groupby(["ym", "t3"])[f"fwd_{h}"].mean().unstack().dropna()
            m, t = nw_mean_t(g[2] - g[0], nw_lag(h))
            rows_tm.append({"period": pname, "type": k, "type_ko": TYPE_KO[k],
                            "test": f"하락 종목 중 {sig} 상위1/3 − 하위1/3, fwd_{h}",
                            "value": m, "nw_t": t, "n_months": len(g)})

    # (4) 나눠 보기 (대표 신호, h = 1·6) + 연도별 + 커버리지
    rows_sp = []
    for k in TYPES:
        sig = f"{k}_{MAIN_SIGNAL}"
        for split, col in [("bm", "bm"), ("size", "log_mcap")]:
            med = df.groupby("ym")[col].transform("median")
            for half, sel in [("high", df[col] >= med), ("low", df[col] < med)]:
                sub = df[sel]
                for h in [1, 6]:
                    ic = monthly_spearman(sub, sig, f"fwd_{h}")
                    m, t = nw_mean_t(ic, nw_lag(h))
                    rows_sp.append({"period": pname, "type": k, "signal": sig, "split": f"{split}_{half}", "h": h,
                                    "ic_mean": m, "ic_nw_t": t, "n_months": len(ic)})
        ic = monthly_spearman(df, sig, "fwd_1")
        for yr, g in ic.groupby(ic.index // 100):
            rows_sp.append({"period": pname, "type": k, "signal": sig, "split": f"year_{yr}", "h": 1,
                            "ic_mean": g.mean(), "ic_nw_t": np.nan, "n_months": len(g)})
    cov = df.groupby(df["ym"] // 100).agg(n=("ocorp_1", "size"), has=("ocorp_1", lambda s: s.notna().mean()),
                                         nonzero=("ocorp_1", lambda s: (s.fillna(0) != 0).mean()))
    return (pd.DataFrame(rows_ic), pd.DataFrame(rows_q), pd.DataFrame(rows_fm), pd.DataFrame(rows_tm),
            pd.DataFrame(rows_sp), cov, df)


# ---------------------------------------------------------------- 그래프
def setup_font():
    plt.rcParams["font.family"] = "AppleGothic"
    plt.rcParams["axes.unicode_minus"] = False


def plot_horizon_ic(ic, path):
    setup_font()
    sub = ic[(ic["period"] == "main") & (ic["signal"].str.endswith(f"_{MAIN_SIGNAL}"))]
    fig, ax = plt.subplots(figsize=(9, 4.8))
    x = np.arange(len(HORIZONS))
    width = 0.2
    colors = {"ocorp": "#d62728", "ind": "#1f77b4", "for": "#2ca02c", "fin": "#9467bd"}
    for j, k in enumerate(TYPES):
        s = sub[sub["type"] == k].set_index("h").loc[HORIZONS]
        bars = ax.bar(x + (j - 1.5) * width, s["ic_mean"], width, label=TYPE_KO[k], color=colors[k])
        for b, t in zip(bars, s["ic_nw_t"]):
            star = "**" if abs(t) >= 2.58 else "*" if abs(t) >= T_CRIT else ""
            if star:
                y = b.get_height()
                ax.text(b.get_x() + b.get_width() / 2, y + (0.001 if y >= 0 else -0.003), star,
                        ha="center", fontsize=9)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{h}개월 뒤" for h in HORIZONS])
    ax.set_ylabel("순위 IC (Spearman, 월 평균)")
    ax.set_title("최근 3개월 순매수가 이후 누적수익률을 얼마나 예측하나 — KOSPI, 2009~2021")
    ax.legend(fontsize=9)
    fig.text(0.01, 0.005, "* |t| ≥ 2, ** |t| ≥ 2.58 (Newey-West, lag = max(4, 예측 기간))", fontsize=7, color="gray")
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_cumret(df, path):
    """기타법인 대표 신호 5분위별 이후 1~12개월 누적수익률 (fwd_12가 있는 같은 표본)."""
    setup_font()
    sig = f"ocorp_{MAIN_SIGNAL}"
    d = df[df["fwd_12"].notna()]
    qm = quintile_means(d, sig, [f"fwd_{h}" for h in range(1, CUM_MONTHS + 1)])
    fig, ax = plt.subplots(figsize=(8, 4.8))
    colors = ["#b2182b", "#f4a582", "#9e9e9e", "#92c5de", "#2166ac"]  # Q1(가장 많이 판) 빨강 → Q3 회색 → Q5(가장 많이 산) 파랑
    for i in range(N_Q):
        ys = [0] + [qm[f"fwd_{h}"][i].mean() * 100 for h in range(1, CUM_MONTHS + 1)]
        label = f"Q{i + 1}" + (" (기타법인 순매도 최다)" if i == 0 else " (순매수 최다)" if i == N_Q - 1 else "")
        ax.plot(range(CUM_MONTHS + 1), ys, marker="o", ms=3, color=colors[i], label=label)
    ax.set_xlabel("기준 월 이후 개월 수")
    ax.set_ylabel("평균 누적수익률 (%, 동일가중)")
    ax.set_title("기타법인 최근 3개월 순매수 5분위별 이후 누적수익률 — KOSPI, 2009~2020")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- 메인
def main():
    OUT.mkdir(exist_ok=True)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)

    long = build_long()
    log(f"유니버스 행 {len(long):,} (t월 시가총액 있음, t = {FIRST_T}~{LAST_T})")

    res = {}
    for pname, t0 in PERIODS.items():
        log(f"분석: {pname} (t ≥ {t0})")
        res[pname] = run_period(long, pname, t0)
    ic, qd, fm, tm, sp = (pd.concat([res[p][i] for p in PERIODS], ignore_index=True) for i in range(5))
    cov = res["main"][5]
    ic.to_csv(OUT / "horizon_ic.csv", index=False)
    qd.to_csv(OUT / "quintile_fwd.csv", index=False)
    fm.to_csv(OUT / "fama_macbeth.csv", index=False)
    tm.to_csv(OUT / "timing.csv", index=False)
    sp.to_csv(OUT / "split_ic.csv", index=False)
    cov.to_csv(OUT / "ocorp_coverage.csv", index_label="year")

    plot_horizon_ic(ic, OUT / "fig_horizon_ic.png")
    plot_cumret(res["main"][6], OUT / "fig_ocorp_quintile_cumret.png")

    # ---- 판정 (README, ocorp_3, main)
    sig = f"ocorp_{MAIN_SIGNAL}"
    icm = ic[(ic["period"] == "main") & (ic["signal"] == sig)].set_index("h")
    fmm = fm[(fm["period"] == "main") & (fm["signal"] == sig)].set_index("h")
    tmm = tm[(tm["period"] == "main") & (tm["type"] == "ocorp")].set_index("test")
    long_ok = icm.loc[6, "ic_mean"] > 0 and icm.loc[6, "ic_nw_t"] >= T_CRIT
    ctrl_ok = all(fmm.loc[h, "coef"] > 0 and fmm.loc[h, "nw_t"] >= T_CRIT for h in [1, 6])
    corr_row = tmm.loc["corr(ocorp_1, rev_1)"]
    rb_row = tmm.loc["하락 종목 중 ocorp_1 상위1/3 − 하위1/3, fwd_6"]
    timing_ok = (corr_row["value"] < 0 and corr_row["nw_t"] <= -T_CRIT
                 and rb_row["value"] > 0 and rb_row["nw_t"] >= T_CRIT)

    def show(title, d):
        print(f"\n{title}", flush=True)
        print(d.round(4).to_string(index=False), flush=True)

    log("===== 결과 (main: t 2008-12~, t+h ≤ 2021-12) =====")
    piv = ic[ic["period"] == "main"].assign(
        cell=lambda d: d["ic_mean"].map("{:+.4f}".format) + " (" + d["ic_nw_t"].map("{:+.1f}".format) + ")")
    show("(1) 예측 기간별 IC (NW t)", piv.pivot(index="signal", columns="h", values="cell").reset_index())
    piv = ic[ic["period"] == "main"].assign(
        cell=lambda d: (d["ls_q5_q1"] * 100).map("{:+.2f}%".format) + " (" + d["ls_nw_t"].map("{:+.1f}".format) + ")")
    show("(1) 5분위 롱숏 Q5−Q1 누적수익률 (NW t)", piv.pivot(index="signal", columns="h", values="cell").reset_index())
    piv = fm[fm["period"] == "main"].assign(
        cell=lambda d: d["coef"].map("{:+.4f}".format) + " (" + d["nw_t"].map("{:+.1f}".format) + ")")
    show("(2) 통제 9개 Fama-MacBeth 신호 계수 (NW t)", piv.pivot(index="signal", columns="h", values="cell").reset_index())
    show("(3) 타이밍", tm[tm["period"] == "main"][["type_ko", "test", "value", "nw_t", "n_months"]])
    spm = sp[(sp["period"] == "main") & ~sp["split"].str.startswith("year")]
    show("(4) 나눠 보기 (대표 신호 _3)", spm[["type", "split", "h", "ic_mean", "ic_nw_t"]])
    yr = sp[(sp["period"] == "main") & sp["split"].str.startswith("year") & (sp["type"] == "ocorp")]
    show("(4) 연도별 IC (ocorp_3, h = 1)", yr[["split", "ic_mean", "n_months"]])
    show("(5) 기타법인 거래 커버리지 (연도별: 표본 수, 값 있음 비율, 0이 아닌 비율)", cov.reset_index())
    piv = ic[(ic["period"] == "full")].assign(
        cell=lambda d: d["ic_mean"].map("{:+.4f}".format) + " (" + d["ic_nw_t"].map("{:+.1f}".format) + ")")
    show("강건성: 2001~2021 예측 기간별 IC", piv.pivot(index="signal", columns="h", values="cell").reset_index())

    log(f"판정 ① 효과가 길게 간다 ({sig}, h=6 IC > 0, t ≥ {T_CRIT}): {'확인' if long_ok else '확인 안 됨'} "
        f"(IC {icm.loc[6, 'ic_mean']:+.4f}, t {icm.loc[6, 'ic_nw_t']:.2f})")
    log(f"판정 ② 이상현상으로 설명 안 됨 (통제 9개 FM h=1·6 계수 > 0, t ≥ {T_CRIT}): {'확인' if ctrl_ok else '확인 안 됨'} "
        f"(h=1 t {fmm.loc[1, 'nw_t']:.2f}, h=6 t {fmm.loc[6, 'nw_t']:.2f})")
    log(f"판정 ③ 쌀 때 산다 (rev_1 상관 < 0 t ≤ −{T_CRIT}, 하락 종목 중 상위−하위 fwd_6 > 0 t ≥ {T_CRIT}): "
        f"{'확인' if timing_ok else '확인 안 됨'} (상관 {corr_row['value']:+.4f} t {corr_row['nw_t']:.2f}, "
        f"fwd_6 차이 {rb_row['value'] * 100:+.2f}% t {rb_row['nw_t']:.2f})")
    log(f"출력: {OUT}")


if __name__ == "__main__":
    main()
