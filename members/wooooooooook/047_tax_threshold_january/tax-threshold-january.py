"""047 대주주 양도세 기준 변화와 1월 효과 (분석 실험, 모델 학습 없음).

설계는 같은 폴더 README.md 참고. 데이터 로드는 046을 복사해 수정했다(실험 폴더끼리 import 하지 않음).
2022-01 이후 데이터는 읽지 않는다.

월별 스프레드(동일가중, 하위 30% − 상위 30%, 정렬은 직전 월 값):
  smb: 시가총액 / rev: 전월 수익률 / indsell: 전월 개인 순매수거래량 ÷ 상장주식수
1월 효과 J_x(Y) = Y년 1월 스프레드 − Y년 2~12월 평균
12월 개인 매도 강도 D(Y) = (Y−1)년 12월 개인 순매수 − (Y−1)년 1~11월 평균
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
YEARS = range(2001, 2022)  # 1월 Y
Q = 0.3  # 하위·상위 30%
POST_START = 2014  # 기준 하향 이후 (2014~2021) vs 100억 시기 (2001~2013)
T_CRIT = 2.0

# 1월 Y → 그 직전 12월 말 판정에 적용되는 KOSPI 대주주 기준 (억 원). README 참고(세법 원문 확인 필요)
def threshold_main(y):
    if y <= 2013:
        return 100
    if y <= 2015:
        return 50
    if y <= 2017:
        return 25
    if y <= 2019:
        return 15
    return 10


def threshold_alt(y):  # 강건성: 2013년 1월을 50억 원 구간으로
    return 50 if y == 2013 else threshold_main(y)


SPREADS = ["smb", "rev", "indsell"]
DCOLS = ["D_eq", "D_eq_small", "D_eq_large", "D_val"]


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------- 데이터 로드 (046과 동일)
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


# ---------------------------------------------------------------- 계산
def spread(sort_w, ret):
    """월별: sort_w(같은 행 = 정렬 기준, 이미 직전 월 값으로 맞춤) 하위 Q − 상위 Q의 ret 동일가중 평균."""
    out = {}
    for m in ret.index:
        s, r = sort_w.loc[m], ret.loc[m]
        ok = s.notna() & r.notna()
        if ok.sum() < 50:
            continue
        s, r = s[ok], r[ok]
        lo, hi = s.quantile(Q), s.quantile(1 - Q)
        out[m] = r[s <= lo].mean() - r[s >= hi].mean()
    return pd.Series(out, dtype=float)


def winsor_mean(row):
    v = row.dropna()
    if len(v) < 50:
        return np.nan
    return v.clip(v.quantile(0.01), v.quantile(0.99)).mean()


def t_mean(x):
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    if len(x) < 3:
        return np.nan, np.nan
    return x.mean(), x.mean() / (x.std(ddof=1) / np.sqrt(len(x)))


def welch(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    a, b = a[~np.isnan(a)], b[~np.isnan(b)]
    d = a.mean() - b.mean()
    se = np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    return d, d / se


def ols_slope(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = ~np.isnan(x) & ~np.isnan(y)
    x, y = x[ok], y[ok]
    X = np.column_stack([np.ones(len(x)), x])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    s2 = resid @ resid / (len(y) - 2)
    se = np.sqrt(s2 * np.linalg.inv(X.T @ X)[1, 1])
    return beta[1], beta[1] / se


# ---------------------------------------------------------------- 그래프
def plot_bars_with_threshold(df, col, ylabel, title, path, scale=1.0, note=""):
    plt.rcParams["font.family"] = "AppleGothic"
    plt.rcParams["axes.unicode_minus"] = False
    fig, ax = plt.subplots(figsize=(11, 5.4))
    years = df.index.to_numpy()
    vals = df[col].to_numpy() * scale
    colors = ["#9e9e9e" if y < POST_START else "#2166ac" for y in years]
    ax.bar(years, vals, color=colors, width=0.7)
    ax.axhline(0, color="black", lw=0.8)
    for label, sel, c in [("2001~2013 평균 (100억 원)", years < POST_START, "#616161"),
                          (f"{POST_START}~2021 평균 (50억→10억 원)", years >= POST_START, "#2166ac")]:
        m = np.nanmean(vals[sel])
        ax.hlines(m, years[sel].min() - 0.4, years[sel].max() + 0.4, colors=c, linestyles="--", lw=1.5, label=f"{label}: {m:+.2f}")
    ax.set_xticks(years)
    ax.set_xticklabels([str(y) for y in years], rotation=45, fontsize=8)
    ax.set_ylabel(ylabel)
    ax2 = ax.twinx()
    ax2.step(years, [threshold_main(y) for y in years], where="mid", color="#d62728", lw=2, label="대주주 기준 (억 원)")
    ax2.set_yscale("log")
    ax2.set_yticks([10, 15, 25, 50, 100])
    ax2.set_yticklabels(["10억", "15억", "25억", "50억", "100억"])
    ax2.set_ylabel("대주주 기준 (12월 말 판정)", color="#d62728")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3, frameon=False)
    ax.set_title(title)
    if note:
        fig.text(0.01, 0.005, note, fontsize=7, color="gray")
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- 메인
def main():
    OUT.mkdir(exist_ok=True)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)

    log("데이터 로드")
    ret = load_returns("adjusted_monthly_return")
    mcap = load_returns("raw_month_end_market_cap").reindex_like(ret)
    months, tickers = ret.index, ret.columns
    tf = RAW / "trading_flow"
    ind = load_month_folder(tf / "net_individual", ["순매수거래량", "순매수거래대금"], months, tickers)
    shares = load_month_folder(tf / "foreign_holding", ["상장주식수"], months, tickers)["상장주식수"]
    shares = shares.where(shares > 0)

    mcap_pos = mcap.where(mcap > 0)
    ind_ratio = (ind["순매수거래량"] / shares).replace([np.inf, -np.inf], np.nan).where(mcap_pos.notna())
    log(f"개인 순매수 커버리지(시총 있는 셀 중): {ind_ratio.notna().sum().sum() / mcap_pos.notna().sum().sum():.3f}")

    # ---- 월별 스프레드 (정렬은 직전 월 값)
    r_univ = ret.where(mcap_pos.shift(1).notna())
    log("월별 스프레드 계산")
    sp = pd.DataFrame({
        "smb": spread(mcap_pos.shift(1), r_univ),
        "rev": spread(ret.shift(1), r_univ),
        "indsell": spread(ind_ratio.shift(1), r_univ),
    })
    # ---- 월별 개인 순매수 지표 (그 달 값)
    small = mcap_pos.shift(1).le(mcap_pos.shift(1).median(axis=1), axis=0)
    mf = pd.DataFrame({
        "ind_eq": ind_ratio.apply(winsor_mean, axis=1) * 1e4,
        "ind_eq_small": ind_ratio.where(small).apply(winsor_mean, axis=1) * 1e4,
        "ind_eq_large": ind_ratio.where(~small & mcap_pos.shift(1).notna()).apply(winsor_mean, axis=1) * 1e4,
        "ind_val": ind["순매수거래대금"].where(mcap_pos.notna()).sum(axis=1, min_count=50)
                   / mcap_pos.sum(axis=1) * 1e4,
    })
    monthly = sp.join(mf, how="outer")
    monthly.to_csv(OUT / "monthly_spreads.csv", index_label="ym")

    # ---- 연도별 1월 효과와 12월 개인 매도 강도
    rows = []
    for y in YEARS:
        row = {"year": y, "threshold": threshold_main(y), "threshold_alt": threshold_alt(y)}
        rest = [y * 100 + m for m in range(2, 13)]
        for c in SPREADS:
            jan = sp[c].get(y * 100 + 1, np.nan)
            row[f"jan_{c}"] = jan
            row[f"J_{c}"] = jan - sp[c].reindex(rest).mean()
        prev_rest = [(y - 1) * 100 + m for m in range(1, 12)]
        dec = (y - 1) * 100 + 12
        for dcol, src in zip(DCOLS, ["ind_eq", "ind_eq_small", "ind_eq_large", "ind_val"]):
            row[f"dec_{src}"] = mf[src].get(dec, np.nan)
            row[dcol] = mf[src].get(dec, np.nan) - mf[src].reindex(prev_rest).mean()
        rows.append(row)
    jy = pd.DataFrame(rows).set_index("year")
    jy.to_csv(OUT / "january_by_year.csv")

    # ---- 검정
    test_rows = []
    for mapping, tcol in [("main", "threshold"), ("alt_2013_50억", "threshold_alt")]:
        post = jy.index >= POST_START if mapping == "main" else jy[tcol] < 100
        for c in [f"J_{s}" for s in SPREADS] + DCOLS:
            m_all, t_all = t_mean(jy[c])
            d, t_d = welch(jy.loc[post, c], jy.loc[~post, c])
            sl, t_sl = ols_slope(np.log10(jy[tcol]), jy[c])
            test_rows.append({"mapping": mapping, "measure": c, "mean_all": m_all, "t_all": t_all,
                              "mean_pre": jy.loc[~post, c].mean(), "mean_post": jy.loc[post, c].mean(),
                              "n_pre": int((~post).sum()), "n_post": int(post.sum()),
                              "post_minus_pre": d, "t_diff": t_d, "slope_log10_threshold": sl, "t_slope": t_sl})
    tests = pd.DataFrame(test_rows)
    tests.to_csv(OUT / "tests.csv", index=False)

    reg = jy.groupby("threshold")[[f"J_{s}" for s in SPREADS] + DCOLS].agg(["mean", "count"])
    reg.columns = [f"{a}_{b}" for a, b in reg.columns]
    reg = reg.sort_index(ascending=False)
    reg.to_csv(OUT / "regime_summary.csv")

    # ---- 그래프
    plot_bars_with_threshold(jy, "J_smb", "1월 효과: 소형-대형 (1월 - 2~12월 평균, %p)",
                             "연도별 소형주 1월 효과와 대주주 양도세 기준 — KOSPI, 2001~2021",
                             OUT / "fig_january_effect_threshold.png", scale=100,
                             note="소형 = 전월 말 시총 하위 30%, 대형 = 상위 30%, 동일가중. 기준 금액의 연도 대응은 세법 적용 시점으로 추정.")
    plot_bars_with_threshold(jy, "D_eq", "12월 개인 순매수 - 1~11월 평균 (bp)",
                             "직전 12월 개인 순매수 이상치와 대주주 양도세 기준 — KOSPI, 2000~2020년 12월",
                             OUT / "fig_dec_individual_selling.png",
                             note="x축은 그 12월 다음 해(1월) 기준. 종목별 순매수거래량 ÷ 상장주식수의 동일가중 평균(상하위 1% winsorize). 음수 = 12월에 특히 많이 팖.")

    # ---- 판정
    tm = tests[tests["mapping"] == "main"].set_index("measure")
    s, dd = tm.loc["J_smb"], tm.loc["D_eq"]
    exists = s["mean_all"] > 0 and s["t_all"] >= T_CRIT
    if s["post_minus_pre"] > 0 and s["t_diff"] >= T_CRIT:
        bigger = "확인"
    elif s["post_minus_pre"] > 0 and s["slope_log10_threshold"] < 0:
        bigger = "약한 경향"
    else:
        bigger = "확인 안 됨"
    if dd["post_minus_pre"] < 0 and dd["t_diff"] <= -T_CRIT:
        sell = "확인"
    elif dd["post_minus_pre"] < 0 and dd["slope_log10_threshold"] > 0:
        sell = "약한 경향"
    else:
        sell = "확인 안 됨"

    def show(title, d):
        print(f"\n{title}", flush=True)
        print(d.round(4).to_string(), flush=True)

    log("===== 결과 =====")
    show("월별 스프레드 평균 (1월 / 1월 외, %)",
         pd.DataFrame({"jan": sp[sp.index % 100 == 1].mean() * 100, "non_jan": sp[sp.index % 100 != 1].mean() * 100}))
    show("개인 순매수 월별 평균 (12월 / 12월 외, bp)",
         pd.DataFrame({"dec": mf[mf.index % 100 == 12].mean(), "non_dec": mf[mf.index % 100 != 12].mean()}))
    cols = ["threshold", "jan_smb", "J_smb", "J_rev", "J_indsell", "D_eq", "D_eq_small", "D_eq_large", "D_val"]
    show("연도별 (J: 1월 − 2~12월 평균, 소수; D: 직전 12월 − 1~11월 평균, bp)", jy[cols])
    show("검정 (main / alt)", tests.set_index(["mapping", "measure"]))
    show("기준 구간별 평균", reg)
    log(f"판정 ① 1월 효과가 있다 (J_smb 평균 > 0, t ≥ {T_CRIT}): {'확인' if exists else '확인 안 됨'} "
        f"({s['mean_all'] * 100:+.2f}%p, t {s['t_all']:.2f})")
    log(f"판정 ② 기준 하향 후 1월 효과가 커졌다: {bigger} (차이 {s['post_minus_pre'] * 100:+.2f}%p t {s['t_diff']:.2f}, "
        f"기울기 {s['slope_log10_threshold'] * 100:+.2f} t {s['t_slope']:.2f})")
    log(f"판정 ③ 기준 하향 후 12월 개인 매도가 강해졌다: {sell} (차이 {dd['post_minus_pre']:+.2f}bp t {dd['t_diff']:.2f}, "
        f"기울기 {dd['slope_log10_threshold']:+.2f} t {dd['t_slope']:.2f})")
    log(f"출력: {OUT}")


if __name__ == "__main__":
    main()
