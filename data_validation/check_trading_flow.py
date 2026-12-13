import glob, os
import numpy as np
import pandas as pd

TF = "/Users/jw/git.noindex/2026-finance-ai-project/raw/trading_flow"
RT = "/Users/jw/git.noindex/2026-finance-ai-project/raw/returns"
TYPES = ["net_individual", "net_foreign", "net_financial_investment", "net_insurance", "net_trust",
         "net_private_equity", "net_bank", "net_other_finance", "net_pension", "net_institution_total",
         "net_other_corporation", "net_other_foreign", "net_all"]
NUM = ["매도거래량", "매수거래량", "순매수거래량", "매도거래대금", "매수거래대금", "순매수거래대금"]

def load(folder):
    fr = []
    for f in sorted(glob.glob(f"{TF}/{folder}/*.csv")):
        d = pd.read_csv(f, dtype={"티커": str}, encoding="utf-8-sig")
        d["ym"] = os.path.basename(f)[:6]
        fr.append(d)
    return pd.concat(fr, ignore_index=True)

data = {t: load(t) for t in TYPES}
pc = load("price_change")

print("=" * 60)
print("1) 유형별 산술 일관성")
print("=" * 60)
print("\n[1-a] 행 단위: 매수 - 매도 == 순매수 (거래량, 거래대금)")
for t in TYPES:
    d = data[t]
    for u in ["거래량", "거래대금"]:
        diff = (d[f"매수{u}"] - d[f"매도{u}"] - d[f"순매수{u}"]).abs()
        bad = int((diff > 0).sum())
        nan = int(d[[f"매수{u}", f"매도{u}", f"순매수{u}"]].isna().any(axis=1).sum())
        neg = int((d[[f"매수{u}", f"매도{u}"]] < 0).any(axis=1).sum())
        if bad or nan or neg:
            print(f"  {t:28s} {u}: 불일치 {bad} / 결측 {nan} / 음수(매수·매도) {neg} / 전체 {len(d)}")
print("  (위에 출력이 없으면 전 폴더 불일치 0)")

def wide(t, col):
    return data[t].pivot_table(index=["ym", "티커"], values=col, aggfunc="first")[col]

# 합 검증: 기관합계 = 7개 세부 기관, 전체 = 개인+외국인+기관합계+기타법인+기타외국인
inst_parts = ["net_financial_investment", "net_insurance", "net_trust", "net_private_equity",
              "net_bank", "net_other_finance", "net_pension"]
all_parts = ["net_individual", "net_foreign", "net_institution_total", "net_other_corporation", "net_other_foreign"]

def check_sum(total, parts, col, label):
    tot = wide(total, col)
    s = sum(wide(p, col).reindex(tot.index).fillna(0) for p in parts)
    # 합계에만 있는 종목 외에, 세부에만 있는 종목도 확인
    parts_idx = set()
    for p in parts:
        parts_idx |= set(wide(p, col).index)
    only_parts = len(parts_idx - set(tot.index))
    diff = (tot - s)
    exact = float((diff == 0).mean())
    rel = (diff.abs() / tot.abs().replace(0, np.nan))
    print(f"  {label} [{col}] 행 {len(tot)}: 정확히 일치 {exact*100:.2f}%, 불일치 행 {int((diff!=0).sum())}, "
          f"상대오차 95p {rel.quantile(.95):.4g}, 최대 {rel.max():.4g}, 합계에 없고 세부에만 있는 (월,종목) {only_parts}")
    return diff

print("\n[1-b] 합계 검증")
for col in ["순매수거래대금", "매수거래대금", "매도거래대금"]:
    check_sum("net_institution_total", inst_parts, col, "기관합계 = 7개 세부기관")
for col in ["순매수거래대금", "매수거래대금", "매도거래대금"]:
    check_sum("net_all", all_parts, col, "전체 = 개인+외국인+기관합계+기타법인+기타외국인")

# 순매수 합은 0이어야 함 (월별, 전체 종목)
na = data["net_all"]
print("\n[1-c] 종목별 net_all 순매수거래대금 (전체 투자자 합산): 0이어야 함")
print("  |순매수거래대금|>0 인 행 비율 %.2f%%" % (100 * (na["순매수거래대금"] != 0).mean()))

# price_change 거래대금 vs net_all 매수/매도
m = pc.merge(na[["ym", "티커", "매수거래대금", "매도거래대금", "매수거래량"]], on=["ym", "티커"], suffixes=("", "_all"))
m["r_buy"] = m["매수거래대금"] / m["거래대금"].replace(0, np.nan)
print("\n[1-d] net_all 매수거래대금 / price_change 거래대금 (행 %d)" % len(m))
print("  중앙값 %.4f, 5p %.4f, 95p %.4f" % (m["r_buy"].median(), m["r_buy"].quantile(.05), m["r_buy"].quantile(.95)))
by = m.groupby(m["ym"].str[:4])["r_buy"].median().round(3)
print("  연도별 중앙값:", by.to_dict())
print("  net_all에 있고 price_change에 없는 (월,종목):", len(set(zip(na.ym, na.티커)) - set(zip(pc.ym, pc.티커))))
print("  price_change에 있고 net_all에 없는 (월,종목):", len(set(zip(pc.ym, pc.티커)) - set(zip(na.ym, na.티커))))

print("\n" + "=" * 60)
print("2) returns <-> trading_flow 정합성")
print("=" * 60)
def load_rt(var):
    fr = []
    for p in ["warmup_2000", "train_2001_2021", "test_2022_2025"]:
        d = pd.read_csv(f"{RT}/{p}__{var}.csv", dtype=str, encoding="utf-8-sig")
        fr.append(d)
    d = pd.concat(fr, ignore_index=True)
    d = d.set_index("month")
    return d

price = load_rt("raw_month_end_price").apply(pd.to_numeric, errors="coerce")
shares = load_rt("raw_month_end_shares_outstanding").apply(pd.to_numeric, errors="coerce")
mcap = load_rt("raw_month_end_market_cap").apply(pd.to_numeric, errors="coerce")
print("returns: 월 %d개 (%s ~ %s), 종목 %d" % (len(price), price.index[0], price.index[-1], price.shape[1]))
assert list(price.columns) == list(mcap.columns) == list(shares.columns)

calc = price * shares
both = mcap.notna() & calc.notna()
rel = ((mcap - calc).abs() / mcap.abs()).where(both)
print("\n[2-a] 시가총액 = 종가 × 주식수")
print("  비교 가능 셀 %d, 정확히 일치 %.3f%%, 상대오차 95p %.3g, 최대 %.3g" % (
    int(both.sum().sum()), 100 * float((rel[both] == 0).sum().sum() / both.sum().sum()), np.nanquantile(rel.values, .95), np.nanmax(rel.values)))
print("  상대오차 > 1e-6 인 셀:", int((rel > 1e-6).sum().sum()))
print("  시가총액만 있고 가격 또는 주식수가 없는 셀:", int((mcap.notna() & ~both).sum().sum()),
      "/ 가격·주식수 있고 시총 없는 셀:", int((calc.notna() & mcap.isna()).sum().sum()))

# 종목코드 일치
tf_tickers = set(pc["티커"].unique())
rt_tickers = set(price.columns)
print("\n[2-b] 종목코드")
print("  returns 종목 %d, price_change 종목(전체 기간 합집합) %d" % (len(rt_tickers), len(tf_tickers)))
print("  returns에만 있는 종목:", sorted(rt_tickers - tf_tickers))
print("  price_change에만 있는 종목 수(returns 밖, 우선주 등):", len(tf_tickers - rt_tickers))

# 종가 일치
pcw = pc.pivot_table(index="ym", columns="티커", values="종가", aggfunc="first")
pcw.index = pcw.index.str[:4] + "-" + pcw.index.str[4:]
common_cols = [c for c in price.columns if c in pcw.columns]
a = price.loc[price.index.intersection(pcw.index), common_cols]
b = pcw.loc[a.index, common_cols]
msk = a.notna() & b.notna() & (b > 0)
eq = ((a - b).abs() == 0) & msk
print("\n[2-c] returns 월말 종가 vs price_change 종가 (비교 셀 %d)" % int(msk.sum().sum()))
print("  정확히 일치 %.3f%%, 불일치 셀 %d" % (100 * float(eq.sum().sum() / msk.sum().sum()), int((msk & ~eq).sum().sum())))
# returns에 가격 있는데 price_change 행이 없는 경우
miss = (a.notna() & b.isna())
print("  returns에 월말 종가가 있는데 price_change에 그 (월,종목)이 없는 셀:", int(miss.sum().sum()))
miss2 = (b.notna() & b.gt(0) & a.isna())
print("  price_change에 종가>0 인데 returns 월말 종가가 비어 있는 셀:", int(miss2.sum().sum()))

# 월별 returns 종목 수 vs trading_flow 종목 수
cnt_r = price.notna().sum(axis=1)
cnt_t = pc.groupby("ym")["티커"].nunique()
cnt_t.index = cnt_t.index.str[:4] + "-" + cnt_t.index.str[4:]
print("\n[2-d] 월별 종목 수 (returns 가격 있는 종목 / price_change 종목)")
for y in ["2000", "2005", "2010", "2015", "2020", "2025"]:
    k = f"{y}-12"
    print("  %s: returns %d / price_change %d" % (k, cnt_r.get(k, -1), cnt_t.get(k, -1)))

# 시가총액이 0 이하
print("\n[2-e] 시가총액 <= 0 인 셀:", int((mcap <= 0).sum().sum()), "/ 주식수 <= 0:", int((shares <= 0).sum().sum()))

print("\n" + "=" * 60)
print("3) 유형별 커버리지 (월별 행 수)")
print("=" * 60)
rows = {t: data[t].groupby("ym").size().reindex(sorted(pc["ym"].unique())).fillna(0).astype(int) for t in TYPES}
cov = pd.DataFrame(rows)
print("\n월별 행 수 요약 (min / median / max):")
print(cov.agg(["min", "median", "max"]).T.to_string())
print("\n처음으로 행 수 >= 50 인 월, 행 수 >= 300 인 월:")
for t in TYPES:
    s = cov[t]
    f50 = s[s >= 50].index.min()
    f300 = s[s >= 300].index.min()
    print(f"  {t:28s} >=50: {f50}   >=300: {f300}")
print("\nREADME 주장 확인 (경계 월 전후 행 수):")
for t, b in [("net_private_equity", "200806"), ("net_other_corporation", "200903"), ("net_other_foreign", "200312")]:
    ix = list(cov.index).index(b)
    seg = cov[t].iloc[max(0, ix - 3): ix + 3]
    print(f"  {t} (경계 {b}):", seg.to_dict())
print("\n행 수가 0인 월(유형별):")
for t in TYPES:
    z = cov.index[cov[t] == 0].tolist()
    print(f"  {t:28s} {len(z)}개월" + (f" ({z[0]}~{z[-1]})" if z else ""))
print("\n2013년 이전(~2012) / 이후(2013~) 평균 월별 행 수:")
pre = cov.loc[cov.index < "201301"].mean().round(0)
post = cov.loc[cov.index >= "201301"].mean().round(0)
print(pd.DataFrame({"~2012": pre, "2013~": post}).to_string())
