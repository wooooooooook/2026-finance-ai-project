"""raw/debt_raw.csv 점검 (읽기 전용). 출처·공시 시점은 데이터만으로 알 수 없어 제외."""
import numpy as np
import pandas as pd

ROOT = "/Users/jw/git.noindex/2026-finance-ai-project/raw"
d = pd.read_csv(f"{ROOT}/debt_raw.csv", dtype={"종목코드": str, "주재무제표구분": str}, encoding="utf-8-sig")
NUM = ["부채비율", "부채총계", "자본총계", "부채및자본총계"]
print("컬럼:", list(d.columns))
print("dtypes:", dict(d.dtypes.astype(str)))
print("행 %d, 종목 %d" % (len(d), d["종목코드"].nunique()))

print("\n[1] 키·구조")
print("  (종목코드, 결산기) 중복:", int(d.duplicated(["종목코드", "결산기"]).sum()))
exp_q = d["회계연도"].astype(str) + "Q" + d["분기"].astype(str)
print("  결산기 문자열 vs 회계연도·분기 불일치:", int((exp_q != d["결산기"]).sum()))
print("  결산기 범위: %s ~ %s" % (d["결산기"].min(), d["결산기"].max()))
per_t = d.groupby("종목코드").size()
print("  종목당 행 수: min %d / median %d / max %d (전 종목이 같은 격자면 모두 동일)" % (per_t.min(), per_t.median(), per_t.max()))
print("  결산월 분포:", d.drop_duplicates("종목코드")["결산월"].value_counts().to_dict())
print("  종목 내에서 결산월이 바뀌는 종목 수:", int((d.groupby("종목코드")["결산월"].nunique() > 1).sum()))

print("\n[2] 결측 구조")
num_empty = d[NUM].isna()
all_empty = num_empty.all(axis=1)
any_empty = num_empty.any(axis=1)
print("  숫자 4컬럼 모두 빈 행: %d (%.1f%%)" % (all_empty.sum(), 100 * all_empty.mean()))
print("  일부만 빈 행: %d" % int((any_empty & ~all_empty).sum()))
for c in NUM:
    print("   %s 결측 %d" % (c, int(d[c].isna().sum())))
ct = pd.crosstab(d["주재무제표구분"].fillna("(빈값)"), all_empty.map({True: "숫자 전부 빈", False: "숫자 있음"}))
print("  주재무제표구분 × 숫자 유무:")
print(ct.to_string())
print("  분기별 빈 행 비율:", d.groupby("분기").apply(lambda g: round(float(g[NUM].isna().all(axis=1).mean()), 3)).to_dict())
yr = d.groupby("회계연도").apply(lambda g: float(g[NUM].isna().all(axis=1).mean()))
print("  연도별 빈 행 비율:", {int(k): round(v, 2) for k, v in yr.items() if k in (1999, 2000, 2005, 2010, 2015, 2020, 2025)})

print("\n[3] 회계 항등식")
v = d.dropna(subset=["부채총계", "자본총계", "부채및자본총계"])
diff = (v["부채및자본총계"] - (v["부채총계"] + v["자본총계"])).abs()
rel = diff / v["부채및자본총계"].abs().replace(0, np.nan)
print("  부채및자본총계 = 부채총계 + 자본총계 (비교 %d행): 정확히 일치 %.2f%%, 상대오차 > 1e-6 %d행, 최대 %.3g" % (
    len(v), 100 * float((diff == 0).mean()), int((rel > 1e-6).sum()), np.nanmax(rel.values)))
w = d.dropna(subset=["부채비율", "부채총계", "자본총계"]).copy()
w = w[w["자본총계"] > 0]
calc = w["부채총계"] / w["자본총계"] * 100
err = (w["부채비율"] - calc).abs()
print("  부채비율 = 부채총계/자본총계×100 (자본>0, 비교 %d행): |차이|<=0.01 %.2f%%, <=0.1 %.2f%%, >1 %d행, 최대 %.3g" % (
    len(w), 100 * float((err <= 0.01).mean()), 100 * float((err <= 0.1).mean()), int((err > 1).sum()), err.max()))
if (err > 1).any():
    print("  차이 큰 예:")
    print(w.assign(calc=calc, err=err).sort_values("err", ascending=False)[["종목코드", "결산기", "부채비율", "calc", "부채총계", "자본총계"]].head(8).to_string(index=False))

print("\n[4] 부호·자본잠식·분포")
print("  자본총계 <= 0: %d행 (%d종목)" % (int((d["자본총계"] <= 0).sum()), d.loc[d["자본총계"] <= 0, "종목코드"].nunique()))
print("  부채총계 < 0: %d행" % int((d["부채총계"] < 0).sum()))
cap = d[d["자본총계"] <= 0]
print("  자본 <= 0 인 행의 부채비율: 결측 %d / 음수 %d / 양수 %d" % (cap["부채비율"].isna().sum(), (cap["부채비율"] < 0).sum(), (cap["부채비율"] > 0).sum()))
print("  부채비율 분위수:", d["부채비율"].quantile([0, .01, .05, .5, .95, .99, 1]).round(1).to_dict())
print("  부채비율 > 1,000%%: %d행, > 10,000%%: %d행, < 0: %d행" % (int((d["부채비율"] > 1000).sum()), int((d["부채비율"] > 10000).sum()), int((d["부채비율"] < 0).sum())))

print("\n[5] 주재무제표구분(연결/별도 추정 불가, 값 분포만)")
print(" ", d["주재무제표구분"].fillna("(빈값)").value_counts().to_dict())
nunique = d.dropna(subset=["주재무제표구분"]).groupby("종목코드")["주재무제표구분"].nunique()
print("  종목 내 구분 값이 2종류 이상인 종목: %d / %d" % (int((nunique > 1).sum()), len(nunique)))
dd = d.dropna(subset=["주재무제표구분"]).sort_values(["종목코드", "결산기"])
chg = (dd.groupby("종목코드")["주재무제표구분"].shift() != dd["주재무제표구분"]) & dd.groupby("종목코드")["주재무제표구분"].shift().notna()
print("  연속 분기 간 구분이 바뀐 횟수: %d (비교 %d)" % (int(chg.sum()), int(dd.groupby("종목코드")["주재무제표구분"].shift().notna().sum())))

print("\n[6] 단위 (규모 점검 — 기억에 의존한 추정, 확정 아님)")
for code, nm in [("005930", "삼성전자"), ("000660", "SK하이닉스"), ("000010", "(000010)")]:
    x = d[(d["종목코드"] == code) & d["자본총계"].notna()].tail(1)
    if len(x):
        r = x.iloc[0]
        print("  %s %s %s: 자본총계 %.4g, 부채총계 %.4g, 부채비율 %s" % (code, nm, r["결산기"], r["자본총계"], r["부채총계"], r["부채비율"]))
print("  자본총계 중앙값 %.4g, 최댓값 %.4g" % (d["자본총계"].median(), d["자본총계"].max()))

print("\n[7] returns 종목 정합성")
rt = pd.read_csv(f"{ROOT}/returns/train_2001_2021__raw_month_end_price.csv", dtype=str, encoding="utf-8-sig", nrows=1)
rt_tickers = set(c for c in rt.columns if c != "month")
dt = set(d["종목코드"].unique())
print("  returns 종목 %d, debt 종목 %d, 공통 %d" % (len(rt_tickers), len(dt), len(rt_tickers & dt)))
print("  returns에만:", sorted(rt_tickers - dt), "/ debt에만:", sorted(dt - rt_tickers))
print("  제외 종목 포함 여부: 004730 %s, 217590 %s" % ("004730" in dt, "217590" in dt))

print("\n[8] 상장 기간 안/밖의 빈 행 (returns 월말 종가 유무로 상장 구간 추정)")
fr = []
for p in ["warmup_2000", "train_2001_2021", "test_2022_2025"]:
    fr.append(pd.read_csv(f"{ROOT}/returns/{p}__raw_month_end_price.csv", dtype=str, encoding="utf-8-sig"))
pr = pd.concat(fr, ignore_index=True).set_index("month").apply(pd.to_numeric, errors="coerce")
first = {c: pr[c].first_valid_index() for c in pr.columns}
last = {c: pr[c].last_valid_index() for c in pr.columns}

def to_idx(ym):  # 'YYYY-MM' -> 정수 월 인덱스
    return int(ym[:4]) * 12 + int(ym[5:7])

x = d[d["종목코드"].isin(pr.columns)].copy()
# 분기 말 월 = 회계연도 결산월 - 3*(4-분기)  (결산월=12이면 달력 분기)
x["end_idx"] = x["회계연도"] * 12 + x["결산월"] - 3 * (4 - x["분기"])
x["f"] = x["종목코드"].map(lambda c: to_idx(first[c]) if first[c] else np.nan)
x["l"] = x["종목코드"].map(lambda c: to_idx(last[c]) if last[c] else np.nan)
x["in_win"] = (x["end_idx"] >= x["f"]) & (x["end_idx"] <= x["l"])
x["empty"] = x[NUM].isna().all(axis=1)
x["end_ok"] = x["end_idx"] <= 2025 * 12 + 12
x = x[x["end_ok"] & x["end_idx"].ge(2000 * 12 + 1)]  # returns 기간(2000-01~2025-12)에 속하는 분기만
for lab, g in [("전체(결산월 무관)", x), ("결산월=12", x[x["결산월"] == 12])]:
    a = g[g["in_win"]]
    b = g[~g["in_win"]]
    print("  %s: 분기 %d" % (lab, len(g)))
    print("    상장 구간 안 %d행 중 빈 행 %d (%.1f%%)" % (len(a), int(a["empty"].sum()), 100 * float(a["empty"].mean())))
    print("    상장 구간 밖 %d행 중 빈 행 %d (%.1f%%)" % (len(b), int(b["empty"].sum()), 100 * float(b["empty"].mean())))
a = x[x["in_win"]]
print("  상장 구간 안에서 값이 있는 행: %d, 종목 수 %d" % (int((~a["empty"]).sum()), a.loc[~a["empty"], "종목코드"].nunique()))
ya = a.groupby("회계연도")["empty"].mean()
print("  상장 구간 안 연도별 빈 행 비율:", {int(k): round(float(v), 2) for k, v in ya.items() if k in (2000, 2001, 2005, 2010, 2015, 2020, 2025)})
qa = a.groupby("분기")["empty"].mean()
print("  상장 구간 안 분기별 빈 행 비율:", {int(k): round(float(v), 3) for k, v in qa.items()})
