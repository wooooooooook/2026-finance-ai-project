import glob, os, sys
import pandas as pd
import numpy as np

root = "/Users/jw/git.noindex/2026-finance-ai-project/raw/trading_flow/foreign_holding"
files = sorted(glob.glob(os.path.join(root, "*.csv")))
frames = []
for f in files:
    ym = os.path.basename(f)[:6]
    d = pd.read_csv(f, dtype={"티커": str}, encoding="utf-8-sig")
    d["ym"] = ym
    frames.append(d)
df = pd.concat(frames, ignore_index=True)
print("files", len(files), "rows", len(df))
print("dtypes:", dict(df.dtypes.astype(str)))
for c in ["상장주식수", "보유수량", "지분율", "한도수량", "한도소진률"]:
    df[c] = pd.to_numeric(df[c], errors="coerce")
print("NaN per col:", df[["상장주식수", "보유수량", "지분율", "한도수량", "한도소진률"]].isna().sum().to_dict())
print("inf count:", int(np.isinf(df[["지분율", "한도소진률"]]).sum().sum()))
df["year"] = df["ym"].str[:4].astype(int)

# 1) 한도수량 == 상장주식수 비율
df["limit_eq"] = df["한도수량"] == df["상장주식수"]
df["ratio_eq"] = (df["한도소진률"] - df["지분율"]).abs() < 0.015
g = df.groupby("year").agg(rows=("티커", "size"), limit_eq=("limit_eq", "mean"), ratio_eq=("ratio_eq", "mean"))
print("\n[연도별] 한도수량==상장주식수 비율, 한도소진률≈지분율 비율")
print(g.round(3).to_string())

# 한도수량 vs 상장주식수 큰 차이
df["limit_gap"] = (df["한도수량"] - df["상장주식수"]).abs() / df["상장주식수"]
print("\n한도수량이 상장주식수와 5% 이상 다른 행:", int((df["limit_gap"] > 0.05).sum()))
print(df[df["limit_gap"] > 0.05].groupby("year").size().to_string())

# 2) 지분율 재계산 vs 제공값
df["own_calc"] = df["보유수량"] / df["상장주식수"] * 100
df["own_diff"] = (df["지분율"] - df["own_calc"]).abs()
print("\n지분율(제공) vs 재계산 차이: 평균 %.4f, 95p %.4f, 최대 %.2f" % (df["own_diff"].mean(), df["own_diff"].quantile(0.95), df["own_diff"].max()))
print("차이 1%p 초과 행:", int((df["own_diff"] > 1).sum()))

# 3) 이상치
over100_own = df[df["지분율"] > 100]
over100_calc = df[df["own_calc"] > 100]
over100_lim = df[df["한도소진률"] > 100]
print("\n지분율(제공) > 100 :", len(over100_own))
print("지분율(재계산) > 100:", len(over100_calc))
print("한도소진률 > 100    :", len(over100_lim))
neg = df[(df["지분율"] < 0) | (df["보유수량"] < 0) | (df["상장주식수"] <= 0)]
print("음수 지분율/보유수량 또는 상장주식수<=0:", len(neg))
print("\n초과 행 월별 분포(지분율 또는 한도소진률 > 100):")
bad = df[(df["지분율"] > 100) | (df["한도소진률"] > 100) | (df["own_calc"] > 100)]
print("총 %d행, %d종목, %d개월" % (len(bad), bad["티커"].nunique(), bad["ym"].nunique()))
print(bad.groupby("year").size().to_string())
cols = ["ym", "티커", "상장주식수", "보유수량", "지분율", "한도수량", "한도소진률", "own_calc"]
print("\n지분율 기준 상위 15:")
print(bad.sort_values("own_calc", ascending=False)[cols].head(15).to_string(index=False))
# 종목 연속성: 초과가 같은 종목에서 2개월 이상 지속?
cnt = bad.groupby("티커").size()
print("\n초과 행이 종목당 2개월 이상:", int((cnt >= 2).sum()), "/ 종목 수", len(cnt))

# 4) 한도수량 < 보유수량 (한도 초과 보유)
x = df[df["보유수량"] > df["한도수량"] * 1.001]
print("\n보유수량 > 한도수량 행:", len(x), "종목", x["티커"].nunique())

# 5) 월별 이상치 비율 (returns 1,086종목 기준 아님, 전체 기준)
print("\n전체 행 대비 지분율(재계산)>100 비율: %.5f%%" % (100 * len(over100_calc) / len(df)))
