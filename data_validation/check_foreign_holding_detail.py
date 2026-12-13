import pandas as pd
root = "/Users/jw/git.noindex/2026-finance-ai-project/raw/trading_flow/foreign_holding"
d = pd.read_csv(root + "/202512.csv", dtype={"티커": str}, encoding="utf-8-sig")
g = d[(d["한도수량"] - d["상장주식수"]).abs() / d["상장주식수"] > 0.05].copy()
g["limit_ratio"] = (g["한도수량"] / g["상장주식수"]).round(3)
print(len(g), "행")
print(g["limit_ratio"].value_counts().head(8).to_string())
print(g.head(6).to_string(index=False))
p = pd.read_csv("/Users/jw/git.noindex/2026-finance-ai-project/raw/trading_flow/foreign_holding/200705.csv", dtype={"티커": str}, encoding="utf-8-sig")
print(p[p["티커"] == "016880"].to_string(index=False))
for ym in ["200704", "200706"]:
    q = pd.read_csv(f"/Users/jw/git.noindex/2026-finance-ai-project/raw/trading_flow/foreign_holding/{ym}.csv", dtype={"티커": str}, encoding="utf-8-sig")
    print(ym, q[q["티커"] == "016880"].to_string(index=False, header=False))
