"""2026 trading_flow / fundamental 월별 점검.
- 파일 존재·행 수 (기준: 기존 2025-12 행 수)
- 커버리지: 그 달 DataGuide 종가가 있는 표본 종목(1,086 중) 가운데 파일에 있는 비율
  (기존 README의 커버리지 표와 같은 정의. 투자자 유형별 폴더는 그 달 거래가 있었던 종목만 있어 원래 낮을 수 있음)
- 95% 미만이면 flag
사용: python s2_krx_check.py 202601-202606
"""
import sys

import pandas as pd

from common import RAW, RAW26, EXCLUDE
from s2_krx import INVESTORS

s, e = sys.argv[1].split("-")
months = [f"2026{m:02d}" for m in range(int(s[4:]), int(e[4:]) + 1)]

# DataGuide 2026 종가 (다른 세션 폴더에 있음)
from pathlib import Path  # noqa: E402
cand = [RAW26 / "returns" / "2026__raw_month_end_price.csv",
        Path.home() / "Downloads" / "Project (2)" / "Project" / "raw_2026" / "returns" / "2026__raw_month_end_price.csv"]
price = pd.read_csv(next(p for p in cand if p.exists()), dtype=str).set_index("month")
price = price[[c for c in price.columns if c not in EXCLUDE]]

base = {}
for f in ["price_change", "foreign_holding", *INVESTORS]:
    base[f] = len(pd.read_csv(RAW / "trading_flow" / f / "202512.csv", dtype=str))
base["fundamental"] = len(pd.read_csv(RAW / "fundamental" / "202512.csv", dtype=str))

rows = []
for ym in months:
    listed = set(price.columns[price.loc[f"{ym[:4]}-{ym[4:]}"].notna()])
    for f in ["price_change", "foreign_holding", *INVESTORS, "fundamental"]:
        p = (RAW26 / "fundamental" / f"{ym}.csv") if f == "fundamental" else (RAW26 / "trading_flow" / f / f"{ym}.csv")
        if not p.exists():
            rows.append(dict(dataset=f, yyyymm=ym, exists=False))
            continue
        d = pd.read_csv(p, dtype={"티커": str}, encoding="utf-8-sig")
        cov = len(listed & set(d["티커"])) / len(listed) if listed else None
        extra = {}
        if f == "fundamental":
            extra = dict(기준일=d["기준일"].astype(str).iloc[0], dup=int(d["티커"].duplicated().sum()))
        rows.append(dict(dataset=f, yyyymm=ym, exists=True, rows=len(d), rows_202512=base[f],
                         rows_ratio=round(len(d) / base[f], 3), sample_listed=len(listed),
                         sample_coverage=round(cov, 4), **extra))
r = pd.DataFrame(rows)
# 95% 기준: price_change/foreign_holding/net_individual/net_all/fundamental은 표본 커버리지, 나머지는 2025-12 대비 행 수
core = {"price_change", "foreign_holding", "net_individual", "net_all", "fundamental"}
r["metric"] = [("sample_coverage" if d in core else "rows_ratio") for d in r.dataset]
r["value"] = [row[row.metric] for _, row in r.iterrows()]
r["flag_lt95"] = r.value < 0.95
out = RAW26 / "_meta" / f"krx_check_{months[0]}_{months[-1]}.csv"
r.to_csv(out, index=False, encoding="utf-8-sig")
pd.set_option("display.width", 250)
print(r.pivot(index="dataset", columns="yyyymm", values="value").round(3).to_string())
print("flags:", r[r.flag_lt95][["dataset", "yyyymm", "metric", "value"]].to_string(index=False) if r.flag_lt95.any() else "none")
