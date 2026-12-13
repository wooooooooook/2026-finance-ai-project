"""1단계 요약: 매칭률(연도별/주재무제표구분별/match_method별), 공시 지연일 분포, 이상치."""
import sys
from datetime import date

import pandas as pd

from common import WORK, DISC

outdir = DISC if (len(sys.argv) > 1 and sys.argv[1] == "--all") else WORK / "pilot"
d = pd.read_csv(outdir / "_detail_with_period_end.csv", dtype=str)
d["has_value"] = ~d.note.fillna("").str.contains("no_value")
d["in_listing"] = d.in_listing.astype(str) == "True"
d["year"] = d.결산기.str[:4].astype(int)
d["구분"] = d.주재무제표구분.fillna("NA")


def rate(g):
    n = len(g)
    return pd.Series({"rows": n,
                      "dart_original": (g.match_method == "dart_original").sum(),
                      "legal_deadline": (g.match_method == "legal_deadline").sum(),
                      "none": (g.match_method == "none").sum(),
                      "dart_rate_%": round((g.match_method == "dart_original").mean() * 100, 2) if n else None})


base = d[d.has_value]          # 값이 있는 행
core = base[base.in_listing]   # 값이 있고 상장 기간에 해당하는 행 (실제로 패널에 쓰일 수 있는 행)
summ = []
for scope, df in [("all_rows", d), ("has_value", base), ("has_value_in_listing", core)]:
    for by in ["year", "구분", "match_method"]:
        t = df.groupby(df[by].rename("_g")).apply(rate).reset_index().rename(columns={"_g": "group"})
        t.insert(0, "by", by)
        t.insert(0, "scope", scope)
        summ.append(t)
    tot = rate(df).to_frame().T
    tot.insert(0, "group", "TOTAL")
    tot.insert(0, "by", "total")
    tot.insert(0, "scope", scope)
    summ.append(tot)
summ = pd.concat(summ)
summ.to_csv(outdir / "match_rate_summary.csv", index=False, encoding="utf-8-sig")

# 지연일: 회계기간 말일 → rcept_dt (dart_original만)
m = d[d.match_method == "dart_original"].copy()
pe = m.period_end.map(lambda s: (pd.Timestamp(int(s[:4]), int(s[4:]), 1) + pd.offsets.MonthEnd(0)))
m["lag_days"] = (pd.to_datetime(m.rcept_dt) - pe).dt.days
m["report_type"] = m.report_nm.str.extract(r"(사업보고서|반기보고서|분기보고서)")[0]
dist = m.groupby("report_type").lag_days.describe(percentiles=[.01, .05, .25, .5, .75, .95, .99])
dist.to_csv(outdir / "lag_days_distribution.csv", encoding="utf-8-sig")
lim = {"사업보고서": 90, "반기보고서": 45, "분기보고서": 45}
m["deadline"] = m.report_type.map(lim)
out = m[(m.lag_days < 0) | (m.lag_days > m.deadline + 30) | m.note.fillna("").str.contains("첨부추가")]
out = out.assign(reason=lambda x: x.apply(
    lambda r: "negative" if r.lag_days < 0 else ("late>deadline+30" if r.lag_days > r.deadline + 30 else "first_in_list_is_첨부추가"), axis=1))
out[["종목코드", "결산기", "주재무제표구분", "period_end", "rcept_dt", "report_nm", "lag_days", "reason", "note", "in_listing"]] \
    .to_csv(outdir / "lag_outliers.csv", index=False, encoding="utf-8-sig")

pd.set_option("display.width", 200)
print(summ[summ.by.isin(["total", "match_method"])].to_string(index=False))
print(summ[(summ.scope == "has_value_in_listing") & (summ.by == "구분")].to_string(index=False))
print(dist.round(1).to_string())
print("outliers:", out.reason.value_counts().to_dict())
print(m.note.fillna("").str.extract(r"(fy_month[^;]*)")[0].value_counts().to_dict())
