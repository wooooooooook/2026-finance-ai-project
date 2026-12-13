"""2단계 macro: ECOS + KOSPI 일별 종가로 README 공식·lag 그대로 적용.
ym=2025xx를 다시 계산해 기존 test.csv와 비교하고, ym=202601~202611 행을 만든다."""
import os
import time

import numpy as np
import pandas as pd
import requests

from common import RAW, RAW26

KEY = os.environ["ECOS_API_KEY"]
META = RAW26 / "_meta"
META.mkdir(parents=True, exist_ok=True)
(RAW26 / "macro").mkdir(parents=True, exist_ok=True)


def ecos(stat, item, a="202301", b="202611", item2=None):
    u = f"https://ecos.bok.or.kr/api/StatisticSearch/{KEY}/json/kr/1/1000/{stat}/M/{a}/{b}/{item}"
    rows = requests.get(u, timeout=30).json()["StatisticSearch"]["row"]
    time.sleep(0.3)
    s = {}
    for x in rows:
        if item2 and x.get("ITEM_NAME2") != item2:
            continue
        s[x["TIME"]] = float(x["DATA_VALUE"])
    return pd.Series(s).sort_index()


raw = pd.DataFrame({
    "base_rate": ecos("722Y001", "0101000"),
    "ktb_3y": ecos("721Y001", "5020000"),
    "ktb_10y": ecos("721Y001", "5050000"),
    "fx": ecos("731Y004", "0000001", item2="말일자료"),
    "cpi": ecos("901Y009", "0", a="202201"),
})

# KOSPI 일별 종가: 기존은 pykrx(KRX). KRX 로그인 없이 되는 FinanceDataReader(KS11)로 받고 2025년으로 검증
import FinanceDataReader as fdr  # noqa: E402

k = fdr.DataReader("KS11", "2024-11-01", "2026-11-30")["Close"]
lr = np.log(k / k.shift(1)).dropna()
rv = lr.groupby(lr.index.strftime("%Y%m")).std(ddof=1)
raw["kospi_rv"] = rv
raw.to_csv(META / "macro_raw_monthly.csv", encoding="utf-8-sig")

feat = pd.DataFrame(index=raw.index)
feat["base_rate"] = raw.base_rate
feat["fx_change"] = raw.fx / raw.fx.shift(1) - 1
feat["term_spread"] = raw.ktb_10y - raw.ktb_3y
feat["cpi_yoy"] = raw.cpi / raw.cpi.shift(12) - 1
feat["kospi_rv"] = raw.kospi_rv


def shift_ym(ym, n):
    i = int(ym[:4]) * 12 + int(ym[4:]) - 1 + n
    return f"{i // 12:04d}{i % 12 + 1:02d}"


def build(yms):
    out = []
    for ym in yms:
        r = {"ym": int(ym)}
        for c, lag in [("base_rate", 1), ("fx_change", 1), ("term_spread", 1), ("cpi_yoy", 2), ("kospi_rv", 1)]:
            src = shift_ym(ym, -lag)
            r[c] = feat.at[src, c] if src in feat.index else np.nan
        out.append(r)
    return pd.DataFrame(out)


# 검증: 2025년
old = pd.read_csv(RAW / "macro" / "test.csv")
old25 = old[old.ym // 100 == 2025].reset_index(drop=True)
new25 = build([str(x) for x in old25.ym])
cmp = old25.merge(new25, on="ym", suffixes=("_old", "_new"))
rep = []
for c in ["base_rate", "fx_change", "term_spread", "cpi_yoy", "kospi_rv"]:
    diff = (cmp[c + "_new"] - cmp[c + "_old"]).abs()
    rep.append(dict(col=c, n=len(diff), max_abs_diff=diff.max(), exact_1e12=(diff < 1e-12).sum(),
                    within_1e6=(diff < 1e-6).sum()))
rep = pd.DataFrame(rep)
cmp.to_csv(META / "macro_check_2025.csv", index=False, encoding="utf-8-sig")
rep.to_csv(META / "macro_check_2025_summary.csv", index=False, encoding="utf-8-sig")
print(rep.to_string(index=False))

# 2026 행
yms26 = [f"2026{m:02d}" for m in range(1, 12)]
new26 = build(yms26)
new26.to_csv(RAW26 / "macro" / "test_2026.csv", index=False)
print(new26.to_string(index=False))
