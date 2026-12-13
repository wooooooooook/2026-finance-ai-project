"""1단계-1: corpCode.xml → 종목코드 ↔ corp_code 매핑, 매칭률 보고."""
import io
import re
import zipfile
import xml.etree.ElementTree as ET

import pandas as pd

from common import RAW, WORK, DISC, EXCLUDE, dart_get

WORK.mkdir(exist_ok=True)
xml_path = WORK / "CORPCODE.xml"
if not xml_path.exists():
    r = dart_get("https://opendart.fss.or.kr/api/corpCode.xml", {})
    zipfile.ZipFile(io.BytesIO(r.content)).extractall(WORK)

rows = []
for el in ET.parse(xml_path).getroot().iter("list"):
    rows.append({k: (el.findtext(k) or "").strip() for k in
                 ["corp_code", "corp_name", "stock_code", "modify_date"]})
cc = pd.DataFrame(rows)
cc.to_csv(WORK / "corpcode_all.csv", index=False, encoding="utf-8-sig")
print("corpCode rows:", len(cc), " with stock_code:", (cc.stock_code != "").sum())

# 1,086 종목 + 기간별 회사명
names = []
for per in ["warmup_2000", "train_2001_2021", "test_2022_2025"]:
    df = pd.read_csv(RAW / "returns" / f"{per}__company_name.csv", dtype=str)
    names.append(df.melt(id_vars="month", var_name="종목코드", value_name="name"))
names = pd.concat(names).dropna()
codes = pd.read_csv(RAW / "returns" / "test_2022_2025__company_name.csv", dtype=str, nrows=0).columns[1:]
codes = [c for c in codes if c not in EXCLUDE]
print("종목 수:", len(codes))


def norm(s):
    s = re.sub(r"\(주\)|주식회사|㈜|\s", "", str(s))
    return s.upper().replace("&", "")


cc["n"] = cc.corp_name.map(norm)
by_stock = cc[cc.stock_code != ""].groupby("stock_code").corp_code.apply(list)
by_name = cc.groupby("n").corp_code.apply(list)

out = []
for c in codes:
    hist = names[names.종목코드 == c].sort_values("month")
    nm_list = list(dict.fromkeys(hist.name.tolist()))
    last_nm = nm_list[-1] if nm_list else ""
    rec = {"종목코드": c, "last_name": last_nm, "names": "|".join(nm_list),
           "corp_code": None, "method": "none", "candidates": ""}
    if c in by_stock.index:
        lst = by_stock[c]
        rec["corp_code"] = lst[0]
        rec["method"] = "stock_code" if len(lst) == 1 else "stock_code_multi"
        rec["candidates"] = "|".join(lst)
    else:
        cands = []
        for nm in reversed(nm_list):  # 최근 이름부터
            cands = by_name.get(norm(nm), [])
            if cands:
                break
        # 종목코드가 붙은(다른 상장사) corp는 제외: 이 종목은 상장폐지라 stock_code가 비어 있어야 함
        cands_free = [x for x in cands if cc.loc[cc.corp_code == x, "stock_code"].iloc[0] == ""]
        if len(cands_free) == 1:
            rec.update(corp_code=cands_free[0], method="name_unique")
        elif len(cands_free) > 1:
            rec.update(method="name_ambiguous")
        rec["candidates"] = "|".join(cands_free or cands)
    out.append(rec)

m = pd.DataFrame(out)
m.to_csv(WORK / "corp_map_auto.csv", index=False, encoding="utf-8-sig")
print(m.method.value_counts())
print("매칭률(자동, corp_code 확보):", round(m.corp_code.notna().mean() * 100, 2), "%")
