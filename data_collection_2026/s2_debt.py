"""2단계 debt: OpenDART fnlttSinglAcnt(주요계정)로 부채총계·자본총계 → 부채비율.
- 연결/별도: 주재무제표구분 IC → CFS, IP/GP → OFS. 2026처럼 구분을 모르면 직전 분기 구분을 따르고,
  없으면 CFS 있으면 CFS(IC), 아니면 OFS(IP).
- 금액 단위: debt_raw와 같게 천원(원 ÷ 1000).
사용: python s2_debt.py --compare 005930,...   (2024~2025 DataGuide 비교)
      python s2_debt.py --collect2026 [--pilot codes]
"""
import argparse
import json

import numpy as np
import pandas as pd

from common import RAW, RAW26, WORK, EXCLUDE, dart_get, dart_count
from s1_disclosure import q_end_ym, usable_from, last_trading_days, KIND_BY_Q
import s1_disclosure as s1

URL = "https://opendart.fss.or.kr/api/fnlttSinglAcnt.json"
RC = {1: "11013", 2: "11012", 3: "11014", 4: "11011"}
CACHE = WORK / "fnltt"
CACHE.mkdir(exist_ok=True)
META = RAW26 / "_meta"
META.mkdir(parents=True, exist_ok=True)


def fetch(corp, year, rc):
    f = CACHE / f"{corp}_{year}_{rc}.json"
    if f.exists():
        return json.loads(f.read_text(encoding="utf-8"))
    j = dart_get(URL, dict(corp_code=corp, bsns_year=str(year), reprt_code=rc)).json()
    if j.get("status") in ("000", "013"):
        f.write_text(json.dumps(j, ensure_ascii=False), encoding="utf-8")
    return j


def to_num(s):
    s = (s or "").replace(",", "").strip()
    if s in ("", "-"):
        return np.nan
    return float(s)


def get_bs(corp, period_end, q):
    """period_end(YYYYMM)의 부채총계·자본총계(원), fs_div별. bsns_year는 회사마다 라벨이 달라 ±1년 시도."""
    y = int(period_end[:4])
    want = f"{period_end[:4]}.{period_end[4:]}"
    for by in [y, y - 1, y + 1]:
        j = fetch(corp, by, RC[q])
        if j.get("status") != "000":
            continue
        out = {}
        for a in j["list"]:
            if not a.get("thstrm_dt", "").startswith(want):
                continue
            if a["account_nm"] in ("부채총계", "자본총계"):
                out.setdefault(a["fs_div"], {})[a["account_nm"]] = to_num(a["thstrm_amount"])
        if out:
            return out, by, j["list"][0].get("rcept_no")
    return {}, None, None


def compare(codes):
    debt = pd.read_csv(RAW / "debt_raw.csv", dtype={"종목코드": str}, encoding="utf-8-sig")
    disc = pd.read_csv(RAW / "debt_disclosure" / "_detail_with_period_end.csv", dtype=str)
    disc = disc.set_index(["종목코드", "결산기"])
    rows = []
    for code in codes:
        sub = debt[(debt.종목코드 == code) & debt.회계연도.isin([2024, 2025])]
        for _, r in sub.iterrows():
            key = (code, r.결산기)
            corp = disc.at[key, "corp_code"]
            pe = disc.at[key, "period_end"]
            rec = dict(종목코드=code, 결산기=r.결산기, 주재무제표구분=r.주재무제표구분, period_end=pe,
                       dg_부채총계=r.부채총계, dg_자본총계=r.자본총계, dg_부채비율=r.부채비율)
            if pd.isna(corp):
                rec["status"] = "no_corp"
                rows.append(rec)
                continue
            bs, by, rno = get_bs(corp, pe, int(r.분기))
            fs = "CFS" if r.주재무제표구분 == "IC" else "OFS"
            v = bs.get(fs, {})
            rec.update(fs_div=fs, bsns_year=by, dart_rcept_no=rno,
                       dart_부채총계=v.get("부채총계", np.nan) / 1000, dart_자본총계=v.get("자본총계", np.nan) / 1000,
                       other_fs_available=",".join(k for k in bs if k != fs))
            rec["dart_부채비율"] = rec["dart_부채총계"] / rec["dart_자본총계"] * 100
            rec["status"] = "ok" if v else ("no_dart_data" if not bs else "fs_missing")
            rows.append(rec)
        print(code, "calls", dart_count(), flush=True)
    df = pd.DataFrame(rows)
    for c in ["부채총계", "자본총계", "부채비율"]:
        df[f"reldiff_{c}"] = (df[f"dart_{c}"] - df[f"dg_{c}"]).abs() / df[f"dg_{c}"].abs()
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--compare", default="")
    a = ap.parse_args()
    if a.compare:
        df = compare(a.compare.split(","))
        df.to_csv(META / "debt_compare_2024_2025_pilot.csv", index=False, encoding="utf-8-sig")
        ok = df[df.status == "ok"]
        print(df.status.value_counts().to_dict())
        for c in ["부채총계", "자본총계", "부채비율"]:
            d = ok[f"reldiff_{c}"]
            print(c, "n", d.notna().sum(), "exact(<1e-6)", (d < 1e-6).sum(), "<0.1%", (d < 1e-3).sum(),
                  "<1%", (d < 1e-2).sum(), "max", d.max())
        pd.set_option("display.width", 250)
        bad = df[(df.status != "ok") | (df.reldiff_부채총계 > 1e-3) | (df.reldiff_자본총계 > 1e-3)]
        print(bad[["종목코드", "결산기", "주재무제표구분", "period_end", "status", "dg_부채총계", "dart_부채총계",
                   "dg_자본총계", "dart_자본총계", "other_fs_available"]].to_string())
