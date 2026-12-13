"""2단계 debt: OpenDART fnlttSinglAcnt로 debt_raw.csv와 같은 구조의 2026Q1~Q3 생성 + 공시일.

- 컬럼/단위/계산식: debt_raw와 동일. 금액 천원(원/1000), 부채비율 = 부채총계/자본총계*100 (소수 2자리),
  부채및자본총계 = 자산총계(DataGuide 값과 동일 확인).
- 연결/별도: 직전(2025) 마지막 주재무제표구분을 따른다. IC→CFS, IP/GP→OFS.
  해당 fs가 없으면 다른 fs를 쓰고 note에 기록. 직전 구분이 없으면 CFS 있으면 IC, 아니면 IP.
- 결산기 → 회계분기 말: 1단계와 같은 규칙(q_end_ym). 공시일도 1단계 방식(정기보고서 최초 원본 제출일).
- 정기보고서가 아직 공시되지 않은 분기(예: 3월 결산 2026Q3 = 2026.12)는 값·공시일 모두 NaN.
- --validate: 2025Q3·Q4를 같은 방식으로 받아 debt_raw(DataGuide)와 전종목 비교.
"""
import argparse
import json

import numpy as np
import pandas as pd

from common import RAW, RAW26, WORK, dart_get, dart_count
import s1_disclosure as s1

URL = "https://opendart.fss.or.kr/api/fnlttSinglAcnt.json"
RC = {1: "11013", 2: "11012", 3: "11014", 4: "11011"}
CACHE = WORK / "fnltt"
CACHE.mkdir(exist_ok=True)
META = RAW26 / "_meta"
OUTD = RAW26 / "debt_disclosure"
for p in (META, OUTD):
    p.mkdir(parents=True, exist_ok=True)
ACC = {"부채총계", "자본총계", "자산총계"}
log_rows = []


def fetch(corp, year, rc):
    f = CACHE / f"{corp}_{year}_{rc}.json"
    if f.exists():
        return json.loads(f.read_text(encoding="utf-8"))
    j = dart_get(URL, dict(corp_code=corp, bsns_year=str(year), reprt_code=rc)).json()
    if j.get("status") in ("000", "013"):
        f.write_text(json.dumps(j, ensure_ascii=False), encoding="utf-8")
    return j


def num(s):
    s = (s or "").replace(",", "").strip()
    return np.nan if s in ("", "-") else float(s)


def get_bs(corp, period_end, q):
    """회사마다 bsns_year 라벨이 달라서 기간말(thstrm_dt)이 맞는 응답을 찾는다."""
    y = int(period_end[:4])
    want = f"{period_end[:4]}.{period_end[4:]}"
    for by in [y, y - 1, y + 1]:
        j = fetch(corp, by, RC[q])
        st = j.get("status")
        if st not in ("000", "013"):
            log_rows.append(dict(corp_code=corp, period_end=period_end, bsns_year=by, status=st, msg=j.get("message")))
            continue
        if st != "000":
            continue
        out = {}
        for a in j["list"]:
            if a.get("thstrm_dt", "").startswith(want) and a["account_nm"] in ACC:
                d = out.setdefault(a["fs_div"], {})
                d[a["account_nm"]] = num(a["thstrm_amount"])
                d["_cur"] = a.get("currency", "KRW")
        if out:
            return out
    return {}


FX = pd.read_csv(META / "macro_raw_monthly.csv", dtype={"Unnamed: 0": str}).set_index("Unnamed: 0").fx
# 외화(USD) 공시 회사: DataGuide는 회계기간 말월 원/달러(ECOS 매매기준율 말일자료)로 환산한 값과 일치


def build(codes, quarters, debt, cmap, ptabs, row_div=None):
    """quarters: [(fy, q)]. row_div: 검증용 {(종목코드, 결산기): 주재무제표구분} (없으면 직전 구분 사용)"""
    last_div = (debt[debt.주재무제표구분.notna()].sort_values("결산기")
                .groupby("종목코드").주재무제표구분.last())
    mon = debt.groupby("종목코드").결산월.first()
    rows = []
    for i, code in enumerate(codes, 1):
        corp = cmap.get(code)
        ptab = ptabs.get(code)
        for fy, q in quarters:
            m = int(mon[code])
            pe = s1.q_end_ym(fy, q, m)
            rec = dict(종목코드=code, 결산기=f"{fy}Q{q}", 회계연도=fy, 분기=q, 결산월=m, 주재무제표구분=np.nan,
                       부채비율=np.nan, 부채총계=np.nan, 자본총계=np.nan, 부채및자본총계=np.nan,
                       _period_end=pe, _note="")
            has_report = ptab is not None and len(ptab) and \
                ((ptab.kind == s1.KIND_BY_Q[q]) & (ptab.end_ym == pe)).any()
            if corp and has_report:
                bs = get_bs(corp, pe, q)
                prev = (row_div or {}).get((code, f"{fy}Q{q}")) or last_div.get(code)
                want = "CFS" if prev == "IC" else ("OFS" if prev in ("IP", "GP") else ("CFS" if "CFS" in bs else "OFS"))
                fs, notes = want, []
                if want not in bs and bs:
                    fs = "OFS" if want == "CFS" else "CFS"
                    notes.append(f"fs_fallback:{want}->{fs}")
                v = bs.get(fs)
                if v:
                    div = {"CFS": "IC", "OFS": prev if prev in ("IP", "GP") else "IP"}[fs]
                    L, E = v.get("부채총계", np.nan), v.get("자본총계", np.nan)
                    A = v.get("자산총계", L + E)
                    if v.get("_cur", "KRW") != "KRW":
                        if v["_cur"] == "USD" and pe in FX.index:
                            L, E, A = L * FX[pe], E * FX[pe], A * FX[pe]
                            notes.append(f"usd_to_krw@{FX[pe]}")
                        else:
                            notes.append(f"currency_{v['_cur']}_not_converted")
                    rec.update(주재무제표구분=div, 부채총계=L / 1000, 자본총계=E / 1000, 부채및자본총계=A / 1000,
                               부채비율=round(L / E * 100, 2) if E and not np.isnan(E) else np.nan)
                else:
                    notes.append("report_exists_but_no_fnltt_data")
                rec["_note"] = ";".join(notes)
            elif not corp:
                rec["_note"] = "no_corp"
            else:
                rec["_note"] = "no_periodic_report_yet"
            rows.append(rec)
        if i % 50 == 0:
            print(f"[{i}/{len(codes)}] calls={dart_count()}", flush=True)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--pilot", default="")
    a = ap.parse_args()
    s1.LTD = s1.last_trading_days()
    debt = pd.read_csv(RAW / "debt_raw.csv", dtype={"종목코드": str}, encoding="utf-8-sig")
    used = pd.read_csv(RAW / "debt_disclosure" / "corp_map_used.csv", dtype=str)
    cmap = {r.종목코드: r.corp_code for r in used.itertuples() if isinstance(r.corp_code, str)}
    codes = a.pilot.split(",") if a.pilot else sorted(debt.종목코드.unique())
    ptabs = {}
    for c in codes:
        if c in cmap:
            f = WORK / "dart_list" / f"{cmap[c]}_A.json"
            if f.exists():
                ptabs[c] = s1.periodic_table(json.loads(f.read_text(encoding="utf-8")))

    if a.validate:
        rd = {(r.종목코드, r.결산기): r.주재무제표구분 for r in debt.itertuples() if isinstance(r.주재무제표구분, str)}
        new = build(codes, [(2025, 3), (2025, 4)], debt, cmap, ptabs, row_div=rd)
        old = debt[debt.결산기.isin(["2025Q3", "2025Q4"]) & debt.종목코드.isin(codes)]
        cmp = old.merge(new, on=["종목코드", "결산기"], suffixes=("_dg", "_dart"))
        for c in ["부채총계", "자본총계", "부채및자본총계", "부채비율"]:
            cmp[f"rel_{c}"] = (cmp[f"{c}_dart"] - cmp[f"{c}_dg"]).abs() / cmp[f"{c}_dg"].abs()
        cmp["구분_same"] = cmp.주재무제표구분_dg.fillna("") == cmp.주재무제표구분_dart.fillna("")
        cmp.to_csv(META / "debt_validate_2025Q3Q4_vs_dataguide.csv", index=False, encoding="utf-8-sig")
        both = cmp[cmp.부채총계_dg.notna() & cmp.부채총계_dart.notna()]
        summ = dict(rows=len(cmp), dg_has=int(cmp.부채총계_dg.notna().sum()), dart_has=int(cmp.부채총계_dart.notna().sum()),
                    both=len(both), only_dg=int((cmp.부채총계_dg.notna() & cmp.부채총계_dart.isna()).sum()),
                    only_dart=int((cmp.부채총계_dg.isna() & cmp.부채총계_dart.notna()).sum()),
                    구분_same_rate=round(both.구분_same.mean(), 4))
        for c in ["부채총계", "자본총계", "부채및자본총계", "부채비율"]:
            summ[f"{c}_match(<0.1%)"] = round((both[f"rel_{c}"] < 1e-3).mean(), 4)
        pd.Series(summ).to_csv(META / "debt_validate_2025Q3Q4_summary.csv", encoding="utf-8-sig", header=["value"])
        print(pd.Series(summ).to_string())
        return

    new = build(codes, [(2026, 1), (2026, 2), (2026, 3)], debt, cmap, ptabs)
    cols = ["종목코드", "결산기", "회계연도", "분기", "결산월", "주재무제표구분", "부채비율", "부채총계", "자본총계", "부채및자본총계"]
    new[cols].to_csv(RAW26 / "debt_raw_2026.csv", index=False, encoding="utf-8-sig")

    # 공시일: 1단계 match_code 그대로 사용
    disc = []
    for code in new.종목코드.unique():
        rows = new[new.종목코드 == code].rename(columns={})
        ptab = ptabs.get(code, pd.DataFrame(columns=["kind", "end_ym"]))
        disc += s1.match_code(code, cmap.get(code), rows, ptab)
    dd = pd.DataFrame(disc)
    dd["note"] = [";".join(x for x in [n, m] if x) for n, m in zip(dd.note, new._note)]
    dcols = ["종목코드", "결산기", "주재무제표구분", "corp_code", "rcept_no", "rcept_dt", "report_nm",
             "match_method", "usable_from_ym", "note"]
    dd[dcols].to_csv(OUTD / "debt_disclosure_dates_2026.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(log_rows).to_csv(META / "debt_2026_collect_log.csv", index=False, encoding="utf-8-sig")
    print(new.groupby("결산기").부채총계.apply(lambda s: s.notna().sum()).to_dict())
    print(dd.match_method.value_counts().to_dict(), "calls", dart_count())


if __name__ == "__main__":
    main()
