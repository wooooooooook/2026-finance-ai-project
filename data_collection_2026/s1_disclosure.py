"""1단계: debt_raw.csv 각 행(종목×결산기)에 최초 공시일(rcept_dt)을 붙인다.

사용: python s1_disclosure.py --pilot 005930,000810,...   (시범)
      python s1_disclosure.py --all                       (전체)
"""
import argparse
import json
import re
import time
from datetime import date, timedelta

import pandas as pd

from common import RAW, WORK, DISC, EXCLUDE, dart_get, dart_count

LIST_URL = "https://opendart.fss.or.kr/api/list.json"
CACHE = WORK / "dart_list"
CACHE.mkdir(parents=True, exist_ok=True)
RPT_RE = re.compile(r"^(?P<prefix>(\[[^\]]+\])*)\s*(?P<kind>사업보고서|반기보고서|분기보고서)\s*\((?P<y>\d{4})\.(?P<m>\d{2})\)")
KIND_BY_Q = {1: "분기보고서", 2: "반기보고서", 3: "분기보고서", 4: "사업보고서"}

log_rows = []


def log(code, corp, step, status, msg=""):
    log_rows.append(dict(ts=time.strftime("%Y-%m-%d %H:%M:%S"), 종목코드=code, corp_code=corp,
                         step=step, status=status, msg=msg))


# ---------------------------------------------------------------- DART list
def fetch_list(corp_code, ty):
    """corp_code의 1999~현재 공시 목록(pblntf_ty=ty) 전체. 캐시 사용."""
    f = CACHE / f"{corp_code}_{ty}.json"
    if f.exists():
        return json.loads(f.read_text(encoding="utf-8"))
    out, page = [], 1
    while True:
        r = dart_get(LIST_URL, dict(corp_code=corp_code, bgn_de="19990101", end_de="20261212",
                                    pblntf_ty=ty, page_no=page, page_count=100)).json()
        st = r.get("status")
        if st == "013":  # 데이터 없음
            break
        if st != "000":
            raise RuntimeError(f"list.json status={st} {r.get('message')}")
        out += r["list"]
        if page >= int(r.get("total_page", 1)):
            break
        page += 1
    f.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    return out


def periodic_table(lst):
    """정기보고서만 → (kind, end_ym) 별 최초 원본 제출.
    - 접두어 없는 보고서 = 원본. [첨부추가]는 첨부서류만 추가한 재제출이라(목록에 원본이 안 남는 경우가 많음)
      원본이 없을 때 대용으로 쓰고 corr_kind='첨부추가'로 표시.
    - [기재정정]/[첨부정정] 등만 있으면 corr_kind='정정' → 매칭 단계에서 legal_deadline으로 보낸다.
    - 제출일이 회계기간 말일 이전인 건(보고서명 기간 오기재)은 버린다."""
    recs = []
    for x in lst:
        mm = RPT_RE.match(x["report_nm"].strip())
        if not mm:
            continue
        end_ym = mm["y"] + mm["m"]
        if x["rcept_dt"] <= month_end(end_ym).strftime("%Y%m%d"):
            continue  # 기간 오기재
        pre = mm["prefix"] or ""
        recs.append(dict(kind=mm["kind"], end_ym=end_ym, pre=pre,
                         rcept_dt=x["rcept_dt"], rcept_no=x["rcept_no"], report_nm=x["report_nm"].strip()))
    cols = ["kind", "end_ym", "rcept_dt", "rcept_no", "report_nm", "corr_kind", "n_orig"]
    if not recs:
        return pd.DataFrame(columns=cols)
    df = pd.DataFrame(recs)
    res = []
    for (k, e), g in df.groupby(["kind", "end_ym"]):
        g = g.sort_values(["rcept_dt", "rcept_no"])
        orig = g[g.pre == ""]
        add = g[g.pre == "[첨부추가]"]
        if len(orig):
            r, ck = orig.iloc[0], ""
        elif len(add):
            r, ck = add.iloc[0], "첨부추가"
        else:
            r, ck = g.iloc[0], "정정"
        res.append(dict(kind=k, end_ym=e, rcept_dt=r.rcept_dt, rcept_no=r.rcept_no, report_nm=r.report_nm,
                        corr_kind=ck, n_orig=len(orig)))
    return pd.DataFrame(res)


# ---------------------------------------------------------------- 기간 계산
def q_end_ym(fy, q, m):
    """DataGuide 결산기 → 회계분기 말 YYYYMM.
    확인된 규칙: 결산월 M>=6이면 회계연도 라벨=종료연도(Q4 = FY년 M월),
    M<=5(3월·1월)이면 라벨=시작연도(Q4 = FY+1년 M월). Q1~Q3는 Q4에서 3개월씩 역산."""
    y4 = fy if m >= 6 else fy + 1
    idx = y4 * 12 + (m - 1) - 3 * (4 - q)
    return f"{idx // 12:04d}{idx % 12 + 1:02d}"


def month_end(ym):
    y, m = int(ym[:4]), int(ym[4:])
    nxt = date(y + (m == 12), m % 12 + 1, 1)
    return nxt - timedelta(days=1)


# ---------------------------------------------------------------- 거래일
def last_trading_days():
    ltd = {}
    for f in sorted((RAW / "fundamental").glob("*.csv")):
        v = pd.read_csv(f, dtype=str, nrows=1).iloc[0]["기준일"]
        ltd[f.stem] = v
    # 2026년: fundamental에 없음 → KRX 휴장일 반영한 임시값(2단계 수집 후 실제 기준일로 교체)
    ltd.update({"202601": "20260130", "202602": "20260227", "202603": "20260331",
                "202604": "20260430", "202605": "20260529", "202606": "20260630",
                "202607": "20260731", "202608": "20260831", "202609": "20260930",
                "202610": "20261030", "202611": "20261130", "202612": "20261230"})
    # KOSPI 지수(KS11) 일별 날짜로 확인한 실제 월말 거래일이 있으면 덮어씀 (2026-12는 진행 중이라 제외)
    f = WORK / "ltd_from_ks11.json"
    if f.exists():
        for k, v in json.loads(f.read_text()).items():
            if k not in ltd or k >= "202601":
                if k != "202612":
                    ltd[k] = v
    return ltd


LTD = None


def usable_from(rcept_dt):
    ym = rcept_dt[:6]
    ld = LTD.get(ym)
    note = ""
    if ld is None:  # 1999년 등 거래일 정보 없음 → 달력상 마지막 평일로 근사
        d = month_end(ym)
        while d.weekday() >= 5:
            d -= timedelta(days=1)
        ld = d.strftime("%Y%m%d")
        note = "ltd_approx"
    if rcept_dt < ld:
        return ym, note
    y, m = int(ym[:4]), int(ym[4:])
    return f"{y + (m == 12):04d}{m % 12 + 1:02d}", note


# ---------------------------------------------------------------- 매칭
def match_code(code, corp_code, rows, ptab):
    out = []
    keyset = set(zip(ptab.kind, ptab.end_ym)) if len(ptab) else set()
    annual_months = sorted({int(e[4:]) for k, e in keyset if k == "사업보고서"})
    for _, r in rows.iterrows():
        fy, q, m0 = int(r.회계연도), int(r.분기), int(r.결산월)
        kind = KIND_BY_Q[q]
        notes = []
        # DataGuide의 결산월은 현재 값 하나뿐 → 결산월을 바꾼 회사(예: 보험·증권 3월→12월)는
        # 그 회계연도에 실제 사업보고서가 있는 결산월을 사용
        m = m0
        if ("사업보고서", q_end_ym(fy, 4, m0)) not in keyset:
            for alt in annual_months:
                if alt != m0 and ("사업보고서", q_end_ym(fy, 4, alt)) in keyset:
                    m = alt
                    notes.append(f"fy_month={alt}")
                    break
        end = q_end_ym(fy, q, m)
        if (kind, end) not in keyset:  # 결산월 변경 이행연도 등: 보고서 종류까지 맞는 다른 결산월
            for alt in [m0] + annual_months:
                if alt != m and (kind, q_end_ym(fy, q, alt)) in keyset:
                    end = q_end_ym(fy, q, alt)
                    notes.append(f"fy_month_kindfit={alt}")
                    break
        rec = dict(종목코드=code, 결산기=r.결산기, 주재무제표구분=r.주재무제표구분, corp_code=corp_code,
                   rcept_no=None, rcept_dt=None, report_nm=None, match_method="none",
                   usable_from_ym=None, note="", period_end=end)
        hit = ptab[(ptab.kind == kind) & (ptab.end_ym == end)] if len(ptab) else ptab
        if len(hit) == 0 and len(ptab):
            other = ptab[ptab.end_ym == end]
            if len(other):
                notes.append("type_mismatch:" + "/".join(other.kind))
        if len(hit):
            h = hit.iloc[0]
            if h.corr_kind == "정정":  # 원본 없이 정정공시만 → 원본 제출일을 알 수 없음
                notes.append(f"only_correction_in_list:{h.rcept_dt}:{h.report_nm}")
            else:
                rec.update(rcept_no=h.rcept_no, rcept_dt=h.rcept_dt, report_nm=h.report_nm,
                           match_method="dart_original")
                if h.corr_kind == "첨부추가":
                    notes.append("first_in_list_is_첨부추가")
        has_val = pd.notna(r.주재무제표구분) or pd.notna(r.부채총계)
        if rec["match_method"] == "none" and has_val:
            e = month_end(end)
            dl = e + timedelta(days=90 if q == 4 else 45)
            rec.update(rcept_dt=dl.strftime("%Y%m%d"), match_method="legal_deadline")
        if not has_val:
            notes.append("no_value")
        if rec["rcept_dt"]:
            u, n2 = usable_from(rec["rcept_dt"])
            rec["usable_from_ym"] = u
            if n2:
                notes.append(n2)
        rec["note"] = ";".join(notes)
        out.append(rec)
    return out


def pick_ambiguous(code, cands, rows):
    """후보 corp 중 debt_raw 기간과 정기보고서가 가장 많이 겹치는 것."""
    best, best_n = None, 0
    ends = {(KIND_BY_Q[int(r.분기)], q_end_ym(int(r.회계연도), int(r.분기), int(r.결산월)))
            for _, r in rows.iterrows()}
    for c in cands:
        try:
            pt = periodic_table(fetch_list(c, "A"))
        except Exception as e:  # noqa
            log(code, c, "ambiguous_fetch", "fail", str(e))
            continue
        n = sum((k, e) in ends for k, e in zip(pt.kind, pt.end_ym))
        if n > best_n:
            best, best_n = c, n
    return best, best_n


def listing_window():
    """returns/에서 종목별 상장(관측) 첫 달·마지막 달 (YYYYMM)."""
    frames = []
    for per in ["warmup_2000", "train_2001_2021", "test_2022_2025"]:
        for v in ["raw_month_end_market_cap", "adjusted_monthly_return"]:
            frames.append(pd.read_csv(RAW / "returns" / f"{per}__{v}.csv", dtype=str).set_index("month"))
    w = {}
    for c in frames[0].columns:
        ms = sorted(set().union(*[set(f.index[f[c].notna()]) for f in frames]))
        if ms:
            w[c] = (ms[0].replace("-", ""), ms[-1].replace("-", ""))
    return w


def main():
    global LTD
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", default="")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--audit", action="store_true", help="F(외부감사) 목록도 받아 비교")
    a = ap.parse_args()
    LTD = last_trading_days()

    debt = pd.read_csv(RAW / "debt_raw.csv", dtype={"종목코드": str}, encoding="utf-8-sig")
    cmap = pd.read_csv(WORK / "corp_map_auto.csv", dtype=str).set_index("종목코드")
    codes = a.pilot.split(",") if a.pilot else sorted(debt.종목코드.unique())
    tag = "pilot" if a.pilot else "full"
    outdir = DISC if a.all else WORK / "pilot"
    outdir.mkdir(parents=True, exist_ok=True)

    LW = listing_window()
    all_rows, map_rows, audit_rows = [], [], []
    for i, code in enumerate(codes, 1):
        rows = debt[debt.종목코드 == code]
        info = cmap.loc[code] if code in cmap.index else None
        corp, method = (None, "none")
        if info is not None:
            corp, method = info.corp_code if pd.notna(info.corp_code) else None, info.method
            if method == "name_ambiguous" and pd.notna(info.candidates):
                corp, n = pick_ambiguous(code, info.candidates.split("|"), rows)
                method = f"name_ambiguous_resolved(n={n})" if corp else "name_ambiguous_unresolved"
        ptab = pd.DataFrame(columns=["kind", "end_ym"])
        if corp:
            try:
                ptab = periodic_table(fetch_list(corp, "A"))
                log(code, corp, "list_A", "ok", f"periodic={len(ptab)}")
            except Exception as e:  # noqa
                log(code, corp, "list_A", "fail", str(e))
            if a.audit:
                try:
                    for x in fetch_list(corp, "F"):
                        audit_rows.append({**x, "종목코드": code})
                except Exception as e:  # noqa
                    log(code, corp, "list_F", "fail", str(e))
        else:
            log(code, None, "corp_map", "none", method)
        res = match_code(code, corp, rows, ptab)
        if code in EXCLUDE:
            for r in res:
                r["note"] = ";".join(x for x in [r["note"], "excluded_code"] if x)
        lw = LW.get(code)
        for r in res:
            if lw is None:
                r["in_listing"] = False
            else:
                y, mo = int(lw[0][:4]), int(lw[0][4:])
                lo = f"{y - 1:04d}{mo:02d}"  # 상장 12개월 전 분기부터 (상장 직후 쓰일 수 있는 값)
                r["in_listing"] = lo <= r["period_end"] <= lw[1]
            if not r["in_listing"]:
                r["note"] = ";".join(x for x in [r["note"], "outside_listing"] if x)
        n_ok = sum(r["match_method"] == "dart_original" for r in res)
        if corp and method.startswith("name") and n_ok == 0:
            # 이름으로만 찾은 corp인데 정기보고서가 하나도 안 맞음 → 동명이사 가능성, corp_code 비움
            for r in res:
                r["corp_code"] = None
                r["note"] = ";".join(x for x in [r["note"], f"name_match_unverified:{corp}"] if x)
            method += "_unverified"
            corp = None
        all_rows += res
        map_rows.append(dict(종목코드=code, corp_code=corp, map_method=method, rows=len(res),
                             dart_matched=n_ok, periodic_reports=len(ptab)))
        print(f"[{i}/{len(codes)}] {code} corp={corp} ({method}) dart={n_ok}/{len(res)} calls={dart_count()}",
              flush=True)

    out = pd.DataFrame(all_rows)
    cols = ["종목코드", "결산기", "주재무제표구분", "corp_code", "rcept_no", "rcept_dt", "report_nm",
            "match_method", "usable_from_ym", "note"]
    out[cols].to_csv(outdir / "debt_disclosure_dates.csv", index=False, encoding="utf-8-sig")
    out.to_csv(outdir / "_detail_with_period_end.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(map_rows).to_csv(outdir / "corp_map_used.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(log_rows).to_csv(outdir / f"collect_log_{tag}.csv", index=False, encoding="utf-8-sig")
    if audit_rows:
        pd.DataFrame(audit_rows).to_csv(outdir / "audit_F_list.csv", index=False, encoding="utf-8-sig")
    print("done. rows:", len(out), "calls today:", dart_count())


if __name__ == "__main__":
    main()
