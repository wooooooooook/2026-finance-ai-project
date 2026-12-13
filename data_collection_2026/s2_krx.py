"""2단계 trading_flow 15개 폴더 + fundamental (pykrx, 기존 방식 그대로). KRX 로그인 필요(.env의 KRX_ID/KRX_PW).

기존 방식
- price_change: get_market_price_change(월 첫 거래일, 마지막 거래일, KOSPI)
- foreign_holding: get_exhaustion_rates_of_foreign_investment(마지막 거래일, KOSPI)
- net_*: get_market_net_purchases_of_equities(첫 거래일, 마지막 거래일, KOSPI, 투자자)
- fundamental: get_market_fundamental(마지막 거래일, KOSPI) + 기준일 컬럼
거래일은 KOSPI 지수(KS11) 일별 날짜로 정한다.

사용: python s2_krx.py --months 202512 --verify   (raw_2026/_meta/verify_202512/ 에 받아 기존 파일과 비교)
      python s2_krx.py --months 202601-202606       (raw_2026/trading_flow/, raw_2026/fundamental/ 저장)
"""
import argparse
import time

import common  # noqa: F401  (.env → 환경변수, pykrx import 전에)
from common import RAW, RAW26

import pandas as pd
import FinanceDataReader as fdr
from pykrx import stock

INVESTORS = {
    "net_financial_investment": "금융투자", "net_insurance": "보험", "net_trust": "투신",
    "net_private_equity": "사모", "net_bank": "은행", "net_other_finance": "기타금융",
    "net_pension": "연기금", "net_institution_total": "기관합계", "net_other_corporation": "기타법인",
    "net_individual": "개인", "net_foreign": "외국인", "net_other_foreign": "기타외국인", "net_all": "전체",
}
DELAY = 1.0
META = RAW26 / "_meta"
log_rows = []


def month_days():
    k = fdr.DataReader("KS11", "2025-11-01", "2026-11-30")
    s = k.index.to_series()
    g = s.groupby(s.index.strftime("%Y%m"))
    return {m: (v.min().strftime("%Y%m%d"), v.max().strftime("%Y%m%d")) for m, v in g}


def call(fn, *a, **k):
    last = None
    for i in range(3):
        try:
            df = fn(*a, **k)
            time.sleep(DELAY)
            return df
        except Exception as e:  # noqa
            last = e
            time.sleep(3 * (i + 1))
    raise last


def save(df, path, idx_name="티커"):
    path.parent.mkdir(parents=True, exist_ok=True)
    df.index.name = idx_name
    df.to_csv(path, encoding="utf-8-sig")


def collect_month(ym, first, last, root):
    jobs = [("price_change", lambda: stock.get_market_price_change(first, last, market="KOSPI")),
            ("foreign_holding", lambda: stock.get_exhaustion_rates_of_foreign_investment(last, market="KOSPI"))]
    for folder, inv in INVESTORS.items():
        jobs.append((folder, lambda inv=inv: stock.get_market_net_purchases_of_equities(first, last, "KOSPI", inv)))
    for folder, fn in jobs:
        status, n, err = "ok", 0, ""
        try:
            df = call(fn)
            n = len(df)
            if n == 0:
                status = "empty"
            save(df, root / "trading_flow" / folder / f"{ym}.csv")
        except Exception as e:  # noqa
            status, err = "fail", repr(e)[:300]
        log_rows.append(dict(dataset="trading_flow", folder=folder, yyyymm=ym, first=first, last=last,
                             rows=n, status=status, error=err, ts=time.strftime("%Y-%m-%d %H:%M:%S")))
        print(ym, folder, status, n, flush=True)
    # fundamental
    status, n, err = "ok", 0, ""
    try:
        df = call(stock.get_market_fundamental, last, market="KOSPI")
        df.index.name = "티커"
        df = df.reset_index()
        df.insert(0, "기준일", last)
        n = len(df)
        p = root / "fundamental" / f"{ym}.csv"
        p.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(p, index=False, encoding="utf-8-sig")
    except Exception as e:  # noqa
        status, err = "fail", repr(e)[:300]
    log_rows.append(dict(dataset="fundamental", folder="fundamental", yyyymm=ym, first=first, last=last,
                         rows=n, status=status, error=err, ts=time.strftime("%Y-%m-%d %H:%M:%S")))
    print(ym, "fundamental", status, n, flush=True)


def compare_file(old_p, new_p, key="티커"):
    o = pd.read_csv(old_p, dtype={key: str}, encoding="utf-8-sig")
    n = pd.read_csv(new_p, dtype={key: str}, encoding="utf-8-sig")
    cols = [c for c in o.columns if c in n.columns and c not in (key, "종목명")]
    m = o.merge(n, on=key, how="outer", suffixes=("_o", "_n"), indicator=True)
    both = m[m._merge == "both"]
    eq = pd.Series(True, index=both.index)
    for c in cols:
        a, b = both[c + "_o"], both[c + "_n"]
        same = (a == b) | (a.isna() & b.isna())
        if pd.api.types.is_numeric_dtype(a) and pd.api.types.is_numeric_dtype(b):
            same |= (a - b).abs() <= 1e-9 * (1 + a.abs())
        eq &= same
    union = len(m)
    return dict(old_rows=len(o), new_rows=len(n), both=len(both), only_old=int((m._merge == "left_only").sum()),
                only_new=int((m._merge == "right_only").sum()), identical_rows=int(eq.sum()),
                match_rate=round(eq.sum() / union, 4) if union else None,
                cols_differ=",".join(c for c in cols if not ((both[c + "_o"] == both[c + "_n"]) |
                                                              (both[c + "_o"].isna() & both[c + "_n"].isna())).all()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--months", required=True)
    ap.add_argument("--verify", action="store_true")
    a = ap.parse_args()
    days = month_days()
    if "-" in a.months:
        s, e = a.months.split("-")
        months = [m for m in sorted(days) if s <= m <= e]
    else:
        months = a.months.split(",")
    root = META / f"verify_{'_'.join(months)}" if a.verify else RAW26
    for ym in months:
        f, l = days[ym]
        collect_month(ym, f, l, root)
    tag = "verify" if a.verify else f"{months[0]}_{months[-1]}"
    pd.DataFrame(log_rows).to_csv(META / f"krx_collect_log_{tag}.csv", index=False, encoding="utf-8-sig")

    if a.verify:
        rows = []
        for ym in months:
            for folder in ["price_change", "foreign_holding", *INVESTORS]:
                rows.append(dict(dataset=folder, yyyymm=ym,
                                 **compare_file(RAW / "trading_flow" / folder / f"{ym}.csv",
                                                root / "trading_flow" / folder / f"{ym}.csv")))
            rows.append(dict(dataset="fundamental", yyyymm=ym,
                             **compare_file(RAW / "fundamental" / f"{ym}.csv", root / "fundamental" / f"{ym}.csv")))
        r = pd.DataFrame(rows)
        r.to_csv(META / f"krx_verify_{tag}_{'_'.join(months)}.csv", index=False, encoding="utf-8-sig")
        print(r.to_string(index=False))


if __name__ == "__main__":
    main()
