"""Merge DataGuide 6 debt-ratio exports into one long CSV and run integrity checks.

Input : dataguide_out/dg_debt_g<N>_<start>_<end>.xlsx  (DataGuide 회계기준 output, 코드 x 기간 형식)
        dataguide_out/codes_g<N>.txt                     (the codes requested for group N)
Output: dataguide_out/debt_raw.csv (utf-8-sig)

Each xlsx may hold several DataGuide blocks (a later run was saved over a copy of an
earlier workbook). Only rows whose code belongs to that file's group are kept, so
blocks from other groups and the 1-stock test are ignored. Columns are mapped by the
DataGuide item code row, not by position, because item order differs between runs.
Values are kept exactly as DataGuide returned them (amounts in 천원, ratio in %).
Empty cells stay NaN.

Usage: python -I scripts/dataguide/merge_debt.py [dataguide_out_dir]
"""
import re
import sys
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd

ITEMS = {
    "M000102001": "부채비율",
    "M000902001": "부채총계",
    "M000903001": "자본총계",
    "M000903030": "부채및자본총계",
    "CP10002200": "결산월",
    "CP30800010": "주재무제표구분",
}
QUARTER = {"1st-Quarter": 1, "Semi-Annual": 2, "3rd-Quarter": 3, "결산": 4}
KEY_COLS = ["코드", "코드명", "결산월", "회계연도", "분기"]


def read_blocks(path, wanted_codes):
    """Yield DataFrames, one per DataGuide block, restricted to wanted_codes."""
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    for ws in wb.worksheets:
        rows = list(ws.iter_rows(values_only=True))
        for h, r in enumerate(rows):
            if not r or "코드" not in r or h < 2:
                continue
            c0 = r.index("코드")
            if tuple(r[c0:c0 + 5]) != tuple(KEY_COLS):
                continue
            item_codes = rows[h - 2][c0 + 5:]
            cols = [ITEMS.get(str(c).strip()) if c is not None else None for c in item_codes]
            recs = []
            for x in rows[h + 1:]:
                if not x or x[c0] is None:
                    if recs:
                        break
                    continue
                if x[c0] == "코드":
                    break
                recs.append(x[c0:c0 + 5 + len(cols)])
            if not recs:
                continue
            df = pd.DataFrame(recs, columns=KEY_COLS + [c or f"_x{i}" for i, c in enumerate(cols)])
            df = df.loc[:, ~df.columns.duplicated()]
            df = df[df["코드"].isin(wanted_codes)]
            # skip annual-only test blocks: the real runs are quarterly (분기 누적)
            if len(df) and df["분기"].isin(["1st-Quarter", "Semi-Annual", "3rd-Quarter"]).any():
                yield ws.title, df[[c for c in df.columns if not c.startswith("_x")]]


def main():
    out_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[2] / "dataguide_out"
    files = sorted(out_dir.glob("dg_debt_g*_*.xlsx"))
    files = [f for f in files if not f.name.startswith("~$")]
    if not files:
        sys.exit(f"no dg_debt_g*.xlsx in {out_dir}")

    frames, report = [], []
    requested_all = []
    for f in files:
        g = int(re.match(r"dg_debt_g(\d+)_", f.name).group(1))
        wanted = (out_dir / f"codes_g{g}.txt").read_text().split()
        requested_all += wanted
        got = []
        for sheet, df in read_blocks(f, set(wanted)):
            df.insert(0, "_group", g)
            got.append(df)
            print(f"{f.name} [{sheet}] {len(df)} rows, {df['코드'].nunique()} codes")
        if not got:
            print(f"WARNING {f.name}: no block with group {g} codes")
            continue
        gdf = pd.concat(got, ignore_index=True).drop_duplicates(subset=["코드", "회계연도", "분기"], keep="last")
        frames.append(gdf)
        report.append((g, f.name, len(wanted), gdf["코드"].nunique(), len(gdf)))

    raw = pd.concat(frames, ignore_index=True)
    out = pd.DataFrame({
        "종목코드": raw["코드"].str[1:],          # 'A' removed, leading zeros kept (string)
        "회계연도": raw["회계연도"].astype(int),
        "분기": raw["분기"].map(QUARTER).astype("Int64"),
        "결산월": pd.to_numeric(raw["결산월"], errors="coerce").astype("Int64"),
        "주재무제표구분": raw["주재무제표구분"],
        "부채비율": pd.to_numeric(raw["부채비율"], errors="coerce"),
        "부채총계": pd.to_numeric(raw["부채총계"], errors="coerce"),
        "자본총계": pd.to_numeric(raw["자본총계"], errors="coerce"),
        "부채및자본총계": pd.to_numeric(raw.get("부채및자본총계"), errors="coerce"),
    })
    out.insert(1, "결산기", out["회계연도"].astype(str) + "Q" + out["분기"].astype(str))
    out = out.sort_values(["종목코드", "회계연도", "분기"]).reset_index(drop=True)
    for c in ["부채비율", "부채총계", "자본총계", "부채및자본총계"]:
        out[c] = out[c].astype(float)  # NaN stays NaN; nothing is filled

    csv = out_dir / "debt_raw.csv"
    out.to_csv(csv, index=False, encoding="utf-8-sig")

    print(f"\nsaved {csv}  ({len(out):,} rows, {out['종목코드'].nunique()} codes)\n")
    print(out.head(20).to_string())

    print("\n== 묶음별 ==")
    for g, name, n_req, n_got, n_rows in report:
        print(f"g{g}: requested {n_req}, returned {n_got} codes, {n_rows:,} rows  ({name})")

    req = sorted({c[1:] for c in requested_all})
    has_ratio = set(out.loc[out["부채비율"].notna(), "종목코드"])
    missing = [c for c in req if c not in set(out["종목코드"])]
    no_ratio = [c for c in req if c in set(out["종목코드"]) and c not in has_ratio]
    print(f"\n== 인식 실패 (행 없음): {len(missing)} ==\n{missing}")
    print(f"== 부채비율 전 기간 결측: {len(no_ratio)} ==\n{no_ratio}")

    print("\n== 연도별 부채비율 결측 비율 ==")
    print(out.groupby("회계연도")["부채비율"].apply(lambda s: round(s.isna().mean(), 3)).to_string())

    dup = out.duplicated(["종목코드", "결산기"]).sum()
    print(f"\n== (종목코드, 결산기) 중복: {dup} ==")

    calc = out["부채총계"] / out["자본총계"] * 100
    both = out["부채비율"].notna() & calc.notna() & np.isfinite(calc)
    diff = (out.loc[both, "부채비율"] - calc[both]).abs()
    print(f"== 부채비율 vs 부채총계/자본총계*100: 비교 {both.sum():,}행, "
          f"|차이|>1%p {int((diff > 1).sum())}행, >5%p {int((diff > 5).sum())}행 ==")
    neg_eq = (out["자본총계"] <= 0).sum()
    print(f"== 자본총계<=0 (자본잠식) 행: {neg_eq} ==")
    print("\n== 주재무제표구분 값 ==")
    print(out["주재무제표구분"].value_counts(dropna=False).to_string())


if __name__ == "__main__":
    main()
