"""dg_ret_g*_2025_2026.xlsx -> raw_2026/returns/*.csv + overlap check.
usage: python -I scripts/dataguide/build_returns_2026.py"""
import glob, os, sys
import numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "dataguide_out")
ITEMS = {"S410007900": "ret_period", "S410008100": "ret_1m", "S41000100F": "shares",
         "S410001250": "mcap_mil", "S41000060F": "price",
         "S410007700": "adj_px", "S41000080F": "volume"}

def read_block(path):
    blocks = []
    for sh, df in pd.read_excel(path, sheet_name=None, header=None).items():
        rows = df.index[df.iloc[:, 0].astype(str).eq("코드")]
        for r in rows:
            codes, names, items = df.iloc[r, 1:], df.iloc[r+1, 1:], df.iloc[r+3, 1:]
            body = df.iloc[r+6:, :]
            body = body[pd.to_datetime(body.iloc[:, 0], errors="coerce").notna()]
            month = pd.to_datetime(body.iloc[:, 0]).dt.strftime("%Y-%m")
            for j, (c, n, it) in enumerate(zip(codes, names, items), start=1):
                if not isinstance(c, str) or it not in ITEMS: continue
                blocks.append(pd.DataFrame({"month": month.values, "code": c[1:], "name": n,
                                            "var": ITEMS[it], "val": pd.to_numeric(body.iloc[:, j], errors="coerce").values}))
    return pd.concat(blocks)

long = pd.concat(read_block(p) for p in sorted(glob.glob(os.path.join(OUT, "dg_ret_g*_2025_2026.xlsx"))))
long = long.drop_duplicates(["month", "code", "var"], keep="last")
test = {v: pd.read_csv(os.path.join(ROOT, f"test_2022_2025__{v}.csv"), dtype={"month": str}).set_index("month")
        for v in ["adjusted_monthly_return", "raw_month_end_price", "raw_month_end_shares_outstanding",
                  "raw_month_end_market_cap", "isin", "company_name"]}
cols = [c for c in test["raw_month_end_price"].columns]
months = pd.period_range("2025-06", "2026-11", freq="M").strftime("%Y-%m")
W = {v: long[long["var"] == v].pivot(index="month", columns="code", values="val").reindex(index=months, columns=cols)
     for v in ITEMS.values()}
names = long.drop_duplicates(["month", "code"]).pivot(index="month", columns="code", values="name").reindex(index=months, columns=cols)
print("codes found:", long["code"].nunique(), "/", len(cols))

halt = W["volume"].eq(0)  # month-end no-trade -> blank (matches old files)
for k in W:
    if k != "volume": W[k] = W[k].mask(halt)
px = W["adj_px"]
out = {"adjusted_monthly_return_px": (px / px.shift(1) - 1).where(px.shift(1).notna()),
       "adjusted_monthly_return_period": W["ret_period"] / 100,
       "adjusted_monthly_return_1m": W["ret_1m"] / 100,
       "raw_month_end_price": W["price"],
       "raw_month_end_shares_outstanding": W["shares"],
       "raw_month_end_market_cap": W["price"] * W["shares"],
       "raw_month_end_market_cap_dg": W["mcap_mil"] * 1e6}
ov = [m for m in months if "2025-07" <= m <= "2025-12"]
rep = []
for k, v in out.items():
    base = k.replace("_period", "").replace("_px", "").replace("_1m", "").replace("_dg", "")
    a = v.loc[ov].stack(); b = test[base].reindex(index=ov, columns=cols).stack()
    j = pd.concat([a.rename("new"), b.rename("old")], axis=1)
    both = j.dropna(); rel = (both.new - both.old).abs() / both.old.abs().clip(lower=1e-9)
    tol = 1e-3 if "return" in base else 1e-6
    exact = ((both.new - both.old).abs() <= tol) if "return" in base else (rel <= tol)
    rep.append(dict(var=k, overlap_cells=len(j), both=len(both), only_new=int(j.old.isna().sum() - j.dropna(how="all").old.isna().sum() + (j.old.isna() & j.new.notna()).sum()) if False else int((j.old.isna() & j.new.notna()).sum()),
                    only_old=int((j.new.isna() & j.old.notna()).sum()), match_rate=float(exact.mean()) if len(both) else np.nan,
                    mean_abs_diff=float((both.new - both.old).abs().mean()) if len(both) else np.nan,
                    p99_abs_diff=float((both.new - both.old).abs().quantile(.99)) if len(both) else np.nan))
rep = pd.DataFrame(rep); print(rep.to_string())
# name check
nm = test["company_name"].reindex(index=ov, columns=cols).stack()
nn = names.loc[ov].stack()
jj = pd.concat([nn.rename("new"), nm.rename("old")], axis=1).dropna()
print("company_name match rate:", (jj.new == jj.old).mean(), "n=", len(jj))
if "--write" in sys.argv:
    best = sys.argv[sys.argv.index("--write") + 1]  # period|1m
    R = os.path.join(ROOT, "raw_2026"); os.makedirs(os.path.join(R, "returns"), exist_ok=True); os.makedirs(os.path.join(R, "_meta"), exist_ok=True)
    isin_last = test["isin"].ffill().iloc[-1]
    final = {"adjusted_monthly_return": out[f"adjusted_monthly_return_{best}"], "raw_month_end_price": out["raw_month_end_price"],
             "raw_month_end_shares_outstanding": out["raw_month_end_shares_outstanding"], "raw_month_end_market_cap": out["raw_month_end_market_cap"],
             "company_name": names.where(W["price"].notna()),
             "isin": pd.DataFrame([isin_last.values] * len(months), index=months, columns=cols).where(W["price"].notna())}
    for k, v in final.items():
        v.index.name = "month"
        v.loc["2026-01":"2026-11"].to_csv(os.path.join(R, "returns", f"2026__{k}.csv"), encoding="utf-8")
        v.loc["2025-07":"2025-12"].to_csv(os.path.join(R, "_meta", f"overlap_2025H2__{k}.csv"), encoding="utf-8")
    rep.to_csv(os.path.join(R, "_meta", "overlap_check.csv"), index=False, encoding="utf-8-sig")
    print("written to", R)
