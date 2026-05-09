#!/usr/bin/env python3
"""
Case-Level Deterrence Effectiveness Decomposition (Table 5 source).

For every country-month in which a deterrence action occurs
(da_diplomatic, da_military, da_economic, da_alliance == 1), trace
the NERI trajectory at 30- and 90-day horizons and emit a per-event
row to data/case_level_effectiveness.csv.

Columns written:
    crisis, dyad, doctrine, month, actions,
    NERI_pre, NERI_t, NERI_t1, NERI_t3, delta_1, delta_3

delta_1  = NERI_{t+1} − NERI_t   (30-day ΔNERI)
delta_3  = NERI_{t+3} − NERI_t   (90-day ΔNERI)

Negative values = de-escalatory.
"""

from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"

df = (pd.read_csv(DATA / "neri_scores.csv")
        .sort_values(["dyad", "year_month"])
        .reset_index(drop=True))
df["year_month"] = pd.to_datetime(df["year_month"], format="%Y-%m")

ACTIONS = {
    "da_diplomatic": "DD",
    "da_military":   "MD",
    "da_economic":   "ED",
    "da_alliance":   "AD",
}

CRISES = ["Kargil_1999", "NK_Crisis_2003", "Iran_Crisis_2012",
          "Korea_2017", "Russia_Ukraine_22"]

rows = []
for cname in CRISES:
    sub = df[df["crisis_name"] == cname].sort_values("year_month")
    if sub.empty:
        continue
    doctrine = sub["nuclear_doctrine"].iloc[0]
    dyad     = sub["dyad"].iloc[0]

    for _, r in sub.iterrows():
        acts = [a for col, a in ACTIONS.items() if r[col] == 1]
        if not acts:
            continue
        t = r["year_month"]
        idx = df[(df["dyad"] == dyad) & (df["year_month"] == t)].index[0]
        pre = df.loc[idx - 1, "NERI"]         if idx > 0                else np.nan
        t1  = df.loc[idx + 1, "NERI"]         if idx + 1 < len(df)      else np.nan
        t3  = df.loc[idx + 3, "NERI"]         if idx + 3 < len(df)      else np.nan
        rows.append({
            "crisis":   cname,
            "dyad":     dyad,
            "doctrine": doctrine,
            "month":    t.strftime("%Y-%m"),
            "actions":  ",".join(acts),
            "NERI_pre": pre,
            "NERI_t":   r["NERI"],
            "NERI_t1":  t1,
            "NERI_t3":  t3,
            "delta_1":  (t1 - r["NERI"]) if pd.notna(t1) else np.nan,
            "delta_3":  (t3 - r["NERI"]) if pd.notna(t3) else np.nan,
        })

out = pd.DataFrame(rows)
out.to_csv(DATA / "case_level_effectiveness.csv", index=False)
print(f"Wrote {len(out)} events to {DATA/'case_level_effectiveness.csv'}")
print(out.to_string(index=False))
