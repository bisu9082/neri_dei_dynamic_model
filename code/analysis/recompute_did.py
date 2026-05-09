#!/usr/bin/env python3
"""
Recompute Difference-in-Differences (DiD) estimates for the four
deterrence action types using CEM-style matching.

Why this script exists:
    The original dei_estimates.csv shipped with identical DiD values
    (+4.24, SE 7.84, p=0.591) for DD, MD, and AD — an artefact of an
    earlier pipeline bug in which three action types shared the same
    control pool. This script re-estimates DiD independently for each
    action type and overwrites the three DiD columns in-place.

Matching rule (per treated country-month with action k=1):
    - Control candidates: country-months with action k=0
    - Match on:  (nuclear_doctrine, regime_type, NERI_lag1 within ±5 points)
    - Outcome:   ΔNERI = NERI_{t+1} − NERI_t
    - Pair-wise DiD = treated ΔNERI − mean(matched-control ΔNERI)

Output:
    Overwrites columns {DiD_delta, DiD_SE, DiD_p} in data/dei_estimates.csv
"""

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t as tdist

np.random.seed(42)

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"

df = (pd.read_csv(DATA / "neri_scores.csv")
        .sort_values(["dyad", "year_month"])
        .reset_index(drop=True))
df["year_month"] = pd.to_datetime(df["year_month"], format="%Y-%m")
df["NERI_lag1"]  = df.groupby("dyad")["NERI"].shift(1)
df["NERI_next"]  = df.groupby("dyad")["NERI"].shift(-1)

ACTIONS = [
    ("Diplomatic_DD", "da_diplomatic"),
    ("Military_MD",   "da_military"),
    ("Economic_ED",   "da_economic"),
    ("Alliance_AD",   "da_alliance"),
]

results = {}
for label, col in ACTIONS:
    treated = df[df[col] == 1].copy()
    treated["delta_NERI"] = treated["NERI_next"] - treated["NERI"]
    treated = treated.dropna(subset=["delta_NERI", "NERI_lag1"])

    matched_deltas = []
    for _, row in treated.iterrows():
        pool = (df[(df[col] == 0) &
                   (df["nuclear_doctrine"] == row["nuclear_doctrine"]) &
                   (df["regime_type"]      == row["regime_type"])       &
                   (abs(df["NERI_lag1"] - row["NERI_lag1"]) <= 5)]
                .dropna(subset=["NERI_lag1", "NERI_next"]))
        if not pool.empty:
            pool = pool.copy()
            pool["delta_NERI"] = pool["NERI_next"] - pool["NERI"]
            matched_deltas.append(pool["delta_NERI"].mean())

    treated = treated.iloc[:len(matched_deltas)].copy()
    treated["did_pair"] = treated["delta_NERI"] - matched_deltas

    did   = treated["did_pair"].mean()
    se    = treated["did_pair"].sem()
    dfree = max(len(treated) - 1, 1)
    p     = 2 * (1 - tdist.cdf(abs(did / se), df=dfree)) if se > 0 else 1.0

    results[label] = {"DiD": round(did, 4),
                      "SE":  round(se, 4),
                      "p":   round(p, 4),
                      "n":   len(treated)}
    print(f"{label:16s}  n={len(treated):2d}  DiD={did:+7.3f}  "
          f"SE={se:5.3f}  p={p:.4f}")

# Write back
dei = pd.read_csv(DATA / "dei_estimates.csv")
for k, r in results.items():
    mask = dei["action_type"] == k
    dei.loc[mask, "DiD_delta"] = r["DiD"]
    dei.loc[mask, "DiD_SE"]    = r["SE"]
    dei.loc[mask, "DiD_p"]     = r["p"]
dei.to_csv(DATA / "dei_estimates.csv", index=False)
print(f"\nUpdated {DATA/'dei_estimates.csv'}")
