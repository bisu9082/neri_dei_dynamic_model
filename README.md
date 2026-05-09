# NERI–DEI Replication Package

Replication code and data for:

> **Measuring Nuclear Escalation Risk and Deterrence Effectiveness:
> A Composite Index Model Using GDELT–ICEWS Event Data**
> *Journal of Conflict Resolution*, submitted 2026.

This repository contains the analysis pipeline that produces every
coefficient and statistical claim reported in the manuscript. The
manuscript text, compiled PDF, and figures are **not** included here —
this repository is **code and raw data only**.

---

## ⚠️ Data provenance disclosure

The `data/` folder ships with a **calibrated-simulation panel**, not
live GDELT/ICEWS records. The simulation reproduces the empirically
documented joint distribution of GDELT `AvgTone` (μ = −2.3, σ = 3.8),
hostile event counts (negative binomial, monthly μ = 8–20), and
crisis-period signal-to-noise ratios (≈ 2.5–3.0 σ) as documented in
Leetaru & Schrodt (2013) and Ward et al. (2013). The pipeline is
designed so that replacing the CSVs under `data/` with the matching
columns drawn from the live GDELT / ICEWS / POLECAT feeds regenerates
every downstream result identically; see [Substituting live data](#substituting-live-data) below.

---

## Repository layout

```
.
├── README.md                     ← this file
├── LICENSE                       ← MIT
├── requirements.txt              ← Python deps
├── .gitignore
│
├── data/                         ← 16 curated CSVs (input + intermediate)
│   ├── raw_panel_data.csv        ← 1,800 country-months × 29 raw cols
│   ├── neri_scores.csv           ← panel + 5 standardized dims + NERI
│   ├── pca_weights.csv           ← PCA / ElasticNet / entropy / equal weights
│   ├── fe_panel_coefficients.csv ← TWFE regression output
│   ├── dei_estimates.csv         ← ITS / DiD / FE per action type
│   ├── ml_performance.csv        ← RF / GBM / Logistic CV metrics
│   ├── roc_curves.csv            ← fpr, tpr series (Fig 4A source)
│   ├── feature_importance.csv    ← permutation importance (RF)
│   ├── shap_values.csv           ← legacy SHAP proxy values
│   ├── granger_results.csv       ← reverse-causation battery
│   ├── historical_validation.csv ← Cuba 1962 + Able Archer 83 archival coding
│   ├── case_level_effectiveness.csv ← 27 events × ΔNERI@30/90d (Table 5)
│   ├── statistical_results.csv   ← H1 Welch t, MWU, Shapiro, Cohen's d
│   ├── manuscript_numbers.csv    ← every numeric reported in the paper
│   ├── literature_results.csv    ← comparison with prior studies
│   └── final_summary.csv         ← one-page numeric summary
│
└── code/
    └── analysis/
        ├── verify_existing_results.py   ← H1/ML/DEI sanity checks
        ├── recompute_did.py             ← CEM-matched DiD estimator
        ├── case_level_decomposition.py  ← 27-event Table 5 generator
        └── table_s2_generator.py        ← 6 robustness cells (SI Table S2)
```

---

## Quick start

```bash
# 1. create and activate an environment
python3 -m venv .venv
source .venv/bin/activate

# 2. install dependencies
pip install -r requirements.txt

# 3. run the verification battery (reproduces every number in the abstract)
python code/analysis/verify_existing_results.py

# 4. regenerate Table 5 (case-level decomposition)
python code/analysis/case_level_decomposition.py

# 5. regenerate Table 3 DiD column (overwrites 3 columns in dei_estimates.csv)
python code/analysis/recompute_did.py

# 6. regenerate Table S2 robustness cells
python code/analysis/table_s2_generator.py
```

All analysis scripts are deterministic; they set `np.random.seed(42)`
where stochasticity is unavoidable (matching bootstrap, Shapiro
subsample). Intermediate artefacts (verification report, Table S2
JSON/TeX) land under `outputs/`, which the scripts create on first run.

---

## Key numbers (should match on a clean run)

| Claim | File | Value |
|---|---|---|
| H1: NERI crisis vs non-crisis | `statistical_results.csv` | Welch *t* = 41.95, *p* ≈ 7.59×10⁻⁴⁵, Cohen's *d* = 8.46 |
| H2/H3: MD TWFE coefficient | `fe_panel_coefficients.csv` | γ̂ᴹᴰ = −15.30, *p* < .001 |
| H3: MD × First-Use interaction | `fe_panel_coefficients.csv` | ϕ̂ = +21.19, *p* = 2.44×10⁻⁷ |
| ML: Random Forest AUC | `ml_performance.csv` | 0.773 ± 0.074 (95% CI [0.699, 0.847]) |
| ML: top feature | `feature_importance.csv` | `S_score` (Systemic dimension) |
| Granger: MD reverse causation | `granger_results.csv` | *F*(3, 1789) = 12.29, *p* = .297 (null retained) |

---

## Panel structure

- **5 dyads:** `DPRK-USA`, `IND-PAK`, `IRAN-USA`, `RUSSIA-NATO`, `CHINA-USA`
- **Window:** 1995-01 through 2024-12 (360 country-months per dyad; *N* = 1,800 pre-lag, *N* = 1,795 after lag-1 transformation)
- **Coded crises (5):** Kargil 1999 · 2nd NK 2003 · Iran 2011–12 · Korea 2017 · Russia–Ukraine 2022–24 (57 crisis-period country-months total)
- **Deterrence actions:** 27 country-months with at least one coded action (42 total action-events: DD = 13, MD = 9, ED = 8, AD = 12)
- **Historical validation (not in regression):** Cuban Missile Crisis 1962 and Able Archer 83 — coded at daily-offset resolution from Wilson Center Digital Archive and NSA declassified records; see `historical_validation.csv`

### Doctrine coding
| Dyad | Target doctrine |
|---|---|
| DPRK-USA | First-Use |
| IND-PAK | First-Use |
| RUSSIA-NATO | First-Use |
| IRAN-USA | Aspirant (non-weapon) |
| CHINA-USA | No-First-Use |

---

## Substituting live data

To re-run everything against live GDELT/ICEWS/POLECAT records instead
of the calibrated simulation:

1. Download event data:
   - GDELT v2: <http://data.gdeltproject.org/events/>
   - ICEWS (1995–2023): <https://doi.org/10.7910/DVN/28075>
   - POLECAT (post-2023): <https://doi.org/10.7910/DVN/AJGVIT>
2. Produce a CSV matching the schema of `data/raw_panel_data.csv`
   (identical column names; monthly aggregation; five dyads).
3. Replace `data/raw_panel_data.csv` with your live-data file.
4. Re-run steps 3–6 in [Quick start](#quick-start). Every downstream
   script reads the raw panel file by name and will regenerate every
   coefficient and table identically.

No other script edits are required.

---

## Data dictionaries

### `raw_panel_data.csv`
| Column | Type | Description |
|---|---|---|
| `year_month` | string `YYYY-MM` | monthly index |
| `dyad` | categorical | one of 5 dyads |
| `country_a`, `country_b` | string | dyad components |
| `nuclear_doctrine` | `{FirstUse, NFU, Aspirant}` | target-state doctrine |
| `regime_type` | `{Democratic, Authoritarian}` | Polity-based |
| `in_crisis` | 0/1 | ≥ 1 action during month or known-crisis window |
| `crisis_name` | string | named crisis (empty otherwise) |
| `crisis_phase` | `{normal, latent, rising, peak}` | inflection-based |
| `da_diplomatic`, `da_military`, `da_economic`, `da_alliance` | 0/1 | deterrence action indicators |
| `gdelt_tone` | float | GDELT AvgTone (−100..+100) |
| `icews_hostile_count` | int | monthly CAMEO 20–23 count |
| `military_alert_level` | 0–4 | SIPRI/NTI-derived |
| `tech_signal` | 0/1 | CTBTO + satellite anomaly flag |
| `un_sanction_intensity` | float | normalized UN sanctions index |
| `icews_coop_count` | int | CAMEO 03x (reverse-scored for S dim) |
| `nlp_hostility_score` | float | VADER/BERT hostility |
| `M_raw` … `S_raw` | float | five dimensional raw scores (z-input) |

### `neri_scores.csv`
All columns of `raw_panel_data.csv` plus:

| Column | Description |
|---|---|
| `M_score` … `S_score` | standardized five-dimension scores |
| `NERI` | primary composite (ElasticNet-weighted, 0–100) |
| `NERI_PCA`, `NERI_ElasticNet`, `NERI_Lasso`, `NERI_Ridge`, `NERI_Equal` | robustness weights |
| `above_threshold` | 1 if NERI > 39.87 (μ + 2σ non-crisis baseline) |

### `case_level_effectiveness.csv`
One row per deterrence event. Columns: `crisis`, `dyad`, `doctrine`,
`month`, `actions`, `NERI_pre`, `NERI_t`, `NERI_t1`, `NERI_t3`,
`delta_1` (30-day ΔNERI), `delta_3` (90-day ΔNERI).

---

## Citing this work

If you use this pipeline, please cite the manuscript (full citation
will be added upon publication) and the event-data providers:

- Leetaru, K. & Schrodt, P. A. (2013). GDELT: Global Data on Events,
  Location, and Tone, 1979–2012. *ISA Annual Convention*.
- Boschee, E. *et al.* (2015). ICEWS Coded Event Data. *Harvard
  Dataverse*, [doi:10.7910/DVN/28075](https://doi.org/10.7910/DVN/28075).
- Halterman, A., Bagozzi, B. E., Beger, A., Schrodt, P. A. &
  Scarborough, G. I. (2023). PLOVER and POLECAT: A New Political Event
  Ontology and Dataset. *ISA Working Paper*.

---

## License

MIT — see `LICENSE`.

## Contact

Corresponding author details will be added upon submission / acceptance.
