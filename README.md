# Paris Metro & RER Disruption Analysis

**Programming for Data Science — ESILV — Final project**

Team: **Alexandre Lorphelin (leader), Mathias SILVERT--LIS, Fakhar HUSSAIN SHAH**.  
Repository: https://github.com/WinterBete/paris-metro-rer-disruptions  
Dataset approval requested from the instructor; confirmation pending.

## Objective

Which Metro and RER lines accumulate the most recorded disruptions, which circumstances are associated with long disruptions, can we forecast their daily volume, and where are the high-count stations geographically concentrated?

We use the KDD process (selection, preprocessing, transformation, data mining, interpretation). The period is **1 January 2025 – 30 November 2026** (699 service days). We deliberately distinguish event versions from disruption episode-days: a unit is a unique service date, line and source incident ID with a disruption (pb) or interruption (bq) status. Updates are not independent incidents; disruption episodes continuing into a new service day are counted once on each day. Planned-only works and normal-status messages are excluded.

## Quick start

Python 3.11 or 3.12 recommended. From this folder, install the dependencies and open the notebook:

```bash
python -m pip install -r requirements.txt
jupyter notebook Lorphelin_notebook.ipynb
```

All cells can be run top-to-bottom. The last code block calls the main pipeline, writes CSVs and figures to `results/`, and updates the offline Plotly dashboard. The notebook contains every function, so no additional Python module import is required. If the notebook was downloaded alone, it downloads and filters the source data if the snapshots are missing; in that case, revisions of the live datasets could change results. For reproducibility, use the included snapshots.

Alternatively execute:

```bash
python analysis.py
```

Open `Lorphelin_dashboard.html` in a browser (no server, internet connection or API key required). The charts support hover and zoom.

## Repository contents

- `Lorphelin_notebook.ipynb` — executed notebook, exploration, documented code and four indicators.
- `Lorphelin_dashboard.html` — evidence of a working visualization prototype.
- `analysis.py` — the same Python pipeline in script form.
- `requirements.txt` — installation instructions.
- `data/` — source snapshots.
- `results/` — reproducible tables, plots and metrics.

## Data sources and licences

1. **RATP Status**, independent archive of the traffic-information messages originally supplied by Île-de-France Mobilités (PRIM). Source: [historical export](https://ratpstatus.fr/export/historique_incidents.csv), [archive and licence](https://ratpstatus.fr/export/). ODbL 1.0. Snapshot collected 8 December 2026, filtered to Metro and RER A–E and service dates 2025-01-01 through 2026-11-30 without changing the original variable names. `incidents_snapshot.csv.gz` retains all 20 fields and 65,249 event-update rows. The derived database is available under the same ODbL terms: https://opendatacommons.org/licenses/odbl/1-0/.
2. **Île-de-France Mobilités**, [Gares et stations du réseau ferré d'Île-de-France (par ligne)](https://www.data.gouv.fr/datasets/gares-et-stations-du-reseau-ferre-dile-de-france-par-ligne), Licence Ouverte / Open Licence 2.0. The official geographic register contains station names, line identifiers and official coordinates. Snapshot collected 8 December 2026. Used to interpret the spatial dimension and as a genuine external dataset.

## Four queries and results

| Query | Method | Interpretation |
|---|---|---|
| Q1: Disruption frequency and cumulative duration per line | Pandas groupby | Metro 13 leads by episode-days (3,680), while RER C leads by recorded cumulative duration. Counts do not adjust for service volume or ridership. |
| Q2: Circumstances associated with long episodes | Apriori, support ≥1%, confidence ≥25%, lift >1 | External / safety + off-peak has 79.7% confidence and 2.54 lift; association is not a causal claim. |
| Q3: Forecast recorded daily episode-days | Prophet with weekly seasonality; chronological 28-day holdout, seasonal-naive benchmark | Prophet MAE 8.74, seasonal-naive MAE 7.82. The simpler benchmark performs better on this holdout; the forecast is exploratory, not operational. |
| Q4: Geographic clustering of high-count stations | Rule-based station matching and DBSCAN (Haversine radius 0.9 km, 3 stations) | 17,713 episodes matched a single station (62.1%); six clusters across the highest-count stations. No arbitrary coordinates assigned to unmatched or ambiguous messages. |

### Limitations

This archive reflects **published alerts**, not all delays or individual train journeys; a missing alert is not proof of normal service. Duration is the source's daily aggregate disruption + blockage minutes, not passenger delay. Simultaneous events may overlap, so cumulative hours are not unique line closure hours. Stations are inferred conservatively from names in reason clauses, not exact incident GPS points; announcements may be imprecise and the words may sometimes refer to a sector rather than an exact location. The current station register may differ from the historical network. The model learns recorded daily patterns and does not predict specific failures. Rates cannot be compared as reliability per passenger or train without an exposure denominator.

## Verification

The code asserts unique episode keys, consistent grouped counts, no duplicate spatial matches, complete analysis calendar and frequent-rule support. Results and charts were generated from the included real snapshots. For dashboard interpretation, see the notebook markdown cells and on-page notes.
