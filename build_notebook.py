from pathlib import Path
import nbformat as nbf
import json
s=Path("analysis.py").read_text()
parts=s.split("# 1. Selection and exploration")
imports=parts[0]
rest="# 1. Selection and exploration"+parts[1]
headers=["# 1. Selection and exploration","# 2. Indicator 1 — grouping","# 3. Indicator 2 — Apriori","# 4. Indicator 3 — forecast","# 5. Indicator 4 — spatial enrichment and DBSCAN","# 6. Visualization","# 7. Main pipeline","if __name__"]
chunks=[rest[rest.index(a):rest.index(b)] for a,b in zip(headers,headers[1:])]
md,code=nbf.v4.new_markdown_cell,nbf.v4.new_code_cell
cells=[
md("""# Paris Metro & RER Disruption Analysis
**Programming for Data Science — ESILV — Final project**

**Team:** Alexandre Lorphelin (leader), Mathias SILVERT--LIS, Fakhar HUSSAIN SHAH  
**Repository:** [https://github.com/WinterBete/paris-metro-rer-disruptions](https://github.com/WinterBete/paris-metro-rer-disruptions)  
**Instructor dataset validation:** requested, pending confirmation.

## Phenomenon, data and objectives
An event reported to the public information system describes a disruption on a particular transport line. Its temporal dimension is the service date and timestamps, its spatial dimension is the network line and, where a message identifies it, a station, and its analytical dimension includes reason, status and duration. One source row corresponds to an event update, not necessarily a separate incident.

**Main dataset:** [RATP Status, historical incident export](https://ratpstatus.fr/export/historique_incidents.csv), based on PRIM / Île-de-France Mobilités (ODbL 1.0). The included snapshot was collected on 8 December 2026 then filtered to metro and RER A–E in the study period (1 January 2025 to 30 November 2026; no partial December). The official secondary dataset is [IDFM's station-by-line register](https://www.data.gouv.fr/datasets/gares-et-stations-du-reseau-ferre-dile-de-france-par-ligne), Open Licence 2.0. It has station names, line labels and geographic coordinates.

**KDD:** selection → preprocessing → transformation → data mining (aggregation, Apriori, forecasting, spatial clustering) → interpretation and dashboard. We use a Pandas DataFrame for tabular data, sets for transaction mining and NumPy arrays for clustering.

The analysis asks (1) which lines record the most episode-days, (2) which attributes are associated with long disruption durations, (3) how many episodes might be recorded in the next 14 days, and (4) which geographic areas concentrate high-count stations.

### Running the notebook
Use Python 3.11/3.12 and install the listed requirements (numpy, pandas, matplotlib, scikit-learn, prophet, plotly, jupyter). Place the included `data/` folder next to the notebook; if missing, the notebook retrieves the public source files (internet required and revised data may differ). Run all cells. Results and a standalone interactive HTML dashboard are written to the current folder. All methods are implemented as functions and invoked from `main()` at the end.
"""),code(imports),
md("""## 1. Data reading, exploration and preprocessing
We inspect table size, data types, missing values and the observed domain or range of every variable. Categorical and ID columns are summarized by distinct values and most frequent categories; text fields by character lengths; numeric and date variables by their minimum and maximum. Missing values are reported before transformations.

Group by **service date, line, incident ID**: the same incident ID can be repeated across service days and each recorded event can have several updates. One *episode-day* is a unique combination with status `pb` (disruption) or `bq` (interruption). Planned-only works (`tx`) and normal-status records (`ok`) are excluded. This does not claim that every remaining message corresponds to an independent physical fault.

The duration measure is disruption minutes + blockage minutes from the source daily aggregate, not the sum of repeated update rows. Missing components are treated as zero only if at least one component exists; invalid values are left missing. Missing duration is retained for counts and excluded from duration-based analysis. Source ID and day are retained to support deduplication; event-index, event end, and repeated source aggregates are not used as predictive features, because they represent updates rather than independent observations. Original messages are kept for geographic enrichment. Cause categories are analytically constructed from French text using explicit ordered rules (not source-defined categories); unknown reasons are retained. The analysis period and transport modes are fixed to prevent comparing partial periods or unrelated networks.
"""),code(chunks[0]),
md("""## 2. Query 1 — Which lines record the most disruption episodes?
**Method:** grouping by line and transport mode, then counting unique episode-day records. Calculate cumulative duration in hours as sum of known daily disruption/blocked minutes divided by 60; median duration is robust to long-lasting events. Overlapping disruption hours are not unique closure hours.

**Interpretation:** count measures the number of published disruption episode-days, not risk per traveller, trip or kilometre. A high count can result from more frequent service, different message policies or recurrent episodes.
"""),code(chunks[1]),
md("""## 3. Query 2 — Which conditions are associated with long disruptions?
**Method:** Apriori frequent itemset mining (course on frequent patterns and association rules). A transaction is an episode with known duration, represented by mode, cause family, time band, weekday/weekend and a binary duration category (at least 60 minutes vs shorter). AM peak is 07:00–09:59; PM peak 17:00–19:59; daytime is 10:00–16:59; all other hours are off peak.

Apriori starts with frequent single items, joins frequent itemsets and prunes any candidate whose subsets are not frequent. Minimum support = 1%, maximum itemset size = 3. We generate rules with long duration as consequent, keep confidence ≥25% and lift >1. For a rule A → B:

- Support = count(A ∪ B) / number of transactions.
- Confidence = count(A ∪ B) / count(A).
- Lift = confidence / proportion of transactions with B.

**Interpretation:** lift > 1 indicates that long duration occurs more often given these conditions than across the recorded transactions. It is an association, not causation or a passenger-level probability. Excluding unknown duration makes the denominator explicit.
"""),code(chunks[2]),
md("""## 4. Query 3 — How many episode-days might be recorded each day?
**Method:** daily aggregation, then Prophet additive forecasting of the daily time series with trend and weekly seasonality. There are fewer than two full years of history, so annual seasonality is disabled to avoid an unstable fit. Forecasts are nonnegative; 80% model uncertainty intervals are shown for future dates. Missing archive days, if present, remain NaN rather than being treated as zero.

**Evaluation:** hold out the last 28 service days chronologically (3 November to 30 November 2026). Fit on earlier observations only, then compare MAE (mean absolute error) and RMSE (root mean squared error) with a fixed weekly seasonal naive forecast repeating the last training week. Refit Prophet on the full analysis period for 14 days (1–14 December 2026).

**Interpretation:** MAE is average absolute prediction error in episode-days/day. A statistically complex model is not necessarily better; the simple benchmark is important. Forecasts describe the archive's daily volume, not the precise time or location of the next disruption.
"""),code(chunks[3]),
md("""## 5. Query 4 — Where are the high-count stations geographically concentrated?
**Method: spatial enrichment + DBSCAN.** Normalize French accent and punctuation variants, map Metro/RER names to the official station register, search only the reason/motif part of the text, require a preceding localization word and retain one unambiguous station across updates. No coordinate is imputed to an unknown location. Group matched episode-days by physical station ID.

Select stations with counts at or above the observed 75th percentile (rounded up). DBSCAN identifies connected dense groups of these high-count stations, with eps = 0.9 km and min_samples = 3 distinct stations. We use Haversine distance on latitude/longitude in radians (Earth radius 6,371 km). A label of -1 means noise; -2 means below the selection threshold.

**Interpretation:** marker size represents matched episode-day counts; colour indicates clusters. The result is a concentration of high-count *named stations*, not a map of exact incident coordinates. More central stations may be more frequently served or mentioned. Multiple stations in a cause clause are deliberately rejected. The unmatched fraction and noise are reported explicitly.
"""),code(chunks[4]),
md("""## 6. Visualization functions
The dashboard is a standalone HTML file with Plotly plots of the four queries, summary KPIs, hover details, zoom, source attribution and definitions. The static figures provide evidence even when interactive HTML is unavailable."""),
code(chunks[5]),
md("""## 7. Run the entire KDD pipeline, display results and launch the dashboard
The following function calls the collection, exploration, preprocessing, four indicators and visualization functions. Assertions check key uniqueness and consistency; all tables and plots are exported. The final block executes the pipeline from start to finish.
"""),code(chunks[6]),
code("""from IPython.display import display, Image, IFrame, FileLink
if __name__ == "__main__":
    results = main()
"""),
md("## 8. Exploration outputs\nThe snapshot has 65,249 rows and 20 columns. The station register has 1,287 rows and 29 columns. The full range and missing-value report is printed for both source tables."),
code("""print("INCIDENTS:", results["raw"].shape)
display(results["raw"].head(3).drop(columns=["message evenement"]))
display(results["summary"])
print("STATIONS:", results["station_raw"].shape)
display(results["station_summary"])
print("Analysis episode-days:", len(results["episodes"]))
print("Known duration:", results["episodes"].duration_min.notna().sum())
display(results["episodes"][["day","line","cause_group","duration_min","period","interrupted"]].head())
"""),
md("### Q1 results — volume is not severity\nMetro 13 has the largest number of recorded episode-days (3,680). RER C accumulates the most disruption/blockage hours, and its median episode-day duration is much longer. These measures answer different questions; neither is an exposure-adjusted reliability rate."),
code('display(results["lines"].round(2))\ndisplay(Image(filename="results/line_counts.png"))'),
md("### Q2 results — associations with long durations\nIn the known-duration population, 31.4% of episodes reach 60 minutes. The rule **external/safety + off peak → ≥60 min** has 79.7% confidence, 1.28% support and lift 2.54. The rule **infrastructure + RER → ≥60 min** has 77.4% confidence and 5.47% support. These are associations in the recorded archive, not evidence that these characteristics cause long disruptions."),
code('display(results["rules"].head(12).round(4))\ndisplay(Image(filename="results/rules.png"))'),
md("### Q3 results — forecast benchmark\nOn the 28-day holdout, Prophet MAE is 8.74 episode-days/day versus 7.82 for the weekly naive baseline; RMSE is 10.34 vs 9.70. Prophet does not outperform this simple benchmark on this time split. Refit on the full series, it provides an exploratory forecast and uncertainty interval for 1–14 December 2026."),
code('display(pd.DataFrame(results["metrics"]).T.round(2))\ndisplay(results["forecast"].tail(14).round(1))\ndisplay(Image(filename="results/forecast.png"))'),
md("### Q4 results — matched station clusters\n17,713 of 28,521 recorded episode-days (62.1%) have one matched station; 513 physical stations have matched episodes. The high-count threshold is 35 episode-days (131 stations); DBSCAN finds six clusters and 69 noise stations. The largest cluster has 42 stations. Mairie de Montreuil has the largest number of matched episode-days (588). Static map zooms on the central region containing all six clusters; the dashboard includes all matched stations. This is a conservative proxy for location rather than proof of precise incident position."),
code('display(results["hotspots"].head(15).round(4))\ndisplay(results["hotspots"].groupby("cluster").agg(stations=("station","size"),matched_episodes=("episodes","sum")))\ndisplay(Image(filename="results/hotspots.png"))'),
md("""## 9. Dashboard and conclusion
The dashboard combines all four results. Use the HTML link to open it in a new tab; in a local notebook the iframe also shows the interactive dashboard. The exported HTML includes the Plotly JavaScript library and does not require network access.

**Conclusion:** the archive enables useful comparisons and an exploratory forecast. Frequency, cumulative duration and geographic concentration measure different aspects. The forecast should be treated cautiously because the simple weekly baseline did better on the holdout. The geographic coverage is partial, and unlocated incidents must stay unlocated. Exposure data (ridership, train frequency), contemporaneous station records and an official completeness check would improve future work.
"""),code('display(FileLink(str(results["dashboard_path"])))\ndisplay(IFrame(src=str(results["dashboard_path"]), width="100%", height=740))')
]
nb=nbf.v4.new_notebook(cells=cells,metadata={"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"},"language_info":{"name":"python","version":"3.12"}})
path=Path("Lorphelin_notebook.ipynb")
nbf.write(nb,path)
# In-process IPython execution: this environment prohibits Jupyter socket binding.
# Cells run in order in the same IPython namespace and rich outputs are captured.
from IPython.core.interactiveshell import InteractiveShell
from IPython.utils.capture import capture_output
from base64 import b64encode
shell = InteractiveShell.instance()
number=0
for cell in nb.cells:
    if cell.cell_type != "code":
        continue
    number += 1
    with capture_output(stdout=True, stderr=True, display=True) as captured:
        execution = shell.run_cell(cell.source, store_history=False)
    if execution.error_before_exec or execution.error_in_exec:
        raise RuntimeError(f"Cell {number} failed: {execution.error_before_exec or execution.error_in_exec}")
    cell.execution_count=number
    cell.outputs=[]
    for name,value in [("stdout",captured.stdout),("stderr",captured.stderr)]:
        if value:
            cell.outputs.append(nbf.v4.new_output("stream",name=name,text=value))
    for rich in captured.outputs:
        data={mime:(b64encode(val).decode("ascii") if isinstance(val,bytes) else val)
              for mime,val in rich.data.items()}
        cell.outputs.append(nbf.v4.new_output("display_data",data=data,metadata=rich.metadata or {}))
    print("Executed cell",number)
nbf.write(nb,path)
print("Notebook executed successfully",path)
