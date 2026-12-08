"""Paris Metro & RER disruption analysis — Programming for Data Science."""
from pathlib import Path
from collections import Counter
from itertools import combinations
import re
import unicodedata
import json
import tempfile
from urllib.request import urlretrieve
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.cluster import DBSCAN
from prophet import Prophet
import plotly.graph_objects as go
from plotly.subplots import make_subplots

START, END = "2025-01-01", "2026-11-30"
TEAM = "Mathias SILVERT--LIS · Fakhar HUSSAIN SHAH · Alexandre Lorphelin (leader)"
DATASET = "RATP Status historical incident export + Île-de-France Mobilités station register"
COLORS = ["#087E8B", "#F28E2B", "#577590", "#8F5AA2", "#2B9348", "#D1495B"]
EARTH_RADIUS = 6371.0088

# 1. Selection and exploration
def ensure_data(data_dir):
    """Input: data directory. Output: ensures the two source files exist; local snapshots are preferred."""
    data_dir.mkdir(parents=True, exist_ok=True)
    incidents = data_dir / "incidents_snapshot.csv.gz"
    stations = data_dir / "stations_idf.csv"
    # Fallback for a notebook downloaded alone; the live export can receive corrections.
    if not incidents.exists():
        with tempfile.TemporaryDirectory() as tmp:
            raw_path = Path(tmp) / "historique_incidents.csv"
            urlretrieve("https://ratpstatus.fr/export/historique_incidents.csv", raw_path)
            raw = pd.read_csv(raw_path, sep=";", low_memory=False)
            selection = raw["date journee"].between(START, END) & ((raw["mode"] == "metros") |
                          raw["ligne"].isin([f"Ligne {letter}" for letter in "ABCDE"]))
            raw.loc[selection].to_csv(incidents, sep=";", index=False, compression={"method":"gzip","mtime":0})
    if not stations.exists():
        urlretrieve("https://data.iledefrance-mobilites.fr/api/explore/v2.1/catalog/datasets/emplacement-des-gares-idf/exports/csv?lang=fr&timezone=Europe%2FParis&use_labels=false&delimiter=%3B", stations)

def load_data(data_dir):
    """Input: directory containing the two snapshots. Output: raw incident and station DataFrames."""
    ensure_data(data_dir)
    return (pd.read_csv(data_dir / "incidents_snapshot.csv.gz", sep=";", low_memory=False),
            pd.read_csv(data_dir / "stations_idf.csv", sep=";", low_memory=False))

def summarize_data(df):
    """Input: raw DataFrame. Output: one row per variable with dtype, null counts and value ranges."""
    rows = []
    for col in df.columns:
        v = df[col].dropna()
        if len(v) == 0:
            interval = "No observed value"
        elif pd.api.types.is_numeric_dtype(v):
            interval = f"{v.min():g} – {v.max():g}"
        elif col.startswith("date"):
            dt = pd.to_datetime(v, errors="coerce", utc=True, format="mixed")
            interval = f"{dt.min()} – {dt.max()}" if dt.notna().any() else "Not parsed"
        elif col in ("message evenement", "titre evenement", "geo_shape", "picto"):
            lengths = v.astype(str).str.len()
            interval = f"{lengths.min()} – {lengths.max()} characters"
        else:
            top = ", ".join(str(x)[:60] for x in v.value_counts().head(3).index)
            interval = f"{v.nunique()} distinct; most frequent: {top}"
        rows.append({"variable": col, "dtype": str(df[col].dtype), "missing": int(df[col].isna().sum()),
                     "distinct": int(v.nunique()), "range / domain": interval})
    return pd.DataFrame(rows)

def normalize(text):
    """Input: station/line/message string. Output: lower-case accent-free words with normalized separators."""
    text = unicodedata.normalize("NFKD", str(text)).encode("ascii", "ignore").decode("ascii").lower()
    return re.sub(r"[^a-z0-9]+", " ", text).strip()

def line_label(name):
    """Input: source line label. Output: common Metro/RER label usable for joining."""
    s = normalize(name).upper()
    return s.replace("LIGNE ", "RER ", 1).replace("METRO ", "METRO ", 1)

def categorize_cause(text):
    """Input: original French cause text. Output: one mutually exclusive analytical category."""
    s = normalize(text)
    if not s or s in ("nan", "unknown", "none"):
        return "Unknown"
    if re.search(r"bagage|affaire.*oubli|colis|sac.*oubli|objet.*oubli", s):
        return "Forgotten item"
    if re.search(r"malaise|voyageur|personne|individu|alarme|conducteur.*intervention", s):
        return "Passenger / person"
    if re.search(r"signalisation|aiguillage|voie|installation|electri|alimentation|passage a niveau|infrastructure", s):
        return "Infrastructure"
    if re.search(r"panne.*train|metro en panne|materiel|train.*atelier|train.*reparation", s):
        return "Rolling stock"
    if re.search(r"travaux|maintenance", s):
        return "Works / maintenance"
    if re.search(r"securite|vandalisme|police|ordre|incendie|meteo|neige|intemperie|animal", s):
        return "External / safety"
    if re.search(r"exploitation|regulation|intervalle|depart|manoeuvre|conducteur|circulation", s):
        return "Operations"
    return "Other"

def clean_incidents(raw):
    """Input: event-update rows. Output: one disruption episode per service day, line and source incident ID."""
    df = raw.copy()
    df["day"] = pd.to_datetime(df["date journee"], errors="coerce")
    df["line"] = df["ligne"].map(line_label)
    df["event_start"] = pd.to_datetime(df["date de début evenement"], errors="coerce", format="mixed")
    df["event_end"] = pd.to_datetime(df["date de fin evenement"], errors="coerce", format="mixed")
    df = df[df["day"].between(START, END) & (df["line"].str.startswith("METRO ") |
            df["line"].isin([f"RER {c}" for c in "ABCDE"]))].copy()
    # The export repeats incident totals across event versions; daily keys also matter
    # because the same incident ID can persist over multiple service days.
    keys = ["day", "line", "id incident"]
    # pb = disrupted service; bq = interruption. Exclude planned-only works (tx) and normal status (ok).
    active = df[df["statut evenement"].isin(["pb", "bq"])].copy()
    active = active.drop_duplicates(subset=keys + ["id evenement", "event_start", "event_end"])
    active = active.sort_values("event_start")
    # Use the source's daily aggregate minutes once per key, never sum repeated update rows.
    for c in ["duree perturbation total (minutes)", "duree blocage total (minutes)"]:
        active[c] = pd.to_numeric(active[c], errors="coerce")
    grouped = active.groupby(keys, sort=True, dropna=False)
    episodes = grouped.agg(
        start=("event_start", "min"),
        end=("event_end", "max"),
        disrupted_minutes=("duree perturbation total (minutes)", "max"),
        blocked_minutes=("duree blocage total (minutes)", "max"),
        cause=("origine incident", "first"),
        updates=("id evenement", "size"),
        messages=("message evenement", lambda s: " || ".join(dict.fromkeys(s.astype(str)))),
        interrupted=("statut evenement", lambda s: (s == "bq").any())
    ).reset_index()
    # Missing component means not present in the export; if both missing, duration remains unknown.
    episodes["duration_min"] = episodes[["disrupted_minutes", "blocked_minutes"]].sum(axis=1, min_count=1)
    episodes.loc[~episodes["duration_min"].between(0, 1440), "duration_min"] = np.nan
    episodes["cause"] = episodes["cause"].fillna("Unknown")
    episodes["cause_group"] = episodes["cause"].map(categorize_cause)
    episodes["mode"] = np.where(episodes["line"].str.startswith("METRO"), "Metro", "RER")
    hour = episodes["start"].dt.hour
    episodes["period"] = np.select([hour.between(7, 9), hour.between(17, 19), hour.between(10, 16)],
                                    ["AM peak", "PM peak", "Daytime"], default="Off peak")
    episodes.loc[hour.isna(), "period"] = "Unknown"
    episodes["day_type"] = np.where(episodes["day"].dt.dayofweek >= 5, "Weekend", "Weekday")
    episodes["long"] = episodes["duration_min"].ge(60)
    episodes["episode_id"] = episodes["day"].dt.strftime("%Y-%m-%d") + "|" + episodes["line"] + "|" + episodes["id incident"]
    return episodes

# 2. Indicator 1 — grouping
def group_by_line(episodes):
    """Input: cleaned episode table. Output: per-line counts, cumulative minutes and median duration."""
    return episodes.groupby(["line", "mode"], as_index=False).agg(
        episodes=("episode_id", "size"), disruption_hours=("duration_min", lambda x: x.sum(min_count=1)/60),
        median_minutes=("duration_min", "median"), duration_known=("duration_min", "count"),
        interrupted_episodes=("interrupted", "sum")).sort_values("episodes", ascending=False)

# 3. Indicator 2 — Apriori
def make_transactions(episodes):
    """Input: cleaned episodes. Output: itemsets for records with measurable duration."""
    valid = episodes.dropna(subset=["duration_min"])
    return [
        frozenset([f"Mode={m}", f"Cause={c}", f"Period={p}", f"Day={d}",
                   "Duration=60+ min" if long else "Duration=<60 min"])
        for m, c, p, d, long in zip(valid["mode"], valid["cause_group"], valid["period"], valid["day_type"], valid["long"])
    ]

def apriori(transactions, min_support=0.01, max_size=3):
    """Input: transactions, minimum support and maximum size. Output: frequent itemsets and absolute counts."""
    n = len(transactions)
    minimum = int(np.ceil(min_support*n))
    counts = Counter(item for tx in transactions for item in tx)
    prev = {frozenset([item]): c for item, c in counts.items() if c >= minimum}
    frequent = dict(prev)
    for k in range(2, max_size + 1):
        # Join frequent (k-1)-itemsets; Apriori removes candidates with infrequent subsets.
        old = sorted(prev, key=lambda x: sorted(x))
        candidates = set()
        for a,b in combinations(old, 2):
            u = a | b
            if len(u) == k and all(frozenset(s) in prev for s in combinations(u, k-1)):
                candidates.add(u)
        if not candidates:
            break
        # A transaction has only five items, so enumerate its combinations instead of
        # testing every candidate against every observation.
        c = Counter(frozenset(items) for tx in transactions for items in combinations(tx, k)
                    if frozenset(items) in candidates)
        prev = {i: count for i,count in c.items() if count >= minimum}
        frequent.update(prev)
    return frequent

def mine_rules(episodes, min_support=0.01, min_confidence=0.25):
    """Input: incidents and thresholds. Output: rules predicting the descriptive long-duration category."""
    tx = make_transactions(episodes)
    freq = apriori(tx, min_support, 3)
    target = frozenset(["Duration=60+ min"])
    n = len(tx)
    baseline = freq.get(target, 0)/n
    rules = []
    for itemset,count in freq.items():
        antecedent = itemset-target
        if target.issubset(itemset) and antecedent and antecedent in freq:
            confidence = count/freq[antecedent]
            lift = confidence/baseline if baseline else 0
            if confidence >= min_confidence and lift > 1:
                rules.append({"antecedent":" + ".join(sorted(antecedent)), "consequent":"Duration >= 60 min",
                              "support":count/n, "confidence":confidence, "lift":lift, "count":count})
    result = pd.DataFrame(rules, columns=["antecedent","consequent","support","confidence","lift","count"])
    return result.sort_values(["lift","support"], ascending=False).reset_index(drop=True), baseline, n

# 4. Indicator 3 — forecast
def make_daily_series(episodes, raw):
    """Input: cleaned episodes and raw updates. Output: daily episode counts on observed service days."""
    days = pd.date_range(START, END, freq="D")
    observed = pd.to_datetime(raw["date journee"]).unique()
    daily = episodes.groupby("day").size().reindex(days, fill_value=0).astype(float)
    # A missing archive day is unknown rather than automatically interpreted as zero.
    daily.loc[~daily.index.isin(observed)] = np.nan
    return daily.rename_axis("ds").rename("y").reset_index()

def fit_prophet(data):
    """Input: daily ds/y observations. Output: fitted additive Prophet model."""
    # Less than two complete years: avoid estimating fragile annual seasonality.
    model = Prophet(weekly_seasonality=True, yearly_seasonality=False, daily_seasonality=False,
                    changepoint_prior_scale=0.05, interval_width=0.80, uncertainty_samples=500)
    model.fit(data.dropna(subset=["y"]), seed=42)
    return model

def forecast_incidents(daily, holdout_days=28, horizon=14):
    """Input: daily counts, holdout length and prediction horizon. Output: forecasts, test metrics and test table."""
    train = daily.iloc[:-holdout_days].copy()
    test = daily.iloc[-holdout_days:].copy()
    np.random.seed(42)
    model = fit_prophet(train)
    pred = model.predict(test[["ds"]])
    test["prophet"] = pred["yhat"].clip(lower=0).to_numpy()
    # Fixed weekly seasonal-naive benchmark: use the last observed training week,
    # repeating it over the holdout. No test observations leak into predictions.
    last_week = train.set_index("ds")["y"].iloc[-7:].to_numpy()
    test["naive"] = np.resize(last_week, len(test))
    valid = test.dropna(subset=["y","naive","prophet"])
    metrics = {}
    for c in ["prophet","naive"]:
        err = valid[c] - valid["y"]
        metrics[c] = {"MAE":float(abs(err).mean()), "RMSE":float(np.sqrt((err**2).mean()))}
    final_model = fit_prophet(daily)
    future = final_model.make_future_dataframe(periods=horizon)
    prediction = final_model.predict(future)[["ds","yhat","yhat_lower","yhat_upper"]]
    prediction[["yhat","yhat_lower","yhat_upper"]] = prediction[["yhat","yhat_lower","yhat_upper"]].clip(lower=0)
    return prediction, metrics, test

# 5. Indicator 4 — spatial enrichment and DBSCAN
def prepare_stations(raw):
    """Input: official station-by-line register. Output: normalized station aliases, coordinates and line labels."""
    s = raw[raw["mode"].isin(["METRO","RER"])].copy()
    s["line"] = s["res_com"].map(line_label)
    s[["latitude","longitude"]] = s["geo_point_2d"].str.split(",", n=1, expand=True).astype(float)
    s = s.dropna(subset=["latitude","longitude","nom_gares","id_gare_g"])
    s["station_id"] = s["id_gare_g"].astype(str)
    return s.reset_index(drop=True)

def build_station_index(stations):
    """Input: normalized station register. Output: regex and unique alias-to-row mapping for each line."""
    result = {}
    for line, sub in stations.groupby("line"):
        alias_map = {}
        for idx,r in sub.iterrows():
            for col in ["nom_gares","nom_iv","nom_zdc","nom_zda","nom_so_gar"]:
                val = r.get(col)
                if pd.notna(val):
                    alias = normalize(val)
                    if len(alias) >= 4:
                        alias_map.setdefault(alias,set()).add(idx)
        # Reject aliases referring to multiple physical stations on the same line.
        unique = {a:next(iter(ids)) for a,ids in alias_map.items()
                  if len({stations.loc[i,"station_id"] for i in ids}) == 1}
        if unique:
            pattern = re.compile(r"\b(?:" + "|".join(re.escape(a) for a in sorted(unique,key=len,reverse=True)) + r")\b")
            result[line] = (pattern,unique)
    return result

def locate_episodes(episodes, stations):
    """Input: episodes and station register. Output: episodes with one unambiguous station in a reason clause."""
    index = build_station_index(stations)
    matches = []
    for row in episodes.itertuples(index=False):
        candidates = set()
        if row.line not in index:
            continue
        pattern, aliases = index[row.line]
        for message in row.messages.split(" || "):
            # Keep only cause/reason clauses. Names elsewhere may just describe the affected route.
            s = normalize(message.replace("\\n","\n").split("Pour plus d'informations")[0]) if "Motif :" not in message else normalize(message.replace("\\n","\n"))
            reason = re.split(r"\b(?:en raison|suite a|a cause|en repercussion|motif)\b", s, maxsplit=1)
            if len(reason) != 2:
                continue
            clause = re.split(r"\b(?:pour plus d informations|plus d informations|merci de|incident termine|reprise|prevoyez|consultez)\b", reason[1], maxsplit=1)[0]
            for m in pattern.finditer(clause):
                # Require a nearby location preposition, not arbitrary name mentions.
                prefix = clause[max(0,m.start()-30):m.start()]
                if re.search(r"(?:\ba|\bau|\baux|\bentre|\bde|\bd|\bsecteur|\bgare)\s+(?:la |le |l |d |de |du |gare de |secteur de )?$", prefix):
                    candidates.add(aliases[m.group()])
        station_ids = {stations.loc[i,"station_id"] for i in candidates}
        if len(station_ids) == 1:
            i = min(candidates)
            r = stations.loc[i]
            matches.append({"episode_id":row.episode_id,"station_id":r.station_id,
                            "station":r.nom_gares,"latitude":r.latitude,"longitude":r.longitude})
    return pd.DataFrame(matches, columns=["episode_id","station_id","station","latitude","longitude"])

def cluster_hotspots(located, eps_km=0.9, min_samples=3):
    """Input: located episodes, geographic radius and minimum distinct stations. Output: clustered high-count stations."""
    counts = located.groupby("station_id",as_index=False).agg(station=("station","first"),
              latitude=("latitude","mean"), longitude=("longitude","mean"), episodes=("episode_id","nunique"))
    threshold = max(1,int(np.ceil(counts["episodes"].quantile(0.75))))
    counts["hotspot"] = counts["episodes"] >= threshold
    counts["cluster"] = -2  # below threshold, not used as a DBSCAN sample
    hot = counts["hotspot"]
    if hot.any():
        X = np.radians(counts.loc[hot,["latitude","longitude"]].to_numpy())
        counts.loc[hot,"cluster"] = DBSCAN(eps=eps_km/EARTH_RADIUS, min_samples=min_samples,
                                          metric="haversine", algorithm="ball_tree").fit_predict(X)
    return counts.sort_values("episodes",ascending=False), threshold

# 6. Visualization
def plot_results(lines,rules,daily,forecast,test,hotspots,out):
    """Input: four result tables and output directory. Output: four static figures for slides and notebook."""
    plt.rcParams.update({"font.family":"DejaVu Sans","axes.spines.top":False,"axes.spines.right":False,
                         "axes.labelcolor":"#24354B","axes.titlesize":16,"font.size":11,"figure.facecolor":"white"})
    a = lines.head(10).sort_values("episodes")
    fig,ax=plt.subplots(figsize=(10,5.3)); ax.barh(a["line"],a["episodes"],color=[COLORS[0] if m=="Metro" else COLORS[1] for m in a["mode"]])
    ax.bar_label(ax.containers[0],padding=4,fmt="%d");ax.set_xlim(0,a["episodes"].max()*1.14);ax.set_xlabel("Disruption episode-days");ax.grid(axis="x",alpha=.15);fig.tight_layout();fig.savefig(out/"line_counts.png",dpi=160);plt.close(fig)
    r=rules.head(6).sort_values("lift")
    fig,ax=plt.subplots(figsize=(10,5.3));ax.barh(r["antecedent"].str.replace(" + ","\n",regex=False),r["lift"],color=COLORS[0]);ax.axvline(1,color="#526376",ls="--");ax.bar_label(ax.containers[0],labels=[f"{v:.2f}×" for v in r["lift"]],padding=5);ax.set_xlim(0,max(1.2,r["lift"].max()*1.15));ax.set_xlabel("Lift for duration ≥60 min");fig.tight_layout();fig.savefig(out/"rules.png",dpi=160);plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,5.3));recent=daily.tail(90);f=forecast[forecast.ds>=recent.ds.min()]
    ax.plot(recent.ds,recent.y,color="#9CAAB5",label="Observed",lw=1);ax.plot(f.ds,f.yhat,color=COLORS[0],label="Prophet",lw=2)
    fut=f[f.ds>daily.ds.max()];ax.fill_between(fut.ds,fut.yhat_lower,fut.yhat_upper,color=COLORS[0],alpha=.2,label="80% model interval");ax.axvline(daily.ds.max(),color="#24354B",ls="--",lw=1);ax.legend(loc="upper left",frameon=False);ax.set_ylabel("Episode-days / day");ax.tick_params(axis="x",rotation=25);fig.tight_layout();fig.savefig(out/"forecast.png",dpi=160);plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,5.3));low=hotspots[hotspots.cluster==-2];ax.scatter(low.longitude,low.latitude,s=9,c="#BCC6CF",alpha=.6,label="Other matched stations")
    for cl,g in hotspots[hotspots.cluster>=-1].groupby("cluster"):
        color="#777777" if cl==-1 else COLORS[int(cl)%len(COLORS)]
        ax.scatter(g.longitude,g.latitude,s=12+g.episodes*1.6,c=color,alpha=.78,
                   label="Noise" if cl==-1 else f"Cluster {cl+1}",edgecolors="white",linewidth=.4)
    for row in hotspots.head(3).itertuples():
        ax.annotate(row.station,(row.longitude,row.latitude),xytext=(4,4),textcoords="offset points",fontsize=8)
    ax.legend(loc="upper left",fontsize=8,frameon=False,ncol=2);ax.set(xlabel="Longitude (°E)",ylabel="Latitude (°N)",xlim=(2.21,2.51),ylim=(48.77,48.94));ax.set_aspect(1/np.cos(np.radians(48.85)));ax.set_title("Central Île-de-France — all six clusters shown",fontsize=12);fig.tight_layout();fig.savefig(out/"hotspots.png",dpi=160);plt.close(fig)

def make_dashboard(lines,rules,daily,forecast,hotspots,metrics,baseline,episodes,located,path):
    """Input: analysis tables and dashboard path. Output: standalone interactive HTML dashboard."""
    fig=make_subplots(rows=2,cols=2,vertical_spacing=.16,horizontal_spacing=.13,
        subplot_titles=("1 · Recorded episodes by line","2 · Association rules for ≥60 min","3 · Daily counts and 14-day forecast","4 · Geographic clusters (matched stations)"))
    a=lines.sort_values("episodes")
    fig.add_trace(go.Bar(x=a.episodes,y=a.line,orientation="h",marker_color=[COLORS[0] if x=="Metro" else COLORS[1] for x in a["mode"]],customdata=a[["median_minutes","disruption_hours"]],hovertemplate="%{y}: %{x} episodes<br>Median %{customdata[0]:.0f} min<br>Total %{customdata[1]:.0f} h<extra></extra>",showlegend=False),row=1,col=1)
    r=rules.head(8).sort_values("lift")
    fig.add_trace(go.Bar(x=r.lift,y=r.antecedent,orientation="h",marker_color=COLORS[0],customdata=r[["support","confidence","count"]],hovertemplate="%{y}<br>Lift %{x:.2f}<br>Support %{customdata[0]:.1%}<br>Confidence %{customdata[1]:.1%}<br>Count %{customdata[2]}<extra></extra>",showlegend=False),row=1,col=2)
    fig.add_vline(x=1,line_dash="dash",line_color="#63758B",row=1,col=2)
    recent=daily.tail(120); f=forecast[forecast.ds>=recent.ds.min()];future=f[f.ds>daily.ds.max()]
    fig.add_trace(go.Scatter(x=recent.ds,y=recent.y,mode="lines",name="Observed",line=dict(color="#9CAAB5")),row=2,col=1)
    fig.add_trace(go.Scatter(x=f.ds,y=f.yhat,mode="lines",name="Prophet",line=dict(color=COLORS[0])),row=2,col=1)
    fig.add_trace(go.Scatter(x=pd.concat([future.ds,future.ds.iloc[::-1]]),y=pd.concat([future.yhat_upper,future.yhat_lower.iloc[::-1]]),fill="toself",fillcolor="rgba(8,126,139,.18)",line=dict(color="rgba(0,0,0,0)"),name="80% model interval",hoverinfo="skip"),row=2,col=1)
    for cl,g in hotspots.groupby("cluster"):
        name={-2:"Below hotspot threshold",-1:"DBSCAN noise"}.get(cl,f"Cluster {cl+1}")
        color={-2:"#BCC6CF",-1:"#777777"}.get(cl,COLORS[int(cl)%len(COLORS)])
        fig.add_trace(go.Scatter(x=g.longitude,y=g.latitude,mode="markers",name=name,
          text=g.station,customdata=g.episodes,marker=dict(size=np.clip(5+np.sqrt(g.episodes)*1.6,5,24),color=color,opacity=.72,line=dict(width=.4,color="white")),
          hovertemplate="%{text}<br>%{customdata} located episode-days<extra></extra>"),row=2,col=2)
    fig.update_xaxes(title_text="Episode-days",row=1,col=1);fig.update_xaxes(title_text="Lift (1 = independence)",row=1,col=2)
    fig.update_xaxes(title_text="Date",row=2,col=1);fig.update_yaxes(title_text="Episodes per day",row=2,col=1)
    fig.update_xaxes(title_text="Longitude (°E)",row=2,col=2);fig.update_yaxes(title_text="Latitude (°N)",scaleanchor="x4",scaleratio=1/np.cos(np.radians(48.85)),row=2,col=2)
    fig.update_layout(height=1080,template="plotly_white",margin=dict(t=95,l=165,r=45,b=65),
        font=dict(family="Arial",size=13,color="#23374A"),legend=dict(orientation="h",y=-.12),hovermode="closest")
    div=fig.to_html(full_html=False,include_plotlyjs=True,config={"displaylogo":False,"responsive":True})
    html=f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Paris Metro & RER | Disruption dashboard</title>
<style>body{{margin:0;background:#f2f6f7;color:#23374a;font-family:Arial,sans-serif}}main{{max-width:1450px;margin:auto;padding:28px}}header{{background:#16334b;color:white;padding:28px;border-radius:12px}}h1{{margin:0 0 10px;font-size:30px}}.kpis{{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:15px;margin:20px 0}}.kpi{{background:white;padding:18px;border-radius:9px;border-left:5px solid #087e8b}}.kpi strong{{display:block;font-size:27px;color:#087e8b}}.charts{{background:white;border-radius:12px;padding:8px;overflow:auto}}footer{{font-size:13px;line-height:1.55;margin-top:20px}}a{{color:#087e8b}}</style>
<main><header><h1>Paris Metro & RER disruptions</h1><p>{TEAM}</p><p>{DATASET} | 01 Jan 2025 – 30 Nov 2026</p></header>
<div class="kpis"><div class="kpi"><strong>{len(episodes):,}</strong>Recorded episode-days</div><div class="kpi"><strong>{episodes['line'].nunique()}</strong>Lines covered</div><div class="kpi"><strong>{baseline:.1%}</strong>Duration ≥60 min (known durations)</div><div class="kpi"><strong>{len(located)/len(episodes):.1%}</strong>Unambiguous reason-clause matches</div><div class="kpi"><strong>{metrics['prophet']['MAE']:.1f}</strong>Prophet holdout MAE<br>episodes/day</div></div>
<div class="charts">{div}</div><footer><b>How to read:</b> A recorded episode-day is a unique service date, line and incident ID with a disruption or interruption status. Counts are not normalized by passengers or service frequency. Rules are descriptive associations, not causal. Forecast trained through 30 November 2026; uncertainty interval is model-based. Spatial points locate a station named in an incident reason clause, not necessarily the exact incident position; other incidents remain unlocated. Zoom and hover over the charts for details; click legend entries to hide or show categories.<br><br><b>Data attribution:</b> <a href="https://ratpstatus.fr/">RATP Status</a> (based on PRIM Île-de-France Mobilités), <a href="https://ratpstatus.fr/export/">historical incident export</a> (ODbL); <a href="https://www.data.gouv.fr/datasets/gares-et-stations-du-reseau-ferre-dile-de-france-par-ligne">Île-de-France Mobilités station register</a> (Open Licence 2.0). Snapshot 8 December 2026.</footer></main></html>"""
    path.write_text(html,encoding="utf-8")

# 7. Main pipeline
def main(data_dir=Path("data"), out_dir=Path("results"), dashboard_path=Path("Lorphelin_dashboard.html")):
    """Input: data/output/dashboard paths. Output: reproducible summaries, four indicators and dashboard."""
    out_dir.mkdir(parents=True,exist_ok=True)
    raw,station_raw=load_data(data_dir)
    summary=summarize_data(raw);station_summary=summarize_data(station_raw)
    episodes=clean_incidents(raw)
    lines=group_by_line(episodes)
    rules,baseline,transaction_count=mine_rules(episodes)
    daily=make_daily_series(episodes,raw)
    forecast,metrics,test=forecast_incidents(daily)
    stations=prepare_stations(station_raw)
    located=locate_episodes(episodes,stations)
    hotspots,threshold=cluster_hotspots(located)
    assert episodes.episode_id.is_unique
    assert lines.episodes.sum()==len(episodes)
    assert len(located)<=len(episodes) and located.episode_id.is_unique
    assert len(daily)==len(pd.date_range(START,END))
    assert len(rules)>0 and (rules.support>=.01).all()
    for name,obj in [("data_summary",summary),("station_summary",station_summary),("lines",lines),("rules",rules),
        ("daily",daily),("forecast",forecast),("holdout",test),("located_episodes",located),("hotspots",hotspots)]:
        obj.to_csv(out_dir/f"{name}.csv",index=False)
    plot_results(lines,rules,daily,forecast,test,hotspots,out_dir)
    make_dashboard(lines,rules,daily,forecast,hotspots,metrics,baseline,episodes,located,dashboard_path)
    stats={"raw_rows":len(raw),"raw_columns":raw.shape[1],"station_rows":len(station_raw),"station_columns":station_raw.shape[1],
      "episodes":len(episodes),"lines":episodes.line.nunique(),"days":len(daily),"observed_days":int(daily.y.notna().sum()),
      "known_duration":transaction_count,"baseline_long":baseline,"median_duration":float(episodes.duration_min.median()),
      "located":len(located),"location_rate":len(located)/len(episodes),"stations_matched":len(hotspots),"threshold":threshold,
      "high_count_stations":int(hotspots.hotspot.sum()),"clusters":int(hotspots.loc[hotspots.cluster>=0,"cluster"].nunique()),
      "noise":int((hotspots.cluster==-1).sum()),"metrics":metrics,"top_line":lines.iloc[0].to_dict(),
      "top_rule":rules.iloc[0].to_dict(),"top_station":hotspots.iloc[0].to_dict(),
      "next_7_mean":float(forecast.tail(14).head(7).yhat.mean()),"next_14_total":float(forecast.tail(14).yhat.sum()),
      "forecast_start":str(forecast.tail(14).ds.min().date()),"forecast_end":str(forecast.ds.max().date())}
    (out_dir/"summary.json").write_text(json.dumps(stats,ensure_ascii=False,indent=2,default=str),encoding="utf-8")
    print(json.dumps(stats,ensure_ascii=False,indent=2,default=str))
    return {"raw":raw,"station_raw":station_raw,"summary":summary,"station_summary":station_summary,"episodes":episodes,
      "lines":lines,"rules":rules,"daily":daily,"forecast":forecast,"metrics":metrics,"test":test,
      "located":located,"hotspots":hotspots,"stats":stats,"dashboard_path":dashboard_path}

if __name__ == "__main__":
    results = main()
