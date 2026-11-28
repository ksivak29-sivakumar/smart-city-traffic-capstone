"""Builds the Orange Data Mining inputs (.tab files with Orange's 3-row header) and the workflow files (.ows).

Run from the repo root:  python part3_machine_learning/orange/build_orange_files.py
Orange itself is NOT needed to run this script.
"""
import sys
from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "part3_machine_learning" / "src"))
from common import add_proxy_labels  # noqa: E402  (same proxy label as the rest of the repo)

DATA = HERE / "data"
df = pd.read_csv(ROOT / "part2_python" / "data" / "processed" / "traffic_features.csv", parse_dates=["date_time"])
df = add_proxy_labels(df)
df["date_time"] = df["date_time"].dt.strftime("%Y-%m-%d %H:%M:%S")
df["rain_1h"] = df["rain_1h"].round(3)
df["temp_c"] = df["temp_c"].round(2)
for c in ["is_weekend", "is_rush_hour", "is_holiday"]:
    df[c] = df[c].astype(int).astype(str)
df["day_name"] = pd.to_datetime(df["date_time"]).dt.day_name()


def write_tab(frame, path, types, flags):
    """Orange .tab: row1 names, row2 types (c/d/string/time), row3 flags (class/meta/ignore)."""
    cols = list(frame.columns)
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write("\t".join(cols) + "\n")
        f.write("\t".join(types.get(c, "c") for c in cols) + "\n")
        f.write("\t".join(flags.get(c, "") for c in cols) + "\n")
        frame.to_csv(f, sep="\t", header=False, index=False, lineterminator="\n")
    print(f"{path.name:42s} {len(frame):6d} rows x {len(cols)} cols")


FEATS = ["month", "hour", "day_of_week", "is_weekend", "is_rush_hour", "is_holiday", "temp_c", "rain_1h", "snow_1h", "clouds_all", "weather_main"]
T = {"is_weekend": "d", "is_rush_hour": "d", "is_holiday": "d", "weather_main": "d", "congestion_category": "d", "high_risk": "d",
     "date_time": "time", "day_name": "d", "holiday": "d"}
train, test = df[df.year <= 2017], df[df.year == 2018]

# regression: target traffic_volume (vehicles/h); chronological split like Part 3
for name, part in [("train_2012_2017", train), ("test_2018", test)]:
    write_tab(part[FEATS + ["traffic_volume", "date_time"]], DATA / f"traffic_regression_{name}.tab", T,
              {"traffic_volume": "class", "date_time": "meta"})
# classification: target congestion_category (quartiles). traffic_volume is a META column so it cannot leak into the model
for name, part in [("train_2012_2017", train), ("test_2018", test)]:
    write_tab(part[FEATS + ["congestion_category", "traffic_volume", "date_time"]], DATA / f"traffic_classification_{name}.tab", T,
              {"congestion_category": "class", "traffic_volume": "meta", "date_time": "meta"})
# full table for exploration / clustering (no class); descriptive columns as metas
full = df[["year"] + FEATS + ["traffic_volume", "congestion_category", "high_risk", "date_time", "holiday", "day_name"]].copy()
full["year"] = full["year"].astype(str)
write_tab(full, DATA / "traffic_full_orange.tab", {**T, "year": "d"},
          {"congestion_category": "meta", "high_risk": "meta", "date_time": "meta", "holiday": "meta", "day_name": "meta"})
# market-basket style table for Orange3-Associate: binary items
b = pd.DataFrame({
    "rush_hour": df.is_rush_hour, "weekend": df.is_weekend, "holiday": df.is_holiday,
    "precipitation": df.is_precip.astype(int).astype(str), "low_visibility": df.is_low_visibility.astype(int).astype(str),
    "cold_below_0C": (df.temp_c < 0).astype(int).astype(str), "hot_above_25C": (df.temp_c > 25).astype(int).astype(str),
    "heavy_traffic": df.congestion_category.isin(["High", "Severe"]).astype(int).astype(str),
    "high_risk_proxy": df.high_risk.astype(str)})
write_tab(b, DATA / "traffic_association_items.tab", {c: "d" for c in b.columns}, {})


# ---------------------------------------------------------------- workflows (.ows, Orange scheme v2.0 XML)
W = HERE / "workflows"
Q = {  # title -> (qualified_name, project)
    "File": "Orange.widgets.data.owfile.OWFile", "Data Table": "Orange.widgets.data.owtable.OWDataTable",
    "Feature Statistics": "Orange.widgets.data.owfeaturestatistics.OWFeatureStatistics",
    "Distributions": "Orange.widgets.visualize.owdistributions.OWDistributions", "Box Plot": "Orange.widgets.visualize.owboxplot.OWBoxPlot",
    "Scatter Plot": "Orange.widgets.visualize.owscatterplot.OWScatterPlot", "Correlations": "Orange.widgets.data.owcorrelations.OWCorrelations",
    "Pivot Table": "Orange.widgets.data.owpivot.OWPivot", "Rank": "Orange.widgets.data.owrank.OWRank",
    "Linear Regression": "Orange.widgets.model.owlinearregression.OWLinearRegression",
    "Random Forest": "Orange.widgets.model.owrandomforest.OWRandomForest",
    "Gradient Boosting": "Orange.widgets.model.owgradientboosting.OWGradientBoosting",
    "Neural Network": "Orange.widgets.model.owneuralnetwork.OWNNLearner",
    "Logistic Regression": "Orange.widgets.model.owlogisticregression.OWLogisticRegression",
    "Test and Score": "Orange.widgets.evaluate.owtestandscore.OWTestAndScore", "Predictions": "Orange.widgets.evaluate.owpredictions.OWPredictions",
    "Confusion Matrix": "Orange.widgets.evaluate.owconfusionmatrix.OWConfusionMatrix",
    "k-Means": "Orange.widgets.unsupervised.owkmeans.OWKMeans",
    "Frequent Itemsets": "orangecontrib.associate.widgets.owitemsets.OWItemsets",
    "Association Rules": "orangecontrib.associate.widgets.owassociate.OWAssociationRules",
    "Python Script": "Orange.widgets.data.owpythonscript.OWPythonScript",
}
PROJ = {"Frequent Itemsets": "Orange3-Associate", "Association Rules": "Orange3-Associate"}
LEARNERS = {"Linear Regression", "Random Forest", "Gradient Boosting", "Neural Network", "Logistic Regression"}
OUT = {"File": ("Data", "data"), "Test and Score": ("Predictions", "predictions"), "k-Means": ("Data", "annotated_data"),
       "Frequent Itemsets": ("Itemsets", "itemsets"), "Association Rules": ("Data", "matching_data")}
for L in LEARNERS:
    OUT[L] = ("Learner", "learner")


def workflow(fname, title, desc, nodes, links):
    """nodes: [(title, widget, (x, y))]; links: [(src_idx, dst_idx, sink_channel_name, sink_channel_id)]"""
    from xml.sax.saxutils import quoteattr
    x = ["<?xml version='1.0' encoding='utf-8'?>", f"<scheme version=\"2.0\" title={quoteattr(title)} description={quoteattr(desc)}>", " <nodes>"]
    for i, (t, w, pos) in enumerate(nodes):
        x.append(f"  <node id=\"{i}\" name=\"{w}\" qualified_name=\"{Q[w]}\" project_name=\"{PROJ.get(w, 'Orange3')}\" version=\"\" "
                 f"title={quoteattr(t)} position=\"({pos[0]}, {pos[1]})\" />")
    x += [" </nodes>", " <links>"]
    for i, (s, d, cn, cid) in enumerate(links):
        sw = nodes[s][1]
        sn, sid = OUT[sw] if sw in OUT else ("Data", "data")
        x.append(f"  <link id=\"{i}\" source_node_id=\"{s}\" sink_node_id=\"{d}\" source_channel={quoteattr(sn)} sink_channel={quoteattr(cn)} "
                 f"enabled=\"true\" source_channel_id=\"{sid}\" sink_channel_id=\"{cid}\" />")
    x += [" </links>", " <annotations />", " <thumbnail />", " <node_properties />", " <session_state>", "  <window_groups />", " </session_state>", "</scheme>"]
    (W / fname).write_text("\n".join(x) + "\n", encoding="utf-8")
    print("workflow", fname, f"({len(nodes)} widgets, {len(links)} links)")


D = ("Data", "data")
workflow("01_exploration.ows", "Metro Interstate Traffic - exploration",
         "File: data/traffic_full_orange.tab. Descriptive statistics, distributions, hourly/weather patterns, correlations.",
         [("Traffic (all years)", "File", (60, 200)), ("Data Table", "Data Table", (260, 60)), ("Feature Statistics", "Feature Statistics", (260, 140)),
          ("Distributions", "Distributions", (260, 220)), ("Volume by weather", "Box Plot", (260, 300)),
          ("Hour vs volume", "Scatter Plot", (260, 380)), ("Correlations", "Correlations", (260, 460)), ("Rank features", "Rank", (260, 540))],
         [(0, i, *D) for i in range(1, 8)])

reg_nodes = [("Train 2012-2017", "File", (60, 120)), ("Test 2018", "File", (60, 380)),
             ("Linear Regression", "Linear Regression", (300, 60)), ("Random Forest", "Random Forest", (300, 160)),
             ("Gradient Boosting", "Gradient Boosting", (300, 260)), ("Neural Network (MLP)", "Neural Network", (300, 360)),
             ("Test and Score", "Test and Score", (560, 220)), ("Predictions table", "Data Table", (800, 220))]
reg_links = [(0, 6, "Data", "train_data"), (1, 6, "Test Data", "test_data")] + [(i, 6, "Learner", "learner") for i in (2, 3, 4, 5)] + [(6, 7, *D)]
workflow("02_regression_models.ows", "Traffic volume regression (train 2012-2017, test 2018)",
         "Load data/traffic_regression_train_2012_2017.tab and data/traffic_regression_test_2018.tab; in Test and Score choose 'Test on test data'.",
         reg_nodes, reg_links)

cls_nodes = [("Train 2012-2017", "File", (60, 120)), ("Test 2018", "File", (60, 380)),
             ("Logistic Regression", "Logistic Regression", (300, 80)), ("Random Forest", "Random Forest", (300, 200)),
             ("Gradient Boosting", "Gradient Boosting", (300, 320)), ("Test and Score", "Test and Score", (560, 200)),
             ("Confusion Matrix", "Confusion Matrix", (800, 200))]
cls_links = [(0, 5, "Data", "train_data"), (1, 5, "Test Data", "test_data")] + [(i, 5, "Learner", "learner") for i in (2, 3, 4)] + [(5, 6, "Evaluation Results", "evaluation_results")]
OUT["Test and Score"] = ("Evaluation Results", "evaluations_results")
workflow("03_classification_congestion.ows", "Congestion category classification (Low/Medium/High/Severe)",
         "Load data/traffic_classification_*.tab; traffic_volume is a meta column so it cannot leak into the model. Choose 'Test on test data'.",
         cls_nodes, cls_links)

workflow("04_clustering_kmeans.ows", "k-Means on traffic conditions",
         "File: data/traffic_full_orange.tab. In k-Means set 'From 2 to 8' and read the silhouette scores; compare with the Python K-means result (k=3).",
         [("Traffic (all years)", "File", (60, 200)), ("k-Means", "k-Means", (300, 200)), ("Clusters", "Data Table", (560, 120)),
          ("Cluster plot", "Scatter Plot", (560, 220)), ("Volume by cluster", "Box Plot", (560, 320))],
         [(0, 1, *D), (1, 2, *D), (1, 3, *D), (1, 4, *D)])

workflow("05_association_rules.ows", "Association rules (requires the Orange3-Associate add-on)",
         "File: data/traffic_association_items.tab. Mirrors the Apriori analysis in part3_machine_learning/src/unsupervised.py (min support ~0.05, min confidence ~0.6).",
         [("Binary items", "File", (60, 160)), ("Association Rules", "Association Rules", (320, 160))],
         [(0, 1, *D)])

workflow("05b_association_rules_no_addon.ows", "Association rules WITHOUT the add-on (core Python Script widget)",
         "File: data/traffic_association_items.tab. Paste scripts/apriori_python_script.py into the Python Script widget and press Run.",
         [("Binary items", "File", (60, 160)), ("Apriori (Python Script)", "Python Script", (320, 160)), ("Rules", "Data Table", (580, 160))],
         [(0, 1, *D), (1, 2, *D)])
