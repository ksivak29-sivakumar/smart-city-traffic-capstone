"""Task 2 - unsupervised learning.
(a) K-means clustering of traffic conditions (hour of day, weather severity, traffic volume, weekend flag).
(b) Association-rule mining (Apriori, implemented here; mlxtend not required) predicting congestion level from discretised
    time of day, day type, weather and season; rules ranked by lift after pruning redundant ones.
Usage (from part3_machine_learning/):  python -m src.unsupervised [--debug]
"""
import argparse
import itertools
import logging
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from . import common
from .common import FIG_DIR, RANDOM_STATE, RESULTS_DIR

logger = logging.getLogger(__name__)


def run_kmeans(df: pd.DataFrame, chosen_k: int = 8) -> pd.DataFrame:
    X = pd.DataFrame({"hour_sin": df.hour_sin, "hour_cos": df.hour_cos, "volume": df.traffic_volume, "weather_severity": df.weather_severity, "is_weekend": df.is_weekend})
    Xs = StandardScaler().fit_transform(X)
    sample = np.random.default_rng(RANDOM_STATE).choice(len(Xs), size=min(8000, len(Xs)), replace=False)      # silhouette is O(n^2): use a sample
    scores = {}
    for k in range(2, 11):
        labels = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit_predict(Xs)
        scores[k] = silhouette_score(Xs[sample], labels[sample])
        logger.debug("k=%d silhouette=%.3f", k, scores[k])
    logger.info("Silhouette by k: %s", {k: round(v, 3) for k, v in scores.items()})
    k = chosen_k   # silhouette rises slowly with k and has no clear peak; k=8 is where readable weekday/weekend/bad-weather regimes separate
    logger.info("Using k=%d (silhouette %.3f; curve has no clear peak, max %.3f at k=%d) - chosen for interpretability", k, scores[k], max(scores.values()), max(scores, key=scores.get))
    km = KMeans(n_clusters=k, n_init=20, random_state=RANDOM_STATE).fit(Xs)
    out = df[["date_time", "hour", "is_weekend", "traffic_volume", "weather_severity", "weather_main"]].copy()
    out["cluster"] = km.labels_
    profile = out.groupby("cluster").agg(hours=("hour", "size"), mean_hour=("hour", "mean"), weekend_share=("is_weekend", "mean"), mean_volume=("traffic_volume", "mean"),
                                         mean_weather_severity=("weather_severity", "mean"), top_weather=("weather_main", lambda s: s.value_counts().index[0])).round(2)
    profile["share_pct"] = (100 * profile["hours"] / len(out)).round(2)
    profile["hour_p10_to_p90"] = out.groupby("cluster").hour.apply(lambda s: f"{int(s.quantile(.1))}-{int(s.quantile(.9))}")
    profile.to_csv(RESULTS_DIR / "kmeans_cluster_profiles.csv")
    pd.Series(scores, name="silhouette").rename_axis("k").to_csv(RESULTS_DIR / "kmeans_silhouette_by_k.csv")
    logger.info("K-means profiles:\n%s", profile.to_string())
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    axes[0].plot(list(scores), list(scores.values()), marker="o"); axes[0].axvline(k, color="r", ls="--", label=f"chosen k={k}")
    axes[0].set(title="Silhouette score by k", xlabel="k", ylabel="silhouette"); axes[0].legend()
    sc = axes[1].scatter(out.hour + np.random.default_rng(1).uniform(-.3, .3, len(out)), out.traffic_volume, c=out.cluster, cmap="tab10", s=3, alpha=.5)
    axes[1].set(title="Traffic regimes: hour vs volume coloured by cluster", xlabel="Hour of day", ylabel="Vehicles/h")
    axes[1].legend(*sc.legend_elements(), title="cluster", fontsize=8)
    FIG_DIR.mkdir(exist_ok=True)
    fig.savefig(FIG_DIR / "kmeans_clusters.png", dpi=130, bbox_inches="tight"); plt.close(fig)
    logger.info("Saved figure: figures/kmeans_clusters.png")
    return profile


def discretise(df: pd.DataFrame) -> pd.DataFrame:
    h = df.hour
    tod = np.select([h.between(6, 9), h.between(10, 14), h.between(15, 18), h.between(19, 21)], ["morning_peak(06-09)", "midday(10-14)", "afternoon_peak(15-18)", "evening(19-21)"], default="night(22-05)")
    wx = np.select([df.weather_main.isin(["Rain", "Drizzle", "Snow", "Thunderstorm", "Squall"]), df.weather_main.isin(["Mist", "Fog", "Haze", "Smoke"]), df.weather_main.eq("Clouds")],
                   ["precipitation", "low_visibility", "cloudy"], default="clear")
    month = df.date_time.dt.month
    season = np.select([month.isin([12, 1, 2]), month.isin([3, 4, 5]), month.isin([6, 7, 8])], ["winter", "spring", "summer"], default="autumn")
    return pd.DataFrame({"time": tod, "day": np.where(df.is_weekend == 1, "weekend", "weekday"), "weather": wx, "season": season, "congestion": df.congestion_category.to_numpy()})


def apriori_rules(items: pd.DataFrame, min_support=0.01, min_conf=0.5, max_len=4) -> pd.DataFrame:
    """Level-wise Apriori over (attribute=value) items, then rules whose consequent is a congestion level."""
    onehot = pd.concat([pd.get_dummies(items[c], prefix=c, prefix_sep="=") for c in items.columns], axis=1).astype(bool)
    n, cols, arr = len(onehot), list(onehot.columns), onehot.to_numpy()
    attr, idx = {c: c.split("=")[0] for c in cols}, {c: i for i, c in enumerate(cols)}
    support = {(c,): arr[:, i].mean() for i, c in enumerate(cols)}
    level = [k for k, v in support.items() if v >= min_support]
    all_freq = {k: support[k] for k in level}
    for size in range(2, max_len + 1):
        candidates = set()
        for a, b in itertools.combinations(level, 2):                    # join step
            union = tuple(sorted(set(a) | set(b)))
            if len(union) == size and len({attr[c] for c in union}) == size and all(sub in all_freq for sub in itertools.combinations(union, size - 1)):   # prune step
                candidates.add(union)
        level = []
        for cand in candidates:
            s = np.logical_and.reduce([arr[:, idx[c]] for c in cand]).mean()
            if s >= min_support:
                all_freq[cand] = s
                level.append(cand)
        logger.debug("Apriori level %d: %d frequent itemsets", size, len(level))
    logger.info("Apriori found %d frequent itemsets (min_support=%.3f)", len(all_freq), min_support)
    rules = []
    for itemset, s_all in all_freq.items():
        cons = [c for c in itemset if c.startswith("congestion=")]
        if len(itemset) < 2 or len(cons) != 1:
            continue
        ante = tuple(c for c in itemset if c != cons[0])
        conf = s_all / all_freq[ante]
        if conf >= min_conf:
            rules.append({"if": " AND ".join(ante), "then": cons[0], "support": s_all, "confidence": conf, "lift": conf / all_freq[(cons[0],)], "n_hours": int(round(s_all * n))})
    out = pd.DataFrame(rules).sort_values(["lift", "support"], ascending=False).reset_index(drop=True)
    logger.info("Generated %d rules with confidence >= %.2f", len(out), min_conf)
    return out


def prune_redundant(rules: pd.DataFrame, min_improvement: float = 0.05) -> pd.DataFrame:
    """Keep a rule only if >= `min_improvement` more confident than every simpler rule (sub-antecedent, same consequent)."""
    conf = {(r["if"], r["then"]): r["confidence"] for _, r in rules.iterrows()}
    keep = []
    for _, r in rules.iterrows():
        parts = r["if"].split(" AND ")
        subs = [conf[(" AND ".join(s), r["then"])] for size in range(1, len(parts)) for s in itertools.combinations(parts, size) if (" AND ".join(s), r["then"]) in conf]
        keep.append(not subs or r["confidence"] >= max(subs) + min_improvement)
    return rules[keep].reset_index(drop=True)


def plain_language(row, base_rate: float) -> str:
    cond = row["if"].replace("=", " is ").replace(" AND ", " and ").replace("_", " ")
    level = row["then"].split("=")[1]
    return f"When {cond}, congestion is '{level}' in {row['confidence']:.0%} of hours, versus {base_rate:.0%} of all hours ({row['lift']:.1f}x as likely; {row['n_hours']:,} hours)."


def run_association_rules(df: pd.DataFrame) -> pd.DataFrame:
    items = discretise(df)
    rules = apriori_rules(items)
    rules.to_csv(RESULTS_DIR / "association_rules_all.csv", index=False)
    pruned = prune_redundant(rules)
    logger.info("Pruned %d redundant rules -> %d rules kept", len(rules) - len(pruned), len(pruned))
    pruned.to_csv(RESULTS_DIR / "association_rules_pruned.csv", index=False)
    base = items["congestion"].value_counts(normalize=True)
    top = pruned[pruned["then"].isin(["congestion=Severe", "congestion=Low"])].head(12).copy()
    top["plain_language"] = [plain_language(r, base[r["then"].split("=")[1]]) for _, r in top.iterrows()]
    top.round(4).to_csv(RESULTS_DIR / "association_rules_top.csv", index=False)
    ct = pd.crosstab(items["weather"], items["congestion"], normalize="index")[["Low", "Medium", "High", "Severe"]]
    lift_tbl = ct.div(base[ct.columns], axis=1).round(3)
    lift_tbl.insert(0, "n_hours", items["weather"].value_counts())
    lift_tbl.to_csv(RESULTS_DIR / "weather_vs_congestion_lift.csv")
    logger.info("Weather-only lift table (values near 1.0 = weather alone is uninformative):\n%s", lift_tbl.to_string())
    logger.info("Top rules by lift:\n%s", top[["if", "then", "support", "confidence", "lift"]].head(8).round(3).to_string())
    return top


def main(argv=None) -> int:
    from .log_config import setup_logging
    parser = argparse.ArgumentParser(description="Unsupervised learning")
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args(argv)
    setup_logging(common.P3 / "pipeline_part3.log", debug=args.debug, mode="a")
    try:
        RESULTS_DIR.mkdir(exist_ok=True)
        df = common.load_dataset()
        run_kmeans(df)
        run_association_rules(df)
    except (OSError, ValueError, KeyError) as exc:
        logger.error("Unsupervised analysis failed: %s", exc, exc_info=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
