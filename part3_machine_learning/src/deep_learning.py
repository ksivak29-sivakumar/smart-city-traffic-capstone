"""Task 3 - neural network for demand prediction + explainability (grouped Shapley values).

Model: MLPRegressor (64-32 ReLU) on standardised features, early stopping. An LSTM was not used: no deep-learning framework (PyTorch/TensorFlow)
could be installed in the build environment, so the neural-network option was chosen. Shapley explanations are applied DIRECTLY to the neural
network and, for comparison, to the gradient-boosting model.
Usage (from part3_machine_learning/):  python -m src.deep_learning [--debug]
"""
import argparse
import json
import logging
import sys
import time
from datetime import datetime, timezone

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import common
from .common import FEATURE_GROUPS, FIG_DIR, MODELS_DIR, RANDOM_STATE, RESULTS_DIR
from .explain import check_additivity, grouped_shapley
from .tracking import Tracker

logger = logging.getLogger(__name__)


def main(argv=None) -> int:
    from .log_config import setup_logging
    parser = argparse.ArgumentParser(description="Neural network + explainability")
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args(argv)
    setup_logging(common.P3 / "pipeline_part3.log", debug=args.debug, mode="a")
    try:
        df = common.load_dataset()
        train, test = common.temporal_split(df)
        Xtr, Xte = common.make_model_features(train), common.make_model_features(test)
        ytr, yte = train["traffic_volume"], test["traffic_volume"]
        nn = make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(64, 32), activation="relu", early_stopping=True, validation_fraction=0.1,
                                                          n_iter_no_change=15, max_iter=400, random_state=RANDOM_STATE))
        tracker = Tracker(common.MLRUNS_DIR)
        t0 = time.perf_counter()
        with tracker.start_run("neural-network-demand", "mlp_64_32-v4", {"task": "regression", "model_version": "v4", "role": "deep-learning"}) as run:
            nn.fit(Xtr, ytr)
            secs = time.perf_counter() - t0
            mlp = nn[-1]
            m = {"mae": mean_absolute_error(yte, nn.predict(Xte)), "r2": r2_score(yte, nn.predict(Xte)), "train_mae": mean_absolute_error(ytr, nn.predict(Xtr)),
                 "train_seconds": secs, "epochs_run": mlp.n_iter_}
            run.log_params({"algorithm": "mlp_regressor", "hidden_layers": "64-32", "activation": "relu", "early_stopping": True, "train_rows": len(Xtr)})
            run.log_metrics(m)
            path = MODELS_DIR / "mlp_regressor_v4.joblib"
            joblib.dump(nn, path, compress=3)
            run.log_artifact(path)
        logger.info("[neural net] MAE=%.1f R2=%.3f (train MAE %.1f) epochs=%d in %.1fs", m["mae"], m["r2"], m["train_mae"], mlp.n_iter_, secs)
        if m["train_mae"] < 0.6 * m["mae"]:
            logger.warning("Possible overfitting: train MAE %.1f is far below test MAE %.1f", m["train_mae"], m["mae"])

        reg_path = MODELS_DIR / "registry.json"
        registry = [r for r in json.loads(reg_path.read_text()) if r["model"] != "mlp_regressor"]
        registry.append({"task": "regression", "model": "mlp_regressor", "version": "v4", "file": path.name, "metrics": {k: round(float(v), 4) for k, v in m.items()},
                         "params": {"hidden_layers": "64-32", "activation": "relu", "early_stopping": "True"}, "size_mb": round(path.stat().st_size / 1e6, 2),
                         "data_hash": registry[0]["data_hash"], "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds")})
        reg_path.write_text(json.dumps(registry, indent=2))
        tbl = pd.read_csv(RESULTS_DIR / "supervised_metrics.csv")
        tbl = tbl[tbl["model"] != "mlp_regressor"]
        pd.concat([tbl, pd.DataFrame([{"task": "regression", "model": "mlp_regressor", "version": "v4", "mae": round(m["mae"], 4), "r2": round(m["r2"], 4)}])]).to_csv(RESULTS_DIR / "supervised_metrics.csv", index=False)

        # ---------------------------------------------------------------- explainability
        hgb = joblib.load(MODELS_DIR / "hist_gradient_boosting_regressor_v3.joblib")
        rng = np.random.default_rng(RANDOM_STATE)
        bg = Xtr.iloc[rng.choice(len(Xtr), 300, replace=False)]
        ex = Xte.iloc[rng.choice(len(Xte), 400, replace=False)]
        cols = list(Xtr.columns)
        results = {}
        for label, model in (("Neural network (MLP)", nn), ("Gradient boosting", hgb)):
            f = lambda a, mdl=model: mdl.predict(pd.DataFrame(a, columns=cols))
            phi, base = grouped_shapley(f, bg, ex, FEATURE_GROUPS, n_perm=30, seed=RANDOM_STATE)
            check_additivity(f, ex, phi, base)
            results[label] = (phi, base)
            logger.info("%s - mean |Shapley| by feature group (vehicles/h):\n%s", label, phi.abs().mean().sort_values(ascending=False).round(0).to_string())
            phi.assign(base=base, prediction=f(ex.to_numpy(float))).to_csv(RESULTS_DIR / f"shapley_{'mlp' if 'Neural' in label else 'hgb'}.csv")
        imp_df = pd.DataFrame({k: v[0].abs().mean() for k, v in results.items()}).sort_values("Neural network (MLP)")
        imp_df.round(1).to_csv(RESULTS_DIR / "shapley_global_importance.csv")

        FIG_DIR.mkdir(exist_ok=True)
        phi_nn, base_nn = results["Neural network (MLP)"]
        fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
        imp_df.plot.barh(ax=axes[0], color=["#3182bd", "#e6550d"]); axes[0].set(title="Global importance: mean |Shapley| (vehicles/h)", xlabel="vehicles per hour")
        hours = test.loc[ex.index, "hour"]
        axes[1].scatter(hours + rng.uniform(-.25, .25, len(hours)), phi_nn["Hour of day"], s=8, alpha=.6, color="#3182bd")
        axes[1].axhline(0, color="k", lw=.7); axes[1].set(title="Neural net: 'Hour of day' contribution vs hour", xlabel="Hour", ylabel="Shapley value (vehicles/h)")
        i = int(np.argmax(phi_nn["Hour of day"].to_numpy()))
        row = phi_nn.iloc[i].sort_values()
        axes[2].barh(row.index, row.values, color=["#d62728" if v < 0 else "#2ca02c" for v in row.values])
        axes[2].set(title=f"Local explanation: {test.loc[ex.index[i], 'date_time']:%a %Y-%m-%d %H:%M}\nbase {base_nn[i]:.0f} -> prediction {base_nn[i] + row.sum():.0f}", xlabel="Shapley value (vehicles/h)")
        fig.tight_layout(); fig.savefig(FIG_DIR / "explainability_shapley.png", dpi=130, bbox_inches="tight"); plt.close(fig)
        logger.info("Saved figure: figures/explainability_shapley.png")
        mask = (test.loc[ex.index, "is_weekend"] == 1) & (test.loc[ex.index, "hour"].between(0, 5))
        logger.info("Explained sample: %d instances (%d weekend nights)", len(ex), int(mask.sum()))
        fig, ax = plt.subplots(figsize=(7, 4))
        phi_nn.loc[ex.index[mask]].mean().sort_values().plot.barh(ax=ax, color="#756bb1")
        ax.set(title="Mean Shapley values: weekend nights (00-05h)", xlabel="vehicles/h"); fig.tight_layout()
        fig.savefig(FIG_DIR / "explainability_weekend_nights.png", dpi=130); plt.close(fig)
        logger.info("Saved figure: figures/explainability_weekend_nights.png")
    except (OSError, ValueError, KeyError) as exc:
        logger.error("Deep learning step failed: %s", exc, exc_info=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
