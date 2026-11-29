"""Task 4 (advanced AI technique) - post-training INT8 quantisation of the neural-network demand model, evaluated honestly.

What is done
  * Weights of the trained MLP (models/mlp_regressor_v4.joblib) are quantised to signed 8-bit integers with one scale per output neuron
    (symmetric, per-channel). Biases stay float32 (standard practice).
  * Four variants are compared on the 2018 test year: float64 original, float16 weights, INT8 weights (dequantised at run time) and
    INT8 weights + dynamically quantised INT8 activations, one scale per row (a real integer matrix multiply accumulated in int32).
  * Reported per variant: MAE, R2, largest prediction change, stored parameter size, latency.
Limits: implemented in NumPy (no TFLite / PyTorch available), so latency is NOT representative of integer hardware; the model has only ~3.9k
parameters, so absolute size savings are tiny. The point is the accuracy-versus-size trade-off and the method.
Usage (from part3_machine_learning/):  python -m src.quantisation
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

from . import common
from .common import FIG_DIR, MODELS_DIR, RESULTS_DIR
from .tracking import Tracker

logger = logging.getLogger(__name__)


def quantise_int8(w: np.ndarray):
    """Symmetric per-output-channel INT8 quantisation. Returns (int8 matrix, float32 scale per column). dequantised = q * scale."""
    scale = np.abs(w).max(axis=0) / 127.0
    scale = np.where(scale == 0, 1.0, scale)
    q = np.clip(np.round(w / scale), -127, 127).astype(np.int8)
    return q, scale.astype(np.float32)


def forward(x: np.ndarray, layers: list, mode: str) -> np.ndarray:
    """layers: list of dicts with w (float), q, scale, b. mode: float | fp16 | int8_weights | int8_full."""
    h = x
    for i, L in enumerate(layers):
        if mode == "float":
            z = h @ L["w"] + L["b"]
        elif mode == "fp16":
            z = h @ L["w"].astype(np.float16).astype(np.float64) + L["b"]
        elif mode == "int8_weights":
            z = h @ (L["q"].astype(np.float64) * L["scale"]) + L["b"]
        elif mode == "int8_full":                            # dynamic activation quantisation + integer matmul (int32 accumulator)
            s_x = np.maximum(np.abs(h).max(axis=1, keepdims=True) / 127.0, 1e-12)      # one scale per row (per-sample dynamic quantisation)
            hq = np.clip(np.round(h / s_x), -127, 127).astype(np.int8)
            z = (hq.astype(np.int32) @ L["q"].astype(np.int32)).astype(np.float64) * s_x * L["scale"] + L["b"]
        else:
            raise ValueError(f"unknown mode {mode}")
        h = np.maximum(z, 0) if i < len(layers) - 1 else z
    return h.ravel()


def extract_layers(pipeline) -> tuple:
    scaler, mlp = pipeline[0], pipeline[-1]
    layers = []
    for w, b in zip(mlp.coefs_, mlp.intercepts_):
        q, s = quantise_int8(w)
        layers.append({"w": w, "q": q, "scale": s, "b": b.astype(np.float32)})
    return scaler, layers


def stored_bytes(layers: list, mode: str) -> int:
    per_w = {"float": 8, "fp16": 2, "int8_weights": 1, "int8_full": 1}[mode]
    scales = 4 * sum(len(L["scale"]) for L in layers) if mode.startswith("int8") else 0
    return sum(L["w"].size * per_w + L["b"].size * 4 for L in layers) + scales


def main(argv=None) -> int:
    from .log_config import setup_logging
    parser = argparse.ArgumentParser(description="INT8 post-training quantisation of the neural network")
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args(argv)
    setup_logging(common.P3 / "pipeline_part3.log", debug=args.debug, mode="a")
    try:
        df = common.load_dataset()
        _, test = common.temporal_split(df)
        Xte, yte = common.make_model_features(test), test["traffic_volume"].to_numpy()
        pipe = joblib.load(MODELS_DIR / "mlp_regressor_v4.joblib")
        scaler, layers = extract_layers(pipe)
        x = scaler.transform(Xte)
        base_pred = forward(x, layers, "float")
        if not np.allclose(base_pred, pipe.predict(Xte), atol=1e-6):
            raise ValueError("NumPy forward pass does not reproduce the scikit-learn MLP")
        logger.info("NumPy forward pass reproduces the scikit-learn MLP (sanity check passed)")
        rows, tracker = [], Tracker(common.MLRUNS_DIR)
        for mode, label in (("float", "float64 (original)"), ("fp16", "float16 weights"), ("int8_weights", "INT8 weights"), ("int8_full", "INT8 weights + activations")):
            pred = forward(x, layers, mode)
            t0 = time.perf_counter()
            for _ in range(20):
                forward(x, layers, mode)
            ms = (time.perf_counter() - t0) / 20 * 1000
            r = {"variant": label, "mode": mode, "mae": mean_absolute_error(yte, pred), "r2": r2_score(yte, pred),
                 "max_abs_change_vs_float": float(np.abs(pred - base_pred).max()), "param_bytes": stored_bytes(layers, mode), "latency_ms_per_6533_rows": ms}
            rows.append(r)
            with tracker.start_run("advanced-technique-quantisation", f"mlp_v4-{mode}", {"task": "regression", "technique": "post-training quantisation"}) as run:
                run.log_params({"variant": label, "algorithm": "mlp_regressor", "quantisation": mode, "granularity": "per-output-channel"})
                run.log_metrics({k: v for k, v in r.items() if k not in ("variant", "mode")})
            logger.info("%-28s MAE=%.2f R2=%.4f max change=%.1f veh/h size=%d B latency=%.1f ms", label, r["mae"], r["r2"], r["max_abs_change_vs_float"], r["param_bytes"], ms)
        res = pd.DataFrame(rows)
        res["size_vs_float"] = (res["param_bytes"] / res["param_bytes"].iloc[0]).round(3)
        res.round(4).to_csv(RESULTS_DIR / "quantisation_results.csv", index=False)
        drop = res.loc[res["mode"] == "int8_full", "mae"].iloc[0] - res["mae"].iloc[0]
        if abs(drop) > 0.02 * res["mae"].iloc[0]:
            logger.warning("INT8 changed MAE by %.1f vehicles/h (> 2%% of baseline): review before deploying", drop)

        # persist the INT8 model (integers + scales) and register it as a version
        npz = MODELS_DIR / "mlp_regressor_v4_int8.npz"
        np.savez_compressed(npz, scaler_mean=scaler.mean_, scaler_scale=scaler.scale_,
                            **{f"q{i}": L["q"] for i, L in enumerate(layers)}, **{f"s{i}": L["scale"] for i, L in enumerate(layers)}, **{f"b{i}": L["b"] for i, L in enumerate(layers)})
        reg_path = MODELS_DIR / "registry.json"
        registry = [r for r in json.loads(reg_path.read_text()) if r["model"] != "mlp_regressor_int8"]
        i8 = res[res["mode"] == "int8_full"].iloc[0]
        registry.append({"task": "regression", "model": "mlp_regressor_int8", "version": "v4-int8", "file": npz.name, "metrics": {"mae": round(float(i8["mae"]), 4), "r2": round(float(i8["r2"]), 4)},
                         "params": {"quantisation": "int8 weights + dynamic int8 activations", "granularity": "per-output-channel"}, "size_mb": round(npz.stat().st_size / 1e6, 4),
                         "data_hash": registry[0]["data_hash"], "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds")})
        reg_path.write_text(json.dumps(registry, indent=2))
        logger.info("Saved %s and registered it as v4-int8", npz.name)

        fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
        ax[0].bar(res["variant"], res["mae"], color=["#3182bd", "#6baed6", "#fd8d3c", "#e6550d"]); ax[0].set(title="Test MAE (vehicles/h)", ylim=(res["mae"].min() * 0.9, res["mae"].max() * 1.1))
        ax[1].bar(res["variant"], res["param_bytes"] / 1024, color=["#3182bd", "#6baed6", "#fd8d3c", "#e6550d"]); ax[1].set(title="Stored parameters (KiB)")
        for a in ax:
            a.tick_params(axis="x", rotation=25)
        fig.tight_layout(); FIG_DIR.mkdir(exist_ok=True); fig.savefig(FIG_DIR / "quantisation_tradeoff.png", dpi=130); plt.close(fig)
        logger.info("Saved figure: figures/quantisation_tradeoff.png")
    except (OSError, ValueError, KeyError) as exc:
        logger.error("Quantisation failed: %s", exc, exc_info=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
