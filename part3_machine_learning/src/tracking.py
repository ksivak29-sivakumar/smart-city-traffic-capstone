"""Experiment tracking with an MLflow-compatible API.

* If the ``mlflow`` package is installed, every call is forwarded to real MLflow (tracking URI = part3_machine_learning/mlruns).
* Otherwise a small file-based tracker writes MLflow's file-store layout (mlruns/<experiment_id>/<run_id>/{meta.yaml,params,metrics,tags,artifacts}).
  NOTE: mlflow could not be installed in the build environment, so this fallback follows MLflow's documented file-store layout but has NOT been
  verified against the MLflow UI. Re-running the training scripts after `pip install mlflow` produces real MLflow runs.
"""
import json
import logging
import os
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

logger = logging.getLogger(__name__)

try:                                    # pragma: no cover
    import mlflow
    HAVE_MLFLOW = True
except ImportError:
    mlflow, HAVE_MLFLOW = None, False


def _now_ms() -> int:
    return int(time.time() * 1000)


class _FileRun:
    def __init__(self, exp_dir: Path, exp_id: str, run_name: str, tags: dict):
        self.run_id = uuid.uuid4().hex
        self.dir = exp_dir / self.run_id
        for sub in ("params", "metrics", "tags", "artifacts"):
            (self.dir / sub).mkdir(parents=True, exist_ok=True)
        self.exp_id, self.run_name, self.start = exp_id, run_name, _now_ms()
        self.set_tags({"mlflow.runName": run_name, **tags})

    def set_tags(self, tags: dict):
        for k, v in tags.items():
            (self.dir / "tags" / k).write_text(str(v))

    def log_params(self, params: dict):
        for k, v in params.items():
            (self.dir / "params" / k).write_text(str(v))

    def log_metrics(self, metrics: dict, step: int = 0):
        for k, v in metrics.items():
            with open(self.dir / "metrics" / k, "a") as fh:
                fh.write(f"{_now_ms()} {float(v)} {step}\n")

    def log_artifact(self, path: Path):
        (self.dir / "artifacts" / (Path(path).name + ".ref")).write_text(f"models/{Path(path).name}\n")   # reference only

    def finish(self, status: str = "FINISHED"):
        (self.dir / "meta.yaml").write_text(
            f"artifact_uri: artifacts\nend_time: {_now_ms()}\nentry_point_name: ''\nexperiment_id: '{self.exp_id}'\nlifecycle_stage: active\n"
            f"run_id: {self.run_id}\nrun_name: {self.run_name}\nsource_name: ''\nsource_type: 4\nsource_version: ''\nstart_time: {self.start}\nstatus: {status}\nuser_id: capstone\n")


class Tracker:
    """with tracker.start_run('experiment', 'run-name', tags={...}) as run: run.log_params({...}); run.log_metrics({...})"""

    def __init__(self, tracking_dir: Path):
        self.dir = Path(tracking_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.backend = "mlflow" if HAVE_MLFLOW else "file"
        if HAVE_MLFLOW:
            os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")   # MLflow >= 3.x refuses ./mlruns file stores without this opt-in
            mlflow.set_tracking_uri(self.dir.resolve().as_uri())
        logger.info("Experiment tracking backend: %s (%s)", self.backend, self.dir.name)

    def _experiment_dir(self, name: str):
        index = self.dir / "experiments.json"
        exps = json.loads(index.read_text()) if index.exists() else {}
        if name not in exps:
            exps[name] = str(len(exps) + 1)
            index.write_text(json.dumps(exps, indent=2))
        exp_id = exps[name]
        exp_dir = self.dir / exp_id
        exp_dir.mkdir(exist_ok=True)
        (exp_dir / "meta.yaml").write_text(f"artifact_location: {exp_id}\ncreation_time: {_now_ms()}\nexperiment_id: '{exp_id}'\nlast_update_time: {_now_ms()}\nlifecycle_stage: active\nname: {name}\n")
        return exp_dir, exp_id

    @contextmanager
    def start_run(self, experiment: str, run_name: str, tags: dict | None = None):
        tags = tags or {}
        if HAVE_MLFLOW:                                       # pragma: no cover
            mlflow.set_experiment(experiment)
            with mlflow.start_run(run_name=run_name, tags=tags) as active:
                yield _MlflowRun(active)
            return
        exp_dir, exp_id = self._experiment_dir(experiment)
        run = _FileRun(exp_dir, exp_id, run_name, tags)
        try:
            yield run
            run.finish("FINISHED")
        except Exception:
            run.finish("FAILED")
            raise
        finally:
            logger.info("Tracked run '%s' in experiment '%s' (run_id=%s)", run_name, experiment, run.run_id[:8])


class _MlflowRun:                                              # pragma: no cover
    def __init__(self, active): self.run_id = active.info.run_id
    def set_tags(self, tags): mlflow.set_tags(tags)
    def log_params(self, params): mlflow.log_params(params)
    def log_metrics(self, metrics, step=0): mlflow.log_metrics(metrics, step=step)
    def log_artifact(self, path): mlflow.log_artifact(str(path))
