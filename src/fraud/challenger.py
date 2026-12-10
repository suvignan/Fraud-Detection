"""Champion vs challenger: what the training, the comparison and the promotion scripts share (Model Drift Day 13).

The simulated clock: at `as_of`, only rows whose label had ARRIVED are visible (txn_time + label delay <= as_of).
The label delay is read from the drift spec (Model Drift's config/monitoring_spec_fraud.yaml), never copied here.
"""
import hashlib
import os
import subprocess
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import average_precision_score

from fraud.utils.common import load_json, read_yaml

ROOT = Path(__file__).resolve().parents[2]
TIME = "trans_date_trans_time"
TARGET = "is_fraud"
DRIFT_SPEC = Path(os.environ.get("DRIFT_SPEC", ROOT.parent / "Model Drift/config/monitoring_spec_fraud.yaml"))
DRILL_START = pd.Timestamp("2020-06-21 12:14:00")   # scenario D starts after the champion's data ends


def label_delay_days(spec_path=DRIFT_SPEC):
    with open(spec_path, encoding="utf-8") as f:
        return int(yaml.safe_load(f)["labels"]["delay_days"])


def slice_dates(as_of, gate, delay_days):
    """Three slices, newest last, never overlapping: train < val < holdout <= the last matured label."""
    matured_end = pd.Timestamp(as_of) - pd.Timedelta(days=delay_days)
    holdout_start = matured_end - pd.Timedelta(weeks=gate["holdout_weeks"])
    val_start = holdout_start - pd.Timedelta(weeks=gate["val_weeks"])
    return {"matured_end": matured_end, "holdout_start": holdout_start, "val_start": val_start}


def load_history(params, as_of, delay_days, scenario="none"):
    """All feature rows (built on train + test history together, as on Day 1) whose label had arrived by as_of.
    The card-history features only look backwards, so dropping later rows doesn't change earlier rows' features."""
    data = params["data"]
    history = pd.concat([pd.read_parquet(data["features_train"]), pd.read_parquet(data["features_test"])],
                        ignore_index=True)
    history = history.sort_values(TIME).reset_index(drop=True)
    arrived = history[TIME] + pd.Timedelta(days=delay_days) <= pd.Timestamp(as_of)
    history = history[arrived].reset_index(drop=True)
    if scenario == "D":
        history = scenario_d(history)
    return history


def scenario_d(history, seed=42):
    """Day 6 scenario D (a new daytime fraud pattern), only after the champion's data ends: half the night frauds
    become legit, and the same number of ordinary daytime purchases become fraud. The fraud total is unchanged."""
    d = history.copy()
    rng = np.random.default_rng(seed)
    after = d[TIME] >= DRILL_START
    night_fraud = d.index[after & (d[TARGET] == 1) & (d["hour"].isin([22, 23, 0, 1, 2, 3]))]
    flip_off = rng.choice(night_fraud, size=len(night_fraud) // 2, replace=False)
    day_legit = d.index[after & (d[TARGET] == 0) & (d["amt"].between(20, 80)) & (d["hour"].between(10, 16))
                        & (d["category"].isin(["gas_transport", "grocery_pos"]))]
    flip_on = rng.choice(day_legit, size=len(flip_off), replace=False)
    d.loc[flip_off, TARGET] = 0
    d.loc[flip_on, TARGET] = 1
    return d


def between(history, start, end):
    """Rows with start <= time < end (None = open)."""
    keep = pd.Series(True, index=history.index)
    if start is not None:
        keep = keep & (history[TIME] >= pd.Timestamp(start))
    if end is not None:
        keep = keep & (history[TIME] < pd.Timestamp(end))
    return history[keep].reset_index(drop=True)


def holdout_slice(history, dates):
    """The holdout includes the last matured row (its label arrived exactly at as_of)."""
    return history[history[TIME] >= dates["holdout_start"]].reset_index(drop=True)


def model_hash(path):
    """The serving hash: the API reports md5(model.json)[:12] as model_version."""
    return hashlib.md5(Path(path).read_bytes()).hexdigest()[:12]


def capacity_threshold(val_scores, rate):
    """The score above which `rate` of the val rows are alerted: the same analyst workload for every model."""
    return float(np.quantile(val_scores, 1 - rate))


def recall_at(y, scores, threshold):
    y = np.asarray(y) == 1
    return float((scores[y] >= threshold).mean())


def paired_diff(y, s_champ, s_chall, n=1000, seed=42):
    """Challenger - champion PR-AUC, bootstrapped on the SAME rows for both models (pairing cancels the luck of
    which frauds landed in the holdout, which moves both models together). Returns point, 2.5%, 97.5%."""
    y = np.asarray(y)
    rng = np.random.default_rng(seed)
    point = average_precision_score(y, s_chall) - average_precision_score(y, s_champ)
    diffs = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].sum() == 0:
            continue
        diffs.append(average_precision_score(y[i], s_chall[i]) - average_precision_score(y[i], s_champ[i]))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return float(point), float(lo), float(hi)


def gate_commit():
    """The commit in force for params.yaml (where the gate lives). An uncommitted gate is refused: the rule must be
    on record before any number it judges."""
    dirty = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain", "params.yaml"],
                           capture_output=True, text=True).stdout.strip()
    if dirty:
        raise SystemExit("params.yaml has uncommitted changes: commit the gate before training or comparing")
    return subprocess.run(["git", "-C", str(ROOT), "log", "-1", "--format=%H", "--", "params.yaml"],
                          capture_output=True, text=True).stdout.strip()


def code_commit():
    return subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()


def load_version(client, name, alias):
    """A registered version by alias: the XGBoost model, its feature spec, guardrails and tags."""
    version = client.get_model_version_by_alias(name, alias)
    model = mlflow.xgboost.load_model(f"models:/{name}@{alias}")
    serving = Path(mlflow.artifacts.download_artifacts(run_id=version.run_id, artifact_path="serving"))
    return {"version": version.version, "run_id": version.run_id, "tags": version.tags, "model": model,
            "spec": load_json(serving / "feature_spec.json")}


def params():
    return read_yaml(ROOT / "params.yaml")
