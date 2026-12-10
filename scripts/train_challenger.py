"""Train a challenger at a simulated `as_of`, log it to MLflow (DagsHub), register it with alias `challenger`.

Same features, same hyperparameters, same early stopping (ModelTrainer, unchanged): the challenger differs from the
champion ONLY in its data, so a win or a loss can be explained.

    "ml environment/Scripts/python.exe" scripts/train_challenger.py --as-of 2021-02-15
    "ml environment/Scripts/python.exe" scripts/train_challenger.py --as-of 2021-02-15 --scenario D   # drill 2
"""
import argparse
import sys
import tempfile
from datetime import date
from pathlib import Path

import mlflow
import pandas as pd
from dotenv import load_dotenv
from drift.profiles.fraud_build import build_fraud_profiles, save_fraud_profiles
from sklearn.metrics import average_precision_score
from xgboost import XGBClassifier

from fraud.challenger import (
    ROOT,
    TARGET,
    TIME,
    between,
    capacity_threshold,
    code_commit,
    gate_commit,
    label_delay_days,
    load_history,
    model_hash,
    params,
    slice_dates,
)
from fraud.components.model_trainer import ModelTrainer
from fraud.entity.artifact_entity import DataSplitArtifact
from fraud.entity.config_entity import ModelTrainerConfig
from fraud.features.build_features import make_model_input
from fraud.utils.common import load_json

OUT = ROOT / "models/challenger"                  # local working files (git-ignored); the registry keeps the model


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--as-of", required=True)
    parser.add_argument("--scenario", default="none", choices=["none", "D"])
    parser.add_argument("--name", default=None, help="registered model (default: fraud, or fraud-drill for D)")
    parser.add_argument("--trigger-report-id", default="", help="the drift report that asked for it")
    args = parser.parse_args()
    name = args.name or ("fraud-drill" if args.scenario == "D" else "fraud")
    if args.scenario == "D" and name == "fraud":
        raise SystemExit("scenario D is synthetic fraud: it never goes into the public 'fraud' registry")
    load_dotenv()

    p = params()
    gate = p["challenger_gate"]
    commit_of_gate = gate_commit()
    delay = label_delay_days()
    dates = slice_dates(args.as_of, gate, delay)

    # 1. The data the challenger may see: labels arrived by as_of; train < val < holdout (holdout never touched here)
    history = load_history(p, args.as_of, delay, args.scenario)
    train = between(history, None, dates["val_start"])
    val = between(history, dates["val_start"], dates["holdout_start"])
    print(f"as_of {args.as_of} | delay {delay} d | matured to {dates['matured_end'].date()}")
    for label, part in [("train", train), ("val", val)]:
        print(f"{label:5s} {part[TIME].min()}..{part[TIME].max()}  {len(part):,} rows, {part[TARGET].sum()} frauds")

    # 2. The SAME trainer as the champion, pointed at the challenger's slices
    OUT.mkdir(parents=True, exist_ok=True)
    train.to_parquet(OUT / "train.parquet", index=False)
    val.to_parquet(OUT / "val.parquet", index=False)
    split = DataSplitArtifact(train_path=OUT / "train.parquet", val_path=OUT / "val.parquet",
                              test_path=OUT / "val.parquet", train_rows=len(train), val_rows=len(val), test_rows=0)
    config = ModelTrainerConfig(model_params=p["model"], model_path=OUT / "model.json",
                                feature_spec_path=ROOT / p["artifacts"]["feature_spec"],
                                guardrails_path=OUT / "guardrails.json", target=TARGET)
    trained = ModelTrainer(split, config).initiate_model_training()

    # 3. Val metrics, and the challenger's own threshold at the analysts' capacity
    model = XGBClassifier()
    model.load_model(trained.model_path)
    spec = load_json(ROOT / p["artifacts"]["feature_spec"])
    val_scores = model.predict_proba(make_model_input(val, spec))[:, 1]
    train_scores = model.predict_proba(make_model_input(train, spec))[:, 1]
    val_y = val[TARGET].to_numpy()
    val_pr_auc = float(average_precision_score(val_y, val_scores))
    cutoff = capacity_threshold(val_scores, gate["capacity_alert_rate"])
    served_hash = model_hash(trained.model_path)
    print(f"val PR-AUC {val_pr_auc:.4f} | cutoff at {gate['capacity_alert_rate']:.2%} capacity {cutoff:.4f} | "
          f"trees {trained.best_iteration + 1} | model_hash {served_hash}")

    # 4. Its drift profiles, built from ITS slices (they move with the model: promotion and rollback carry them)
    months = sorted(pd.Series(train[TIME]).dt.strftime("%Y-%m").unique())
    profiles = build_fraud_profiles(
        train, train_scores, val_scores, val_y, cutoff, served_hash,
        {"created": date.today().isoformat(), "commit": code_commit()[:7],
         "ref_period": f"{train[TIME].min().date()}..{dates['val_start'].date()}",
         "val_period": f"{dates['val_start'].date()}..{dates['holdout_start'].date()}",
         "seasonal_period": f"{months[0]}..{months[-1]}", "seasonal_months": months})
    profile_dir = Path(tempfile.mkdtemp()) / "drift_profiles"
    save_fraud_profiles(profiles, profile_dir)

    # 5. MLflow: params (incl. as_of and the slices), val metrics, the model, the serving files, the profiles
    mlflow.set_experiment(p["mlflow"]["experiment"])
    with mlflow.start_run(run_name=f"challenger-{args.as_of}" + ("-D" if args.scenario == "D" else "")) as run:
        mlflow.log_params({**p["model"], "as_of": args.as_of, "label_delay_days": delay, "scenario": args.scenario,
                           "train_end": str(dates["val_start"]), "val_start": str(dates["val_start"]),
                           "val_end": str(dates["holdout_start"]), "holdout_start": str(dates["holdout_start"]),
                           "holdout_end": str(dates["matured_end"]),
                           "scale_pos_weight": round(trained.scale_pos_weight, 2),
                           "git_commit": code_commit(), "gate_commit": commit_of_gate,
                           "trigger_report_id": args.trigger_report_id or "manual"})
        mlflow.log_metrics({"val_pr_auc_exact": val_pr_auc, "best_iteration": trained.best_iteration,
                            "cutoff_at_capacity": cutoff, "val_alert_rate": float((val_scores >= cutoff).mean())})
        info = mlflow.xgboost.log_model(model, name="model", model_format="json")
        mlflow.log_artifact(str(ROOT / p["artifacts"]["feature_spec"]), "serving")
        mlflow.log_artifact(str(trained.guardrails_path), "serving")
        mlflow.log_artifacts(str(profile_dir), "drift_profiles")

    # 6. Register it and point the alias `challenger` at it
    client = mlflow.MlflowClient()
    version = mlflow.register_model(info.model_uri, name)
    tags = {"model_hash": served_hash, "val_start": str(dates["val_start"]), "val_end": str(dates["holdout_start"]),
            "cutoff": repr(cutoff), "scenario": args.scenario, "as_of": args.as_of, "role": "challenger"}
    for key, value in tags.items():
        client.set_model_version_tag(name, version.version, key, value)
    client.set_registered_model_alias(name, "challenger", version.version)
    print(f"{name} v{version.version} = challenger (run {run.info.run_id})")


if __name__ == "__main__":
    main()
