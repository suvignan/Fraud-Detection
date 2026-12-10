"""One-off: register the model that serves today as version 1 with alias `champion`, from its ORIGINAL MLflow run.

Checks first that the run's model.json is byte-identical to models/model.json (the file the API serves), then adds to
that run what the registry needs: the model in MLflow's XGBoost format, the serving files and its drift profiles
(Model Drift's profiles/, built for this exact model).

    "ml environment/Scripts/python.exe" scripts/register_champion.py                    # registered model "fraud"
    "ml environment/Scripts/python.exe" scripts/register_champion.py --name fraud-drill # the drill's own copy
"""
import argparse
import hashlib
import sys
from pathlib import Path

import mlflow
from dotenv import load_dotenv
from xgboost import XGBClassifier

from fraud.challenger import ROOT, model_hash, params

CHAMPION_RUN = "b1a37ead8f2e42099ca1dbb25e3815d6"      # the pipeline run of 2026-10-13 (val PR-AUC 0.9401)
DRIFT_PROFILES = ROOT.parent / "Model Drift/profiles"


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default="fraud")
    args = parser.parse_args()
    load_dotenv()
    p = params()
    client = mlflow.MlflowClient()

    # 1. The run's model must be the served model, byte for byte
    logged = Path(mlflow.artifacts.download_artifacts(run_id=CHAMPION_RUN, artifact_path="model.json"))
    served = ROOT / p["artifacts"]["model"]
    same = hashlib.md5(logged.read_bytes()).digest() == hashlib.md5(served.read_bytes()).digest()
    print("run model.json == models/model.json:", same)
    assert same
    served_hash = model_hash(served)

    # 2. Add the registry's model format, serving files and drift profiles to the ORIGINAL run (once)
    have = [a.path for a in client.list_artifacts(CHAMPION_RUN)]
    if "drift_profiles" not in have:
        model = XGBClassifier()
        model.load_model(served)
        with mlflow.start_run(run_id=CHAMPION_RUN):
            info = mlflow.xgboost.log_model(model, name="model", model_format="json")
            mlflow.log_artifact(str(ROOT / p["artifacts"]["feature_spec"]), "serving")
            mlflow.log_artifact(str(ROOT / p["artifacts"]["guardrails"]), "serving")
            for name in ["fraud_reference", "fraud_val_scores", "fraud_seasonal"]:
                mlflow.log_artifact(str(DRIFT_PROFILES / f"{name}.json"), "drift_profiles")
            mlflow.log_metric("val_pr_auc_exact", p["challenger_gate"]["canary_val_pr_auc"])
        model_uri = info.model_uri
    else:                                       # already logged (MLflow 3 keeps it as a logged model, not runs:/)
        model_uri = client.search_model_versions(f"run_id = '{CHAMPION_RUN}'")[0].source

    # 3. Register, alias, and the tags the comparison and the drift job read
    version = mlflow.register_model(model_uri, args.name)
    tags = {"model_hash": served_hash, "val_start": "2020-03-21 00:00:00", "val_end": "2020-06-21 12:14:00",
            "cutoff": str(p["evaluation"]["cutoff"]), "scenario": "none", "role": "first champion"}
    for key, value in tags.items():
        client.set_model_version_tag(args.name, version.version, key, value)
    client.set_registered_model_alias(args.name, "champion", version.version)
    print(f"{args.name} v{version.version} = champion (model_hash {served_hash})")


if __name__ == "__main__":
    main()
