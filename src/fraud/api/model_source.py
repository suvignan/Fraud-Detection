"""Which model the API serves (Model Drift Day 13, design A: the registry alias).

MODEL_URI unset            -> the model baked into the image (models/), as before.
MODEL_URI=models:/fraud@champion -> that registry version: model, feature spec, guardrails and cutoff move together.
If the registry can't be reached at startup, the baked model serves and /version says so: a DagsHub outage
must never stop the API from starting.
"""
import os
from pathlib import Path

from fraud.logger import get_logger

logger = get_logger(__name__)


def baked(params: dict, why: str = "baked") -> dict:
    a = params["artifacts"]
    return {"model_path": Path(a["model"]), "spec_path": Path(a["feature_spec"]),
            "guardrails_path": Path(a["guardrails"]), "cutoff": params["evaluation"]["cutoff"], "source": why}


def serving_files(params: dict) -> dict:
    uri = os.environ.get("MODEL_URI")
    if not uri:
        return baked(params)
    try:
        import mlflow  # only needed when serving from the registry

        name, alias = uri.removeprefix("models:/").split("@")
        version = mlflow.MlflowClient().get_model_version_by_alias(name, alias)
        model_dir = Path(mlflow.artifacts.download_artifacts(uri))
        serving = Path(mlflow.artifacts.download_artifacts(run_id=version.run_id, artifact_path="serving"))
        return {"model_path": model_dir / "model.json", "spec_path": serving / "feature_spec.json",
                "guardrails_path": serving / "guardrails.json", "cutoff": float(version.tags["cutoff"]),
                "source": f"{name} v{version.version} ({alias})"}
    except Exception:
        logger.exception("Registry model %s could not be loaded: serving the baked model instead", uri)
        return baked(params, why=f"baked (registry {uri} unreachable)")
