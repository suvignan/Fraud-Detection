"""Design A's safety net: no MODEL_URI = the baked model; an unreachable registry = the baked model, said out loud."""
from fraud.api.model_source import serving_files

PARAMS = {"artifacts": {"model": "models/model.json", "feature_spec": "models/feature_spec.json",
                        "guardrails": "models/guardrails.json"}, "evaluation": {"cutoff": 0.9}}


def test_no_model_uri_serves_the_baked_model(monkeypatch):
    monkeypatch.delenv("MODEL_URI", raising=False)
    files = serving_files(PARAMS)
    assert files["source"] == "baked"
    assert str(files["model_path"]).replace("\\", "/") == "models/model.json"
    assert files["cutoff"] == 0.9


def test_unreachable_registry_falls_back_to_the_baked_model(monkeypatch):
    monkeypatch.setenv("MODEL_URI", "models:/fraud@champion")
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:9")      # nothing listens on port 9
    monkeypatch.setenv("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "0")
    monkeypatch.setenv("MLFLOW_HTTP_REQUEST_TIMEOUT", "2")
    files = serving_files(PARAMS)
    assert files["source"].startswith("baked (registry")
    assert str(files["model_path"]).replace("\\", "/") == "models/model.json"
