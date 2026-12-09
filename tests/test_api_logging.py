"""What reaches the prediction log: unknown categories never do, and only an allowed replay is marked 'replay'."""
from pathlib import Path
from types import SimpleNamespace

import pytest

NEEDED = [Path("models/feature_spec.json")]
pytestmark = pytest.mark.skipif(not all(p.exists() for p in NEEDED), reason="needs models/feature_spec.json")

VALID = {"cc_num": 4613314721966, "trans_date_trans_time": "2020-06-21 22:45:00", "amt": 950.0,
         "category": "shopping_net", "dob": "1975-03-14"}


def test_unknown_category_is_rejected_with_422_and_never_logged(monkeypatch):
    from fastapi.testclient import TestClient

    from fraud.api import main

    calls = []
    monkeypatch.setattr(main, "record_prediction", lambda *args, **kwargs: calls.append(args))
    client = TestClient(main.app)                      # no lifespan: validation runs before any model or DB code
    response = client.post("/predict", json={**VALID, "category": "online_shopping"})
    assert response.status_code == 422
    assert "unknown category" in response.text
    assert calls == []                                 # nothing written to the log or the card history


LOCAL_DATA = [Path("data/interim/ingested_train.parquet"), Path("data/interim/ingested_test.parquet"),
              Path("models/model.json")]


@pytest.mark.skipif(not all(p.exists() for p in LOCAL_DATA), reason="needs the model and the file history store")
def test_log_keeps_the_exact_score_the_response_rounds_it(monkeypatch):
    """Score drift is measured in bins as narrow as 0.0003: a rounded logged score alone turned the drift red."""
    from fastapi.testclient import TestClient

    from fraud.api import main

    logged = []
    monkeypatch.setenv("HISTORY_BACKEND", "file")
    monkeypatch.setattr(main, "record_prediction", lambda *args, **kwargs: logged.append(args))
    with TestClient(main.app) as client:
        main.app.state.engine = object()               # pretend Neon is on, so the log call happens
        body = client.post("/predict", json=VALID).json()
        main.app.state.engine = None
    exact = logged[0][-1]                              # record_prediction(..., traffic, score)
    assert body["fraud_score"] == round(exact, 4)
    assert exact != body["fraud_score"]                 # the log is NOT the rounded number


def fake_request(allow_replay, headers):
    return SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(allow_replay=allow_replay)), headers=headers)


@pytest.mark.parametrize("allow_replay, headers, expected", [
    (False, {"X-Replay": "1"}, "live"),               # production: the header is ignored
    (True, {"X-Replay": "1"}, "replay"),              # local replay run with ALLOW_REPLAY=1
    (True, {}, "live"),
])
def test_only_an_allowed_replay_is_marked_replay(allow_replay, headers, expected):
    from fraud.api.main import traffic_of

    assert traffic_of(fake_request(allow_replay, headers)) == expected


@pytest.mark.skipif(not all(p.exists() for p in LOCAL_DATA), reason="needs the model and the file history store")
def test_failed_log_write_is_counted_on_health(monkeypatch):
    """Model Drift Day 12: a log write that fails must show up on /health, or drift runs on a biased sample unseen."""
    from fastapi.testclient import TestClient

    from fraud.api import main

    def broken(*args, **kwargs):
        raise ConnectionError("Neon unreachable")

    monkeypatch.setenv("HISTORY_BACKEND", "file")
    monkeypatch.setattr(main, "record_prediction", broken)
    with TestClient(main.app, raise_server_exceptions=False) as client:
        main.app.state.engine = object()               # pretend Neon is on, so the log call happens
        client.post("/predict", json=VALID)
        main.app.state.engine = None
        health = client.get("/health").json()
        version = client.get("/version").json()
    assert (health["log_writes"], health["log_write_failures"]) == (1, 1)
    assert version["model_version"] == health["model_version"]
