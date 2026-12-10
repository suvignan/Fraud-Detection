"""FastAPI app: receive a transaction, return a fraud score and reason codes.

Run from the project root:   uvicorn fraud.api.main:app --reload
"""
import hashlib
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from fastapi import FastAPI, Request
from sqlalchemy.orm import Session
from xgboost import XGBClassifier

from fraud.api.card_key import card_key
from fraud.api.db import PredictionLog, create_tables, get_engine
from fraud.api.history import FileHistoryStore, HistoryStore, NeonHistoryStore, add_to_card_state
from fraud.api.model_source import serving_files
from fraud.api.reasons import reason_codes
from fraud.api.schemas import PredictionResponse, TransactionRequest
from fraud.features.build_features import add_time_features, card_features_from_totals, make_model_input
from fraud.guardrails import check_guardrails, decide
from fraud.logger import get_logger
from fraud.utils.common import load_json, read_yaml

logger = get_logger(__name__)


def build_model_input(txn: TransactionRequest, history: HistoryStore, window: str, spec: dict) -> pd.DataFrame:
    """The API's feature path: card running totals -> the 5 card features; shared recipes for the rest."""
    started = time.perf_counter()
    state = history.get_card_state(txn.cc_num, txn.trans_date_trans_time)        # 1. what we know before now
    logger.info("History lookup: %.1f ms", (time.perf_counter() - started) * 1000)  # measured ON the server
    row = pd.DataFrame([txn.model_dump()])                                        # 2. this transaction
    card_features = card_features_from_totals(                                    # 3. the 5 card features
        state.txn_count, state.amt_total, state.last_txn_time, state.recent_txn_times,
        txn.trans_date_trans_time, txn.amt, window,
    )
    row = row.assign(**card_features)
    row = add_time_features(row)                                                  # 4. hour, age
    return make_model_input(row, spec)                                            # 5. spec order + 14 categories


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Runs once at startup: load everything every request needs, keep it on app.state."""
    load_dotenv()
    params = read_yaml("params.yaml")
    files = serving_files(params)                    # baked, or the registry alias in MODEL_URI (Day 13)
    model_path = files["model_path"]

    model = XGBClassifier()
    model.load_model(model_path)

    app.state.model = model
    app.state.spec = load_json(files["spec_path"])
    app.state.limits = load_json(files["guardrails_path"])   # rule limits from the model's own train split
    app.state.cutoff = files["cutoff"]                       # a registry model brings its capacity threshold
    app.state.model_source = files["source"]
    app.state.window = params["features"]["txn_window"]
    app.state.model_version = hashlib.md5(model_path.read_bytes()).hexdigest()[:12]

    # Which history store? Decided by .env, not by code: HISTORY_BACKEND=file (default) or neon
    backend = os.environ.get("HISTORY_BACKEND", "file")
    if backend == "neon":
        app.state.engine = get_engine()
        create_tables(app.state.engine)
        app.state.history = NeonHistoryStore(app.state.engine, app.state.window)
    elif backend == "file":
        app.state.engine = None                       # file mode: offline, nothing is written anywhere
        app.state.history = FileHistoryStore(
            [Path(params["data"]["ingested_train"]), Path(params["data"]["ingested_test"])], app.state.window
        )
    else:
        raise RuntimeError(f"HISTORY_BACKEND must be 'file' or 'neon', got '{backend}'")
    logger.info("History backend: %s", backend)

    # Replays (Model Drift Day 11) may mark their rows traffic='replay' with the header X-Replay: 1, but ONLY when
    # the server itself was started with ALLOW_REPLAY=1. It is never set on Render, so a public request can't.
    app.state.allow_replay = os.environ.get("ALLOW_REPLAY") == "1"
    if app.state.allow_replay:
        logger.warning("ALLOW_REPLAY=1: requests with X-Replay: 1 are logged as replay (never in production)")

    # Monitoring the monitor's input (Model Drift Day 12): every failed log write is counted and shown on /health.
    # The drift job treats more than 1% failed as a data contract failure: its numbers would be on a biased sample.
    app.state.log_writes = 0
    app.state.log_write_failures = 0

    logger.info("Model loaded: version %s, cutoff %.4f, from %s", app.state.model_version, app.state.cutoff,
                app.state.model_source)
    yield  # setup done -> serve requests (anything after this line would run at shutdown)


app = FastAPI(title="Fraud Detection API", lifespan=lifespan)


@app.get("/health")
def health() -> dict:
    """Load balancers ping this to check the API is alive before sending traffic. The counters run since startup."""
    return {"status": "ok", "model_version": app.state.model_version,
            "log_writes": getattr(app.state, "log_writes", 0),
            "log_write_failures": getattr(app.state, "log_write_failures", 0)}


@app.get("/version")
def version() -> dict:
    """Which model is serving: the drift job checks it against the hash its profiles were built for."""
    return {"model_version": app.state.model_version, "model_source": getattr(app.state, "model_source", "baked"),
            "cutoff": getattr(app.state, "cutoff", None), "git_commit": os.environ.get("RENDER_GIT_COMMIT", "unknown")}


def traffic_of(request: Request) -> str:
    """'replay' only if the server allows replays AND the request asks for it; everything else is 'live'."""
    if getattr(request.app.state, "allow_replay", False) and request.headers.get("X-Replay") == "1":
        return "replay"
    return "live"


@app.post("/predict", response_model=PredictionResponse)
def predict(txn: TransactionRequest, request: Request) -> PredictionResponse:
    """Score one transaction: features -> fraud score -> decision at the cutoff -> reasons."""
    X = build_model_input(txn, app.state.history, app.state.window, app.state.spec)
    score = float(app.state.model.predict_proba(X)[0, 1])          # 6. [row 0, fraud column]
    is_new_card = bool(X["is_first_txn"].iloc[0] == 1)
    rule = check_guardrails(txn.amt, is_new_card, app.state.limits)  # inputs the model never learned
    decision = decide(score, app.state.cutoff, rule)                 # flag > review > approve
    reasons = reason_codes(app.state.model, X)
    if decision == "review":
        reasons = [rule[1]] + reasons[:2]                            # the rule is the main reason
    response = PredictionResponse(                                  # 7.
        fraud_score=round(score, 4),
        decision=decision,
        threshold=app.state.cutoff,
        model_version=app.state.model_version,
        reason_codes=reasons,
        guardrail=rule[0] if decision == "review" else None,
    )
    if app.state.engine is not None:                                # Neon mode: log + remember this transaction
        app.state.log_writes += 1
        try:
            record_prediction(app.state.engine, txn, X, response, app.state.window, traffic_of(request), score)
        except Exception:
            app.state.log_write_failures += 1                          # counted, then the request fails as before
            raise
    return response


def record_prediction(
    engine, txn: TransactionRequest, X: pd.DataFrame, response: PredictionResponse, window: str, traffic: str = "live",
    score: float | None = None,
) -> None:
    """One database transaction: the prediction goes in the log AND the purchase updates the card's totals.
    score: the model's EXACT score. The response rounds it to 4 decimals for people; the log must not, because
    score drift is measured in val-decile bins as narrow as 0.0003 (Model Drift Day 11: rounding alone gave red)."""
    key = card_key(txn.cc_num)
    features = {name: (None if pd.isna(value) else value if isinstance(value, str) else float(value))
                for name, value in X.iloc[0].items()}           # JSON has no NaN -> empty values become null
    with Session(engine) as session, session.begin():        # both rows saved, or neither
        session.add(PredictionLog(
            model_version=response.model_version, card_key=key, txn_time=txn.trans_date_trans_time,
            amt=txn.amt, category=txn.category, features=features,
            score=response.fraud_score if score is None else score,
            decision=response.decision, guardrail=response.guardrail,
            traffic=traffic,
        ))
        add_to_card_state(session, key, txn.trans_date_trans_time, txn.amt, window)
