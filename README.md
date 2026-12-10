# Credit Card Fraud Detection: from Notebook to Production API

An end-to-end fraud detection system for card transactions. It has three parts:

- **A reproducible training pipeline** built with DVC and MLflow
- **An XGBoost model** tuned for rare-event detection
- **A FastAPI service** that scores one transaction in real time, explains its decision, and sends inputs the model can't judge to human review. It reads card history from Neon Postgres.

**Live API:** https://fraud-detection-ozfn.onrender.com/docs (interactive test page) · health check: https://fraud-detection-ozfn.onrender.com/health

Deployed on Render's free tier in **US East (Ohio)**, the same region as the Neon database. The free tier sleeps after ~15 minutes without traffic, so the first request after a pause takes ~30–60 s. **Measured latency:** a `/predict` call takes ~390 ms from India, of which ~300 ms is the network round trip (a `/health` call, which doesn't touch the database, takes ~300 ms). That leaves **~90 ms of server-side work** per prediction: the card-history lookup, the model, the reason codes and the prediction log write.

---

## Contents

1. [The problem](#the-problem)
2. [Results](#results)
3. [How a transaction is scored](#how-a-transaction-is-scored)
4. [Architecture](#architecture)
5. [Key decisions](#key-decisions)
6. [Known limitations](#known-limitations)
7. [Tech stack](#tech-stack)
8. [Run it](#run-it)
9. [Project structure](#project-structure)
10. [Replay of the 2020 test period](#replay-of-the-2020-test-period)
11. [What's next](#whats-next)

---

## The problem

A bank has milliseconds to decide whether a card transaction is fraud. Fraud is rare, about **0.5%** of transactions, so a model that always answers "not fraud" is 99.5% accurate and completely useless.

What actually matters:

- **Catch fraud** without flooding the analyst team with false alarms.
- **Explain every decision**, so analysts can act on alerts and customers can be told why a payment was stopped.
- **Admit uncertainty:** inputs the model never learned from go to a person, not to an automatic block.

**Data:** about 1.85 million simulated card transactions from roughly 1,000 cardholders, January 2019 to December 2020 ([Sparkov dataset on Kaggle](https://www.kaggle.com/datasets/kartik2112/fraud-detection)).

| Set | Period | Rows | Fraud rate |
|---|---|---|---|
| Train | 1 Jan 2019 – 20 Mar 2020 | 1,070,966 | 0.584% |
| Validation | 21 Mar 2020 – 21 Jun 2020 | 225,709 | 0.556% |
| Test | 21 Jun 2020 – 31 Dec 2020 | 555,719 | 0.386% |

---

## Results

| Model | Validation PR-AUC | Test PR-AUC |
|---|---|---|
| Random guess | 0.006 | 0.004 |
| Logistic regression (baseline) | 0.221 | n/a |
| **XGBoost (champion, 86 trees)** | **0.940** | **0.906** |

At the chosen cutoff of **0.90**:

| | Validation (3 months) | Test (6.3 months, opened once) |
|---|---|---|
| Recall (share of frauds caught) | 90.4% | 87.6% |
| Precision (share of alerts that are real fraud) | 78.4% | 72.9% |
| Alerts per month | 479 | 406 |
| Guardrail reviews per month | 0.3 | 0.0 |

**Why PR-AUC and not accuracy.** With 0.5% fraud, accuracy rewards doing nothing. PR-AUC measures how well the model ranks frauds above normal transactions, which is what decides how many frauds an analyst actually sees. A random model scores about the fraud rate, so 0.940 is roughly 170× better than chance on validation.

**Why test is lower than validation.** Two separate effects:

- **Precision fell because fraud became rarer** (0.556% → 0.386%). The false alarm rate actually stayed about the same (0.139% → 0.126%), but with fewer frauds in the mix, a larger share of alerts were false. This is *prior shift*. ROC-AUC, which ignores how common fraud is, held at 0.999 → 0.998.
- **Recall dropped slightly** (90.4% → 87.6%). This is a small real change in fraud patterns over time, possibly linked to the holiday season in the test period.

**Business view.** On validation, the total cost of fraud handling ($10 per alert, plus the full amount of every missed fraud) is about **95% lower** than with no model.

---

## How a transaction is scored

**Request** (`POST /predict`):

| Field | Type | Rule |
|---|---|---|
| `cc_num` | string | Card number; hashed immediately, never stored raw |
| `trans_date_trans_time` | datetime | Time of the purchase |
| `amt` | float | Must be greater than 0 |
| `category` | string | Must be one of the 14 known merchant categories |
| `dob` | date | Cardholder date of birth, used to compute age |

Invalid input is rejected with HTTP 422 before it reaches the model.

**Example response** for a known fraud in the test set ($1,077.69 in `shopping_net` at 22:38; first two reason codes shown):

```json
{
  "fraud_score": 0.9995,
  "decision": "flag",
  "threshold": 0.9,
  "model_version": "72b46678548f",
  "reason_codes": [
    "Amount $1,077.69 is 19.2x this card's usual spend",
    "Purchase at 22:00 (high-risk night window)"
  ]
}
```

**Three possible decisions:**

| Decision | When |
|---|---|
| `flag` | The model's score is at or above 0.90 |
| `review` | The score is below 0.90, but a guardrail rule fired: the input is outside what the model learned from |
| `approve` | Neither of the above |

---

## Architecture

The system has two halves that never run at the same time: an **offline** half that turns raw CSVs into three small model files, and an **online** half that loads those files once and scores transactions in real time. They are joined by **one shared feature module**, so the API computes features exactly the way training did.

### 1. System overview

```mermaid
flowchart TB
    CLIENT(["🏦 Client<br/>bank / card network"])

    subgraph OFFLINE["🧪 OFFLINE · Training  (dvc repro)"]
        direction LR
        RAW[("Raw CSVs<br/>1.85 M transactions")]
        PIPE["DVC pipeline<br/>6 stages"]
        MLF["📈 MLflow on DagsHub<br/>params · metrics · runs"]
        ARTS[["📦 model.json<br/>feature_spec.json<br/>guardrails.json"]]
        RAW --> PIPE --> ARTS
        PIPE -. "logs every run" .-> MLF
    end

    SHARED{{"🔁 Shared code<br/>build_features.py<br/>guardrails.py"}}

    subgraph SHIP["🚢 SHIP"]
        direction LR
        GIT["GitHub repo"]
        CI["⚙️ GitHub Actions<br/>ruff + pytest"]
        GIT -- "every push" --> CI
    end

    subgraph ONLINE["☁️ ONLINE · Render · US East"]
        direction LR
        IMG["🐳 Docker image<br/>non-root · model baked in"]
        API["⚡ FastAPI<br/>/predict · /health"]
        IMG --> API
    end

    subgraph NEON["🐘 Neon Postgres · US East"]
        direction TB
        CS[("card_stats")]
        RT[("recent_transactions")]
        PL[("prediction_log")]
    end

    ARTS -- "committed" --> GIT
    GIT -- "auto-build Dockerfile" --> IMG
    SHARED -. "same recipes" .-> PIPE
    SHARED -. "same recipes" .-> API

    CLIENT -- "POST /predict" --> API
    API -- "score · decision · reasons" --> CLIENT
    API <-->|card history| CS
    API <-->|last 24 h| RT
    API -- "audit log" --> PL

    classDef client fill:#F1F5F9,stroke:#475569,stroke-width:2px,color:#0F172A
    classDef data fill:#E0F2FE,stroke:#0284C7,stroke-width:2px,color:#0C4A6E
    classDef step fill:#EDE9FE,stroke:#7C3AED,stroke-width:2px,color:#2E1065
    classDef artifact fill:#FEF3C7,stroke:#D97706,stroke-width:2px,color:#78350F
    classDef serve fill:#DCFCE7,stroke:#16A34A,stroke-width:2px,color:#14532D
    classDef db fill:#E0E7FF,stroke:#4F46E5,stroke-width:2px,color:#1E1B4B
    classDef shared fill:#FCE7F3,stroke:#DB2777,stroke-width:3px,color:#831843

    class CLIENT client
    class RAW data
    class PIPE,MLF,GIT,CI step
    class ARTS artifact
    class IMG,API serve
    class CS,RT,PL db
    class SHARED shared
```

### 2. Training pipeline (DVC stages)

DVC re-runs a stage only when one of its inputs (data, code or a `params.yaml` value) changes. Every stage reads its settings from `params.yaml`, so no decision is hard-coded.

```mermaid
flowchart LR
    RAW[("fraudTrain.csv<br/>fraudTest.csv")]
    SCHEMA[/"config/schema.yaml<br/>data contract"/]

    ING["① ingest<br/>CSV → Parquet"]
    VAL["② validate<br/>columns · types · ranges"]
    FEAT["③ features<br/>9 model inputs<br/>past-only card history"]
    SPLIT["④ split<br/>by TIME<br/>cut 2020-03-21"]
    TRAIN["⑤ train<br/>XGBoost · 86 trees"]
    EVAL["⑥ evaluate<br/>val + test"]

    VREP>"validation_report.json"]
    SPEC[["feature_spec.json"]]
    SETS[("train · val · test<br/>.parquet")]
    MODEL[["model.json"]]
    GUARD[["guardrails.json"]]
    METRICS>"metrics.json"]

    GATE{"val PR-AUC<br/>≥ 0.90 ?"}
    PASS(["✅ model accepted"])
    FAIL(["❌ run fails<br/>model not shipped"])

    RAW --> ING --> VAL
    SCHEMA --> VAL
    VAL --> VREP --> FEAT
    ING -- "parquet" --> FEAT
    FEAT --> SPEC
    FEAT --> SPLIT --> SETS --> TRAIN
    SPEC --> TRAIN
    TRAIN --> MODEL
    TRAIN --> GUARD
    MODEL --> EVAL
    GUARD --> EVAL
    SETS --> EVAL
    EVAL --> METRICS
    EVAL --> GATE
    GATE -- "yes" --> PASS
    GATE -- "no" --> FAIL

    classDef data fill:#E0F2FE,stroke:#0284C7,stroke-width:2px,color:#0C4A6E
    classDef step fill:#EDE9FE,stroke:#7C3AED,stroke-width:2px,color:#2E1065
    classDef artifact fill:#FEF3C7,stroke:#D97706,stroke-width:2px,color:#78350F
    classDef report fill:#F1F5F9,stroke:#64748B,stroke-width:1.5px,color:#0F172A
    classDef gate fill:#FFF7ED,stroke:#EA580C,stroke-width:3px,color:#7C2D12
    classDef ok fill:#DCFCE7,stroke:#16A34A,stroke-width:2px,color:#14532D
    classDef bad fill:#FEE2E2,stroke:#DC2626,stroke-width:2px,color:#7F1D1D

    class RAW,SETS data
    class SCHEMA,VREP,METRICS report
    class ING,VAL,FEAT,SPLIT,TRAIN,EVAL step
    class SPEC,MODEL,GUARD artifact
    class GATE gate
    class PASS ok
    class FAIL bad
```

### 3. Life of one `/predict` request

The model, feature spec and guardrail limits are loaded **once at startup**, not per request. Each request then makes exactly two trips to Neon: one read and one write.

```mermaid
sequenceDiagram
    autonumber
    actor C as 🏦 Client
    participant A as ⚡ FastAPI
    participant F as 🔁 Shared features
    participant M as 🌲 XGBoost + SHAP
    participant N as 🐘 Neon

    C->>A: POST /predict  cc_num · time · amt · category · dob
    A->>A: Pydantic schema check

    alt input is invalid
        A-->>C: 422 Unprocessable Entity  (model never runs)
    else input is valid
        rect rgba(2, 132, 199, 0.10)
            Note over A,N: READ: what did this card do BEFORE now?
            A->>A: card_key = HMAC-SHA256(cc_num)
            A->>N: 1 query: card_stats LEFT JOIN recent_transactions
            N-->>A: txn_count · amt_total · last_txn_time · last-24 h times
        end

        rect rgba(124, 58, 237, 0.10)
            Note over A,M: SCORE: same recipes as training, no skew
            A->>F: card totals + this transaction
            F-->>A: 9 features in feature_spec order
            A->>M: predict_proba(X)
            M-->>A: fraud_score
            A->>A: check_guardrails + decide: flag / review / approve
            A->>M: SHAP values for this row
            M-->>A: top reason codes
        end

        rect rgba(22, 163, 74, 0.10)
            Note over A,N: WRITE: one DB transaction, all or nothing
            A->>N: INSERT prediction_log
            A->>N: UPSERT card_stats  (count + 1, total + amt)
            A->>N: INSERT recent txn, DELETE rows older than 24 h
        end

        A-->>C: 200 OK  fraud_score · decision · threshold · model_version · reason_codes
    end
```

### 4. Decision logic

The model speaks first. A guardrail can only turn an `approve` into a `review`; it never overrides a confident `flag`.

```mermaid
flowchart TD
    S(["fraud_score from XGBoost"]) --> Q1{"score ≥ 0.90 ?"}
    Q1 -- "yes" --> FLAG["🚩 flag<br/>send to fraud analyst"]
    Q1 -- "no" --> Q2{"Did a guardrail fire?<br/>• amount above training max<br/>• new card and amount above $547"}
    Q2 -- "yes" --> REV["🧑‍💼 review<br/>model can't judge this input"]
    Q2 -- "no" --> APP["✅ approve"]

    classDef start fill:#F1F5F9,stroke:#475569,stroke-width:2px,color:#0F172A
    classDef q fill:#FFF7ED,stroke:#EA580C,stroke-width:2px,color:#7C2D12
    classDef flag fill:#FEE2E2,stroke:#DC2626,stroke-width:3px,color:#7F1D1D
    classDef review fill:#FEF3C7,stroke:#D97706,stroke-width:3px,color:#78350F
    classDef approve fill:#DCFCE7,stroke:#16A34A,stroke-width:3px,color:#14532D

    class S start
    class Q1,Q2 q
    class FLAG flag
    class REV review
    class APP approve
```

### 5. Data model in Neon

Instead of storing every past transaction (411 MB), the API keeps **one row of running totals per card** plus only the **last 24 hours** of purchases (8.9 MB). Raw card numbers never reach the database: every table is keyed by an HMAC of the card number. The links below are logical (shared `card_key`), not enforced foreign keys.

```mermaid
erDiagram
    card_stats ||--o{ recent_transactions : "purchases in last 24 h"
    card_stats ||--o{ prediction_log : "every scored request"

    card_stats {
        string card_key PK "HMAC-SHA256 of card number"
        int txn_count "purchases so far"
        float amt_total "sum of amounts so far"
        datetime last_txn_time "for secs_since_last"
    }
    recent_transactions {
        int id PK
        string card_key "indexed with txn_time"
        datetime txn_time "older than 24 h is deleted"
        float amt "CHECK amt > 0"
    }
    prediction_log {
        int id PK
        datetime created_at "server time"
        string model_version "hash of model.json"
        string card_key
        datetime txn_time
        float amt
        string category
        jsonb features "the exact 9 model inputs"
        float score
        string decision "approve, review or flag"
        string guardrail "rule that fired, if any"
        smallint true_label "filled later, for drift and recall"
    }
```

---

## Key decisions

| Decision | Why |
|---|---|
| **Time-based split**; test opened only once | The model always predicts the future. A random split would let it learn from the future and inflate every score. |
| **Card-history features computed from the past only** (time since last purchase, average spend before, amount vs that average, purchases in the last 24 h) | The strongest fraud signal is "unusual for *this* card". Using only earlier transactions avoids leakage. |
| **Identifier columns dropped** (names, street, city, zip, job, coordinates) | They identify the person, so a tree can memorise which people had fraud. Because most test cardholders also appear in train, the test set could not catch this. |
| **XGBoost over LightGBM** | Tied on PR-AUC (0.940 vs 0.941). XGBoost needed 86 trees instead of 471, scored about 9× faster, and was stable at default settings, which matters for automatic retraining. |
| **Cutoff 0.90, chosen from analyst capacity**, not 0.5 | Class weighting pushes scores upwards, so 0.5 has no special meaning. 0.90 is the lowest cutoff that fits about 500 alerts a month. The cheapest cutoff (0.59) would need more analysts: a business decision. |
| **Feature recipes shared between training and the API**, guarded by a parity test | A test proves the API produces exactly the same features as the pipeline, so there is no training-serving skew. |
| **Running totals in Neon** instead of full card history | One row per card plus the last 24 hours. Storage fell from 411 MB to 8.9 MB and each request needs a single query. A parity test on 2,000 test transactions proves the features are identical. |
| **HMAC-SHA256 card keys** | Raw card numbers never reach the database. Plain SHA-256 could be reversed by hashing every possible card number; HMAC needs a secret key. |
| **A third decision: `review`** | When the input is outside the training data, the model doesn't know. A person checks it, instead of the bank blocking a real customer. |
| **Model saved in XGBoost's own JSON format** and baked into the Docker image | Safer and more version-stable than pickle. The image identifies exactly which model is running. |

---

## Known limitations

1. **Synthetic data.** Patterns are cleaner than in real life: fraud never exceeds $1,376, and the night-time pattern switches sharply at 04:00. Real-world performance would likely be lower, and card-history features would likely matter more.
2. **Scores freeze above about $1,200.** Trees can't extrapolate. The largest training fraud was $1,372 and every purchase above $5,000 was legitimate, so $2,000 and $90,000 receive the same score.
   *Mitigation:* amounts above the training maximum go to `review`.
3. **Brand-new cards are under-flagged.** In training, a card's "first purchase" is only its first row when the dataset starts, not a genuinely new card. With no history, the strongest signals are missing.
   *Mitigation:* new cards spending more than the training 99th percentile ($547) go to `review`.
4. **Fairness gaps.** On validation, women and customers aged 25–45 get more false alarms and lower recall, even though gender is not a model input. Other features act as proxies. Groups are small at the card level, so this needs further investigation. Documented in the [model card](docs/model_card.md); not yet fixed.
5. **Same-second transactions.** Two purchases on one card within the same second (0.005% of rows) are handled exactly by the live Neon store, but not by the offline file store used in development.
6. **No request idempotency.** A retried request is counted twice in the card's history. Production would need a unique transaction ID.

---

## Tech stack

| Area | Tools |
|---|---|
| Data and modelling | Python 3.13, pandas, XGBoost, SHAP |
| Pipeline and tracking | DVC, MLflow, DagsHub (remote storage and tracking server) |
| Serving | FastAPI, Pydantic, SQLAlchemy |
| Database | Neon Postgres |
| Quality | pytest, ruff, GitHub Actions |
| Deployment | Docker (non-root, 682 MB image), Render |

---

## Run it

```bash
# 1. Environment
python -m venv venv
venv\Scripts\activate                 # Windows
# source venv/bin/activate            # Linux / macOS
pip install -r requirements.txt
pip install -e .

# 2. Data and model (needs DagsHub access)
dvc pull

# 3. Training pipeline
dvc repro                                        # only changed stages re-run
python -m fraud.pipeline.training_pipeline       # or run every step at once, logged to MLflow

# 4. Tests
pytest                                           # 22 tests; some skip without pipeline outputs

# 5. API, locally
uvicorn fraud.api.main:app --reload              # http://127.0.0.1:8000/docs  (HISTORY_BACKEND=file)

# 6. API, in Docker
docker build -t fraud-api .
docker run --env-file .env -e HISTORY_BACKEND=neon -p 8000:8000 fraud-api
```

Secrets live only in `.env` (see `.env.example` for the variable names). They never enter git or the Docker image.

---

## Project structure

```
src/fraud/components/     one class per pipeline step: ingestion, validation, features, split, trainer, evaluation
src/fraud/features/       build_features.py: feature recipes shared by training and the API
src/fraud/guardrails.py   rules for inputs the model can't judge (used by evaluation and the API)
src/fraud/pipeline/       training_pipeline.py: all steps in order, with MLflow logging
src/fraud/api/            FastAPI app, schemas, history stores (file / Neon), HMAC card keys, reason codes, DB models
notebooks/                01 data inventory → 02 features → 03 split + baseline → 04 XGBoost → 05 explainability + fairness
tests/                    feature rules, running-totals parity, API parity, validation, guardrails, card keys
config/schema.yaml        the data contract: expected columns, types and value rules
params.yaml               every decision in one place: paths, cut date, features, model settings, cutoff
dvc.yaml / dvc.lock       the pipeline recipe and the exact hashes of the last run
docs/                     findings log, learning notes, model card
```

---

## Replay of the 2020 test period

*(TODO: fill in after the replay. Include how many transactions were sent through the deployed API, the counts of each decision, and the server-side time of the database lookup.)*

---

## What's next

- **Drift monitoring.** Every prediction is logged to `prediction_log`. A separate monitoring service will compare live inputs and scores with the training data, and track recall once fraud labels arrive (in real banks, weeks later via chargebacks).
- **Fairness experiment.** Retrain without `age` and measure whether the gap closes, and what it costs in PR-AUC.
- **A stronger velocity feature.** Compare the 24-hour purchase count with each card's usual daily count, the same idea that made the amount ratio strong.

---

*Dataset: Sparkov simulated transactions (Kaggle, kartik2112)