"""Champion vs challenger, judged by the gate in params.yaml (committed before any challenger existed).

Order: canary -> same features -> thresholds at capacity -> the same holdout rows -> paired bootstrap ->
recall at capacity + per category -> decision. The canary and the feature check stop the run (any comparison after
them would be meaningless); the metric rules are all computed and the FIRST one that fails is the reason.
Writes a JSON report, a drift.model_decisions row (rejected / awaiting_approval / error) and an email.

    "ml environment/Scripts/python.exe" scripts/compare_challenger.py --as-of 2021-02-15
    "ml environment/Scripts/python.exe" scripts/compare_challenger.py --as-of 2021-02-15 --name fraud-drill --send
"""
import argparse
import json
import os
import sys

import mlflow
from dotenv import load_dotenv
from drift.components.notify import ResendNotifier
from drift.db import ModelDecision, get_engine
from sklearn.metrics import average_precision_score
from sqlalchemy.orm import Session

from fraud.challenger import (
    ROOT,
    TARGET,
    between,
    capacity_threshold,
    gate_commit,
    holdout_slice,
    label_delay_days,
    load_history,
    load_version,
    paired_diff,
    params,
    recall_at,
    slice_dates,
)
from fraud.features.build_features import make_model_input

REPORTS = ROOT / "reports/challenger"


def scores(entry, df):
    return entry["model"].predict_proba(make_model_input(df, entry["spec"]))[:, 1]


def judge(champ, chall, history, dates, gate):
    """The gate's checks in order. Returns (decision, reason, metrics, results)."""
    results = []

    def check(rule, ok, **values):
        results.append({"rule": rule, "pass": bool(ok), **values})
        return ok

    # 1. Canary: the champion must reproduce its recorded val PR-AUC, or the environment changed
    champ_val = between(history, champ["tags"]["val_start"], champ["tags"]["val_end"])
    champ_val_scores = scores(champ, champ_val)
    reproduced = average_precision_score(champ_val[TARGET], champ_val_scores)
    recorded = mlflow.MlflowClient().get_run(champ["run_id"]).data.metrics["val_pr_auc_exact"]
    if not check("canary", abs(reproduced - recorded) <= gate["canary_tolerance"],
                 recorded=recorded, reproduced=float(reproduced)):
        return "error", "canary: champion val PR-AUC not reproduced (environment changed)", {}, results

    # 2. Same features: otherwise the two models aren't answering the same question
    if not check("same_features", champ["spec"] == chall["spec"]):
        return "error", "same_features: feature_spec.json differs", {}, results

    # 3. Thresholds: each model's own val slice, the same analyst workload
    chall_val = between(history, chall["tags"]["val_start"], chall["tags"]["val_end"])
    t_champ = capacity_threshold(champ_val_scores, gate["capacity_alert_rate"])
    t_chall = capacity_threshold(scores(chall, chall_val), gate["capacity_alert_rate"])

    # 4. The SAME holdout rows for both
    holdout = holdout_slice(history, dates)
    y = holdout[TARGET].to_numpy()
    s_champ, s_chall = scores(champ, holdout), scores(chall, holdout)

    # 5. Paired bootstrap of the PR-AUC difference
    point, lo, hi = paired_diff(y, s_champ, s_chall, n=gate["bootstrap_n"])
    pr_champ, pr_chall = average_precision_score(y, s_champ), average_precision_score(y, s_chall)

    # 6. Recall at capacity, overall and per category with enough frauds
    r_champ, r_chall = recall_at(y, s_champ, t_champ), recall_at(y, s_chall, t_chall)
    segments = []
    for category in sorted(holdout["category"].astype(str).unique()):
        in_cat = (holdout["category"].astype(str) == category).to_numpy()
        frauds = int(y[in_cat].sum())
        if frauds < gate["segment_min_frauds"]:
            continue
        rc, rn = recall_at(y[in_cat], s_champ[in_cat], t_champ), recall_at(y[in_cat], s_chall[in_cat], t_chall)
        segments.append({"category": category, "frauds": frauds, "champion": rc, "challenger": rn, "drop": rc - rn})
    worst = max(segments, key=lambda s: s["drop"]) if segments else {"category": None, "drop": 0.0}

    metrics = {"holdout_rows": len(y), "holdout_frauds": int(y.sum()),
               "holdout_start": str(dates["holdout_start"]), "holdout_end": str(dates["matured_end"]),
               "pr_auc": {"champion": pr_champ, "challenger": pr_chall, "diff": point, "ci": [lo, hi]},
               "threshold_at_capacity": {"champion": t_champ, "challenger": t_chall},
               "holdout_alert_rate": {"champion": float((s_champ >= t_champ).mean()),
                                      "challenger": float((s_chall >= t_chall).mean())},
               "recall_at_capacity": {"champion": r_champ, "challenger": r_chall},
               "segments": segments}

    # 7. The metric rules, in the gate's order; the first failure is the reason
    check("min_pr_auc_gain", point >= gate["min_pr_auc_gain"], value=point, limit=gate["min_pr_auc_gain"])
    check("max_pr_auc_loss_ci", lo >= -gate["max_pr_auc_loss_ci"], value=lo, limit=-gate["max_pr_auc_loss_ci"])
    check("max_recall_drop_at_capacity", r_champ - r_chall <= gate["max_recall_drop_at_capacity"],
          value=r_champ - r_chall, limit=gate["max_recall_drop_at_capacity"])
    check("max_segment_recall_drop", worst["drop"] <= gate["max_segment_recall_drop"],
          value=worst["drop"], limit=gate["max_segment_recall_drop"], segment=worst["category"])
    failed = [r for r in results if not r["pass"]]
    if failed:
        first = failed[0]
        return "rejected", f"{first['rule']}: {first['value']:+.4f} vs limit {first['limit']:+.4f}", metrics, results
    return "awaiting_approval", None, metrics, results


def email(decision, name, chall_version, metrics, reason, decision_id):
    run_url = None
    if os.environ.get("GITHUB_RUN_ID"):
        env = os.environ
        run_url = f"{env['GITHUB_SERVER_URL']}/{env['GITHUB_REPOSITORY']}/actions/runs/{env['GITHUB_RUN_ID']}"
    pr = metrics.get("pr_auc", {})
    numbers = (f"PR-AUC {pr['diff']:+.4f}, CI [{pr['ci'][0]:+.4f}, {pr['ci'][1]:+.4f}]" if pr else "no metrics")
    if decision == "awaiting_approval":
        subject = f"Fraud challenger v{chall_version} passed the gate ({numbers}): approve?"
        line = f"Approve or reject: {run_url}" if run_url else "Approve in the challenger workflow run."
    else:
        subject = f"Fraud challenger v{chall_version} {decision}: {reason}"
        line = "Nothing changes: the champion keeps serving."
    text = f"{subject}\nRegistered model: {name}\n{numbers}\n{line}\nDecision #{decision_id}"
    return subject, f"<p>{'</p><p>'.join(text.splitlines())}</p>", text


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--as-of", required=True)
    parser.add_argument("--name", default="fraud")
    parser.add_argument("--trigger-report-id", type=int, default=None)
    parser.add_argument("--send", action="store_true", help="send the email (default: dry run, logged only)")
    args = parser.parse_args()
    load_dotenv()
    load_dotenv(ROOT.parent / "Model Drift/.env")       # local runs: DRIFT_JOB_URL (in Actions: a secret)

    p = params()
    gate = p["challenger_gate"]
    client = mlflow.MlflowClient()
    champ = load_version(client, args.name, "champion")
    chall = load_version(client, args.name, "challenger")
    commit_of_gate = gate_commit()
    delay = label_delay_days()
    dates = slice_dates(args.as_of, gate, delay)
    history = load_history(p, args.as_of, delay, chall["tags"].get("scenario", "none"))

    try:
        decision, reason, metrics, results = judge(champ, chall, history, dates, gate)
    except Exception as e:                                # recorded, never silent
        decision, reason, metrics, results = "error", f"{type(e).__name__}: {e}", {}, []

    # The decision record (the dashboard's model history)
    engine = get_engine("DRIFT_JOB_URL")
    with Session(engine) as session:
        row = ModelDecision(service="fraud", model_name=args.name, as_of=args.as_of,
                            trigger_report_id=args.trigger_report_id, champion_version=champ["version"],
                            challenger_version=chall["version"], gate_commit=commit_of_gate,
                            metrics=json.loads(json.dumps(metrics)), gate_results=results,
                            decision=decision, reason=reason)
        session.add(row)
        session.commit()
        decision_id = row.decision_id

    report = {"decision_id": decision_id, "decision": "pass" if decision == "awaiting_approval" else decision,
              "reason": reason, "model_name": args.name, "champion_version": champ["version"],
              "challenger_version": chall["version"], "as_of": args.as_of, "gate_commit": commit_of_gate,
              "gate": gate, "metrics": metrics, "gate_results": results}
    REPORTS.mkdir(parents=True, exist_ok=True)
    path = REPORTS / f"{args.name}-v{chall['version']}-{args.as_of}.json"
    path.write_text(json.dumps(report, indent=1), encoding="utf-8")
    mlflow.MlflowClient().log_artifact(chall["run_id"], str(path), "gate")

    api_key = os.environ.get("RESEND_API_KEY") or os.environ.get("RESEND_API")
    notifier = ResendNotifier(api_key, os.environ.get("ALERT_FROM"), os.environ.get("ALERT_TO"), dry_run=not args.send)
    subject, html, text = email(decision, args.name, chall["version"], metrics, reason, decision_id)
    email_id = notifier.send(subject, html, text, key=f"model-decision-{decision_id}")

    print(json.dumps({k: report[k] for k in ["decision_id", "decision", "reason", "champion_version",
                                             "challenger_version"]}, indent=1))
    if metrics:
        pr, rc = metrics["pr_auc"], metrics["recall_at_capacity"]
        print(f"holdout {metrics['holdout_rows']:,} rows, {metrics['holdout_frauds']} frauds | PR-AUC champion "
              f"{pr['champion']:.4f} challenger {pr['challenger']:.4f} diff {pr['diff']:+.4f} "
              f"CI [{pr['ci'][0]:+.4f}, {pr['ci'][1]:+.4f}] | recall@capacity {rc['champion']:.3f} -> "
              f"{rc['challenger']:.3f}")
        for s in metrics["segments"]:
            print(f"  {s['category']:15s} {s['frauds']:4d} frauds  recall {s['champion']:.3f} -> {s['challenger']:.3f}")
    print("email:", email_id or "dry run", "| report:", path.relative_to(ROOT))
    if os.environ.get("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a") as f:
            f.write(f"decision={decision}\ndecision_id={decision_id}\nversion={chall['version']}\n")
    if decision == "error":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
