"""Promote an approved challenger, or roll back: one alias move each (design A), recorded and emailed.

  promote   champion -> alias `previous`; the decision's challenger -> alias `champion`; decision row = promoted
  rollback  alias `previous` -> `champion` again; a new decision row = rolled_back

The model's drift profiles live in ITS registry run, so they move with the alias: the drift job picks the profiles
of whatever hash the service reports. Then the service restarts to load the new alias:
RENDER_DEPLOY_HOOK (the public service) or --restart-container NAME (a local drill container).

    python scripts/promotion.py promote --name fraud-drill --decision-id 2 --approved-by suvignan --send
    python scripts/promotion.py rollback --name fraud-drill --by suvignan --send
"""
import argparse
import os
import subprocess
import sys
from datetime import datetime, timezone

import httpx
import mlflow
from dotenv import load_dotenv
from drift.components.notify import ResendNotifier
from drift.db import ModelDecision, get_engine
from sqlalchemy.orm import Session

from fraud.challenger import ROOT


def restart(container):
    hook = os.environ.get("RENDER_DEPLOY_HOOK")
    if container:
        subprocess.run(["docker", "restart", container], check=True)
        return f"container {container} restarted"
    if hook:
        httpx.post(hook, timeout=30).raise_for_status()
        return "Render redeploy started"
    return "no restart configured: restart the service to load the new alias"


def promote(client, session, args):
    row = session.get(ModelDecision, args.decision_id)
    if row is None or row.decision != "awaiting_approval" or row.model_name != args.name:
        raise SystemExit(f"decision {args.decision_id} is not awaiting approval for {args.name}")
    current = client.get_model_version_by_alias(args.name, "champion").version
    if current != row.champion_version:
        raise SystemExit(f"the champion changed since the comparison (v{row.champion_version} -> v{current})")
    client.set_registered_model_alias(args.name, "previous", current)          # the one-step way back
    client.set_registered_model_alias(args.name, "champion", row.challenger_version)
    row.decision, row.approved_by, row.approved_at = "promoted", args.approved_by, datetime.now(timezone.utc)
    session.commit()
    return row, f"{args.name}: v{row.challenger_version} promoted (was v{current}), approved by {args.approved_by}"


def rollback(client, session, args):
    bad = client.get_model_version_by_alias(args.name, "champion").version
    try:
        back = client.get_model_version_by_alias(args.name, "previous").version
    except mlflow.exceptions.MlflowException:
        raise SystemExit(f"{args.name} has no `previous` alias: nothing to roll back to") from None
    client.set_registered_model_alias(args.name, "champion", back)
    client.delete_registered_model_alias(args.name, "previous")                # no double rollback by accident
    row = ModelDecision(service="fraud", model_name=args.name, as_of=datetime.now(timezone.utc),
                        champion_version=back, challenger_version=bad, decision="rolled_back",
                        reason=f"rollback: v{bad} replaced by v{back}", approved_by=args.by,
                        approved_at=datetime.now(timezone.utc))
    session.add(row)
    session.commit()
    return row, f"{args.name}: rolled back to v{back} (v{bad} removed), by {args.by}"


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="action", required=True)
    p_promote = sub.add_parser("promote")
    p_promote.add_argument("--decision-id", type=int, required=True)
    p_promote.add_argument("--approved-by", required=True)
    p_back = sub.add_parser("rollback")
    p_back.add_argument("--by", required=True)
    for p in (p_promote, p_back):
        p.add_argument("--name", default="fraud")
        p.add_argument("--restart-container", default=None)
        p.add_argument("--send", action="store_true")
    args = parser.parse_args()
    load_dotenv()
    load_dotenv(ROOT.parent / "Model Drift/.env")          # local runs: DRIFT_JOB_URL (in Actions: a secret)

    client = mlflow.MlflowClient()
    with Session(get_engine("DRIFT_JOB_URL")) as session:
        row, summary = (promote if args.action == "promote" else rollback)(client, session, args)
        decision_id = row.decision_id
    restarted = restart(args.restart_container)

    api_key = os.environ.get("RESEND_API_KEY") or os.environ.get("RESEND_API")
    notifier = ResendNotifier(api_key, os.environ.get("ALERT_FROM"), os.environ.get("ALERT_TO"), dry_run=not args.send)
    text = f"{summary}\n{restarted}\nDecision #{decision_id}"
    email_id = notifier.send(summary, f"<p>{'</p><p>'.join(text.splitlines())}</p>", text,
                             key=f"model-{args.action}-{decision_id}")
    print(summary, "|", restarted, "| email:", email_id or "dry run")


if __name__ == "__main__":
    main()
