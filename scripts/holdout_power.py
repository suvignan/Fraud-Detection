"""How long must the challenger's holdout be? Power before policy (written BEFORE any challenger exists).

The champion's scores on the newest matured weeks (as_of - label delay) give, for 4 / 8 / 12 weeks:
  - the champion's own PR-AUC 95% interval
  - the unpaired difference interval (two independent intervals: what we'd get without pairing)
  - the paired difference interval against a stand-in challenger (the champion with half its trees: a real,
    different, correlated model; a retrained challenger is correlated in the same way)

    "ml environment/Scripts/python.exe" scripts/holdout_power.py --as-of 2021-02-15
"""
import argparse

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from xgboost import XGBClassifier

from fraud.features.build_features import make_model_input
from fraud.utils.common import load_json, read_yaml

LABEL_DELAY_DAYS = 60          # read from the drift spec in the challenger pipeline; here only for the power sum


def paired_diff(y, s_champ, s_chall, n=1000, seed=42):
    """Bootstrap the SAME rows for both models: the luck of which frauds landed in the holdout cancels."""
    rng = np.random.default_rng(seed)
    diffs = []
    singles = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].sum() == 0:
            continue
        champ = average_precision_score(y[i], s_champ[i])
        chall = average_precision_score(y[i], s_chall[i])
        diffs.append(chall - champ)
        singles.append(champ)
    return np.array(diffs), np.array(singles)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--as-of", default="2021-02-15")
    args = parser.parse_args()
    params = read_yaml("params.yaml")
    time_col = params["data"]["time_column"]
    target = params["data"]["target"]

    # 1. The newest rows whose labels have arrived by as_of
    matured_end = pd.Timestamp(args.as_of) - pd.Timedelta(days=LABEL_DELAY_DAYS)
    test = pd.read_parquet(params["data"]["test"])
    print("labels matured up to", matured_end.date())

    # 2. Champion scores, and the stand-in challenger = the same model with half its trees
    spec = load_json(params["artifacts"]["feature_spec"])
    model = XGBClassifier()
    model.load_model(params["artifacts"]["model"])
    trees = model.get_booster().num_boosted_rounds()

    print(f"{'weeks':>5} {'rows':>8} {'frauds':>6} {'PR-AUC':>7} {'single ±':>9} {'unpaired ±':>11} {'paired ±':>9}")
    for weeks in [4, 8, 12]:
        start = matured_end - pd.Timedelta(weeks=weeks)
        holdout = test[(test[time_col] >= start) & (test[time_col] < matured_end)]
        X = make_model_input(holdout, spec)
        y = holdout[target].to_numpy()
        s_champ = model.predict_proba(X)[:, 1]
        s_half = model.predict_proba(X, iteration_range=(0, trees // 2))[:, 1]

        diffs, singles = paired_diff(y, s_champ, s_half)
        single_half = (np.percentile(singles, 97.5) - np.percentile(singles, 2.5)) / 2
        unpaired_half = single_half * np.sqrt(2)          # two independent intervals combined
        paired_half = (np.percentile(diffs, 97.5) - np.percentile(diffs, 2.5)) / 2
        print(f"{weeks:>5} {len(y):>8,} {int(y.sum()):>6} {average_precision_score(y, s_champ):>7.4f} "
              f"{single_half:>9.4f} {unpaired_half:>11.4f} {paired_half:>9.4f}")


if __name__ == "__main__":
    main()
