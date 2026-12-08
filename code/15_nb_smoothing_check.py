"""
15_nb_smoothing_check.py  -  Module 5 fix: verifies, against scikit-learn's own fitted numbers, how
MultinomialNB is actually trained from feature counts and what its default Laplace smoothing does.
Written after grading feedback on Part 3 pointed out that the NaiveBayes tab never explained either
of those two things. Run 06_naive_bayes.py first (this script reuses its exact train split).

Writes:
  data/clean/nb_smoothing_check_log.json
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.naive_bayes import MultinomialNB

import config as C

FEATURES = ["lat_norm", "lon_norm", "log10_count"]
LOG: dict = {}


def main():
    df_tr = pd.read_csv(C.CLEAN / "nb_dt_train.csv")
    Xtr = df_tr[FEATURES].to_numpy()
    ytr = df_tr["season"].to_numpy()

    mnb = MultinomialNB()  # alpha=1.0, scikit-learn's default Laplace smoothing
    mnb.fit(Xtr, ytr)
    print(f"alpha (smoothing constant) = {mnb.alpha}")
    print(f"classes_: {mnb.classes_.tolist()}")

    class_count = dict(zip(mnb.classes_.tolist(), mnb.class_count_.tolist()))
    feature_count = {c: dict(zip(FEATURES, row.tolist()))
                      for c, row in zip(mnb.classes_.tolist(), mnb.feature_count_)}
    print("class_count_ (training rows per class):", class_count)
    print("feature_count_ (summed raw feature mass per class):")
    for c, row in feature_count.items():
        print(f"  {c}: " + ", ".join(f"{k}={v:.1f}" for k, v in row.items()))

    # by hand: P(feature_j | class c) = (feature_count_[c,j] + alpha) / (sum_j feature_count_[c,j] + alpha*n_features)
    n_features = len(FEATURES)
    alpha = mnb.alpha
    by_hand = np.zeros_like(mnb.feature_count_)
    for ci in range(len(mnb.classes_)):
        denom = mnb.feature_count_[ci].sum() + alpha * n_features
        by_hand[ci] = (mnb.feature_count_[ci] + alpha) / denom
    sklearn_prob = np.exp(mnb.feature_log_prob_)
    matches = bool(np.allclose(by_hand, sklearn_prob))
    print(f"by-hand P(feature|class) matches sklearn's feature_log_prob_ (exponentiated)? {matches}")

    zero_mass = bool((mnb.feature_count_ == 0).any())
    min_mass = float(mnb.feature_count_.min())
    print(f"any class/feature cell with zero summed mass on this project's real data? {zero_mass}")
    print(f"smallest class/feature total actually seen: {min_mass:.1f}")

    # tiny toy illustration (not project data): what a single zero count would do unsmoothed
    toy_counts = np.array([5.0, 0.0, 12.0])
    toy_unsmoothed = (toy_counts / toy_counts.sum()).round(4).tolist()
    toy_smoothed = ((toy_counts + 1.0) / (toy_counts.sum() + 1.0 * len(toy_counts))).round(4).tolist()
    print(f"toy unsmoothed probabilities {toy_unsmoothed} vs. Laplace-smoothed {toy_smoothed}")

    LOG["alpha"] = alpha
    LOG["class_count"] = class_count
    LOG["feature_count"] = feature_count
    LOG["by_hand_matches_sklearn_feature_log_prob"] = matches
    LOG["any_zero_mass_cell_on_real_data"] = zero_mass
    LOG["smallest_class_feature_total"] = min_mass
    LOG["toy_unsmoothed_probabilities"] = toy_unsmoothed
    LOG["toy_laplace_smoothed_probabilities"] = toy_smoothed
    with open(C.CLEAN / "nb_smoothing_check_log.json", "w") as f:
        json.dump(LOG, f, indent=2, default=str)
    print("done -> data/clean/nb_smoothing_check_log.json")


if __name__ == "__main__":
    main()
