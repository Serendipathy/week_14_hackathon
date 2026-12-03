"""Shared check harness: data, kept readings, fixed folds, cross-validated macro F1, submission format check.

Same folds as model/02_baseline.ipynb section 1 (StratifiedKFold, 5 splits, shuffle, seed 42), so every
experiment is scored on the same rows.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold

SEED = 42
N_FOLDS = 5
DROPPED = ["shift_reliability_index", "motion_elegance_score"]


def load(data_dir=Path("..")):
    """Return (train, test) DataFrames from the repo root."""
    return pd.read_csv(data_dir / "train.csv"), pd.read_csv(data_dir / "test.csv")


def kept_readings(train):
    """The 16 readings minus the two dropped ones, in file order."""
    return [c for c in train.columns if c not in ("row_id", "target", *DROPPED)]


def make_folds(y, seed=SEED):
    """Fold number (0-4) for every row: one fixed stratified split."""
    fold = np.empty(len(y), dtype=int)
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
    for k, (_, va) in enumerate(skf.split(np.zeros(len(y)), y)):
        fold[va] = k
    return fold


def run_check(make_model, X, y, fold):
    """Fit on 4 folds, predict the 5th, for each fold. Returns per-fold macro F1 and out-of-fold predictions."""
    oof = np.empty(len(y), dtype=int)
    scores = []
    for k in range(N_FOLDS):
        tr, va = fold != k, fold == k
        model = make_model().fit(X[tr], y[tr])
        oof[va] = model.predict(X[va])
        scores.append(f1_score(y[va], oof[va], average="macro"))
    return np.array(scores), oof


def run_check_proba(make_model, X, y, fold):
    """Like run_check, and also returns the out-of-fold class probabilities (rows x classes, columns in
    sorted class order 1..7)."""
    classes = np.sort(np.unique(y))
    oof = np.empty(len(y), dtype=int)
    proba = np.empty((len(y), len(classes)))
    scores = []
    for k in range(N_FOLDS):
        tr, va = fold != k, fold == k
        model = make_model().fit(X[tr], y[tr])
        assert np.array_equal(model.classes_, classes)
        proba[va] = model.predict_proba(X[va])
        oof[va] = classes[proba[va].argmax(axis=1)]
        scores.append(f1_score(y[va], oof[va], average="macro"))
    return np.array(scores), oof, proba


def compare(scores, base_scores):
    """Mean difference to the baseline, folds won, and whether the change passes the acceptance rule
    (gain above one baseline fold-sd, or better in at least 4 of 5 folds)."""
    diff = scores - base_scores
    sd = base_scores.std(ddof=1)
    won = int((diff > 0).sum())
    return {"mean diff": diff.mean(), "folds won": won, "passes": bool(diff.mean() > sd or won >= 4)}


def format_check(sub, test):
    """Submission format from the guide: header, 20,000 rows, same row_ids in order, integer target 1-7."""
    assert list(sub.columns) == ["row_id", "target"], "header"
    assert len(sub) == 20_000, "row count"
    assert sub["row_id"].equals(test["row_id"]), "row_ids"
    assert sub["target"].isin(range(1, 8)).all(), "target values"
    assert sub["target"].dtype.kind == "i", "target dtype"
    return True
