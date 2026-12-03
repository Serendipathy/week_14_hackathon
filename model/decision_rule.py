"""Decision rule: per-class factors on predicted probabilities, tuned for macro F1.

The model gives 7 class probabilities per row; the plain rule picks the highest. Here each class's
probability is first multiplied by its own factor, so a class the model under-calls (e.g. 4 against 5)
can be favoured. Factors are tuned one class at a time over a grid, a few passes.
"""
import numpy as np

CLASSES = np.arange(1, 8)
GRID = np.round(np.arange(0.5, 2.0001, 0.05), 2)


def macro_f1(y_true, y_pred, n_classes=7):
    """Macro F1 for labels 1..n_classes via one confusion count (same result as sklearn, much faster)."""
    cm = np.bincount((y_true - 1) * n_classes + (y_pred - 1), minlength=n_classes ** 2).reshape(n_classes, n_classes)
    tp = np.diag(cm).astype(float)
    denom = cm.sum(axis=0) + cm.sum(axis=1)
    f1 = np.divide(2 * tp, denom, out=np.zeros(n_classes), where=denom > 0)
    return f1.mean()


def apply_factors(proba, factors):
    """Class labels after multiplying each class probability by its factor."""
    return CLASSES[(proba * factors).argmax(axis=1)]


def fit_factors(proba, y, grid=GRID, passes=3):
    """Per-class factors (start at 1.0) maximising macro F1 on the given rows, one class at a time."""
    y = np.asarray(y)
    factors = np.ones(len(CLASSES))
    best = macro_f1(y, apply_factors(proba, factors))
    for _ in range(passes):
        for c in range(len(CLASSES)):
            for g in grid:
                trial = factors.copy()
                trial[c] = g
                s = macro_f1(y, apply_factors(proba, trial))
                if s > best + 1e-12:
                    best, factors = s, trial
    return factors


def nested_check(proba, y, fold, n_folds=5):
    """For each fold: tune factors on the other folds' out-of-fold probabilities, score on this fold.
    Returns per-fold macro F1, the per-fold factors, and the resulting out-of-fold predictions."""
    y = np.asarray(y)
    pred = np.empty(len(y), dtype=int)
    scores, all_factors = [], []
    for k in range(n_folds):
        tr, va = fold != k, fold == k
        f = fit_factors(proba[tr], y[tr])
        pred[va] = apply_factors(proba[va], f)
        scores.append(macro_f1(y[va], pred[va]))
        all_factors.append(f)
    return np.array(scores), np.array(all_factors), pred
