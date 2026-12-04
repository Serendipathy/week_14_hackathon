"""Histogram naive Bayes: one binned density per reading and class, combined additively in log space.

Why this model: given the status, the kept readings are independent of each other (within-class |Spearman|
between readings is ~0.01, model/10 section 1). Then log P(status | readings) is exactly a sum of one term per
reading plus the log prior, which is the naive Bayes model. Each per-reading density is estimated with quantile
bins, so no distribution shape is assumed; a missing value is its own bin.
"""
import numpy as np

CLASSES = np.arange(1, 8)


class HistNB:
    """scikit-learn-like classifier: fit(X, y), predict_proba(X), predict(X). X is a DataFrame of readings."""

    def __init__(self, nbins=40, alpha=1.0):
        self.nbins = nbins
        self.alpha = alpha

    def fit(self, X, y):
        y = np.asarray(y)
        self.classes_ = CLASSES
        self.columns_ = list(X.columns)
        self.log_prior_ = np.log(np.array([(y == c).mean() for c in CLASSES]))
        self.tables_ = {}
        for col in self.columns_:
            values = X[col].to_numpy(dtype=float)
            edges = np.unique(np.nanquantile(values, np.linspace(0, 1, self.nbins + 1)[1:-1]))
            bins = self._bin(values, edges)
            n_bins = len(edges) + 2  # +1 for the top bin, +1 for missing
            log_p = np.stack([
                np.log((np.bincount(bins[y == c], minlength=n_bins) + self.alpha) / ((y == c).sum() + self.alpha * n_bins))
                for c in CLASSES
            ], axis=1)
            self.tables_[col] = (edges, log_p)
        return self

    @staticmethod
    def _bin(values, edges):
        """Bin index per value: 0..len(edges) by quantile edge, len(edges)+1 for missing."""
        return np.where(np.isnan(values), len(edges) + 1, np.searchsorted(edges, values, side="right"))

    def predict_proba(self, X):
        log_p = np.tile(self.log_prior_, (len(X), 1))
        for col in self.columns_:
            edges, table = self.tables_[col]
            log_p += table[self._bin(X[col].to_numpy(dtype=float), edges)]
        log_p -= log_p.max(axis=1, keepdims=True)
        p = np.exp(log_p)
        return p / p.sum(axis=1, keepdims=True)

    def predict(self, X):
        return CLASSES[self.predict_proba(X).argmax(axis=1)]
