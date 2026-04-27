"""
Probe classes: diff-of-means and logistic regression.

Both expose:
    fit(X, y)
    decision_function(X) -> scores
    score_auc(X, y)      -> ROC-AUC
"""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler


class DiffOfMeansProbe:
    def fit(self, X, y):
        pos = X[y == 1].mean(axis=0)
        neg = X[y == 0].mean(axis=0)
        self._mean_all = X.mean(axis=0)
        w = pos - neg
        self._w = w / (np.linalg.norm(w) + 1e-12)
        return self

    def decision_function(self, X):
        return (X - self._mean_all) @ self._w

    def score_auc(self, X, y):
        return roc_auc_score(y, self.decision_function(X))


class LogisticProbe:
    def __init__(self, C: float = 1.0, max_iter: int = 1000):
        self._scaler = StandardScaler()
        self._lr = LogisticRegression(C=C, max_iter=max_iter, solver="lbfgs", n_jobs=1)

    def fit(self, X, y):
        self._lr.fit(self._scaler.fit_transform(X), y)
        return self

    def decision_function(self, X):
        return self._lr.decision_function(self._scaler.transform(X))

    def score_auc(self, X, y):
        return roc_auc_score(y, self.decision_function(X))
