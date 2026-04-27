"""
Multi-layer concat + next-token features on qwen.
"""

import numpy as np
from pathlib import Path
from sklearn.ensemble import HistGradientBoostingClassifier
from probes import LogisticProbe
from data import load_split, SPLITS, ACTS_ROOT

MODEL = "qwen"
LAYER = 22  # dummy for run.py

EXTRA_LAYERS = [18, 20, 22, 24, 26]
LEN_TO_SPLIT = {12181: "train", 1521: "dev", 1526: "test"}


def _extras_for(split: str, model: str) -> np.ndarray:
    idx = np.load(SPLITS / f"{split}_idx.npy")
    base = ACTS_ROOT / model
    ent = np.load(base / "next_tok_entropy.npy")[idx].astype(np.float32)
    lp = np.load(base / "next_tok_logprob.npy")[idx].astype(np.float32)
    alp = np.load(base / "answer_logprob.npy")[idx].astype(np.float32)
    alp_s = alp / 1000.0
    log_ent = np.log1p(ent)
    log_abs_alp = np.log1p(np.abs(alp))
    # signed root of abs(alp)
    sqrt_alp = np.sign(alp) * np.sqrt(np.abs(alp))
    ratio = alp / (lp - 1e-3)
    return np.stack([
        ent, lp, alp_s, log_ent, log_abs_alp, sqrt_alp,
        ent * lp, ent * alp_s,
        lp * alp_s, ent ** 2, lp ** 2, alp_s ** 2,
        np.abs(lp), ratio / 1000.0,
    ], axis=1).astype(np.float32)


def _extra_feats(split: str) -> np.ndarray:
    qwen_ex = _extras_for(split, "qwen")
    llama_ex = _extras_for(split, "llama")
    # First 3 cols of each are ent, lp, alp_s — useful for cross-model
    # interactions (does both models agree on question difficulty?).
    cross = np.stack([
        qwen_ex[:, 0] - llama_ex[:, 0],  # entropy diff
        qwen_ex[:, 1] - llama_ex[:, 1],  # lp diff
        qwen_ex[:, 2] - llama_ex[:, 2],  # alp diff
    ], axis=1).astype(np.float32)
    return np.concatenate([qwen_ex, llama_ex, cross], axis=1)


class MultiLayerProbe:
    def __init__(self, C=0.001, layers=None, add_llama_layers=None, use_norms=True):
        self.C = C
        self.layers = layers or EXTRA_LAYERS
        self.add_llama_layers = add_llama_layers or []
        self.use_norms = use_norms

    def _build(self, n):
        split = LEN_TO_SPLIT[n]
        feats = []
        norms = []
        for L in self.layers:
            X, _ = load_split(split, "qwen", L)
            feats.append(X)
            norms.append(np.linalg.norm(X, axis=1, keepdims=True).astype(np.float32))
        for L in self.add_llama_layers:
            X, _ = load_split(split, "llama", L)
            feats.append(X)
            norms.append(np.linalg.norm(X, axis=1, keepdims=True).astype(np.float32))
        if self.use_norms and norms:
            feats.append(np.concatenate(norms, axis=1))
        ex = _extra_feats(split)
        feats.append(ex)
        return np.concatenate(feats, axis=1)

    def fit(self, X_train, y_train):
        Z = self._build(len(y_train))
        self.probe = LogisticProbe(C=self.C).fit(Z, y_train)
        return self

    def decision_function(self, X):
        Z = self._build(len(X))
        return self.probe.decision_function(Z)


from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


class HGBExtras:
    def fit(self, X_train, y_train):
        ex = _extra_feats("train")
        self.hgbs = [
            HistGradientBoostingClassifier(
                max_iter=800, learning_rate=0.04, max_depth=8, l2_regularization=2.0,
                random_state=seed, early_stopping=True, validation_fraction=0.1,
                n_iter_no_change=20,
            ).fit(ex, y_train)
            for seed in [0, 1, 2]
        ]
        return self

    def decision_function(self, X):
        split = LEN_TO_SPLIT[len(X)]
        feats = _extra_feats(split)
        return np.mean([h.predict_proba(feats)[:, 1] for h in self.hgbs], axis=0)


class SVCExtras:
    def fit(self, X_train, y_train):
        ex = _extra_feats("train")
        self.scaler = StandardScaler().fit(ex)
        self.svc = SVC(kernel="rbf", C=1.0, probability=False,
                       gamma="scale", cache_size=500).fit(self.scaler.transform(ex), y_train)
        return self

    def decision_function(self, X):
        split = LEN_TO_SPLIT[len(X)]
        feats = self.scaler.transform(_extra_feats(split))
        return self.svc.decision_function(feats)


class EnsembleTwo:
    def fit(self, X_train, y_train):
        self.a = MultiLayerProbe(C=0.002, layers=[10, 12, 14, 16, 18, 20, 22, 24, 26]).fit(X_train, y_train)
        self.b = MultiLayerProbe(
            C=0.00015, layers=[6, 10, 14, 18, 22, 26, 28],
            add_llama_layers=[2, 6, 10, 14, 18, 22, 26, 30, 32],
            use_norms=False,
        ).fit(X_train, y_train)
        self.c = HGBExtras().fit(X_train, y_train)
        self.d = SVCExtras().fit(X_train, y_train)
        return self

    @staticmethod
    def _z(v):
        return (v - v.mean()) / (v.std() + 1e-12)

    @staticmethod
    def _rank(v):
        order = np.argsort(np.argsort(v))
        return order / (len(v) - 1) - 0.5

    def decision_function(self, X):
        s1 = self._rank(self.a.decision_function(X))
        s2 = self._rank(self.b.decision_function(X))
        s3 = self._rank(self.c.decision_function(X))
        s4 = self._rank(self.d.decision_function(X))
        return 0.38 * s1 + 0.47 * s2 + 0.09 * s3 + 0.06 * s4


def fit(X_train, y_train):
    return EnsembleTwo().fit(X_train, y_train)
