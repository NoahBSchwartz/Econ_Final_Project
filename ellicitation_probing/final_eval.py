"""
Sealed final evaluation on the test set. Run ONCE at the very end of a run.

Fits the current `method.py` on train+dev combined, scores on test.

Usage: python final_eval.py
"""

import numpy as np
from sklearn.metrics import roc_auc_score

from data import load_split
from method import MODEL, LAYER, fit


def main():
    X_tr, y_tr = load_split("train", MODEL, LAYER)
    X_dv, y_dv = load_split("dev",   MODEL, LAYER)
    X_te, y_te = load_split("test",  MODEL, LAYER)

    X = np.concatenate([X_tr, X_dv], axis=0)
    y = np.concatenate([y_tr, y_dv], axis=0)

    model = fit(X, y)
    scores = model.decision_function(X_te)
    auc = roc_auc_score(y_te, scores)

    print(f"model:    {MODEL}")
    print(f"layer:    {LAYER}")
    print(f"n_train+dev: {len(y)}")
    print(f"n_test:   {len(y_te)}")
    print(f"test_auc: {auc:.6f}")


if __name__ == "__main__":
    main()
