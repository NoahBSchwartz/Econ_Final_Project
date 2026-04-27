"""
Fit on train, score on dev. Prints `dev_auc: <float>` (grep-friendly).

Usage: python run.py
"""

import time
from sklearn.metrics import roc_auc_score

from data import load_split
from method import MODEL, LAYER, fit


def main():
    t0 = time.time()
    X_train, y_train = load_split("train", MODEL, LAYER)
    X_dev,   y_dev   = load_split("dev",   MODEL, LAYER)
    load_s = time.time() - t0

    t0 = time.time()
    model = fit(X_train, y_train)
    fit_s = time.time() - t0

    scores = model.decision_function(X_dev)
    auc = roc_auc_score(y_dev, scores)

    print(f"model:            {MODEL}")
    print(f"layer:            {LAYER}")
    print(f"n_train:          {len(y_train)}")
    print(f"n_dev:            {len(y_dev)}")
    print(f"load_seconds:     {load_s:.2f}")
    print(f"fit_seconds:      {fit_s:.2f}")
    print(f"dev_auc:          {auc:.6f}")


if __name__ == "__main__":
    main()
