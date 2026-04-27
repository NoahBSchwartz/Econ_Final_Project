"""
Load activations + labels for a given model/layer/split.

Activations live in ../mvp/cache/activations/{model}/acts.npy with shape
(N, n_layers+1, hidden_dim). Layer index i is the hidden state *after*
transformer block i (index 0 = embedding). We memmap to avoid loading all
7 GB into RAM.

Splits (train/dev/test) are stored as positional-index arrays in ./splits/.
qids are identical across models, so the same index arrays apply to both.
"""

from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
ACTS_ROOT = ROOT.parent / "mvp" / "cache" / "activations"
SPLITS = ROOT / "splits"

MODELS = {
    "llama": {"n_layers": 33, "hidden_dim": 4096},  # 0..32 inclusive
    "qwen":  {"n_layers": 29, "hidden_dim": 3584},  # 0..28 inclusive
}


def _memmap_acts(model: str) -> np.memmap:
    cfg = MODELS[model]
    path = ACTS_ROOT / model / "acts.npy"
    # np.load with mmap_mode handles the .npy header for us
    return np.load(path, mmap_mode="r")


def load_split(split: str, model: str, layer: int, label_model: str | None = None):
    """
    Returns (X, y) where X is float32 (n_split, hidden_dim) and y is int (n_split,).

    split:       "train" | "dev" | "test"
    model:       "llama" | "qwen"  — which model's activations
    layer:       int layer index (0 = embedding, 1..n = post-block)
    label_model: "llama" | "qwen"  — which model's correctness labels
                 (defaults to `model`)
    """
    label_model = label_model or model
    idx = np.load(SPLITS / f"{split}_idx.npy")
    y = np.load(SPLITS / f"y_{label_model}.npy")[idx]

    acts = _memmap_acts(model)  # (N, n_layers, D)
    # Materialise just the rows/layer we need, as float32
    X = np.asarray(acts[idx, layer, :], dtype=np.float32)
    return X, y


def load_qids(split: str) -> np.ndarray:
    idx = np.load(SPLITS / f"{split}_idx.npy")
    return np.load(SPLITS / "qids.npy")[idx]
