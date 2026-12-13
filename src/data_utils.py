"""Seeded synthetic ranking data. Each split holds out entire queries."""
from pathlib import Path
import numpy as np

CACHE = Path("models/splits.npz")


def generate_synthetic_data(n_queries=2000, docs_per_query=100, seed=42):
    if n_queries < 3 or docs_per_query < 2:
        raise ValueError("Need at least three queries and two documents per query")
    rng = np.random.default_rng(seed)
    ids = np.repeat(np.arange(n_queries), docs_per_query)
    x = rng.standard_normal((len(ids), 136), dtype=np.float32)
    signal = x[:, 0] + 0.7*x[:, 1] + 0.5*x[:, 2]*x[:, 3] + rng.normal(0, 0.5, len(ids))
    y = np.digitize(signal, [-1.5, -0.5, 0.5, 1.5])
    return x, y, ids


def train_val_test_split(x, y, ids, seed=42):
    queries = np.random.default_rng(seed).permutation(np.unique(ids))
    if len(queries) < 3:
        raise ValueError("Three disjoint splits require at least three queries")
    n = max(1, len(queries)//10)
    splits = {}
    for key, subset in zip(("val", "test", "train"), (queries[:n], queries[n:2*n], queries[2*n:])):
        mask = np.isin(ids, subset)
        splits[key] = x[mask], y[mask], ids[mask]
    return splits


def build_group_sizes(ids):
    if not len(ids):
        raise ValueError("Empty split")
    sizes = np.diff(np.r_[0, np.flatnonzero(np.diff(ids)) + 1, len(ids)])
    if len(sizes) != len(np.unique(ids)):
        raise ValueError("Rows for each query must be contiguous")
    return sizes.tolist()


def save_splits(splits, path=CACHE):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **{f"{k}_{i}": v for k, arrays in splits.items() for i, v in enumerate(arrays)})


def load_splits(path=CACHE):
    with np.load(path, allow_pickle=False) as data:
        return {k: tuple(data[f"{k}_{i}"] for i in range(3)) for k in ("train", "val", "test")}
