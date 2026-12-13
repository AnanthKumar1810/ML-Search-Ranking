"""Mean query NDCG with exponential gain and stable ties."""
import numpy as np


def evaluate_ranker(ranker, x, y, qids):
    scores = ranker.predict(x)
    metrics = {f"ndcg@{k}": [] for k in (1, 5, 10)}
    for qid in np.unique(qids):
        mask = qids == qid
        gain = np.exp2(y[mask].astype(float)) - 1
        predicted = gain[np.argsort(-scores[mask], kind="stable")]
        ideal = np.sort(gain)[::-1]
        weight = 1 / np.log2(np.arange(len(gain)) + 2)
        for k in (1, 5, 10):
            best = ideal[:k] @ weight[:k]
            metrics[f"ndcg@{k}"].append(float(predicted[:k] @ weight[:k] / best) if best else 0.0)
    return {key: float(np.mean(values)) for key, values in metrics.items()}


def print_report(results, split):
    print(split, " ".join(f"{key}={value:.4f}" for key, value in results.items()))
