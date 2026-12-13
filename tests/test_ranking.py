import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from src.data_utils import build_group_sizes, load_splits
from src.evaluate import evaluate_ranker
from src.model import LambdaMARTRanker


class RankingTests(unittest.TestCase):
    def test_invalid_groups(self):
        with self.assertRaises(ValueError):
            build_group_sizes(np.array([0, 1, 0]))

    def test_order(self):
        class Scores:
            def predict(self, x):
                return x
        metrics = evaluate_ranker(Scores(), np.array([2, 1, 0]), np.array([3, 2, 0]), np.zeros(3))
        for value in metrics.values():
            self.assertAlmostEqual(value, 1.0)

    def test_training_and_inference(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            subprocess.run([sys.executable, "train.py", "--n_queries", "20",
                            "--docs_per_query", "10", "--n_estimators", "5",
                            "--output_dir", tmp], check=True)
            splits = load_splits(path / "splits.npz")
            self.assertEqual(len(set.union(*(set(v[2]) for v in splits.values()))), 20)
            self.assertEqual(sum(len(set(v[2])) for v in splits.values()), 20)
            metrics = json.loads((path / "metrics.json").read_text())
            self.assertTrue(0 <= metrics["test"]["ndcg@10"] <= 1)
            model = path / "lambdamart.lgb"
            ranker = LambdaMARTRanker().load(model)
            ranked = ranker.rank_documents(splits["test"][0][:10], range(10), 3)
            self.assertEqual(len(ranked), 3)
            self.assertEqual([r["rank"] for r in ranked], [1, 2, 3])
            subprocess.run([sys.executable, "inference.py", "--model", str(model),
                            "--query_id", "1", "--top_k", "3"], check=True)
