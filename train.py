"""
train.py
End-to-end training pipeline for the LambdaMART search ranking model.

Usage:
    python train.py --n_queries 2000 --docs_per_query 100 --n_estimators 500
"""

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from data_utils import generate_synthetic_data, train_val_test_split, build_group_sizes, save_splits
from model import LambdaMARTRanker
from evaluate import evaluate_ranker, print_report


def parse_args():
    p = argparse.ArgumentParser(description="Train LambdaMART ranker")
    p.add_argument("--n_queries", type=int, default=2000)
    p.add_argument("--docs_per_query", type=int, default=100)
    p.add_argument("--n_estimators", type=int, default=500)
    p.add_argument("--learning_rate", type=float, default=0.05)
    p.add_argument("--num_leaves", type=int, default=63)
    p.add_argument("--early_stopping", type=int, default=50)
    p.add_argument("--output_dir", type=str, default="models")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main():
    args = parse_args()
    print(f"\n🚀 LambdaMART Training Pipeline")
    print(f"   Queries       : {args.n_queries:,}")
    print(f"   Docs/query    : {args.docs_per_query}")
    print(f"   Total pairs   : {args.n_queries * args.docs_per_query:,}")

    # ── Data ──────────────────────────────────────────────────────────
    print("\n[1/4] Generating data …")
    t0 = time.time()
    X, y, qids = generate_synthetic_data(
        n_queries=args.n_queries,
        docs_per_query=args.docs_per_query,
        seed=args.seed,
    )
    splits = train_val_test_split(X, y, qids, seed=args.seed)
    save_splits(splits, os.path.join(args.output_dir, 'splits.npz'))

    X_tr, y_tr, q_tr = splits["train"]
    X_val, y_val, q_val = splits["val"]
    X_te, y_te, q_te = splits["test"]

    g_tr = build_group_sizes(q_tr)
    g_val = build_group_sizes(q_val)

    print(f"   Train: {X_tr.shape[0]:,} | Val: {X_val.shape[0]:,} | Test: {X_te.shape[0]:,}  ({time.time()-t0:.1f}s)")

    # ── Model ─────────────────────────────────────────────────────────
    print("\n[2/4] Training LambdaMART …")
    t1 = time.time()
    ranker = LambdaMARTRanker(
        params={
            "learning_rate": args.learning_rate,
            "num_leaves": args.num_leaves,
        },
        n_estimators=args.n_estimators,
    )
    ranker.fit(
        X_tr, y_tr, g_tr,
        X_val=X_val, y_val=y_val, group_val=g_val,
        early_stopping_rounds=args.early_stopping,
    )
    print(f"   Done in {time.time()-t1:.1f}s | best iter: {ranker.model.best_iteration}")

    # ── Evaluate ──────────────────────────────────────────────────────
    print("\n[3/4] Evaluating …")
    val_results = evaluate_ranker(ranker, X_val, y_val, q_val)
    test_results = evaluate_ranker(ranker, X_te, y_te, q_te)
    print_report(val_results, "val")
    print_report(test_results, "test")

    # ── Save ──────────────────────────────────────────────────────────
    print("[4/4] Saving artifacts …")
    os.makedirs(args.output_dir, exist_ok=True)
    model_path = os.path.join(args.output_dir, "lambdamart.lgb")
    ranker.save(model_path)

    metrics_path = os.path.join(args.output_dir, "metrics.json")
    with open(metrics_path, "w") as f:
        json.dump({"val": val_results, "test": test_results}, f, indent=2)
    print(f"   Metrics saved → {metrics_path}")

    print("\n✅ Training complete!")
    return test_results


if __name__ == "__main__":
    main()
