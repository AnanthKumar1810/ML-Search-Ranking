"""
inference.py
Production-ready inference for the LambdaMART ranker.

Usage:
    python inference.py --model models/lambdamart.lgb --query_id 0 --top_k 10
"""

import argparse
import json
import sys
import os
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
from model import LambdaMARTRanker
from data_utils import load_splits


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="models/lambdamart.lgb")
    p.add_argument("--query_id", type=int, default=0, help="Query index in test split")
    p.add_argument("--top_k", type=int, default=10)
    args = p.parse_args()
    if args.query_id < 0 or args.top_k <= 0:
        p.error("Use a nonnegative query index and a positive top_k")
    return args


def main():
    args = parse_args()

    ranker = LambdaMARTRanker().load(args.model)
    splits = load_splits(os.path.join(os.path.dirname(args.model), "splits.npz"))
    X_te, y_te, q_te = splits["test"]

    unique_qids = np.unique(q_te)
    if args.query_id >= len(unique_qids):
        raise SystemExit(f"query_id must be < {len(unique_qids)}")

    qid = unique_qids[args.query_id]
    mask = q_te == qid
    X_q, y_q = X_te[mask], y_te[mask]
    doc_ids = list(range(X_q.shape[0]))

    results = ranker.rank_documents(X_q, doc_ids, top_k=args.top_k)

    print(f"\n📋 Top-{args.top_k} results for query {qid}")
    print(f"{'Rank':<6} {'DocID':<8} {'Score':>10} {'TrueLabel':>10}")
    print("-" * 38)
    for r in results:
        doc_idx = r["doc_id"]
        print(f"{r['rank']:<6} {doc_idx:<8} {r['score']:>10.4f} {y_q[doc_idx]:>10}")


if __name__ == "__main__":
    main()
