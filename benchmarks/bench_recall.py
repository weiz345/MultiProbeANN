#!/usr/bin/env python3
"""Recall/QPS sweep for MultiProbeSimilarity (repo-runnable Pareto check).

Sweeps n_probe and reports recall@k (vs exact brute-force ground truth) and
query throughput at each operating point. Run on two branches and compare:
recall must not regress, QPS should improve.

    git checkout main            && python benchmarks/bench_recall.py
    git checkout numba-optimize  && python benchmarks/bench_recall.py

This is a lightweight stand-in for the full ann-benchmarks flow in
reproduce/run_benchmarks.sh (which needs an ann-benchmarks clone, Docker
images, and GloVe datasets). Run that flow before merging for paper-grade
numbers.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

# Make `ann` importable when running from the repo without installation.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from ann.similarity.backends.multiprobe import MultiProbeSimilarity  # noqa: E402

SEED = 42
WARMUP_QUERIES = 50


def ground_truth(corpus: np.ndarray, queries: np.ndarray, k: int, metric: str):
    """Exact top-k neighbor index sets via brute force."""
    gt = []
    for q in queries:
        if metric == "cosine":
            denom = np.linalg.norm(corpus, axis=1) * np.linalg.norm(q) + 1e-9
            scores = (corpus @ q) / denom
            gt.append(set(np.argsort(scores)[::-1][:k].tolist()))
        else:
            d = np.linalg.norm(corpus - q, axis=1)
            gt.append(set(np.argsort(d)[:k].tolist()))
    return gt


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n", type=int, default=20_000, help="corpus size")
    parser.add_argument("--dim", type=int, default=64, help="vector dimensionality")
    parser.add_argument("--metric", choices=["cosine", "euclidean"], default="cosine")
    parser.add_argument("--grid-dims", type=int, default=3)
    parser.add_argument("--grid-splits", type=int, default=8)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--queries", type=int, default=500, help="query count")
    parser.add_argument(
        "--n-probes", type=int, nargs="+", default=[1, 2, 4, 8, 16],
        help="n_probe operating points to sweep",
    )
    args = parser.parse_args()

    rng = np.random.default_rng(SEED)
    corpus = rng.random((args.n, args.dim)).astype(np.float32)
    queries = rng.random((args.queries, args.dim)).astype(np.float32)

    engine = MultiProbeSimilarity(
        corpus, metric=args.metric,
        grid_dims=args.grid_dims, grid_splits=args.grid_splits,
    )
    gt = ground_truth(corpus, queries, args.k, args.metric)

    # Warmup: exclude one-time costs (numba JIT compile, cache loads).
    for q in queries[:WARMUP_QUERIES]:
        engine.query_vector(q, k=args.k, n_probe=max(args.n_probes))

    print(
        f"corpus={args.n}x{args.dim} metric={args.metric} "
        f"grid_splits={args.grid_splits} k={args.k} queries={args.queries}\n"
    )
    print(f"{'n_probe':>8} {'recall@' + str(args.k):>10} {'us/query':>10} {'qps':>10}")
    for n_probe in args.n_probes:
        t0 = time.perf_counter()
        results = [
            engine.query_vector(q, k=args.k, n_probe=n_probe) for q in queries
        ]
        elapsed = time.perf_counter() - t0

        recalls = [
            len(set(res) & gt[i]) / args.k for i, res in enumerate(results)
        ]
        recall = float(np.mean(recalls))
        per_query_us = elapsed / args.queries * 1e6
        qps = args.queries / elapsed
        print(f"{n_probe:>8} {recall:>10.4f} {per_query_us:>10.1f} {qps:>10.0f}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
