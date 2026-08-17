#!/usr/bin/env python3
"""Micro-benchmark for MultiProbeSimilarity query latency.

Runs seeded scenarios against the implementation in this checkout, so you can
compare branches by running the same script on each:

    git checkout main            && python benchmarks/bench_query.py
    git checkout numba-optimize  && python benchmarks/bench_query.py

Default: two built-in scenarios (large / BLAS-bound and small / overhead-bound).
Custom scenario:

    python benchmarks/bench_query.py --n 50000 --dim 128 --metric cosine \
        --grid-splits 8 --n-probe 4 --k 10

Warmup queries run before timing so numba JIT compilation (on branches that
use it) is excluded from the measurement.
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

WARMUP_QUERIES = 50
SEED = 42

DEFAULT_SCENARIOS = [
    # (label, n, dim, metric, grid_dims, grid_splits, n_probe, k, n_queries)
    ("large/cosine (BLAS-bound)", 50_000, 128, "cosine", 3, 8, 4, 10, 2_000),
    ("small/euclidean (overhead-bound)", 5_000, 32, "euclidean", 3, 10, 4, 10, 5_000),
]


def run_scenario(
    label: str,
    n: int,
    dim: int,
    metric: str,
    grid_dims: int,
    grid_splits: int,
    n_probe: int,
    k: int,
    n_queries: int,
) -> None:
    rng = np.random.default_rng(SEED)
    corpus = rng.random((n, dim)).astype(np.float32)
    queries = rng.random((n_queries, dim)).astype(np.float32)

    t0 = time.perf_counter()
    engine = MultiProbeSimilarity(
        corpus, metric=metric, grid_dims=grid_dims, grid_splits=grid_splits
    )
    build_s = time.perf_counter() - t0

    # Warmup: exclude one-time costs (numba JIT compile, cache loads).
    for q in queries[:WARMUP_QUERIES]:
        engine.query_vector(q, k=k, n_probe=n_probe)

    t0 = time.perf_counter()
    for q in queries:
        engine.query_vector(q, k=k, n_probe=n_probe)
    elapsed = time.perf_counter() - t0

    per_query_us = elapsed / n_queries * 1e6
    qps = n_queries / elapsed
    print(
        f"{label}\n"
        f"  corpus={n}x{dim} metric={metric} grid_splits={grid_splits} "
        f"n_probe={n_probe} k={k}\n"
        f"  build: {build_s * 1000:.1f} ms | "
        f"query: {per_query_us:.1f} us/query ({qps:.0f} qps, {n_queries} queries)\n"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n", type=int, default=None, help="corpus size")
    parser.add_argument("--dim", type=int, default=128, help="vector dimensionality")
    parser.add_argument("--metric", choices=["cosine", "euclidean"], default="cosine")
    parser.add_argument("--grid-dims", type=int, default=3)
    parser.add_argument("--grid-splits", type=int, default=8)
    parser.add_argument("--n-probe", type=int, default=4)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--queries", type=int, default=2_000, help="timed query count")
    args = parser.parse_args()

    if args.n is not None:
        run_scenario(
            "custom", args.n, args.dim, args.metric, args.grid_dims,
            args.grid_splits, args.n_probe, args.k, args.queries,
        )
    else:
        for scenario in DEFAULT_SCENARIOS:
            run_scenario(*scenario)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
