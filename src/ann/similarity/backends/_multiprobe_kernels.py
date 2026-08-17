"""Numba JIT kernel for the multiprobe query hot path.

Fuses the whole per-query pipeline into one compiled function:

    PCA projection -> primary cell -> nearest-cell probing (2^D walls)
    -> CSR candidate gather -> BFS fallback -> metric re-rank -> top-k

The kernel mirrors the numpy reference implementation in
``MultiProbeSimilarity`` step by step (same candidate ordering, same
float32 wall-distance accumulation, same argsort-based top-k) so results
stay consistent with the pre-numba code path.
"""

import numpy as np
from numba import njit


@njit(cache=True, fastmath=True)
def _score_cosine(embeddings, emb_norms, candidates, vec):
    """Cosine scores for candidates; float32 + fastmath so LLVM emits SIMD
    reductions (matches the float32 BLAS behaviour of the numpy path)."""
    n_cand = candidates.shape[0]
    n_features = vec.shape[0]

    d_q = np.float32(0.0)
    for i in range(n_features):
        d_q += vec[i] * vec[i]
    d_q = np.sqrt(d_q)

    scores = np.empty(n_cand, dtype=np.float32)
    for ci in range(n_cand):
        c = candidates[ci]
        dot = np.float32(0.0)
        for j in range(n_features):
            dot += embeddings[c, j] * vec[j]
        scores[ci] = dot / (d_q * emb_norms[c] + np.float32(1e-9))
    return scores


@njit(cache=True, fastmath=True)
def _score_euclidean(embeddings, candidates, vec):
    """Euclidean distances for candidates; float32 + fastmath for SIMD."""
    n_cand = candidates.shape[0]
    n_features = vec.shape[0]

    dists = np.empty(n_cand, dtype=np.float32)
    for ci in range(n_cand):
        c = candidates[ci]
        acc = np.float32(0.0)
        for j in range(n_features):
            diff = embeddings[c, j] - vec[j]
            acc += diff * diff
        dists[ci] = np.sqrt(acc)
    return dists


@njit(cache=True)
def multiprobe_query(
    vec,           # (D,)  float32 — query vector
    pca_mean,      # (D,)  float32 — PCA mean
    pca_comp,      # (D, dims) float32 — PCA components (transposed)
    mins,          # (dims,) float64 — grid lower bounds
    cell_size,     # (dims,) float64 — grid cell sizes
    splits,        # (dims,) int64  — cells per dimension
    cell_start,    # (total_cells + 1,) int64 — CSR offsets
    point_ids,     # (N,) int64 — CSR point indices grouped by cell
    grid_nearest,  # (total_cells,) int64 — BFS nearest non-empty cell
    embeddings,    # (N, D) float32 — corpus
    emb_norms,     # (N,) float32 — L2 norms (empty array if not cosine)
    is_cosine,     # bool
    k,             # int
    n_probe,       # int
):
    dims = splits.shape[0]
    n_features = vec.shape[0]

    # --- 1. PCA projection: pt = (vec - mean) @ comp ---
    pt = np.empty(dims, dtype=np.float64)
    for j in range(dims):
        acc = 0.0
        for i in range(n_features):
            acc += (vec[i] - pca_mean[i]) * pca_comp[i, j]
        pt[j] = acc

    # --- 2. Primary cell index (clamped) and its linear id ---
    cidx = np.empty(dims, dtype=np.int64)
    for d in range(dims):
        c = int((pt[d] - mins[d]) / cell_size[d])
        if c < 0:
            c = 0
        if c > splits[d] - 1:
            c = splits[d] - 1
        cidx[d] = c

    primary_lin = 0
    for d in range(dims):
        primary_lin = primary_lin * splits[d] + cidx[d]

    # --- 3. Probed cells (linear ids), primary first ---
    max_probe = n_probe if n_probe > 1 else 1
    probed = np.empty(max_probe, dtype=np.int64)
    probed[0] = primary_lin
    n_probed = 1

    if n_probe > 1:
        # Per-dim search direction: point past the cell midpoint -> look
        # right (offsets {0, +1}), otherwise left (offsets {-1, 0}).
        dir_a = np.empty(dims, dtype=np.int64)
        dir_b = np.empty(dims, dtype=np.int64)
        for d in range(dims):
            origin = mins[d] + cidx[d] * cell_size[d]
            midpoint = origin + cell_size[d] * 0.5
            if pt[d] >= midpoint:
                dir_a[d] = 0
                dir_b[d] = 1
            else:
                dir_a[d] = -1
                dir_b[d] = 0

        # Enumerate all 2^dims offset combos in itertools.product order
        # (last dimension varies fastest), matching the reference impl.
        n_combo = 1 << dims
        cand_lin = np.empty(n_combo, dtype=np.int64)
        cand_dist = np.empty(n_combo, dtype=np.float32)
        n_valid = 0

        for m in range(n_combo):
            in_bounds = True
            is_center = True
            lin = 0
            dist_sq = np.float32(0.0)

            for d in range(dims):
                bit = (m >> (dims - 1 - d)) & 1
                off = dir_a[d] if bit == 0 else dir_b[d]
                cc = cidx[d] + off
                if cc < 0 or cc >= splits[d]:
                    in_bounds = False
                    break
                if off != 0:
                    is_center = False
                    origin = mins[d] + cidx[d] * cell_size[d]
                    if off > 0:
                        # distance to the shared right wall
                        dr = pt[d] - (origin + cell_size[d])
                        dist_sq += np.float32(dr * dr)
                    else:
                        # distance to the shared left wall
                        dl = origin - pt[d]
                        dist_sq += np.float32(dl * dl)
                lin = lin * splits[d] + cc

            if in_bounds and not is_center:
                cand_lin[n_valid] = lin
                cand_dist[n_valid] = dist_sq
                n_valid += 1

        if n_valid > 0:
            order = np.argsort(cand_dist[:n_valid])
            take = n_probe - 1
            if take > n_valid:
                take = n_valid
            for t in range(take):
                probed[n_probed] = cand_lin[order[t]]
                n_probed += 1

    # --- 4. Gather candidates from probed cells (CSR) ---
    total_c = 0
    for i in range(n_probed):
        u = probed[i]
        total_c += cell_start[u + 1] - cell_start[u]

    if total_c == 0:
        # Fallback: BFS nearest non-empty cell from the primary cell
        u = grid_nearest[primary_lin]
        if u >= 0:
            total_c = cell_start[u + 1] - cell_start[u]
        if total_c == 0:
            return np.empty(0, dtype=np.int64)
        candidates = point_ids[cell_start[u]:cell_start[u + 1]].copy()
    else:
        candidates = np.empty(total_c, dtype=np.int64)
        w = 0
        for i in range(n_probed):
            u = probed[i]
            for p in range(cell_start[u], cell_start[u + 1]):
                candidates[w] = point_ids[p]
                w += 1

    n_cand = candidates.shape[0]

    # --- 5 & 6. Score candidates with the full metric, take top-k ---
    if is_cosine:
        scores = _score_cosine(embeddings, emb_norms, candidates, vec)
        order = np.argsort(scores)[::-1]  # descending similarity
    else:
        dists = _score_euclidean(embeddings, candidates, vec)
        order = np.argsort(dists)  # ascending distance

    top_k = k if k < n_cand else n_cand
    out = np.empty(top_k, dtype=np.int64)
    for t in range(top_k):
        out[t] = candidates[order[t]]
    return out
