from collections import deque

import numpy as np
from scipy.optimize import linear_sum_assignment


# ------------------------------------------------------------
# Metrics
# ------------------------------------------------------------


def cosine_vector(embeddings, vec):
    # matmul trips spurious FP-flag RuntimeWarnings on macOS arm64 (Accelerate
    # BLAS); the results are correct, so ignore the flags.
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        dots = embeddings @ vec
    denom = np.linalg.norm(embeddings, axis=1) * np.linalg.norm(vec) + 1e-8
    return dots / denom


def cosine_pair(vec_a, vec_b):
    return np.dot(vec_a, vec_b) / (np.linalg.norm(vec_a) * np.linalg.norm(vec_b) + 1e-8)


def euclidean_vector(embeddings, vec):
    return -np.linalg.norm(embeddings - vec, axis=1)


def euclid_pair(vec_a, vec_b):
    return -np.linalg.norm(vec_a - vec_b)


# ------------------------------------------------------------
# Ranking / Hashing helpers
# ------------------------------------------------------------


def topk_from_scores(scores, k):
    if k == 1:
        return [int(np.argmax(scores))]
    return np.argsort(scores)[::-1][:k].tolist()


def bruteforce_query_vector(metric_vector_fn, vec, k):
    scores = metric_vector_fn(vec)
    return topk_from_scores(scores, k)


def hash_bits(vec, planes):
    signs = (planes @ vec) > 0
    out = 0
    for sign in signs:
        out = (out << 1) | int(sign)
    return out


# ------------------------------------------------------------
# Grid helpers
# ------------------------------------------------------------


class CellListND:
    """N-D grid; each cell -> list of point indices"""

    def __init__(self, dims, bounds, splits):
        self.dims = dims
        self.splits = splits
        self.mins = [bound[0] for bound in bounds]
        self.maxs = [bound[1] for bound in bounds]

        # Guard against zero-width dimensions (e.g. a constant/degenerate PCA
        # axis where max == min): a 0 cell_size would make _cell_index divide
        # by zero and produce NaN.  Fall back to 1.0 so every point maps to
        # cell 0 along that dimension.
        self.cell_size = [
            size if (size := (self.maxs[dim] - self.mins[dim]) / splits[dim]) > 0
            else 1.0
            for dim in range(dims)
        ]

        self.cells = {}

    def _cell_index(self, coord):
        idx = []
        for dim in range(self.dims):
            ratio = (coord[dim] - self.mins[dim]) / self.cell_size[dim]
            cell_index = int(ratio)
            cell_index = max(0, min(self.splits[dim] - 1, cell_index))
            idx.append(cell_index)
        return tuple(idx)

    def insert(self, coord, index_id):
        cell_id = self._cell_index(coord)
        if cell_id not in self.cells:
            self.cells[cell_id] = []
        self.cells[cell_id].append(index_id)

    def bulk_insert(self, coords):
        """Vectorized insert of all points at once.

        Equivalent to ``insert(coords[i], i)`` for each row i (same cell
        assignment and same ascending within-cell ordering), but uses numpy
        grouping instead of a per-point Python loop.
        """
        coords = np.asarray(coords, dtype=np.float64)
        n_points = coords.shape[0]
        if n_points == 0:
            return

        mins = np.asarray(self.mins, dtype=np.float64)
        cell_size = np.asarray(self.cell_size, dtype=np.float64)
        splits = np.asarray(self.splits, dtype=np.int64)

        # int() truncation + clamp, matching _cell_index
        idx = ((coords - mins) / cell_size).astype(np.int64)
        np.clip(idx, 0, splits - 1, out=idx)

        # Linear cell ids (row-major, last dim fastest — matches _lin)
        weights = np.ones(self.dims, dtype=np.int64)
        for d in range(self.dims - 2, -1, -1):
            weights[d] = weights[d + 1] * splits[d + 1]
        lin = idx @ weights

        # Stable sort keeps point ids ascending within each cell
        order = np.argsort(lin, kind="stable")
        lin_sorted = lin[order]
        unique_lin, group_starts = np.unique(lin_sorted, return_index=True)
        group_ends = np.append(group_starts[1:], n_points)

        for u, start, end in zip(unique_lin, group_starts, group_ends):
            cell_id = self._unlin(int(u))
            self.cells[cell_id] = order[start:end].tolist()

    def finalize(self):
        """Freeze the grid into CSR arrays for the numba query kernel.

        Builds:
            cell_start : (total_cells + 1,) int64 — offsets into point_ids;
                         cell u owns point_ids[cell_start[u]:cell_start[u+1]]
            point_ids  : (N,) int64 — point indices grouped by linear cell id,
                         preserving insertion order within each cell

        Also caches mins/cell_size/splits as numpy arrays so the query kernel
        receives plain ndarrays. Call after all insert() calls.
        """
        total = 1
        for s in self.splits:
            total *= s

        counts = np.zeros(total + 1, dtype=np.int64)
        for cell_id, points in self.cells.items():
            counts[self._lin(cell_id) + 1] = len(points)

        self.cell_start = np.cumsum(counts)
        self.point_ids = np.empty(int(self.cell_start[-1]), dtype=np.int64)
        for cell_id, points in self.cells.items():
            u = self._lin(cell_id)
            self.point_ids[self.cell_start[u]:self.cell_start[u + 1]] = points

        self.mins_arr = np.asarray(self.mins, dtype=np.float64)
        self.cell_size_arr = np.asarray(self.cell_size, dtype=np.float64)
        self.splits_arr = np.asarray(self.splits, dtype=np.int64)

    def _lin(self, cell_id):
        result = 0
        multiplier = 1
        for dim in range(self.dims - 1, -1, -1):
            result += cell_id[dim] * multiplier
            multiplier *= self.splits[dim]
        return result

    def _unlin(self, value):
        result = []
        for dim in range(self.dims):
            multiplier = 1
            for dim2 in range(dim + 1, self.dims):
                multiplier *= self.splits[dim2]
            result.append((value // multiplier) % self.splits[dim])
        return tuple(result)

    def neighbors(self, value):
        cell_id = self._unlin(value)

        for dim in range(self.dims):
            plus_neighbor = list(cell_id)
            plus_neighbor[dim] += 1
            if 0 <= plus_neighbor[dim] < self.splits[dim]:
                yield self._lin(tuple(plus_neighbor))

            minus_neighbor = list(cell_id)
            minus_neighbor[dim] -= 1
            if 0 <= minus_neighbor[dim] < self.splits[dim]:
                yield self._lin(tuple(minus_neighbor))


# ------------------------------------------------------------
# BFS helpers
# ------------------------------------------------------------


def bfs_nearest_nonempty(total_nodes, neighbors_fn, occupied_nodes):
    """
    Generic multi-source BFS usable for:
        - Grid (3D neighbors)
    """
    INF = 10**9
    dist = [INF] * total_nodes
    nearest = [-1] * total_nodes

    queue = deque()

    for node in occupied_nodes:
        dist[node] = 0
        nearest[node] = node
        queue.append(node)

    while queue:
        node = queue.popleft()
        for neighbor in neighbors_fn(node):
            if dist[neighbor] == INF:
                dist[neighbor] = dist[node] + 1
                nearest[neighbor] = nearest[node]
                queue.append(neighbor)

    return dist, nearest


def hamming_neighbors(code, num_bits):
    """Generate neighbors by flipping exactly 1 bit."""
    for bit in range(num_bits):
        yield code ^ (1 << bit)
