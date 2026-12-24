"""Single-worker Lloyd k-means in Python, with only the assignment step accelerated.

Every mode shares the training loop and centroid update below. The mode selects what labels the
points and accumulates the cluster sums: NumPy, Numba or a compiled Mojo extension module.
"""
import json
import sys
from time import perf_counter_ns

import numpy as np


def numpy_broadcast(points, centers, sums, counts, labels):
    """The direct translation of the distance formula."""
    labels[:] = np.square(points[:, None] - centers[None]).sum(axis=2).argmin(axis=1)
    for j in range(len(centers)):
        members = points[labels == j]
        counts[j] = len(members)
        sums[j] = members.sum(axis=0)


def numpy_blas(points, centers, sums, counts, labels):
    """Expand the square so that BLAS does the work. |x|^2 is the same for every centre, so drop it."""
    scores = np.einsum("ij,ij->i", centers, centers) - 2.0 * (points @ centers.T)
    labels[:] = scores.argmin(axis=1)
    membership = np.zeros((len(centers), len(points)))
    membership[labels, np.arange(len(points))] = 1.0
    np.matmul(membership, points, out=sums)
    counts[:] = np.bincount(labels, minlength=len(centers))


def loops(points, centers, sums, counts, labels):
    """The plain Python loops, compiled by Numba."""
    n, dimensions = points.shape
    for i in range(n):
        closest = np.inf
        best = 0
        for j in range(centers.shape[0]):
            distance = 0.0
            for d in range(dimensions):
                delta = points[i, d] - centers[j, d]
                distance += delta * delta
            if distance < closest:
                best, closest = j, distance
        labels[i] = best
        counts[best] += 1
        for d in range(dimensions):
            sums[best, d] += points[i, d]


def assignment(mode):
    if mode == "numpy":
        return numpy_broadcast
    if mode == "numpy-blas":
        return numpy_blas
    if mode in ("mojo", "mojo-full"):
        import kmeans_step
        return kmeans_step.assign if mode == "mojo" else kmeans_step.assign_full_simd
    import numba
    if mode == "numba":
        return numba.njit(loops)
    if mode == "numba-reassoc":
        # Allow reordered additions, which vectorising a sum needs, but not fused multiply-add.
        return numba.njit(fastmath={"reassoc", "nsz"})(loops)
    raise ValueError("unknown mode")


def train(assign, points, initial, iterations):
    centers = initial.copy()
    labels = np.zeros(len(points), dtype=np.int32)
    start = perf_counter_ns()
    for _ in range(iterations):
        sums = np.zeros_like(centers)
        counts = np.zeros(len(centers), dtype=np.int64)
        assign(points, centers, sums, counts, labels)
        filled = counts > 0
        centers[filled] = sums[filled] / counts[filled, None]
    return perf_counter_ns() - start, centers, labels


def main():
    path, output, count, warmup, mode = sys.argv[1:]
    with open(path, "rb") as stream:
        n, dimensions, k = np.fromfile(stream, "<i4", 3)
        points = np.fromfile(stream, "<f8", n * dimensions).reshape(n, dimensions)
        initial = np.fromfile(stream, "<f8", k * dimensions).reshape(k, dimensions)
    start = perf_counter_ns()
    assign = assignment(mode)
    # One untimed iteration triggers Numba's compilation, so record it with the import cost.
    train(assign, points, initial, 1)
    prepare = perf_counter_ns() - start
    train(assign, points, initial, int(warmup))
    elapsed, centers, labels = train(assign, points, initial, int(count))
    with open(output, "wb") as stream:
        centers.astype("<f8").tofile(stream)
        labels.astype("<i4").tofile(stream)
    print(json.dumps({"elapsed_ns": elapsed, "prepare_ns": prepare}))


if __name__ == "__main__":
    main()
