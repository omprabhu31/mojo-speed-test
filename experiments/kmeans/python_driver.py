"""Single-worker Lloyd k-means in ordinary Python floats."""
from array import array
import json
import struct
import sys
from time import perf_counter_ns


def load(path):
    with open(path, "rb") as stream:
        n, dimensions, k = struct.unpack("<3i", stream.read(12))
        values = array("d")
        values.fromfile(stream, (n + k) * dimensions)
        if sys.byteorder != "little":
            values.byteswap()
    rows = [list(values[i:i + dimensions]) for i in range(0, len(values), dimensions)]
    return rows[:n], rows[n:]


def train(points, initial, iterations):
    centers = [center.copy() for center in initial]
    width, k = len(centers[0]), len(centers)
    labels = [0] * len(points)
    start = perf_counter_ns()
    for _ in range(iterations):
        sums = [[0.0] * width for _ in centers]
        counts = [0] * k
        for i, point in enumerate(points):
            best_distance = float("inf")
            best = 0
            for j, center in enumerate(centers):
                distance = 0.0
                for x, y in zip(point, center):
                    delta = x - y
                    distance += delta * delta
                if distance < best_distance:
                    best, best_distance = j, distance
            labels[i] = best
            counts[best] += 1
            total = sums[best]
            for d, value in enumerate(point):
                total[d] += value
        for j, count in enumerate(counts):
            if count:
                centers[j] = [total / count for total in sums[j]]
    return perf_counter_ns() - start, centers, labels


def main():
    path, output, count, warmup, mode = sys.argv[1:]
    if mode != "scalar":
        raise ValueError("the Python driver supports scalar mode")
    points, initial = load(path)
    train(points, initial, int(warmup))
    elapsed, centers, labels = train(points, initial, int(count))
    with open(output, "wb") as stream:
        for row in centers:
            stream.write(struct.pack(f"<{len(row)}d", *row))
        stream.write(struct.pack(f"<{len(labels)}i", *labels))
    print(json.dumps({"elapsed_ns": elapsed}))


if __name__ == "__main__":
    main()
