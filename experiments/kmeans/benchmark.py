"""Measure and verify native FP64 Lloyd k-means with paired fresh-process trials."""
import argparse
import hashlib
import json
import os
import platform
import random
import statistics
import struct
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter_ns

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DIMENSIONS, CLUSTERS = 32, 24
MINIMUM_BLOCK_NS = 10_000_000
# rustc lives in a separate environment because its libLLVM conflicts with Mojo's.
RUSTC = ROOT / ".pixi" / "envs" / "rust" / "bin" / "rustc"
NUMBA_PYTHON = ROOT / ".pixi" / "envs" / "numba" / "bin" / "python"
RUST_FLAGS = ("-C", "opt-level=3", "-C", "codegen-units=1", "-C", "target-cpu=native")
VARIANTS = (
    ("Python scalar", "python", "scalar"),
    ("Go scalar", "go", "scalar"),
    ("Mojo scalar", "mojo", "scalar"),
    ("Rust scalar", "rust", "scalar"),
    ("Go unrolled", "go", "unroll"),
    ("Rust unrolled", "rust", "unroll"),
    ("Mojo SIMD", "mojo", "simd"),
    ("Rust SIMD", "rust", "simd"),
    ("Mojo SIMD 8 lanes", "mojo", "simd8"),
    ("Rust SIMD 8 lanes", "rust", "simd8"),
    ("Mojo SIMD 16 lanes", "mojo", "simd16"),
    ("Rust SIMD 16 lanes", "rust", "simd16"),
    ("Mojo full SIMD", "mojo", "simd-full"),
    ("NumPy broadcast", "accelerated", "numpy"),
    ("NumPy BLAS", "accelerated", "numpy-blas"),
    ("Numba", "numba", "numba"),
    ("Numba reassociated", "numba", "numba-reassoc"),
    ("Python + Mojo SIMD", "accelerated", "mojo"),
    ("Python + Mojo full SIMD", "accelerated", "mojo-full"),
)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fixtures(path, seed, shape):
    n, d, k = shape
    rng = np.random.default_rng(seed)
    latent = rng.normal(0, 1, (k, d))
    points = (latent[rng.integers(k, size=n)] + rng.normal(0, 1, (n, d))).astype("<f8")
    initial = points[rng.choice(n, k, replace=False)].copy()
    with path.open("wb") as stream:
        stream.write(struct.pack("<3i", n, d, k))
        points.tofile(stream)
        initial.tofile(stream)
    return points, initial


def objective(points, centers, labels):
    return float(np.sum(np.square(points - centers[labels]), dtype=np.float64))


def reference(points, initial, iterations):
    centers = initial.copy()
    previous = np.inf
    for _ in range(iterations):
        distances = np.square(points[:, None] - centers[None]).sum(axis=2)
        labels = distances.argmin(axis=1)
        for j in range(len(centers)):
            group = points[labels == j]
            if len(group):
                centers[j] = group.mean(axis=0)
        current = objective(points, centers, labels)
        # Allow for rounding, which grows with the size of the objective.
        if current > previous + max(1e-10, 1e-12 * current):
            raise ValueError("reference clustering objective increased")
        previous = current
    return centers, labels, previous


def build():
    for name, path in (("rust", RUSTC), ("numba", NUMBA_PYTHON)):
        if not path.exists():
            raise SystemExit(f"Run ./scripts/study-env install --locked -e {name} first")
    binaries = ROOT / "build" / "kmeans"
    binaries.mkdir(parents=True, exist_ok=True)
    subprocess.run(["go", "build", "-trimpath", "-o", str(binaries / "go"), str(HERE / "go_driver.go")],
                   check=True)
    subprocess.run(["mojo", "build", "-O3", "--fp-mode", "contract=off", str(HERE / "mojo_driver.mojo"),
                    "-o", str(binaries / "mojo")], check=True)
    subprocess.run(["mojo", "build", "-O3", "--fp-mode", "contract=off", "--emit", "shared-lib",
                    str(HERE / "kmeans_step.mojo"), "-o", str(binaries / "kmeans_step.so")], check=True)
    # Mojo targets the host CPU by default, so Rust does too. rustc never contracts FP operations.
    subprocess.run([str(RUSTC), "--edition", "2024", *RUST_FLAGS, "-C", f"linker={os.environ['CC']}",
                    str(HERE / "rust_driver.rs"), "-o", str(binaries / "rust")], check=True)
    return binaries


def trial(variant, binaries, fixture, state, points, expected, iterations, warmup):
    name, language, mode = variant
    accelerated = str(HERE / "accelerated_driver.py")
    command = {"python": [sys.executable, "-S", str(HERE / "python_driver.py")],
               "accelerated": [sys.executable, accelerated],
               "numba": [str(NUMBA_PYTHON), accelerated]}.get(language, [str(binaries / language)])
    single = dict.fromkeys(("GOMAXPROCS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"), "1")
    launched = perf_counter_ns()
    result = subprocess.run(command + [str(fixture), str(state), str(iterations), str(warmup), mode],
                            check=True, capture_output=True, text=True, timeout=90,
                            env={**os.environ, **single, "PYTHONPATH": str(binaries)})
    timing = {"process_ns": perf_counter_ns() - launched, **json.loads(result.stdout)}
    elapsed = timing["elapsed_ns"]
    if elapsed <= 0:
        raise ValueError(f"{name}: invalid duration")
    (n, d), k = points.shape, CLUSTERS
    with state.open("rb") as stream:
        centers = np.fromfile(stream, "<f8", k * d).reshape(k, d)
        labels = np.fromfile(stream, "<i4", n)
        if stream.read(1):
            raise ValueError(f"{name}: unexpected bytes in model")
    np.testing.assert_array_equal(labels, expected[1], err_msg=f"{name}: cluster assignments")
    np.testing.assert_allclose(centers, expected[0], rtol=1e-12, atol=1e-12, equal_nan=False,
                               err_msg=f"{name}: learned centroids")
    final = objective(points, centers, labels)
    np.testing.assert_allclose(final, expected[2], rtol=1e-12, atol=1e-10,
                               err_msg=f"{name}: objective")
    return timing, final


def report(directory):
    metadata = json.loads((directory / "metadata.json").read_text())
    records = [json.loads(line) for line in (directory / "trials.jsonl").read_text().splitlines()]
    rows = []
    for seed in metadata["seeds"]:
        baseline = {row["trial"]: row["elapsed_ns"] for row in records
                    if row["seed"] == seed and row["variant"] == "Python scalar"}
        for name, _, _ in VARIANTS:
            times = {row["trial"]: row["elapsed_ns"] for row in records
                     if row["seed"] == seed and row["variant"] == name}
            values = list(times.values())
            if not values:
                continue
            median_ms = statistics.median(values) / metadata["iterations"] / 1e6
            fastest = min(values) / 1e6
            row = {"seed": seed, "variant": name, "median_ms_per_iteration": median_ms,
                   "minimum_block_ms": fastest, "trials": len(times)}
            prepare = [row["prepare_ns"] for row in records
                       if row["seed"] == seed and row["variant"] == name and "prepare_ns" in row]
            if prepare:
                row["median_prepare_ms"] = statistics.median(prepare) / 1e6
            paired = [baseline[key] / elapsed for key, elapsed in times.items() if key in baseline
                      and min(baseline[key], elapsed) >= MINIMUM_BLOCK_NS]
            if not metadata["pilot"] and len(paired) == metadata["trials"] >= 10:
                ratio = statistics.median(paired)
                samples = np.random.default_rng(seed).choice(paired, (10_000, len(paired)))
                lower, upper = np.quantile(np.median(samples, axis=1), [0.025, 0.975])
                row.update(speedup=ratio, interval_95=[float(lower), float(upper)])
            rows.append(row)
            print(f"{seed} {name}: {median_ms:.4f} ms/iteration (shortest block {fastest:.2f} ms)"
                  + (f", {row['speedup']:.2f}x vs Python" if "speedup" in row else ""))
    across_seeds = {}
    for name, _, _ in VARIANTS:
        values = [row["speedup"] for row in rows if row["variant"] == name and "speedup" in row]
        if len(values) == len(metadata["seeds"]):
            across_seeds[name] = {"speedup": statistics.median(values), "range": [min(values), max(values)]}
    (directory / "summary.json").write_text(json.dumps({"per_seed": rows, "across_seeds": across_seeds},
                                                       indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("pilot", "study", "report"))
    parser.add_argument("--points", type=int, default=2048)
    parser.add_argument("--iterations", type=int, default=32)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--seeds", type=int, nargs="+", default=[17, 29, 41])
    parser.add_argument("--output", type=Path, default=ROOT / "runs")
    args = parser.parse_args()
    if args.task == "report":
        report(args.output)
        return
    if args.points < CLUSTERS or args.iterations < 1 or args.warmup < 0 or len(set(args.seeds)) != len(args.seeds):
        parser.error("expected at least one point per cluster, a positive iteration count, nonnegative warm-up and unique seeds")
    trials = 1 if args.task == "pilot" else 10
    binaries = build()
    now = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    directory = args.output / f"kmeans-{now}"
    directory.mkdir(parents=True)
    shape = (args.points, DIMENSIONS, CLUSTERS)
    metadata = dict(shape=shape, seeds=args.seeds, iterations=args.iterations, warmup=args.warmup,
                    trials=trials, pilot=args.task == "pilot", hardware=platform.platform(),
                    cpu=subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
                    if sys.platform == "darwin" else platform.machine(),
                    python=sys.version, numpy=np.__version__,
                    go=subprocess.check_output(["go", "version"], text=True).strip(),
                    mojo=subprocess.check_output(["mojo", "--version"], text=True).strip(),
                    rust=subprocess.check_output([str(RUSTC), "--version"], text=True).strip(),
                    rust_flags=RUST_FLAGS,
                    numba=subprocess.check_output([str(NUMBA_PYTHON), "-c", "import numba, numpy, sys; print("
                                                   "numba.__version__, numpy.__version__, sys.version)"],
                                                  text=True).strip(),
                    order_seed=81, command=os.environ.get("STUDY_INVOCATION"), minimum_block_ns=MINIMUM_BLOCK_NS,
                    lock_sha256=digest(ROOT / "pixi.lock"),
                    sources={path.name: digest(path) for path in sorted(HERE.iterdir()) if path.is_file()})
    (directory / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    rng = random.Random(metadata["order_seed"])
    with (directory / "trials.jsonl").open("w") as raw:
        for seed in args.seeds:
            fixture = directory / f"fixture-{seed}.bin"
            points, initial = fixtures(fixture, seed, shape)
            expected = reference(points, initial, args.iterations)
            fixture_hash = digest(fixture)
            for number in range(trials):
                # Rust SIMD uses NEON intrinsics. Reports still cover it on any host.
                order = [variant for variant in VARIANTS if not variant[0].startswith("Rust SIMD")
                         or platform.machine() in ("arm64", "aarch64")]
                rng.shuffle(order)
                for position, variant in enumerate(order):
                    state = directory / "current-model.bin"
                    record = dict(seed=seed, trial=number, position=position, variant=variant[0],
                                  fixture_sha256=fixture_hash)
                    try:
                        timing, final = trial(variant, binaries, fixture, state, points, expected,
                                              args.iterations, args.warmup)
                    except (AssertionError, OSError, ValueError, subprocess.SubprocessError) as error:
                        record["error"] = str(error)
                        raw.write(json.dumps(record, allow_nan=False) + "\n")
                        raise
                    record.update(**timing, objective=final, model_sha256=digest(state))
                    raw.write(json.dumps(record, allow_nan=False) + "\n")
                    raw.flush()
                    state.unlink()
    print(directory)
    report(directory)


if __name__ == "__main__":
    main()
