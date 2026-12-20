"""Verify and measure the CPU and Apple Metal training configurations."""
import argparse
import ctypes
import json
import math
import os
import platform
import random
import shutil
import statistics
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns

import numpy as np

from build import ROOT, build_native, build_shared
from fixtures import PRESETS, digest, generate, load_fixture
from reference import Reference

LANGUAGES = ("python", "go", "mojo")
MIN_BLOCK_NS = 50_000_000


def invoke(language, library, fixture, batch, warmup, steps, state, threads, workload="train"):
    native = library.is_dir() or language == "mojo-native"
    script = "scalar.py" if native else "shared.py"
    binary_directory = library if library.is_dir() else library.parent
    executable = [sys.executable, "-S", str(ROOT / "drivers" / script)] if language == "python" else [
        str(binary_directory / language)]
    arguments = [str(threads if native else library), str(fixture), str(batch), str(warmup), str(steps), str(state)]
    if workload == "inference":
        arguments.append(workload)
    env = {**os.environ, "OPENBLAS_NUM_THREADS": str(threads), "OMP_NUM_THREADS": str(threads)}
    if library.parent.name == "shared-metal":
        env["STUDY_METAL_SOURCE"] = str(library.parent / "trainer.metallib")
    start = perf_counter_ns()
    result = subprocess.run(executable + arguments, env=env, capture_output=True, text=True, timeout=90)
    wall = perf_counter_ns() - start
    if result.returncode:
        raise RuntimeError(f"{language}: {result.stderr.strip()}")
    if language == "mojo" and not native:
        loaded, payload = result.stdout.rstrip().rsplit("\n", 1)
        record = {**json.loads(payload), "loaded_library": loaded}
    else:
        record = json.loads(result.stdout)
    if not native and Path(record.pop("loaded_library")).resolve() != library.resolve():
        raise ValueError(f"{language}: unexpected loaded library")
    if record["elapsed_ns"] <= 0 or not math.isfinite(record["loss"]):
        raise ValueError(f"{language}: invalid timing or loss")
    if workload == "inference":
        record["first_logit"] = record.pop("loss")
    return {**record, "process_wall_ns": wall}


TOLERANCES = {
    "parameter": (2e-5, 2e-4),
    "gradient": (3e-6, 3e-4),
    "adam_m": (5e-7, 3e-4),
    "adam_v": (1e-8, 6e-4),
}


def read_state(path, shapes):
    observed = np.fromfile(path, dtype="<f4")
    if not np.isfinite(observed).all():
        raise ValueError("non-finite state")
    groups = {name: [] for name in TOLERANCES}
    cursor = 0
    for start in range(0, 6, 2):
        for group in groups.values():
            for shape in shapes[start:start + 2]:
                n = math.prod(shape)
                group.append(observed[cursor:cursor + n].reshape(shape))
                cursor += n
    if cursor != observed.size:
        raise ValueError("unexpected state size")
    return groups


def compare_groups(observed, expected):
    maxima = {}
    for name, targets in expected.items():
        atol, rtol = TOLERANCES[name]
        differences = []
        for actual, target in zip(observed[name], targets, strict=True):
            np.testing.assert_allclose(actual, target, atol=atol, rtol=rtol,
                                       equal_nan=False, err_msg=name)
            differences.append(float(np.max(np.abs(actual - target))))
        maxima[name] = max(differences)
    return maxima


def check_reference(model, features, labels):
    _, analytical = model.gradients(features, labels)
    eps = 1e-5
    for weights, gradient in zip(model.parameters, analytical, strict=True):
        index = np.unravel_index(np.abs(gradient).argmax(), gradient.shape)
        previous = weights[index]
        weights[index] = previous + eps
        plus = model.gradients(features, labels)[0]
        weights[index] = previous - eps
        minus = model.gradients(features, labels)[0]
        weights[index] = previous
        np.testing.assert_allclose((plus - minus) / (2 * eps), gradient[index], atol=1e-6, rtol=1e-4)


def drivers_for(library, threads, workload="train", compiled_only=False):
    if library.is_dir() and (threads > 1 or compiled_only):
        return LANGUAGES[1:]
    if library.parent.name == "shared-metal" and workload == "train":
        return (*LANGUAGES, "mojo-native")
    return LANGUAGES


def verify(library, fixture, batch, steps, threads, workload="train", compiled_only=False):
    features, labels, parameters, heldout, heldout_labels = load_fixture(fixture)
    if not 0 < batch <= len(labels) or len(labels) % batch:
        raise ValueError("batch must be a positive divisor of the fixture size")
    reference = Reference(parameters)
    if features.shape[1] == PRESETS["smoke"][1]:
        check_reference(reference, features[:batch], labels[:batch])
    expected_digest = json.loads(fixture.with_suffix(".json").read_text())["sha256"]
    if digest(fixture) != expected_digest:
        raise ValueError("fixture hash does not match the manifest")
    shapes = [parameter.shape for parameter in parameters]
    shadow = Reference(parameters)
    updates = 20 if workload == "inference" else steps
    for step in range(updates):
        start = (step * batch) % len(labels)
        shadow.step(features[start:start + batch], labels[start:start + batch])
    heldout_reference = shadow.evaluate(heldout, heldout_labels)
    results = []
    state_digests = {}
    temp = ROOT / ".study/tmp"
    with TemporaryDirectory(dir=temp) as directory:
        for language in drivers_for(library, threads, workload, compiled_only):
            state = Path(directory) / f"{language}.bin"
            model = Reference(parameters)
            if workload == "inference":
                invoke(language, library, fixture, batch, 2, updates, state, threads)
                checkpoint = read_state(state, shapes)
                model = Reference(checkpoint["parameter"])
                start = (updates * batch) % len(labels)
                expected_logits = model.forward(features[start:start + batch])[2]
                observed = invoke(language, library, fixture, batch, 2, steps, state, threads, workload)
                logits = np.fromfile(state, dtype="<f4").reshape(expected_logits.shape)
                np.testing.assert_allclose(logits, expected_logits, atol=5e-5, rtol=5e-4)
                np.testing.assert_allclose(observed["first_logit"], logits[0, 0], atol=1e-6, rtol=1e-6)
                differences = {"logits": float(np.max(np.abs(logits - expected_logits)))}
            else:
                differences = {}
                for update in range(1, steps + 1):
                    start = ((update - 1) * batch) % len(labels)
                    x, y = features[start:start + batch], labels[start:start + batch]
                    expected_loss, gradients = model.gradients(x, y)
                    observed = invoke(language, library, fixture, batch, 2, update, state, threads)
                    np.testing.assert_allclose(observed["loss"], expected_loss, atol=2e-6, rtol=5e-5)
                    checkpoint = read_state(state, shapes)
                    # Check Adam using independently verified observed gradients. Near zero,
                    # epsilon makes the first update sensitive to FP32 GEMM cancellation.
                    model.apply_gradients([g.astype(np.float64) for g in checkpoint["gradient"]])
                    expected = dict(parameter=model.parameters, gradient=gradients,
                                    adam_m=model.m, adam_v=model.v)
                    errors = compare_groups(checkpoint, expected)
                    for key, error in errors.items():
                        differences[key] = max(error, differences.get(key, 0))
                    model = Reference(checkpoint["parameter"])
                    model.iteration = update
                    model.m = [g.astype(np.float64) for g in checkpoint["adam_m"]]
                    model.v = [g.astype(np.float64) for g in checkpoint["adam_v"]]
                    current = digest(state)
                    if not library.is_dir() and language != "mojo-native":
                        if state_digests.setdefault(update, current) != current:
                            raise ValueError("shared drivers exported different state bytes")
            current_digest = digest(state)
            if workload == "inference" and state_digests.setdefault(steps, current_digest) != current_digest:
                raise ValueError("shared drivers exported different logit bytes")
            if digest(fixture) != expected_digest:
                raise ValueError("fixture changed during verification")
            results.append({"language": language, "steps": steps,
                            "threads": threads, "state_sha256": current_digest,
                            "reference_holdout": heldout_reference,
                            "driver_holdout": model.evaluate(heldout, heldout_labels),
                            "max_abs_difference": differences})
    return results


def host_metadata():
    if sys.platform == "darwin":
        def sysctl(key):
            return subprocess.check_output(["sysctl", "-n", key], text=True).strip()

        gpu_information = subprocess.run(["system_profiler", "SPDisplaysDataType", "-json"],
                                         capture_output=True, text=True, timeout=10)
        displays = json.loads(gpu_information.stdout).get("SPDisplaysDataType", []) if gpu_information.returncode == 0 else []
        power = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True, timeout=5)
        return {"processor": sysctl("machdep.cpu.brand_string"), "memory_bytes": int(sysctl("hw.memsize")),
                "gpu_models": [entry.get("sppci_model", entry.get("_name")) for entry in displays],
                "power_source": power.stdout.splitlines()[:1]}
    cpu = next((line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                if line.startswith("model name")), platform.machine())
    return {"processor": cpu, "memory_bytes": os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")}


def execute(args, library):
    args.output.mkdir(parents=True, exist_ok=True)
    output = args.output / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    output.mkdir()
    thread_counts = args.sweep or [args.threads]
    configurations = []
    for threads in thread_counts:
        for language in drivers_for(library, threads, args.workload, args.compiled_only):
            label = f"{language}/{threads}" if args.sweep else language
            baseline = (f"{language}/1" if args.sweep else
                        "mojo" if language == "mojo-native" else "python")
            configurations.append(dict(label=label, driver=language, threads=threads, baseline=baseline))
    metadata = {
        "configuration": "native-cpu" if library.is_dir() else library.parent.name, "mode": args.task, "host": platform.platform(),
        "machine": platform.machine(), "workload": args.workload,
        "hardware": host_metadata(),
        "revision": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "working_tree_dirty": bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT)),
        "lock_sha256": digest(ROOT / "pixi.lock"),
        "library_sha256": digest(library) if library.is_file() else None,
        "languages": [cfg["label"] for cfg in configurations], "variants": configurations,
        "launcher_invocation": os.environ.get("STUDY_INVOCATION"), "argv": sys.argv,
        "platform": sys.platform, "cpu_count": os.cpu_count(),
        "build": [build_metadata(args.backend, count) for count in thread_counts], "build_wall_ns": args.build_wall_ns,
        "python": sys.version, "numpy": np.__version__,
        "go": subprocess.check_output(["go", "version"], text=True).strip(),
        "mojo": subprocess.check_output(["mojo", "--version"], text=True).strip(),
        "threads": thread_counts, "warmup": args.warmup, "steps": args.steps, "batch": args.batch,
        "minimum_block_ns": args.min_block_ms * 1_000_000,
        "seeds": args.seeds, "order_seed": args.order_seed, "preset": args.preset, "trials": args.trials,
    }
    sources = ["scripts/study-env", "pixi.toml", "native/trainer.h", "native/runtime.c",
               "drivers/shared.py", "drivers/shared.go", "drivers/shared.mojo",
               "study/build.py", "study/run.py", "study/reference.py", "study/fixtures.py"]
    if args.backend == "native":
        sources = [name for name in sources if not name.startswith(("drivers/", "native/"))]
        sources += [f"drivers/scalar.{suffix}" for suffix in ("py", "go", "mojo")]
    elif args.backend == "cpu":
        sources.append("native/trainer.c")
    else:
        sources += ["native/metal_trainer.m", "native/trainer.metal",
                    "drivers/device_probe.mojo", "drivers/native_gpu.mojo", "drivers/scalar.mojo"]
    metadata["source_sha256"] = {name: digest(ROOT / name) for name in sources}
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    rng = random.Random(args.order_seed)
    for seed in args.seeds:
        fixture = generate(ROOT / "fixtures/generated", args.preset, seed)
        fixture_hash = digest(fixture)
        validation = []
        for threads in thread_counts:
            validation += verify(library, fixture, args.batch, 1, threads, args.workload, args.compiled_only)
            validation += verify(library, fixture, args.batch, 3, threads, args.workload, args.compiled_only)
        (output / f"verify-{seed}.json").write_text(json.dumps(validation, indent=2) + "\n")
        for trial in range(args.trials):
            order = list(configurations)
            rng.shuffle(order)
            with (output / "trials.jsonl").open("a") as stream:
                for position, cfg in enumerate(order):
                    entry = dict(seed=seed, fixture_sha256=fixture_hash, trial=trial,
                                 position=position, language=cfg["label"], driver=cfg["driver"],
                                 workers=cfg["threads"])
                    try:
                        entry.update(invoke(cfg["driver"], library, fixture, args.batch, args.warmup,
                                            args.steps, "-", cfg["threads"], args.workload))
                    except (subprocess.TimeoutExpired, RuntimeError, ValueError) as exc:
                        entry["error"] = str(exc)
                    stream.write(json.dumps(entry, allow_nan=False) + "\n")
                    stream.flush()
    print(output)
    report(output)
    if any("error" in json.loads(line) for line in (output / "trials.jsonl").read_text().splitlines()):
        raise SystemExit("one or more trials failed; see the retained raw records")


def report(output):
    metadata = json.loads((output / "metadata.json").read_text())
    minimum_block_ns = metadata.get("minimum_block_ns", MIN_BLOCK_NS)
    trials = [json.loads(line) for line in (output / "trials.jsonl").read_text().splitlines()]
    results = []
    comparisons = {cfg["label"]: cfg["baseline"] for cfg in metadata.get("variants", [])}
    for seed in metadata["seeds"]:
        for language in metadata.get("languages", LANGUAGES):
            baseline_language = comparisons.get(language, "mojo" if language == "mojo-native" else "python")
            baseline = {row["trial"]: row["elapsed_ns"] for row in trials
                        if row["seed"] == seed and row["language"] == baseline_language and "elapsed_ns" in row}
            good = [row for row in trials if row["seed"] == seed and row["language"] == language
                    and "elapsed_ns" in row]
            if not good:
                print(f"{seed} {language}: no successful trials")
                continue
            elapsed = [row["elapsed_ns"] for row in good]
            step_ms = statistics.median(elapsed) / metadata["steps"] / 1e6
            ratios = [baseline[row["trial"]] / row["elapsed_ns"] for row in good if row["trial"] in baseline]
            q1, q3 = np.quantile(elapsed, [0.25, 0.75]) / metadata["steps"] / 1e6
            qualified = (metadata.get("mode") == "study" and len(good) >= 10
                         and min(elapsed) >= minimum_block_ns)
            row = dict(seed=seed, language=language, trials=len(good), ms_per_step=step_ms,
                       iqr_ms=[float(q1), float(q3)], diagnostic=not qualified,
                       examples_per_second=1000 * metadata["batch"] / step_ms)
            results.append(row)
            paired = len(ratios) >= 10 and min(baseline.values()) >= minimum_block_ns
            if not qualified or not paired:
                label = "diagnostic trials" if not qualified else "trials with no qualified paired baseline"
                print(f"{seed} {language}: {step_ms:.4f} ms/step ({len(good)} {label})")
                continue
            comparison = f"{statistics.median(ratios):.3f}x vs {baseline_language}"
            sample = np.random.default_rng(seed).choice(ratios, (10_000, len(ratios)))
            lo, hi = np.quantile(np.median(sample, axis=1), [0.025, 0.975])
            row.update(baseline=baseline_language, speedup=statistics.median(ratios),
                       confidence_interval=[float(lo), float(hi)])
            print(f"{seed} {language}: {step_ms:.4f} ms/step [IQR {q1:.4f}, {q3:.4f}]; "
                  f"{comparison} [95% CI {lo:.3f}, {hi:.3f}] ({len(good)} trials)")

    by_language = {}
    for row in results:
        if "speedup" in row:
            by_language.setdefault(row["language"], []).append(row["speedup"])
    across_seeds = {key: {"seeds": len(values), "median": statistics.median(values),
                          "range": [min(values), max(values)]} for key, values in by_language.items()}
    (output / "summary.json").write_text(json.dumps({"per_seed": results, "across_seeds": across_seeds},
                                                 indent=2) + "\n")


def build_metadata(backend, threads):
    if backend == "native":
        return {"partition_count": threads, "mojo_flags": "-O3 --fp-mode contract=off",
                "go_flags": "-trimpath", "simd": "compiler-selected; no explicit SIMD"}
    if backend == "metal":
        return {"xcode": subprocess.check_output(["xcodebuild", "-version"], text=True).strip(),
                "metal_math": "safe and precise, contraction off"}
    suffix = "dylib" if sys.platform == "darwin" else "so"
    os.environ["OPENBLAS_NUM_THREADS"] = str(threads)
    os.environ["OMP_NUM_THREADS"] = str(threads)
    blas = ctypes.CDLL(str(Path(sys.prefix) / "lib" / f"libopenblas.{suffix}"))
    blas.openblas_set_num_threads.argtypes = [ctypes.c_int]
    blas.openblas_set_num_threads.restype = None
    blas.openblas_set_num_threads(threads)
    blas.openblas_get_config.restype = ctypes.c_char_p
    effective = blas.openblas_get_num_threads()
    if effective != threads:
        raise RuntimeError(f"OpenBLAS configured for {threads} threads but returned {effective}")
    compiler = os.environ.get("CC", "cc")
    version = subprocess.check_output([compiler, "--version"], text=True).splitlines()[0]
    return {"compiler": version, "compiler_flags": "-O3 -ffp-contract=off -shared -fPIC",
            "openblas": blas.openblas_get_config().decode(), "cgo_enabled": 1,
            "openblas_threads": effective}


def doctor(backend, threads):
    prefix = Path(sys.prefix).resolve()
    for executable in ("python", "go", "mojo"):
        path = Path(shutil.which(executable)).resolve()
        if not path.is_relative_to(prefix):
            raise RuntimeError(f"{executable} resolves outside the locked environment")
        subprocess.run([str(path), "version" if executable == "go" else "--version"], check=True)
    print(json.dumps(build_metadata(backend, threads), indent=2))
    if backend == "native":
        build_native()
    else:
        build_shared(backend)
    if backend == "metal":
        subprocess.run(["mojo", "drivers/device_probe.mojo"], cwd=ROOT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("doctor", "fixtures", "verify", "smoke", "pilot", "study", "report"))
    parser.add_argument("--backend", choices=("cpu", "metal", "native"),
                        default="metal" if os.environ.get("PIXI_ENVIRONMENT_NAME") == "metal" else "cpu")
    parser.add_argument("--workload", choices=("train", "inference"), default="train")
    parser.add_argument("--preset", choices=PRESETS, default="smoke")
    parser.add_argument("--seeds", type=int, nargs="+", default=[17])
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--sweep", type=int, nargs="+", help="paired CPU worker sweep starting at one")
    parser.add_argument("--compiled-only", action="store_true", help="exclude Python from the native CPU suite")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--min-block-ms", type=int, default=MIN_BLOCK_NS // 1_000_000,
                        help="minimum qualifying timing block in ms (default 50; at least 10)")
    parser.add_argument("--trials", type=int, default=10)
    parser.add_argument("--order-seed", type=int, default=81)
    parser.add_argument("--output", type=Path, default=ROOT / "runs")
    args = parser.parse_args()
    if args.min_block_ms < 10:
        parser.error("--min-block-ms must be at least 10")
    if args.compiled_only and args.backend != "native":
        parser.error("--compiled-only only applies to the native CPU suite")
    if args.backend == "native" and args.workload == "inference":
        parser.error("inference currently uses the shared CPU or Metal backends")
    if args.sweep and (args.sweep != sorted(set(args.sweep)) or args.sweep[0] != 1):
        parser.error("--sweep must start at one and list increasing worker counts")
    if args.sweep and (args.backend == "metal" or args.task not in {"smoke", "pilot", "study"}):
        parser.error("--sweep applies to CPU timing tasks")
    if args.backend == "metal" and args.threads != 1:
        parser.error("Metal does not take a CPU thread sweep argument")
    if min(args.batch, args.threads, args.steps, args.trials) <= 0 or args.warmup < 0:
        parser.error("counts must be positive and warm-up non-negative")
    if args.backend == "native" and args.preset in ("medium", "large"):
        args.compiled_only = True
    if args.task == "report":
        report(args.output)
        return
    if args.task == "fixtures":
        for seed in args.seeds:
            print(generate(ROOT / "fixtures/generated", args.preset, seed))
        return
    if os.environ.get("PIXI_ENVIRONMENT_NAME") == "cuda":
        parser.error("CUDA runtime benchmark is not implemented")
    if args.task == "doctor":
        doctor(args.backend, args.threads)
        return
    build_start = perf_counter_ns()
    library = build_native() if args.backend == "native" else build_shared(args.backend)
    args.build_wall_ns = perf_counter_ns() - build_start
    if args.task == "verify":
        fixture = generate(ROOT / "fixtures/generated", args.preset, args.seeds[0])
        print(json.dumps(verify(library, fixture, args.batch, 1, args.threads, args.workload, args.compiled_only)
                         + verify(library, fixture, args.batch, 3, args.threads, args.workload, args.compiled_only), indent=2))
        return
    if args.task == "smoke":
        args.trials = 1
    elif args.task == "pilot":
        args.trials = min(args.trials, 3)
    execute(args, library)


if __name__ == "__main__":
    main()
