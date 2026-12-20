"""Create byte-identical inputs for all benchmark drivers."""
import argparse
import hashlib
import json
import struct
from pathlib import Path

import numpy as np

PRESETS = {
    "smoke": (32, 16, 32, 16, 4),
    "small": (1024, 128, 128, 64, 16),
    "medium": (2048, 512, 512, 256, 32),
    "large": (4096, 1024, 2048, 1024, 64),
}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def generate(directory, preset, seed):
    rows, inputs, first, second, classes = PRESETS[preset]
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{preset}-{seed}.bin"
    data_seed, order_seed, init_seed = np.random.SeedSequence(seed).spawn(3)
    rng = np.random.default_rng(data_seed)
    features = rng.standard_normal((rows + 128, inputs), dtype=np.float32)
    teacher = rng.standard_normal((inputs, classes), dtype=np.float32) / np.float32(inputs**0.5)
    logits = features @ teacher + rng.normal(0, 0.1, (rows + 128, classes))
    labels = np.argmax(logits, axis=1).astype("<i4")
    order = np.random.default_rng(order_seed).permutation(rows)
    rng = np.random.default_rng(init_seed)
    weights = []
    for fan_in, fan_out in zip((inputs, first, second), (first, second, classes), strict=True):
        scale = np.float32((2 / fan_in) ** 0.5)
        weights.extend([rng.standard_normal((fan_in, fan_out), dtype=np.float32) * scale,
                        np.zeros(fan_out, dtype=np.float32)])
    with path.open("wb") as fixture:
        fixture.write(struct.pack("<6i", rows, inputs, first, second, classes, 128))
        fixture.write(features[order].astype("<f4").tobytes())
        fixture.write(labels[order].tobytes())
        for weight in weights:
            fixture.write(weight.astype("<f4").tobytes())
        fixture.write(features[rows:].astype("<f4").tobytes())
        fixture.write(labels[rows:].tobytes())
    manifest = dict(preset=preset, seed=seed, rows=rows, widths=[inputs, first, second, classes],
                    validation_rows=128, endianness="little", feature_dtype="float32", label_dtype="int32",
                    layout="row-major", sha256=digest(path), bytes=path.stat().st_size)
    path.with_suffix(".json").write_text(json.dumps(manifest, indent=2) + "\n")
    return path


def load_fixture(path):
    with path.open("rb") as fixture:
        rows, inputs, first, second, classes, validation = struct.unpack("<6i", fixture.read(24))
        features = np.fromfile(fixture, dtype="<f4", count=rows * inputs).reshape(rows, inputs)
        labels = np.fromfile(fixture, dtype="<i4", count=rows)
        parameters = []
        for a, b in zip((inputs, first, second), (first, second, classes), strict=True):
            parameters.append(np.fromfile(fixture, dtype="<f4", count=a * b).reshape(a, b))
            parameters.append(np.fromfile(fixture, dtype="<f4", count=b))
        holdout = np.fromfile(fixture, dtype="<f4", count=validation * inputs).reshape(validation, inputs)
        holdout_labels = np.fromfile(fixture, dtype="<i4", count=validation)
        if fixture.read(1) or len(holdout_labels) != validation:
            raise ValueError("invalid fixture length")
    return features, labels, parameters, holdout, holdout_labels


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", choices=PRESETS, default="smoke")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--output", type=Path, default=Path("fixtures/generated"))
    args = parser.parse_args()
    print(generate(args.output, args.preset, args.seed))
