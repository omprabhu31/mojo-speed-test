"""Compare k-means variants across dataset sizes, including when setup costs pay for themselves."""
import argparse
import json
import statistics
from pathlib import Path

BASELINES = ("NumPy broadcast", "NumPy BLAS")
REPLACEMENTS = ("Numba", "Numba reassociated", "Python + Mojo SIMD", "Python + Mojo full SIMD")


def load(directory):
    metadata = json.loads((directory / "metadata.json").read_text())
    summary = json.loads((directory / "summary.json").read_text())
    if len(summary["across_seeds"]) != len({row["variant"] for row in summary["per_seed"]}):
        raise ValueError(f"{directory}: expected a qualified result for every variant and seed")
    variants = {}
    for name, across in summary["across_seeds"].items():
        rows = [row for row in summary["per_seed"] if row["variant"] == name]
        variants[name] = {
            "ms": statistics.median(row["median_ms_per_iteration"] for row in rows),
            "speedup": across["speedup"],
            "prepare": statistics.median(row.get("median_prepare_ms", 0) for row in rows)}
    return metadata["shape"][0], variants


def break_even(fast, slow):
    """Iterations needed for the time saved per iteration to cover the extra setup time."""
    saving = slow["ms"] - fast["ms"]
    if saving <= 0:
        return "never"
    # Setup includes one iteration, so a replacement can already be ahead when it ends.
    return f"{max(0, round((fast['prepare'] - slow['prepare']) / saving)):,}"


def render(runs):
    header = " | ".join(f"{size:,} points" for size, _ in runs)
    rule = " | ".join("---:" for _ in runs)
    lines = [f"| Variant | {header} |", f"| --- | {rule} |"]
    for name in runs[0][1]:
        cells = (f"{run[name]['ms']:.4g} ({run[name]['speedup']:.1f}×)" for _, run in runs)
        lines.append(f"| {name} | {' | '.join(cells)} |")
    lines += ["", f"| Setup time in ms | {header} |", f"| --- | {rule} |"]
    # Earlier studies have fewer variants.
    replacements = [name for name in REPLACEMENTS if name in runs[0][1]]
    for name in (*BASELINES, *replacements):
        lines.append(f"| {name} | {' | '.join(f'''{run[name]['prepare']:.1f}''' for _, run in runs)} |")
    lines += ["", f"| Iterations to break even | {header} |", f"| --- | {rule} |"]
    for name in replacements:
        for baseline in BASELINES:
            cells = " | ".join(break_even(run[name], run[baseline]) for _, run in runs)
            lines.append(f"| {name} instead of {baseline} | {cells} |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    print(render(sorted((load(run) for run in parser.parse_args().runs), key=lambda run: run[0])), end="")


if __name__ == "__main__":
    main()
