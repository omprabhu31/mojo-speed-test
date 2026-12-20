"""Render an HTML comparison from compatible, completed study run summaries."""
import argparse
import html
import json
import statistics
from pathlib import Path

NAMES = {
    "python": "Python",
    "go": "Go",
    "mojo": "Mojo",
    "mojo-native": "Mojo GPU kernels",
}


def load_run(path):
    metadata = json.loads((path / "metadata.json").read_text())
    summary = json.loads((path / "summary.json").read_text())
    if metadata["mode"] != "study":
        raise ValueError(f"{path}: expected a study run")
    rows = {}
    for row in summary["per_seed"]:
        if not row["diagnostic"]:
            rows.setdefault(row["language"], []).append(row["ms_per_step"])
    if not rows:
        raise ValueError(f"{path}: study has no qualified timing blocks")
    if any(len(values) != len(metadata["seeds"]) for values in rows.values()):
        raise ValueError(f"{path}: some driver timings lack a seed")
    return metadata, {key: statistics.median(values) for key, values in rows.items()}


def label(value):
    driver, separator, workers = value.partition("/")
    name = NAMES.get(driver, driver)
    return f"{name} · {workers}" if separator else name


def section(title, subtitle, values):
    biggest = max(values.values())
    bars = []
    for key, value in values.items():
        name = html.escape(label(key))
        color = {"python": 1, "go": 2, "mojo": 3, "mojo-native": 4}.get(key.split("/")[0], 5)
        fallback = ("steelblue", "seagreen", "chocolate", "mediumpurple", "slategray")[color - 1]
        bars.append(
            '<li><span class="label">' + name + '</span><span class="track">'
            f'<span class="bar" style="--length:{100 * value / biggest:.3f}%;'
            f'--color:var(--chart-{color},{fallback})"></span></span><span class="value">{value:.3f}</span></li>'
        )
    return (
        f'<section><h2>{html.escape(title)}</h2><p>{html.escape(subtitle)}</p>'
        '<ul aria-label="Milliseconds per training step or inference batch">' +
        "".join(bars) + '</ul></section>'
    )


def render(runs):
    sections = []
    for metadata, values in runs:
        configuration = {
            "shared-cpu": "Shared OpenBLAS CPU",
            "native-cpu": "Native CPU kernels",
            "shared-metal": "Apple Metal",
        }[metadata["configuration"]]
        workload = "Inference" if metadata["workload"] == "inference" else "Training"
        operation = "batch" if workload == "Inference" else "step"
        subtitle = (
            f'{metadata["preset"].capitalize()} preset, batch {metadata["batch"]} · '
            f'{len(metadata["seeds"])} seeds · milliseconds per {operation}'
        )
        sections.append(section(f"{configuration} · {workload}", subtitle, values))
    return '''<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>ML timing study</title>
<style>
:root{color-scheme:light dark;color:var(--foreground,CanvasText);font-family:var(--font-sans,system-ui)}
body{margin:0}
main{display:grid;gap:18px}
h2{font-size:16px;margin:0}
p{margin:3px 0 8px;color:inherit;opacity:.78;font-size:13px}
ul{list-style:none;padding:0;margin:0;display:grid;gap:4px}
li{display:grid;grid-template-columns:minmax(98px,1fr) minmax(60px,3fr) 55px;gap:8px;align-items:center}
.label,.value{font-size:12px}
.value{text-align:right;font-variant-numeric:tabular-nums}
.track{background:var(--secondary,Canvas);height:12px;border-radius:2px}
.bar{display:block;width:var(--length);height:100%;background:var(--color);border-radius:2px}
</style>
<main>''' + "".join(sections) + '''</main>
</html>
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    runs = [load_run(path) for path in args.runs]
    hosts = {json.dumps(metadata["hardware"], sort_keys=True) for metadata, _ in runs}
    if len(hosts) != 1:
        raise ValueError("chart expects runs from the same recorded hardware and power source")
    args.output.write_text(render(runs))
    print(args.output)


if __name__ == "__main__":
    main()
