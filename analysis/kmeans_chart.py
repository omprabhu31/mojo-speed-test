"""Render native k-means timing medians on a logarithmic axis."""
import argparse
import html
import json
import math
import statistics
from pathlib import Path


def render(summary, metadata):
    groups = {}
    for row in summary["per_seed"]:
        if "speedup" in row:
            groups.setdefault(row["variant"], []).append(row["median_ms_per_iteration"])
    if not groups or groups.keys() != summary["across_seeds"].keys() or any(len(group) != len(metadata["seeds"]) for group in groups.values()):
        raise ValueError("expected a qualified result for every variant and seed")
    values = [(variant, statistics.median(group)) for variant, group in groups.items()]
    low = math.floor(math.log10(min(value for _, value in values)))
    high = math.ceil(math.log10(max(value for _, value in values)))
    if high <= low:
        high = low + 1

    markers = []
    for variant, median in values:
        position = 100 * (math.log10(median) - low) / (high - low)
        color = ("1,steelblue" if variant.startswith(("Python", "NumPy", "Numba")) else
                 "2,seagreen" if variant.startswith("Go") else
                 "4,slateblue" if variant.startswith("Rust") else "3,chocolate")
        theme, fallback = color.split(",")
        markers.append(
            f'<li><span>{html.escape(variant)}</span><span class="track" aria-hidden="true">'
            f'<span class="marker" style="--position:{position:.4f}%;'
            f'--series:var(--chart-{theme},{fallback})"></span></span>'
            f'<span class="value">{median:.3f}</span></li>'
        )

    ticks = "".join(f"<span>{10**exponent:g}</span>" for exponent in range(low, high + 1))
    return '''<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Lloyd k-means training</title>
<style>
:root{color-scheme:light dark;color:var(--foreground,CanvasText);font-family:var(--font-sans,system-ui)}
body{margin:0}
h2{font-size:17px;margin:0}
p{margin:4px 0 14px;opacity:.8;font-size:13px}
ul{margin:0;padding:0;list-style:none;display:grid;gap:10px}
li,.scale{display:grid;grid-template-columns:minmax(96px,1fr) minmax(90px,3fr) 54px;gap:10px;align-items:center}
li{font-size:13px}
.track{position:relative;border-top:1px solid var(--border,GrayText)}
.marker{position:absolute;left:var(--position);top:0;transform:translate(-50%,-50%);
height:10px;width:10px;border-radius:50%;background:var(--series)}
.value{text-align:right;font-variant-numeric:tabular-nums}
.scale{margin-top:10px}
.ticks{display:flex;justify-content:space-between;font-size:11px;opacity:.8}
</style>
<h2>Lloyd k-means training</h2>
<p>Milliseconds per iteration · logarithmic scale · one CPU worker</p>
<ul aria-label="Median milliseconds per iteration">''' + "".join(markers) + '''</ul>
<div class="scale" aria-hidden="true"><span></span><span class="ticks">''' + ticks + '''</span></div>
</html>
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    summary = json.loads((args.run / "summary.json").read_text())
    metadata = json.loads((args.run / "metadata.json").read_text())
    args.output.write_text(render(summary, metadata))


if __name__ == "__main__":
    main()
