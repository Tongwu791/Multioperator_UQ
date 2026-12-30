"""Check the published results without requiring JAX, the datasets or a GPU."""

import ast
import csv
import json
import math
import re
import statistics
import xml.etree.ElementTree as ET
from pathlib import Path

base = Path(__file__).resolve().parent
tables = base / "tables"


def rows(name, n):
    with (tables / name).open(encoding="utf-8", newline="") as fp:
        data = list(csv.DictReader(fp))
    assert len(data) == n, name
    return data


def avg(data, key):
    return statistics.mean(float(r[key]) for r in data)


def check(a, b):
    assert math.isclose(float(a), float(b), abs_tol=1e-10), (a, b)


for src in base.glob("src/**/*.py"):
    ast.parse(src.read_text(encoding="utf-8"), filename=str(src))
for table in tables.glob("*.json"):
    json.loads(table.read_text())
for link in re.findall(
    r"\]\(([^)]+)\)", (base / "README.md").read_text(encoding="utf-8")
):
    assert (base / link).is_file(), link
for fig in (base / "figures").glob("*.png"):
    assert fig.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"), fig
ET.parse(base / "figures/case01_panels.svg")
trials = rows("trials.csv", 20)
for summary in rows("summary.csv", 5):
    group = [r for r in trials if r["method"] == summary["method"]]
    assert sorted(r["seed"] for r in group) == list("0123")
    for key in group[0]:
        if key not in ("method", "seed"):
            check(avg(group, key), summary[key])
            check(statistics.stdev(float(r[key]) for r in group), summary[key + "_std"])
pairs = rows("paired_metrics.csv", 64)
stats = json.loads((tables / "paired_summary.json").read_text())
for group in ("A", "B"):
    assert stats[group]["clipped"] == 9600
    for n in ("8", "50"):
        q = [
            r
            for r in pairs
            if r["group"] == group and r["N_IC"] == n and r["band"] == "all"
        ]
        assert len(q) == 4
        check(avg(q, "relL2"), stats[n]["relL2_all"][group])
assert json.loads((tables / "precision.json").read_text())["same_retained_samples"]
prior = rows("prior_metrics.csv", 8)
curves = rows("prior_curves.csv", 264)
for r in prior:
    seq = [
        p
        for p in curves
        if p["method"] == r["method"] and p["seed_index"] == r["seed_index"]
    ]
    assert len(seq) == 33
    for key in ("rmse", "rms_sd", "picp90"):
        check(seq[-1][key], r["t020_" + key])
        vals = [float(p[key]) for p in seq if float(p["t"]) > 0.011]
        pooled = (
            statistics.mean(vals)
            if key == "picp90"
            else math.sqrt(statistics.mean(v * v for v in vals))
        )
        check(pooled, r["extrap_" + key])
by_run = rows("case01_by_run.csv", 5460)
series = {}
for r in by_run:
    series.setdefault((r["method"], float(r["t"])), []).append(r)
for r in rows("case01.csv", 273):
    for method in {v["method"] for v in trials}:
        q = series[method, float(r["t"])]
        assert len(q) == 4
        for key in ("RMSE", "RMS_SD"):
            check(avg(q, key), r[method + "_" + key])
print(
    "OK: five methods, paired ablations, likelihood control, 273 time points and figure links"
)
