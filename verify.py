"""Verify archived artifacts and key aggregations with Python's standard library."""
import ast
import csv
import hashlib
import math
import re
import runpy
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

if not __debug__:
    sys.exit("Run without -O so verification checks remain enabled.")
ROOT = Path(__file__).resolve().parent
BK = ROOT / "experiments/burgers_kdv"
SIG = BK / "sigma_fit/report"


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def close(x, y):
    x, y = float(x), float(y)
    assert math.isclose(x, y, abs_tol=1e-11) or (math.isnan(x) and math.isnan(y)), (x, y)


def grouped(path, keys):
    groups = defaultdict(list)
    for r in read(path):
        groups[tuple(r[k] for k in keys)].append(r)
    return groups


def verify_means(folder, keys, columns, baseline=False):
    group = grouped(folder / ("by_run.csv" if baseline else "by_seed.csv"), keys)
    summary = read(folder / "summary.csv")
    assert len(group) == len(summary) == (28 if baseline else 96)
    for row in summary:
        entries = group.pop(tuple(row[k] for k in keys))
        seeds = 1 if row.get("method") in ("student", "teacher") or row.get("mode") in ("point", "control_train") else 4
        assert {int(e["seed"]) for e in entries} == set(range(seeds))
        assert len(entries) == seeds * (9 if baseline else 1)
        if baseline:
            assert len({(e["seed"], e["combo"]) for e in entries}) == len(entries)
        for col in columns:
            if baseline and seeds == 1 and col in ("UQ_seconds", "predict_seconds"):
                assert math.isnan(float(row[col]))  # No incremental UQ step for point models.
                continue
            close(row[col], mean(float(r[col]) for r in entries))
    assert not group


def check_noise(folder):
    keys = ["model", "sigma", "mode", "domain"]
    verify_means(folder, keys, ["relL2", "rmse", "rms_sd", "coverage90", "width90", "IS90"])
    table = {k: v[0] for k, v in grouped(folder / "summary.csv", keys).items()}
    for r in read(folder / "paired_delta.csv"):
        model, s, mode, domain = [r[k] for k in keys]
        other = {"vs_clean": ("0.0", mode), "vs_fixed": (s, "fixed"),
                 "vs_control": (s, "control" if mode == "matched" else "control_train")}[r["contrast"]]
        a = table[model, s, mode, domain]
        b = table[model, *other, domain]
        close(float(a[r["metric"]]) - float(b[r["metric"]]), r["delta"])
    return table


def verify_files():
    manifest = (ROOT / "SHA256SUMS").read_text().splitlines()
    for line in manifest:
        expected, name = line.split("  ", 1)
        path = ROOT / name
        assert hashlib.sha256(path.read_bytes()).hexdigest() == expected, name
        if path.suffix == ".py":
            ast.parse(path.read_text(encoding="utf-8"), filename=name)
        if path.suffix == ".md":
            for link in re.findall(r"\]\(([^)]+)\)", path.read_text(encoding="utf-8")):
                if not link.startswith(("https://", "#")):
                    assert (path.parent / link.split("#")[0]).exists(), (name, link)
    print("OK: SHA-256, local links and Python syntax for", len(manifest), "files")


def main():
    verify_files()
    runpy.run_path(str(ROOT / "experiments/poly_sghmc_review/verify.py"))
    chart = runpy.run_path(str(ROOT / "docs/overview.py"))
    assert read(ROOT / "docs/overview.csv") == [dict(zip(chart["COLUMNS"], r)) for r in chart["overview"]()]
    verify_means(BK / "report", ["method", "domain"],
                 ["relL2", "coverage90", "width90", "IS90", "UQ_seconds", "predict_seconds"], True)
    rel = BK / "noise/report"
    keys = ["noise_pct", "method", "domain"]
    verify_means(rel, keys, ["relL2", "RMSE", "RMS_std", "coverage90", "width90", "IS90"])
    group = grouped(rel / "summary.csv", keys)
    for r in read(rel / "paired_delta.csv"):
        a, b = [group[r["noise_pct"], name, r["domain"]][0] for name in ("sgHMC", "fixed")]
        close(float(a[r["metric"]]) - float(b[r["metric"]]), r["scaled_minus_fixed"])
    old = check_noise(BK / "abs_noise/report")
    new = check_noise(SIG)
    for r in read(SIG / "previous_vs_current.csv"):
        for label, t, mode in [("old_", old, "aware"), ("new_", new, "matched")]:
            match = t[r["model"], r["sigma"], mode, r["domain"]]
            for k, v in r.items():
                if k.startswith(label):
                    close(v, match[k[len(label):]])
    for r in read(SIG / "settings.csv"):
        close(r["coefficient"], 0.5 / float(r["sigma_likelihood"])**2)
        close(r["temperature"], 0.01)
    for r in read(SIG / "diagnostics.csv"):
        close(r["fraction_clipped"], 1.0)
    for r in read(SIG / "likelihood_check.csv"):
        assert float(r["gradient_relative_error"]) < 1e-6
    for model in ("teacher", "student"):
        for metric in ("rmse", "rms_sd"):
            seq = [float(new[model, s, "matched", "inside"][metric]) for s in ("0.0", "0.01", "0.03", "0.05")]
            assert all(a < b for a, b in zip(seq, seq[1:]))
    observations = grouped(SIG / "new_measurements.csv", ["model", "sigma", "mode"])
    close(observations["student", "0.05", "matched"][0]["coverage90"], 0.8979707370737073)
    close(new["student", "0.05", "matched", "inside"]["coverage90"], 0.715240437505289)
    print("OK: cross-benchmark table, Burgers-KdV baseline, three noise studies and paired contrasts")


if __name__ == "__main__":
    main()
