"""Build a side-by-side comparison from the two absolute-noise studies."""
import csv
from pathlib import Path


def read_table(path, mode):
    with Path(path).open(encoding="utf-8-sig") as fp:
        return {(r["model"], r["sigma"], r["domain"]): r for r in csv.DictReader(fp)
                if r["mode"] == mode and r["domain"] in ("inside", "outside")}


old = read_table("../abs_noise/report/summary.csv", "aware")
new = read_table("report/summary.csv", "matched")
assert old.keys() == new.keys() and len(old) == 16
keys = ["relL2", "rmse", "rms_sd", "mean_sd", "coverage90", "width90", "IS90"]
with open("report/previous_vs_current.csv", "w", encoding="utf-8-sig", newline="") as fp:
    writer = csv.writer(fp)
    writer.writerow(["model", "sigma", "domain"] + [p + k for p in ("old_", "new_") for k in keys])
    for row in new:
        writer.writerow([*row, *[table[row][k] for table in (old, new) for k in keys]])
