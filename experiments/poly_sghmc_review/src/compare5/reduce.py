import csv
import json

import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt

R = json.load(open("results.json"))
base = json.load(open("shared.json"))
maperr = json.load(open("map_errors.json"))
keys = ["sgHMC", "EKI", "Dropout", "SGLD", "pSGLD"]
assert len(R) == 20 and base["MAP_maxdiff"] == 0


def write(rows, path):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


trials = []
for r in R:
    k, j = r["method"], r["seed"]
    info = json.load(open(f"{k}_{j}.json"))
    if k == "sgHMC" and j == 0:
        print("sgHMC replay max difference", info["previous_maxdiff"])
    if k in ["sgHMC", "SGLD", "pSGLD"]:
        print(k, j, "clipped steps", info["clip_count"])
    q = np.load(f"fields_{k}_{j}.npz")
    y = np.load("../independent/out/fields50.npz")["truth"].astype(float)
    assert np.isclose(
        np.linalg.norm(y - q["mu"]) / np.linalg.norm(y), r["all"]["rel"], atol=1e-7
    )
    v = dict(
        method=k,
        seed=j,
        fit_s=r["seconds"],
        prediction_s=r["pred_seconds"],
        total_s=r["seconds"] + r["pred_seconds"] + base["map_s"] + base["setup_s"],
    )
    for label in ["all", "inside", "border", "extrap"]:
        v.update({label + "_" + x: y for x, y in r[label].items()})
    trials.append(v)
write(trials, "trials.csv")
s = {}
for k in keys:
    T = [x for x in trials if x["method"] == k]
    assert sorted(x["seed"] for x in T) == list(range(4))
    stats = {"method": k}
    for q in list(T[0])[2:]:
        a = np.array([r[q] for r in T])
        stats[q] = float(a.mean())
        stats[q + "_std"] = float(a.std(ddof=1))
    s[k] = stats
    print(
        k,
        *(
            round(stats[x], 6)
            for x in [
                "all_rel",
                "all_rel_std",
                "extrap_rel",
                "all_picp90",
                "all_sd",
                "fit_s",
                "prediction_s",
                "total_s",
            ]
        ),
    )
write(list(s.values()), "summary.csv")
json.dump(s, open("summary.json", "w"), indent=2)
fig, axes = plt.subplots(
    1, 3, figsize=(12.8, 4.4), gridspec_kw={"width_ratios": [1.25, 1, 1]}
)
fig.subplots_adjust(left=0.105, right=0.97, wspace=0.28, top=0.74, bottom=0.2)
colors = ["#006c68"] + ["#7d95ab"] * 4
for i, (key, title, unit) in enumerate(
    [
        ("all_rel", "Relative L2 error", 100),
        ("fit_s", "Time after MAP (s)", 1),
        ("all_picp90", "90% interval coverage", 100),
    ]
):
    ax = axes[i]
    a = np.array([s[k][key] for k in keys]) * unit
    sd = np.array([s[k][key + "_std"] for k in keys]) * unit
    y = np.arange(5)
    ax.barh(y, a, color=colors, height=0.52)
    if i < 2:
        ax.errorbar(a, y, xerr=sd, fmt="none", ecolor="#223343", capsize=3, lw=1.1)
    upper = max(a + sd)
    ax.set_xlim(0, upper * 1.26)
    for pos, x, err in zip(y, a, sd):
        txt = f"{x:.2f}%" if i == 0 else (f"{x:.2f}" if i == 1 else f"{x:.1f}%")
        ax.text(
            (max(x, 90.0) if i == 2 and x > 75 else x)
            + (err if i < 2 else 0)
            + 0.03 * upper,
            pos,
            txt,
            va="center",
            fontsize=9,
            color="#193349",
        )
    ax.set_yticks(
        y, ["sgHMC", "EKI", "MC Dropout", "SGLD", "pSGLD"] if not i else [""] * 5
    )
    ax.invert_yaxis()
    ax.set_title(
        title, loc="left", fontsize=11, fontweight="bold", color="#1c334d", pad=14
    )
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)
    ax.set_xticks([])
    if i == 2:
        ax.axvline(90, color="#af5236", ls="--", lw=1)
fig.text(
    0.03,
    0.905,
    "Full-space sgHMC and four alternatives",
    fontsize=17,
    color="#172f45",
    weight="bold",
)
fig.text(
    0.03,
    0.84,
    "50 initial conditions   /   4 runs per method   /   160 predictions per point   /   H100 80 GB",
    fontsize=10,
    color="#47617b",
)
fig.text(
    0.03,
    0.08,
    "Whiskers show one sample SD. Time excludes shared preparation, MAP and prediction. The dashed line marks 90% coverage.",
    fontsize=9,
    color="#47617b",
)
fig.savefig("comparison.png", dpi=180)
