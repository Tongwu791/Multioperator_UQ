import csv
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt

paths = [Path("pair%d" % i) for i in range(1, 5)]
rs = [json.load(open(p / "metrics.json")) for p in paths]
d = {}
with open("paired_metrics.csv", "w", newline="") as f:
    keys = [
        "batch_seed",
        "noise_seed",
        "group",
        "N_IC",
        "band",
        "relL2",
        "PICP90",
        "PICP95",
        "mean_sd",
    ]
    out = csv.DictWriter(f, fieldnames=keys)
    out.writeheader()
    for r in rs:
        for k in "AB":
            for n in ["8", "50"]:
                for b, z in r[k][n].items():
                    out.writerow(
                        dict(
                            batch_seed=r["batch_seed"],
                            noise_seed=r["noise_seed"],
                            group=k,
                            N_IC=n,
                            band=b,
                            **z,
                        )
                    )
for k in "AB":
    q = np.concatenate([np.load(p / (k + ".npz"))["trace"] for p in paths])
    assert q.shape == (9600, 6)
    d[k] = dict(
        pre_clip_range=[float(q[:, 0].min()), float(q[:, 0].max())],
        post_clip_range=[float(q[:, 1].min()), float(q[:, 1].max())],
        clipped=int(q[:, 4].sum()),
        same_state_max=float(q[:, 3].max()),
        same_state_median=float(np.median(q[:, 3])),
    )
d["replay_max"] = max(r["reference_max_abs"] for r in rs)
d["max_param_gap"] = max(r["trajectory"]["theta_norm_diff"]["max"] for r in rs)
d["max_sample_gap_over_disp"] = max(r["sample_relative_to_MAP_disp"] for r in rs)
d["worst_pred_rel"] = max(r["pred_diffs"]["50mu"]["relL2"] for r in rs)
d["worst_pred_maxabs"] = max(r["pred_diffs"]["50mu"]["maxabs"] for r in rs)
d["largest_mean_sd_diff"] = max(
    abs(r["B"]["50"]["all"]["mean_sd"] - r["A"]["50"]["all"]["mean_sd"]) for r in rs
)
for n in ["8", "50"]:
    fields = d[n] = {}
    for metric in ["relL2", "PICP90", "PICP95", "mean_sd"]:
        for band in ["all", "inside", "border", "extrap"]:
            a, b = [np.array([r[k][n][band][metric] for r in rs]) for k in "AB"]
            fields[metric + "_" + band] = dict(
                A=float(a.mean()),
                B=float(b.mean()),
                max_abs_delta=float(abs(a - b).max()),
                pairs=np.c_[a, b].tolist(),
            )
json.dump(d, open("summary.json", "w"), indent=2, allow_nan=False)
print({k: v for k, v in d.items() if k not in ["8", "50"]})
for n in ["8", "50"]:
    for k in [
        "relL2_all",
        "PICP90_all",
        "PICP90_inside",
        "PICP90_border",
        "PICP90_extrap",
        "mean_sd_all",
    ]:
        print(n, k, d[n][k])
fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), layout="constrained")
steps = np.arange(1, 2401)
for k, color in zip("AB", ["#176676", "#c56337"]):
    q = np.load(paths[0] / (k + ".npz"))["trace"]
    axes[0].semilogy(steps, q[:, 0], lw=0.55, color=color, label=k)
axes[0].axhline(300, color="#38465c", ls="--", lw=1, label="Cap 300")
axes[0].legend(
    frameon=False, ncol=3, fontsize=8, loc="lower center", bbox_to_anchor=(0.5, 1)
)
axes[0].set(ylabel="Gradient norm before clipping", xlabel="Step (pair 1)")
for i, p in enumerate(paths):
    q = np.loadtxt(p / "difference.csv", skiprows=1, delimiter=",")
    axes[1].semilogy(
        steps[::10],
        np.where(q[::10, 0] > 0, q[::10, 0], np.nan),
        lw=1,
        alpha=0.9,
        label=str(i + 1),
    )
axes[1].legend(
    frameon=False, ncol=4, fontsize=8, loc="lower center", bbox_to_anchor=(0.5, 1)
)
axes[1].set(ylabel="L2 distance between A and B", xlabel="Step (every tenth point)")
for i, r in enumerate(rs):
    z = [100 * r[k]["50"]["all"]["relL2"] for k in "AB"]
    axes[2].plot([0, 1], z, "o-", label=str(i + 1), lw=1.5, ms=5)
axes[2].set(
    xticks=[0, 1],
    xticklabels=["A   184,500", "B   1"],
    xlim=(-0.25, 1.25),
    ylabel="Relative L2 error (%)",
    xlabel="Likelihood multiplier",
)
axes[2].set_title("50 initial conditions", fontsize=10)
for ax in axes:
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.15)
fig.savefig("paired_comparison.png", dpi=180)
