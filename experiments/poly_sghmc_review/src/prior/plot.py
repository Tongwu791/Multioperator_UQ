"""Plot the measured four-seed likelihood ablation using the exported CSV."""

import numpy as np
from matplotlib import pyplot as plt

a = np.genfromtxt(
    "prior_curves.csv", delimiter=",", names=True, dtype=None, encoding="utf8"
)
fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.1), layout="constrained")
for name, color, label in [
    ("sgHMC", "#006c68", "sgHMC"),
    ("prior_only", "#b74c23", "Prior only"),
]:
    b = a[a["method"] == name]
    for ax, k, title in zip(
        axes,
        ["rmse", "rms_sd"],
        ["Prediction RMSE", "RMS predictive standard deviation"],
    ):
        v = b[k].reshape(4, 33)
        t = b["t"][:33]
        ax.plot(t, v.mean(0), label=label, color=color, lw=2)
        ax.fill_between(t, v.min(0), v.max(0), color=color, alpha=0.13)
        ax.set(
            title=title,
            xlabel="Time",
            xticks=[0, 0.005, 0.01, 0.015, 0.02],
            xlim=(0, 0.02),
            ylim=(0, None),
        )
for ax in axes:
    ax.axvline(0.01, ls="--", color="#748996", lw=1)
    ax.grid(axis="y", alpha=0.2)
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
fig.suptitle(
    "Likelihood ablation   /   50 initial conditions   /   mean and range across four seeds"
)
fig.savefig("prior_ablation.png", dpi=190)
