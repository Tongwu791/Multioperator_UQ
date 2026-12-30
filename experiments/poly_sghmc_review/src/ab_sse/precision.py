"""Repeat pair 1 with float64 scale and norm, then restore float32."""

import json
from pathlib import Path

import numpy as np
from chains import solve

base = Path("../ab_sse")


def clipped(raw, s):
    z = raw.astype(np.float64) * s
    return z * min(1.0, 300.0 / np.linalg.norm(z))


def observe(i, raw, gn, gl, x, xi, k1, k2):
    a, b = clipped(raw, 184500.0), clipped(raw, 1.0)
    assert np.array_equal(gl, (a if s > 1 else b).astype(np.float32))
    stat[i] = (
        np.linalg.norm(a - b) / 300.0,
        np.sum(a.astype(np.float32) != b.astype(np.float32)),
        gn,
    )
    if s > 1:
        ref[i] = np.asarray(x)
    else:
        delta[i] = np.linalg.norm(ref[i] - np.asarray(x))


stat = np.zeros((2400, 3))
delta = np.zeros(2400)
ref = np.empty((2400, 45500), dtype=np.float32)
results = {}
for label, s in [("A", 184500.0), ("B", 1.0)]:
    chain, _ = solve("sgHMC", 0, 2400, sse=s, double=True, observe=observe)
    if label == "A":
        ar = chain
        np.save(base / "precision_A.npy", ar)
    else:
        np.save(base / "precision_B.npy", chain)
    results[label] = dict(
        max_rel_same_input=float(stat[:, 0].max()),
        different_coords_cast_back=int(stat[:, 1].sum()),
        clipped=int((stat[:, 2] > 300).sum()),
    )
    print(label, results[label])
results["max_theta_delta"] = float(delta.max())
results["same_retained_samples"] = bool(np.array_equal(ar, chain))
print(results)
json.dump(results, open(base / "precision.json", "w"), indent=2)
