"""Paired sgHMC chains, holding batches and noise fixed."""

import hashlib
import json
import time
from pathlib import Path

import numpy as np
from chains import solve
from common import theta

base = Path("../ab_sse")


def norm(v):
    return float(np.linalg.norm(v))


def observe(i, raw, gn, gl, x, xi, k1, k2):
    digest.update(np.asarray(k1).tobytes() + np.asarray(k2).tobytes() + xi.tobytes())
    y = np.asarray(x)
    alt = raw * other
    an = np.linalg.norm(alt)
    if an > 300.0:
        alt = alt * (300.0 / an)
    rec[i] = (
        gn,
        norm(gl),
        norm(y - theta),
        norm(alt - gl) / 300.0,
        float(gn > 300.0),
        an,
    )
    if label == "A":
        ref[i] = y
        refg[i] = gl
    else:
        delta[i] = (
            norm(y - ref[i]),
            norm(gl - refg[i]) / 300.0,
            float(abs(y - ref[i]).max()),
        )


ref = np.empty((2400, len(theta)), dtype=np.float32)
refg = np.empty_like(ref)
for j in range(4):
    start = time.time()

    path = base / f"pair{j + 1}"
    path.mkdir(exist_ok=True)
    delta = np.empty((2400, 3))
    hashes = []
    for label, sse, other in [("A", 184500.0, 1.0), ("B", 1.0, 184500.0)]:
        rec = np.empty((2400, 6))
        digest = hashlib.sha256()

        samples, _ = solve("sgHMC", j, 2400, sse=sse, observe=observe)
        hashes.append(digest.hexdigest())
        assert np.isfinite(rec).all() and np.isfinite(samples).all()
        np.savez(path / (label + ".npz"), samples=samples, trace=rec)
        if label == "A":
            old = (
                np.load("out/samples.npy")
                if j == 0
                else np.load(f"out/extra{j}.npz")["samples"]
            )
            replay_diff = float(abs(old - samples).max())
            print("A vs previous max abs:", replay_diff)

        else:
            assert np.isfinite(delta).all() and hashes[0] == hashes[1]
            np.savetxt(
                path / "difference.csv",
                delta,
                delimiter=",",
                header="theta_L2,clipped_grad_relative_L2,max_abs_theta",
                comments="",
            )
            print(
                "max delta",
                delta.max(0),
                "max same-state relative gradient delta",
                rec[:, 3].max(),
            )
            json.dump(
                dict(
                    batch_seed=11 + j,
                    noise_seed=1000 + j,
                    sha256_keys_and_noise=hashes,
                    reference_max_abs=replay_diff,
                    seconds=time.time() - start,
                ),
                open(path / "check.json", "w"),
                indent=2,
            )
            print("PAIR COMPLETE", j + 1, time.time() - start)
