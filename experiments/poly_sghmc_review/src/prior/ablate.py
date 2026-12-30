"""Keep the MAP, prior, friction and random sequence. Remove likelihood only."""

import csv
import os

from common import Path, init, jax, jnp, m, np, root, theta
from scipy.stats import norm

init()
out = Path(os.environ.get("PRIOR_OUT", "../prior"))
out.mkdir(exist_ok=True)
ev, _, _ = m.build_eval_rows(50)
u, t, x, w = [jnp.asarray(ev[k]) for k in ("u", "t", "x", "w")]
f = jax.jit(
    lambda p: jax.vmap(m.student_op, in_axes=(None, None, 0, 0, 0, 0))(
        m.UNF(p), jnp.array([-1.0, -1.0]), u, t, x, w
    )
)
truth = np.load("aligned_truth.npy")[:, :, 1:-1]
alpha = 1.0 - m.MOMENTUM
scale = np.sqrt(2.0 * m.ETA0 * (alpha - 0.5 * m.VFIX * m.ETA0)) * np.sqrt(m.TEMP)


def prior(j):
    rng = np.random.default_rng(1000 + j)
    x = theta.copy()
    v = np.zeros_like(theta)
    arr = []
    for i in range(2400):
        v = (
            m.MOMENTUM * v
            - m.ETA0 * (m.LAMC * (x - theta))
            + scale * rng.normal(size=x.size).astype("float32")
        )
        x = (x + v).astype("float32")
        if i >= 800 and (i - 800) % 10 == 0:
            arr.append(x)
    return np.stack(arr)


results = []
curves = []
for j in range(4):
    ref = np.load(root / f"sgHMC_{j}.npy")
    ctrl = prior(j)
    for grp, arr in zip(["sgHMC", "prior_only"], [ref, ctrl]):
        p = np.stack([np.asarray(f(s)) for s in arr]).reshape(160, 50, 33, 33)[
            :, :, :, 1:-1
        ]
        err = p.mean(0, dtype=float) - truth
        sd = p.std(0, dtype=float)
        msk = np.arange(33) >= 18

        def at(i):
            return [
                np.mean(err[:, i] ** 2) ** 0.5,
                np.mean(sd[:, i] ** 2) ** 0.5,
                np.mean(abs(err[:, i]) <= norm.ppf(0.95) * sd[:, i]),
            ]

        row = (
            [
                j,
                grp,
                float(np.linalg.norm(arr - theta, axis=1).mean()),
                float(np.linalg.norm(ref - ctrl, axis=1).mean()),
            ]
            + at(16)
            + at(32)
            + at(msk)
        )
        results.append(row)
        curves.extend([[j, grp, i * 0.02 / 32] + at(i) for i in range(33)])
        print(row)


def write(name, header, data):
    with (out / name).open("w", newline="") as fp:
        writer = csv.writer(fp, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(data)


labels = ["rmse", "rms_sd", "picp90"]
write(
    "metrics.csv",
    ["seed_index", "method", "distance_to_map", "paired_distance"]
    + [b + "_" + q for b in ["t010", "t020", "extrap"] for q in labels],
    results,
)
write("curves.csv", ["seed_index", "method", "t"] + labels, curves)
