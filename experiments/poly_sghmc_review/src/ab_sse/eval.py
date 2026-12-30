import json
import pickle
from pathlib import Path

import full_sghmc_demo_poly as m
import numpy as np
from scipy.stats import norm

root = Path("../ab_sse")
with open("teacher_poly_params.pkl", "rb") as f:
    m.FEATP, bp, tp = pickle.load(f)
_, m.UNF = m.ravel_pytree(m.prune(bp, tp, 50))
assert m.jax.default_backend() == "gpu"


def norm2(a):
    return float(np.linalg.norm(a.astype("float64")))


def rel(x, y):
    return norm2(x - y) / norm2(y)


def compare(p, q):
    return dict(
        relL2=rel(q, p), maxabs=float(abs(p - q).max()), mae=float(abs(p - q).mean())
    )


def metrics(t, y, mu, sd):
    masks = dict(
        all=t >= 0,
        inside=t <= 0.009,
        border=(t > 0.009) & (t <= 0.011),
        extrap=t > 0.011,
    )

    def one(i):
        a, b, s = mu[i], y[i], sd[i]
        return dict(
            relL2=rel(a, b),
            PICP90=float(np.mean(abs(a - b) <= norm.ppf(0.95) * s)),
            PICP95=float(np.mean(abs(a - b) <= norm.ppf(0.975) * s)),
            mean_sd=float(s.mean()),
        )

    return {k: one(i) for k, i in masks.items()}


rows = {n: m.build_eval_rows(n)[:2] for n in [8, 50]}
for j in range(1, 5):
    p = root / f"pair{j}"
    result = json.load(open(p / "check.json"))
    assert len(set(result["sha256_keys_and_noise"])) == 1
    d = np.loadtxt(p / "difference.csv", skiprows=1, delimiter=",")
    result["trajectory"] = {
        k: dict(
            max=float(c.max()),
            median=float(np.median(c)),
            final=float(c[-1]),
            first_nonzero=int(np.flatnonzero(c)[0] + 1) if c.any() else None,
        )
        for k, c in zip(["theta_norm_diff", "grad_rel_diff", "max_coord_diff"], d.T)
    }
    fields = {}
    samples = {}
    for name in "AB":
        z = np.load(p / (name + ".npz"))
        q = z["trace"]
        assert q.shape == (2400, 6)
        s = samples[name] = z["samples"]
        assert s.shape == (160, 45500)
        r = result[name] = dict(
            raw_min=float(q[:, 0].min()),
            raw_max=float(q[:, 0].max()),
            clip_count=int(q[:, 4].sum()),
            clipped_min=float(q[:, 1].min()),
            clipped_max=float(q[:, 1].max()),
            max_same_state_rel=float(q[:, 3].max()),
            alt_min=float(q[:, 5].min()),
            end_displacement=float(q[-1, 2]),
        )
        for n, (ev, y) in rows.items():
            mu, sd = m.posterior_predict(s, ev)
            assert np.isfinite(mu).all() and np.isfinite(sd).all()
            fields[name + str(n) + "mu"] = mu
            fields[name + str(n) + "sd"] = sd
            r[str(n)] = metrics(ev["t"], y, mu, sd)
    np.savez(p / "predictions.npz", **fields)
    result["pred_diffs"] = {
        key: compare(fields["A" + key], fields["B" + key])
        for key in ["8mu", "8sd", "50mu", "50sd"]
    }
    result["sample_relative_to_MAP_disp"] = norm2(samples["A"] - samples["B"]) / norm2(
        samples["A"] - np.load("out/map.npy")
    )
    assert np.allclose(
        np.linalg.norm(samples["A"] - samples["B"], axis=1), d[800::10, 0], atol=1e-7
    )
    if j == 1:
        prev = np.load("out/fields50.npz")
        print("original 50 replay", compare(prev["mu"], fields["A50mu"]))
    print(
        j,
        result["trajectory"],
        result["pred_diffs"],
        result["A"]["50"]["all"],
        result["B"]["50"]["all"],
    )
    json.dump(result, open(p / "metrics.json", "w"), indent=2)
