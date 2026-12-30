"""Rank-normalized folded split R-hat over 4 same-MAP chains."""

import json
import pickle

import full_sghmc_demo_poly as m
import numpy as np
import scipy.stats as st
from scipy.special import ndtri

a = np.load("out/fullsghmc_poly_result.npz")
extra = [np.load("out/extra%d.npz" % i) for i in range(1, 4)]
G = np.stack([z["gn"] for z in extra])
A = np.stack([a["samples"]] + [z["samples"] for z in extra])
assert A.shape == (4, 160, 45500) and np.isfinite(A).all()


def rhat(x):
    n = 80
    z = ndtri((st.rankdata(x.reshape(640, -1), axis=0) - 0.375) / 640.25).reshape(
        8, n, -1
    )
    w = z.var(1, ddof=1).mean(0)
    b = z.mean(1).var(0, ddof=1)
    return np.sqrt((n - 1) / n + b / w)


def stats(x):
    result = []
    for i in range(0, x.shape[-1], 1000):
        c = x[:, :, i : i + 1000].astype(float)
        result.append(np.maximum(rhat(c), rhat(abs(c - np.median(c, axis=(0, 1))))))
    v = np.concatenate(result)
    assert np.isfinite(v).all()
    return dict(
        n=len(v),
        median=float(np.median(v)),
        p95=float(np.quantile(v, 0.95)),
        maximum=float(v.max()),
        over_1_01=float((v > 1.01).mean()),
        over_1_1=float((v > 1.1).mean()),
    )


d = dict(
    clip_rate_extra=float((G > 300).mean()),
    gradient_min=float(G.min()),
    gradient_max=float(G.max()),
    main_checkpoints_above_cap=int((a["log_g"] > 300).sum()),
    parameters=stats(A),
)
print(d)
with open("teacher_poly_params.pkl", "rb") as f:
    m.FEATP, bp, tp = pickle.load(f)
_, m.UNF = m.ravel_pytree(m.prune(bp, tp, 50))
ev, y, _ = m.build_eval_rows(50)
pred = m.jit(
    lambda p: m.vmap(m.student_op, in_axes=(None, None, 0, 0, 0, 0))(
        m.UNF(p),
        m.jnp.array([-1.0, -1.0]),
        *[m.jnp.asarray(ev[k]) for k in ("u", "t", "x", "w")],
    )
)


def rel(p, q):
    return float(np.linalg.norm(p - q) / np.linalg.norm(q))


chains = []
interior = (ev["t"] > 0) & (ev["x"] > 0) & (ev["x"] < 2)
d["chain_metrics"] = []
for ar in A:
    x = np.stack([np.asarray(pred(p)) for p in ar])
    chains.append(x[:, interior])
    u = x.mean(0, dtype="float64")
    d["chain_metrics"].append([rel(u[:8712], y[:8712]), rel(u, y)])
d["predictions_interior"] = stats(np.stack(chains))
print(d)
json.dump(d, open("out/diagnostics.json", "w"), indent=2)
