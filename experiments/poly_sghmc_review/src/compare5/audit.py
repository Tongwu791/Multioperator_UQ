"""Secondary precision check using double-precision centered prediction moments."""

from common import init, jax, jnp, json, m, np, root
from scipy.stats import norm

init()
ev, y, _ = m.build_eval_rows(50)
u, t, x, w = (jnp.asarray(ev[k]) for k in ("u", "t", "x", "w"))
mask = (ev["x"] > 0) & (ev["x"] < 2) & (ev["t"] > 0)
truth = np.load("aligned_truth.npy").ravel()
f = jax.jit(
    lambda p: jax.vmap(m.student_op, in_axes=(None, None, 0, 0, 0, 0))(
        m.UNF(p), jnp.array([-1.0, -1.0]), u, t, x, w
    )
)
a = []
for r in json.load(open(root / "results.json")):
    name, j = r["method"], r["seed"]
    draws = np.load(root / f"{name}_{j}.npy")
    v = np.stack([np.asarray(f(p)) for p in draws])
    mu = v.mean(0, dtype=float)
    sd = v.std(0, dtype=float)
    rel = float(np.linalg.norm(mu - y) / np.linalg.norm(y.astype(float)))
    assert abs(rel - r["all"]["rel"]) < 1e-5
    rec = dict(
        method=name,
        seed=j,
        rel_aligned=float(np.linalg.norm(mu - truth) / np.linalg.norm(truth)),
        interior_sd=float(sd[mask].mean()),
        interior_picp90=float(
            (abs(mu[mask] - truth[mask]) <= norm.ppf(0.95) * sd[mask]).mean()
        ),
        sd_all=float(sd.mean()),
        stable_picp90_all=float((abs(mu - y) <= norm.ppf(0.95) * sd).mean()),
    )
    a.append(rec)
    print(rec)
assert len(a) == 20
json.dump(a, open(root / "audit.json", "w"), indent=2)
