import json
import pickle

import full_sghmc_demo_poly as m
import matplotlib.pyplot as plt
import numpy as np
import scipy.stats as st

with open("teacher_poly_params.pkl", "rb") as f:
    m.FEATP, bp, tp = pickle.load(f)
_, m.UNF = m.ravel_pytree(m.prune(bp, tp, 50))
ev, y, _ = m.build_eval_rows(50)
t, x = ev["t"], ev["x"]
align = np.load("aligned_truth.npy").ravel()
a = np.load("out/fullsghmc_poly_result.npz")
theta = np.load("out/map.npy")
draws = a["samples"]
assert draws.shape == (160, 45500) and np.isfinite(draws).all()
assert np.array_equal(y[: 8 * 1089], a["truth"])
pred = m.jit(
    lambda p: m.vmap(m.student_op, in_axes=(None, None, 0, 0, 0, 0))(
        m.UNF(p),
        m.jnp.array([-1.0, -1.0]),
        *[m.jnp.asarray(ev[k]) for k in ("u", "t", "x", "w")],
    )
)
mp = np.asarray(pred(theta))
X = np.stack([np.asarray(pred(p)) for p in draws])
mu = np.add.accumulate(X, axis=0)[-1] / 160
sd = np.maximum(np.add.accumulate(X * X, axis=0)[-1] / 160 - mu**2, 0.0) ** 0.5
center = X.mean(0, dtype="float64")
sdev = X.std(0, dtype="float64")
np.savez(
    "out/fields50.npz",
    mu=mu,
    sd=sd,
    map=mp,
    truth=y,
    t=t,
    x=x,
    stable_sd=sdev,
    stable_mu=center,
)
print(
    "max mu/sd discrepancy vs script",
    abs(mu[:8712] - a["mu"]).max(),
    abs(sd[:8712] - a["sd"]).max(),
)


def rel(p, q):
    return float(np.linalg.norm(p - q) / np.linalg.norm(q))


def report(n, q, u, s, interior=False):
    sel = np.arange(len(t)) < n * 1089
    if interior:
        sel &= (x > 0) & (x < 2) & (t > 0)

    def group(mask):
        i = sel & mask
        e = abs(u[i] - q[i])
        return dict(
            N=int(i.sum()),
            MAP=rel(mp[i], q[i]),
            sgHMC=rel(u[i], q[i]),
            PICP90=float((e <= st.norm.ppf(0.95) * s[i]).mean()),
            PICP95=float((e <= st.norm.ppf(0.975) * s[i]).mean()),
            mean_sd=float(s[i].mean()),
        )

    return {
        k: group(mask)
        for k, mask in zip(
            ["all", "in", "bound", "extrap"],
            [t >= 0, t <= 0.009, (t > 0.009) & (t <= 0.011), t > 0.011],
        )
    }


metrics = {}
for n in [8, 50]:
    metrics["script" + str(n)] = report(n, y, mu, sd)
    metrics["aligned" + str(n)] = report(n, align, center, sdev)
    metrics["interior" + str(n)] = report(n, align, center, sdev, True)
    print(n, metrics["script" + str(n)])
orig_mp = mp
for count in [8, 50]:
    e, yy, _ = m.build_eval_rows(count)
    mm, _ = m.posterior_predict([theta], e)
    uu, ss = m.posterior_predict(draws, e)
    if count == 8:
        print("8 replay", abs(uu - a["mu"]).max(), abs(ss - a["sd"]).max())
        assert np.allclose(uu, a["mu"], atol=1e-5)

    def pad(z):
        return np.pad(z, (0, (50 - count) * 1089))

    mp = pad(mm)
    metrics["raw" + str(count)] = report(count, y, pad(uu), pad(ss))
    metrics["time_only" + str(count)] = report(count, align, pad(uu), pad(ss))
mp = orig_mp
metrics["stable_only50"] = report(50, y, center, sdev)
metrics["script8_from50"] = metrics.pop("script8")


def err(p):
    return ((p.astype(float) - y) ** 2).reshape(50, -1).sum(1)


idx = np.random.default_rng(57).integers(0, 50, (10000, 50))


def pooled(p):
    return (err(p)[idx].sum(1) / err(np.zeros_like(y))[idx].sum(1)) ** 0.5


metrics["paired_bootstrap_delta_95"] = np.quantile(
    pooled(mu) - pooled(mp), [0.025, 0.975]
).tolist()
metrics["improved_IC_count"] = int((err(mu) < err(mp)).sum())
json.dump(metrics, open("out/metrics.json", "w"), indent=2)
fig, ax = plt.subplots(1, 3, figsize=(12, 3.6), layout="constrained")
ts = np.linspace(0, 0.02, 33)
for p, label, color in [(mp, "MAP", "#646b77"), (center, "sgHMC", "#006f76")]:
    ax[0].plot(
        ts,
        np.sqrt(np.mean((p - align).reshape(50, 33, 33) ** 2, axis=(0, 2))),
        label=label,
        color=color,
    )
ax[0].legend(frameon=False)
ax[1].plot(ts, sdev.reshape(50, 33, 33).mean((0, 2)), color="#006f76")
for prob, clr in [(0.9, "#00757a"), (0.95, "#b34a32")]:
    cover = (abs(center - align) <= st.norm.ppf(0.5 + prob / 2) * sdev).reshape(
        50, 33, 33
    )[:, 1:, 1:-1]
    ax[2].plot(ts[1:], cover.mean((0, 2)), label=f"{prob:.0%}", color=clr)
    ax[2].axhline(prob, ls=":", color=clr)
ax[2].legend(frameon=False, loc="lower right")
for z, title in zip(ax, ["Field RMSE", "Mean predictive SD", "Interior coverage"]):
    z.set(title=title, xlabel="Time", xticks=[0, 0.005, 0.01, 0.015, 0.02])
    z.axvspan(0.01, 0.02, color="#dae7ec", alpha=0.45)
    z.spines[["top", "right"]].set_visible(False)
fig.suptitle("Independent test  /  50 initial conditions  /  time-aligned reference")
fig.savefig("out/field_check.png", dpi=185)
