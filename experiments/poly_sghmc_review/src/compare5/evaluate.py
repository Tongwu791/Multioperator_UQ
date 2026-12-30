from common import init, jax, jnp, json, m, now, np, root, theta
from scipy.stats import norm

init()
ev, y, _ = m.build_eval_rows(50)
t = ev["t"]
ab = jnp.array([-1.0, -1.0], dtype=jnp.float32)
uA, tA, xA, wA = (jnp.asarray(ev[k]) for k in ("u", "t", "x", "w"))
pred = jax.jit(
    lambda xv: jax.vmap(
        lambda u, t, x, w: m.student_op(m.UNF(xv), ab, u, t, x, w), in_axes=(0, 0, 0, 0)
    )(uA, tA, xA, wA)
)


def predict(ensemble):
    mu = sq = None
    for xv in ensemble:
        p = np.asarray(pred(jnp.asarray(xv, jnp.float32)), np.float32)
        mu = p if mu is None else mu + p
        sq = p * p if sq is None else sq + p * p
    n = len(ensemble)
    return mu / n, np.sqrt(np.maximum(sq / n - (mu / n) ** 2, 0.0))


def metrics(mu, sd):
    def band(i):
        err = mu[i].astype(float) - y[i]
        return dict(
            rel=float(np.linalg.norm(err) / np.linalg.norm(y[i].astype(float))),
            rmse=float(np.sqrt(np.mean(err**2))),
            picp90=float(np.mean(abs(err) <= norm.ppf(0.95) * sd[i])),
            picp95=float(np.mean(abs(err) <= norm.ppf(0.975) * sd[i])),
            sd=float(sd[i].mean()),
        )

    return {
        k: band(i)
        for k, i in dict(
            all=t >= 0,
            inside=t <= 0.009,
            border=(t > 0.009) & (t <= 0.011),
            extrap=t > 0.011,
        ).items()
    }


predict([theta] * 10)
mu0, _ = predict([theta])
json.dump(
    {
        k: {i: x for i, x in d.items() if i in ["rel", "rmse"]}
        for k, d in metrics(mu0, np.zeros_like(mu0)).items()
    },
    open(root / "map_errors.json", "w"),
)
names = ["sgHMC", "SGLD", "pSGLD", "Dropout", "EKI"]
rows = []
for j in range(4):
    for name in names:
        tag = root / f"{name}_{j}"
        meta = json.load(open(tag.with_suffix(".json")))
        X = np.load(tag.with_suffix(".npy"))
        assert X.shape == (160, 45500) and np.isfinite(X).all()
        predict(X[:3])
        times = []
        for _ in range(3):
            start = now()
            mu, sd = predict(X)
            times.append(now() - start)
        assert np.isfinite(mu).all() and np.isfinite(sd).all()
        if name == "sgHMC" and j == 0:
            a = np.load("out/fields50.npz")
            print(
                "replay mean/sd maxabs",
                abs(mu - a["mu"]).max(),
                abs(sd - a["sd"]).max(),
            )
            assert np.array_equal(mu, a["mu"]) and np.array_equal(sd, a["sd"])
        record = dict(
            method=name,
            seed=j,
            seconds=meta["seconds"],
            pred_seconds=float(np.median(times)),
            times=times,
            **metrics(mu, sd),
        )
        rows.append(record)
        np.savez(root / f"fields_{name}_{j}.npz", mu=mu, sd=sd)
        print(
            name,
            j,
            "errors",
            record["all"],
            record["extrap"]["rel"],
            "times",
            meta["seconds"],
            times,
        )
        json.dump(rows, open(root / "results.json", "w"), indent=2)
print("ALL FINISHED")
