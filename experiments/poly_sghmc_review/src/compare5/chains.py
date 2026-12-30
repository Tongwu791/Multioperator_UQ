from common import batch, init, jax, jnp, jr, json, m, now, np, root, sync, theta

init()
grad = jax.jit(jax.grad(m.make_energy()[1]))


def solve(name, j, steps, *, sse=184500.0, double=False, observe=None):
    key, _ = jr.split(jr.PRNGKey(11 + j))
    rng = np.random.default_rng(1000 + j)
    x = theta.copy()
    v = np.zeros_like(x)
    draws = []
    gn = []
    eta = m.ETA0
    alpha = 1.0 - m.MOMENTUM
    scale = np.sqrt(2.0 * eta * (alpha - 0.5 * m.VFIX * eta)) * np.sqrt(m.TEMP)
    for i in range(steps):
        key, ki, ri = batch(key)
        raw = np.asarray(grad(jnp.asarray(x), ki, ri), np.float32)
        g = (raw.astype(np.float64) if double else raw) * sse
        n = np.linalg.norm(g)
        gn.append(n)
        if n > 300.0:
            g = g * (300.0 / n)
        lik = g.astype(np.float32, copy=False)
        g = lik + m.LAMC * (x - theta)
        z = rng.normal(size=x.size).astype(np.float32)
        if name == "sgHMC":
            v = m.MOMENTUM * v - eta * g + scale * z
            x = np.asarray(jnp.asarray(x + v))
        else:
            h = eta / (1.0 + i / 1000.0) ** 0.35
            if name == "pSGLD":
                v = 0.99 * v + 0.01 * g * g
                M = 1.0 / (np.sqrt(v) + 0.1)
            else:
                M = 1.0
            x = (x - h * (M * g) + np.sqrt(2.0 * h * m.TEMP * M) * z).astype(np.float32)
        if observe is not None:
            observe(i, raw, n, lik, x, z, ki, ri)
        if i >= 800 and (i - 800) % 10 == 0:
            draws.append(x.copy())
    return np.array(draws), np.array(gn)


if __name__ == "__main__":
    names = ["sgHMC", "SGLD", "pSGLD"]
    for k in names:
        solve(k, 0, 5)
    sync()
    print("warm complete")
    for j in range(4):
        for name in names[j % 3 :] + names[: j % 3]:
            t = now()
            samples, g = solve(name, j, 2400)
            sync()
            dt = now() - t
            assert samples.shape == (160, 45500) and np.isfinite(samples).all()
            extra = {}
            if name == "sgHMC":
                if j:
                    np.savez(f"out/extra{j}.npz", samples=samples, gn=g)
                else:
                    extra["previous_maxdiff"] = float(
                        abs(samples - np.load("out/samples.npy")).max()
                    )
            tag = root / f"{name}_{j}"
            print(
                name,
                j,
                "s",
                dt,
                "preclip min",
                g.min(),
                "distance",
                np.linalg.norm(samples[-1] - theta),
                extra,
            )
            np.save(tag.with_suffix(".npy"), samples)
            json.dump(
                dict(seconds=dt, clip_count=int((g > 300).sum()), **extra),
                open(tag.with_suffix(".json"), "w"),
            )
