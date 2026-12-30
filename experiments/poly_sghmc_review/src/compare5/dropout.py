from common import batch, init, jax, jnp, jr, json, m, now, np, root, sync, theta

init()
keep = 0.95


def output(p, ab, u, t, x, w, mask):
    bp, tp = p
    G = jnp.sum(m.FE(m.FEATP, ab) * m.BR(bp, u) * m.TR(tp, jnp.stack([t, x])) * mask)
    return m.ansatz(G, t, x, w)


def resid(p, ab, u, t, x, w, mask):
    args = (p, ab, u, t, x, w, mask)
    s = output(*args)
    return (
        jax.grad(output, 3)(*args) - jax.grad(jax.grad(output, 4), 4)(*args) - s * s - s
    )


def loss(x, ki, ri, key):
    def mse(d, idx, f, key):
        u, y, w, ab, s = [jnp.asarray(d[k])[idx] for k in ["u", "y", "w", "ab", "s"]]
        mask = jr.bernoulli(key, keep, (20000, 100)).astype(jnp.float32) / keep
        pred = jax.vmap(f, in_axes=(None, 0, 0, 0, 0, 0, 0))(
            m.UNF(x), ab, u, y[:, 0], y[:, 1], w, mask
        )
        return jnp.mean((pred - s) ** 2)

    a, b = jr.split(key)
    return 10.0 * mse(m.KD_G, ki, output, a) + mse(m.RES_G, ri, resid, b)


@jax.jit
def step(x, v, r, i, ki, ri, mask):
    val, g = jax.value_and_grad(loss)(x, ki, ri, mask)
    v = 0.9 * v + 0.1 * g
    r = 0.999 * r + 0.001 * g * g
    return (
        x - 1e-5 * (v / (1.0 - 0.9**i)) / (jnp.sqrt(r / (1.0 - 0.999**i)) + 1e-8),
        v,
        r,
        val,
    )


def fit(j, steps):
    key, _ = jr.split(jr.PRNGKey(11 + j))
    mask = jr.PRNGKey(2000 + j)
    x = jnp.asarray(theta)
    v = r = jnp.zeros_like(x)
    for i in range(steps):
        key, ki, ri = batch(key)
        mask, b = jr.split(mask)
        x, v, r, val = step(x, v, r, i + 1, ki, ri, b)
    return np.asarray(x), float(val)


def sample(x, j):
    # A single function draw shares the 100 latent-coordinate gates over all inputs.
    bp, tp = jax.tree_util.tree_map(np.asarray, m.UNF(jnp.asarray(x)))
    W, b = bp[-1]
    masks = (np.random.default_rng(3000 + j).random((160, 100)) < keep).astype(
        "float32"
    ) / keep
    arr = np.tile(x, (160, 1))
    start = sum(w.size + bb.size for w, bb in bp[:-1])
    arr[:, start : start + W.size] = (W[None, :, :] * masks[:, None, :]).reshape(
        160, -1
    )
    arr[:, start + W.size : start + W.size + 100] = b * masks
    return arr, masks


fit(0, 4)
sample(theta, 0)
sync()
print("warm complete")
for j in range(4):
    t = now()
    x, val = fit(j, 2400)
    draws, masks = sample(x, j)
    sync()
    dt = now() - t
    assert np.isfinite(draws).all()
    bp, tp = m.UNF(jnp.asarray(x))
    bp2, tp2 = m.UNF(jnp.asarray(draws[0]))
    assert np.array_equal(bp2[-1][0], np.asarray(bp[-1][0]) * masks[0])
    assert np.array_equal(bp2[-1][1], np.asarray(bp[-1][1]) * masks[0])
    args = (
        jnp.array([-1.0, -1.0]),
        jnp.asarray(m.KD_G["u"][0]),
        0.014,
        0.73,
        jnp.asarray(m.KD_G["w"][0]),
    )
    diff = float(
        abs(output((bp, tp), *args, masks[0]) - m.student_op((bp2, tp2), *args))
    )
    assert diff < 1e-4
    print(j, "s", dt, "last loss", val, "mask prediction check", diff)
    np.save(root / f"Dropout_{j}.npy", draws)
    np.savez(root / f"masks{j}.npz", x=x, masks=masks)
    json.dump(
        dict(seconds=dt, last_loss=val, mask_diff=diff),
        open(root / f"Dropout_{j}.json", "w"),
    )
