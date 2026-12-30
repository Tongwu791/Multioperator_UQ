"""Stochastic tempered ensemble Kalman inversion. Rows are ensemble members."""

from common import batch, init, jax, jnp, jr, json, m, now, np, root, sync, theta
from jax.experimental import enable_x64

init()
N = 160
stages = 15
gamma = stages * m.TEMP * 20000 / (2 * m.SSE_N)


# Residual vector [sqrt(10) * (u - teacher), PDE residual]. Observation is zero.
def row(x, ki, ri):
    def residual(d, idx, f):
        u, y, w, ab, s = [jnp.asarray(d[k])[idx] for k in ["u", "y", "w", "ab", "s"]]
        return (
            jax.vmap(f, in_axes=(None, 0, 0, 0, 0, 0))(
                m.UNF(x), ab, u, y[:, 0], y[:, 1], w
            )
            - s
        )

    return jnp.concatenate(
        (
            jnp.sqrt(10.0) * residual(m.KD_G, ki, m.student_op),
            residual(m.RES_G, ri, m.res_row),
        )
    )


@jax.jit
def forward(x, ki, ri):
    # Vectorize across the ensemble in chunks to limit memory.
    return jax.lax.map(
        lambda a: jax.vmap(row, in_axes=(0, None, None))(a, ki, ri),
        x.reshape(10, 16, -1),
    ).reshape(N, -1)


@jax.jit
def kalman(x, f, z):
    x = x.astype("float64")
    f = f.astype("float64")
    z = z.astype("float64")
    a = x - x.mean(0)
    b = f - f.mean(0)
    H = b @ b.T + (N - 1) * gamma * jnp.eye(N)
    rhs = b @ (jnp.sqrt(gamma) * z - f).T
    c = jax.scipy.linalg.solve(H, rhs, assume_a="pos")
    return (x + c.T @ a).astype("float32"), jnp.linalg.norm(
        H @ c - rhs
    ) / jnp.linalg.norm(rhs)


def solve(j, steps):
    key, _ = jr.split(jr.PRNGKey(11 + j))
    k = jr.PRNGKey(4000 + j)
    k, h = jr.split(k)
    x = m.CENTER[None] + np.sqrt(m.TEMP / m.LAMC) * jr.normal(h, (N, len(theta)))
    logs = []
    for i in range(steps):
        key, ki, ri = batch(key)
        f = forward(x, ki, ri)
        k, h = jr.split(k)
        z = jr.normal(h, (N, 40000))
        with enable_x64():
            x, err = kalman(x, f, z)
        logs.append((float(jnp.mean(f * f) * 2), float(err)))
    return np.asarray(x), np.array(logs)


q, ki, ri = batch(jr.PRNGKey(88))
r = row(m.CENTER, ki, ri)
e = float(m.make_energy()[1](m.CENTER, ki, ri))
print("energy consistency", float(jnp.mean(r * r) * 2), e, "variance", gamma)
assert np.isclose(float(jnp.mean(r * r) * 2), e, rtol=1e-4)
solve(0, 2)
sync()
print("warm complete")
for j in range(4):
    t = now()
    out, log = solve(j, stages)
    sync()
    dt = now() - t
    assert np.isfinite(out).all() and np.isfinite(log).all() and log[:, 1].max() < 1e-5
    print(
        j,
        "s",
        dt,
        "energy start/end",
        log[0, 0],
        log[-1, 0],
        "solve residual",
        log[:, 1].max(),
    )
    np.save(root / f"EKI_{j}.npy", out)
    json.dump(
        dict(seconds=dt, gamma=gamma, diagnostics=log.tolist()),
        open(root / f"EKI_{j}.json", "w"),
    )
