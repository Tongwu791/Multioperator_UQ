import csv

from common import init, jax, jnp, m, np, root
from scipy.io import loadmat

init()
out = root / "case01"
d = loadmat("data_test_poly.mat")
truth = d["u"][0].astype(float)
w = d["w"][0]
assert truth.shape == (273, 161)
ts = np.linspace(0, 0.02, 273)
xs = np.linspace(0, 2, 161)
t, x = np.meshgrid(ts, xs, indexing="ij")
u0, ww, tt, xx = map(
    lambda a: jnp.asarray(a, dtype=jnp.float32),
    (truth[0, ::4], w, t.ravel(), x.ravel()),
)
# Evaluate every stored time exactly on the independent PDE grid.
f = jax.jit(
    lambda p: jax.vmap(m.student_op, in_axes=(None, None, None, 0, 0, None))(
        m.UNF(p), jnp.array([-1.0, -1.0]), u0, tt, xx, ww
    )
)
names = ["sgHMC", "EKI", "Dropout", "SGLD", "pSGLD"]
outdata = dict(t=ts, x=xs, truth=truth, w=w)
with open(out / "case01_by_run.csv", "w", newline="") as fp:
    writer = csv.writer(fp)
    writer.writerow(["method", "run", "t", "RMSE", "RMS_SD"])
    for name in names:
        errors = []
        uncs = []
        for j in range(4):
            draws = np.load(root / f"{name}_{j}.npy")
            assert draws.shape == (160, 45500)
            preds = np.stack([np.asarray(f(p)) for p in draws]).reshape(160, 273, 161)
            mu = preds.mean(0, dtype=np.float64)
            sd = preds.std(0, dtype=np.float64)
            assert np.isfinite(mu).all() and np.isfinite(sd).all()
            assert abs(mu[0] - truth[0]).max() < 5e-6 and sd[0].max() < 1e-7
            assert abs(mu[:, [0, -1]] - 1).max() < 1e-5
            err = np.sqrt(np.mean((mu - truth) ** 2, axis=1))
            unc = np.sqrt(np.mean(sd**2, axis=1))
            errors.append(err)
            uncs.append(unc)
            writer.writerows((name, j, t0, e0, s0) for t0, e0, s0 in zip(ts, err, unc))
        outdata[name + "_err"] = np.array(errors)
        outdata[name + "_unc"] = np.array(uncs)
        print(name, "times 0,.0025,...,.02")
        print("err", np.mean(errors, 0)[::34])
        print("unc", np.mean(uncs, 0)[::34])
np.savez(out / "case01.npz", **outdata)
with open(out / "case01.csv", "w", newline="") as fp:
    writer = csv.writer(fp)
    writer.writerow(["t"] + [k + q for k in names for q in ["_RMSE", "_RMS_SD"]])
    writer.writerows(
        zip(ts, *[outdata[k + q].mean(0) for k in names for q in ["_err", "_unc"]])
    )
