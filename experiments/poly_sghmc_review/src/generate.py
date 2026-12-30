"""Independent test data, block 0 only. Not the authors' MATLAB data."""

import json
import os

import numpy as np
from scipy.fft import dst, idst
from scipy.io import savemat

w = np.random.default_rng(20261230).uniform(-1, 1, (50, 4))


def solve(n, steps):
    # Strang splitting. Heat half-steps on u-1, reaction RK4 on interior.
    h = 0.02 / steps
    x = np.linspace(0, 2, n + 1)[1:-1]
    f = np.sin(x)
    heat = np.exp(-h / 2 * (np.pi * np.arange(1, n) / 2) ** 2)

    def diffuse(u):
        return 1 + idst(dst(u - 1, type=1) * heat, type=1)

    def R(u):
        return u * u + u + f

    u = 1 + w @ np.sin(np.outer([1, 2, 4, 6], np.pi * x))
    out = np.ones((50, 545, 161))

    def store(i):
        out[:, i, 1:-1] = u[:, n // 160 - 1 :: n // 160]

    store(0)
    for i in range(1, steps + 1):
        v = diffuse(u)
        a = R(v)
        b = R(v + h * a / 2)
        c = R(v + h * b / 2)
        d = R(v + h * c)
        u = diffuse(v + h / 6 * (a + 2 * b + 2 * c + d))
        if i % (steps // 544) == 0:
            store(i // (steps // 544))
    return out


coarse = solve(320, 544)
fine = solve(640, 1088)
info = dict(
    seed=20261230,
    grid_refinement_relL2=float(np.linalg.norm(coarse - fine) / np.linalg.norm(fine)),
    max_abs=float(abs(coarse - fine).max()),
    u_range=[float(fine.min()), float(fine.max())],
)
print(info)
assert info["grid_refinement_relL2"] < 1e-4
json.dump(info, open("independent/grid.json", "w"), indent=2)
np.save("independent/aligned_truth.npy", fine[:, ::17, ::5])
savemat(
    "independent/independent.mat",
    dict(u=fine[:, ::2, :], w=w, seed=20261230, alpha=-1, beta=-1),
)
os.replace("independent/independent.mat", "independent/data_test_poly.mat")
