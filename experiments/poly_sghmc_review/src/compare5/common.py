import json
import pickle
from pathlib import Path
from time import perf_counter as now

import full_sghmc_demo_poly as m
import jax
import jax.numpy as jnp
import numpy as np
from jax import random as jr

root = Path("../compare5")
m.NKD_SEEDS = 250
m.N_RES = 100000
m.BATCH_KD = m.BATCH_RES = 20000
m.SIGK2 = m.SIGR2 = 0.05
m.TEMP = 0.01
m.ETA0 = 2e-6
m.VFIX = 0.1
m.GCAP_OVERRIDE = 300.0
m.SSE_N = 184500.0
theta = np.load("out/map.npy")
assert theta.shape == (45500,) and jax.default_backend() == "gpu"


def init(fresh=False):
    with open("teacher_poly_params.pkl", "rb") as f:
        m.FEATP, bp, tp = pickle.load(f)
    x0, m.UNF = m.ravel_pytree(m.prune(bp, tp, 50))
    m.CENTER = jnp.asarray(theta)
    if fresh:
        m.KD_G, m.RES_G = m.build_data()
    else:
        m.KD_G, m.RES_G = [dict(np.load(root / (k + ".npz"))) for k in ("kd", "res")]
    assert len(m.KD_G["u"]) == 184500 and len(m.RES_G["u"]) == 100000
    return x0.block_until_ready()


def batch(key):
    key, k1, k2 = jr.split(key, 3)
    return (
        key,
        jr.choice(k1, 184500, (20000,), replace=False),
        jr.choice(k2, 100000, (20000,), replace=False),
    )


def sync():
    jax.effects_barrier()
    jnp.array(1).block_until_ready()


if __name__ == "__main__":
    t = now()
    x = init(True)
    setup = now() - t
    print("setup", setup)
    for k, obj in [("kd", m.KD_G), ("res", m.RES_G)]:
        np.savez(root / (k + ".npz"), **obj)
    print("cached")
    t = now()
    check = m.adam_map(x, steps=5000, maploss="train")
    elapsed = now() - t
    info = dict(
        setup_s=setup, map_s=elapsed, MAP_maxdiff=float(abs(check - theta).max())
    )
    print(info)
    json.dump(info, open(root / "shared.json", "w"), indent=2)
