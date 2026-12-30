import os

import full_sghmc_demo_poly as m
import numpy as np

assert m.jax.default_backend() == "gpu"
m.OUT_DIR = os.path.abspath("out")
adam, chain = m.adam_map, m.sghmc_chain


def save_map(*args, **kwargs):
    theta = adam(*args, **kwargs)
    np.save("out/map.npy", theta)
    return theta


def save_chain(*args, **kwargs):
    result = chain(*args, **kwargs)
    np.save("out/samples.npy", result[0])
    return result


m.adam_map, m.sghmc_chain = save_map, save_chain
m.main()
