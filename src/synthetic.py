"""Pipeline testleri için sentetik Affymetrix benzeri veri (gerçek veri olmadan çalışma kontrolü)."""
import numpy as np


def make_affy_like(n=72, p=1500, n_informative=30, effect=1.0, pos_frac=0.35, seed=0):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < pos_frac).astype(int)
    y[:2] = [0, 1]
    base = rng.normal(6.5, 1.2, size=p)                          # log2 düzeyi
    Z = base + rng.normal(0, 0.8, size=(n, p))
    Z[:, :n_informative] += effect * (y[:, None] * 2 - 1) * rng.uniform(0.5, 1.5, n_informative)
    X = 2.0 ** Z + rng.normal(0, 30, size=(n, p))                # ham ölçek, biraz gürültü
    return X, y
