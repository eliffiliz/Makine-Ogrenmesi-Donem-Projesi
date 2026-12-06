"""Üç veri setini ortak biçime getirir: X (örnek x öznitelik, float), y (ALL=0 / AML=1),
meta (dict: prep türü, öznitelik adları, Golub için eğitim/test işareti)."""
import numpy as np
import pandas as pd

from . import config


def load_golub_all72():
    from .data_loading import load_golub
    Xtr, ytr, Xte, yte = load_golub()
    X = pd.concat([Xtr, Xte])
    y = pd.concat([ytr, yte]).to_numpy()
    is_train = np.r_[np.ones(len(Xtr), bool), np.zeros(len(Xte), bool)]
    keep = ~X.columns.str.startswith("AFFX-")          # 58 kontrol probu çıkar -> 7.071
    X = X.loc[:, keep]
    return X.to_numpy(np.float64), y, {"prep": "affy", "features": np.array(X.columns), "is_train": is_train}


def load_armstrong_binary():
    from .armstrong_loading import load_armstrong
    X, y = load_armstrong(drop_controls=True)
    yb = (y.to_numpy() == "AML").astype(int)           # ALL + MLL = 0 (44), AML = 1 (28)
    return X.to_numpy(np.float64), yb, {"prep": "affy", "features": np.array(X.columns), "is_train": None}


def load_mile():
    d = config.DATA_DIR / "mile"
    X = np.load(d / "mile_expr_all_aml.npy")
    probes = np.array((d / "mile_probes.txt").read_text(encoding="utf-8").split("\n"))
    meta = pd.read_csv(d / "mile_samples.csv")
    y = meta["label"].to_numpy(int)
    ok = ~np.isnan(X).all(axis=0)                      # 45 prob tüm örneklerde NaN
    X, probes = X[:, ok], probes[ok]
    assert not np.isnan(X).any(), "Beklenmeyen NaN"
    return X, y, {"prep": "mile", "features": probes, "is_train": None, "sample_type": meta["sample_type"].to_numpy()}


LOADERS = {"golub": load_golub_all72, "armstrong": load_armstrong_binary, "mile": load_mile}


def load(name):
    return LOADERS[name]()
