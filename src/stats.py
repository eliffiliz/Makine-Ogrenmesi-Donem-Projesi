"""Özetleme ve istatistiksel karşılaştırma (küçük örneklemde tekrarlı CV için düzeltilmiş testler)."""
import itertools

import numpy as np
import pandas as pd
from scipy import stats

METRICS = ["accuracy", "balanced_accuracy", "precision", "recall", "specificity", "f1", "roc_auc"]


def summarize(df, group=("model",), metrics=METRICS):
    """Tohum başına kat ortalaması alınır; ortalama ve %95 GA tohumlar arası t dağılımıyla hesaplanır.
    `_std`: tüm dış katların (tohum x kat) değerlerinin standart sapması."""
    g = list(group)
    per_seed = df.groupby(g + ["seed"])[list(metrics)].mean().reset_index()
    fold_std = df.groupby(g)[list(metrics)].std(ddof=1)
    out = []
    for key, sub in per_seed.groupby(g):
        key = key if isinstance(key, tuple) else (key,)
        row = dict(zip(g, key))
        n = len(sub)
        fs = fold_std.loc[key if len(key) > 1 else key[0]]
        for m in metrics:
            v = sub[m].to_numpy()
            sd = v.std(ddof=1) if n > 1 else np.nan
            h = stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n) if n > 1 else np.nan
            row[f"{m}_mean"], row[f"{m}_ci95"], row[f"{m}_std"] = v.mean(), h, fs[m]
        row["n_seeds"] = n
        out.append(row)
    return pd.DataFrame(out)


def nadeau_bengio(d, n_train, n_test):
    """Düzeltilmiş tekrarlı örnekleme t-testi (Nadeau ve Bengio, 2003): d = eşleşmiş farklar (J adet)."""
    d = np.asarray(d, float)
    J = len(d)
    var = d.var(ddof=1)
    if var == 0:
        return 0.0, 1.0
    t = d.mean() / np.sqrt((1.0 / J + n_test / n_train) * var)
    return t, 2 * stats.t.sf(abs(t), J - 1)


def holm(pvals):
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (len(p) - rank) * p[i])
        adj[i] = min(1.0, run)
    return adj


def pairwise_models(df, metric="balanced_accuracy", models=None):
    """Aynı (tohum, kat) çiftleri üzerinden modeller arası eşleştirilmiş, düzeltilmiş t-testi + Holm."""
    models = models or sorted(df["model"].unique())
    piv = df.pivot_table(index=["seed", "fold"], columns="model", values=metric)
    n_test = float(df["n_test"].iloc[0])
    n_train = float(df["n_train"].iloc[0])
    rows = []
    for a, b in itertools.combinations(models, 2):
        d = (piv[a] - piv[b]).to_numpy()
        t, p = nadeau_bengio(d, n_train, n_test)
        rows.append({"A": a, "B": b, "mean_diff(A-B)": d.mean(), "t": t, "p": p})
    res = pd.DataFrame(rows)
    if len(res):
        res["p_holm"] = holm(res["p"].to_numpy())
    return res


def leak_inflation(df, metric="balanced_accuracy"):
    """Sızıntılı - sızıntısız (aynı model, k, tohum, kat); düzeltilmiş t-testiyle."""
    piv = df.pivot_table(index=["model", "k", "seed", "fold"], columns="protocol", values=metric).reset_index()
    piv["inflation"] = piv["leaky"] - piv["leak_free"]
    n_test = float(df["n_test"].iloc[0]) if "n_test" in df else np.nan
    rows = []
    for (m, k), sub in piv.groupby(["model", "k"]):
        d = sub["inflation"].to_numpy()
        n_tr = (n_test * 4) if np.isfinite(n_test) else 1.0   # 5 kat: eğitim = 4 x test
        t, p = nadeau_bengio(d, n_tr, n_test if np.isfinite(n_test) else 1.0)
        rows.append({"model": m, "k": k, "leak_free": sub["leak_free"].mean(), "leaky": sub["leaky"].mean(),
                     "inflation": d.mean(), "t": t, "p": p})
    return pd.DataFrame(rows)
