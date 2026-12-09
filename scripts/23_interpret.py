"""Özellik önemi (feature importance) ve yorumlanabilirlik. Üç temel model için (L1-LR, SVM, RF):
 (1) katlar boyunca gen SEÇİM SIKLIĞI, (2) PERMÜTASYON ÖNEMİ (dış test katlarında, balanced accuracy düşüşü),
 (3) modele özgü önem: LR katsayıları (|coef|), RF safsızlık (impurity) önemi, (4) en kararlı genlerin ısı haritası.
Girdi: results/<veri>_nested.csv (+ veri). Çıktı: results/top_genes_<veri>.csv, figures/final_importance_<veri>.pdf,
figures/final_topgenes_heatmap_<veri>.pdf. Isı haritası etiketli, tüm örneklerle çizilen KEŞİFSEL bir görünümdür."""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import annotation, config, datasets, models  # noqa: E402
from src.preprocess import AffyPrep, MilePrep, feature_indices_before_clf  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", choices=["golub", "armstrong", "mile"], required=True)
ap.add_argument("--models", nargs="+", default=["lr_l1", "svm", "rf"], choices=["lr_l1", "lr_l2", "svm", "rf"])
ap.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
ap.add_argument("--top", type=int, default=30)
ap.add_argument("--repeats", type=int, default=10)
ap.add_argument("--synthetic", action="store_true")
ap.add_argument("--results", default=str(config.ROOT / "results"))
ap.add_argument("--figs", default=str(config.FIG_DIR))
a = ap.parse_args()
R, F = Path(a.results), Path(a.figs)
F.mkdir(exist_ok=True, parents=True)
LABEL = {"lr_l1": "L1-LR", "lr_l2": "L2-LR", "svm": "SVM", "rf": "RF"}

if a.synthetic:
    from src.synthetic import make_affy_like
    X, y = make_affy_like()
    meta = {"prep": "affy", "features": np.array([f"g{i}" for i in range(X.shape[1])])}
    info = pd.DataFrame(columns=["symbol", "title"])
else:
    X, y, meta = datasets.load(a.dataset)
    info = annotation.probe_info(a.dataset)
feat, P = meta["features"], X.shape[1]
symbol = lambda p: (info["symbol"].get(p, "") if len(info) else "") or p  # noqa: E731
title = lambda p: (info["title"].get(p, "") if len(info) else "")        # noqa: E731

parts = [pd.read_csv(R / f"{a.dataset}_nested.csv")]
for t in ("bonus", "extra"):
    f = R / f"{a.dataset}_nested_{t}.csv"
    if f.exists():
        parts.append(pd.read_csv(f))
nested = pd.concat(parts, ignore_index=True)
ms = [m for m in a.models if m in set(nested["model"])]

# ---- (1) seçim sıklığı (model başına: genin kaç dış katta kullanıldığı) ----
freq = {}
for m in ms:
    sub = nested[nested.model == m]
    cnt = pd.Series([i for s in sub["selected_idx"].dropna() for i in json.loads(s)]).value_counts()
    freq[m] = cnt / len(sub)
F_ = pd.DataFrame(freq).fillna(0.0)
F_["mean_freq"] = F_[ms].mean(axis=1)
F_ = F_.sort_values("mean_freq", ascending=False)
top_idx = F_.index[: a.top].to_numpy()

# ---- (2)+(3) permütasyon önemi ve modele özgü önem (dış test katları) ----
rng = np.random.default_rng(config.SEED)
perm = {m: {int(j): [] for j in top_idx} for m in ms}
native = {m: np.zeros(P) for m in ms}
nfold = {m: 0 for m in ms}
for seed in a.seeds:
    for fold, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y)):
        for m in ms:
            row = nested[(nested.model == m) & (nested.seed == seed) & (nested.fold == fold)]
            if row.empty:
                continue
            pipe, _ = models.build(m, meta["prep"], seed)
            pipe.set_params(**json.loads(row["best_params"].iloc[0]))
            pipe.fit(X[tr], y[tr])
            clf = pipe.steps[-1][1]
            idx = feature_indices_before_clf(pipe, P)
            if hasattr(clf, "coef_"):
                native[m][idx] += np.abs(np.ravel(clf.coef_))
            elif hasattr(clf, "feature_importances_"):
                native[m][idx] += clf.feature_importances_
            nfold[m] += 1
            base = balanced_accuracy_score(y[te], pipe.predict(X[te]))
            for j in top_idx:
                d = []
                for _ in range(a.repeats):
                    Xp = X[te].copy()
                    Xp[:, j] = rng.permutation(Xp[:, j])
                    d.append(base - balanced_accuracy_score(y[te], pipe.predict(Xp)))
                perm[m][int(j)].append(np.mean(d))

rows = []
for j in top_idx:
    p_ = feat[int(j)]
    r = {"probe": p_, "symbol": symbol(p_), "description": title(p_), "mean_selection_freq": F_.loc[j, "mean_freq"]}
    for m in ms:
        r[f"freq_{m}"] = F_.loc[j, m]
        r[f"perm_{m}"] = np.mean(perm[m][int(j)]) if perm[m][int(j)] else np.nan
        r[f"native_{m}"] = native[m][int(j)] / max(nfold[m], 1)      # LR: ort. |katsayı|; RF: ort. safsızlık önemi
    r["literature_note"] = ""        # elle doldur: Golub 1999 / bilinen lösemi belirteçleri ile karşılaştırma
    rows.append(r)
T = pd.DataFrame(rows)
T.to_csv(R / f"top_genes_{a.dataset}.csv", index=False)
show = ["probe", "symbol", "mean_selection_freq"] + [f"perm_{m}" for m in ms]
print(T[show].head(15).round(3).to_string(index=False))

# ---- şekil: model başına permütasyon önemi (üst 15) ----
fig, axes = plt.subplots(1, len(ms), figsize=(2.9 * len(ms), 3.6), squeeze=False)
for ax, m in zip(axes[0], ms):
    t = T.dropna(subset=[f"perm_{m}"]).sort_values(f"perm_{m}").tail(15)
    sd = {feat[int(j)]: np.std(perm[m][int(j)]) for j in top_idx}
    ax.barh([f"{s}" if s != pr else pr for s, pr in zip(t["symbol"], t["probe"])], t[f"perm_{m}"],
            xerr=[sd[pr] for pr in t["probe"]], capsize=1.5)
    ax.set(xlabel="Δ balanced accuracy", title=f"{LABEL[m]}: permutation importance")
    ax.tick_params(axis="y", labelsize=5)
fig.suptitle(f"{a.dataset}: feature importance (held-out folds)", fontsize=8)
fig.tight_layout()
fig.savefig(F / f"final_importance_{a.dataset}.pdf")
fig.savefig(F / f"final_importance_{a.dataset}.png", dpi=300)
plt.close(fig)

# ---- şekil: modele özgü önem (LR katsayıları, RF safsızlık) ----
nat = [m for m in ms if m in ("lr_l1", "lr_l2", "rf")]
if nat:
    fig, axes = plt.subplots(1, len(nat), figsize=(2.9 * len(nat), 3.6), squeeze=False)
    for ax, m in zip(axes[0], nat):
        t = T.sort_values(f"native_{m}").tail(15)
        ax.barh(t["symbol"], t[f"native_{m}"])
        ax.set(xlabel="mean |coef|" if m.startswith("lr") else "mean impurity importance", title=f"{LABEL[m]}")
        ax.tick_params(axis="y", labelsize=5)
    fig.tight_layout()
    fig.savefig(F / f"final_native_importance_{a.dataset}.pdf")
    fig.savefig(F / f"final_native_importance_{a.dataset}.png", dpi=300)
    plt.close(fig)

# ---- şekil: en kararlı genlerin ısı haritası (keşifsel) ----
Z = (AffyPrep(dudoit=False) if meta["prep"] == "affy" else MilePrep(top_var=0)).fit_transform(X)
H = pd.DataFrame(Z[:, top_idx], columns=[symbol(feat[int(j)]) for j in top_idx])
H = (H - H.mean()) / H.std()
g = sns.clustermap(H.T, col_colors=np.where(y == 1, "#d62728", "#1f77b4"), cmap="vlag", center=0, figsize=(5.5, 5.5),
                   xticklabels=False, yticklabels=True, cbar_kws={"label": "z-score (log2)"})
g.ax_heatmap.tick_params(axis="y", labelsize=5)
g.fig.suptitle(f"{a.dataset}: top-{a.top} most frequently selected genes (red = AML, blue = ALL)", y=1.0, fontsize=8)
g.savefig(F / f"final_topgenes_heatmap_{a.dataset}.pdf")
g.savefig(F / f"final_topgenes_heatmap_{a.dataset}.png", dpi=300)
print("şekiller ->", F)
