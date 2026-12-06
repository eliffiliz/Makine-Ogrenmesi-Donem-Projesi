"""Yorumlanabilirlik: (1) katlar boyunca gen seçim sıklığı, (2) permütasyon önemi (dış test katlarında),
(3) en kararlı genlerin ısı haritası. Girdi: results/<veri>_nested.csv (+ veri). Çıktı: results/top_genes_<veri>.csv,
figures/final_importance_<veri>.pdf, figures/final_topgenes_heatmap_<veri>.pdf
Not: ısı haritası etiketli ve tüm örneklerle çizilen keşifsel bir görünümdür; bağımsız kanıt değildir."""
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

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", choices=["golub", "armstrong", "mile"], required=True)
ap.add_argument("--model", default="svm", choices=["svm", "lr_l1", "rf"], help="permütasyon önemi için model")
ap.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
ap.add_argument("--top", type=int, default=30)
ap.add_argument("--repeats", type=int, default=10)
ap.add_argument("--synthetic", action="store_true")
ap.add_argument("--results", default=str(config.ROOT / "results"))
ap.add_argument("--figs", default=str(config.FIG_DIR))
a = ap.parse_args()
R, F = Path(a.results), Path(a.figs)
F.mkdir(exist_ok=True, parents=True)

if a.synthetic:
    from src.synthetic import make_affy_like
    X, y = make_affy_like()
    meta = {"prep": "affy", "features": np.array([f"g{i}" for i in range(X.shape[1])])}
    info = pd.DataFrame(columns=["symbol", "title"])
else:
    X, y, meta = datasets.load(a.dataset)
    info = annotation.probe_info(a.dataset)
feat = meta["features"]
symbol = lambda p: (info["symbol"].get(p, "") if len(info) else "") or p  # noqa: E731
title = lambda p: (info["title"].get(p, "") if len(info) else "")        # noqa: E731

nested = pd.read_csv(R / f"{a.dataset}_nested.csv")

# ---- (1) seçim sıklığı: her model için, seçilen genin kaç dış katta kullanıldığı ----
freq = {}
for m, sub in nested.groupby("model"):
    if "selected_idx" not in sub or sub["selected_idx"].isna().all():
        continue
    n = len(sub)
    cnt = pd.Series([i for s in sub["selected_idx"].dropna() for i in json.loads(s)]).value_counts()
    freq[m] = cnt / n
F_ = pd.DataFrame(freq).fillna(0.0)
consensus = [m for m in ("lr_l1", "svm", "rf") if m in F_.columns]
F_["mean_freq"] = F_[consensus].mean(axis=1)
F_ = F_.sort_values("mean_freq", ascending=False)
top_idx = F_.index[: a.top].to_numpy()

# ---- (2) permütasyon önemi (seçilen model, dış test katları) ----
rng = np.random.default_rng(config.SEED)
imp = {int(j): [] for j in top_idx}
for seed in a.seeds:
    skf = StratifiedKFold(5, shuffle=True, random_state=seed)
    for fold, (tr, te) in enumerate(skf.split(X, y)):
        row = nested[(nested.model == a.model) & (nested.seed == seed) & (nested.fold == fold)]
        if row.empty:
            continue
        pipe, _ = models.build(a.model, meta["prep"], seed)
        pipe.set_params(**json.loads(row["best_params"].iloc[0]))
        pipe.fit(X[tr], y[tr])
        base = balanced_accuracy_score(y[te], pipe.predict(X[te]))
        for j in top_idx:
            drops = []
            for _ in range(a.repeats):
                Xp = X[te].copy()
                Xp[:, j] = rng.permutation(Xp[:, j])
                drops.append(base - balanced_accuracy_score(y[te], pipe.predict(Xp)))
            imp[int(j)].append(np.mean(drops))

rows = []
for j in top_idx:
    p = feat[int(j)]
    r = {"probe": p, "symbol": symbol(p), "description": title(p), "mean_selection_freq": F_.loc[j, "mean_freq"]}
    r.update({f"freq_{m}": F_.loc[j, m] for m in consensus})
    r["perm_importance_mean"] = np.mean(imp[int(j)]) if imp[int(j)] else np.nan
    r["perm_importance_std"] = np.std(imp[int(j)]) if imp[int(j)] else np.nan
    r["literature_note"] = ""        # elle doldur: Golub 1999 / bilinen lösemi belirteçleri ile karşılaştırma
    rows.append(r)
T = pd.DataFrame(rows)
T.to_csv(R / f"top_genes_{a.dataset}.csv", index=False)
print(T[["probe", "symbol", "mean_selection_freq", "perm_importance_mean"]].head(15).round(3).to_string(index=False))

# ---- şekil: önem çubuk grafiği ----
t = T.dropna(subset=["perm_importance_mean"]).sort_values("perm_importance_mean").tail(20)
fig, ax = plt.subplots(figsize=(3.4, 3.6))
ax.barh([f"{s} ({p})" if s != p else p for s, p in zip(t["symbol"], t["probe"])], t["perm_importance_mean"],
        xerr=t["perm_importance_std"], capsize=1.5)
ax.set(xlabel="Permutation importance (drop in balanced accuracy)", title=f"{a.dataset}: top genes ({a.model})")
ax.tick_params(axis="y", labelsize=5)
fig.tight_layout()
fig.savefig(F / f"final_importance_{a.dataset}.pdf")
fig.savefig(F / f"final_importance_{a.dataset}.png", dpi=300)
plt.close(fig)

# ---- şekil: en kararlı genlerin ısı haritası (keşifsel) ----
from src.preprocess import AffyPrep, MilePrep  # noqa: E402
Z = (AffyPrep(dudoit=False) if meta["prep"] == "affy" else MilePrep(top_var=0)).fit_transform(X)
cols = [f"{symbol(feat[int(j)])}" for j in top_idx]
H = pd.DataFrame(Z[:, top_idx], columns=cols)
H = (H - H.mean()) / H.std()
colors = pd.Series(np.where(y == 1, "#d62728", "#1f77b4"))
g = sns.clustermap(H.T, col_colors=colors.values, cmap="vlag", center=0, figsize=(5.5, 5.5),
                   xticklabels=False, yticklabels=True, cbar_kws={"label": "z-score (log2)"})
g.ax_heatmap.tick_params(axis="y", labelsize=5)
g.fig.suptitle(f"{a.dataset}: top-{a.top} most frequently selected genes (red = AML, blue = ALL)", y=1.0, fontsize=8)
g.savefig(F / f"final_topgenes_heatmap_{a.dataset}.pdf")
g.savefig(F / f"final_topgenes_heatmap_{a.dataset}.png", dpi=300)
print("şekiller ->", F)
