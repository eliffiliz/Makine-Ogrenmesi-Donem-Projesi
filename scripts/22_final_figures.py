"""Final şekil ve tabloları: ROC/PR, karışıklık matrisi, k-performans eğrisi, ablasyon,
hiperparametre uzayı/duyarlılığı ve çalışma süresi. Girdi: results/*.csv (scripts/20_run_final.py).
Kullanım: python scripts/22_final_figures.py [--results results] [--figs figures]"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_curve

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config, models  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--results", default=str(config.ROOT / "results"))
ap.add_argument("--figs", default=str(config.FIG_DIR))
a = ap.parse_args()
R, F = Path(a.results), Path(a.figs)
F.mkdir(exist_ok=True, parents=True)
DATASETS = ["golub", "armstrong", "mile"]
LABEL = {"lr_l1": "L1-LR", "svm": "SVM", "rf": "RF", "knn": "KNN", "xgb": "XGBoost", "dt": "DT", "dummy": "Majority",
         "mlp": "MLP", "tabpfn": "TabPFN v2", "lr_l2": "L2-LR"}
MAIN = ["lr_l1", "lr_l2", "svm", "rf", "knn", "xgb", "mlp", "tabpfn"]
plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "figure.dpi": 120})


def read(name):
    f = R / name
    return pd.read_csv(f) if f.exists() else None


def read_nb(ds, suffix=""):
    parts = [read(f"{ds}_nested{suffix}.csv")] + [read(f"{ds}_nested_{t}{suffix}.csv") for t in ("bonus", "extra")]
    parts = [p for p in parts if p is not None]
    return pd.concat(parts, ignore_index=True) if parts else None


def savefig(fig, name):
    fig.tight_layout()
    fig.savefig(F / f"{name}.pdf")
    fig.savefig(F / f"{name}.png", dpi=300)
    plt.close(fig)
    print("şekil ->", F / f"{name}.pdf")


# ---------------- ROC / PR (tüm dış katlar, tohumlar dahil) ----------------
def roc_pr(ds):
    sc = read_nb(ds, "_scores")
    if sc is None:
        return
    grid = np.linspace(0, 1, 101)
    fig, ax = plt.subplots(1, 2, figsize=(6.6, 3.0))
    for m in [m for m in MAIN if m in set(sc["model"])]:
        tprs, precs, aucs, aps = [], [], [], []
        for r in sc[sc.model == m].itertuples():
            yt, s = np.array(json.loads(r.y_true)), np.array(json.loads(r.score))
            fpr, tpr, _ = roc_curve(yt, s)
            tprs.append(np.interp(grid, fpr, tpr))
            aucs.append(np.trapezoid(tprs[-1], grid))
            pr, rc, _ = precision_recall_curve(yt, s)
            precs.append(np.interp(grid, rc[::-1], pr[::-1]))
            aps.append(average_precision_score(yt, s))
        mt, st = np.mean(tprs, 0), np.std(tprs, 0)
        ax[0].plot(grid, mt, label=f"{LABEL[m]} (AUC {np.mean(aucs):.3f}±{np.std(aucs):.3f})")
        ax[0].fill_between(grid, np.clip(mt - st, 0, 1), np.clip(mt + st, 0, 1), alpha=0.12)
        mp, sp = np.mean(precs, 0), np.std(precs, 0)
        ax[1].plot(grid, mp, label=f"{LABEL[m]} (AP {np.mean(aps):.3f}±{np.std(aps):.3f})")
        ax[1].fill_between(grid, np.clip(mp - sp, 0, 1), np.clip(mp + sp, 0, 1), alpha=0.12)
    ax[0].plot([0, 1], [0, 1], "k:", lw=0.8)
    ax[0].set(xlabel="False positive rate", ylabel="True positive rate", title=f"ROC, {ds} (AML = positive)")
    ax[1].set(xlabel="Recall", ylabel="Precision", title=f"Precision–recall, {ds}")
    for x in ax:
        x.legend(fontsize=6, loc="lower right" if x is ax[0] else "lower left")
    savefig(fig, f"final_roc_pr_{ds}")


# ---------------- Karışıklık matrisi (tüm dış katların toplamı) ----------------
def confusion(ds):
    d = read_nb(ds)
    if d is None:
        return
    ms = [m for m in MAIN + ["dt"] if m in set(d["model"])]
    fig, axes = plt.subplots(1, len(ms), figsize=(1.7 * len(ms) + 0.4, 2.1), squeeze=False)
    for ax, m in zip(axes[0], ms):
        t = d[d.model == m][["tn", "fp", "fn", "tp"]].sum()
        cm = np.array([[t.tn, t.fp], [t.fn, t.tp]], float)
        ax.imshow(cm / cm.sum(1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{int(cm[i, j])}\n({100 * cm[i, j] / cm[i].sum():.1f}%)", ha="center", va="center",
                        fontsize=6, color="white" if cm[i, j] / cm[i].sum() > 0.5 else "black")
        ax.set_xticks([0, 1], ["ALL", "AML"])
        ax.set_yticks([0, 1], ["ALL", "AML"])
        ax.set_title(LABEL[m])
        ax.set_xlabel("Predicted")
    axes[0][0].set_ylabel("True")
    fig.suptitle(f"{ds}: confusion matrices (sum over all outer folds and seeds)", fontsize=8)
    savefig(fig, f"final_confusion_{ds}")


# ---------------- k-performans eğrisi ----------------
def kcurve():
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.6), squeeze=False)
    any_ = False
    for ax, ds in zip(axes[0], DATASETS):
        d = read(f"{ds}_kcurve.csv")
        if d is None:
            ax.axis("off")
            continue
        any_ = True
        for m in [m for m in MAIN if m in set(d["model"])]:
            g = d[d.model == m].groupby(["fixed_k", "seed"])["balanced_accuracy"].mean().reset_index()
            s = g.groupby("fixed_k")["balanced_accuracy"].agg(["mean", "std"])
            ax.errorbar(s.index, s["mean"], yerr=s["std"], marker="o", ms=3, capsize=2, label=LABEL[m])
        ax.set_xscale("log")
        ax.set(xlabel="Number of selected genes k", ylabel="Balanced accuracy", title=ds)
        ax.legend(fontsize=6)
    if any_:
        savefig(fig, "final_k_curve")


# ---------------- Ablasyon ----------------
def ablation():
    rows = []
    for ds in DATASETS:
        d = read(f"{ds}_ablation.csv")
        if d is not None:
            s = d.groupby(["variant", "model", "seed"])["balanced_accuracy"].mean().reset_index()
            s = s.groupby(["variant", "model"])["balanced_accuracy"].agg(["mean", "std"]).reset_index()
            s["dataset"] = ds
            rows.append(s)
    if not rows:
        return
    T = pd.concat(rows)
    T.round(4).to_csv(R / "ablation_summary.csv", index=False)
    dss = T["dataset"].unique()
    fig, axes = plt.subplots(1, len(dss), figsize=(3.4 * len(dss), 2.8), squeeze=False)
    for ax, ds in zip(axes[0], dss):
        t = T[T.dataset == ds]
        vs = [v for v in models.VARIANTS if v in set(t["variant"])]
        ms = sorted(t["model"].unique())
        w = 0.8 / len(ms)
        for i, m in enumerate(ms):
            tm = t[t.model == m].set_index("variant").reindex(vs)
            ax.bar(np.arange(len(vs)) + i * w, tm["mean"], w, yerr=tm["std"], capsize=1.5, label=LABEL[m])
        ax.set_xticks(np.arange(len(vs)) + w * (len(ms) - 1) / 2, vs, rotation=40, ha="right", fontsize=6)
        ax.set_ylim(max(0.5, T["mean"].min() - 0.05), 1.0)
        ax.set(ylabel="Balanced accuracy", title=f"Ablation, {ds}")
        ax.legend(fontsize=6)
    savefig(fig, "final_ablation")


# ---------------- Hiperparametre uzayı ve duyarlılığı ----------------
def hp_tables(ds):
    d = read_nb(ds)
    if d is None:
        return
    prep = "mile" if ds == "mile" else "affy"
    rows = []
    for m in [m for m in models.ALL_MODELS if m in set(d["model"])]:
        _, grid = models.build(m, prep)
        grids = grid if isinstance(grid, list) else [grid]
        best = d[d.model == m]["best_params"].map(json.loads)
        keys = {}
        for g in grids:
            for k, v in g.items():
                keys.setdefault(k, set()).update(v)
        for k, vals in keys.items():
            chosen = pd.Series([b.get(k) for b in best]).dropna()
            mode = chosen.mode().iloc[0] if len(chosen) else ""
            freq = (chosen == mode).mean() if len(chosen) else np.nan
            numeric = all(isinstance(v, (int, float)) for v in vals)
            rows.append({"model": m, "parameter": k, "range": sorted(map(str, vals)) if not numeric else sorted(vals),
                         "scale": "log" if numeric and k.split("__")[-1] in ("C", "gamma", "learning_rate") else "linear",
                         "selected(mode)": mode, "selected_freq": round(freq, 2)})
    pd.DataFrame(rows).to_csv(R / f"hp_space_{ds}.csv", index=False)
    print("tablo ->", R / f"hp_space_{ds}.csv")


def hp_sensitivity():
    fig, axes = plt.subplots(1, 4, figsize=(7.4, 2.4), squeeze=False)
    specs = [("lr_l1", "clf__C", "L1-LR: C", True), ("svm", "clf__C", "SVM (linear): C", True),
             ("knn", "clf__n_neighbors", "KNN: neighbors", False), ("svm", "select__k", "SVM: k genes", True)]
    drawn = False
    for ax, (m, key, title, logx) in zip(axes[0], specs):
        for ds in DATASETS:
            h = read_nb(ds, "_hp_search")
            if h is None or m not in set(h["model"]):
                continue
            h = h[h.model == m].copy()
            P = h["params"].map(json.loads)
            if key not in P.iloc[0]:
                continue
            h["x"] = P.map(lambda p: p.get(key))
            if m == "svm" and key == "clf__C":
                h = h[P.map(lambda p: p.get("clf__kernel") == "linear")]
            s = h.groupby("x")["mean_score"].agg(["mean", "std"])
            ax.errorbar(s.index.astype(float), s["mean"], yerr=s["std"], marker="o", ms=3, capsize=2, label=ds)
            drawn = True
        if logx:
            ax.set_xscale("log")
        ax.set(xlabel=title, ylabel="Inner-CV balanced accuracy" if ax is axes[0][0] else "")
        ax.legend(fontsize=6)
    if drawn:
        savefig(fig, "final_hp_sensitivity")


# ---------------- Çalışma süresi ----------------
def timing():
    rows = []
    for ds in DATASETS:
        d = read_nb(ds)
        if d is not None and "fit_time_s" in d:
            t = d.groupby("model")[["fit_time_s", "refit_time_s"]].median().reset_index()
            t.insert(0, "dataset", ds)
            rows.append(t)
    if rows:
        T = pd.concat(rows).rename(columns={"fit_time_s": "tuning+fit_median_s", "refit_time_s": "final_fit_median_s"})
        T.round(3).to_csv(R / "timing.csv", index=False)
        print("tablo ->", R / "timing.csv")


def loss_curves():
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.4), squeeze=False)
    drawn = False
    for ax, ds in zip(axes[0], DATASETS):
        d = read(f"{ds}_nested_bonus_loss.csv")
        if d is None:
            ax.axis("off")
            continue
        for col, c, lab in (("train_loss", "tab:blue", "train"), ("val_loss", "tab:orange", "validation")):
            curves = [json.loads(v) for v in d[d.seed == d.seed.min()][col]]
            L = max(map(len, curves))
            M = np.array([c_ + [c_[-1]] * (L - len(c_)) for c_ in curves])
            ax.plot(M.mean(0), color=c, label=lab)
            ax.fill_between(range(L), M.mean(0) - M.std(0), M.mean(0) + M.std(0), color=c, alpha=0.15)
        ax.set(xlabel="Epoch", ylabel="Weighted BCE", title=f"MLP loss, {ds}")
        ax.legend(fontsize=6)
        drawn = True
    if drawn:
        savefig(fig, "final_mlp_loss")


for ds in DATASETS:
    roc_pr(ds)
    confusion(ds)
    hp_tables(ds)
kcurve()
ablation()
hp_sensitivity()
timing()
loss_curves()
