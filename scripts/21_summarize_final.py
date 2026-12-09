"""results/*.csv -> RQ1/RQ2/RQ3 tabloları (CSV + LaTeX) ve şekiller.
Kullanım: python scripts/21_summarize_final.py [--results results] [--figs figures]"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config, stats  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--results", default=str(config.ROOT / "results"))
ap.add_argument("--figs", default=str(config.FIG_DIR))
a = ap.parse_args()
R, F = Path(a.results), Path(a.figs)
F.mkdir(exist_ok=True, parents=True)
MAIN = ["accuracy", "balanced_accuracy", "f1", "roc_auc"]


def read(name):
    f = R / name
    return pd.read_csv(f) if f.exists() else None


def read_nb(ds, suffix=""):
    """Ana ve bonus (--tag bonus) iç içe CV sonuçlarını birleştirir (aynı tohum/katlar)."""
    parts = [read(f"{ds}_nested{suffix}.csv")] + [read(f"{ds}_nested_{t}{suffix}.csv") for t in ("bonus", "extra")]
    parts = [p for p in parts if p is not None]
    return pd.concat(parts, ignore_index=True) if parts else None


def pm(m, c, d=3, sd=None):
    """ortalama ± std [±%95 GA]; std tüm dış katlar, GA tohumlar arası (t dağılımı)"""
    return f"{m:.{d}f} ± {sd:.{d}f} [±{c:.{d}f}]" if sd is not None else f"{m:.{d}f} ± {c:.{d}f}"


# ---- iç içe CV özeti (tüm veri setleri) + modeller arası testler ----
nested = [d for d in (read_nb(n) for n in ("golub", "armstrong", "mile")) if d is not None]
summ = []
for df in nested:
    ds = df["dataset"].iloc[0]
    s = stats.summarize(df, ("model",))
    s.insert(0, "dataset", ds)
    summ.append(s)
    stats.pairwise_models(df).assign(dataset=ds).to_csv(R / f"pairwise_{ds}.csv", index=False)
if summ:
    S = pd.concat(summ)
    S.to_csv(R / "summary_nested.csv", index=False)
    tex = ["% otomatik üretildi: scripts/21_summarize_final.py"]
    for ds, sub in S.groupby("dataset"):
        tex += [f"% {ds}", "\\begin{tabular}{@{}lrrrr@{}}\\toprule",
                "Yöntem & Acc & BAcc & F1 & AUC \\\\ \\midrule"]
        for _, r in sub.iterrows():
            tex.append(f"{r['model']} & " + " & ".join(pm(r[f'{m}_mean'], r[f'{m}_ci95'], sd=r[f'{m}_std']) for m in MAIN) + " \\\\")
        tex += ["\\bottomrule\\end{tabular}", ""]
    (R / "tables_nested.tex").write_text("\n".join(tex), encoding="utf-8")
    fig, axes = plt.subplots(1, len(nested), figsize=(4.2 * len(nested), 3.2), squeeze=False)
    for ax, df in zip(axes[0], nested):
        order = sorted(df["model"].unique())
        ax.boxplot([df[df.model == m]["balanced_accuracy"] for m in order], showmeans=True)
        ax.set_xticklabels(order, rotation=30, fontsize=8)
        ax.set_title(df["dataset"].iloc[0])
        ax.set_ylabel("Balanced accuracy (dış katlar)")
    fig.tight_layout()
    fig.savefig(F / "final_nested_boxplot.pdf")
    fig.savefig(F / "final_nested_boxplot.png", dpi=300)
    print("RQ3 özeti ->", R / "summary_nested.csv")

# ---- RQ1: Golub sabit 38/34 ve iç içe CV ----
fx, gn = read("golub_fixed.csv"), read_nb("golub")
if fx is not None and gn is not None:
    a1 = stats.summarize(fx, ("model",), ["accuracy", "balanced_accuracy"]).set_index("model")
    a2 = stats.summarize(gn, ("model",), ["accuracy", "balanced_accuracy"]).set_index("model")
    rq1 = pd.DataFrame({"fixed_acc": a1["accuracy_mean"], "nested_acc": a2["accuracy_mean"],
                        "fixed_bacc": a1["balanced_accuracy_mean"], "nested_bacc": a2["balanced_accuracy_mean"]}).dropna()
    rq1["diff_acc(fixed-nested)"] = rq1["fixed_acc"] - rq1["nested_acc"]
    rq1["diff_bacc(fixed-nested)"] = rq1["fixed_bacc"] - rq1["nested_bacc"]
    rq1.round(4).to_csv(R / "rq1_fixed_vs_nested.csv")
    print("RQ1 ->", R / "rq1_fixed_vs_nested.csv")
    print(rq1.round(3).to_string())

# ---- RQ2: sızıntı şişirmesi (+ karıştırılmış etiket negatif kontrolü) ----
inf = []
for name, tag in (("leak", "gercek_etiket"), ("leak_perm", "karistirilmis_etiket")):
    for ds in ("golub", "armstrong", "mile"):
        d = read(f"{ds}_{name}.csv")
        if d is not None:
            inf.append(stats.leak_inflation(d).assign(dataset=ds, labels=tag))
if inf:
    I = pd.concat(inf)
    I.round(4).to_csv(R / "rq2_leak_inflation.csv", index=False)
    print("RQ2 ->", R / "rq2_leak_inflation.csv")
    print(I.round(3).to_string(index=False))
    g = I.groupby(["labels", "k"])[["leak_free", "leaky"]].mean().reset_index()
    fig, ax = plt.subplots(figsize=(4.2, 3.2))
    xl = [f"{r.labels.split('_')[0]}\nk={r.k}" for r in g.itertuples()]
    w = 0.38
    ax.bar([i - w / 2 for i in range(len(g))], g["leak_free"], w, label="sızıntısız")
    ax.bar([i + w / 2 for i in range(len(g))], g["leaky"], w, label="sızıntılı")
    ax.set_xticks(range(len(g)))
    ax.set_xticklabels(xl, fontsize=8)
    ax.set_ylabel("Balanced accuracy")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(F / "final_leak_inflation.pdf")
    fig.savefig(F / "final_leak_inflation.png", dpi=300)
