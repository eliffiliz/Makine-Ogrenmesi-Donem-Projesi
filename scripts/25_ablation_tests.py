"""Ablasyon varyantlarını 'default' ile eşleştirilmiş test eder (aynı tohum/kat çiftleri; Nadeau-Bengio + Holm).
Çıktı: results/ablation_tests.csv   Kullanım: python scripts/25_ablation_tests.py"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config, stats  # noqa: E402

R = config.ROOT / "results"
rows = []
for ds in ("golub", "armstrong", "mile"):
    f = R / f"{ds}_ablation.csv"
    if not f.exists():
        continue
    d = pd.read_csv(f)
    for m, sub in d.groupby("model"):
        piv = sub.pivot_table(index=["seed", "fold"], columns="variant", values="balanced_accuracy")
        n_te, n_tr = float(sub["n_test"].iloc[0]), float(sub["n_train"].iloc[0])
        res = []
        for v in [c for c in piv.columns if c != "default"]:
            diff = (piv[v] - piv["default"]).to_numpy()
            t, p = stats.nadeau_bengio(diff, n_tr, n_te)
            res.append({"dataset": ds, "model": m, "variant": v, "default": piv["default"].mean(),
                        "variant_mean": piv[v].mean(), "diff(variant-default)": diff.mean(), "t": t, "p": p})
        r = pd.DataFrame(res)
        r["p_holm"] = stats.holm(r["p"].to_numpy())
        rows.append(r)
T = pd.concat(rows)
T.round(4).to_csv(R / "ablation_tests.csv", index=False)
print(T.sort_values("p").head(15).round(4).to_string(index=False))
print("\nHolm sonrası anlamlı (p_holm < 0,05):", int((T["p_holm"] < 0.05).sum()), "/", len(T))
