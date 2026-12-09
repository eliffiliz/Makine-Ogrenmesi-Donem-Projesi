"""Final deneyleri. Örnekler:
    python scripts/20_run_final.py --dataset golub --experiments nested fixed --n-jobs 4
    python scripts/20_run_final.py --dataset golub --models svm lr_l1 rf --experiments ablation kcurve --n-jobs 4
    python scripts/20_run_final.py --dataset golub --synthetic --quick --seeds 42 --models svm   # kurulum kontrolü
Deneyler: nested | fixed | leak | leak_perm | ablation | kcurve
Çıktı: results/<veri>_<deney>.csv (satır = model x tohum x kat). nested/fixed ayrıca
  <veri>_<deney>_scores.csv (ROC/PR için test skorları) ve <veri>_<deney>_hp_search.csv (iç CV ızgarası) yazar."""
import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config, datasets, models, protocols  # noqa: E402

KCURVE_KS = [5, 10, 20, 50, 100, 200, 500, 1000, 2000]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["golub", "armstrong", "mile"], required=True)
    ap.add_argument("--models", nargs="+", default=models.CORE + models.BASELINES, choices=models.ALL_MODELS)
    ap.add_argument("--seeds", nargs="+", type=int, default=config.SEEDS_FOR_REPEATED_CV)
    ap.add_argument("--experiments", nargs="+", default=["nested"],
                    choices=["nested", "fixed", "leak", "leak_perm", "ablation", "kcurve"])
    ap.add_argument("--ks", nargs="+", type=int, default=[10, 50], help="sızıntı deneyindeki gen sayıları")
    ap.add_argument("--kcurve-ks", nargs="+", type=int, default=KCURVE_KS)
    ap.add_argument("--variants", nargs="+", default=[v for v in models.VARIANTS if v != "default"] + ["default"],
                    choices=models.VARIANTS)
    ap.add_argument("--n-jobs", type=int, default=1)
    ap.add_argument("--mile-top-var", type=int, default=5000)
    ap.add_argument("--synthetic", action="store_true", help="gerçek veri yerine sentetik veri (kurulum testi)")
    ap.add_argument("--quick", action="store_true", help="3 kat, küçük ızgara: hızlı duman testi")
    ap.add_argument("--tag", default="", help="çıktı adına ek (ör. bonus): ana CSV'lerin üzerine yazmaz")
    ap.add_argument("--out", default=str(config.ROOT / "results"))
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.synthetic:
        from src.synthetic import make_affy_like
        X, y = make_affy_like()
        meta = {"prep": "affy", "features": np.array([f"g{i}" for i in range(X.shape[1])]),
                "is_train": np.r_[np.ones(38, bool), np.zeros(34, bool)]}
    else:
        X, y, meta = datasets.load(a.dataset)
    print(f"{a.dataset}: X={X.shape}, ALL={(y == 0).sum()}, AML={(y == 1).sum()}, prep={meta['prep']}")
    models.QUICK = a.quick
    n_splits = 3 if a.quick else 5
    ks = a.ks[:1] if a.quick else a.ks

    def write(df, name):
        target = out / f"{a.dataset}_{name}.csv"
        try:
            df.to_csv(target, index=False)
        except PermissionError:  # dosya Excel/VS Code'da açıksa sonuçlar kaybolmasın
            target = out / f"{a.dataset}_{name}_{time.strftime('%H%M%S')}.csv"
            df.to_csv(target, index=False)
            print(f"  UYARI: asıl dosya açık/kilitli; sonuçlar {target.name} olarak kaydedildi")
        print(f"  -> {target.relative_to(out.parent)} ({len(df)} satır)")

    def save(rows, name):
        if a.tag:
            name = f"{name}_{a.tag}"
        df = pd.DataFrame(rows)
        if "_loss" in df.columns:  # B1: epoch başına kayıp eğrileri
            ls = df.dropna(subset=["_loss"])[["model", "seed", "fold", "_loss"]].copy()
            ls["train_loss"] = ls["_loss"].map(lambda v: json.dumps(v[0]))
            ls["val_loss"] = ls["_loss"].map(lambda v: json.dumps(v[1]))
            write(ls.drop(columns="_loss"), f"{name}_loss")
            df = df.drop(columns="_loss")
        if "_score" in df.columns:  # ROC/PR skorları ve iç CV ızgarası ayrı dosyalara
            sc = df[["model", "seed", "fold", "_y_true", "_score"]].copy()
            sc["_y_true"], sc["_score"] = sc["_y_true"].map(json.dumps), sc["_score"].map(json.dumps)
            hp = [{"model": r["model"], "seed": r["seed"], "fold": r["fold"], "params": p,
                   "mean_score": m, "std_score": sd}
                  for r in df.to_dict("records") for p, m, sd in r["_cv"]] if "_cv" in df.columns else []
            df = df.drop(columns=[c for c in ("_y_true", "_score", "_cv") if c in df.columns])
            df.insert(0, "dataset", a.dataset)
            write(sc.rename(columns={"_y_true": "y_true", "_score": "score"}), f"{name}_scores")
            write(pd.DataFrame(hp), f"{name}_hp_search")
        else:
            df.insert(0, "dataset", a.dataset)
        write(df, name)
        return df

    for exp in a.experiments:
        t0 = time.time()
        print(f"[{exp}] başlıyor")
        if exp == "nested":
            rows = protocols.nested_cv(X, y, meta["prep"], a.models, a.seeds, n_splits=n_splits,
                                       n_jobs=a.n_jobs, mile_top_var=a.mile_top_var, extras=True)
            df = save(rows, "nested")
            cnt = Counter(i for s in df["selected_idx"].dropna() for i in json.loads(s))
            genes = pd.DataFrame({"feature": [meta["features"][i] for i in cnt], "feature_idx": list(cnt),
                                  "n_folds_selected": list(cnt.values())})
            genes.sort_values("n_folds_selected", ascending=False).to_csv(
                out / f"{a.dataset}_selected_features{'_' + a.tag if a.tag else ''}.csv", index=False)
        elif exp == "fixed":
            if meta["is_train"] is None:
                print("  sabit 38/34 bölme yalnızca Golub için tanımlı; atlandı")
                continue
            save(protocols.fixed_split(X, y, meta["is_train"], meta["prep"], a.models, a.seeds,
                                       n_jobs=a.n_jobs, extras=True), "fixed")
        elif exp in ("leak", "leak_perm"):
            lm = [m for m in a.models if m != "dummy"]
            save(protocols.leakage_experiment(X, y, meta["prep"], lm, a.seeds, ks=ks, n_splits=n_splits,
                                              permute=(exp == "leak_perm"), n_jobs=a.n_jobs,
                                              mile_top_var=a.mile_top_var), exp)
        elif exp == "ablation":
            rows = []
            for v in a.variants:
                if meta["prep"] == "mile" and v in models.AFFY_ONLY:
                    continue                       # MILE'da kırpma/Dudoit/eksik değer adımları uygulanmaz
                print(f"  varyant: {v}")
                rows += protocols.nested_cv(X, y, meta["prep"], a.models, a.seeds, n_splits=n_splits,
                                            n_jobs=a.n_jobs, mile_top_var=a.mile_top_var, variant=v)
            save(rows, "ablation")
        elif exp == "kcurve":
            rows = []
            for k in (a.kcurve_ks[:2] if a.quick else a.kcurve_ks):
                print(f"  k = {k}")
                rows += protocols.nested_cv(X, y, meta["prep"], a.models, a.seeds, n_splits=n_splits,
                                            n_jobs=a.n_jobs, mile_top_var=a.mile_top_var, fixed_k=k)
            save(rows, "kcurve")
        print(f"[{exp}] bitti: {time.time() - t0:.0f} sn")


if __name__ == "__main__":
    main()
