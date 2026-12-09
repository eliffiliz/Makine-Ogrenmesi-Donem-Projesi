"""Tüm final deneylerini, tablo ve şekilleri TEK KOMUTLA yeniden üretir.
    python scripts/run_all.py --n-jobs 4              # tam koşu (saatler sürer; MILE en ağırı)
    python scripts/run_all.py --quick --synthetic     # kurulum kontrolü (saniyeler)
    python scripts/run_all.py --datasets golub armstrong --n-jobs 4   # MILE olmadan
Veri `data/` altında olmalı (scripts/00_download_data.py ve MILE betikleri 03-05)."""
import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable

ap = argparse.ArgumentParser()
ap.add_argument("--datasets", nargs="+", default=["golub", "armstrong", "mile"], choices=["golub", "armstrong", "mile"])
ap.add_argument("--n-jobs", type=int, default=1)
ap.add_argument("--quick", action="store_true")
ap.add_argument("--synthetic", action="store_true")
ap.add_argument("--bonus", action="store_true", help="B1 (MLP) ve B2 (TabPFN v2) koşularını da ekle (--tag bonus)")
ap.add_argument("--mile-extra", action="store_true", help="MILE için k-eğrisi ve ablasyonu da (yalnız SVM) çalıştır")
a = ap.parse_args()

ALL = ["lr_l1", "svm", "rf", "knn", "xgb", "dt", "dummy"]
PLAN = {
    "golub": (ALL, ["nested", "fixed"]),
    "armstrong": (ALL, ["nested"]),
    "mile": (["lr_l1", "svm", "rf"], ["nested"]),
}
EXTRA = {  # sızıntı, ablasyon, k eğrisi (3-4 temsilci yöntemle)
    "golub": [(["lr_l1", "svm", "rf"], ["leak", "leak_perm"]), (["lr_l1", "svm", "rf"], ["ablation"]),
              (["lr_l1", "svm", "rf", "knn"], ["kcurve"])],
    "armstrong": [(["lr_l1", "svm", "rf"], ["leak", "leak_perm"]), (["lr_l1", "svm", "rf"], ["ablation"]),
                  (["lr_l1", "svm", "rf", "knn"], ["kcurve"])],
    "mile": [(["svm"], ["kcurve", "ablation"])] if a.mile_extra else [],
}


def run(cmd):
    print("\n$", " ".join(cmd), flush=True)
    t = time.time()
    subprocess.run(cmd, check=True, cwd=ROOT)
    print(f"  ({time.time() - t:.0f} sn)")


flags = ["--n-jobs", str(a.n_jobs)] + (["--quick"] if a.quick else []) + (["--synthetic"] if a.synthetic else [])
if not a.synthetic:
    run([PY, "scripts/01_validate_data.py"])
for ds in a.datasets:
    for ms, exps in [PLAN[ds]] + EXTRA[ds]:
        run([PY, "scripts/20_run_final.py", "--dataset", ds, "--models", *ms, "--experiments", *exps, *flags])
if a.bonus:
    for ds in a.datasets:
        run([PY, "scripts/20_run_final.py", "--dataset", ds, "--models", "mlp", "tabpfn", "--experiments", "nested",
             "--tag", "bonus", *flags])
for ds in a.datasets:   # sade L2 lojistik regresyon (hocanın LR karşılaştırma önerisi): aynı katlar, ayrı dosya
    run([PY, "scripts/20_run_final.py", "--dataset", ds, "--models", "lr_l2", "--experiments", "nested",
         "--tag", "extra", *flags])
run([PY, "scripts/21_summarize_final.py"])
run([PY, "scripts/22_final_figures.py"])
if not a.synthetic:
    for ds in a.datasets:
        run([PY, "scripts/23_interpret.py", "--dataset", ds])
print("\nBitti. Tablolar: results/, şekiller: figures/")
