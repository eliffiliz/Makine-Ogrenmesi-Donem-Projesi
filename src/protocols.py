"""Değerlendirme protokolleri: iç içe tabakalı CV, sabit 38/34 bölme ve sızıntı deneyi."""
import json
import time
import warnings

import numpy as np
from joblib import Parallel, delayed
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline

from . import models
from .preprocess import selected_original_indices

INNER_SCORING = "balanced_accuracy"


def metrics(y_true, y_pred, score):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),            # duyarlılık (AML = 1)
        "specificity": tn / (tn + fp) if (tn + fp) else np.nan,
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, score) if len(np.unique(y_true)) == 2 else np.nan,
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def _py(v):
    return v.item() if hasattr(v, "item") else v


def _fit_eval(pipe, grid, Xtr, ytr, Xte, yte, seed, n_features=None, extras=False):
    """İç döngüde (tabakalı 5 kat) ayar yapar, dış test katında değerlendirir.
    extras=True: ROC/PR için test skorları ve iç CV ızgara sonuçları da döndürülür."""
    inner = StratifiedKFold(5, shuffle=True, random_state=seed)
    gs = GridSearchCV(pipe, grid, scoring=INNER_SCORING, cv=inner, n_jobs=1, refit=True, error_score="raise")
    t0 = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gs.fit(Xtr, ytr)
    fit_time = time.perf_counter() - t0
    best = gs.best_estimator_
    pred = best.predict(Xte)
    score = models.score_of(best, Xte)
    row = metrics(yte, pred, score)
    row["best_params"] = json.dumps({k: (_py(v) if isinstance(_py(v), (int, float, str)) else str(v))
                                     for k, v in gs.best_params_.items()}, ensure_ascii=False)
    row["inner_cv_score"] = gs.best_score_
    row["fit_time_s"] = fit_time                         # iç döngü ayarı + son model (toplam eğitim maliyeti)
    row["refit_time_s"] = getattr(gs, "refit_time_", np.nan)   # yalnızca son modelin eğitimi
    if n_features is not None and "prep" in best.named_steps:
        idx = selected_original_indices(best, n_features)
        row["n_selected"] = int(idx.size)
        row["selected_idx"] = json.dumps(idx.tolist())
    if extras:
        clf_ = best.steps[-1][1]
        if hasattr(clf_, "loss_curve_"):                       # B1: epoch başına eğitim/doğrulama kaybı
            row["_loss"] = [clf_.loss_curve_, clf_.val_loss_curve_]
        row["_y_true"] = [int(v) for v in yte]
        row["_score"] = [float(v) for v in score]
        cv = gs.cv_results_
        row["_cv"] = [[json.dumps({k: (_py(v) if isinstance(_py(v), (int, float, str)) else str(v))
                                   for k, v in prm.items()}, ensure_ascii=False), float(m), float(sd)]
                      for prm, m, sd in zip(cv["params"], cv["mean_test_score"], cv["std_test_score"])]
    return row


def _nested_task(name, X, y, prep, seed, fold, tr, te, mile_top_var, fixed_k, variant, extras):
    pipe, grid = models.build(name, prep, seed, fixed_k=fixed_k, mile_top_var=mile_top_var, variant=variant)
    nf = X.shape[1] if variant == "default" else None
    r = _fit_eval(pipe, grid, X[tr], y[tr], X[te], y[te], seed, n_features=nf, extras=extras)
    r.update(model=name, seed=seed, fold=fold, n_train=len(tr), n_test=len(te), variant=variant,
             fixed_k=fixed_k if fixed_k else np.nan)
    return r


def nested_cv(X, y, prep, model_names, seeds, n_splits=5, n_jobs=1, mile_top_var=5000, fixed_k=None,
              variant="default", extras=False):
    """Dış döngü: her tohum için tabakalı n_splits kat (aynı katlar TÜM modellerde kullanılır).
    İç döngü: GridSearchCV (tabakalı 5 kat). Dönüş: satır listesi (model x tohum x kat).
    fixed_k: k ayarlanmaz (k-performans eğrisi); variant: ablasyon varyantı (models.VARIANTS)."""
    tasks = []
    for seed in seeds:
        skf = StratifiedKFold(n_splits, shuffle=True, random_state=seed)
        for fold, (tr, te) in enumerate(skf.split(X, y)):
            for name in model_names:
                tasks.append((name, X, y, prep, seed, fold, tr, te, mile_top_var, fixed_k, variant, extras))
    return Parallel(n_jobs=n_jobs)(delayed(_nested_task)(*t) for t in tasks)


def fixed_split(X, y, is_train, prep, model_names, seeds, n_jobs=1, mile_top_var=5000, extras=False):
    """Golub'un sabit 38 eğitim / 34 test bölmesi. Ayar yalnızca eğitimde (iç 5 kat CV);
    tohum yalnızca iç kat bölmesini ve rastgele orman tohumunu değiştirir."""
    tr, te = np.flatnonzero(is_train), np.flatnonzero(~is_train)

    def task(name, seed):
        pipe, grid = models.build(name, prep, seed, mile_top_var=mile_top_var)
        r = _fit_eval(pipe, grid, X[tr], y[tr], X[te], y[te], seed, n_features=X.shape[1], extras=extras)
        r.update(model=name, seed=seed, fold=0, n_train=len(tr), n_test=len(te))
        return r

    return Parallel(n_jobs=n_jobs)(delayed(task)(n, s) for s in seeds for n in model_names)


# ---------------- RQ2: sızıntılı ve sızıntısız öznitelik seçimi ----------------

def _leaky_matrix(X, y, prep, k, mile_top_var):
    """YANLIŞ yol (bilerek): ön işleme, ölçekleme ve k gen seçimi TÜM örneklerde, CV'den önce."""
    pipe, _ = models.build("svm", prep, fixed_k=k, mile_top_var=mile_top_var)
    pipe.set_params(select__k=k)   # k yalnızca ızgarada olduğundan açıkça ayarlanmalı
    Z = X
    for _, step in pipe.steps[:-1]:
        Z = step.fit_transform(Z, y)
    return Z


def _leak_task(name, X, Xleaky, y, prep, seed, fold, tr, te, k, mile_top_var):
    out = []
    pipe, grid = models.build(name, prep, seed, fixed_k=k, mile_top_var=mile_top_var)
    r = _fit_eval(pipe, grid, X[tr], y[tr], X[te], y[te], seed)
    r.update(protocol="leak_free", model=name, seed=seed, fold=fold, k=k, n_train=len(tr), n_test=len(te))
    out.append(r)
    clf_pipe = Pipeline([pipe.steps[-1]])
    clf_grid = ([{kk: v for kk, v in g.items() if kk.startswith("clf__")} for g in grid] if isinstance(grid, list)
                else {kk: v for kk, v in grid.items() if kk.startswith("clf__")})
    r = _fit_eval(clf_pipe, clf_grid, Xleaky[tr], y[tr], Xleaky[te], y[te], seed)
    r.update(protocol="leaky", model=name, seed=seed, fold=fold, k=k, n_train=len(tr), n_test=len(te))
    out.append(r)
    return out


def leakage_experiment(X, y, prep, model_names, seeds, ks=(10, 50), n_splits=5, permute=False,
                       n_jobs=1, mile_top_var=5000):
    """Aynı dış katlarda: seçim CV içinde (sızıntısız) ve seçim CV öncesi tüm veride (sızıntılı).
    permute=True: etiketler her tohum için karıştırılır (negatif kontrol: gerçek doğruluk ~ şans düzeyi)."""
    tasks = []
    for seed in seeds:
        yy = np.random.default_rng(seed).permutation(y) if permute else y
        skf = StratifiedKFold(n_splits, shuffle=True, random_state=seed)
        for k in ks:
            Xl = _leaky_matrix(X, yy, prep, k, mile_top_var)
            for fold, (tr, te) in enumerate(skf.split(X, yy)):
                for name in model_names:
                    tasks.append((name, X, Xl, yy, prep, seed, fold, tr, te, k, mile_top_var))
    rows = [r for out in Parallel(n_jobs=n_jobs)(delayed(_leak_task)(*t) for t in tasks) for r in out]
    for r in rows:
        r["permuted"] = permute
    return rows
