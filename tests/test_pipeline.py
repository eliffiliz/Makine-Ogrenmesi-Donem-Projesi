"""Sızıntısızlık ve istatistik fonksiyonları için hızlı testler (sentetik veri)."""
import numpy as np
import pandas as pd

from src import models, protocols, stats
from src.preprocess import AffyPrep
from src.synthetic import make_affy_like

models.QUICK = True


def test_dudoit_fit_uses_train_only():
    X, _ = make_affy_like(n=40, p=300, seed=1)
    tr, te = X[:30], X[30:]
    prep = AffyPrep().fit(tr)
    keep_before = prep.keep_.copy()
    prep.transform(te)                                   # test, filtreyi DEĞİŞTİRMEMELİ
    assert np.array_equal(prep.keep_, keep_before)
    assert prep.transform(te).shape[1] == keep_before.size


def test_leak_free_on_permuted_labels_is_chance():
    X, y = make_affy_like(seed=2)
    rows = protocols.nested_cv(X, np.random.default_rng(0).permutation(y), "affy", ["svm"], [42])
    assert np.mean([r["balanced_accuracy"] for r in rows]) < 0.68


def test_leaky_selection_inflates_on_permuted_labels():
    X, y = make_affy_like(seed=3)
    df = pd.DataFrame(protocols.leakage_experiment(X, y, "affy", ["svm"], [42, 43], ks=(10,), permute=True))
    m = df.groupby("protocol")["balanced_accuracy"].mean()
    assert m["leaky"] > m["leak_free"] + 0.10


def test_same_outer_folds_across_models():
    X, y = make_affy_like(seed=4)
    rows = pd.DataFrame(protocols.nested_cv(X, y, "affy", ["svm", "dt"], [42]))
    assert rows.groupby(["seed", "fold"])["n_test"].nunique().max() == 1
    assert set(rows["model"]) == {"svm", "dt"}


def test_holm_and_nadeau_bengio():
    p = stats.holm([0.01, 0.04, 0.03])
    assert np.allclose(p, [0.03, 0.06, 0.06])
    t, pv = stats.nadeau_bengio(np.array([0.1, 0.12, 0.08, 0.11, 0.09]), 60, 12)
    assert pv < 0.05


def test_leaky_matrix_uses_requested_k():
    X, y = make_affy_like(p=1500, seed=5)
    assert protocols._leaky_matrix(X, y, "affy", 10, 5000).shape[1] == 10
    assert protocols._leaky_matrix(X, y, "affy", 50, 5000).shape[1] == 50


def test_all_ablation_variants_run():
    X, y = make_affy_like(p=800, seed=6)
    for v in models.VARIANTS:
        rows = protocols.nested_cv(X, y, "affy", ["svm"], [42], n_splits=3, variant=v)
        assert len(rows) == 3 and all(0.0 <= r["balanced_accuracy"] <= 1.0 for r in rows), v


def test_extras_return_scores_and_cv_grid():
    X, y = make_affy_like(seed=7)
    rows = protocols.nested_cv(X, y, "affy", ["svm"], [42], n_splits=3, extras=True)
    assert all(len(r["_score"]) == r["n_test"] == len(r["_y_true"]) for r in rows)
    assert all(len(r["_cv"]) > 1 and r["fit_time_s"] > 0 for r in rows)


def test_mlp_gradients_and_fit():
    from src.mlp import DropoutMLP, loss_grad
    rng = np.random.default_rng(0)
    X, y, w = rng.normal(size=(10, 4)), (rng.random(10) > .5).astype(float), np.ones(10)
    P = {"W1": rng.normal(size=(4, 3)), "b1": rng.normal(size=3), "W2": rng.normal(size=(3, 1)), "b2": np.zeros(1)}
    _, g = loss_grad(P, X, y, w, 0.01)
    for k in P:
        for i in np.ndindex(P[k].shape):
            o = P[k][i]
            P[k][i] = o + 1e-6; a = loss_grad(P, X, y, w, 0.01)[0]
            P[k][i] = o - 1e-6; b = loss_grad(P, X, y, w, 0.01)[0]
            P[k][i] = o
            assert abs((a - b) / 2e-6 - g[k][i]) < 1e-5
    Xs, ys = make_affy_like(p=40, seed=8)
    m = DropoutMLP(epochs=30, random_state=0).fit((Xs - Xs.mean(0)) / Xs.std(0), ys)
    assert len(m.loss_curve_) == len(m.val_loss_curve_) == m.n_iter_


def test_mlp_in_nested_cv_saves_loss_curves():
    X, y = make_affy_like(seed=9)
    rows = protocols.nested_cv(X, y, "affy", ["mlp"], [42], n_splits=3, extras=True)
    assert all(len(r["_loss"][0]) > 0 for r in rows)


def test_missing_value_strategies_fit_on_train_only():
    from src.preprocess import AffyPrep
    X, _ = make_affy_like(n=40, p=200, seed=10)
    rng = np.random.default_rng(0)
    X[rng.random(X.shape) < 0.4] = 20.0                       # %40 "ölçülememiş" (taban altı) değer
    tr, te = X[:30], X[30:]
    for mode in ("clip", "impute_mean", "impute_median", "impute_max", "drop_missing"):
        prep = AffyPrep(low_mode=mode).fit(tr)
        keep = prep.keep_.copy()
        Z = prep.transform(te)
        assert np.array_equal(prep.keep_, keep) and np.isfinite(Z).all() and Z.shape[1] == keep.size, mode
    # doldurma değerleri yalnızca eğitimden gelir: test değiştirilince fill_ değişmez
    prep = AffyPrep(low_mode="impute_mean").fit(tr)
    f0 = prep.fill_.copy()
    prep.transform(te * 2.0)
    assert np.array_equal(prep.fill_, f0)
    assert AffyPrep(low_mode="drop_missing").fit(tr).keep_.size <= AffyPrep(low_mode="clip").fit(tr).keep_.size


def test_lr_l2_runs():
    X, y = make_affy_like(seed=11)
    rows = protocols.nested_cv(X, y, "affy", ["lr_l2"], [42], n_splits=3)
    assert len(rows) == 3


def test_probe_info_maps_symbols(monkeypatch):
    from src import annotation
    tab = pd.DataFrame({"ID": ["M27891_at", "X1_at", "X2_at"], "Gene Symbol": ["CST3", "---", "A /// B"],
                        "Gene Title": ["cystatin C", "", "t"]})
    monkeypatch.setattr(annotation, "platform_table", lambda gpl: tab)
    info = annotation.probe_info("golub")
    assert info["symbol"]["M27891_at"] == "CST3" and info["title"]["M27891_at"] == "cystatin C"
    assert info["symbol"]["X1_at"] == "" and info["symbol"]["X2_at"] == "A"


def test_platform_table_reads_soft_and_plain_tsv(tmp_path, monkeypatch):
    import gzip
    from src import annotation, config
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    (tmp_path / "annotation").mkdir()
    soft = "!Platform_title = x\n!platform_table_begin\nID\tGene Symbol\na_at\tAAA\nb_at\tBBB\n!platform_table_end\n"
    plain = "ID\tGene Symbol\na_at\tAAA\nb_at\tBBB\n"
    for name, txt in (("GPLSOFT", soft), ("GPLPLAIN", plain)):
        with gzip.open(tmp_path / "annotation" / f"{name}_family.soft.gz", "wt", encoding="utf-8") as f:
            f.write(txt)
        tab = annotation.platform_table(name)
        assert list(tab["ID"]) == ["a_at", "b_at"] and list(tab["Gene Symbol"]) == ["AAA", "BBB"]
