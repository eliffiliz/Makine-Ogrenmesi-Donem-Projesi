"""Pipeline ve hiperparametre ızgaraları. Tüm modeller aynı ön işleme zincirini kullanır:
prep (kırp/log2/filtre) -> StandardScaler -> SelectKBest -> sınıflandırıcı.
Hepsi yalnızca eğitim katında fit edilir; k ve model parametreleri iç döngüde ayarlanır."""
import warnings

from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.decomposition import PCA
from sklearn.feature_selection import f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from . import config
from .preprocess import AffyPrep, KBest, MilePrep, SampleMedianCenter

CORE = ["lr_l1", "svm", "rf"]          # zorunlu üç yöntem
EXTRA = ["knn", "xgb", "lr_l2"]        # zaman kalırsa (lr_l2: sade L2 lojistik regresyon referansı)
BASELINES = ["dt", "dummy"]            # referans çizgileri
BONUS = ["mlp", "tabpfn"]              # B1 (derin öğrenme), B2 (TabPFN v2)
ALL_MODELS = CORE + EXTRA + BASELINES + BONUS

K_GRID = [10, 50, 200]
# Ablasyon varyantları (yalnızca ön işleme / seçim adımını değiştirir; hepsi eğitim katında öğrenilir)
VARIANTS = ["default", "floor20", "no_dudoit", "impute_mean", "impute_median", "impute_max", "drop_missing",
            "no_scale", "median_center", "pca10", "no_select"]
AFFY_ONLY = ["floor20", "no_dudoit", "impute_mean", "impute_median", "impute_max", "drop_missing"]  # MILE'da uygulanmaz
QUICK = False   # duman testi: küçük ızgara, az ağaç (scripts/20_run_final.py --quick)


def make_prep(kind, mile_top_var=5000):
    if kind == "affy":
        return AffyPrep()
    if kind == "mile":
        return MilePrep(top_var=mile_top_var)
    raise ValueError(kind)


def _lr_l1(seed):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:  # sklearn >= 1.8: penalty yerine l1_ratio
            return LogisticRegression(l1_ratio=1.0, solver="liblinear", class_weight="balanced",
                                      max_iter=5000, random_state=seed)
        except Exception:
            return LogisticRegression(penalty="l1", solver="liblinear", class_weight="balanced",
                                      max_iter=5000, random_state=seed)


def _xgb(seed):
    try:
        from xgboost import XGBClassifier
    except ImportError as e:
        raise ImportError("XGBoost için: pip install xgboost") from e
    return XGBClassifier(n_estimators=200, subsample=0.8, colsample_bytree=0.5, eval_metric="logloss",
                         random_state=seed, n_jobs=1, verbosity=0)


def build(name, prep_kind="affy", seed=config.SEED, fixed_k=None, mile_top_var=5000, variant="default"):
    """Dönüş: (Pipeline, param_grid). fixed_k verilirse k ayarlanmaz (sızıntı deneyi için)."""
    prep = make_prep(prep_kind, mile_top_var)
    if prep_kind == "affy" and variant == "floor20":
        prep = AffyPrep(lo=20.0)
    elif prep_kind == "affy" and variant == "no_dudoit":
        prep = AffyPrep(dudoit=False)
    elif prep_kind == "affy" and variant in ("impute_mean", "impute_median", "impute_max", "drop_missing"):
        prep = AffyPrep(low_mode=variant)
    k_grid = [fixed_k] if fixed_k else ([50] if QUICK else K_GRID)
    sel = ("select", KBest(f_classif))
    if name == "lr_l1":
        clf, grid = _lr_l1(seed), {"clf__C": [0.01, 0.03, 0.1, 0.3, 1, 3]}
        # L1 gömülü seçim yapar; hesap için yalnızca fixed_k varsa ya da büyük veri için üst sınır koyar
        k_grid = [fixed_k] if fixed_k else [2000]
        sel = ("select", KBest(f_classif))
    elif name == "lr_l2":
        clf = LogisticRegression(solver="lbfgs", class_weight="balanced", max_iter=5000, random_state=seed)
        grid = {"clf__C": [1e-4, 1e-3, 1e-2, 1e-1, 1]}
    elif name == "svm":
        clf = SVC(class_weight="balanced", random_state=seed)
        grid = [{"clf__kernel": ["linear"], "clf__C": [0.01, 0.1, 1, 10]},
                {"clf__kernel": ["rbf"], "clf__C": [1, 10, 100], "clf__gamma": ["scale", 1e-3]}]
    elif name == "rf":
        clf = RandomForestClassifier(n_estimators=(50 if QUICK else 500), class_weight="balanced_subsample",
                                     random_state=seed, n_jobs=1)
        grid = {"clf__max_features": ["sqrt"] if QUICK else ["sqrt", 0.3]}
    elif name == "knn":
        clf, grid = KNeighborsClassifier(), {"clf__n_neighbors": [1, 3, 5, 7],
                                             "clf__metric": ["euclidean", "cosine"]}
    elif name == "xgb":
        clf = _xgb(seed)
        grid = {"clf__max_depth": [2, 3], "clf__learning_rate": [0.05, 0.1]}
    elif name == "mlp":
        from .mlp import DropoutMLP
        clf = DropoutMLP(random_state=seed)
        grid = {"clf__hidden": [32, 64], "clf__dropout": [0.3, 0.5], "clf__weight_decay": [1e-3, 1e-2]}
        k_grid = [fixed_k] if fixed_k else ([50] if QUICK else [50, 200])
    elif name == "tabpfn":
        from .tabpfn_model import TabPFNV2
        clf, grid = TabPFNV2(random_state=seed), {}
        k_grid = [min(fixed_k, 500)] if fixed_k else ([50] if QUICK else [50, 200, 500])   # <= 500 öznitelik sınırı
    elif name == "dt":
        clf = DecisionTreeClassifier(class_weight="balanced", random_state=seed)
        grid = {"clf__max_depth": [2, 3, 5]}
    elif name == "dummy":
        clf, grid = DummyClassifier(strategy="most_frequent"), {}
    else:
        raise ValueError(name)

    k_key = {"select__k": k_grid}
    steps = [("prep", prep)]
    if variant == "median_center":
        steps.append(("center", SampleMedianCenter()))
    steps.append(("scale", "passthrough" if variant == "no_scale" else StandardScaler()))
    if variant == "pca10":
        sel, k_key = ("select", PCA(n_components=10, random_state=seed)), {}
    elif variant == "no_select":
        sel, k_key = ("select", "passthrough"), {}
    steps += [sel, ("clf", clf)]
    pipe = Pipeline(steps)
    if isinstance(grid, list):
        grid = [{**g, **k_key} for g in grid]
    else:
        grid = {**grid, **k_key}
    if not grid:
        grid = {}
    return pipe, grid


def score_of(pipe, X):
    """ROC-AUC için sürekli skor (pozitif sınıf = AML = 1)."""
    clf = pipe.steps[-1][1]
    if hasattr(pipe, "decision_function") and hasattr(clf, "decision_function"):
        return pipe.decision_function(X)
    return pipe.predict_proba(X)[:, 1]
