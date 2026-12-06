"""Sızıntısız ön işleme adımları (sklearn uyumlu).

Kural: veriden ÖĞRENİLEN her şey (Dudoit filtresi, varyans süzgeci, ölçekleme,
öznitelik seçimi) yalnızca eğitim katında fit edilir. Sabit eşikler (kırpma
sınırları, log ofseti) veriden öğrenilmediği için sızıntı yaratmaz.
Her adım, orijinal sütunlara dönüşü için `keep_` (tutulan sütun indeksleri) tutar.
"""
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_selection import SelectKBest


class AffyPrep(BaseEstimator, TransformerMixin):
    """Ham Affymetrix değerleri (Golub, Armstrong): [lo, hi] kırp -> Dudoit filtresi -> log2.

    Dudoit ve ark. (2002) filtresi: max/min > ratio ve max-min > diff (kırpılmış değerlerde).
    Filtre eşikleri sabit, ama hangi genlerin geçtiği eğitim katından öğrenilir.
    """

    def __init__(self, lo=100.0, hi=16000.0, dudoit=True, ratio=5.0, diff=500.0):
        self.lo, self.hi, self.dudoit, self.ratio, self.diff = lo, hi, dudoit, ratio, diff

    def fit(self, X, y=None):
        X = np.clip(np.asarray(X, dtype=np.float64), self.lo, self.hi)
        if self.dudoit:
            mx, mn = X.max(axis=0), X.min(axis=0)
            self.keep_ = np.flatnonzero((mx / mn > self.ratio) & (mx - mn > self.diff))
            if self.keep_.size == 0:
                raise ValueError("Dudoit filtresi tüm genleri eledi")
        else:
            self.keep_ = np.arange(X.shape[1])
        return self

    def transform(self, X):
        X = np.clip(np.asarray(X, dtype=np.float64), self.lo, self.hi)
        return np.log2(X[:, self.keep_])


class MilePrep(BaseEstimator, TransformerMixin):
    """MILE: değerler zaten özetlenmiş ve kuantil normalize ([0,1]); kırpma/Dudoit yok.

    log2(x + offset) sabit dönüşümüdür. Ardından (isteğe bağlı) en yüksek varyanslı
    `top_var` prob eğitim katında seçilir (hesap yükünü azaltmak için; etiket kullanmaz).
    """

    def __init__(self, offset=0.01, top_var=5000):
        self.offset, self.top_var = offset, top_var

    def fit(self, X, y=None):
        Z = np.log2(np.asarray(X, dtype=np.float64) + self.offset)
        p = Z.shape[1]
        if self.top_var and self.top_var < p:
            self.keep_ = np.sort(np.argsort(Z.var(axis=0))[::-1][: self.top_var])
        else:
            self.keep_ = np.arange(p)
        return self

    def transform(self, X):
        return np.log2(np.asarray(X, dtype=np.float64)[:, self.keep_] + self.offset)


class SampleMedianCenter(BaseEstimator, TransformerMixin):
    """Örnek bazlı medyan merkezleme (ön işleme ablasyonu).

    Her örnek yalnızca kendi değerlerini kullandığı için eğitim/test sızıntısı yoktur.
    """

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=np.float64)
        return X - np.median(X, axis=1, keepdims=True)


def selected_original_indices(pipe, n_features):
    """Eğitilmiş Pipeline'da son modelin kullandığı özniteliklerin ORİJİNAL sütun indeksleri."""
    idx = np.arange(n_features)
    for _, step in pipe.steps[:-1]:
        if hasattr(step, "keep_"):
            idx = idx[step.keep_]
        elif hasattr(step, "get_support"):
            idx = idx[step.get_support()]
    clf = pipe.steps[-1][1]
    if hasattr(clf, "coef_"):  # L1 lojistik regresyon: sıfır olmayan katsayılar
        idx = idx[np.flatnonzero(np.abs(np.ravel(clf.coef_)) > 1e-12)]
    return idx


class KBest(SelectKBest):
    """SelectKBest: k, öznitelik sayısından büyükse otomatik olarak sınırlanır (ör. Dudoit sonrası az gen)."""

    def fit(self, X, y):
        k = self.k
        if k != "all" and k > X.shape[1]:
            self.k = X.shape[1]
            try:
                return super().fit(X, y)
            finally:
                self.k = k
        return super().fit(X, y)
