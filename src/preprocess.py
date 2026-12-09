"""Sızıntısız ön işleme adımları (sklearn uyumlu).

Kural: veriden ÖĞRENİLEN her şey (Dudoit filtresi, varyans süzgeci, ölçekleme,
öznitelik seçimi) yalnızca eğitim katında fit edilir. Sabit eşikler (kırpma
sınırları, log ofseti) veriden öğrenilmediği için sızıntı yaratmaz.
Her adım, orijinal sütunlara dönüşü için `keep_` (tutulan sütun indeksleri) tutar.
"""
import warnings

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_selection import SelectKBest


class AffyPrep(BaseEstimator, TransformerMixin):
    """Ham Affymetrix değerleri (Golub, Armstrong): eşikleme -> Dudoit filtresi -> log2.

    Varsayılan (Golub ve ark. 1999 / Dudoit ve ark. 2002 yöntemi): değerler [lo, hi] aralığına kırpılır, sonra
    max/min > ratio ve max-min > diff koşulunu sağlamayan genler elenir.
    `low_mode` (eksik/düşük değer stratejisi; lo altındaki değerler 'ölçülememiş' sayılır):
      clip          : lo'ya kırp (varsayılan, literatürdeki yöntem)
      impute_mean   : lo altındakiler eksik kabul edilir, EĞİTİM katındaki gen ortalamasıyla doldurulur
      impute_median : aynı, medyanla
      impute_max    : aynı, gen maksimumuyla
      drop_missing  : lo altı oranı > miss_frac olan genler atılır, kalanlar lo'ya kırpılır
    Doldurma değerleri ve atılan genler yalnızca eğitim katından öğrenilir (sızıntı yok)."""

    def __init__(self, lo=100.0, hi=16000.0, dudoit=True, ratio=5.0, diff=500.0, low_mode="clip", miss_frac=0.5):
        self.lo, self.hi, self.dudoit, self.ratio, self.diff = lo, hi, dudoit, ratio, diff
        self.low_mode, self.miss_frac = low_mode, miss_frac

    def _thresh(self, X, fit):
        X = np.asarray(X, dtype=np.float64)
        Xc = np.minimum(X, self.hi)
        if self.low_mode in ("clip", "drop_missing"):
            return np.maximum(Xc, self.lo)
        M = np.where(Xc < self.lo, np.nan, Xc)
        if fit:
            fn = {"impute_mean": np.nanmean, "impute_median": np.nanmedian, "impute_max": np.nanmax}[self.low_mode]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fill = fn(M, axis=0)
            self.fill_ = np.where(np.isnan(fill), self.lo, fill)   # hiç gözlenmeyen gen: eşik değeri
        return np.where(np.isnan(M), self.fill_, M)

    def fit(self, X, y=None):
        Xr = np.asarray(X, dtype=np.float64)
        Xc = self._thresh(Xr, fit=True)
        base = np.ones(Xr.shape[1], bool)
        if self.low_mode == "drop_missing":
            base = (np.minimum(Xr, self.hi) < self.lo).mean(axis=0) <= self.miss_frac
        if self.dudoit:
            mx, mn = Xc.max(axis=0), Xc.min(axis=0)
            base &= (mx / mn > self.ratio) & (mx - mn > self.diff)
        self.keep_ = np.flatnonzero(base)
        if self.keep_.size == 0:
            raise ValueError("Filtreler tüm genleri eledi")
        return self

    def transform(self, X):
        return np.log2(self._thresh(X, fit=False)[:, self.keep_])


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


def feature_indices_before_clf(pipe, n_features):
    """Son sınıflandırıcıya giren özniteliklerin ORİJİNAL sütun indeksleri (katsayı/önem vektörüyle aynı sırada)."""
    idx = np.arange(n_features)
    for _, step in pipe.steps[:-1]:
        if hasattr(step, "keep_"):
            idx = idx[step.keep_]
        elif hasattr(step, "get_support"):
            idx = idx[step.get_support()]
    return idx
