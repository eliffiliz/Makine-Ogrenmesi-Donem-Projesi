"""B2: TabPFN v2 (Hollmann ve ark., Nature 2025) için sklearn uyumlu sarmalayıcı.
Kurulum: pip install tabpfn  (PyTorch'u kendisi getirir). v2 ağırlıkları açıkça seçilir (varsayılan v3 değildir).
TabPFN ~500 öznitelik sınırına sahip olduğundan pipeline'da önce KBest (k <= 500) uygulanır (iç katlarda)."""
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin


class TabPFNV2(ClassifierMixin, BaseEstimator):
    def __init__(self, n_estimators=8, device="cpu", random_state=0, version="V2"):
        self.n_estimators, self.device, self.random_state, self.version = n_estimators, device, random_state, version

    def fit(self, X, y):
        try:
            from tabpfn import TabPFNClassifier
            from tabpfn.constants import ModelVersion
        except ImportError as e:
            raise ImportError("TabPFN için: pip install tabpfn") from e
        self.classes_ = np.array([0, 1])
        ver = getattr(ModelVersion, self.version)
        kw = dict(n_estimators=self.n_estimators, device=self.device, random_state=self.random_state)
        try:
            self.model_ = TabPFNClassifier.create_default_for_version(ver, **kw)
        except TypeError:                      # eski/yeni sürümlerde bazı argümanlar farklı olabilir
            self.model_ = TabPFNClassifier.create_default_for_version(ver, device=self.device)
        self.model_.fit(np.asarray(X, dtype=np.float32), np.asarray(y))
        return self

    def predict_proba(self, X):
        return self.model_.predict_proba(np.asarray(X, dtype=np.float32))

    def predict(self, X):
        return self.predict_proba(X).argmax(1)
