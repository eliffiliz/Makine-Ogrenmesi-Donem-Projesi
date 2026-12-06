"""B1: dropout ve weight decay'li tek gizli katmanlı MLP (yalnızca NumPy; sklearn uyumlu).

- Erken durdurma: eğitim katının içinden ayrılan tabakalı doğrulama kısmında (test katına hiç dokunmaz).
- Kayıp eğrileri: `loss_curve_` (eğitim) ve `val_loss_curve_` (doğrulama), epoch başına BCE.
- Sınıf dengesizliği: örnek ağırlıkları (balanced). Adam eniyileyici. Mimari/ayar iç CV'de (GridSearchCV) seçilir."""
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.model_selection import train_test_split


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def forward(P, X, mask=None, p_drop=0.0):
    z1 = X @ P["W1"] + P["b1"]
    a1 = np.maximum(z1, 0.0)
    if mask is not None:
        a1 = a1 * mask / (1.0 - p_drop)          # ters (inverted) dropout
    z2 = (a1 @ P["W2"] + P["b2"]).ravel()
    return z1, a1, z2


def loss_grad(P, X, y, w, wd, mask=None, p_drop=0.0):
    """Ağırlıklı BCE + (wd/2)*||W||^2 ve gradyanları."""
    n = len(y)
    z1, a1, z2 = forward(P, X, mask, p_drop)
    pr = _sigmoid(z2)
    eps = 1e-12
    bce = -(w * (y * np.log(pr + eps) + (1 - y) * np.log(1 - pr + eps))).sum() / n
    reg = 0.5 * wd * ((P["W1"] ** 2).sum() + (P["W2"] ** 2).sum())
    dz2 = (w * (pr - y) / n)[:, None]
    g = {"W2": a1.T @ dz2 + wd * P["W2"], "b2": dz2.sum(0)}
    da1 = dz2 @ P["W2"].T
    if mask is not None:
        da1 = da1 * mask / (1.0 - p_drop)
    dz1 = da1 * (z1 > 0)
    g["W1"] = X.T @ dz1 + wd * P["W1"]
    g["b1"] = dz1.sum(0)
    return bce + reg, g


class DropoutMLP(ClassifierMixin, BaseEstimator):
    def __init__(self, hidden=64, dropout=0.5, weight_decay=1e-2, lr=1e-3, epochs=300, batch_size=16,
                 patience=25, val_frac=0.2, random_state=0):
        self.hidden, self.dropout, self.weight_decay, self.lr = hidden, dropout, weight_decay, lr
        self.epochs, self.batch_size, self.patience = epochs, batch_size, patience
        self.val_frac, self.random_state = val_frac, random_state

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y).astype(float)
        self.classes_ = np.array([0, 1])
        rng = np.random.default_rng(self.random_state)
        Xtr, Xva, ytr, yva = train_test_split(X, y, test_size=self.val_frac, stratify=y,
                                              random_state=self.random_state)
        cw = {c: len(ytr) / (2.0 * (ytr == c).sum()) for c in (0.0, 1.0)}
        wtr, wva = np.array([cw[v] for v in ytr]), np.array([cw[v] for v in yva])
        d, h = X.shape[1], self.hidden
        P = {"W1": rng.normal(0, np.sqrt(2.0 / d), (d, h)), "b1": np.zeros(h),
             "W2": rng.normal(0, np.sqrt(1.0 / h), (h, 1)), "b2": np.zeros(1)}
        m = {k: np.zeros_like(v) for k, v in P.items()}
        v2 = {k: np.zeros_like(v) for k, v in P.items()}
        t, best, best_P, wait = 0, np.inf, None, 0
        self.loss_curve_, self.val_loss_curve_ = [], []
        for ep in range(self.epochs):
            order = rng.permutation(len(ytr))
            for s in range(0, len(order), self.batch_size):
                b = order[s:s + self.batch_size]
                mask = (rng.random((len(b), h)) >= self.dropout).astype(float)
                _, g = loss_grad(P, Xtr[b], ytr[b], wtr[b], self.weight_decay,
                                 mask, self.dropout)
                t += 1
                for k in P:                                              # Adam
                    m[k] = 0.9 * m[k] + 0.1 * g[k]
                    v2[k] = 0.999 * v2[k] + 0.001 * g[k] ** 2
                    P[k] -= self.lr * (m[k] / (1 - 0.9 ** t)) / (np.sqrt(v2[k] / (1 - 0.999 ** t)) + 1e-8)
            ltr, _ = loss_grad(P, Xtr, ytr, wtr, self.weight_decay)       # değerlendirme kipi (dropout yok)
            lva, _ = loss_grad(P, Xva, yva, wva, 0.0)
            self.loss_curve_.append(float(ltr))
            self.val_loss_curve_.append(float(lva))
            if lva < best - 1e-6:
                best, best_P, wait, self.best_epoch_ = lva, {k: v.copy() for k, v in P.items()}, 0, ep
            else:
                wait += 1
                if wait >= self.patience:
                    break
        self.P_ = best_P if best_P is not None else P
        self.n_iter_ = len(self.loss_curve_)
        return self

    def decision_function(self, X):
        return forward(self.P_, np.asarray(X, dtype=np.float64))[2]

    def predict_proba(self, X):
        p = _sigmoid(self.decision_function(X))
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (self.decision_function(X) > 0).astype(int)
