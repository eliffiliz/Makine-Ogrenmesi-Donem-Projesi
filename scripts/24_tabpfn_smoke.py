"""TabPFN v2 kurulum/lisans duman testi (internet ve ilk çalıştırmada ağırlık indirme gerektirir).
    pip install tabpfn
    python scripts/24_tabpfn_smoke.py
İlk çağrıda tarayıcı açılıp giriş/lisans istenebilir; başsız ortamda TABPFN_TOKEN ortam değişkenini ayarla.
Başarılıysa: 'TabPFN v2 çalışıyor' ve bir doğruluk değeri yazar."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.synthetic import make_affy_like
from src.tabpfn_model import TabPFNV2

X, y = make_affy_like(n=72, p=60, seed=0)
X = (X - X.mean(0)) / X.std(0)
clf = TabPFNV2(device="cpu").fit(X[:50], y[:50])
print("TabPFN v2 çalışıyor; doğruluk:", float((clf.predict(X[50:]) == y[50:]).mean()))
