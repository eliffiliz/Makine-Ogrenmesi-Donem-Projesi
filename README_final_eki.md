## Final deneyleri (tek komutla yeniden üretim)

```bash
pip install -r requirements.txt            # xgboost ve joblib dahil
pytest                                     # sızıntısızlık ve istatistik testleri
python scripts/run_all.py --n-jobs 4       # tüm deneyler, tablolar ve şekiller (saatler sürer)
python scripts/run_all.py --quick --synthetic   # sentetik veriyle hızlı kurulum kontrolü
```
Sabit tohumlar: `src/config.py` (`SEED=42`, tekrarlı CV için `SEEDS_FOR_REPEATED_CV`). Ham veri depoda yoktur:
Golub (Kaggle `crawford/gene-expression`) `scripts/00_download_data.py`, Armstrong ARFF dosyası
`data/armstrong/raw/`, MILE (GEO GSE13159) `scripts/03-05`.

| Rapordaki içerik | Betik | Çıktı |
|---|---|---|
| Nested CV, 38/34 bölme, sızıntı, ablasyon, k eğrisi | `scripts/20_run_final.py` | `results/<veri>_<deney>.csv` |
| Tablolar (ortalama ± std, %95 GA), RQ1–RQ3, eşleştirilmiş testler | `scripts/21_summarize_final.py` | `results/summary_nested.csv`, `rq1_*.csv`, `rq2_*.csv`, `pairwise_*.csv` |
| ROC/PR, karışıklık matrisi, k eğrisi, ablasyon, hiperparametre, süre | `scripts/22_final_figures.py` | `figures/final_*.pdf`, `results/hp_space_*.csv`, `timing.csv` |
| Seçilen genler, permütasyon önemi, ısı haritası | `scripts/23_interpret.py` | `results/top_genes_<veri>.csv`, `figures/final_importance_*.pdf` |

Her sayı ve şekil bu betiklerin çıktısıdır. Sızıntısız protokol: `src/preprocess.py` (kırpma/log2/Dudoit/varyans
filtresi/ölçekleme/seçim yalnızca eğitim katında), `src/protocols.py::nested_cv`; kontrol: `tests/test_pipeline.py`.
