"""Prob -> gen sembolü eşlemesi (GEO platform tabloları; data/annotation/ altında önbelleğe alınır).
Golub: GPL80, Armstrong: GPL8300 (U95Av2), MILE: GPL570."""
import gzip
import io
import urllib.request

import numpy as np
import pandas as pd

from . import config

GPL = {"golub": "GPL80", "armstrong": "GPL8300", "mile": "GPL570"}
SYMBOL_COLS = ["Gene Symbol", "Gene symbol", "GENE_SYMBOL", "Symbol", "gene_symbol"]
TITLE_COLS = ["Gene Title", "Gene title", "Description", "gene_title"]


def _soft_url(gpl):
    n = gpl[3:]
    stub = "GPL" + (n[:-3] if len(n) > 3 else "") + "nnn"
    return f"https://ftp.ncbi.nlm.nih.gov/geo/platforms/{stub}/{gpl}/soft/{gpl}_family.soft.gz"


def platform_table(gpl):
    ann = config.DATA_DIR / "annotation"
    ann.mkdir(parents=True, exist_ok=True)
    path = ann / f"{gpl}_family.soft.gz"
    if not path.exists():
        with urllib.request.urlopen(_soft_url(gpl)) as r, open(path, "wb") as f:
            f.write(r.read())
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as f:
        text = f.read()
    if "!platform_table_begin" in text:          # ham GEO SOFT dosyası
        text = text.split("!platform_table_begin", 1)[1].split("!platform_table_end", 1)[0].split("\n", 1)[1]
    # aksi halde: scripts/17_prepare_platform_table.py'nin yazdığı düz TSV (işaretçisiz)
    lines = [text]
    return pd.read_csv(io.StringIO("".join(lines)), sep="\t", dtype=str)


def probe_info(dataset):
    """DataFrame: index = prob kimliği; sütunlar: symbol, title. Bulunamazsa boş DataFrame döner."""
    try:
        tab = platform_table(GPL[dataset])
    except Exception as e:  # ağ yok / dosya yok
        print(f"UYARI: {GPL[dataset]} açıklama tablosu alınamadı ({e}); prob kimlikleri kullanılacak.")
        return pd.DataFrame(columns=["symbol", "title"])
    sc = next((c for c in SYMBOL_COLS if c in tab.columns), None)
    tc = next((c for c in TITLE_COLS if c in tab.columns), None)
    # .to_numpy(): Series'i ID indeksine HİZALAMADAN (hizalama tüm değerleri NaN yapardı) değer olarak al
    sym = tab[sc].fillna("").to_numpy() if sc else np.full(len(tab), "", dtype=object)
    ttl = tab[tc].fillna("").to_numpy() if tc else np.full(len(tab), "", dtype=object)
    out = pd.DataFrame({"symbol": sym, "title": ttl}, index=tab["ID"].to_numpy())
    out["symbol"] = out["symbol"].map(lambda s: s.split("///")[0].strip() if s != "---" else "")
    out = out[~out.index.duplicated(keep="first")]
    return out
