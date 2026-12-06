"""Prob -> gen sembolü eşlemesi (GEO platform tabloları; data/annotation/ altında önbelleğe alınır).
Golub: GPL80, Armstrong: GPL8300 (U95Av2), MILE: GPL570."""
import gzip
import io
import urllib.request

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
    lines, inside = [], False
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith("!platform_table_begin"):
                inside = True
            elif line.startswith("!platform_table_end"):
                break
            elif inside:
                lines.append(line)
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
    out = pd.DataFrame({"symbol": tab[sc] if sc else "", "title": tab[tc] if tc else ""}, index=tab["ID"])
    out["symbol"] = out["symbol"].fillna("").map(lambda s: s.split("///")[0].strip() if s != "---" else "")
    return out
