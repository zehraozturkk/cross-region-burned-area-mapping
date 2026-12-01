"""Script'ler eski defterlerle AYNI dosyaları üretiyor mu?"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))
import config as C   # noqa: E402

KONTROL_DIR = Path(os.environ.get("ML_PROJE_KONTROL") or (C.WORK / "kontrol"))
DOSYALAR = ["outputs/cabuar_inventory.csv", "outputs/floga_events.csv", "outputs/events.csv",
            "outputs/event_label_quality.csv", "data/pixels/pixels_v2.parquet"]


def esit_mi(a, b):
    if list(a.columns) != list(b.columns):
        return False, f"sütunlar farklı: {set(a.columns) ^ set(b.columns) or 'sıra farklı'}"
    if len(a) != len(b):
        return False, f"satır sayısı farklı: {len(a):,} ≠ {len(b):,}"
    for c in a.columns:
        x, y = a[c], b[c]
        if pd.api.types.is_numeric_dtype(x) and pd.api.types.is_numeric_dtype(y):
            xa, ya = x.to_numpy(np.float64), y.to_numpy(np.float64)
            ok = np.allclose(xa, ya, rtol=0, atol=1e-9, equal_nan=True)
        else:
            ok = x.astype(str).fillna("<NA>").equals(y.astype(str).fillna("<NA>"))
        if not ok:
            return False, f"'{c}' sütununda fark var"
    return True, f"{len(a):,} satır × {a.shape[1]} sütun aynı"


def oku(p):
    return pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_csv(p)


def karsilastir():
    print(f"\nEski: {C.ROOT}\nYeni: {KONTROL_DIR}\n")
    hepsi = True
    for rel in DOSYALAR:
        eski, yeni = C.ROOT / rel, KONTROL_DIR / rel
        if not eski.exists() or not yeni.exists():
            print(f"–  {rel}: {'eski' if not eski.exists() else 'yeni'} dosya yok"); hepsi = False; continue
        ok, msg = esit_mi(oku(eski), oku(yeni))
        hepsi &= ok
        print(f"{'✅' if ok else '❌'} {rel}: {msg}")
    print("\nSONUÇ:", "script'ler eski defterlerle birebir aynı çıktıyı üretiyor ✅" if hepsi
          else "fark var ❌ — yukarıdaki satırlara bakın; script'ler kullanılmadan önce nedeni bulunmalı")
    return hepsi


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--yalniz-karsilastir", action="store_true")
    a = ap.parse_args()
    if not a.yalniz_karsilastir:
        env = {**os.environ, "ML_PROJE_ROOT": str(C.ROOT), "ML_PROJE_CIKTI": str(KONTROL_DIR)}
        komutlar = [[sys.executable, "-m", "veri.cabuar", "--yeniden"],
                    [sys.executable, "-m", "veri.floga", "--asama", "bol", "--yeniden"],
                    [sys.executable, "-m", "veri.piksel_tablosu", "--yeniden"],
                    [sys.executable, "-m", "veri.etiket_kalitesi", "--yeniden"]]
        for k in komutlar:
            print("\n$", " ".join(k[1:]))
            subprocess.run(k, cwd=SRC, env=env, check=True)
    sys.exit(0 if karsilastir() else 1)


if __name__ == "__main__":
    main()
