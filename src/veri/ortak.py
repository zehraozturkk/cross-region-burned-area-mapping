"""Veri hattı script'lerinin ortak yardımcıları."""
import ast
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                     # script: ekran yok, şekiller yalnızca dosyaya yazılır
import matplotlib.pyplot as plt
import numpy as np

import config as C


def savefig(name):
    """Şekli outputs/figures/<name>.png olarak kaydeder ve kapatır."""
    C.FIG.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(C.FIG / f"{name}.png", dpi=150, bbox_inches="tight")
    plt.close("all")
    print(f"  şekil: outputs/figures/{name}.png")


def as_tuple(c):
    """Kalite kodları bellekte tuple, CSV'den okununca '(6, 11)' metni. İkisini de tuple'a çevirir."""
    return tuple(ast.literal_eval(c)) if isinstance(c, str) else tuple(c)


def refl_(img):
    return np.clip(img.astype(np.float32), 0, 10000) / 10000


def nbr_(img):
    r = refl_(img); n, s = r[..., C.BI["B8A"]], r[..., C.BI["B12"]]
    return np.where(n + s > 0, (n - s) / np.maximum(n + s, 1e-6), 0)


RGB_ = [C.BI[b] for b in ("B04", "B03", "B02")]      # doğal renk
FC_  = [C.BI[b] for b in ("B12", "B8A", "B04")]      # yanlış renk: yanık kızıl-kahve, bitki yeşil


def out_paths(year, base):
    base = Path(base)
    return (base / f"floga_{year}_patches.h5", base / f"floga_{year}_meta.csv", base / f"floga_{year}_events.csv")


def gerekli(dosyalar):
    """{yol: hangi adım üretir} -> eksik varsa anlaşılır hata."""
    for p, adim in dosyalar.items():
        if not Path(p).exists():
            raise FileNotFoundError(f"{p} yok: önce '{adim}' adımını çalıştırın (python hazirla.py {adim})")


def cabuar_yerel():
    """CaBuAr dosyasını hızlı okuma için yerel diske bir kez kopyalar (Drive'da rastgele erişim yavaş)."""
    if not C.CABUAR_FILE.exists():
        raise FileNotFoundError(f"{C.CABUAR_FILE} yok: önce 'cabuar' adımını çalıştırın")
    if not C.CABUAR_LOCAL.exists():
        C.CABUAR_LOCAL.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(C.CABUAR_FILE, C.CABUAR_LOCAL)
    return C.CABUAR_LOCAL


def baslik(metin):
    print(f"\n{'=' * 8} {metin} {'=' * max(4, 60 - len(metin))}")
