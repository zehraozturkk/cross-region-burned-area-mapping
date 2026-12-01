"""Veri hattının tamamı tek komutla."""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))     # src/ -> 'import config', 'import veri.…'

ADIMLAR = ["cabuar", "floga", "piksel", "kalite", "uyumla"]


def calistir(adim, yeniden):
    if adim == "cabuar":
        from veri import cabuar; cabuar.main(yeniden=yeniden)
    elif adim == "floga":
        from veri import floga; floga.main(yeniden=yeniden)
    elif adim == "piksel":
        from veri import piksel_tablosu; piksel_tablosu.main(yeniden=yeniden)
    elif adim == "kalite":
        from veri import etiket_kalitesi; etiket_kalitesi.main(yeniden=yeniden)
    elif adim == "uyumla":
        from veri import uyumla; uyumla.main()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("adimlar", nargs="*", metavar="ADIM",
                    help=f"çalıştırılacak adımlar ({', '.join(ADIMLAR)}); boşsa hepsi")
    ap.add_argument("--yeniden", action="store_true", help="çıktısı olan adımları da yeniden üret")
    a = ap.parse_args()
    bilinmeyen = set(a.adimlar) - set(ADIMLAR)
    if bilinmeyen:
        ap.error(f"bilinmeyen adım: {', '.join(sorted(bilinmeyen))} (geçerli: {', '.join(ADIMLAR)})")
    secilen = [s for s in ADIMLAR if s in (a.adimlar or ADIMLAR)]     # sıra her zaman hat sırası
    for adim in secilen:
        t0 = time.time()
        calistir(adim, a.yeniden)
        print(f"[{adim}] bitti, {time.time() - t0:.0f} sn")


if __name__ == "__main__":
    main()
