"""Adım 4 — Etiket kalitesi ve 'kırık' yangınlar.

Çalıştırma:  cd src && python -m veri.etiket_kalitesi [--yeniden]
"""
import argparse

import numpy as np
import pandas as pd

import burnlib
import config as C
from veri.ortak import as_tuple, baslik, gerekli

BROKEN_FRAC = 0.8
DEGISIM_ESIK = 0.10        # egitim.ESIK_DEGISIM ile aynı


def etiket_kalitesi(px, events, inv):
    """px: burnlib.load_table(PIX_FILE) çıktısı (su hariç + öznitelikler). Döndürür: yangın başına tablo."""
    rows = []
    for dom in ["CA", "GR"]:
        b = px[(px["domain"] == dom) & (px["label"] == 1)]
        g = (b.assign(nc=(b["dNBR_c"] < DEGISIM_ESIK) * b["w"]).groupby("event", observed=True)
              .agg(nc=("nc", "sum"), w=("w", "sum")))
        g.index = g.index.astype(str); g["frac"], g["domain"] = g["nc"] / g["w"], dom
        rows.append(g[["domain", "frac"]])
    ev_ = events.assign(event=events["event"].astype(str)).set_index("event")
    lq = pd.concat(rows).join(ev_[["set", "code11", "suspect_change", "offset", "size", "burn_ha", "gap_days"]])
    cloud_ev = (inv[inv["usable"]].assign(c=inv["comments"].apply(lambda c: bool({6, 7, 9} & set(as_tuple(c)))))
                .groupby("event")["c"].any())
    lq["cloud_code"] = lq.index.map(cloud_ev).fillna(False).astype(bool)
    lq["suspect_change"] = lq["suspect_change"].fillna(False).astype(bool)
    lq["broken"] = lq["frac"] > BROKEN_FRAC
    lq.index.name = "event"
    return lq


def main(yeniden=False):
    baslik("Etiket kalitesi")
    print(C.ozet())
    if C.QUALITY.exists() and not yeniden:
        print(f"{C.QUALITY.name} zaten var, atlanıyor (yeniden üretmek için --yeniden).")
        return
    gerekli({C.PIX_FILE: "piksel", C.EV_FILE: "piksel", C.INV_FILE: "cabuar"})
    px = burnlib.load_table(C.PIX_FILE)
    events, inv = pd.read_csv(C.EV_FILE), pd.read_csv(C.INV_FILE)
    lq = etiket_kalitesi(px, events, inv)
    lq.to_csv(C.QUALITY)
    print(f"Kaydedildi: {C.QUALITY} ({len(lq)} yangın)")
    print("Değişimsiz oran, yangın medyanı:", {k: round(float(v), 3) for k, v in lq.groupby("domain")["frac"].median().items()},
          "  (beklenen CA 0.164, GR 0.080)")
    print("Kırık yangın:", lq.groupby("domain")["broken"].sum().astype(int).to_dict(), "  (beklenen CA 7, GR 20)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--yeniden", action="store_true")
    main(**vars(ap.parse_args()))
