"""Adım 5 — Etiket uyumlaştırma raporu.

Çalıştırma:  cd src && python -m veri.uyumla
"""
import argparse
import json
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import burnlib as bl
import config as C
import egitim
from veri.ortak import baslik, gerekli, savefig

BEKLENEN_SATIR = 9_938_618


def main():
    baslik("Etiket uyumlaştırma")
    print(C.ozet())
    gerekli({C.PIX_FILE: "piksel", C.QUALITY: "kalite", C.EV_FILE: "piksel"})
    assert getattr(egitim, "SURUM", 1) >= 4, "egitim.py eski sürüm (>= 4 gerekli)"
    events = pd.read_csv(C.EV_FILE); events["event"] = events["event"].astype(str)
    px = bl.load_table(C.PIX_FILE, C.QUALITY)
    assert len(px) == BEKLENEN_SATIR, f"satır sayısı farklı: {len(px):,}"
    ESIK = egitim.ESIK_DEGISIM

    YANIK = px["label"].to_numpy() == 1
    d = px.loc[YANIK, ["domain", "event", "dNBR_c", "w"]].copy()
    d["event"] = d["event"].astype(str)
    d["nc"] = (d["dNBR_c"].to_numpy() < ESIK) * d["w"].to_numpy()
    oran = d.groupby(["domain", "event"], observed=True).agg(nc=("nc", "sum"), w=("w", "sum")).reset_index()
    oran["oran"] = oran["nc"] / oran["w"]
    oran = oran.merge(events[["event", "size"]], on="event", how="left")
    print("Değişimsiz yanık oranı, yangın medyanı:", {k: round(float(v), 3) for k, v in oran.groupby("domain")["oran"].median().items()},
          "  (beklenen CA 0.164, GR 0.080)")
    print(oran.pivot_table(index="size", columns="domain", values="oran", aggfunc="median").round(3).to_string())

    fig, ax = plt.subplots(figsize=(7, 3.5))
    kenar = np.linspace(-0.6, 1.2, 91)
    for dom, renk in [("CA", "#d1495b"), ("GR", "#2a78d6")]:
        x = d[d["domain"] == dom]
        ax.hist(x["dNBR_c"].clip(-0.6, 1.2), bins=kenar, weights=x["w"], density=True, histtype="step", lw=1.8,
                color=renk, label={"CA": "Kaliforniya (CaBuAr)", "GR": "Yunanistan (FLOGA)"}[dom])
    ax.axvline(ESIK, ls="--", color="grey", lw=1)
    ax.text(ESIK, ax.get_ylim()[1] * 0.92, f" eşik {ESIK}", color="grey", fontsize=8)
    ax.set_xlabel("dNBR_c (yanık etiketli pikseller)"); ax.set_ylabel("yoğunluk (ağırlıklı)")
    ax.set_title("Yanık etiketli piksellerde spektral değişim"); ax.legend(frameon=False, fontsize=8)
    savefig("01_5_degisimsiz_yanik")
    del d

    w0 = px["w"].to_numpy(copy=True)
    y0 = px["label"].to_numpy(copy=True)
    n = egitim.etiket_uyumla(px)
    w1 = px["w"].to_numpy()
    CIKAN = px["etiket_disi"].to_numpy()
    ca = (px["domain"] == "CA").to_numpy(); gr = ~ca
    egit_ca = ca & ~px["broken"].to_numpy()                    # eğitimde kullanılan Kaliforniya (kırıklar hariç)
    CA_YANIK = ca & (y0 == 1)
    B, R = w0[CA_YANIK & egit_ca].sum(), w0[CIKAN & egit_ca].sum()
    pi = lambda w: float(np.sum(w[egit_ca] * y0[egit_ca]) / np.sum(w[egit_ca]))
    print(f"Çıkarılan satır: {n:,} | eğitimdeki CA yanık ağırlığının çıkarılan payı: %{100 * R / B:.1f}   (beklenen %22.8)")
    print(f"π_S: %{100 * pi(w0):.2f} → %{100 * pi(w1):.2f}   (beklenen %7.31 → %5.74)")

    kont = {"Yunanistan ağırlıkları aynı": bool(np.array_equal(w0[gr], w1[gr])),
            "Kaliforniya yanmamış ağırlıkları aynı": bool(np.array_equal(w0[ca & (y0 == 0)], w1[ca & (y0 == 0)])),
            "Etiketler aynı": bool(np.array_equal(y0, px["label"].to_numpy())),
            "Çıkarılanların hepsi Kaliforniya yanık": bool(np.all(CA_YANIK[CIKAN]))}
    for k, v in kont.items():
        print(f"  {'✅' if v else '❌'} {k}")
    assert all(kont.values())

    f = pd.DataFrame({"fold": px.loc[egit_ca, "fold"].to_numpy(), "yanik": (w0 * CA_YANIK)[egit_ca],
                      "cikan": (w0 * CIKAN)[egit_ca]})
    fold = f.groupby("fold")[["yanik", "cikan"]].sum()
    print("Fold başına çıkarılan pay %:", {int(k): round(float(v), 1) for k, v in (100 * fold["cikan"] / fold["yanik"]).items()})
    e = pd.DataFrame({"event": px.loc[CA_YANIK, "event"].astype(str).to_numpy(), "w": w0[CA_YANIK],
                      "c": (w0 * CIKAN)[CA_YANIK]}).groupby("event").sum()
    e["pay"] = e["c"] / e["w"]
    print(f"Yangın başına çıkan pay medyanı %{100 * e['pay'].median():.1f} | yarısından fazlasını kaybeden "
          f"{int((e['pay'] > 0.5).sum())}/{len(e)} | hiç yanığı kalmayan {int((e['pay'] >= 0.999).sum())}")

    kayit = {"tarih": time.strftime("%Y-%m-%d %H:%M"), "kural": "CA & label==1 & dNBR_c < esik -> w = 0 (etiket değişmez)",
             "esik": ESIK, "egitim_surum": egitim.SURUM, "cikan_satir": n,
             "cikan_yanik_agirlik_payi": float(R / B), "pi_s_once": pi(w0), "pi_s_sonra": pi(w1),
             "fold_payi": {str(k): float(v) for k, v in (fold["cikan"] / fold["yanik"]).items()},
             "kontroller": kont}
    d_ = egitim.sonuc_dizini(C.OUTPUTS, px)
    json.dump(kayit, open(d_ / "etiket_uyumlastirma.json", "w"), ensure_ascii=False, indent=1)
    print(f"Kaydedildi: {d_ / 'etiket_uyumlastirma.json'}")


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    main()
