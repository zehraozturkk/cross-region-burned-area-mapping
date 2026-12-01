"""Adım 1 — CaBuAr (Kaliforniya, kaynak) hazırlama.

Çalıştırma:  cd src && python -m veri.cabuar [--yeniden]
"""
import argparse

import h5py
import hdf5plugin  # noqa: F401
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config as C
from veri.ortak import baslik, cabuar_yerel, savefig

HF_REPO, HF_FILE = "DarthReca/california_burned_areas", "raw/patched/512x512.hdf5"
OFFSET_THR = 700
B02_CB = C.CABUAR_BANDS.index("B02")

CABUAR_COMMENTS = {
    -1: "(tanımsız — 'yorum yok' varsayımı)",
     0: "Yanık alan eksik bölgede",          1: "Görüntü eksik",
     2: "Küçük yanık alan",                  3: "Maskede küçük kayma",
     4: "Maske tamamen yanlış",              5: "Geniş yanık alan",
     6: "Yanık alanın üzerinde bulut",       7: "Görüntüde çok bulut",
     8: "Yangın devam ediyor",               9: "Yanık alanda kar",
    10: "Maske yanık alandan küçük",        11: "Maske yanık alandan büyük",
    12: "Maske veri olmayan bölgede",       13: "Maskenin bir kısmı alan dışında",
}


def indir():
    """CaBuAr dosyasını Hugging Face'ten indirir (Drive'da varsa atlar) ve yerel diske kopyalar."""
    if C.CABUAR_FILE.exists():
        print(f"Zaten var: {C.CABUAR_FILE.stat().st_size / 1e9:.2f} GB")
    else:
        from huggingface_hub import hf_hub_download
        hf_hub_download(HF_REPO, HF_FILE, repo_type="dataset", local_dir=str(C.CABUAR_DIR))
        print(f"İndirildi: {C.CABUAR_FILE.stat().st_size / 1e9:.2f} GB")
    yerel = cabuar_yerel()
    with h5py.File(yerel, "r") as f:
        keys = list(f.keys())
        n_pre = sum("pre_fire" in f[k] for k in keys)
        print(f"Örnek sayısı: {len(keys)} | pre_fire içeren: {n_pre} | olay (UUID): {len({k.rsplit('_', 1)[0] for k in keys})}"
              "   (beklenen 534 | 356 | 298)")
    return yerel


def cabuar_inventory(path):
    """CaBuAr'daki her örnek için bir satırlık envanter."""
    rows = []
    with h5py.File(path, "r") as f:
        for k in f.keys():
            g = f[k]
            row = {"key": k, "event": k.rsplit("_", 1)[0], "fold": int(g.attrs["fold"]),
                   "comments": tuple(int(x) for x in np.atleast_1d(g.attrs["comments"])),
                   "has_pre": "pre_fire" in g}
            if row["has_pre"]:
                pre, post = g["pre_fire"][()], g["post_fire"][()]          # (512,512,12) uint16
                m = g["mask"][()][..., 0]
                valid = (pre.max(axis=-1) > 0) & (post.max(axis=-1) > 0)
                n_valid = int(valid.sum())
                row.update(
                    n_valid=n_valid, n_burn=int(m[valid].sum()),
                    nodata_ratio=1 - n_valid / valid.size,
                    pre_p5_B02=float(np.percentile(pre[..., B02_CB][valid], 5)) if n_valid else np.nan,
                    post_p5_B02=float(np.percentile(post[..., B02_CB][valid], 5)) if n_valid else np.nan,
                )
            rows.append(row)
    df = pd.DataFrame(rows)
    df["burn_ratio"] = df["n_burn"] / df["n_valid"].where(df["n_valid"] > 0)
    df["code11"]     = df["comments"].apply(lambda c: 11 in c)
    df["usable"]     = df["has_pre"] & (df["n_valid"].fillna(0) > 0) & (df["n_burn"].fillna(0) > 0)
    return df


def kontroller(cb):
    """1.4: kullanılabilirlik, sızıntı, fold dengesi, sınıf dengesizliği, ofset ön kontrolü, kalite kodları."""
    u = cb[cb["usable"]]
    print(f"Toplam: {len(cb)} | pre içeren: {cb['has_pre'].sum()} | kullanılabilir: {len(u)} | olay: {u['event'].nunique()}"
          "   (beklenen kullanılabilir 343, olay 200)")
    print("Tamamen nodata:", int((cb["has_pre"] & (cb["n_valid"] == 0)).sum()),
          "| geçerli bölgede yanık yok:", int((cb["has_pre"] & (cb["n_valid"] > 0) & (cb["n_burn"] == 0)).sum()))

    leak = int((u.groupby("event")["fold"].nunique() > 1).sum())
    print(f"[1] Birden fazla fold'a düşen olay: {leak} ->", "✅" if leak == 0 else "❌")
    assert leak == 0, "Sızıntı: bir yangın birden fazla fold'da"

    print("[2] Fold özeti:")
    print(u.groupby("fold").agg(patch=("key", "count"), olay=("event", "nunique"), yanik_px=("n_burn", "sum")).to_string())
    print(f"[3] Genel yanık oranı: {u['n_burn'].sum() / u['n_valid'].sum():.4f} | patch medyanı: {u['burn_ratio'].median():.4f}")
    print(f"[4] p5_B02 > 1000 olan patch (pre / post): {(u['pre_p5_B02'] > 1000).sum()} / {(u['post_p5_B02'] > 1000).sum()}")

    code_counts = pd.Series([c for cs in u["comments"] for c in cs]).value_counts()
    print("[5] Kalite kodu sıklığı (kullanılabilir patch):")
    for c, n in code_counts.items():
        print(f"   {c:>3} ({CABUAR_COMMENTS.get(c, '?')}): {n}")

    fig, ax = plt.subplots(1, 3, figsize=(16, 4))
    ax[0].hist(u["burn_ratio"], bins=50); ax[0].set_yscale("log")
    ax[0].set_title("Patch başına yanık oranı (log)"); ax[0].set_xlabel("yanık oranı")
    ax[1].hist(u["pre_p5_B02"], bins=60, alpha=.6, label="pre")
    ax[1].hist(u["post_p5_B02"], bins=60, alpha=.6, label="post")
    ax[1].axvline(1000, color="r", ls="--", label="ofset eşiği"); ax[1].legend()
    ax[1].set_title("B02 en karanlık %5 (DN)")
    ax[2].bar(*np.unique(u["fold"], return_counts=True)); ax[2].set_title("Fold başına patch")
    savefig("sekil01_cabuar_envanter")


def ofset_taramasi(yerel, u):
    """2.3: her patch'in YANMAMIŞ piksellerinde post − pre farkının bant bazında medyanı."""
    mvals = set()
    rows = []
    with h5py.File(yerel, "r") as f:
        for _, r in u.iterrows():
            g = f[r["key"]]
            mvals |= set(np.unique(g["mask"][()]).tolist())
            pre  = g["pre_fire"][()][..., C.CA_IDX].astype(np.int32)
            post = g["post_fire"][()][..., C.CA_IDX].astype(np.int32)
            lab  = g["mask"][()][..., 0]
            unb  = (pre.max(-1) > 0) & (post.max(-1) > 0) & (lab == 0)
            d = {b: post[..., C.BI[b]][unb] - pre[..., C.BI[b]][unb] for b in ("B02", "B8A", "B11", "B12")}
            rows.append({"key": r["key"], "event": r["event"], "fold": r["fold"],
                         **{f"m_{b}": float(np.median(v)) if v.size else np.nan for b, v in d.items()},
                         "B12_pozitif_oran": float((d["B12"] > 0).mean()) if unb.any() else np.nan})
    print("Maskede görülen değerler:", sorted(mvals), "->", "✅ ikili" if mvals <= {0, 1} else "❌ 0/1 dışı değer var")
    off = pd.DataFrame(rows)
    off["karar"] = np.select([off["m_B12"] > OFFSET_THR, off["m_B12"] < -OFFSET_THR], ["post_ofset", "pre_ofset"], "yok")
    print("Patch adayları (yalnızca B12):", off["karar"].value_counts().to_dict())
    print(off[off["karar"] != "yok"][["key", "m_B02", "m_B8A", "m_B11", "m_B12", "karar"]].round(1).to_string(index=False))

    fig, ax = plt.subplots(figsize=(9, 3.5))
    ax.hist(off["m_B12"], bins=np.arange(-1500, 1550, 50), color="tab:gray")
    for x in (-OFFSET_THR, OFFSET_THR):
        ax.axvline(x, color="r", ls="--")
    ax.set_yscale("log"); ax.set_xlabel("yanmamışlarda medyan(post − pre), B12, DN"); ax.set_ylabel("patch (log)")
    ax.set_title("Ofset taraması: 0 civarı = ofset yok, ±1000 civarı = ofset")
    savefig("sekil01c_ofset_taramasi")
    return off


def ofset_karari(cb, off):
    """2.4: olayın BÜTÜN patch'lerinde dört bandın HEPSİNDE medyan fark > 700 -> ofset."""
    bands_chk = ["m_B02", "m_B8A", "m_B11", "m_B12"]
    off["all_bands_up"] = (off[bands_chk] > OFFSET_THR).all(axis=1)
    ev_rule = off.groupby("event").agg(n=("key", "size"), n_up=("all_bands_up", "sum"),
                                       n_flag=("karar", lambda s: (s != "yok").sum()))
    ev_rule["offset"]  = ev_rule["n_up"] == ev_rule["n"]                       # bütün patch'lerde bütün bantlar artmış
    ev_rule["suspect"] = (ev_rule["n_flag"] > 0) & ~ev_rule["offset"]          # B12 kuralına takılmış ama ofset değil
    print("Ofset (düzeltilecek):", ev_rule.index[ev_rule["offset"]].tolist(), "  (beklenen ['039885ad…'])")
    print("Şüpheli değişim (düzeltilmeyecek):", ev_rule.index[ev_rule["suspect"]].tolist(), "  (beklenen 4 yangın)")
    cb["offset"] = np.where(cb["event"].isin(ev_rule.index[ev_rule["offset"]]), "post_ofset", "yok")
    cb["suspect_change"] = cb["event"].isin(ev_rule.index[ev_rule["suspect"]])
    return cb


def main(yeniden=False):
    C.klasorleri_hazirla()
    baslik("CaBuAr hazırlama")
    print(C.ozet())
    if C.INV_FILE.exists() and not yeniden:
        cols = set(pd.read_csv(C.INV_FILE, nrows=1).columns)
        if {"offset", "suspect_change"} <= cols:
            print(f"{C.INV_FILE.name} zaten var, atlanıyor (yeniden üretmek için --yeniden).")
            return
    yerel = indir()
    cb = cabuar_inventory(yerel)
    kontroller(cb)
    off = ofset_taramasi(yerel, cb[cb["usable"]])
    cb = ofset_karari(cb, off)
    cb.to_csv(C.INV_FILE, index=False)
    u = cb[cb["usable"]]
    print(f"Kaydedildi: {C.INV_FILE} ({len(cb)} satır) | ofset patch: {int((u['offset'] == 'post_ofset').sum())}"
          f" | suspect_change patch: {int(u['suspect_change'].sum())}   (beklenen 4 | 9)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--yeniden", action="store_true", help="çıktı varsa bile yeniden üret")
    main(**vars(ap.parse_args()))
