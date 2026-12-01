"""Adım 2 — FLOGA (Yunanistan, hedef) hazırlama.

Çalıştırma:  cd src && python -m veri.floga [--asama kes|bol|hepsi] [--yeniden]
"""
import argparse
import re
import shutil
import subprocess
import time
import urllib.request
from pathlib import Path

import h5py
import hdf5plugin  # noqa: F401
import numpy as np
import pandas as pd

import config as C
from veri.ortak import baslik, out_paths

PATCH = 256
REORDER = [C.FLOGA_BANDS.index(b) for b in C.COMMON_BANDS]   # FLOGA sırası -> ortak sıra
assert [C.FLOGA_BANDS[i] for i in REORDER] == C.COMMON_BANDS

SEA_VALUES     = (1, 3, 253, 255)
SEA_MAX_FRAC   = 0.9
CLOUD_SCL      = 9
CLOUD_MAX_FRAC = 0.05
MIN_VALID_FRAC = 0.5
MIN_RETAINED   = 0.90               # doğrulama: bir yılda yanığın en az %90'ı korunmalı
HDF5_SIGNATURE = b"\x89HDF\r\n\x1a\n"

FLOGA_URL = ("https://www.dropbox.com/scl/fo/3sqbs3tioox7s5vb4jmwl/h/S2%2020m%20-%20MODIS%20500m/"
             "FLOGA_dataset_{year}_sen2_20_mod_500.h5?rlkey=5p3e7wa5al4cy9x34pmtp9g6d&dl=1")
URL_OVERRIDE = {}                   # bir yılın linki değişirse buraya: {2019: "https://..."}
SPLIT_URL = ("https://www.dropbox.com/scl/fi/vq3tl8w5ex23lt1k7z89e/data_split.csv"
             "?rlkey=v3ph1xvfykhiljkg6rzlsytq2&dl=1")
REPO_CONFIG = "https://raw.githubusercontent.com/Orion-AI-Lab/FLOGA/{branch}/configs/config.json"


def pad2d(a, fill=0):
    """2B diziyi PATCH'in katlarına tamamlar. Doldurma değeri 0 = nodata / kara / yanmamış."""
    H, W = a.shape
    nr, nc = -(-H // PATCH), -(-W // PATCH)
    out = np.full((nr * PATCH, nc * PATCH), fill, dtype=a.dtype)
    out[:H, :W] = a
    return out


def wsum(mask_padded):
    """Her 256x256 penceredeki True sayısı -> (nr, nc)."""
    nr, nc = mask_padded.shape[0] // PATCH, mask_padded.shape[1] // PATCH
    return mask_padded.reshape(nr, PATCH, nc, PATCH).sum(axis=(1, 3), dtype=np.int64)


def read_window(ds, r, c, H, W):
    """(C,H,W) diskteki diziden (r,c) penceresini okur; kenardaysa 0 ile tamamlar."""
    r0, c0 = r * PATCH, c * PATCH
    r1, c1 = min(r0 + PATCH, H), min(c0 + PATCH, W)
    a = ds[:, r0:r1, c0:c1]
    out = np.zeros((a.shape[0], PATCH, PATCH), dtype=a.dtype)
    out[:, : r1 - r0, : c1 - c0] = a
    return out


def to_uint16(x):
    """FLOGA bant sırasını ortak sıraya çevirir, int32 -> uint16. Aralık dışı değer sayısını da döndürür."""
    x = x[REORDER]
    n_bad = int(((x < 0) | (x > 65535)).sum())
    return np.clip(x, 0, 65535).astype(np.uint16), n_bad


class PatchWriter:
    """Patch'leri sıkıştırılmış HDF5'e tek tek ekler. chunks=(1,...): her patch ayrı parça (hızlı rastgele erişim)."""
    SPEC = {
        "pre":      ((9, PATCH, PATCH), np.uint16),
        "post":     ((9, PATCH, PATCH), np.uint16),
        "label":    ((PATCH, PATCH),    np.int8),
        "scl_pre":  ((PATCH, PATCH),    np.uint8),
        "scl_post": ((PATCH, PATCH),    np.uint8),
        "sea":      ((PATCH, PATCH),    np.uint8),
        "clc":      ((PATCH, PATCH),    np.uint8),
    }

    def __init__(self, path):
        self.f = h5py.File(path, "w"); self.n = 0
        for k, (shp, dt) in self.SPEC.items():
            self.f.create_dataset(k, shape=(0, *shp), maxshape=(None, *shp), dtype=dt,
                                  chunks=(1, *shp), compression="gzip", compression_opts=4, shuffle=True)
        self.f.attrs["bands"] = C.COMMON_BANDS

    def append(self, **arrs):
        for k, v in arrs.items():
            d = self.f[k]; d.resize(self.n + 1, axis=0); d[self.n] = v
        self.n += 1

    def close(self):
        self.f.close()


def is_hdf5(path):
    """İlk 8 bayt HDF5 imzası mı? (Dropbox hata verirse büyük dosya yerine küçük bir HTML sayfası iner.)"""
    path = Path(path)
    if not path.exists() or path.stat().st_size < 8:
        return False
    with open(path, "rb") as fh:
        return fh.read(8) == HDF5_SIGNATURE


def indir_dosya(url, hedef):
    """wget varsa kaldığı yerden devam ederek (-c), yoksa urllib ile indirir."""
    hedef = Path(hedef); hedef.parent.mkdir(parents=True, exist_ok=True)
    if shutil.which("wget"):
        subprocess.run(["wget", "-c", "-q", "--show-progress", "-O", str(hedef), url], check=True)
    else:
        urllib.request.urlretrieve(url, hedef)


def extract_year(raw_path, year, out_dir, seed=C.SEED, verbose=True):
    """Ham FLOGA yıl dosyasından patch'leri çıkarır: yanıklı patch'lerin hepsi + yangın başına aynı sayıda rastgele"""
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    out_h5 = out_dir / f"floga_{year}_patches.h5"
    w = PatchWriter(out_h5)
    meta, log = [], []
    area = PATCH * PATCH

    with h5py.File(raw_path, "r") as src:
        root = src[str(year)]
        for eid in sorted(root.keys(), key=int):
            t0 = time.time()
            g, a = root[eid], dict(root[eid].attrs)
            H, W = g["label"].shape[1:]
            base_log = {"year": int(year), "event": int(eid), "H": H, "W": W,
                        "pre_date": a["pre_image_date"], "post_date": a["post_image_date"],
                        "pre_file": a["pre_sen2_file"], "post_file": a["post_sen2_file"]}

            if a["pre_sen2_file"] == a["post_sen2_file"]:          # değişim tespit edilemez -> atla
                log.append({**base_log, "skipped": "pre==post", "pos_raw": 0, "pos_kept": 0, "neg_kept": 0,
                            "burn_px_total": 0, "burn_px_kept": 0, "burn_retained": np.nan,
                            "drop_valid": 0, "drop_sea": 0, "drop_cloud": 0, "out_of_range_vals": 0, "sec": 0.0})
                if verbose: print(f"  olay {eid:>4}: ATLANDI (pre ve post aynı dosya)")
                continue

            lab      = pad2d(g["label"][0])
            scl_pre  = pad2d(g["sen2_20_cloud_pre"][0].astype(np.uint8))
            scl_post = pad2d(g["sen2_20_cloud_post"][0].astype(np.uint8))
            sea      = pad2d(np.isin(g["sea_mask"][0], SEA_VALUES).astype(np.uint8))
            clc      = pad2d(g["clc_100_mask"][0])
            valid    = (scl_pre != 0) & (scl_post != 0)

            n_burn       = wsum(lab == 1)
            n_burn_valid = wsum((lab == 1) & valid)
            n_other      = wsum(lab == 2)
            n_valid      = wsum(valid)
            n_sea        = wsum(sea == 1)
            n_c9_pre     = wsum(scl_pre == CLOUD_SCL)
            n_c9_post    = wsum(scl_post == CLOUD_SCL)

            f_valid = n_valid < MIN_VALID_FRAC * area
            f_sea   = n_sea >= SEA_MAX_FRAC * area
            f_cloud = (n_c9_pre > CLOUD_MAX_FRAC * area) | (n_c9_post > CLOUD_MAX_FRAC * area)
            ok = ~(f_valid | f_sea | f_cloud)          # pencere ancak üç kuralın hiçbirine takılmazsa kullanılır
            pos      = (n_burn_valid > 0) & ok
            cand_pos = n_burn_valid > 0
            neg_cand = (n_burn == 0) & ok

            rng = np.random.default_rng([seed, int(year), int(eid)])
            cand_idx = np.flatnonzero(neg_cand)
            n_neg = min(int(pos.sum()), cand_idx.size)
            neg_idx = np.sort(rng.choice(cand_idx, size=n_neg, replace=False)) if n_neg else np.array([], int)

            chosen = [(int(r), int(c), 1) for r, c in zip(*np.nonzero(pos))]
            chosen += [(int(r), int(c), 0) for r, c in zip(*np.unravel_index(neg_idx, pos.shape))]

            n_bad_total = 0
            for r, c, is_pos in chosen:
                pre,  b1 = to_uint16(read_window(g["sen2_20_pre"],  r, c, H, W))
                post, b2 = to_uint16(read_window(g["sen2_20_post"], r, c, H, W))
                n_bad_total += b1 + b2
                rs, cs = slice(r * PATCH, (r + 1) * PATCH), slice(c * PATCH, (c + 1) * PATCH)
                w.append(pre=pre, post=post, label=lab[rs, cs], scl_pre=scl_pre[rs, cs],
                         scl_post=scl_post[rs, cs], sea=sea[rs, cs], clc=clc[rs, cs])
                meta.append({"idx": w.n - 1, "year": int(year), "event": int(eid), "row": r, "col": c,
                             "is_pos": is_pos, "n_burn": int(n_burn_valid[r, c]), "n_other": int(n_other[r, c]),
                             "n_valid": int(n_valid[r, c]), "sea_frac": float(n_sea[r, c] / area)})

            burn_total, burn_kept = int(n_burn_valid.sum()), int(n_burn_valid[pos].sum())
            log.append({**base_log, "skipped": "",
                        "drop_valid": int((cand_pos & f_valid).sum()), "drop_sea": int((cand_pos & f_sea).sum()),
                        "drop_cloud": int((cand_pos & f_cloud).sum()),
                        "pos_raw": int((n_burn > 0).sum()), "pos_kept": int(pos.sum()), "neg_kept": int(n_neg),
                        "burn_px_total": burn_total, "burn_px_kept": burn_kept,
                        "burn_retained": burn_kept / burn_total if burn_total else np.nan,
                        "out_of_range_vals": n_bad_total, "sec": round(time.time() - t0, 1)})
            del lab, scl_pre, scl_post, sea, clc, valid

    w.close()
    meta_p, ev_p = out_dir / f"floga_{year}_meta.csv", out_dir / f"floga_{year}_events.csv"
    pd.DataFrame(meta).to_csv(meta_p, index=False)
    pd.DataFrame(log).to_csv(ev_p, index=False)
    if verbose: print(f"{year}: {len(meta)} patch | {out_h5.stat().st_size / 1e9:.2f} GB")
    return out_h5, meta_p, ev_p


def validate_year(h5_path, meta_path, events_path, n_check=100, min_veg_px=1000):
    """Kesilmiş bir yılı doğrular: satır sayıları, bant sırası (bitkide en parlak bant B8A, B11 > B12),"""
    meta, ev = pd.read_csv(meta_path), pd.read_csv(events_path)
    ok = True

    def fail(msg):
        nonlocal ok; ok = False; print("  ❌", msg)

    with h5py.File(h5_path, "r") as o:
        n = o["pre"].shape[0]
        if n == 0:                                   fail("Hiç patch çıkarılmamış.")
        if n != len(meta):                           fail(f"HDF5 ({n}) ile metadata ({len(meta)}) satır sayısı farklı.")
        if list(o.attrs["bands"]) != C.COMMON_BANDS: fail("Bant listesi beklenen sırada değil.")
        if not ok: return False
        idx = np.sort(meta.loc[meta["is_pos"] == 1, "idx"].values[:n_check])
        pre, scl = o["pre"][idx], o["scl_pre"][idx]

    bands_first = pre.transpose(1, 0, 2, 3).reshape(9, -1)
    veg = (scl == 4).ravel()
    if veg.sum() >= min_veg_px:
        med = np.median(bands_first[:, veg], axis=1)
        b = {name: med[i] for i, name in enumerate(C.COMMON_BANDS)}
        print("  Bitki medyanları (DN):", {k: int(v) for k, v in b.items()})
        if C.COMMON_BANDS[int(np.argmax(med))] != "B8A": fail("Bitkide en yüksek bant B8A değil -> bant sırası şüpheli.")
        if not b["B11"] > b["B12"]:                     fail("Bitkide B11 > B12 değil -> bant sırası şüpheli.")
    else:
        print(f"  ⚠️ Bant kontrolü atlandı: yeterli bitki pikseli yok ({int(veg.sum())}).")

    nod = (scl == 0).ravel()
    nz = int((bands_first[:, nod] != 0).sum())
    if nz: print(f"  ⚠️ SCL=0 piksellerinde sıfırdan farklı değer: {nz}")
    oor = int(ev["out_of_range_vals"].sum())
    if oor: print(f"  ⚠️ Aralık dışı değer: {oor} (0'a kırpıldı)")

    retained = ev["burn_px_kept"].sum() / max(ev["burn_px_total"].sum(), 1)
    if retained < MIN_RETAINED:
        fail(f"Yanık korunma oranı %{100 * retained:.1f} < %{100 * MIN_RETAINED:.0f}")
    skipped = ev.loc[ev["skipped"].fillna("") != "", "event"].tolist()
    if skipped: print(f"  Atlanan olaylar (pre==post): {skipped}")
    print(f"  Patch: {len(meta)} (pozitif {int((meta['is_pos'] == 1).sum())}, negatif {int((meta['is_pos'] == 0).sum())})"
          f" | olay: {len(ev)} | yanık korunan: %{100 * retained:.1f}")
    print("  ✅ Doğrulama geçti" if ok else "  ❌ Doğrulama BAŞARISIZ")
    return ok


def year_done(year):
    return all(p.exists() for p in out_paths(year, C.FLOGA_OUT))


def download_year(year):
    raw = C.RAW_DIR / f"FLOGA_dataset_{year}_sen2_20_mod_500.h5"
    if is_hdf5(raw):
        return raw
    url = URL_OVERRIDE.get(year, FLOGA_URL.format(year=year)).replace("dl=0", "dl=1")
    indir_dosya(url, raw)
    if not is_hdf5(raw):
        raise RuntimeError(f"{year}: inen dosya HDF5 değil. floga.py'deki URL_OVERRIDE'a doğru linki ekleyin.")
    return raw


def process_year(year, keep_raw=False):
    """indir → kes → doğrula → Drive'a kopyala → ham dosyayı sil. Drive'da sonucu olan yıl atlanır."""
    print(f"\n========== {year} ==========")
    if year_done(year):
        print("  Drive'da zaten var, atlanıyor."); return True
    raw = download_year(year)
    local = out_paths(year, C.WORK)
    extract_year(raw, year, out_dir=C.WORK)
    if not validate_year(*local):
        print("  Ham dosya SİLİNMEDİ. Sorunu inceleyin."); return False
    C.FLOGA_OUT.mkdir(parents=True, exist_ok=True)
    for p in local:
        shutil.copy(p, C.FLOGA_OUT / p.name)
    if not keep_raw:
        raw.unlink()
    return True


def bant_sirasi_repo():
    """Bant sırasının yazarların ayar dosyasındaki kaynağı (20 m için B11=6, B12=7, B8A=8). Ağ yoksa uyarı verir;"""
    for branch in ("main", "master"):
        try:
            txt = urllib.request.urlopen(REPO_CONFIG.format(branch=branch), timeout=20).read().decode()
        except Exception:
            continue
        ok = all(re.search(rf'"{b}"\s*:\s*{i}\b', txt) for b, i in [("B11", 6), ("B12", 7), ("B8A", 8)])
        print("Repo bant sırası (B11=6, B12=7, B8A=8):", "✅" if ok else "❌ beklenenden farklı — FLOGA_BANDS'i kontrol edin")
        return ok
    print("⚠️ FLOGA repo config.json indirilemedi; bant sırası yalnızca fiziksel kontrolle doğrulanıyor.")
    return None


def kes():
    baslik("FLOGA: kesme")
    for y in C.YEARS:                     # küçükten büyüğe: hata en ucuz yılda çıksın
        if not process_year(y):
            raise SystemExit(f"{y} doğrulamayı geçemedi.")


def connected_components(events):
    """events: 'key', 'pre_file', 'post_file'. Ortak ürün paylaşan olayları birleştirir (union-find)."""
    parent = {k: k for k in events["key"]}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]      # yol sıkıştırma
            x = parent[x]
        return x

    owner = {}                                 # ürün adı -> o ürünü ilk gören olay
    for k, pre, post in events[["key", "pre_file", "post_file"]].itertuples(index=False):
        for prod in (pre, post):
            if prod in owner:
                parent[find(k)] = find(owner[prod])
            else:
                owner[prod] = k
    return events["key"].map(find)


def group_split(events, frac=(0.6, 0.2, 0.2), weight="pos_kept", seed=C.SEED):
    """Yıl katmanlı, pozitif patch dengeli grup bölmesi (LPT: büyük grup önce, hedefine en uzak kümeye)."""
    names = ("train", "val", "test")
    w         = events.groupby("component")[weight].sum().clip(lower=1)
    comp_year = events.groupby("component")["year"].min()
    rng, assign = np.random.default_rng(seed), {}
    for yr in sorted(comp_year.unique()):
        comps = rng.permutation(comp_year.index[comp_year == yr].values)   # eşitlikleri rastgele boz
        comps = sorted(comps, key=lambda c: -w[c])                          # büyükten küçüğe (kararlı sıralama)
        target = {n: f * w[comps].sum() for n, f in zip(names, frac)}
        load = {n: 0.0 for n in names}
        for c in comps:
            n = max(names, key=lambda k: target[k] - load[k])               # hedefine en uzak küme
            assign[c] = n
            load[n] += w[c]
    return events["component"].map(assign)


def resmi_bolme():
    if not C.SPLIT_CSV.exists():
        indir_dosya(SPLIT_URL, C.SPLIT_CSV)
    official = pd.read_csv(C.SPLIT_CSV)
    assert list(official.columns) == ["year", "event_id", "set"], "Beklenmeyen sütunlar: HTML sayfası inmiş olabilir"
    print(f"Resmi bölme: {len(official)} olay | {official['set'].value_counts().to_dict()}")
    return official


def bol():
    baslik("FLOGA: yıl özeti ve sızıntısız bölme")
    for y in C.YEARS:
        assert year_done(y), f"{y} kesilmemiş: önce --asama kes"
    bant_sirasi_repo()

    rows = []
    for y in sorted(C.YEARS):
        h5, meta_p, ev_p = out_paths(y, C.FLOGA_OUT)
        print(f"--- {y}")
        ok = validate_year(h5, meta_p, ev_p)
        if not ok:
            raise SystemExit(f"{y}: Drive'daki dosyalar doğrulamayı geçmiyor.")
        ev, meta = pd.read_csv(ev_p), pd.read_csv(meta_p)
        rows.append({"yıl": y, "olay": len(ev), "pozitif patch": int((meta["is_pos"] == 1).sum()),
                     "negatif patch": int((meta["is_pos"] == 0).sum()),
                     "yanık korunan %": round(100 * ev["burn_px_kept"].sum() / max(ev["burn_px_total"].sum(), 1), 1)})
    print(pd.DataFrame(rows).set_index("yıl").T.to_string(), "\n   (beklenen toplam 686 pozitif + 686 negatif)")

    ev_all = pd.concat([pd.read_csv(out_paths(y, C.FLOGA_OUT)[2]) for y in C.YEARS], ignore_index=True)
    ev_all["key"]         = ev_all["year"].astype(str) + "_" + ev_all["event"].astype(str)
    ev_all["gap_days"]    = (pd.to_datetime(ev_all["post_date"]) - pd.to_datetime(ev_all["pre_date"])).dt.days
    ev_all["tile"]        = ev_all["post_file"].str.split("_").str[5]       # ör. T34SEG
    ev_all["baseline"]    = ev_all["post_file"].str.split("_").str[3]
    ev_all["skipped"]     = ev_all["skipped"].fillna("")
    ev_all["has_patches"] = ev_all["pos_kept"] > 0

    bl = pd.concat([ev_all["pre_file"].str.split("_").str[3], ev_all["baseline"]])
    ofset_yok = (bl.str[1:].astype(int) < 400).all()
    print("[1] İşleme sürümleri:", sorted(bl.unique()), "->", "✅ ofset yok" if ofset_yok else "❌ N0400+ var!")
    assert ofset_yok, "FLOGA'da N0400+ işleme sürümü var: ofset düzeltmesi gerekir"

    ev_all["component"] = connected_components(ev_all)
    size = ev_all.groupby("component")["key"].size()
    print(f"[2] Olay: {len(ev_all)} | bileşen: {len(size)} | çok olaylı: {(size > 1).sum()} | en büyük: {size.max()} olay")

    off = resmi_bolme().rename(columns={"event_id": "event", "set": "official_set"})
    ev_all = ev_all.merge(off, on=["year", "event"], how="left")
    only_data = ev_all.loc[ev_all["official_set"].isna(), "key"].tolist()
    print(f"[3] Dosyada olup resmi bölmede OLMAYAN olay: {len(only_data)}")

    comp = ev_all.groupby("component").agg(events=("key", list),
                                           official=("official_set", lambda s: sorted(set(s.dropna()))))
    multi = comp[comp["events"].apply(len) > 1].copy()
    multi["LEAK"] = multi["official"].apply(len) > 1
    leaky_keys = {k for ks in multi.loc[multi["LEAK"], "events"] for k in ks}
    print(f"    Resmi bölmede parçalanmış çok olaylı bileşen: {int(multi['LEAK'].sum())} / {len(multi)}")
    for s in ["train", "val", "test"]:
        in_s = ev_all[ev_all["official_set"] == s]
        n_leak = int(in_s["key"].isin(leaky_keys).sum())
        print(f"    Resmi {s:5s}: {n_leak:3d} / {len(in_s):3d} olay sızıntılı bileşende")

    use = ev_all[ev_all["has_patches"]].copy()
    use["our_set"] = group_split(use)
    ev_all = ev_all.drop(columns=["our_set"], errors="ignore").merge(use[["key", "our_set"]], on="key", how="left")
    assert (ev_all.dropna(subset=["our_set"]).groupby("component")["our_set"].nunique() == 1).all(), "Bileşen bölünmüş!"
    print("[4] Bölünen bileşen: 0 ✅")
    pos = ev_all.groupby("our_set")["pos_kept"].sum()
    print("    Pozitif patch:", pos.to_dict(), "| olay:", ev_all["our_set"].value_counts().to_dict(),
          "  (beklenen 412/137/137 patch, 179/68/74 olay)")

    C.OUTPUTS.mkdir(parents=True, exist_ok=True)
    ev_all.to_csv(C.FLOGA_EV, index=False)
    print(f"Kaydedildi: {C.FLOGA_EV} ({len(ev_all)} olay)")


def main(asama="hepsi", yeniden=False):
    C.klasorleri_hazirla()
    print(C.ozet())
    if asama in ("kes", "hepsi"):
        kes()
    if asama in ("bol", "hepsi"):
        if C.FLOGA_EV.exists() and not yeniden and \
                {"component", "our_set"} <= set(pd.read_csv(C.FLOGA_EV, nrows=1).columns):
            print(f"{C.FLOGA_EV.name} zaten var, atlanıyor (yeniden üretmek için --yeniden).")
        else:
            bol()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--asama", choices=["kes", "bol", "hepsi"], default="hepsi")
    ap.add_argument("--yeniden", action="store_true", help="floga_events.csv varsa bile yeniden üret (kesme her zaman önbellekli)")
    main(**vars(ap.parse_args()))
