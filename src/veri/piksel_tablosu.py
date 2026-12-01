"""Adım 3 — Piksel tablosu.

Çalıştırma:  cd src && python -m veri.piksel_tablosu [--yeniden]
"""
import argparse
import shutil
import time

import h5py
import hdf5plugin  # noqa: F401
import numpy as np
import pandas as pd

import config as C
from veri.ortak import as_tuple, baslik, cabuar_yerel, gerekli

P_BURN, P_UNBURN = 0.20, 0.05
BEKLENEN_SATIR = 10_395_545


def sample_pixels(pre, post, label, valid, rng):
    """Yanıkları P_BURN, yanmamışları P_UNBURN olasılıkla seçer; ağırlık = 1/olasılık."""
    u = rng.random(label.shape)
    keep = valid & (((label == 1) & (u < P_BURN)) | ((label == 0) & (u < P_UNBURN)))
    lab = label[keep].astype(np.int8)
    w = np.where(lab == 1, 1 / P_BURN, 1 / P_UNBURN).astype(np.float32)
    return pre[keep], post[keep], lab, w, keep


def cabuar_rows(inv, yerel):
    parts, ev_stats = [], {}
    use = inv[inv["usable"]].reset_index(drop=True)
    n_fixed = 0
    with h5py.File(yerel, "r") as f:
        for pid, r in use.iterrows():
            g = f[r["key"]]
            pre  = g["pre_fire"][()][..., C.CA_IDX]
            post = g["post_fire"][()][..., C.CA_IDX]
            if r["offset"] == "post_ofset":
                post = np.clip(post.astype(np.int32) - C.OFFSET_DN, 0, None).astype(np.uint16)
                n_fixed += 1
            lab  = g["mask"][()][..., 0].astype(np.int8)
            valid = (pre.max(-1) > 0) & (post.max(-1) > 0)
            rng = np.random.default_rng([C.SEED, 1, pid])
            a, b, y, w, _ = sample_pixels(pre, post, lab, valid, rng)
            codes = as_tuple(r["comments"])
            parts.append(dict(pre=a, post=b, label=y, w=w, clc=np.zeros(len(y), np.uint8),
                              domain="CA", event=r["event"], component=r["event"], patch=pid, patch_pos=1,
                              fold=int(r["fold"]), set="cv", official_set="",
                              flag_suspect=int(bool(r["suspect_change"])), flag_cloud=int(bool({6, 7, 9} & set(codes)))))
            s = ev_stats.setdefault(r["event"], {"burn_px": 0, "valid_px": 0})
            s["burn_px"] += int((lab[valid] == 1).sum()); s["valid_px"] += int(valid.sum())
    print(f"CaBuAr: ofset düzeltilen patch: {n_fixed}   (beklenen 4)")
    return parts, ev_stats


def floga_rows(events, pid0):
    ev = events.set_index("key")
    parts, ev_stats, n_cloud = [], {}, 0
    for year in sorted(C.YEARS):
        src = C.FLOGA_OUT / f"floga_{year}_patches.h5"
        local = C.WORK / src.name
        if not local.exists():
            shutil.copy(src, local)
        meta = pd.read_csv(C.FLOGA_OUT / f"floga_{year}_meta.csv")
        with h5py.File(local, "r") as f:
            for _, m in meta.iterrows():
                i, key = int(m["idx"]), f"{year}_{int(m['event'])}"
                pre, post = f["pre"][i].transpose(1, 2, 0), f["post"][i].transpose(1, 2, 0)
                lab = f["label"][i]
                sp, so = f["scl_pre"][i], f["scl_post"][i]
                cloud_once = np.isin(sp, C.CLOUD_SCL_PX) ^ np.isin(so, C.CLOUD_SCL_PX)     # ^ : yalnızca birinde
                valid = ((sp != 0) & (so != 0) & (pre.max(-1) > 0) & (post.max(-1) > 0)
                         & (lab != 2) & ~cloud_once)
                n_cloud += int((cloud_once & (sp != 0) & (so != 0) & (lab != 2)).sum())
                pid = pid0 + len(parts)
                rng = np.random.default_rng([C.SEED, 2, pid])
                a, b, y, w, keep = sample_pixels(pre, post, (lab == 1).astype(np.int8), valid, rng)
                off_set = ev.loc[key, "official_set"]
                parts.append(dict(pre=a, post=b, label=y, w=w, clc=f["clc"][i][keep].astype(np.uint8),
                                  domain="GR", event=key, component=str(ev.loc[key, "component"]), patch=pid,
                                  patch_pos=int(m["is_pos"]), fold=-1, set=str(ev.loc[key, "our_set"]),
                                  official_set=str(off_set) if pd.notna(off_set) else "",
                                  flag_suspect=0, flag_cloud=0))
                s = ev_stats.setdefault(key, {"burn_px": 0, "valid_px": 0})
                s["burn_px"] += int(((lab == 1) & valid).sum()); s["valid_px"] += int(valid.sum())
    print(f"FLOGA: tek tarihli bulut nedeniyle dışlanan piksel: {n_cloud:,}")
    return parts, ev_stats


def assemble(parts):
    """Patch parçalarını tek tabloda birleştirir; metin sütunları bellek için kategorik yapılır."""
    n = [len(p["label"]) for p in parts]
    cols = {}
    for j, b in enumerate(C.COMMON_BANDS):
        cols[f"pre_{b}"]  = np.concatenate([p["pre"][:, j] for p in parts]).astype(np.uint16)
        cols[f"post_{b}"] = np.concatenate([p["post"][:, j] for p in parts]).astype(np.uint16)
    for k in ["label", "w", "clc"]:
        cols[k] = np.concatenate([p[k] for p in parts])
    for k, dt in [("domain", None), ("event", None), ("component", None), ("patch", np.int32), ("patch_pos", np.int8),
                  ("fold", np.int8), ("set", None), ("official_set", None),
                  ("flag_suspect", np.int8), ("flag_cloud", np.int8)]:
        cols[k] = np.repeat(np.array([p[k] for p in parts]), n)
        if dt is not None:
            cols[k] = cols[k].astype(dt)
    df = pd.DataFrame(cols)
    for k in ["domain", "event", "component", "set", "official_set"]:
        df[k] = df[k].astype("category")
    return df


def olay_tablosu(inv, fl_ev, ca_stats, gr_stats):
    """outputs/events.csv: yangın başına alan, büyüklük sınıfı, küme."""
    u_ = inv[inv["usable"]]
    code11  = u_.groupby("event")["comments"].apply(lambda s: any(11 in as_tuple(c) for c in s))
    fold_of = u_.groupby("event")["fold"].first()
    susp    = u_.groupby("event")["suspect_change"].any()
    offs    = u_.groupby("event")["offset"].first()
    fe = fl_ev.set_index("key")
    rows = []
    for e, s in ca_stats.items():
        rows.append({"domain": "CA", "event": e, "component": e, **s, "fold": int(fold_of[e]), "set": "cv",
                     "code11": bool(code11[e]), "suspect_change": bool(susp[e]), "offset": offs[e], "gap_days": np.nan})
    for e, s in gr_stats.items():
        rows.append({"domain": "GR", "event": e, "component": str(fe.loc[e, "component"]), **s, "fold": -1,
                     "set": fe.loc[e, "our_set"], "code11": False, "suspect_change": False, "offset": "yok",
                     "gap_days": fe.loc[e, "gap_days"]})
    events = pd.DataFrame(rows)
    events["burn_ha"] = events["burn_px"] * 0.04
    events["size"] = pd.cut(events["burn_ha"], [-1, 50, 500, np.inf], labels=["<50 ha", "50-500 ha", ">500 ha"])
    return events


def kontroller(px, events, inv):
    """Sınıf sayıları, ağırlıkların doğruluğu, yangın sayıları, ofset düzeltmesinin tabloya yansıması."""
    wmean = lambda d: np.average(d["label"], weights=d["w"])
    ca, gr = px[px["domain"] == "CA"], px[px["domain"] == "GR"]
    iu = inv[inv["usable"]]
    print(f"Satır: {len(px):,}   (beklenen {BEKLENEN_SATIR:,})")
    print(f"CaBuAr ağırlıklı yanık oranı: {wmean(ca):.4f}   (bütün piksellerle: {iu['n_burn'].sum() / iu['n_valid'].sum():.4f})")
    print(f"FLOGA yanıklı patch'lerde / tümü: {wmean(gr[gr['patch_pos'] == 1]):.4f} / {wmean(gr):.4f}")
    print("Olay sayıları:", px.groupby("domain", observed=True)["event"].nunique().to_dict(), "  (beklenen CA 200, GR 321)")
    e = ca[ca["event"].astype(str).str.startswith("039885ad") & (ca["label"] == 0)]
    d12 = np.median(e["post_B12"].astype(np.int32) - e["pre_B12"].astype(np.int32))
    print(f"Ofset kontrolü, 039885ad yanmamışlar: medyan(post − pre) B12 = {d12:.0f} DN ->",
          "✅ düzeltilmiş" if abs(d12) < 300 else "❌ düzeltme uygulanmamış!")
    print("Olay büyüklüğü:"); print(events.groupby(["domain", "size"], observed=True).size().unstack(fill_value=0).to_string())
    if len(px) != BEKLENEN_SATIR:
        print(f"⚠️ Satır sayısı eski tablodan farklı ({len(px):,} ≠ {BEKLENEN_SATIR:,}): sonraki bütün sonuçlar etkilenir!")


def main(yeniden=False):
    C.klasorleri_hazirla()
    baslik("Piksel tablosu")
    print(C.ozet())
    if C.PIX_FILE.exists() and C.EV_FILE.exists() and not yeniden \
            and "component" in pd.read_csv(C.EV_FILE, nrows=1).columns:
        print(f"{C.PIX_FILE.name} ve {C.EV_FILE.name} zaten var, atlanıyor (yeniden üretmek için --yeniden).")
        return
    gerekli({C.INV_FILE: "cabuar", C.FLOGA_EV: "floga"})
    inv, fl_ev = pd.read_csv(C.INV_FILE), pd.read_csv(C.FLOGA_EV)
    assert {"offset", "suspect_change"} <= set(inv.columns), "Envanterde ofset sütunları yok: 'cabuar' adımını yeniden çalıştırın"
    assert {"component", "our_set"} <= set(fl_ev.columns), "floga_events.csv eski: 'floga' adımını yeniden çalıştırın"

    t0 = time.time()
    ca_parts, ca_stats = cabuar_rows(inv, cabuar_yerel())
    gr_parts, gr_stats = floga_rows(fl_ev, pid0=len(ca_parts))
    px = assemble(ca_parts + gr_parts)
    del ca_parts, gr_parts
    C.PIXEL_DIR.mkdir(parents=True, exist_ok=True)
    px.to_parquet(C.PIX_FILE, index=False)
    events = olay_tablosu(inv, fl_ev, ca_stats, gr_stats)
    events.to_csv(C.EV_FILE, index=False)
    print(f"Oluşturuldu: {len(px):,} satır, {time.time() - t0:.0f} sn -> {C.PIX_FILE}, {C.EV_FILE}")
    kontroller(px, events, inv)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--yeniden", action="store_true", help="tablo varsa bile yeniden üret")
    main(**vars(ap.parse_args()))
