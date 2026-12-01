"""burnlib — yanmış alan projesinin ortak fonksiyonları (veri hattı, 02, 03 ve 04 kullanır)."""
import numpy as np
import pandas as pd

COMMON_BANDS = ["B02", "B03", "B04", "B05", "B06", "B07", "B8A", "B11", "B12"]
DN_MAX = 10000
INDICES = ["NBR", "NBR2", "NDVI", "MIRBI"]
REL_INDICES = ["RdNBR", "RBR"]
RDNBR_FLOOR = 0.001
MODE_RANGE = (-2.0, 2.0)      # olay modu histogramının SABİT aralığı (veriye bağlı değil)


def reflectance(df, prefix, band):
    """DN -> yansıma (0..1). Kırpma iki veri setine AYNI kural uygulansın diye burada, tek yerde."""
    return np.clip(df[f"{prefix}_{band}"].to_numpy(np.float32), 0, DN_MAX) / DN_MAX


WATER_NIR, WATER_SWIR2 = 0.05, 0.03


def water_mask(df):
    """Spektral su maskesi (iki alana AYNI kural). İki tarihte de karanlıksa kalıcı yüzey = su."""
    m = np.ones(len(df), dtype=bool)
    for p in ("pre", "post"):
        m &= (reflectance(df, p, "B8A") < WATER_NIR) & (reflectance(df, p, "B12") < WATER_SWIR2)
    return m


def _nd(a, b):
    den = a + b
    out = np.zeros_like(a)
    np.divide(a - b, den, out=out, where=den > 1e-6)
    return out


def compute_indices(df, prefix):
    B = {b: reflectance(df, prefix, b) for b in ["B04", "B8A", "B11", "B12"]}
    return {
        "NBR":   _nd(B["B8A"], B["B12"]),
        "NBR2":  _nd(B["B11"], B["B12"]),
        "NDVI":  _nd(B["B8A"], B["B04"]),
        "MIRBI": 10 * B["B12"] - 9.8 * B["B11"] + 2,   # Trigg & Flasse (2001)
    }


def weighted_median(x, w):
    o = np.argsort(x)
    cw = np.cumsum(w[o])
    return float(x[o][np.searchsorted(cw, 0.5 * cw[-1])])


def weighted_mode(x, w, lo, hi, bw=0.01, smooth=5):
    """Ağırlıklı histogramın en yüksek tepesi (5 aralıklık yumuşatma). Yanık payı %50'yi aşınca çökmez."""
    ok = np.isfinite(x)
    edges = np.arange(lo, hi + bw, bw)
    h, _ = np.histogram(np.clip(x[ok], lo, hi), bins=edges, weights=w[ok])
    h = np.convolve(h, np.ones(smooth) / smooth, mode="same")
    i = int(np.argmax(h))
    return float(0.5 * (edges[i] + edges[i + 1]))


def add_features(df):
    """İndeksler, farklar (d = pre - post), RdNBR, RBR ve olay medyanı/modu ile düzeltilmiş farklar."""
    pre, post = compute_indices(df, "pre"), compute_indices(df, "post")
    for k in INDICES:
        df[f"{k}_pre"], df[f"{k}_post"] = pre[k], post[k]
        df[f"d{k}"] = pre[k] - post[k]
    nbr_pre = df["NBR_pre"].to_numpy(np.float32)
    df["RdNBR"] = (df["dNBR"] / np.sqrt(np.maximum(np.abs(nbr_pre), RDNBR_FLOOR))).astype(np.float32)  # Miller & Thode (2007)
    df["RBR"]   = (df["dNBR"] / (nbr_pre + 1.001)).astype(np.float32)                                     # Parks vd. (2014)
    ev = df["event"].astype("category").cat.remove_unused_categories()   # alt küme verilirse boş kategoriler hata vermesin
    codes, cats = ev.cat.codes.to_numpy(), ev.cat.categories
    for k in INDICES:
        col = f"d{k}"
        lo, hi = MODE_RANGE
        med, mod = {}, {}
        for e, g in df[[col, "w"]].groupby(ev, observed=True):
            x, ww = g[col].to_numpy(), g["w"].to_numpy()
            med[e], mod[e] = weighted_median(x, ww), weighted_mode(x, ww, lo, hi)
        medv = np.array([med[c] for c in cats], dtype=np.float32)
        modv = np.array([mod[c] for c in cats], dtype=np.float32)
        x = df[col].to_numpy(np.float32)
        df[f"{col}_c"] = (x - medv[codes]).astype(np.float32)
        df[f"{col}_m"] = (x - modv[codes]).astype(np.float32)
    return df


FEATURE_SETS = {
    "post":      [f"post_{b}" for b in COMMON_BANDS] + [f"{k}_post" for k in INDICES],
    "pre_post":  [f"pre_{b}" for b in COMMON_BANDS] + [f"post_{b}" for b in COMMON_BANDS]
                 + [f"{k}_post" for k in INDICES] + [f"d{k}" for k in INDICES],
    "d_idx":     [f"d{k}" for k in INDICES],
    "d_idx_c":   [f"d{k}_c" for k in INDICES],
    "d_idx_m":   [f"d{k}_m" for k in INDICES],
    "d_idx_sec": ["dNBR", "dNBR2", "dNDVI", "dMIRBI_m"],
}


def design_matrix(df, name):
    cols = []
    for c in FEATURE_SETS[name]:
        if c.split("_")[0] in ("pre", "post") and c.split("_")[-1] in COMMON_BANDS:
            cols.append(reflectance(df, c.split("_")[0], c.split("_")[1]))
        else:
            cols.append(df[c].to_numpy(np.float32))
    return np.column_stack(cols)


def confusion(y, pred, w):
    y, pred = y.astype(bool), pred.astype(bool)
    return float(w[y & pred].sum()), float(w[~y & pred].sum()), float(w[y & ~pred].sum())


def scores(tp, fp, fn):
    nan = float("nan")
    p = tp / (tp + fp) if tp + fp > 0 else nan
    r = tp / (tp + fn) if tp + fn > 0 else nan
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else nan
    iou = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else nan
    return {"precision": p, "recall": r, "f1": f1, "iou": iou}


def event_counts(df, pred):
    y, w, pred = df["label"].to_numpy().astype(bool), df["w"].to_numpy(), pred.astype(bool)
    t = pd.DataFrame({"event": df["event"].astype(str).to_numpy(),
                      "tp": w * (y & pred), "fp": w * (~y & pred), "fn": w * (y & ~pred), "tn": w * (~y & ~pred)})
    return t.groupby("event").sum()


def evaluate(df, pred):
    c = event_counts(df, pred)
    out = scores(c["tp"].sum(), c["fp"].sum(), c["fn"].sum())
    cc = c[(c["tp"] + c["fn"]) > 0]
    out["f1_macro"] = float((2 * cc["tp"] / (2 * cc["tp"] + cc["fp"] + cc["fn"])).mean())
    out["n_events"] = int(len(cc))
    tn = c["tn"].sum()
    f1_u = 2 * tn / (2 * tn + c["fp"].sum() + c["fn"].sum()) if tn > 0 else float("nan")
    out["f1_unburnt"], out["f1_both"] = f1_u, (out["f1"] + f1_u) / 2
    return out


def learn_threshold(x, y, w):
    """Tek öznitelik için F1'i en büyük yapan eşik ve yön (kesin çözüm, O(n log n))."""
    o = np.argsort(x, kind="stable")
    xs, pos, neg = x[o], (w * (y == 1))[o], (w * (y == 0))[o]
    P = pos.sum()
    tp_s, fp_s = np.cumsum(pos[::-1])[::-1], np.cumsum(neg[::-1])[::-1]
    starts = np.r_[True, xs[1:] != xs[:-1]]
    f1 = 2 * tp_s / (2 * tp_s + fp_s + (P - tp_s)); f1[~starts] = -1
    i = int(np.argmax(f1))
    best = {"thr": float(xs[i]), "direction": ">=", "f1": float(f1[i])}
    tp_p, fp_p = np.cumsum(pos), np.cumsum(neg)
    ends = np.r_[xs[1:] != xs[:-1], True]
    f1 = 2 * tp_p / (2 * tp_p + fp_p + (P - tp_p)); f1[~ends] = -1
    i = int(np.argmax(f1))
    if f1[i] > best["f1"]:
        best = {"thr": float(xs[i]), "direction": "<=", "f1": float(f1[i])}
    return best


def apply_threshold(x, rule):
    return x >= rule["thr"] if rule["direction"] == ">=" else x <= rule["thr"]


def separability(x, y, w):
    """SI = |ort_yanık - ort_yanmamış| / (std_yanık + std_yanmamış), ağırlıklı. (Filipponi, 2018'de kullanılan biçim)"""
    def ms(v, ww):
        m = np.average(v, weights=ww)
        return m, np.sqrt(np.average((v - m) ** 2, weights=ww))
    m1, s1 = ms(x[y == 1], w[y == 1])
    m0, s0 = ms(x[y == 0], w[y == 0])
    return float(abs(m1 - m0) / (s1 + s0)), float(m1), float(m0)


def bootstrap_gap(c_st, c_tt, n=2000, seed=0, groups=None):
    """EŞLEŞTİRİLMİŞ bootstrap. c_st, c_tt: aynı test olayları için event_counts()."""
    ev = c_st.index.intersection(c_tt.index)
    a, b = c_st.loc[ev, ["tp", "fp", "fn"]], c_tt.loc[ev, ["tp", "fp", "fn"]]
    if groups is not None:
        g = groups.reindex(ev)
        g = g.where(g.notna(), pd.Series(ev, index=ev)).astype(str).to_numpy()
        a, b = a.groupby(g).sum(), b.groupby(g).sum()
    a, b = a.to_numpy(), b.to_numpy()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n, len(a)))
    def f1(m):
        s = m[idx].sum(axis=1)
        return 2 * s[:, 0] / (2 * s[:, 0] + s[:, 1] + s[:, 2])
    fa, fb = f1(a), f1(b)
    q = lambda v: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)))
    return {"f1_st_ci": q(fa), "f1_tt_ci": q(fb), "gap_ci": q(fb - fa), "n_units": int(len(a))}


def load_table(pix_file, quality_file=None):
    """Piksel tablosunu modele hazır hale getirir. HERKES bu fonksiyonu kullanır; sıra sabittir:"""
    px = pd.read_parquet(pix_file)
    px = px[~water_mask(px)].reset_index(drop=True)
    px = add_features(px)
    px["broken"] = False
    if quality_file is not None:
        lq = pd.read_csv(quality_file)
        bad = set(lq.loc[lq["broken"].astype(bool), "event"].astype(str))
        px["broken"] = px["event"].astype(str).isin(bad).to_numpy()
    return px


def subset(px, domain, split=None, fold=None, not_fold=None, train=False, pos_only=False):
    """Tablodan bir parça seçer."""
    m = (px["domain"] == domain).to_numpy()
    if split is not None:    m = m & (px["set"] == split).to_numpy()
    if fold is not None:     m = m & (px["fold"] == fold).to_numpy()
    if not_fold is not None: m = m & (px["fold"] != not_fold).to_numpy()
    if pos_only:             m = m & (px["patch_pos"] == 1).to_numpy()
    if train:                m = m & ~px["broken"].to_numpy()
    return px[m]


def xyw(df, feature_set):
    """Model girdileri: X (öznitelik matrisi), y (etiket), w (ağırlık), groups (bağımsız grup; gruplu CV ve bootstrap için)."""
    return (design_matrix(df, feature_set), df["label"].to_numpy(), df["w"].to_numpy(),
            df["component"].astype(str).to_numpy())
