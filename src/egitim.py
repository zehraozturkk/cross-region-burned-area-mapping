"""Ortak deney kalıbı: deney(), etiket_uyumla()."""
SURUM = 4
import json, time
from itertools import product
from pathlib import Path
import numpy as np
import pandas as pd
import burnlib as bl

SEED = 42
N_TUNE = 100_000      # ayar seçimi sırasında her eğitimin örneklemi
N_TRAIN = 300_000     # son modelin eğitim örneklemi
N_CV_VAL = 200_000
SETS = ["post", "pre_post", "d_idx", "d_idx_m", "d_idx_sec"]
UYARLAMASIZ, HIZALAMALI = ["post", "pre_post", "d_idx"], ["d_idx_m", "d_idx_sec"]


ESIK_DEGISIM = 0.10
UYUMLU_DIZIN = "uyumlu"


def etiket_durumu(px):
    return "uyumlu" if "etiket_disi" in px.columns else "orijinal"


def etiket_uyumla(px, esik=ESIK_DEGISIM):
    """Kaliforniya etiketlerini FLOGA'nın tanımına yaklaştırır (YERİNDE; load_table'dan hemen sonra, bir kez)."""
    assert etiket_durumu(px) == "orijinal", "tablo zaten uyumlaştırılmış (etiket_uyumla iki kez çağrıldı)"
    m = (((px["domain"] == "CA") & (px["label"] == 1)).to_numpy()
         & (px["dNBR_c"].to_numpy() < esik))
    w = px["w"].to_numpy(copy=True)
    w[m] = 0
    px["w"] = w
    px["etiket_disi"] = m
    return int(m.sum())


def sonuc_dizini(outputs, px):
    """Uyumlaştırılmış tablo -> outputs/uyumlu/ (ana sonuçlar); orijinal -> outputs/ (eski sonuçlar, duyarlılık analizi)."""
    d = Path(outputs) / UYUMLU_DIZIN if etiket_durumu(px) == "uyumlu" else Path(outputs)
    (d / "preds").mkdir(parents=True, exist_ok=True)
    return d


def ornekle(df, n, seed=SEED, orantili=False):
    """Eğitim örneklemi."""
    rng = np.random.default_rng(seed)
    if orantili:
        p = df["w"].to_numpy(np.float64); p = p / p.sum()
        idx = np.sort(rng.choice(len(df), size=min(n, len(df)), replace=False, p=p))
        out = df.iloc[idx].copy(); out["w"] = 1.0
        return out
    if len(df) <= n:
        return df
    return df.iloc[np.sort(rng.choice(len(df), size=n, replace=False))]


class Olcek:
    """Standart ölçekleme: ortalama ve standart sapma YALNIZCA eğitim matrisinden."""
    def __init__(self, X):
        self.m = X.mean(0); self.s = X.std(0); self.s[self.s == 0] = 1.0
    def __call__(self, X):
        return ((X - self.m) / self.s).astype(np.float32)


def skor_al(model, X):
    """Modelin 'yanık' skoru: olasılık varsa olasılık, yoksa karar fonksiyonu."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1].astype(np.float32)
    return model.decision_function(X).astype(np.float32)


def esik_sec(skor, y, w):
    """Ağırlıklı F1'i en büyük yapan eşik; kural: skor >= eşik ise yanık."""
    o = np.argsort(-skor, kind="stable")
    s, pos, neg = skor[o], (w * (y == 1))[o], (w * (y == 0))[o]
    tp, fp, P = np.cumsum(pos), np.cumsum(neg), pos.sum()
    f1 = 2 * tp / (2 * tp + fp + (P - tp))
    son = np.r_[s[1:] != s[:-1], True]            # eşit skorlar birlikte içeride kalsın
    f1 = np.where(son, f1, -1.0)
    i = int(np.argmax(f1))
    return float(s[i]), float(f1[i])


def egit(model_yap, params, df, feature_set, olcekle, hizala=None, X_hedef=None):
    """Bir model eğitir. Dönen: (model, ölçek)."""
    X, y, w, _ = bl.xyw(df, feature_set)
    if hizala is not None:
        X = hizala(X, X_hedef)
    sc = Olcek(X) if olcekle else None
    m = model_yap(**params)
    Xs = sc(X) if sc else X
    try:
        m.fit(Xs, y, sample_weight=w)
    except TypeError:                            # sample_weight almayan model (ör. kNN)
        if not np.allclose(w, 1.0):
            raise TypeError(f"{type(m).__name__} sample_weight almıyor: deney(..., orantili=True) ile çalıştırın")
        m.fit(Xs, y)
    return m, sc


def tahmin(m, sc, df, feature_set, hizala=None, X_hedef=None):
    X = bl.design_matrix(df, feature_set)
    if hizala is not None:
        X = hizala(X, X_hedef)
    return skor_al(m, sc(X) if sc else X)


def degerlendir(df, skor, thr):
    """Protokol B (bütün patch'ler) ve A (yalnızca yanıklı patch'ler) için burnlib.evaluate."""
    pred = skor >= thr
    pos = (df["patch_pos"] == 1).to_numpy()
    return {"B": bl.evaluate(df, pred), "A": bl.evaluate(df[pos], pred[pos])}


def deney(px, model_adi, model_yap, izgara, feature_set, out_dir, olcekle=True, orantili=False,
          n_tune=N_TUNE, n_train=N_TRAIN, hizala=None, notlar=""):
    """Bir model + bir öznitelik seti için S→S, S→T, T→T."""
    t0 = time.time()
    assert px["broken"].any(), ("Hiç kırık yangın işaretlenmemiş: px kalite dosyasıyla yüklenmeli -> "
                                "bl.load_table(PIX_FILE, OUTPUTS / 'event_label_quality.csv')")
    out_dir = Path(out_dir); (out_dir / "preds").mkdir(parents=True, exist_ok=True)
    etiket = etiket_durumu(px)
    if (out_dir / "model_results.csv").exists():
        _var = pd.read_csv(out_dir / "model_results.csv")
        _var = set(_var["etiket"].fillna("orijinal")) if "etiket" in _var else {"orijinal"} if len(_var) else set()
        assert _var <= {etiket}, (f"{out_dir}/model_results.csv '{', '.join(sorted(_var))}' etiketli sonuç içeriyor, bu tablo "
                                  f"'{etiket}'. Uyumlaştırılmış tablo için out_dir = egitim.sonuc_dizini(OUTPUTS, px) kullanın.")
    kombinasyonlar = [dict(zip(izgara, v)) for v in product(*izgara.values())] or [{}]
    assert len(kombinasyonlar) <= 6, "ızgara en fazla 6 kombinasyon olmalı"

    CA_TR = bl.subset(px, "CA", train=True)
    GR_TR = bl.subset(px, "GR", split="train", train=True)
    GR_VAL, GR_TEST = bl.subset(px, "GR", split="val"), bl.subset(px, "GR", split="test")
    X_hedef = (bl.design_matrix(ornekle(bl.subset(px, "GR", split="train"), n_tune, seed=SEED + 7), feature_set)
               if hizala else None)
    secici = (lambda d, n, s: ornekle(d, n, seed=s, orantili=orantili))

    folds = sorted(int(k) for k in CA_TR["fold"].unique())
    cv_val = {k: ornekle(bl.subset(px, "CA", fold=k), N_CV_VAL, seed=SEED + k) for k in folds}
    oof = {}
    for j, p in enumerate(kombinasyonlar):
        parca = []
        for k in folds:
            m, sc = egit(model_yap, p, secici(CA_TR[CA_TR["fold"] != k], n_tune, SEED + k), feature_set, olcekle, hizala, X_hedef)
            v = cv_val[k]                         # Kaliforniya fold'u: kaynak veri, hizalama uygulanır
            parca.append((k, v["label"].to_numpy(), v["w"].to_numpy(), tahmin(m, sc, v, feature_set, hizala, X_hedef),
                          ~v["broken"].to_numpy()))
        oof[j] = parca
    def havuz(j, haric=None):
        sec = [t for t in oof[j] if t[0] != haric]
        ok = np.concatenate([t[4] for t in sec])
        return (np.concatenate([t[3] for t in sec])[ok], np.concatenate([t[1] for t in sec])[ok],
                np.concatenate([t[2] for t in sec])[ok])
    cv_f1 = [esik_sec(*[havuz(j)[i] for i in (0, 1, 2)])[1] for j in range(len(kombinasyonlar))]
    j_st = int(np.argmax(cv_f1)); p_st = kombinasyonlar[j_st]
    thr_st = esik_sec(*havuz(j_st))[0]

    sonuc = []
    for k, y, w, s, _ in oof[j_st]:
        thr_k = esik_sec(*havuz(j_st, haric=k))[0]
        v = cv_val[k]
        m_ = bl.evaluate(v, s >= thr_k)
        sonuc.append({"exp": "S→S", "küme": f"fold{k}", "protocol": "CA", "thr": thr_k, **m_})

    m_st, sc_st = egit(model_yap, p_st, secici(CA_TR, n_train, SEED), feature_set, olcekle, hizala, X_hedef)

    yv, wv = GR_VAL["label"].to_numpy(), GR_VAL["w"].to_numpy()
    tt = []
    for p in kombinasyonlar:
        m, sc = egit(model_yap, p, secici(GR_TR, n_tune, SEED), feature_set, olcekle)
        tt.append(esik_sec(tahmin(m, sc, GR_VAL, feature_set), yv, wv)[1])
    p_tt = kombinasyonlar[int(np.argmax(tt))]
    m_tt, sc_tt = egit(model_yap, p_tt, secici(GR_TR, n_train, SEED), feature_set, olcekle)
    thr_tt = esik_sec(tahmin(m_tt, sc_tt, GR_VAL, feature_set), yv, wv)[0]

    for kume, d in [("doğrulama", GR_VAL), ("test", GR_TEST)]:
        s_st = tahmin(m_st, sc_st, d, feature_set)
        s_tt = tahmin(m_tt, sc_tt, d, feature_set)
        for exp, s, thr in [("S→T", s_st, thr_st), ("T→T", s_tt, thr_tt)]:
            for prot, mm in degerlendir(d, s, thr).items():
                sonuc.append({"exp": exp, "küme": kume, "protocol": prot, "thr": thr, **mm})
            pd.DataFrame({"row": d.index.to_numpy(), "event": d["event"].astype(str).to_numpy(), "skor": s}).to_parquet(
                out_dir / "preds" / f"{model_adi}__{feature_set}__{exp.replace('→', '')}__{'val' if kume == 'doğrulama' else 'test'}.parquet", index=False)

    res = pd.DataFrame(sonuc)
    res.insert(0, "feature_set", feature_set); res.insert(0, "model", model_adi)
    res["params"] = [json.dumps(p_st if e in ("S→S", "S→T") else p_tt, ensure_ascii=False) for e in res["exp"]]
    res["notlar"] = notlar
    res["etiket"] = etiket
    res["sure_sn"] = round(time.time() - t0)
    yol = out_dir / "model_results.csv"
    eski = pd.read_csv(yol) if yol.exists() else pd.DataFrame()
    if len(eski):
        eski = eski[~((eski["model"] == model_adi) & (eski["feature_set"] == feature_set))]
    pd.concat([eski, res], ignore_index=True).to_csv(yol, index=False)
    res.attrs["modeller"] = {"S→T": (m_st, sc_st), "T→T": (m_tt, sc_tt)}
    return res


def ozet(res):
    """Tek deneyin özeti: test, micro F1, protokol A ve B; S→S fold ortalaması."""
    t = res[res["küme"] == "test"].pivot_table(index="protocol", columns="exp", values="f1")
    t["Açık"] = t["T→T"] - t["S→T"]
    ss = res[res["exp"] == "S→S"]["f1"]
    print(f"S→S: {ss.mean():.3f} ± {ss.std():.3f} | süre {int(res['sure_sn'].iloc[0])} sn")
    print(t.round(3).to_string())
    return t
