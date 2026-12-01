import os
import sys
import time
from pathlib import Path
import numpy as np
from sklearn.tree import DecisionTreeClassifier

print("HIPOTEZ- KARAR AGACI (CA ETIKET TEMIZLIGI: DT_YCLEAN) BASLADI", flush=True)

SEED = 42

try:
    _DEFAULT_ROOT = Path(__file__).resolve().parents[2]
except NameError:
    _DEFAULT_ROOT = Path.cwd()

ROOT = Path(os.environ.get("BURN_PROJECT_ROOT", _DEFAULT_ROOT))
OUTPUTS = ROOT / "outputs"
SRC = ROOT / "src"
SCRIPT_DIR = Path(__file__).resolve().parent
PIX_FILE = ROOT / "data" / "pixels" / "pixels_v2.parquet"
QUALITY = OUTPUTS / "event_label_quality.csv"

for d in [SCRIPT_DIR, SRC, ROOT]:
    if d.exists() and str(d) not in sys.path:
        sys.path.insert(0, str(d))

import burnlib as bl  # noqa: E402
import egitim  # noqa: E402

IZGARA_DT = {
    "max_depth": [6, 8, 10],
    "min_samples_leaf": [200, 500],
}


def dt_yap(**p):
    return DecisionTreeClassifier(random_state=SEED, **p)


def _cov_shrinkage(X: np.ndarray, reg: float = 1e-4) -> np.ndarray:
    X64 = np.asarray(X, dtype=np.float64)
    if len(X64) <= 1:
        return np.eye(X64.shape[1], dtype=np.float64)
    c = np.cov(X64, rowvar=False, bias=False)
    c = np.atleast_2d(np.asarray(c, dtype=np.float64))
    return c + reg * np.eye(c.shape[0], dtype=np.float64)


def _inv_sqrt_spd(mat: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    vals, vecs = np.linalg.eigh(mat)
    vals = np.maximum(vals, eps)
    return (vecs * (1.0 / np.sqrt(vals))) @ vecs.T


def _sqrt_spd(mat: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    vals, vecs = np.linalg.eigh(mat)
    vals = np.maximum(vals, eps)
    return (vecs * np.sqrt(vals)) @ vecs.T


def coral_hizala(X_src: np.ndarray, X_tgt: np.ndarray | None) -> np.ndarray:
    
    if X_tgt is None or len(X_tgt) == 0:
        return np.asarray(X_src, dtype=np.float32)
    src64 = np.asarray(X_src, dtype=np.float64)
    tgt64 = np.asarray(X_tgt, dtype=np.float64)
    mu_s = src64.mean(axis=0, keepdims=True)
    mu_t = tgt64.mean(axis=0, keepdims=True)
    cov_s = _cov_shrinkage(src64 - mu_s)
    cov_t = _cov_shrinkage(tgt64 - mu_t)
    whitened = (src64 - mu_s) @ _inv_sqrt_spd(cov_s)
    aligned = whitened @ _sqrt_spd(cov_t) + mu_t
    return aligned.astype(np.float32)


def _esik_maskesi_olustur(df, ca_burned, ca_unburned, col: str, q_yanmamis: float):
    
    med_b = df.loc[ca_burned, col].median()
    med_u = ca_unburned[col].median()
    if med_b >= med_u:
        esik = ca_unburned[col].quantile(q_yanmamis)
        return df[col] < esik
    esik = ca_unburned[col].quantile(1.0 - q_yanmamis)
    return df[col] > esik


def ca_etiket_temizle(px, q_yanmamis: float = 0.90):
    """
    Hipotez: CaBuAr sinir ici yanmamis adaciklari (y=1 olup spektral degisimi
    dusuk kalan pikselleri) temizleyerek CA etiketlerini FLOGA tanimina yaklastirir.
    GR (Yunanistan) etiketlerine kesinlikle dokunulmaz.
    """
    df = px.copy()

    y_col = "label" if "label" in df.columns else next(
        (c for c in ["y", "burned", "target"] if c in df.columns), None
    )
    if y_col is None:
        raise ValueError(f"Etiket kolonu bulunamadi. Mevcut kolonlar: {list(df.columns)}")

    ca_mask = None
    for col in ["domain", "set", "official_set", "event"]:
        if col in df.columns:
            s = df[col].astype(str).str.strip().str.upper()
            m = (s == "CA") | s.str.startswith("CA_") | s.str.startswith("CA-")
            if int(m.sum()) > 0:
                ca_mask = m
                break

    if ca_mask is None:
        raise ValueError(f"CA pikselleri bulunamadi. Mevcut kolonlar: {list(df.columns)}")

    dnbr_col = "dNBR" if "dNBR" in df.columns else next(
        (c for c in ["dnbr", "d_nbr"] if c in df.columns), None
    )
    dmirbi_col = "dMIRBI" if "dMIRBI" in df.columns else next(
        (c for c in ["dmirbi", "d_mirbi"] if c in df.columns), None
    )
    if dnbr_col is None and dmirbi_col is None:
        raise ValueError(f"dNBR veya dMIRBI kolonu bulunamadi. Mevcut kolonlar: {list(df.columns)}")

    ca_unburned = df.loc[ca_mask & (df[y_col] == 0)]
    ca_burned = ca_mask & (df[y_col] == 1)
    adacik_mask = ca_burned.copy()

    for col in [dnbr_col, dmirbi_col]:
        if col is not None:
            adacik_mask &= _esik_maskesi_olustur(df, ca_burned, ca_unburned, col, q_yanmamis)

    onceki_pos = int(ca_burned.sum())
    temizlenen = int(adacik_mask.sum())
    df.loc[adacik_mask, y_col] = 0
    sonraki_pos = int((ca_mask & (df[y_col] == 1)).sum())

    print(
        f"[CA Etiket Temizligi | q={q_yanmamis}] "
        f"Onceki CA y=1: {onceki_pos:,} -> Temizlenen adacik: {temizlenen:,} "
        f"(%{100 * temizlenen / max(onceki_pos, 1):.1f}) -> Kalan CA y=1: {sonraki_pos:,}",
        flush=True,
    )
    return df


def main():
    t0 = time.time()
    px_raw = bl.load_table(PIX_FILE, QUALITY)
    px_clean = ca_etiket_temizle(px_raw, q_yanmamis=0.90)

    sets = list(getattr(egitim, "SETS", ["post", "pre_post", "d_idx", "d_idx_m", "d_idx_sec"]))

    for fset in sets:
        print(f"\n=== DT_YCLEAN | {fset} ===", flush=True)
        res_dt = egitim.deney(
            px_clean,
            "DT_YCLEAN",
            dt_yap,
            IZGARA_DT,
            fset,
            OUTPUTS,
            olcekle=False,
            hizala=None,
            notlar="Hipotez deneyi: CA adacik temizligi + DT",
        )
        egitim.ozet(res_dt)

        print(f"\n=== DT_YCLEAN_CORAL | {fset} ===", flush=True)
        res_coral = egitim.deney(
            px_clean,
            "DT_YCLEAN_CORAL",
            dt_yap,
            IZGARA_DT,
            fset,
            OUTPUTS,
            olcekle=False,
            hizala=coral_hizala,
            notlar="Hipotez deneyi: CA adacik temizligi + DT + CORAL",
        )
        egitim.ozet(res_coral)

    print(f"\nTamamlandi ({time.time() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()