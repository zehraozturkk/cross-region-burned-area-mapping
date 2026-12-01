import os
import sys
import time
from pathlib import Path
import numpy as np
from sklearn.tree import DecisionTreeClassifier

print("ORTAK KALIP v2 - KARAR AGACI (DT & DT_CORAL) BASLADI", flush=True)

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
    """Kaynak matrisi (CA) kovaryansını hedef (GR) kovaryansına hizalar."""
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


def main():
    t0 = time.time()
    px = bl.load_table(PIX_FILE, QUALITY)
    sets = list(getattr(egitim, "SETS", ["post", "pre_post", "d_idx", "d_idx_m", "d_idx_sec"]))

    for fset in sets:
        print(f"\n=== DT | {fset} ===", flush=True)
        res_dt = egitim.deney(
            px,
            "DT",
            dt_yap,
            IZGARA_DT,
            fset,
            OUTPUTS,
            olcekle=False,
            hizala=None,
            notlar="03_A ortak kalip v2 DT",
        )
        egitim.ozet(res_dt)

        print(f"\n=== DT_CORAL | {fset} ===", flush=True)
        res_coral = egitim.deney(
            px,
            "DT_CORAL",
            dt_yap,
            IZGARA_DT,
            fset,
            OUTPUTS,
            olcekle=False,
            hizala=coral_hizala,
            notlar="03_A ortak kalip v2 DT + CORAL (sadece CA)",
        )
        egitim.ozet(res_coral)

    print(f"\nTamamlandi ({time.time() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()