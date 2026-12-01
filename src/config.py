"""config — bütün yollar ve ortak sabitler tek yerde."""
import os
from pathlib import Path

_COLAB_ROOT = Path("/content/drive/MyDrive/ml_proje")
COLAB = Path("/content").exists()


def _root():
    if os.environ.get("ML_PROJE_ROOT"):
        return Path(os.environ["ML_PROJE_ROOT"])
    if _COLAB_ROOT.exists():
        return _COLAB_ROOT
    return Path(__file__).resolve().parents[1]


ROOT = _root()
OUT_ROOT = Path(os.environ.get("ML_PROJE_CIKTI") or ROOT)

CABUAR_DIR  = ROOT / "data" / "cabuar"
CABUAR_FILE = CABUAR_DIR / "raw" / "patched" / "512x512.hdf5"
FLOGA_DIR   = ROOT / "data" / "floga"
FLOGA_OUT   = FLOGA_DIR / "extracted_v2"
SPLIT_CSV   = FLOGA_DIR / "data_split.csv"           # FLOGA resmi bölme dosyası

OUTPUTS   = OUT_ROOT / "outputs"
FIG       = OUTPUTS / "figures"
PIXEL_DIR = OUT_ROOT / "data" / "pixels"
PIX_FILE  = PIXEL_DIR / "pixels_v2.parquet"
EV_FILE   = OUTPUTS / "events.csv"
INV_FILE  = OUTPUTS / "cabuar_inventory.csv"
FLOGA_EV  = OUTPUTS / "floga_events.csv"
QUALITY   = OUTPUTS / "event_label_quality.csv"

WORK         = Path(os.environ.get("ML_PROJE_WORK") or ("/content/work" if COLAB else ROOT / "work"))
RAW_DIR      = WORK / "floga_raw"                    # FLOGA ham yıl dosyaları (doğrulamadan sonra silinir)
CABUAR_LOCAL = WORK / "cabuar_512.hdf5"

SEED = 42                                            # bütün rastgele işlemler için sabit tohum
YEARS = [2018, 2017, 2020, 2019, 2021]

CABUAR_BANDS = ["B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B09", "B11", "B12"]
FLOGA_BANDS  = ["B02", "B03", "B04", "B05", "B06", "B07", "B11", "B12", "B8A"]   # FLOGA dosyasındaki sıra
COMMON_BANDS = ["B02", "B03", "B04", "B05", "B06", "B07", "B8A", "B11", "B12"]   # bizim ortak sıramız
CA_IDX = [CABUAR_BANDS.index(b) for b in COMMON_BANDS]                           # bantlar ADIYLA eşleniyor
BI = {b: i for i, b in enumerate(COMMON_BANDS)}

OFFSET_DN = 1000
CLOUD_SCL_PX = (8, 9, 10)     # SCL bulut sınıfları (piksel düzeyi)


def klasorleri_hazirla():
    for p in [OUTPUTS, FIG, PIXEL_DIR, WORK, RAW_DIR]:
        p.mkdir(parents=True, exist_ok=True)


def ozet():
    return (f"ROOT={ROOT}" + (f" | ÇIKTI={OUT_ROOT}" if OUT_ROOT != ROOT else "") + f" | WORK={WORK}")
