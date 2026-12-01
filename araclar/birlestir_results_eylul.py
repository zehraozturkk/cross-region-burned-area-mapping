from pathlib import Path
import pandas as pd

DIZIN   = Path(__file__).resolve().parent
DOSYA_1 = DIZIN / "birlesik_results.csv"
DOSYA_2 = DIZIN / "model_results.csv"   
CIKTI   = DIZIN / "model_results_birlesik.csv"

df1 = pd.read_csv(DOSYA_1)
df2 = pd.read_csv(DOSYA_2)

tum_sutunlar = list(dict.fromkeys(list(df1.columns) + list(df2.columns)))
df1 = df1.reindex(columns=tum_sutunlar)
df2 = df2.reindex(columns=tum_sutunlar)

birlesik = pd.concat([df1, df2], ignore_index=True)

anahtar_sutunlar = [
    c for c in ["model", "feature_set", "exp", "küme", "protocol", "etiket", "params"]
    if c in birlesik.columns
]
if anahtar_sutunlar:
    birlesik = birlesik.drop_duplicates(subset=anahtar_sutunlar, keep="last").reset_index(drop=True)
else:
    birlesik = birlesik.drop_duplicates().reset_index(drop=True)

birlesik.to_csv(CIKTI, index=False)

print(f"Toplam satır: {len(birlesik)}")
if "model" in birlesik.columns:
    print(birlesik["model"].value_counts(dropna=False))
