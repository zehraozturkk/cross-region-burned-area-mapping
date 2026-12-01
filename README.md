# Cross-Region Generalization of Burned Area Mapping with Sentinel-2

*Sentinel-2 ile yanmış alan tespitinde bölgeler arası genelleme (California → Greece)*

Kaynak bölge **Kaliforniya** (CaBuAr veri seti, Rege Cambrin vd. 2023), hedef bölge **Yunanistan** (FLOGA, Sdraka vd. 2024). Piksel düzeyinde sınıflandırıcılar Kaliforniya'da eğitilip Yunanistan'da test ediliyor (S→T). Sonuç, Yunanistan'ın kendi verisiyle eğitilen modelle (T→T) karşılaştırılıyor. İkisi arasındaki fark **aktarım açığı**.

## Klasör yapısı

```
src/                      çalıştırılabilir kod
  config.py               bütün yollar ve sabitler (tek yer)
  burnlib.py              ortak kütüphane: öznitelikler, metrikler, eşik, load_table/subset/xyw
  egitim.py               ortak deney kalıbı: deney(), etiket_uyumla()
  hazirla.py              veri hattının tamamı tek komutla
  dogrula.py              script'lerin eski defterlerle aynı çıktıyı verdiğinin denetimi
  veri/                   veri hattı adımları (aşağıda)
notebooks/                veriyi tanıma (EDA), deneyler ve analizler
sonuclar/                 bütün modellerin ortak sonuç tablosu (uyumlu etiket)
araclar/defter_temizle.py defterleri gönderime hazırlama (yorum silme)
calistir_colab.ipynb      veri hattını Colab'da çalıştıran iki hücre
requirements.txt
```

## Veri hattı (script)

```bash
cd src
python hazirla.py                    # bütün adımlar; çıktısı olan adım atlanır
python hazirla.py piksel kalite      # yalnızca seçilen adımlar
python hazirla.py --yeniden piksel   # çıktı olsa bile yeniden üret
```

| Adım | Script | Ne yapar | Ürettiği |
|---|---|---|---|
| `cabuar` | `veri/cabuar.py` | İndirir, patch envanteri çıkarır, ESA +1000 ofsetini tarar | `outputs/cabuar_inventory.csv` |
| `floga` | `veri/floga.py` | Yıl yıl indirir, 256×256 patch keser, doğrular; aynı uydu görüntüsünü paylaşan yangınları gruplayıp **sızıntısız** %60/20/20 bölme yapar | `data/floga/extracted_v2/`, `outputs/floga_events.csv` |
| `piksel` | `veri/piksel_tablosu.py` | İki veri setini "bir satır = bir piksel" tablosunda birleştirir. Yanık piksellerin %20'si, yanmamışların %5'i alınır; ağırlık 1/olasılık | `data/pixels/pixels_v2.parquet` (10.4 M satır), `outputs/events.csv` |
| `kalite` | `veri/etiket_kalitesi.py` | Yangın başına "değişimsiz yanık" oranı. %80'i aşan yangınlar "kırık" sayılır ve eğitimden çıkar | `outputs/event_label_quality.csv` |
| `uyumla` | `veri/uyumla.py` | Etiket uyumlaştırma kuralının (CA, yanık, dNBR_c < 0.10 → w = 0) etkisini ölçer | `outputs/uyumlu/etiket_uyumlastirma.json` |

Bütün rastgele işlemler sabit tohumla yapılıyor (`SEED = 42`, patch başına `default_rng([SEED, alan, patch])`). Aynı girdi her çalıştırmada aynı tabloyu verir.

**Yollar.** `config.py`, Colab'da Drive bağlıysa `/content/drive/MyDrive/ml_proje` klasörünü, değilse proje kökünü kullanır. Başka bir klasör için `ML_PROJE_ROOT=/yol python hazirla.py` yazılır.

**Colab'da:** `src/` klasörünü Drive'da `ml_proje/src/` olarak yükleyin, sonra `calistir_colab.ipynb` defterini açın.

## Defterler (`notebooks/`)

Defterler Colab'da, Drive'daki `ml_proje/` klasörü üzerinde çalışır. Bütün defterler tabloyu `burnlib.load_table` ile yükler. Sıra numarası, defterin okuduğu dosyaları hangi adımın ürettiğini gösterir. Harf, defteri yazan ekip üyesini gösterir (A, B, C).

| Defter | Ne yapar | Önkoşul |
|---|---|---|
| `01_4_veri_tanima` | EDA: su maskesi, spektral imza, zamanlama, arazi örtüsü, etiket kalitesi, otomatik patch denetimi, veri kartı | `hazirla.py` |
| `01_ornek_patchler` | Örnek patch görselleri (ofset, pus, kuruma, kıyı, uzun aralık…) | `hazirla.py cabuar floga` |
| `01_6_etiket_uyumlastirma_deneyi` | Etiket uyumlaştırma kuralının modellere etkisini ölçen deney (karar `veri/uyumla.py`'ye taşındı) | `hazirla.py` |
| `02_1_oznitelikler` | Yanma indeksleri, parlaklık farkına dayanıklılık, olay arka planı düzeltmesi, ayrılabilirlik | `hazirla.py` |
| `02_2_esik_ve_aktarim_acigi` | Tek indeks + öğrenilmiş eşik: S→S, S→T, T→T, aktarım açığı ve kaynakları; öznitelik seçimi | `hazirla.py` |
| `03_A*` | Kişi A: lojistik regresyon, karar ağacı, random forest, CORAL | `02_2` |
| `03_B1_lightgbm` | LightGBM (bütün veri, erken durdurma); tavan ayrıştırması, öznitelik merdiveni, örneklem duyarlılığı | `02_2` |
| `03_B2_mlp` | MLP (PyTorch); aynı protokol | `03_B1` |
| `03_B3_oznitelik_onemi` | Permütasyon önemi: S→T ve T→T modelleri aynı özniteliklere mi dayanıyor? | `03_B1`, `03_B2` |
| `03_B4_gmm_sozde_etiket` | Etiketsiz eşik uyarlaması: GMM eşiği, sözde etiket, Saerens öncül düzeltmesi | `03_B1` |
| `03_B5_ortak_kalip` | LightGBM ve MLP, ekibin ortak kalıbıyla (`egitim.deney`) → ortak sonuç tablosu | `hazirla.py` |
| `03_B6_mirbi_zorlama` | Ek analiz: öznitelik alt örneklemesi, monoton kısıt, girdi dropout'u | `hazirla.py` |
| `03_B8_gorsel_fn_teshisi` | Türkiye (Marmaris, Manavgat) hata haritaları; kaçırılan yanıkların teşhisi; seçilen model Türkiye'de | `03_C4`, `04` |
| `03_B9_mekansal_baglam` | Ek analiz: 3×3 / 5×5 / 9×9 komşuluk öznitelikleri | `03_B5`, `03_C*` |
| `03_C*` | Kişi C: kNN, SVM; Yunanistan ve Türkiye görselleri (`03_C4`) | `hazirla.py` |
| `04_model_secimi` | Bütün modeller arasından Kaliforniya CV skoruyla seçim (eşleştirilmiş tek-SE kuralı) | bütün `03` modelleri |

**Çalıştırma sırası:** `hazirla.py` → `01_*`, `02_1`, `02_2` → `03_*` modelleri (A, B5, C) → `04` → `03_B8` bölüm 10. Ek analizler (`01_6`, `03_B1`–`B4`, `B6`, `B9`) ana sonucu değiştirmez.

## Ekibe: kendi defterini ekleme

1. Depoyu klonla: `git clone <repo-adresi>`, sonra `git checkout -b kisi-a` (kendi dalın).
2. Defterini `notebooks/` klasörüne koy. Adlandırma: Kişi A `03_A<n>_<konu>.ipynb`, Kişi C `03_C<n>_<konu>.ipynb` (ör. `03_C4_gorsel_yunanistan_turkiye.ipynb`; `03_B8` ve `03_B9` bu adları ve ürettikleri dosyaları bekliyor).
3. Defteri Colab'da çalıştırılmış (çıktılı) hâliyle indir, sonra temizle:
   ```bash
   python3 araclar/defter_temizle.py --kuru notebooks/03_A1_*.ipynb       # önce yalnızca rapor
   python3 araclar/defter_temizle.py --md-baslik notebooks/03_A1_*.ipynb  # yorumları siler, açıklamaları başlığa indirir
   ```
   Araç çıktılara dokunmaz; kodun davranışının değişmediğini her hücrede denetler.
4. Veri, model ve çıktı dosyalarını ekleme (`data/`, `outputs/`, `*.parquet`, `*.pt`; `.gitignore` bunları zaten dışlıyor). Sonuçların ortak tabloya girmesi için `egitim.deney()` kullanılmalı; birleşik tablo `sonuclar/model_results_birlesik.csv`.
5. `git add notebooks/03_A*.ipynb && git commit -m "Kişi A defterleri" && git push -u origin kisi-a`, sonra pull request aç.

## Ana sonuç

Ortak tablo: `sonuclar/model_results_birlesik.csv` (bütün modeller, uyumlaştırılmış etiket, aynı 5 fold). Yunanistan test kümesi, protokol B (yanıksız patch'ler dahil), micro F1:

| Model, öznitelik seti | Kaliforniya CV | S→T | T→T | Açık |
|---|---|---|---|---|
| **Random forest, `pre_post` (seçilen)** | **0.745** | **0.764** | **0.809** | **0.045** |
| SVM, `pre_post` | 0.736 | 0.773 | 0.805 | 0.032 |
| MLP, `pre_post` | 0.736 | 0.738 | 0.804 | 0.065 |
| LightGBM, `pre_post` | 0.726 | 0.755 | 0.791 | 0.035 |
| LightGBM, `d_idx_sec` | 0.667 | 0.676 | 0.773 | 0.098 |

Model seçimi yalnızca Kaliforniya CV skoruyla yapıldı; Yunanistan ve Türkiye sonuçları seçimden sonra raporlandı. Aynı öznitelik setinde modeller arasındaki fark küçük, öznitelik setleri arasındaki fark büyük.

## Tekrarlanabilirlik

Script'ler, eski defterlerdeki kodun **aynısıdır**. Yalnızca yollar ve kurulum `config.py`'ye taşındı, Colab'a özgü `!komut`lar Python'a çevrildi. `python dogrula.py` bütün türetilmiş dosyaları geçici bir klasöre yeniden üretir ve Drive'dakilerle hücre hücre karşılaştırır.

Doğrulama:
- **Sentetik veri (2026-11-28):** Küçük bir sentetik CaBuAr ve FLOGA üretildi. Üzerinde hem eski veri hazırlama defterlerinin kod hücreleri hem script'ler çalıştırıldı. 20 çıktı dosyasının (parquet, CSV'ler, kesilmiş HDF5 patch'ler) **hepsi birebir aynı** çıktı.
- **Gerçek veri:** Colab'da `python dogrula.py` ile aynı karşılaştırma gerçek veri üzerinde yapılabilir.
