# K-Fold ve Train/Test Karşılaştırması

**BGP 215 Bulut Bilişim ve Yapay Zekâ – Dönem Projesi (Konu 13)**
Hazırlayan: Edip Pehlivanlı · Pazartesi 13.00 şubesi

> **Tek cümlelik sonuç:** Aynı model, aynı veri; sadece `random_state` değişince tek bir
> train/test bölmesinin accuracy'si **%93.9 ile %100** arasında oynadı. 5-katlı çapraz doğrulama
> ise **%97.2 – %98.4** aralığında kaldı. Standart sapması yaklaşık **4.4 kat** daha küçük.

---

## 1. Problem

Bir makine öğrenmesi modelinin "ne kadar iyi" olduğunu genellikle veriyi bir kez
%80 eğitim / %20 test olarak bölüp test başarısına bakarak söyleriz. Peki bu tek sayı
ne kadar güvenilir? Bölmeyi değiştirince sonuç da değişiyorsa, raporladığımız başarı
modelin mi yoksa şansın mı?

Bu projede:

1. Aynı modeli **tek train/test bölmesi** ve **5-katlı çapraz doğrulama** ile değerlendirdim.
2. Her iki yöntemi **30 farklı `random_state`** ile tekrarlayıp sonuçların ne kadar oynadığını
   **ortalama ± standart sapma** ile ölçtüm.
3. **(Ek)** k = 2, 3, 5, 10 değerlerinin kararlılığa ve süreye etkisini inceledim.
4. **(Bonus)** Scaler'ı tüm veriye fit ederek bilerek **veri sızıntısı** oluşturdum ve
   `Pipeline` ile nasıl önlendiğini gösterdim. Etkiyi daha net göstermek için ikinci bir
   sızıntı senaryosu (rastgele veride özellik seçimi) ekledim.

## 2. Veri kaynağı

| | |
|---|---|
| Veri seti | Breast Cancer Wisconsin (Diagnostic) |
| Kaynak | UCI Machine Learning Repository – <https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic> |
| Yükleme | `sklearn.datasets.load_breast_cancer()` – <https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_breast_cancer.html> |
| Boyut | 569 örnek, 30 sayısal özellik, 2 sınıf (212 kötü huylu / 357 iyi huylu) |
| Lisans | CC BY 4.0 (UCI) – açık veri, gerçek kişiyi tanımlayan bilgi içermez |
| Erişim tarihi | 13.12.2026 |

Etiketler ters çevrildi (`y = 1 - target`). Böylece **1 = kötü huylu** oldu ve
recall "kötü huylu vakaların ne kadarını yakaladık?" anlamına geliyor.

## 3. Yöntem

- **Model:** `Pipeline(StandardScaler → LogisticRegression(max_iter=1000))`
- **Tek bölme:** `train_test_split(test_size=0.2, stratify=y, random_state=seed)` → 114 test örneği, 1 ölçüm
- **5-katlı CV:** `StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)` + `cross_validate` → 5 ölçümün ortalaması
- **Seed'ler:** 0, 1, …, 29 (30 tekrar)
- **Metrikler:** accuracy, precision, recall, F1 (kurallar gereği sadece accuracy kullanılmadı)

İki yöntem de her turda verinin %80'i ile eğitiyor. Yani fark eğitim verisinin
miktarından değil, **değerlendirmenin kaç ölçüme dayandığından** geliyor.

Akış şeması: [docs/akis_semasi.png](docs/akis_semasi.png) · Mermaid sürümü: [docs/akis_semasi.md](docs/akis_semasi.md)

![Akış şeması](docs/akis_semasi.png)

## 4. Çalıştırma adımları

### Kendi bilgisayarında (Windows)

```powershell
git clone <bu-deponun-adresi>
cd kfold-traintest-karsilastirma
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python kfold_karsilastirma.py
```

macOS/Linux'ta `activate` satırı yerine `source .venv/bin/activate` kullanılır.

### Google Colab'da

```python
!git clone <bu-deponun-adresi>
%cd kfold-traintest-karsilastirma
!pip install -q -r requirements.txt
!python kfold_karsilastirma.py
```

### Ayarları değiştirmek

```bash
python kfold_karsilastirma.py --k 10              # 10-katlı CV
python kfold_karsilastirma.py --test-orani 0.3    # tek bölmede %30 test
python kfold_karsilastirma.py --seed-sayisi 50    # 50 farklı seed
python docs/akis_semasi_ciz.py                    # akış şemasını yeniden çiz
python rapor/rapor_olustur.py                     # PDF raporu outputs/ verisinden yeniden üret
```

PDF rapor: [rapor/Proje_Raporu_Edip_Pehlivanli.pdf](rapor/Proje_Raporu_Edip_Pehlivanli.pdf)

Çalışma süresi normal bir dizüstü bilgisayarda yaklaşık 30 saniyedir.

## 5. Sonuçlar

Tüm tablolar ve grafikler kod tarafından `outputs/` klasörüne yazılır. Ayrıntılı ve
otomatik yorumlu rapor için: [outputs/sonuc_raporu.md](outputs/sonuc_raporu.md)

### 5.1 Ana karşılaştırma (30 seed)

| Yöntem | accuracy (ort ± std) | precision | recall | F1 | accuracy min–max |
|---|---|---|---|---|---|
| Tek train/test bölmesi | 0.9740 ± 0.0131 | 0.9807 ± 0.0182 | 0.9484 ± 0.0319 | 0.9639 ± 0.0187 | 0.9386 – 1.0000 |
| 5-katlı CV | 0.9785 ± 0.0030 | 0.9823 ± 0.0045 | 0.9602 ± 0.0061 | 0.9707 ± 0.0041 | 0.9719 – 0.9842 |

![Dağılım](outputs/01_dagilim_kutu.png)
![Seed bazlı](outputs/02_seed_bazli.png)

**Yorum:**
- Ortalamalar birbirine yakın. Sorun ortalamada değil, **tek ölçümün şansa bağlı olmasında**.
- Tek bölmede seed=4 ile model %93.9 başarılı görünürken seed=29 ile %100 görünüyor. Biri
  "modelim %100 başarılı" diyebilir, öbürü "%94" diyebilir; ikisi de aynı modeli anlatıyor.
- Recall'da oynama daha da büyük (std 0.032 vs 0.006). Test kümesinde sadece ~42 kötü huylu
  örnek var; birkaç tanesinin hangi tarafa düştüğü sonucu ciddi şekilde değiştiriyor.
- **Tek bir bölme neden yanıltıcı?** 114 test örneğinde her örnek accuracy'yi ~0.88 puan
  etkiler. Hangi örneklerin teste düştüğü şansa bağlıdır. CV'de her örnek tam bir kez test
  edilir ve sonuç 5 ölçümün ortalamasıdır, bu yüzden şansın etkisi azalır.

### 5.2 k değerinin etkisi

| k | eğitim oranı | accuracy ort. | seed'ler arası std | kat içi std | süre (sn) |
|---|---|---|---|---|---|
| 2 | %50 | 0.9754 | 0.0045 | 0.0041 | ~0.03 |
| 3 | %67 | 0.9765 | 0.0041 | 0.0076 | ~0.04 |
| 5 | %80 | 0.9785 | 0.0030 | 0.0114 | ~0.07 |
| 10 | %90 | 0.9788 | 0.0027 | 0.0170 | ~0.13 |

![k etkisi](outputs/03_k_etkisi.png)

k büyüdükçe model daha çok veriyle eğitiliyor ve nihai sonuç daha kararlı hale geliyor.
Buna karşılık tek tek katlar daha çok dalgalanıyor, çünkü test parçaları küçülüyor.
Çalışma süresi de k ile yaklaşık doğru orantılı artıyor.

### 5.3 Bonus – Veri sızıntısı

| Senaryo | Yanlış (önce tüm veriye fit) | Doğru (Pipeline) |
|---|---|---|
| A) StandardScaler – gerçek veri | 0.9789 | 0.9785 |
| B) Özellik seçimi (SelectKBest) – tamamen rastgele veri | **0.7930** | **0.5430** |

![Sızıntı](outputs/04_veri_sizintisi.png)

- **A:** Scaler sızıntısının bu veri setindeki etkisi çok küçük (+0.04 puan). Scaler sadece
  ortalama ve std öğreniyor, 569 örnekte bunlar zaten kararlı. Ama yöntem **prensipte yanlış**:
  test verisinin istatistikleri eğitime giriyor.
- **B:** Veride öğrenilecek hiçbir şey yok (etiketler rastgele), yani gerçek başarı ~%50.
  Özellik seçimi CV'den önce tüm veriye yapılınca model **%79** başarılı görünüyor. Bu tamamen
  sızıntıdan geliyor. Pipeline ile doğru yapınca gerçek ortaya çıkıyor: ~%54.
- **Önlem:** Veriden bir şey öğrenen her adım (scaler, özellik seçimi, eksik değer doldurma)
  `Pipeline` içinde olmalı. `cross_validate` o zaman bu adımı her katta yalnızca eğitim
  kısmına fit eder.

## 6. Sınırlılıklar

1. **Tek veri seti, tek model:** Sonuçlar yalnızca Breast Cancer + Lojistik Regresyon için geçerli.
   Daha küçük veya daha dengesiz bir veri setinde tek bölmenin oynaması muhtemelen daha büyük olur.
2. **Veri seti küçük ve "kolay":** Model zaten ~%97–98 başarılı. Farklar puan olarak küçük
   görünüyor ama oransal olarak (std 4.4 kat) anlamlı.
3. **CV de tamamen kararlı değil:** 5-katlı CV'nin sonucu da seed ile ±0.003 oynuyor. Daha
   güvenilir tahmin için `RepeatedStratifiedKFold` kullanılabilir.
4. **Hiperparametre ayarı yok:** `C`, `max_iter` gibi parametreler varsayılan bırakıldı.
   Ayar yapılsaydı, ayar için ayrıca iç içe (nested) CV gerekirdi.
5. **Bağımsız örnek varsayımı:** K-Fold, örneklerin birbirinden bağımsız olduğunu varsayar.
   Zaman serisi veya aynı hastadan birden fazla kayıt olan verilerde `TimeSeriesSplit` veya
   `GroupKFold` gerekir.
6. **Senaryo B sentetik:** Özellik seçimi sızıntısı, etkiyi göstermek için bilerek seçilmiş
   aşırı bir örnektir (200 örnek, 2000 rastgele özellik).

## 7. Klasör yapısı

```
kfold-traintest-karsilastirma/
├── kfold_karsilastirma.py      # ana kod (tüm deneyler, grafikler, rapor)
├── requirements.txt
├── README.md
├── NOTLAR.md                   # ne denedim, ne yanlış gitti, nasıl düzelttim
├── rapor/
│   ├── Proje_Raporu_Edip_Pehlivanli.pdf  # PDF rapor (LMS'ye de yüklenecek)
│   └── rapor_olustur.py        # raporu outputs/ verisinden üreten betik
├── docs/
│   ├── akis_semasi.png         # akış şeması
│   ├── akis_semasi.md          # akış şeması (Mermaid)
│   └── akis_semasi_ciz.py      # şemayı çizen betik
└── outputs/                    # kodun ürettiği tüm çıktılar
    ├── seed_bazli_sonuclar.csv # her seed × yöntem için 4 metrik
    ├── karsilastirma_ozeti.csv # ortalama, std, min, max, aralık
    ├── k_etkisi.csv
    ├── veri_sizintisi.csv
    ├── 01_dagilim_kutu.png
    ├── 02_seed_bazli.png
    ├── 03_k_etkisi.png
    ├── 04_veri_sizintisi.png
    ├── sonuc_raporu.md         # otomatik yorumlu rapor
    └── calisma_bilgisi.json    # ayarlar + kütüphane sürümleri
```

## 8. Kaynaklar (erişim tarihi: 13.12.2026)

- scikit-learn – Cross-validation: <https://scikit-learn.org/stable/modules/cross_validation.html>
- scikit-learn – Common pitfalls (data leakage): <https://scikit-learn.org/stable/common_pitfalls.html>
- scikit-learn – `StratifiedKFold`: <https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedKFold.html>
- scikit-learn – `Pipeline`: <https://scikit-learn.org/stable/modules/generated/sklearn.pipeline.Pipeline.html>
- UCI – Breast Cancer Wisconsin (Diagnostic): <https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic>

Test edilen ortam: Python 3.12.10, scikit-learn 1.10.0, pandas 3.1.2, numpy 2.5.5, matplotlib 3.11.2
(ayrıntı: `outputs/calisma_bilgisi.json`).
