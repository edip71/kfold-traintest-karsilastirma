# Sonuç Raporu – K-Fold ve Train/Test Karşılaştırması

> Bu dosya `kfold_karsilastirma.py` tarafından otomatik üretilmiştir.
> Çalıştırma zamanı: 2026-12-24 20:29 · seed sayısı: 30 · k: 5 · test oranı: 0.2

## 1. Ana karşılaştırma (30 farklı random_state)

| Yöntem | accuracy (ort ± std) | precision (ort ± std) | recall (ort ± std) | f1 (ort ± std) | accuracy min–max |
|---|---|---|---|---|---|
| Tek train/test bölmesi | 0.9740 ± 0.0131 | 0.9807 ± 0.0182 | 0.9484 ± 0.0319 | 0.9639 ± 0.0187 | 0.9386 – 1.0000 |
| 5-katlı CV | 0.9785 ± 0.0030 | 0.9823 ± 0.0045 | 0.9602 ± 0.0061 | 0.9707 ± 0.0041 | 0.9719 – 0.9842 |

![Dağılım](01_dagilim_kutu.png)
![Seed bazlı](02_seed_bazli.png)

## 2. Otomatik yorum

- Aynı model, aynı veri ve aynı ayarlarla, **yalnızca bölme değiştiğinde** tek train/test
  sonucu **0.9386** (seed=4) ile **1.0000**
  (seed=29) arasında değişti. Fark: **6.14 puan**.
- Tek bölmenin seed'ler arası standart sapması **0.0131**, 5-katlı CV'ninki
  **0.0030**. Tek bölmenin oynaması CV'ninkinin yaklaşık **4.4 katı**.
- İki yöntemin ortalaması birbirine yakın (0.9740 vs 0.9785).
  Sorun ortalamada değil, **tek bir ölçümün şansa bağlı olmasında**: raporlanan tek sayı
  hangi seed'in seçildiğine bağlı.
- CV daha kararlı çünkü her örnek tam 1 kez test ediliyor ve sonuç 5 ölçümün ortalaması.
  Tek bölmede ise 569 örneğin sadece 114 tanesi test ediliyor; her test
  örneği accuracy'yi yaklaşık 0.88 puan etkiliyor.

## 3. k değerinin etkisi

| k | egitim_orani | accuracy_ort | seedler_arasi_std | kat_ici_std_ort | calisma_suresi_sn |
|---|---|---|---|---|---|
| 2 | 0.5000 | 0.9754 | 0.0045 | 0.0058 | 0.0339 |
| 3 | 0.6670 | 0.9765 | 0.0041 | 0.0093 | 0.0504 |
| 5 | 0.8000 | 0.9785 | 0.0030 | 0.0128 | 0.0865 |
| 10 | 0.9000 | 0.9788 | 0.0027 | 0.0179 | 0.1798 |

![k etkisi](03_k_etkisi.png)

- `egitim_orani`: her turda verinin ne kadarı eğitimde kullanılıyor ((k-1)/k).
- `seedler_arasi_std`: k-katlı CV sonucunun seed değişince ne kadar oynadığı.
- `kat_ici_std_ort`: tek bir CV çalıştırmasında katlar arasındaki dalgalanma.
- `calisma_suresi_sn`: bir CV çalıştırmasının ortalama süresi (k büyüdükçe artar).

k=2 değerinden k=10 değerine geçince:

- Nihai sonucun oynaması (seed'ler arası std): 0.0045 → 0.0027
- Tek tek katların dalgalanması (kat içi std): 0.0058 → 0.0179.
  k büyüdükçe her katın test kümesi küçülür, bu yüzden tek bir kat daha oynaktır.
- Süre yaklaşık 5.3 katına çıkıyor, çünkü model k kez eğitiliyor. k=5 ve k=10 yaygın tercihlerdir.

## 4. Bonus – Veri sızıntısı

| senaryo | yontem | accuracy_ort | accuracy_std |
|---|---|---|---|
| A) Scaler (gerçek veri) | Yanlış: önce tüm veriye fit | 0.9789 | 0.0033 |
| A) Scaler (gerçek veri) | Doğru: Pipeline içinde | 0.9785 | 0.0030 |
| B) Özellik seçimi (rastgele veri) | Yanlış: önce tüm veriye fit | 0.7930 | 0.0153 |
| B) Özellik seçimi (rastgele veri) | Doğru: Pipeline içinde | 0.5430 | 0.0262 |

![Sızıntı](04_veri_sizintisi.png)

- **Senaryo A (scaler):** yanlış 0.9789, doğru 0.9785, fark
  +0.04 puan (seed'ler arası std: 0.30 puan). StandardScaler sadece
  ortalama ve std öğrendiği için sızıntının etkisinin küçük olması beklenir; yöntem yine de **yanlış**,
  çünkü test verisi eğitime bilgi taşıyor.
- **Senaryo B (özellik seçimi, rastgele veri):** yanlış 0.7930, doğru 0.5430.
  Veride öğrenilecek hiçbir şey yokken yanlış yöntem modeli başarılı gösteriyor; doğru yöntem
  şans seviyesine (0.50) yakın kalıyor. Tam 0.50 çıkmaması normal: sadece 200 örnekte tesadüfi sapma
  yaklaşık ±0.035'tir (√(0.5·0.5/200)). Sızıntı, etiketlere bakan adımlarda çok daha tehlikeli.
- **Çözüm:** veriden bir şey öğrenen her ön işleme adımını (scaler, özellik seçimi, eksik değer
  doldurma…) `Pipeline` içine koymak. Böylece `cross_validate` her katta bu adımı yalnızca eğitim
  kısmına fit eder.
