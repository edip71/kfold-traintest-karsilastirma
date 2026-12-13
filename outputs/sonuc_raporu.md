# Sonuç Raporu – K-Fold ve Train/Test Karşılaştırması

> Bu dosya `kfold_karsilastirma.py` tarafından otomatik üretilmiştir.
> Çalıştırma zamanı: 2026-12-13 21:59 · seed sayısı: 30 · k: 5 · test oranı: 0.2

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
  **0.0030**. Yani tek bölme yaklaşık **4.4 kat** daha fazla oynuyor.
- İki yöntemin ortalaması birbirine yakın (0.9740 vs 0.9785).
  Sorun ortalamada değil, **tek bir ölçümün şansa bağlı olmasında**: raporlanan tek sayı
  hangi seed'in seçildiğine bağlı.
- CV daha kararlı çünkü her örnek tam 1 kez test ediliyor ve sonuç 5 ölçümün ortalaması.
  Tek bölmede ise sadece 114 örnek test ediliyor; her test
  örneği accuracy'yi yaklaşık 0.88 puan etkiliyor.

## 3. k değerinin etkisi

| k | egitim_orani | accuracy_ort | seedler_arasi_std | kat_ici_std_ort | calisma_suresi_sn |
|---|---|---|---|---|---|
| 2 | 0.5000 | 0.9754 | 0.0045 | 0.0041 | 0.0260 |
| 3 | 0.6670 | 0.9765 | 0.0041 | 0.0076 | 0.0398 |
| 5 | 0.8000 | 0.9785 | 0.0030 | 0.0114 | 0.0651 |
| 10 | 0.9000 | 0.9788 | 0.0027 | 0.0170 | 0.1347 |

![k etkisi](03_k_etkisi.png)

- `egitim_orani`: her turda verinin ne kadarı eğitimde kullanılıyor ((k-1)/k).
- `seedler_arasi_std`: k-katlı CV sonucunun seed değişince ne kadar oynadığı.
- `kat_ici_std_ort`: tek bir CV çalıştırmasında katlar arasındaki dalgalanma.
- `calisma_suresi_sn`: bir CV çalıştırmasının ortalama süresi (k büyüdükçe artar).

Gözlem: k=2 iken seed'ler arası std 0.0045,
k=10 iken 0.0027. k büyüdükçe **nihai sonuç** daha kararlı
oluyor, ama **tek tek katlar** daha çok dalgalanıyor (kat içi std 0.0041 →
0.0170), çünkü her katın test kümesi küçülüyor. Bedeli de süre:
k=10, k=2'ye göre yaklaşık
5.2 kat yavaş. 5 ve 10 yaygın bir denge noktasıdır.

## 4. Bonus – Veri sızıntısı

| senaryo | yontem | accuracy_ort | accuracy_std |
|---|---|---|---|
| A) Scaler (gerçek veri) | Yanlış: önce tüm veriye fit | 0.9789 | 0.0033 |
| A) Scaler (gerçek veri) | Doğru: Pipeline içinde | 0.9785 | 0.0030 |
| B) Özellik seçimi (rastgele veri) | Yanlış: önce tüm veriye fit | 0.7930 | 0.0153 |
| B) Özellik seçimi (rastgele veri) | Doğru: Pipeline içinde | 0.5430 | 0.0262 |

![Sızıntı](04_veri_sizintisi.png)

- **Senaryo A (scaler):** yanlış 0.9789, doğru 0.9785, fark
  +0.04 puan. StandardScaler sadece ortalama ve std öğrendiği için
  bu veri setinde sızıntının etkisi küçük; ama yöntem yine de **yanlış**, çünkü test verisi eğitime
  bilgi taşıyor.
- **Senaryo B (özellik seçimi, rastgele veri):** yanlış 0.7930, doğru 0.5430.
  Veride öğrenilecek hiçbir şey yokken yanlış yöntem modeli başarılı gösteriyor; doğru yöntem gerçeği
  (≈0.50, yazı-tura) gösteriyor. Sızıntı, veriden "öğrenen" adım ne kadar güçlüyse o kadar tehlikeli.
- **Çözüm:** veriden bir şey öğrenen her ön işleme adımını (scaler, özellik seçimi, eksik değer
  doldurma…) `Pipeline` içine koymak. Böylece `cross_validate` her katta bu adımı yalnızca eğitim
  kısmına fit eder.
