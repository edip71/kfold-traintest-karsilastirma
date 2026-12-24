# NOTLAR – Ne denedim, ne yanlış gitti, nasıl düzelttim

## 13.12.2026 – İlk sürüm

- **Python kurulu değildi.** Bilgisayarda `python` komutu sadece Windows Store kısayoluydu.
  Python 3.12 kuruldu ve projeye ayrı bir sanal ortam (`.venv`) açıldı. `.venv` depoya girmesin
  diye `.gitignore` dosyasına eklendi.
- **Etiketler ters geliyordu.** Breast Cancer veri setinde 1 = iyi huylu. Böyle kalsaydı recall
  "iyi huyluların ne kadarı yakalandı" anlamına gelecekti. `y = 1 - target` ile pozitif sınıf
  "kötü huylu" yapıldı.
- **Karşılaştırmanın adil olması gerekiyordu.** CV tarafında `StratifiedKFold` kullanıldığı için
  tek bölmede de `stratify=y` verildi. İki yöntem de verinin %80'i ile eğitiyor.
- **Bonusta fark neredeyse çıkmadı.** Scaler tüm veriye fit edilince sonuç 0.9785'ten sadece
  0.9789'a çıktı. Sebep: StandardScaler yalnızca ortalama ve std öğreniyor, 569 örnekte test katı
  bunları çok az değiştiriyor. Sızıntının zararını göstermek için ikinci bir senaryo eklendi:
  rastgele veride özellik seçimi. Yanlış yöntem %79, doğru yöntem %54 verdi.
- **Grafiklerde yazılar çakıştı.** Kutu grafiğinde açıklama başlığın üstüne bindi, sızıntı
  grafiğinde "şans seviyesi" yazısı çubuğun altında kaldı. Eksen sınırları genişletildi, yazı
  lejanta taşındı.
- **PDF'te Türkçe karakterler kare çıktı.** Kod kutusundaki Courier yazı tipinde ş, ı, ğ yoktu.
  DejaVu Sans Mono kullanılınca düzeldi.

## 24.12.2026 – Kontrol ve düzeltmeler

- **Standart sapmalar aynı formülle hesaplanmıyordu.** Seed'ler arası std `ddof=1`, kat içi std ise
  NumPy varsayılanı `ddof=0` ile hesaplanıyordu. Hepsi `ddof=1` yapıldı. Ana sonuçlar değişmedi,
  sadece kat içi std değerleri büyüdü (k=5 için 0.0114 → 0.0128).
- **Deneme yapınca teslim çıktıları eziliyordu.** `--k 10` ile çalıştırınca `outputs/` klasörünün
  üstüne yazılıyordu. Artık farklı ayarların sonuçları `outputs_deneme/` klasörüne gidiyor.
- **Anlamsız ayarlar kabul ediliyordu.** `--k 1` uzun bir kütüphane hatasıyla, `--seed-sayisi 1` ise
  `nan` standart sapmayla bitiyordu. Şimdi baştan açıklayıcı bir mesaj veriliyor.
- **Belgelerde hatalar vardı.** README'de `max_iter` için "varsayılan" yazıyordu, oysa kodda 1000
  (varsayılan 100). PDF'te Tablo 2'nin başlığı "5-katlı" diyordu, oysa tabloda k = 2, 3, 5, 10 var.
- **Akış şemasında döngü görünmüyordu.** Karar kutusu ve geri dönüş oku eklenerek yeniden çizildi.
- **Not defteri eksikti.** Konu tanımında istendiği için `kfold_karsilastirma.ipynb` eklendi. Aynı
  fonksiyonları `.py` dosyasından alıyor, böylece iki ayrı kod oluşmuyor.
- **Sonuçlar ayrıca doğrulandı.** 30 seed'in tüm metrikleri `cross_validate` ve `Pipeline`
  kullanılmadan, elle yazılan bir döngüyle yeniden hesaplandı ve CSV ile aynı çıktı.
