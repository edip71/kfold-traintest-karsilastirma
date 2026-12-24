# NOTLAR – Ne denedim, ne yanlış gitti, nasıl düzelttim

## 13.12.2026

- **Ortam:** Bilgisayarımda Python kurulu değildi; `python` yazınca Windows Store açılıyordu.
  `winget install Python.Python.3.12` ile Python 3.12 kurdum. Projeye ayrı bir sanal ortam
  (`.venv`) açtım, böylece kütüphaneler sistemi kirletmiyor. `.venv` klasörünü `.gitignore`'a ekledim.
- **Veri seti seçimi:** İndirme ya da hesap gerektirmediği için scikit-learn'deki Breast Cancer
  veri setini seçtim. İlk fark ettiğim şey, orijinal etiketlerde 1'in "iyi huylu" olmasıydı.
  Bu durumda recall "iyi huyluları ne kadar yakaladık" anlamına geliyordu, bu da tıbbi açıdan
  anlamsız. `y = 1 - target` ile etiketleri ters çevirip pozitif sınıfı "kötü huylu" yaptım.
- **Adil karşılaştırma:** Önce tek bölmede `stratify` kullanmamayı düşündüm. Ama CV tarafında
  `StratifiedKFold` kullandığım için tek bölmede de `stratify=y` verdim. Böylece fark
  tabakalamadan değil, gerçekten ölçüm sayısından geliyor. İki yöntem de her turda verinin
  %80'i ile eğitiyor (test_size=0.2 ↔ k=5).
- **Bonus'ta beklenmedik sonuç:** Scaler'ı tüm veriye fit ederek sızıntı oluşturdum ama fark
  neredeyse sıfır çıktı (0.9789 vs 0.9785). İlk başta kodda hata yaptığımı düşündüm. Sonra
  StandardScaler'ın sadece ortalama ve standart sapma öğrendiğini, 569 örnekte bu değerlerin
  test katı eklense de çok az değiştiğini anladım. Sızıntının gerçekten tehlikeli olduğunu
  göstermek için ikinci bir senaryo ekledim: tamamen rastgele veride özellik seçimini
  CV'den önce yapınca model %79 başarılı göründü, doğru yapınca ~%54 (şans seviyesi) çıktı.
- **Grafik sorunları:** İlk çizimde kutu grafiğindeki "std / aralık" yazısı başlıkla üst üste
  bindi. Seed grafiğinde sağdaki "en şanslı bölme" yazısı kesildi. Sızıntı grafiğinde de
  lejant sayı etiketlerinin üstüne geldi. y-ekseni üst sınırını büyütüp, x-ekseni sınırını
  genişletip, lejantı ortaya alarak düzelttim.
- **Çıktıların koddan gelmesi:** Rapordaki yorumları elle yazmak yerine `rapor_yaz()`
  fonksiyonuna sayıları koddan çektirdim. Kod tekrar çalışınca `outputs/sonuc_raporu.md`
  güncel sayılarla yeniden oluşuyor.
- **PDF rapor:** Raporu elle yazıp sayıları kopyalamak yerine `rapor/rapor_olustur.py` ile
  ürettim. Sayılar doğrudan `outputs/` klasöründeki CSV'lerden okunuyor, bu yüzden rapor ile
  kodun çıktısı her zaman aynı. İlk denemede kod kutusundaki Türkçe karakterler kare çıktı
  (Courier yazı tipinde ş, ı, ğ yok). DejaVu Sans Mono kullanarak düzelttim. Tablo 1'de
  sayılar hücreye sığmayıp bölündüğü için tabloyu "satırlar metrik, sütunlar yöntem"
  şeklinde çevirdim.

## 24.12.2026

- **Teslim kuralları değişti:** LMS'deki ödev sayfasında teslimin, metin kutusuna konu
  numarası/ad ve public GitHub linki yazılarak ve deponun ZIP dosyası (en fazla 5 MB)
  yüklenerek yapılacağı yazıyor. ZIP'in içinde .py, outputs/ ve PDF zaten bulunduğu için
  maildeki "ayrı ayrı yükleme" şartı da karşılanıyor.
- **Rapor güncellendi:** GitHub deposu açıldığı için `rapor_olustur.py` içindeki
  `GITHUB_ADRESI` değişkenine depo linkini yazdım ve PDF'i yeniden ürettim. Artık kapakta
  GitHub adresi görünüyor.

## Sonraki günler için yapılacaklar

- [x] GitHub deposunu aç ve push et
- [ ] Sunum için canlı değişiklik provası (`--k 10`, `--test-orani 0.3`, `max_iter` değişikliği)
- [ ] Yedek ekran görüntüsü / 15 sn ekran kaydı
- [ ] LMS'ye yükleme: .py + outputs + PDF (son: 27.12.2026 23:59)
