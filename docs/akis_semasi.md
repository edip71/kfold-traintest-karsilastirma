# Akış Şeması

PNG sürümü: [akis_semasi.png](akis_semasi.png) (`python docs/akis_semasi_ciz.py` ile üretilir).

```mermaid
flowchart TD
    A(["BAŞLA"]) --> B[/"Ayarlar: k = 5, test oranı = 0.2, 30 seed<br/>Veriyi yükle: 569 örnek, 30 özellik"/]
    B --> C["Etiketleri çevir (1 = kötü huylu)<br/>seed = 0"]
    C --> D["a) Tek bölme: %80 ile eğit, %20 ile test et<br/>1 ölçüm"]
    D --> E["b) 5-katlı CV: 5 tur, her örnek 1 kez test edilir<br/>5 ölçümün ortalaması"]
    E --> F["accuracy, precision, recall, F1 değerlerini<br/>sonuç tablosuna ekle"]
    F --> G{"seed = 29 oldu mu?"}
    G -- "Hayır (seed + 1)" --> D
    G -- "Evet" --> H["Yöntem başına ortalama ± std, min, max hesapla"]
    H --> I["Ek deney: aynı CV'yi k = 2, 3, 5, 10 için tekrarla"]
    I --> J["Bonus: veri sızıntısı<br/>yanlış (önce tüm veriye fit) ve doğru (Pipeline)"]
    J --> K[/"outputs/ klasörüne kaydet:<br/>CSV tablolar, PNG grafikler, MD rapor, JSON ayarlar"/]
    K --> L(["BİTİR"])
```
