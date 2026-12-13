# Akış Şeması

PNG sürümü: [akis_semasi.png](akis_semasi.png) (`python docs/akis_semasi_ciz.py` ile üretilir).

```mermaid
flowchart TD
    A([BAŞLA<br/>k=5, test_orani=0.2, seed sayısı=30]) --> B[Veriyi yükle<br/>Breast Cancer: 569 örnek, 30 özellik]
    B --> C[Model = Pipeline<br/>StandardScaler → LogisticRegression]
    C --> D{Her seed için<br/>0, 1, ..., 29}
    D --> E[Tek train/test bölmesi<br/>%80 / %20 → 1 ölçüm]
    D --> F[5-katlı Stratified CV<br/>5 ölçümün ortalaması]
    E --> G[accuracy, precision, recall, F1<br/>seed_bazli_sonuclar.csv]
    F --> G
    G --> D
    G --> H[Ortalama ± std, min, max<br/>karsilastirma_ozeti.csv]
    H --> I[Ek deney: k = 2, 3, 5, 10<br/>k_etkisi.csv]
    H --> J[Bonus: veri sızıntısı<br/>yanlış vs Pipeline<br/>veri_sizintisi.csv]
    I --> K[4 PNG grafik + sonuc_raporu.md<br/>+ calisma_bilgisi.json → outputs/]
    J --> K
    K --> L([BİTİŞ])
```
