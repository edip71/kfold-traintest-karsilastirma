"""Projenin akış şemasını çizip docs/akis_semasi.png olarak kaydeder.

Semboller: oval = başla/bitir, paralelkenar = girdi/çıktı,
dikdörtgen = işlem, eşkenar dörtgen = karar.

Çalıştırma: python docs/akis_semasi_ciz.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon

CIZGI = "#555555"
X = 5  # ana akışın yatay konumu


def kutu(ax, y, metin, tur="islem", genislik=5.8, yukseklik=0.8):
    """(X, y) merkezli bir akış şeması sembolü ve içine metin çizer."""
    g, h = genislik / 2, yukseklik / 2
    if tur == "oval":
        sekil = FancyBboxPatch((X - g, y - h), 2 * g, 2 * h,
                               boxstyle=f"round,pad=0,rounding_size={h}", facecolor="#e8e8e8")
    elif tur == "girdi_cikti":
        sekil = Polygon([(X - g + 0.3, y + h), (X + g + 0.3, y + h),
                         (X + g - 0.3, y - h), (X - g - 0.3, y - h)], facecolor="#d5f3ea")
    elif tur == "karar":
        sekil = Polygon([(X, y + h), (X + g, y), (X, y - h), (X - g, y)], facecolor="#fde3d4")
    else:
        sekil = Polygon([(X - g, y + h), (X + g, y + h), (X + g, y - h), (X - g, y - h)],
                        facecolor="#dbe9fa")
    sekil.set_edgecolor(CIZGI)
    sekil.set_linewidth(1.2)
    ax.add_patch(sekil)
    ax.text(X, y, metin, ha="center", va="center", fontsize=9, color="#191919")


def ok(ax, y1, y2):
    """Ana akışta y1'den y2'ye aşağı doğru ok çizer."""
    ax.annotate("", xy=(X, y2), xytext=(X, y1),
                arrowprops={"arrowstyle": "-|>", "color": CIZGI, "linewidth": 1.2,
                            "shrinkA": 0, "shrinkB": 0})


def main():
    fig, ax = plt.subplots(figsize=(8, 11))
    ax.set_xlim(0.6, 9.4)
    ax.set_ylim(0.1, 14.4)
    ax.axis("off")

    kutu(ax, 14.0, "BAŞLA", "oval", 2.4, 0.6)
    kutu(ax, 12.9, "Ayarlar: k = 5, test oranı = 0.2, 30 seed\nVeriyi yükle: 569 örnek, 30 özellik", "girdi_cikti")
    kutu(ax, 11.7, "Etiketleri çevir (1 = kötü huylu)\nseed = 0", "islem")
    kutu(ax, 10.5, "a) Tek bölme: %80 ile eğit, %20 ile test et\n→ 1 ölçüm", "islem")
    kutu(ax, 9.3, "b) 5-katlı CV: 5 tur, her örnek 1 kez test edilir\n→ 5 ölçümün ortalaması", "islem")
    kutu(ax, 8.1, "accuracy, precision, recall, F1 değerlerini\nsonuç tablosuna ekle", "islem")
    kutu(ax, 6.7, "seed = 29 oldu mu?", "karar", 4.2, 1.1)
    kutu(ax, 5.2, "Yöntem başına ortalama ± std, min, max hesapla", "islem", yukseklik=0.6)
    kutu(ax, 4.2, "Ek deney: aynı CV'yi k = 2, 3, 5, 10 için tekrarla", "islem", yukseklik=0.6)
    kutu(ax, 3.1, "Bonus: veri sızıntısı\nyanlış (önce tüm veriye fit) ve doğru (Pipeline)", "islem")
    kutu(ax, 1.9, "outputs/ klasörüne kaydet:\nCSV tablolar, PNG grafikler, MD rapor, JSON ayarlar", "girdi_cikti")
    kutu(ax, 0.7, "BİTİR", "oval", 2.4, 0.6)

    for y1, y2 in [(13.7, 13.3), (12.5, 12.1), (11.3, 10.9), (10.1, 9.7), (8.9, 8.5), (7.7, 7.25),
                   (6.15, 5.5), (4.9, 4.5), (3.9, 3.5), (2.7, 2.3), (1.5, 1.0)]:
        ok(ax, y1, y2)
    ax.text(X + 0.15, 5.82, "Evet", fontsize=9, color="#191919")

    # Döngü: karar "Hayır" ise sağdan yukarı, a) adımına geri dön
    ax.plot([X + 2.1, 8.8, 8.8], [6.7, 6.7, 10.5], color=CIZGI, linewidth=1.2)
    ax.annotate("", xy=(X + 2.9, 10.5), xytext=(8.82, 10.5),
                arrowprops={"arrowstyle": "-|>", "color": CIZGI, "linewidth": 1.2, "shrinkA": 0, "shrinkB": 0})
    ax.text(7.25, 6.8, "Hayır (seed + 1)", fontsize=9, color="#191919")

    yol = Path(__file__).resolve().parent / "akis_semasi.png"
    fig.tight_layout()
    fig.savefig(yol, dpi=150)
    plt.close(fig)
    print("Kaydedildi: docs/akis_semasi.png")


if __name__ == "__main__":
    main()
