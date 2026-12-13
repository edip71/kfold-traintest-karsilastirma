"""Projenin akış şemasını çizip docs/akis_semasi.png olarak kaydeder.

Çalıştırma: python docs/akis_semasi_ciz.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

KUTU_RENGI = {"basla": "#e8e8e8", "islem": "#dbe9fa", "karar": "#fde3d4", "cikti": "#d5f3ea"}


def kutu_ciz(ax, x, y, metin, tur="islem", genislik=3.4, yukseklik=0.62):
    """(x, y) merkezli, yuvarlak köşeli bir kutu ve içine metin çizer."""
    ax.add_patch(FancyBboxPatch((x - genislik / 2, y - yukseklik / 2), genislik, yukseklik,
                                boxstyle="round,pad=0.02,rounding_size=0.12",
                                facecolor=KUTU_RENGI[tur], edgecolor="#555555", linewidth=1.2))
    ax.text(x, y, metin, ha="center", va="center", fontsize=9, color="#191919")


def ok_ciz(ax, x1, y1, x2, y2):
    """(x1, y1) noktasından (x2, y2) noktasına ok çizer."""
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops={"arrowstyle": "-|>", "color": "#555555", "linewidth": 1.2})


def main():
    fig, ax = plt.subplots(figsize=(9, 11))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 13)
    ax.axis("off")

    kutu_ciz(ax, 5, 12.4, "BAŞLA\nAyarlar: k=5, test_orani=0.2, seed sayısı=30", "basla", 5)
    kutu_ciz(ax, 5, 11.2, "Veriyi yükle: Breast Cancer (569 örnek, 30 özellik)\ny = 1 → kötü huylu", "islem", 5.6)
    kutu_ciz(ax, 5, 10.0, "Model = Pipeline(StandardScaler → LogisticRegression)", "islem", 5.6)
    kutu_ciz(ax, 5, 8.8, "Her seed için (0, 1, ..., 29) döngü", "karar", 4.2)

    kutu_ciz(ax, 2.6, 7.4, "Tek train/test bölmesi\n%80 eğitim / %20 test\n→ 1 ölçüm", "islem", 3.8, 0.9)
    kutu_ciz(ax, 7.4, 7.4, "5-katlı Stratified CV\n5 tur, her örnek 1 kez test\n→ 5 ölçümün ortalaması", "islem", 3.8, 0.9)

    kutu_ciz(ax, 5, 5.9, "accuracy, precision, recall, F1 → seed_bazli_sonuclar.csv", "islem", 5.8)
    kutu_ciz(ax, 5, 4.8, "Yöntem başına ortalama ± std, min, max\n→ karsilastirma_ozeti.csv", "islem", 5.8, 0.8)

    kutu_ciz(ax, 2.6, 3.4, "Ek deney: k = 2, 3, 5, 10\n→ k_etkisi.csv", "islem", 3.8, 0.8)
    kutu_ciz(ax, 7.4, 3.4, "Bonus: veri sızıntısı\nyanlış (önce fit) vs doğru (Pipeline)\n→ veri_sizintisi.csv", "islem", 3.8, 0.95)

    kutu_ciz(ax, 5, 1.9, "Grafikler (4 PNG) + sonuc_raporu.md + calisma_bilgisi.json\noutputs/ klasörüne kaydet", "cikti", 6.2, 0.8)
    kutu_ciz(ax, 5, 0.75, "BİTİŞ", "basla", 2.2, 0.5)

    ok_ciz(ax, 5, 12.08, 5, 11.52)
    ok_ciz(ax, 5, 10.88, 5, 10.32)
    ok_ciz(ax, 5, 9.68, 5, 9.12)
    ok_ciz(ax, 4.2, 8.48, 2.8, 7.86)
    ok_ciz(ax, 5.8, 8.48, 7.2, 7.86)
    ok_ciz(ax, 2.8, 6.94, 4.2, 6.22)
    ok_ciz(ax, 7.2, 6.94, 5.8, 6.22)
    ok_ciz(ax, 5, 5.58, 5, 5.21)
    ok_ciz(ax, 4.2, 4.39, 2.8, 3.81)
    ok_ciz(ax, 5.8, 4.39, 7.2, 3.88)
    ok_ciz(ax, 2.8, 2.99, 4.2, 2.31)
    ok_ciz(ax, 7.2, 2.92, 5.8, 2.31)
    ok_ciz(ax, 5, 1.49, 5, 1.0)

    ax.text(5, 8.25, "tüm seed'ler bitene kadar tekrarla", ha="center", fontsize=8, color="#666666", style="italic")
    ax.set_title("Akış Şeması – K-Fold ve Train/Test Karşılaştırması", fontsize=12, color="#191919")

    yol = Path(__file__).resolve().parent / "akis_semasi.png"
    fig.tight_layout()
    fig.savefig(yol, dpi=150)
    print(f"Kaydedildi: {yol}")


if __name__ == "__main__":
    main()
