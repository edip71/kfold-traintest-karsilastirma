"""Proje raporunu (PDF) oluşturur.

Rapordaki TÜM sayılar outputs/ klasöründeki CSV dosyalarından okunur.
Yani önce ana kod çalıştırılmalıdır:
    python kfold_karsilastirma.py
    python rapor/rapor_olustur.py
Çıktı: rapor/Proje_Raporu_Edip_Pehlivanli.pdf
"""
import json
import sys
from datetime import date
from pathlib import Path

import matplotlib
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate,
                                Spacer, Table, TableStyle)
from reportlab.platypus.tableofcontents import TableOfContents

PROJE = Path(__file__).resolve().parent.parent
CIKTI = PROJE / "outputs"
PDF_YOLU = Path(__file__).resolve().parent / "Proje_Raporu_Edip_Pehlivanli.pdf"
GITHUB_ADRESI = "https://github.com/edip71/kfold-traintest-karsilastirma"

# Türkçe karakterler için matplotlib ile birlikte gelen DejaVu yazı tipi (her sistemde var)
FONT_KLASORU = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
pdfmetrics.registerFont(TTFont("DejaVu", FONT_KLASORU / "DejaVuSans.ttf"))
pdfmetrics.registerFont(TTFont("DejaVu-Bold", FONT_KLASORU / "DejaVuSans-Bold.ttf"))
pdfmetrics.registerFont(TTFont("DejaVu-Italic", FONT_KLASORU / "DejaVuSans-Oblique.ttf"))
pdfmetrics.registerFont(TTFont("DejaVuMono", FONT_KLASORU / "DejaVuSansMono.ttf"))
pdfmetrics.registerFontFamily("DejaVu", normal="DejaVu", bold="DejaVu-Bold", italic="DejaVu-Italic")

MAVI = colors.HexColor("#1f4e79")
ACIK_GRI = colors.HexColor("#f2f2f2")

STIL = {
    "baslik": ParagraphStyle("baslik", fontName="DejaVu-Bold", fontSize=20, leading=26,
                             alignment=TA_CENTER, textColor=MAVI),
    "alt_baslik": ParagraphStyle("alt_baslik", fontName="DejaVu", fontSize=12, leading=18,
                                 alignment=TA_CENTER),
    "h1": ParagraphStyle("h1", fontName="DejaVu-Bold", fontSize=14, leading=18, textColor=MAVI,
                         spaceBefore=12, spaceAfter=6),
    "h2": ParagraphStyle("h2", fontName="DejaVu-Bold", fontSize=11.5, leading=15, spaceBefore=8,
                         spaceAfter=4),
    "h3": ParagraphStyle("h3", fontName="DejaVu-Bold", fontSize=10, leading=14, spaceBefore=6,
                         spaceAfter=3),
    "metin": ParagraphStyle("metin", fontName="DejaVu", fontSize=10, leading=14.5,
                            alignment=TA_JUSTIFY, spaceAfter=5),
    "madde": ParagraphStyle("madde", fontName="DejaVu", fontSize=10, leading=14.5, leftIndent=14,
                            bulletIndent=4, spaceAfter=3),
    "kod": ParagraphStyle("kod", fontName="DejaVuMono", fontSize=8, leading=11, leftIndent=10,
                          backColor=ACIK_GRI, borderPadding=4, spaceAfter=6),
    "sekil": ParagraphStyle("sekil", fontName="DejaVu-Italic", fontSize=8.5, leading=11,
                            alignment=TA_CENTER, textColor=colors.HexColor("#555555"), spaceAfter=8),
    "tablo": ParagraphStyle("tablo", fontName="DejaVu", fontSize=8.5, leading=11),
    "tablo_bas": ParagraphStyle("tablo_bas", fontName="DejaVu-Bold", fontSize=8.5, leading=11,
                                textColor=colors.white),
    "icindekiler1": ParagraphStyle("ic1", fontName="DejaVu", fontSize=10.5, leading=18, leftIndent=0),
    "icindekiler2": ParagraphStyle("ic2", fontName="DejaVu", fontSize=9.5, leading=15, leftIndent=16),
}


class RaporBelgesi(SimpleDocTemplate):
    """Başlıkları otomatik olarak İçindekiler'e ekleyen belge sınıfı."""

    def afterFlowable(self, flowable):
        if isinstance(flowable, Paragraph) and flowable.style.name in ("h1", "h2"):
            seviye = 0 if flowable.style.name == "h1" else 1
            self.notify("TOCEntry", (seviye, flowable.getPlainText(), self.page))


def sayfa_altligi(canvas, doc):
    """Her sayfanın altına ders adı ve sayfa numarası yazar (kapak hariç)."""
    if doc.page == 1:
        return
    canvas.saveState()
    canvas.setFont("DejaVu", 8)
    canvas.setFillColor(colors.HexColor("#777777"))
    canvas.drawString(2 * cm, 1.2 * cm, "BGP 215 Bulut Bilişim ve Yapay Zekâ – Konu 13 – Edip Pehlivanlı")
    canvas.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"Sayfa {doc.page}")
    canvas.restoreState()


def p(metin, stil="metin"):
    return Paragraph(metin, STIL[stil])


def maddeler(liste):
    return [Paragraph(m, STIL["madde"], bulletText="•") for m in liste]


def numarali(liste):
    return [Paragraph(m, STIL["madde"], bulletText=f"{i}.") for i, m in enumerate(liste, 1)]


def tablo(veri, sutun_genislikleri):
    """İlk satırı başlık olan, zebra çizgili tablo oluşturur."""
    hucreler = [[p(str(h), "tablo_bas") for h in veri[0]]]
    hucreler += [[p(str(h), "tablo") for h in satir] for satir in veri[1:]]
    t = Table(hucreler, colWidths=[g * cm for g in sutun_genislikleri], repeatRows=1)
    stil = [("BACKGROUND", (0, 0), (-1, 0), MAVI),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#bbbbbb")),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]
    stil += [("BACKGROUND", (0, i), (-1, i), ACIK_GRI) for i in range(2, len(hucreler), 2)]
    t.setStyle(TableStyle(stil))
    return t


def sekil(yol, aciklama, genislik_cm=15):
    """Görseli oranını koruyarak ekler ve altına şekil açıklaması koyar."""
    img = Image(str(yol))
    oran = img.imageHeight / img.imageWidth
    img.drawWidth, img.drawHeight = genislik_cm * cm, genislik_cm * cm * oran
    return KeepTogether([img, Spacer(1, 3), p(aciklama, "sekil")])


def verileri_oku():
    """Raporda kullanılacak tüm sayıları outputs/ klasöründen okur."""
    ayar = json.loads((CIKTI / "calisma_bilgisi.json").read_text(encoding="utf-8"))
    if (ayar["k"], ayar["test_orani"]) != (5, 0.2):  # rapor metni bu ayarlara göre yazıldı
        sys.exit("Rapor k=5 ve test oranı=0.2 içindir. Önce: python kfold_karsilastirma.py")
    sonuclar = pd.read_csv(CIKTI / "seed_bazli_sonuclar.csv")
    ozet = pd.read_csv(CIKTI / "karsilastirma_ozeti.csv")
    k_tab = pd.read_csv(CIKTI / "k_etkisi.csv")
    sizinti = pd.read_csv(CIKTI / "veri_sizintisi.csv")
    tek_satirlar = sonuclar[sonuclar["yontem"] == "Tek train/test bölmesi"]
    return {
        "sonuclar": sonuclar, "ozet": ozet, "k": k_tab, "sizinti": sizinti,
        "tek": ozet.iloc[0], "cv": ozet.iloc[1],
        "en_iyi": tek_satirlar.loc[tek_satirlar["accuracy"].idxmax()],
        "en_kotu": tek_satirlar.loc[tek_satirlar["accuracy"].idxmin()],
        "seed_sayisi": sonuclar["seed"].nunique(),
    }


def kapak(v):
    ogeler = [Spacer(1, 4.5 * cm),
              p("K-Fold ve Train/Test Karşılaştırması", "baslik"), Spacer(1, 10),
              p("Tek bir bölmeye güvenmek ne kadar doğru?", "alt_baslik"), Spacer(1, 2.5 * cm),
              p("<b>Ders:</b> BGP 215 Bulut Bilişim ve Yapay Zekâ (2026-2027 Güz)", "alt_baslik"),
              p("<b>Proje:</b> Konu 13 – Bireysel Proje Raporu", "alt_baslik"),
              p("<b>Öğrenci:</b> Edip Pehlivanlı", "alt_baslik"),
              p("<b>Şube:</b> Pazartesi 13.00", "alt_baslik"),
              p("Meslek Yüksekokulu – Bilgisayar Programcılığı", "alt_baslik")]
    if GITHUB_ADRESI:
        ogeler.append(p(f"<b>GitHub:</b> {GITHUB_ADRESI}", "alt_baslik"))
    ogeler += [Spacer(1, 2 * cm), p(date.today().strftime("%d.%m.%Y"), "alt_baslik"), PageBreak()]
    return ogeler


def icindekiler():
    toc = TableOfContents()
    toc.levelStyles = [STIL["icindekiler1"], STIL["icindekiler2"]]
    toc.dotsMinLevel = 0
    return [p("İçindekiler", "baslik"),
            Spacer(1, 14), toc, PageBreak()]


def bolum_giris(v):
    return [
        p("1. Giriş ve Amaç", "h1"),
        p("Bir makine öğrenmesi modelinin başarısı genellikle veriyi bir kez %80 eğitim / %20 test "
          "olarak bölüp test kümesindeki sonuca bakarak raporlanır. Ancak hangi örneklerin teste "
          "düşeceği rastgeledir. Bu projenin sorusu şudur: <b>Tek bir train/test bölmesiyle elde "
          "edilen başarı ne kadar güvenilirdir ve k-katlı çapraz doğrulama (k-fold cross validation) "
          "bu sorunu ne ölçüde çözer?</b>"),
        p("Bunun için aynı model iki yöntemle, "
          f"{v['seed_sayisi']} farklı rastgelelik tohumu (random_state) kullanılarak değerlendirilmiş ve "
          "sonuçların ne kadar değiştiği ortalama ± standart sapma ile ölçülmüştür. Ek olarak k değerinin "
          "etkisi incelenmiş ve bonus olarak veri sızıntısı (data leakage) gösterilmiştir."),
    ]


def bolum_yontem(v):
    return [
        p("2. Veri Seti ve Yöntem", "h1"),
        p("2.1 Veri seti", "h2"),
        tablo([["Özellik", "Açıklama"],
               ["Ad", "Breast Cancer Wisconsin (Diagnostic) – UCI"],
               ["Yükleme", "sklearn.datasets.load_breast_cancer() (indirme/hesap gerekmez)"],
               ["Boyut", "569 örnek, 30 sayısal özellik (hücre çekirdeği ölçümleri)"],
               ["Sınıflar", "212 kötü huylu (1), 357 iyi huylu (0) – etiketler y = 1 − target ile çevrildi"],
               ["Kişisel veri", "Yok – açık lisanslı (CC BY 4.0), kimlik bilgisi içermez"]],
              [3.2, 12.8]),
        Spacer(1, 6),
        p("Etiketler ters çevrilerek pozitif sınıf <b>kötü huylu</b> yapılmıştır. Böylece recall, "
          "“kötü huylu vakaların ne kadarı yakalandı?” sorusunun cevabı olur."),
        p("2.2 Model", "h2"),
        p("Model, <b>StandardScaler → LogisticRegression(max_iter=1000)</b> adımlarından oluşan bir "
          "scikit-learn Pipeline'ıdır. Pipeline sayesinde ölçekleyici her seferinde yalnızca eğitim "
          "verisine fit edilir; test verisi ön işlemede kullanılmaz."),
        p("2.3 Karşılaştırılan iki değerlendirme yöntemi", "h2"),
        *maddeler([
            "<b>Tek train/test bölmesi:</b> train_test_split(test_size=0.2, stratify=y, random_state=seed). "
            "Model 455 örnekle eğitilir, 114 örnekte bir kez test edilir → 1 ölçüm.",
            "<b>5-katlı tabakalı çapraz doğrulama:</b> StratifiedKFold(n_splits=5, shuffle=True, "
            "random_state=seed). Veri 5 parçaya bölünür; her turda 1 parça test, 4 parça eğitim olur. "
            "Her örnek tam bir kez test edilir; sonuç 5 ölçümün ortalamasıdır.",
            "İki yöntemde de model her turda verinin %80'i ile eğitilir. Böylece fark eğitim verisi "
            "miktarından değil, değerlendirme biçiminden kaynaklanır: 114 örnekle tek ölçüm yerine "
            "569 örneğin tamamıyla 5 ölçüm.",
        ]),
        p("2.4 Deney düzeni ve metrikler", "h2"),
        *maddeler([
            f"Her iki yöntem random_state = 0, 1, …, {v['seed_sayisi'] - 1} için tekrarlandı "
            f"({v['seed_sayisi']} tekrar).",
            "Metrikler: accuracy, precision, recall ve F1 (yalnızca accuracy kullanılmadı).",
            "Kararlılık ölçüsü: seed'ler arası standart sapma ve en iyi–en kötü sonuç farkı (aralık).",
            "Ek deney: k = 2, 3, 5, 10 için CV sonucu, kararlılık ve çalışma süresi.",
            "Bonus: (A) StandardScaler'ı CV'den önce tüm veriye fit etmek; (B) tamamen rastgele bir "
            "veride özellik seçimini (SelectKBest) CV'den önce tüm veriye yapmak. Her ikisi Pipeline ile "
            "yapılan doğru sürümle karşılaştırıldı.",
        ]),
    ]


def bolum_akis():
    return [
        PageBreak(),
        p("3. Akış Şeması ve Algoritma", "h1"),
        sekil(PROJE / "docs" / "akis_semasi.png", "Şekil 1 – Projenin akış şeması", 12),
        p("Algoritma (kfold_karsilastirma.py):", "h3"),
        *numarali([
            "Veriyi yükle, etiketleri çevir (1 = kötü huylu).",
            "Her seed için: (a) tek bölme ile modeli eğit ve test et, (b) 5-katlı CV uygula; 4 metriği kaydet.",
            "Yöntem başına ortalama, standart sapma, min, max ve aralığı hesapla.",
            "k = 2, 3, 5, 10 için CV'yi tekrarla; ortalama, kararlılık ve süreyi kaydet.",
            "Veri sızıntısı deneylerini yanlış ve doğru (Pipeline) yöntemle çalıştır.",
            "Tüm tabloları CSV, grafikleri PNG, yorumlu raporu MD olarak outputs/ klasörüne yaz.",
        ]),
    ]


def bolum_bulgular(v):
    tek, cv, en_iyi, en_kotu = v["tek"], v["cv"], v["en_iyi"], v["en_kotu"]
    ana_tablo = [["Metrik (ortalama ± std)", "Tek train/test bölmesi", "5-katlı CV"]]
    for m in ["accuracy", "precision", "recall", "f1"]:
        ana_tablo.append([m] + [f"{s[f'{m}_mean']:.4f} ± {s[f'{m}_std']:.4f}" for _, s in v["ozet"].iterrows()])
    ana_tablo.append(["accuracy en düşük – en yüksek"]
                     + [f"{s['accuracy_min']:.4f} – {s['accuracy_max']:.4f}" for _, s in v["ozet"].iterrows()])
    ana_tablo.append(["accuracy aralığı (fark)"]
                     + [f"{s['accuracy_aralik']:.4f}" for _, s in v["ozet"].iterrows()])
    k_tablo = [["k", "Eğitim oranı", "Ort. accuracy", "Seed'ler arası std", "Kat içi std", "Süre (sn)"]]
    for _, s in v["k"].iterrows():
        k_tablo.append([int(s["k"]), f"%{s['egitim_orani'] * 100:.0f}", f"{s['accuracy_ort']:.4f}",
                        f"{s['seedler_arasi_std']:.4f}", f"{s['kat_ici_std_ort']:.4f}",
                        f"{s['calisma_suresi_sn']:.3f}"])

    sz = v["sizinti"]
    sz_tablo = [["Senaryo", "Yöntem", "Ort. accuracy", "Std"]]
    for _, s in sz.iterrows():
        sz_tablo.append([s["senaryo"], s["yontem"], f"{s['accuracy_ort']:.4f}", f"{s['accuracy_std']:.4f}"])

    return [
        PageBreak(),
        p("4. Bulgular", "h1"),
        p(f"4.1 Tek bölme ve 5-katlı CV ({v['seed_sayisi']} seed)", "h2"),
        p("Tablo 1 – Metriklerin ortalama ± standart sapması (seed'ler arası)", "sekil"),
        tablo(ana_tablo, [6, 5, 5]),
        Spacer(1, 8),
        sekil(CIKTI / "01_dagilim_kutu.png",
              "Şekil 2 – Her nokta bir seed'in sonucu. Turuncu: tek bölme, mavi: 5-katlı CV.", 13),
        sekil(CIKTI / "02_seed_bazli.png", "Şekil 3 – Seed değiştikçe iki yöntemin accuracy değeri", 14.5),
        *maddeler([
            f"Tek bölmede accuracy <b>{en_kotu['accuracy']:.4f}</b> (seed={int(en_kotu['seed'])}) ile "
            f"<b>{en_iyi['accuracy']:.4f}</b> (seed={int(en_iyi['seed'])}) arasında değişti. "
            f"Fark {(en_iyi['accuracy'] - en_kotu['accuracy']) * 100:.2f} puan.",
            f"5-katlı CV'de aralık yalnızca {cv['accuracy_min']:.4f} – {cv['accuracy_max']:.4f}.",
            f"Standart sapma: tek bölme {tek['accuracy_std']:.4f}, CV {cv['accuracy_std']:.4f} "
            f"→ tek bölmenin oynaması CV'ninkinin yaklaşık <b>{tek['accuracy_std'] / cv['accuracy_std']:.1f} katı</b>.",
            f"En oynak metrik recall: std {tek['recall_std']:.4f} (tek bölme) ve {cv['recall_std']:.4f} (CV). "
            "Tek bölmenin test kümesinde yalnızca 42 kötü huylu örnek var.",
        ]),
        p("4.2 k değerinin etkisi", "h2"),
        p("Tablo 2 – Farklı k değerleri için k-katlı CV sonuçları", "sekil"),
        tablo(k_tablo, [1.4, 2.4, 2.9, 3.3, 2.8, 2.6]),
        Spacer(1, 6),
        sekil(CIKTI / "03_k_etkisi.png", "Şekil 4 – Ortalama accuracy ± seed'ler arası standart sapma", 11),
        p("4.3 Bonus – Veri sızıntısı", "h2"),
        p("Tablo 3 – Yanlış (önce tüm veriye fit) ve doğru (Pipeline) yöntemin karşılaştırması", "sekil"),
        tablo(sz_tablo, [5.4, 5.4, 2.8, 2.4]),
        Spacer(1, 6),
        p("Senaryo A'da kullanılan yanlış ve doğru kod:", "h3"),
        p("# YANLIŞ: scaler test katlarını da görüyor<br/>"
          "X_olcekli = StandardScaler().fit_transform(X)<br/>"
          "cross_validate(LogisticRegression(max_iter=1000), X_olcekli, y, cv=katlama)<br/><br/>"
          "# DOĞRU: scaler her katta sadece eğitim kısmına fit ediliyor<br/>"
          "model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))<br/>"
          "cross_validate(model, X, y, cv=katlama)", "kod"),
        sekil(CIKTI / "04_veri_sizintisi.png", "Şekil 5 – Sızıntının accuracy üzerindeki etkisi", 11),
    ]


def bolum_yorum(v):
    tek, cv, k, sz = v["tek"], v["cv"], v["k"], v["sizinti"]
    a_yanlis, a_dogru, b_yanlis, b_dogru = sz["accuracy_ort"].tolist()
    test_sayisi = round(0.2 * 569)
    return [
        p("5. Yorum ve Değerlendirme", "h1"),
        p("5.1 Neden bu sonuçları aldık?", "h2"),
        *maddeler([
            f"<b>Tek bölme şansa bağlı:</b> Test kümesinde yalnızca {test_sayisi} örnek var; her örnek accuracy'yi "
            f"yaklaşık {100 / test_sayisi:.2f} puan etkiliyor. Zor örneklerin teste düşüp düşmemesi sonucu birkaç "
            "puan değiştirebiliyor. Bu yüzden aynı model bir seed'de %94, başka bir seed'de %100 görünüyor.",
            "<b>CV daha kararlı:</b> Her örnek tam bir kez test ediliyor, yani zor örnekler her seferinde sonuca "
            "dahil. Seed değişince yalnızca örneklerin hangi kata düştüğü değişiyor. "
            f"5 ölçümün ortalamasını almak da dalgalanmayı azaltıyor (std {tek['accuracy_std']:.4f} → {cv['accuracy_std']:.4f}).",
            f"<b>Ortalamalar yakın:</b> İki yöntemin ortalaması neredeyse aynı ({tek['accuracy_mean']:.4f} ve "
            f"{cv['accuracy_mean']:.4f}). Yani tek bölme sistematik olarak yanlış değil, <b>güvenilmez</b>. "
            "Tek bir sayı raporlandığında okuyucu o sayının şanslı mı şanssız mı olduğunu bilemez.",
            f"<b>k etkisi:</b> k büyüdükçe model daha fazla veriyle eğitildiği için ortalama hafifçe arttı "
            f"({k['accuracy_ort'].iloc[0]:.4f} → {k['accuracy_ort'].iloc[-1]:.4f}) ve sonuç daha kararlı hale geldi. "
            f"Buna karşılık katların kendi içindeki dalgalanma arttı, çünkü her test parçası küçüldü. Çalışma süresi de "
            f"yaklaşık {k['calisma_suresi_sn'].iloc[-1] / k['calisma_suresi_sn'].iloc[0]:.0f} katına çıktı. "
            "Bu nedenle k = 5 veya 10 pratikte sık tercih edilir.",
            f"<b>Scaler sızıntısı küçük çıktı</b> ({a_yanlis:.4f} ve {a_dogru:.4f}). StandardScaler yalnızca ortalama "
            "ve standart sapma öğrenir; 569 örnekte test katı bunları çok az değiştirir; fark seed'ler arası "
            "oynamadan (0.003) bile küçüktür. Ancak yöntem prensipte "
            "yanlıştır, çünkü test verisinin bilgisi eğitime girmektedir.",
            f"<b>Özellik seçimi sızıntısı büyük çıktı</b> ({b_yanlis:.4f} ve {b_dogru:.4f}). Etiketler rastgele "
            "olduğu için gerçek başarı ~%50 olmalıdır. Yanlış yöntemde SelectKBest, test örnekleri dahil tüm "
            "veriye bakarak etiketlerle tesadüfen ilişkili özellikleri seçmiş ve model başarılı görünmüştür. "
            "Doğru yöntemin tam 0.50 çıkmaması normaldir: 200 örnekte tesadüfi sapma yaklaşık ±0.035'tir. "
            "Sonuç: veriden bir şey öğrenen her adım Pipeline içinde olmalıdır.",
        ]),
        p("5.2 Sınırlılıklar", "h2"),
        *maddeler([
            "Tek veri seti ve tek model kullanıldı; sonuçlar başka veri/modellere doğrudan genellenemez.",
            "Veri seti küçük ve görece kolay (~%97–98 başarı). Daha zor veya dengesiz verilerde tek bölmenin "
            "oynaması muhtemelen daha büyük olur.",
            "5-katlı CV de tamamen kararlı değildir (std 0.003). Farklı bölmelerle tekrarlanıp ortalaması "
            "alınabilir (RepeatedStratifiedKFold).",
            "Ölçülen std yalnızca <b>aynı 569 örneğin farklı bölünmesinden</b> gelen oynamadır. Modelin yepyeni "
            "hastalardaki başarısının belirsizliği bundan daha büyüktür.",
            "Hiperparametre ayarı yapılmadı. Yapılsaydı ayrıca iç içe (nested) CV gerekirdi.",
            "K-Fold örneklerin bağımsız olduğunu varsayar. Zaman serisi ya da aynı kişiye ait birden fazla kayıt "
            "içeren verilerde TimeSeriesSplit veya GroupKFold kullanılmalıdır.",
            "Senaryo B, etkiyi göstermek için bilerek seçilmiş sentetik ve aşırı bir örnektir.",
        ]),
        p("6. Sonuç", "h1"),
        p("Aynı model, aynı veri ve aynı ayarlarla yalnızca bölmenin değişmesi, tek train/test değerlendirmesinde "
          f"{(v['en_iyi']['accuracy'] - v['en_kotu']['accuracy']) * 100:.1f} puanlık bir farka yol açtı. 5-katlı çapraz "
          f"doğrulama ise yaklaşık {tek['accuracy_std'] / cv['accuracy_std']:.1f} kat daha kararlı sonuç verdi. Bu nedenle "
          "bir modelin başarısı raporlanırken tek bir bölmenin sonucu yerine çapraz doğrulama sonucu "
          "<b>ortalama ± standart sapma</b> biçiminde verilmelidir. Ön işleme adımları da veri sızıntısını "
          "önlemek için Pipeline içinde tutulmalıdır."),
        p("Kaynaklar (erişim tarihi: 24.12.2026)", "h1"),
        *maddeler([
            "scikit-learn – Cross-validation: https://scikit-learn.org/stable/modules/cross_validation.html",
            "scikit-learn – Common pitfalls: https://scikit-learn.org/stable/common_pitfalls.html",
            "scikit-learn – StratifiedKFold: https://scikit-learn.org/stable/modules/generated/"
            "sklearn.model_selection.StratifiedKFold.html",
            "UCI – Breast Cancer Wisconsin (Diagnostic): "
            "https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic",
        ]),
    ]


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    v = verileri_oku()
    belge = RaporBelgesi(str(PDF_YOLU), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm,
                         topMargin=2 * cm, bottomMargin=2 * cm,
                         title="K-Fold ve Train/Test Karşılaştırması – Proje Raporu",
                         author="Edip Pehlivanlı", subject="BGP 215 Bulut Bilişim ve Yapay Zekâ – Konu 13")
    hikaye = (kapak(v) + icindekiler() + bolum_giris(v) + bolum_yontem(v) + bolum_akis()
              + bolum_bulgular(v) + bolum_yorum(v))
    belge.multiBuild(hikaye, onFirstPage=sayfa_altligi, onLaterPages=sayfa_altligi)
    print(f"Rapor oluşturuldu: {PDF_YOLU}")


if __name__ == "__main__":
    main()
