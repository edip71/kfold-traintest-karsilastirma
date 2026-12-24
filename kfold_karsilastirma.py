"""
K-Fold ve Train/Test Karşılaştırması
====================================
BGP 215 Bulut Bilişim ve Yapay Zekâ – Bireysel Proje (Konu 13)
Hazırlayan: Edip Pehlivanlı

Soru: Bir modelin başarısını ölçerken TEK bir train/test bölmesine
güvenebilir miyiz, yoksa 5-katlı çapraz doğrulama (5-fold CV) daha mı
güvenilir sonuç verir?

Yöntem:
  1) Aynı modeli (StandardScaler + Logistic Regression) iki şekilde değerlendir:
       a) tek seferlik %80/%20 train/test bölmesi
       b) 5-katlı tabakalı çapraz doğrulama (StratifiedKFold)
  2) Bunu farklı random_state (seed) değerleriyle tekrarla ve sonuçların
     ne kadar oynadığını ortalama ± standart sapma ile ölç.
  3) Ek deney: k değerinin (2, 3, 5, 10) etkisi.
  4) Bonus: veri sızıntısı (data leakage) – scaler'ı tüm veriye fit etmek
     ve Pipeline ile bunu önlemek.

Çalıştırma:
  python kfold_karsilastirma.py                 # varsayılan ayarlar
  python kfold_karsilastirma.py --k 10          # 10-katlı CV
  python kfold_karsilastirma.py --seed-sayisi 50 --test-orani 0.3

Sonuçlar CSV / PNG / MD / JSON olarak kaydedilir:
  - varsayılan ayarlarla      -> outputs/         (teslim edilen çıktılar)
  - farklı bir ayar verilirse -> outputs_deneme/  (teslim çıktıları bozulmasın)
"""

import argparse
import json
import platform
import sys
import time
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # Pencere açmadan doğrudan dosyaya çiz (Colab/sunucu uyumlu)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.datasets import load_breast_cancer
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------------------------
# AYARLAR (sunumda canlı değişiklik için en kolay yer burası)
# ---------------------------------------------------------------------------
PROJE_KLASORU = Path(__file__).resolve().parent
CIKTI_KLASORU = PROJE_KLASORU / "outputs"          # teslim edilen çıktılar
DENEME_KLASORU = PROJE_KLASORU / "outputs_deneme"  # farklı ayarla yapılan denemeler
METRIKLER = ["accuracy", "precision", "recall", "f1"]
VARSAYILAN_K = 5            # çapraz doğrulamadaki kat sayısı
VARSAYILAN_TEST_ORANI = 0.2  # tek bölmede test kümesinin oranı (%20)
VARSAYILAN_SEED_SAYISI = 30  # kaç farklı random_state denenecek
K_LISTESI = [2, 3, 5, 10]    # k etkisi deneyinde denenecek değerler

# Grafik renkleri (turuncu-mavi, renk körlüğünde de ayırt edilebilir)
RENK_TEK = "#f47230"   # turuncu  -> tek train/test bölmesi
RENK_CV = "#257de0"    # mavi     -> k-katlı CV
RENK_METIN = "#191919"
RENK_IKINCIL = "#666666"
RENK_IZGARA = "#e6e6e6"


# ---------------------------------------------------------------------------
# 1) VERİ VE MODEL
# ---------------------------------------------------------------------------
def veri_yukle():
    """Breast Cancer Wisconsin veri setini yükler.

    - 569 hasta, 30 sayısal özellik (hücre çekirdeği ölçümleri).
    - scikit-learn içinde gelir, indirme/hesap gerektirmez, kişisel veri içermez.
    - Orijinalde 0 = kötü huylu, 1 = iyi huylu. Biz "pozitif sınıf" kötü huylu
      olsun diye etiketleri ters çeviriyoruz (1 = kötü huylu). Böylece recall,
      "kötü huylu hastaların ne kadarını yakaladık?" anlamına gelir.
    """
    veri = load_breast_cancer(as_frame=True)
    X = veri.data
    y = 1 - veri.target
    return X, y


def model_olustur():
    """Ölçekleme + Lojistik Regresyon'u tek bir Pipeline'da birleştirir.

    Pipeline sayesinde StandardScaler her seferinde SADECE eğitim verisine
    fit edilir; test verisi ölçekleme sırasında hiç "görülmez" (sızıntı yok).
    """
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))


# ---------------------------------------------------------------------------
# 2) İKİ DEĞERLENDİRME YÖNTEMİ
# ---------------------------------------------------------------------------
def tek_bolme_degerlendir(X, y, seed, test_orani):
    """Veriyi BİR KEZ eğitim/test olarak böler, modeli eğitir ve test eder.

    stratify=y: iki kümede de sınıf oranı (kötü/iyi huylu) aynı kalsın.
    Dönen değer: {"accuracy": ..., "precision": ..., "recall": ..., "f1": ...}
    """
    X_egitim, X_test, y_egitim, y_test = train_test_split(
        X, y, test_size=test_orani, stratify=y, random_state=seed
    )
    model = model_olustur()
    model.fit(X_egitim, y_egitim)
    tahmin = model.predict(X_test)
    return {
        "accuracy": accuracy_score(y_test, tahmin),
        "precision": precision_score(y_test, tahmin),
        "recall": recall_score(y_test, tahmin),
        "f1": f1_score(y_test, tahmin),
    }


def kfold_degerlendir(model, X, y, seed, k):
    """Modeli k-katlı tabakalı çapraz doğrulama ile değerlendirir.

    Veri k parçaya bölünür; her turda 1 parça test, kalan k-1 parça eğitim
    olur. Böylece her örnek tam olarak 1 kez test edilir. Sonuç, k turun
    ORTALAMASIDIR. "kat_ici_std" ise k turun kendi arasındaki dalgalanmasıdır.
    ddof=1: örneklem standart sapması (n-1'e bölünür). Projedeki tüm standart
    sapmalar aynı formülle hesaplanır (pandas'ın std() varsayılanı da budur).
    """
    katlama = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
    sonuc = cross_validate(model, X, y, cv=katlama, scoring=METRIKLER)
    ozet = {m: sonuc[f"test_{m}"].mean() for m in METRIKLER}
    ozet["kat_ici_std"] = sonuc["test_accuracy"].std(ddof=1)
    return ozet


# ---------------------------------------------------------------------------
# 3) DENEYLER
# ---------------------------------------------------------------------------
def ana_deney(X, y, seedler, k, test_orani):
    """Her seed için iki yöntemi de çalıştırır, tüm sonuçları tek tabloda toplar."""
    satirlar = []
    for seed in seedler:
        tek = tek_bolme_degerlendir(X, y, seed, test_orani)
        satirlar.append({"seed": seed, "yontem": "Tek train/test bölmesi", **tek})

        cv = kfold_degerlendir(model_olustur(), X, y, seed, k)
        satirlar.append({"seed": seed, "yontem": f"{k}-katlı CV", **cv})
    return pd.DataFrame(satirlar)


def ozet_tablosu(sonuclar):
    """Yöntem başına her metriğin ortalama, std, min, max ve aralığını hesaplar.

    std: seed'ler arasındaki standart sapma -> sonuç ne kadar "oynuyor"?
    aralik: en iyi seed ile en kötü seed arasındaki fark.
    """
    ozet = sonuclar.groupby("yontem", sort=False)[METRIKLER].agg(["mean", "std", "min", "max"])
    ozet.columns = [f"{metrik}_{istatistik}" for metrik, istatistik in ozet.columns]
    for metrik in METRIKLER:
        ozet[f"{metrik}_aralik"] = ozet[f"{metrik}_max"] - ozet[f"{metrik}_min"]
    return ozet.reset_index()


def k_etkisi_deneyi(X, y, seedler, k_listesi):
    """Farklı k değerlerinin sonuca, kararlılığa ve süreye etkisini ölçer."""
    satirlar = []
    for k in k_listesi:
        basla = time.perf_counter()
        sonuclar = [kfold_degerlendir(model_olustur(), X, y, s, k) for s in seedler]
        sure = (time.perf_counter() - basla) / len(seedler)

        dogruluklar = [s["accuracy"] for s in sonuclar]
        satirlar.append({
            "k": k,
            "egitim_orani": round((k - 1) / k, 3),
            "accuracy_ort": np.mean(dogruluklar),
            "seedler_arasi_std": np.std(dogruluklar, ddof=1),
            "kat_ici_std_ort": np.mean([s["kat_ici_std"] for s in sonuclar]),
            "calisma_suresi_sn": sure,
        })
    return pd.DataFrame(satirlar)


def sizinti_deneyi(X, y, seedler, k):
    """BONUS: Veri sızıntısını iki senaryoda gösterir.

    Senaryo A (proje konusundaki bonus): StandardScaler'ı CV'den ÖNCE tüm veriye fit
      etmek. Test katlarının ortalama/std bilgisi eğitime sızar.
    Senaryo B (etkiyi büyütmek için ek): Tamamen RASTGELE (anlamsız) bir
      veride özellik seçimini CV'den önce tüm veriye yapmak. Gerçekte
      öğrenilecek hiçbir şey yokken model "başarılı" görünür.
    Her iki senaryoda da DOĞRU yol: işlemi Pipeline'ın içine koymak.
    """
    satirlar = []

    # --- Senaryo A: scaler sızıntısı (gerçek veri) ---
    X_hepsi_olcekli = StandardScaler().fit_transform(X)  # HATA: test katları da görüldü
    yanlis = [kfold_degerlendir(LogisticRegression(max_iter=1000), X_hepsi_olcekli, y, s, k)["accuracy"]
              for s in seedler]
    dogru = [kfold_degerlendir(model_olustur(), X, y, s, k)["accuracy"] for s in seedler]
    satirlar += [
        {"senaryo": "A) Scaler (gerçek veri)", "yontem": "Yanlış: önce tüm veriye fit",
         "accuracy_ort": np.mean(yanlis), "accuracy_std": np.std(yanlis, ddof=1)},
        {"senaryo": "A) Scaler (gerçek veri)", "yontem": "Doğru: Pipeline içinde",
         "accuracy_ort": np.mean(dogru), "accuracy_std": np.std(dogru, ddof=1)},
    ]

    # --- Senaryo B: özellik seçimi sızıntısı (rastgele veri) ---
    rng = np.random.default_rng(42)
    X_gurultu = rng.normal(size=(200, 2000))  # 200 örnek, 2000 anlamsız özellik
    y_gurultu = rng.integers(0, 2, size=200)  # etiketler de rastgele -> gerçek başarı ~%50

    X_secili = SelectKBest(f_classif, k=20).fit_transform(X_gurultu, y_gurultu)  # HATA
    yanlis = [kfold_degerlendir(LogisticRegression(max_iter=1000), X_secili, y_gurultu, s, k)["accuracy"]
              for s in seedler]
    dogru_model = make_pipeline(SelectKBest(f_classif, k=20), LogisticRegression(max_iter=1000))
    dogru = [kfold_degerlendir(dogru_model, X_gurultu, y_gurultu, s, k)["accuracy"] for s in seedler]
    satirlar += [
        {"senaryo": "B) Özellik seçimi (rastgele veri)", "yontem": "Yanlış: önce tüm veriye fit",
         "accuracy_ort": np.mean(yanlis), "accuracy_std": np.std(yanlis, ddof=1)},
        {"senaryo": "B) Özellik seçimi (rastgele veri)", "yontem": "Doğru: Pipeline içinde",
         "accuracy_ort": np.mean(dogru), "accuracy_std": np.std(dogru, ddof=1)},
    ]
    return pd.DataFrame(satirlar)


# ---------------------------------------------------------------------------
# 4) GRAFİKLER
# ---------------------------------------------------------------------------
def _eksen_sadelestir(ax):
    """Tüm grafiklerde ortak, sade görünüm: üst/sağ çerçeve yok, soluk ızgara."""
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(RENK_IKINCIL)
    ax.tick_params(colors=RENK_IKINCIL)
    ax.grid(axis="y", color=RENK_IZGARA, linewidth=0.8)
    ax.set_axisbelow(True)


def grafik_dagilim(sonuclar, k, yol):
    """Kutu grafiği: her yöntemde seed'lere göre accuracy dağılımı."""
    yontemler = list(sonuclar["yontem"].unique())
    renkler = [RENK_TEK, RENK_CV]
    fig, ax = plt.subplots(figsize=(8, 5))
    rng = np.random.default_rng(0)

    for i, (yontem, renk) in enumerate(zip(yontemler, renkler)):
        degerler = sonuclar.loc[sonuclar["yontem"] == yontem, "accuracy"].to_numpy()
        ax.boxplot(degerler, positions=[i], widths=0.45, showfliers=False,
                   medianprops={"color": RENK_METIN, "linewidth": 2},
                   boxprops={"color": RENK_IKINCIL}, whiskerprops={"color": RENK_IKINCIL},
                   capprops={"color": RENK_IKINCIL})
        x = i + rng.uniform(-0.12, 0.12, size=len(degerler))  # noktalar üst üste binmesin
        ax.scatter(x, degerler, s=36, color=renk, edgecolor="white", linewidth=1, zorder=3)
        ax.annotate(f"std = {degerler.std(ddof=1):.4f}\naralık = {degerler.max() - degerler.min():.4f}",
                    xy=(i, degerler.max()), xytext=(0, 12), textcoords="offset points",
                    ha="center", fontsize=9, color=RENK_METIN)

    alt_sinir, ust_sinir = ax.get_ylim()
    isaretler = [i for i in ax.get_yticks() if alt_sinir <= i <= 1.0001]  # accuracy 1'i geçemez
    ax.set_yticks(isaretler)
    ax.set_ylim(alt_sinir, ust_sinir + (ust_sinir - alt_sinir) * 0.12)  # açıklamalara yer aç
    ax.set_xticks(range(len(yontemler)), yontemler)
    ax.set_ylabel("Accuracy", color=RENK_METIN)
    ax.set_title(f"Aynı model, {sonuclar['seed'].nunique()} farklı random_state: tek bölme vs {k}-katlı CV",
                 color=RENK_METIN, fontsize=11)
    _eksen_sadelestir(ax)
    fig.tight_layout()
    fig.savefig(yol, dpi=150)
    plt.close(fig)


def grafik_seed_bazli(sonuclar, yol):
    """Çizgi grafiği: x = seed, y = accuracy. Tek bölmenin ne kadar zıpladığını gösterir."""
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for yontem, renk in zip(sonuclar["yontem"].unique(), [RENK_TEK, RENK_CV]):
        alt = sonuclar[sonuclar["yontem"] == yontem]
        ax.plot(alt["seed"], alt["accuracy"], color=renk, linewidth=2, marker="o",
                markersize=5, markeredgecolor="white", label=yontem)

    tek = sonuclar[sonuclar["yontem"] == "Tek train/test bölmesi"]
    en_iyi, en_kotu = tek.loc[tek["accuracy"].idxmax()], tek.loc[tek["accuracy"].idxmin()]
    for satir, metin in [(en_iyi, "en şanslı bölme"), (en_kotu, "en şanssız bölme")]:
        ax.annotate(f"{metin}\nseed={int(satir['seed'])}: {satir['accuracy']:.3f}",
                    xy=(satir["seed"], satir["accuracy"]), xytext=(8, 0), textcoords="offset points",
                    fontsize=8.5, color=RENK_METIN, va="center")

    ax.set_xlim(-1, sonuclar["seed"].max() + 5)  # sağdaki açıklama kesilmesin
    ax.set_xlabel("random_state (seed)", color=RENK_METIN)
    ax.set_ylabel("Accuracy", color=RENK_METIN)
    ax.set_title("Seed değiştikçe sonuç ne kadar değişiyor?", color=RENK_METIN, fontsize=11)
    ax.legend(frameon=False, loc="lower right")
    _eksen_sadelestir(ax)
    fig.tight_layout()
    fig.savefig(yol, dpi=150)
    plt.close(fig)


def grafik_k_etkisi(k_tablosu, yol):
    """Hata çubuklu grafik: her k için ortalama accuracy ± seed'ler arası std."""
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.errorbar(k_tablosu["k"], k_tablosu["accuracy_ort"], yerr=k_tablosu["seedler_arasi_std"],
                color=RENK_CV, linewidth=2, marker="o", markersize=8, markeredgecolor="white",
                capsize=5, elinewidth=1.5)
    for _, satir in k_tablosu.iterrows():
        ax.annotate(f"±{satir['seedler_arasi_std']:.4f}",
                    xy=(satir["k"], satir["accuracy_ort"] + satir["seedler_arasi_std"]),
                    xytext=(0, 5), textcoords="offset points", ha="center", fontsize=9, color=RENK_METIN)
    ax.margins(x=0.08, y=0.12)  # yazılar eksene ve başlığa değmesin
    ax.set_xticks(k_tablosu["k"])
    ax.set_xlabel("k (kat sayısı)", color=RENK_METIN)
    ax.set_ylabel("Ortalama accuracy (± seed'ler arası std)", color=RENK_METIN)
    ax.set_title("k değerinin etkisi", color=RENK_METIN, fontsize=11)
    _eksen_sadelestir(ax)
    fig.tight_layout()
    fig.savefig(yol, dpi=150)
    plt.close(fig)


def grafik_sizinti(sizinti_tablosu, yol):
    """Gruplu çubuk grafik: her senaryoda yanlış vs doğru yöntem."""
    senaryolar = list(sizinti_tablosu["senaryo"].unique())
    fig, ax = plt.subplots(figsize=(8, 4.8))
    genislik = 0.36
    for j, (yontem, renk) in enumerate([("Yanlış: önce tüm veriye fit", RENK_TEK),
                                        ("Doğru: Pipeline içinde", RENK_CV)]):
        alt = sizinti_tablosu[sizinti_tablosu["yontem"] == yontem]
        x = np.arange(len(senaryolar)) + (j - 0.5) * genislik
        ax.bar(x, alt["accuracy_ort"], width=genislik - 0.02, color=renk, label=yontem,
               edgecolor="white", linewidth=2)
        for xi, deger in zip(x, alt["accuracy_ort"]):
            ax.text(xi, deger + 0.01, f"{deger:.3f}", ha="center", fontsize=9, color=RENK_METIN)

    ax.axhline(0.5, color=RENK_IKINCIL, linestyle="--", linewidth=1, label="şans seviyesi (0.50)")
    ax.set_xticks(range(len(senaryolar)), senaryolar)
    ax.set_xlim(-0.55, len(senaryolar) - 0.45)
    ax.set_ylim(0, 1.25)
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.set_ylabel("CV accuracy (ortalama)", color=RENK_METIN)
    ax.set_title("Veri sızıntısı sonucu nasıl şişiriyor?", color=RENK_METIN, fontsize=11)
    ax.legend(frameon=False, loc="upper center", ncols=3, fontsize=8.5)
    _eksen_sadelestir(ax)
    fig.tight_layout()
    fig.savefig(yol, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 5) RAPOR VE KAYIT
# ---------------------------------------------------------------------------
def markdown_tablo(df, ondalik=4):
    """DataFrame'i Markdown tablosuna çevirir (ek kütüphane gerektirmeden)."""
    def bicimle(deger):
        return f"{deger:.{ondalik}f}" if isinstance(deger, float) else str(deger)

    satirlar = ["| " + " | ".join(map(str, df.columns)) + " |",
                "|" + "---|" * len(df.columns)]
    for satir in df.itertuples(index=False):
        satirlar.append("| " + " | ".join(bicimle(d) for d in satir) + " |")
    return "\n".join(satirlar)


def rapor_yaz(sonuclar, ozet, k_tablosu, sizinti_tablosu, ayarlar, yol):
    """Tüm bulguları ve OTOMATİK hesaplanan yorumları bir Markdown raporuna yazar.

    Rapordaki her sayı bu çalıştırmanın çıktısından gelir (elle yazılmaz).
    """
    k = ayarlar["k"]
    tek = ozet.iloc[0]
    cv = ozet.iloc[1]
    tek_satirlar = sonuclar[sonuclar["yontem"] == "Tek train/test bölmesi"]
    en_iyi = tek_satirlar.loc[tek_satirlar["accuracy"].idxmax()]
    en_kotu = tek_satirlar.loc[tek_satirlar["accuracy"].idxmin()]
    std_orani = tek["accuracy_std"] / cv["accuracy_std"]
    test_sayisi = int(np.ceil(ayarlar["test_orani"] * ayarlar["n_ornek"]))  # sklearn yukarı yuvarlar

    okunur = pd.DataFrame({
        "Yöntem": ozet["yontem"],
        **{f"{m} (ort ± std)": [f"{o:.4f} ± {s:.4f}" for o, s in zip(ozet[f"{m}_mean"], ozet[f"{m}_std"])]
           for m in METRIKLER},
        "accuracy min–max": [f"{a:.4f} – {b:.4f}" for a, b in zip(ozet["accuracy_min"], ozet["accuracy_max"])],
    })

    sizinti_a = sizinti_tablosu[sizinti_tablosu["senaryo"].str.startswith("A")]["accuracy_ort"].to_numpy()
    sizinti_b = sizinti_tablosu[sizinti_tablosu["senaryo"].str.startswith("B")]["accuracy_ort"].to_numpy()

    metin = f"""# Sonuç Raporu – K-Fold ve Train/Test Karşılaştırması

> Bu dosya `kfold_karsilastirma.py` tarafından otomatik üretilmiştir.
> Çalıştırma zamanı: {ayarlar['zaman']} · seed sayısı: {ayarlar['seed_sayisi']} · k: {k} · test oranı: {ayarlar['test_orani']}

## 1. Ana karşılaştırma ({ayarlar['seed_sayisi']} farklı random_state)

{markdown_tablo(okunur)}

![Dağılım](01_dagilim_kutu.png)
![Seed bazlı](02_seed_bazli.png)

## 2. Otomatik yorum

- Aynı model, aynı veri ve aynı ayarlarla, **yalnızca bölme değiştiğinde** tek train/test
  sonucu **{en_kotu['accuracy']:.4f}** (seed={int(en_kotu['seed'])}) ile **{en_iyi['accuracy']:.4f}**
  (seed={int(en_iyi['seed'])}) arasında değişti. Fark: **{(en_iyi['accuracy'] - en_kotu['accuracy']) * 100:.2f} puan**.
- Tek bölmenin seed'ler arası standart sapması **{tek['accuracy_std']:.4f}**, {k}-katlı CV'ninki
  **{cv['accuracy_std']:.4f}**. Tek bölmenin oynaması CV'ninkinin yaklaşık **{std_orani:.1f} katı**.
- İki yöntemin ortalaması birbirine yakın ({tek['accuracy_mean']:.4f} vs {cv['accuracy_mean']:.4f}).
  Sorun ortalamada değil, **tek bir ölçümün şansa bağlı olmasında**: raporlanan tek sayı
  hangi seed'in seçildiğine bağlı.
- CV daha kararlı çünkü her örnek tam 1 kez test ediliyor ve sonuç {k} ölçümün ortalaması.
  Tek bölmede ise {ayarlar['n_ornek']} örneğin sadece {test_sayisi} tanesi test ediliyor; her test
  örneği accuracy'yi yaklaşık {100 / test_sayisi:.2f} puan etkiliyor.

## 3. k değerinin etkisi

{markdown_tablo(k_tablosu)}

![k etkisi](03_k_etkisi.png)

- `egitim_orani`: her turda verinin ne kadarı eğitimde kullanılıyor ((k-1)/k).
- `seedler_arasi_std`: k-katlı CV sonucunun seed değişince ne kadar oynadığı.
- `kat_ici_std_ort`: tek bir CV çalıştırmasında katlar arasındaki dalgalanma.
- `calisma_suresi_sn`: bir CV çalıştırmasının ortalama süresi (k büyüdükçe artar).

k={k_tablosu['k'].iloc[0]} değerinden k={k_tablosu['k'].iloc[-1]} değerine geçince:

- Nihai sonucun oynaması (seed'ler arası std): {k_tablosu['seedler_arasi_std'].iloc[0]:.4f} → {k_tablosu['seedler_arasi_std'].iloc[-1]:.4f}
- Tek tek katların dalgalanması (kat içi std): {k_tablosu['kat_ici_std_ort'].iloc[0]:.4f} → {k_tablosu['kat_ici_std_ort'].iloc[-1]:.4f}.
  k büyüdükçe her katın test kümesi küçülür, bu yüzden tek bir kat daha oynaktır.
- Süre yaklaşık {k_tablosu['calisma_suresi_sn'].iloc[-1] / k_tablosu['calisma_suresi_sn'].iloc[0]:.1f} katına çıkıyor, çünkü model k kez eğitiliyor. k=5 ve k=10 yaygın tercihlerdir.

## 4. Bonus – Veri sızıntısı

{markdown_tablo(sizinti_tablosu)}

![Sızıntı](04_veri_sizintisi.png)

- **Senaryo A (scaler):** yanlış {sizinti_a[0]:.4f}, doğru {sizinti_a[1]:.4f}, fark
  {(sizinti_a[0] - sizinti_a[1]) * 100:+.2f} puan (seed'ler arası std: {sizinti_tablosu['accuracy_std'].iloc[1] * 100:.2f} puan). StandardScaler sadece
  ortalama ve std öğrendiği için sızıntının etkisinin küçük olması beklenir; yöntem yine de **yanlış**,
  çünkü test verisi eğitime bilgi taşıyor.
- **Senaryo B (özellik seçimi, rastgele veri):** yanlış {sizinti_b[0]:.4f}, doğru {sizinti_b[1]:.4f}.
  Veride öğrenilecek hiçbir şey yokken yanlış yöntem modeli başarılı gösteriyor; doğru yöntem
  şans seviyesine (0.50) yakın kalıyor. Tam 0.50 çıkmaması normal: sadece 200 örnekte tesadüfi sapma
  yaklaşık ±0.035'tir (√(0.5·0.5/200)). Sızıntı, etiketlere bakan adımlarda çok daha tehlikeli.
- **Çözüm:** veriden bir şey öğrenen her ön işleme adımını (scaler, özellik seçimi, eksik değer
  doldurma…) `Pipeline` içine koymak. Böylece `cross_validate` her katta bu adımı yalnızca eğitim
  kısmına fit eder.
"""
    yol.write_text(metin, encoding="utf-8")


def calisma_bilgisi_kaydet(ayarlar, yol):
    """Tekrarlanabilirlik için ayarları ve kütüphane sürümlerini JSON'a yazar."""
    bilgi = {
        **ayarlar,
        "python": platform.python_version(),
        "scikit_learn": sklearn.__version__,
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "veri_seti": "Breast Cancer Wisconsin (Diagnostic) – sklearn.datasets.load_breast_cancer",
        "model": "Pipeline(StandardScaler, LogisticRegression(max_iter=1000))",
    }
    yol.write_text(json.dumps(bilgi, ensure_ascii=False, indent=2), encoding="utf-8")


# ---------------------------------------------------------------------------
# 6) ANA AKIŞ
# ---------------------------------------------------------------------------
def argumanlari_al():
    """Komut satırı ayarları (sunumda canlı değişiklik için kullanışlı)."""
    parser = argparse.ArgumentParser(description="Tek train/test bölmesi ile k-katlı CV karşılaştırması")
    parser.add_argument("--k", type=int, default=VARSAYILAN_K, help="CV kat sayısı (varsayılan 5)")
    parser.add_argument("--test-orani", type=float, default=VARSAYILAN_TEST_ORANI,
                        help="tek bölmedeki test oranı (varsayılan 0.2)")
    parser.add_argument("--seed-sayisi", type=int, default=VARSAYILAN_SEED_SAYISI,
                        help="denenecek random_state sayısı (varsayılan 30)")
    args = parser.parse_args()
    # Anlamsız değerleri baştan, anlaşılır bir mesajla reddet
    if not 2 <= args.k <= 50:
        parser.error("--k 2 ile 50 arasında olmalı (en az 2 kat gerekir)")
    if not 0.05 <= args.test_orani <= 0.95:
        parser.error("--test-orani 0.05 ile 0.95 arasında olmalı")
    if args.seed_sayisi < 2:
        parser.error("--seed-sayisi en az 2 olmalı (tek değerin standart sapması olmaz)")
    return args


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # Türkçe karakterler her terminalde çalışsın
    args = argumanlari_al()
    varsayilan_mi = (args.k, args.test_orani, args.seed_sayisi) == (
        VARSAYILAN_K, VARSAYILAN_TEST_ORANI, VARSAYILAN_SEED_SAYISI)
    klasor = CIKTI_KLASORU if varsayilan_mi else DENEME_KLASORU
    klasor.mkdir(exist_ok=True)
    seedler = list(range(args.seed_sayisi))  # 0, 1, 2, ..., seed_sayisi-1

    print("1/5 Veri yükleniyor...")
    X, y = veri_yukle()
    print(f"    {X.shape[0]} örnek, {X.shape[1]} özellik, pozitif (kötü huylu) oranı: {y.mean():.3f}")

    print(f"2/5 Ana deney: {len(seedler)} seed × (tek bölme + {args.k}-katlı CV)...")
    sonuclar = ana_deney(X, y, seedler, args.k, args.test_orani)
    ozet = ozet_tablosu(sonuclar)

    print(f"3/5 k etkisi deneyi: k = {K_LISTESI}...")
    k_tablosu = k_etkisi_deneyi(X, y, seedler, K_LISTESI)

    print("4/5 Bonus: veri sızıntısı deneyi...")
    sizinti_tablosu = sizinti_deneyi(X, y, seedler, args.k)

    print("5/5 Çıktılar kaydediliyor...")
    sonuclar.to_csv(klasor / "seed_bazli_sonuclar.csv", index=False)
    ozet.to_csv(klasor / "karsilastirma_ozeti.csv", index=False)
    k_tablosu.to_csv(klasor / "k_etkisi.csv", index=False)
    sizinti_tablosu.to_csv(klasor / "veri_sizintisi.csv", index=False)

    grafik_dagilim(sonuclar, args.k, klasor / "01_dagilim_kutu.png")
    grafik_seed_bazli(sonuclar, klasor / "02_seed_bazli.png")
    grafik_k_etkisi(k_tablosu, klasor / "03_k_etkisi.png")
    grafik_sizinti(sizinti_tablosu, klasor / "04_veri_sizintisi.png")

    ayarlar = {
        "zaman": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "k": args.k,
        "test_orani": args.test_orani,
        "seed_sayisi": args.seed_sayisi,
        "n_ornek": int(X.shape[0]),
        "k_listesi": K_LISTESI,
    }
    rapor_yaz(sonuclar, ozet, k_tablosu, sizinti_tablosu, ayarlar, klasor / "sonuc_raporu.md")
    calisma_bilgisi_kaydet(ayarlar, klasor / "calisma_bilgisi.json")

    # Ekrana kısa özet (asıl sonuçlar dosyalarda)
    print("\nÖZET (accuracy, ortalama ± std):")
    for _, satir in ozet.iterrows():
        print(f"  {satir['yontem']:<25} {satir['accuracy_mean']:.4f} ± {satir['accuracy_std']:.4f}"
              f"   (min {satir['accuracy_min']:.4f}, max {satir['accuracy_max']:.4f})")
    print(f"\nTüm çıktılar: {klasor}")


if __name__ == "__main__":
    main()
