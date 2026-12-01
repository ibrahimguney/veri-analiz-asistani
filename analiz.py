"""İstatistiksel analiz fonksiyonları.

Bu modül arayüzden (Streamlit) bağımsızdır; Colab'da veya başka bir
projede de doğrudan içe aktarılıp kullanılabilir:

    import analiz as A
    df = A.ornek_veri()
    sonuc = A.analiz(df, "yontem", "sinav_puani")
    print(sonuc["yorum"])
"""
from __future__ import annotations

import io

import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.outliers_influence import variance_inflation_factor


# ---------------------------------------------------------------- yardımcılar
def sayi(x, basamak: int = 2) -> str:
    """Sayıyı Türkçe ondalık virgülüyle yazar."""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "-"
    return f"{x:.{basamak}f}".replace(".", ",")


def p_yaz(p: float) -> str:
    return "p < 0,001" if p < 0.001 else f"p = {sayi(p, 3)}"


def dosya_oku(ad: str, icerik: bytes) -> pd.DataFrame:
    """CSV veya Excel okur. Türkçe Excel'den çıkan ';' ayırıcı ve
    ondalık virgül biçimini otomatik tanır."""
    if ad.lower().endswith(".xlsx"):
        return pd.read_excel(io.BytesIO(icerik))

    metin = None
    for kod in ("utf-8-sig", "cp1254"):
        try:
            metin = icerik.decode(kod)
            break
        except UnicodeDecodeError:
            continue
    if metin is None:
        metin = icerik.decode("latin-1")

    ornek = metin[:5000]
    ayirici = max([";", ",", "\t"], key=ornek.count)
    ondalik = "," if ayirici == ";" else "."
    return pd.read_csv(io.StringIO(metin), sep=ayirici, decimal=ondalik)


def degisken_turu(s: pd.Series) -> str:
    """Sayısal sütunlardan az sayıda farklı değeri olanlar (ör. 0/1 kodlama,
    1-5 Likert) kategorik kabul edilir."""
    s = s.dropna()
    if pd.api.types.is_numeric_dtype(s) and s.nunique() > 6:
        return "sayısal"
    return "kategorik"


def normal_mi(x, alfa: float = 0.05) -> bool:
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    if len(x) < 3 or np.ptp(x) == 0:
        return False
    if len(x) > 5000:
        return stats.normaltest(x).pvalue > alfa
    return stats.shapiro(x).pvalue > alfa


def _buyukluk_r(r: float) -> str:
    r = abs(r)
    if r < 0.1:
        return "çok küçük"
    if r < 0.3:
        return "küçük"
    if r < 0.5:
        return "orta"
    return "büyük"


def _buyukluk_d(d: float) -> str:
    d = abs(d)
    if d < 0.2:
        return "çok küçük"
    if d < 0.5:
        return "küçük"
    if d < 0.8:
        return "orta"
    return "büyük"


def _buyukluk_eta(e: float) -> str:
    if e < 0.01:
        return "çok küçük"
    if e < 0.06:
        return "küçük"
    if e < 0.14:
        return "orta"
    return "büyük"


# ---------------------------------------------------------------- örnek veri
def ornek_veri(n: int = 120, tohum: int = 42) -> pd.DataFrame:
    """Öğretim yöntemleri ve ön test–son test ölçümleri içeren kurgusal veri."""
    rng = np.random.default_rng(tohum)
    yontem = rng.choice(["Geleneksel", "Proje tabanlı", "Ters yüz"], n)
    cinsiyet = rng.choice(["Kız", "Erkek"], n)
    calisma = rng.gamma(4, 1.5, n).round(1)
    etki = pd.Series(yontem).map(
        {"Geleneksel": 0, "Proje tabanlı": 7, "Ters yüz": 12}
    ).to_numpy()
    puan = np.clip(45 + 3 * calisma + etki + rng.normal(0, 10, n), 0, 100).round()
    memnuniyet = rng.integers(1, 6, n)
    on_test = np.clip(rng.normal(55, 12, n), 0, 92).round(1)
    fark = rng.normal(6, 8, n).round(1)
    aykiri = np.abs(fark) >= 100
    while aykiri.any():
        fark[aykiri] = rng.normal(6, 8, aykiri.sum()).round(1)
        aykiri = np.abs(fark) >= 100
    alt_sinir = np.ceil(np.maximum(0, -fark) * 10) / 10
    ust_sinir = np.floor(np.minimum(100, 100 - fark) * 10) / 10
    on_test = np.clip(on_test, alt_sinir, ust_sinir)
    son_test = (on_test + fark).round(1)
    return pd.DataFrame(
        {
            "ogrenci_no": np.arange(1001, 1001 + n),
            "cinsiyet": cinsiyet,
            "yontem": yontem,
            "haftalik_calisma_saati": calisma,
            "sinav_puani": puan,
            "durum": np.where(puan >= 70, "Geçti", "Kaldı"),
            "memnuniyet_1_5": memnuniyet,
            "on_test_puani": on_test,
            "son_test_puani": son_test,
        }
    )


# ---------------------------------------------------------------- betimsel
def betimsel(df: pd.DataFrame) -> pd.DataFrame:
    satirlar = []
    for c in df.columns:
        if degisken_turu(df[c]) != "sayısal":
            continue
        s = pd.to_numeric(df[c], errors="coerce").dropna()
        satirlar.append(
            {
                "Değişken": c,
                "n": len(s),
                "Ortalama": s.mean(),
                "Std. sapma": s.std(),
                "En küçük": s.min(),
                "Medyan": s.median(),
                "En büyük": s.max(),
                "Çarpıklık": s.skew(),
                "Eksik": int(df[c].isna().sum()),
            }
        )
    return pd.DataFrame(satirlar)


def frekans(df: pd.DataFrame, sutun: str) -> pd.DataFrame:
    f = df[sutun].value_counts(dropna=False)
    return pd.DataFrame(
        {"Kategori": f.index.astype(str), "Frekans": f.values,
         "Yüzde": (f.values / f.values.sum() * 100).round(1)}
    )


# ---------------------------------------------------------------- analiz
def analiz(df: pd.DataFrame, x: str, y: str, alfa: float = 0.05) -> dict:
    """İki değişkenin türüne göre uygun testi seçer ve yorumlar.

    sayısal × sayısal   → Pearson / Spearman korelasyonu
    kategorik × sayısal → t-testi / Mann-Whitney / ANOVA / Kruskal-Wallis
    kategorik × kategorik → Ki-kare (gerekirse Fisher)
    """
    if x == y:
        raise ValueError("Lütfen iki farklı değişken seçin.")
    tx, ty = degisken_turu(df[x]), degisken_turu(df[y])
    if tx == ty == "sayısal":
        return _korelasyon(df, x, y, alfa)
    if tx == ty == "kategorik":
        return _ki_kare(df, x, y, alfa)
    grup, sayisal = (x, y) if tx == "kategorik" else (y, x)
    return _grup_karsilastirma(df, grup, sayisal, alfa)


def coklu_regresyon(df: pd.DataFrame, y: str, xs: list[str], alfa: float = 0.05) -> dict:
    """Tam gözlemlerle OLS ve artık/çoklu bağlantı kontrollerini hesaplar."""
    if not xs or len(set(xs)) != len(xs) or y in xs:
        raise ValueError("Bağımlı değişkenden farklı en az bir bağımsız değişken seçin.")
    if not pd.api.types.is_numeric_dtype(df[y]) or pd.api.types.is_bool_dtype(df[y]):
        raise ValueError("Bağımlı değişken sayısal olmalı.")
    d = df[[y] + xs].replace([np.inf, -np.inf], np.nan).dropna()
    n = len(d)
    if n < 3:
        raise ValueError("Bu analiz için en az 3 tam gözlem gerekli.")
    if d[y].nunique() < 2:
        raise ValueError("Bağımlı değişken sabit olmamalı.")

    notlar = [f"Eksik veya sonlu olmayan değer içeren {len(df) - n} satır analizden çıkarıldı."]
    sutunlar = [np.ones(n)]
    bilgiler = [("Sabit", None, None, None)]
    for x in xs:
        if degisken_turu(d[x]) == "sayısal":
            sutunlar.append(d[x].to_numpy(dtype=float))
            bilgiler.append((x, x, None, None))
        else:
            kategoriler = pd.Categorical(d[x]).remove_unused_categories().categories
            if len(kategoriler) < 2:
                raise ValueError(f"'{x}' değişkeninde en az iki kategori olmalı.")
            referans = kategoriler[0]
            notlar.append(f"'{x}' için referans kategori: '{referans}'.")
            for kategori in kategoriler[1:]:
                sutunlar.append((d[x] == kategori).to_numpy(dtype=float))
                bilgiler.append((f"{x}: {kategori}", x, kategori, referans))

    tasarim = np.column_stack(sutunlar)
    k = tasarim.shape[1]
    if n <= k:
        raise ValueError(f"Geçerli gözlem sayısı ({n}), parametre sayısından ({k}) büyük olmalı.")
    if np.linalg.matrix_rank(tasarim) < k:
        raise ValueError("Bağımsız değişkenler arasında tam doğrusal bağlantı var; "
                         "bir veya daha fazla değişkeni çıkarın.")
    if n < 10 * k:
        notlar.append(f"Uyarı: {n} gözlem, {k} parametrenin 10 katından az.")

    model = sm.OLS(d[y].to_numpy(dtype=float), tasarim).fit()
    artik = model.resid
    tahmin = model.fittedvalues
    notlar.append("F testi ve R² değerleri klasik OLS modeline aittir.")
    if np.ptp(artik) <= np.finfo(float).eps * max(1, np.max(np.abs(d[y]))) * 100:
        notlar.append("Artıklar sabit veya sıfıra çok yakın; normallik ve değişen varyans değerlendirilemez.")
        shapiro_p = bp_p = np.nan
    else:
        shapiro_p = stats.shapiro(artik).pvalue
        if n > 5000:
            notlar.append("Shapiro-Wilk p değeri 5.000'den fazla gözlemde yaklaşık olabilir.")
        if not np.isfinite(shapiro_p):
            notlar.append("Shapiro-Wilk normallik testi değerlendirilemedi.")
        elif shapiro_p < alfa:
            notlar.append(f"Uyarı: Shapiro-Wilk: {p_yaz(shapiro_p)}; "
                          "artıkların normalliği varsayımı ihlal ediliyor.")
        else:
            notlar.append(f"Shapiro-Wilk: {p_yaz(shapiro_p)}; "
                          "normallik varsayımına aykırılık saptanmadı.")
        bp_p = het_breuschpagan(artik, tasarim)[1]
        if not np.isfinite(bp_p):
            notlar.append("Breusch-Pagan testi değerlendirilemedi.")
        else:
            onek = "Uyarı: " if bp_p < alfa else ""
            notlar.append(f"{onek}Breusch-Pagan: {p_yaz(bp_p)}; "
                          + ("değişen varyans var." if bp_p < alfa
                             else "değişen varyans saptanmadı."))

    vif_satirlari = []
    for i, bilgi in enumerate(bilgiler[1:], 1):
        vif = variance_inflation_factor(tasarim, i)
        durum = "Ciddi uyarı" if vif > 10 else "Uyarı" if vif > 5 else "Uyarı yok"
        vif_satirlari.append({"Değişken": bilgi[0], "VIF": vif, "Durum": durum})
        if vif > 5:
            notlar.append(f"{durum}: '{bilgi[0]}' için VIF = {sayi(vif)}; çoklu bağlantı var.")

    def katsayi_tablosu(sonuc):
        aralik = sonuc.conf_int()
        satirlar = []
        for i, (ad, x, kategori, _) in enumerate(bilgiler):
            beta = (sonuc.params[i] * d[x].std() / d[y].std()
                    if x is not None and kategori is None else np.nan)
            satirlar.append({
                "Değişken": ad, "B": sonuc.params[i], "Standart hata": sonuc.bse[i],
                "Standartlaştırılmış β": beta, "t": sonuc.tvalues[i], "p": sonuc.pvalues[i],
                "%95 GA alt": aralik[i, 0], "%95 GA üst": aralik[i, 1],
            })
        return pd.DataFrame(satirlar)

    tablolar = {
        "Model özeti": pd.DataFrame([{
            "R²": model.rsquared, "Düzeltilmiş R²": model.rsquared_adj,
            "F": model.fvalue, "F p": model.f_pvalue, "Gözlem": n, "Parametre": k,
        }]),
        "Katsayılar": katsayi_tablosu(model),
        "VIF": pd.DataFrame(vif_satirlari),
    }
    yorum_modeli = model
    if np.isfinite(bp_p) and bp_p < alfa:
        yorum_modeli = model.get_robustcov_results(cov_type="HC3", use_t=True)
        tablolar["HC3 dayanıklı katsayılar"] = katsayi_tablosu(yorum_modeli)
        notlar.append("Değişen varyans nedeniyle yordayıcı yorumlarında HC3 dayanıklı sonuçlar kullanıldı.")
        if not np.isfinite(yorum_modeli.bse).all() or not np.isfinite(yorum_modeli.pvalues).all():
            notlar.append("Uyarı: Bazı HC3 sonuçları hesaplanamadı; yüksek kaldıraçlı gözlemleri kontrol edin.")
    anlamli = bool(model.f_pvalue < alfa)
    yorum = [
        f"Model istatistiksel olarak {'anlamlı' if anlamli else 'anlamlı değil'} "
        f"(F = {sayi(model.fvalue)}, {p_yaz(model.f_pvalue)}); "
        f"'{y}' değişkenindeki varyansın %{sayi(model.rsquared * 100, 1)} kadarını açıklıyor."
    ]
    for i, (_, x, kategori, referans) in enumerate(bilgiler[1:], 1):
        if np.isfinite(yorum_modeli.pvalues[i]) and yorum_modeli.pvalues[i] < alfa:
            b = yorum_modeli.params[i]
            if kategori is None:
                yon = "artışla" if b > 0 else "azalışla"
                yorum.append(f"'{x}' değişkenindeki 1 birimlik artış, diğer değişkenler sabitken "
                             f"'{y}' değişkeninde ortalama {sayi(abs(b), 1)} birimlik {yon} ilişkilidir.")
            else:
                yon = "yüksek" if b > 0 else "düşük"
                yorum.append(f"'{x}' için '{kategori}' grubu, '{referans}' gruba göre, "
                             f"diğer değişkenler sabitken '{y}' bakımından ortalama "
                             f"{sayi(abs(b), 1)} birim daha {yon}.")
    yorum.append("Regresyon nedensellik göstermez.")
    return {
        "tur": "regresyon", "test": "Çoklu doğrusal regresyon (OLS)", "n": n,
        "istatistik": f"F = {sayi(model.fvalue)}", "p": model.f_pvalue,
        "anlamli": anlamli, "etki": f"R² = {sayi(model.rsquared, 3)}",
        "yorum": yorum, "notlar": notlar, "tablolar": tablolar,
        "x": ", ".join(xs), "y": y, "tahmin": tahmin, "artik": artik,
        "shapiro_p": shapiro_p, "bp_p": bp_p,
    }


def on_test_son_test(df: pd.DataFrame, on: str, son: str, alfa: float = 0.05) -> dict:
    """Aynı satırdaki ön ve son ölçümleri, farkların dağılımına göre karşılaştırır."""
    if on == son:
        raise ValueError("Lütfen iki farklı sütun seçin.")
    if not all(pd.api.types.is_numeric_dtype(df[c]) and
               not pd.api.types.is_bool_dtype(df[c]) for c in (on, son)):
        raise ValueError("Ön test ve son test sütunları sayısal olmalı.")

    d = df[[on, son]].replace([np.inf, -np.inf], np.nan).dropna()
    n = len(d)
    if n < 5:
        raise ValueError("Bu analiz için en az 5 geçerli ölçüm çifti gerekli.")
    fark = d[son].to_numpy(dtype=float) - d[on].to_numpy(dtype=float)
    if not np.isfinite(fark).all():
        raise ValueError("Ölçüm farkları hesaplanamadı; değerlerin büyüklüğünü kontrol edin.")

    notlar = ["Farklar son test eksi ön test olarak hesaplandı; aynı satırdaki ölçümler eşleştirildi."]
    if len(df) != n:
        notlar.append(f"Eksik veya sonlu olmayan değer içeren {len(df) - n} satır analizden çıkarıldı.")
    if normal_mi(fark, alfa):
        t, p = stats.ttest_1samp(fark, 0)
        dz = fark.mean() / fark.std(ddof=1)
        test = "Eşleştirilmiş t-testi"
        ist = f"t({n - 1}) = {sayi(t)}"
        etki = f"Cohen's dᶻ = {sayi(abs(dz))} ({_buyukluk_d(dz)})"
        notlar.append("Ölçüm farkları normal dağılıma uyduğu için eşleştirilmiş t-testi kullanıldı.")
        notlar.append("Cohen's dᶻ, ortalama farkın farkların standart sapmasına bölümüdür.")
    else:
        sifir_olmayan = fark[fark != 0]
        if len(sifir_olmayan):
            w, p = stats.wilcoxon(fark, alternative="two-sided")
            siralar = stats.rankdata(abs(sifir_olmayan))
            r = (siralar[sifir_olmayan > 0].sum() -
                 siralar[sifir_olmayan < 0].sum()) / siralar.sum()
        else:
            w, p, r = 0.0, 1.0, 0.0
        test = "Wilcoxon işaretli sıralar testi"
        ist = f"W = {sayi(w, 1)}"
        etki = f"Sıra-çift serili r = {sayi(abs(r))} ({_buyukluk_r(r)})"
        if np.ptp(fark) == 0:
            notlar.append("Farklar sabit olduğundan normallik değerlendirilemez; Wilcoxon yöntemi kullanıldı.")
        else:
            notlar.append("Ölçüm farkları normal dağılıma uymadığı için Wilcoxon testi kullanıldı.")
        notlar.append("Sıra-çift serili r, sıfır olmayan farkların pozitif ve negatif sıra toplamlarından hesaplandı.")
        notlar.append("Wilcoxon testi farkların sıfır çevresinde simetrik olduğunu varsayar.")
        if not len(sifir_olmayan):
            notlar.append("Tüm farklar sıfır olduğu için test istatistiği 0 ve p değeri 1 olarak gösterildi.")

    anlamli = p < alfa
    durum = "anlamlı bir fark var" if anlamli else "anlamlı bir fark bulunmadı"
    yorum = [
        f"'{on}' ile '{son}' ölçümleri arasında istatistiksel olarak {durum} "
        f"({ist}, {p_yaz(p)}).",
        f"Ortalama değişim (son test − ön test) {sayi(fark.mean())}; "
        f"medyan değişim {sayi(np.median(fark))}.",
    ]
    ozet = pd.DataFrame({
        "Ölçüm": ["Ön test", "Son test"],
        "Değişken": [on, son],
        "n": [n, n],
        "Ortalama": [d[on].mean(), d[son].mean()],
        "Std. sapma": [d[on].std(), d[son].std()],
        "Medyan": [d[on].median(), d[son].median()],
    })
    return {
        "tur": "eslestirilmis", "test": test, "n": n, "istatistik": ist,
        "p": p, "anlamli": anlamli, "etki": etki, "yorum": yorum,
        "notlar": notlar, "tablolar": {"Ölçüm özeti": ozet}, "x": on, "y": son,
    }


def _korelasyon(df, x, y, alfa):
    d = df[[x, y]].apply(pd.to_numeric, errors="coerce").dropna()
    n = len(d)
    if n < 5:
        raise ValueError("Bu analiz için en az 5 tam gözlem gerekli.")
    normal = normal_mi(d[x], alfa) and normal_mi(d[y], alfa)
    if normal:
        r, p = stats.pearsonr(d[x], d[y])
        ad, sembol = "Pearson korelasyonu", "r"
        neden = "İki değişken de normal dağılıma uyduğu için Pearson korelasyonu kullanıldı."
    else:
        r, p = stats.spearmanr(d[x], d[y])
        ad, sembol = "Spearman sıra korelasyonu", "rₛ"
        neden = ("Değişkenlerden en az biri normal dağılmadığı için (Shapiro-Wilk) "
                 "parametrik olmayan Spearman korelasyonu kullanıldı.")
    anlamli = p < alfa
    guc = _buyukluk_r(r)
    yon = "pozitif" if r > 0 else "negatif"
    if anlamli:
        yorum = [
            f"'{x}' ile '{y}' arasında {guc} düzeyde, {yon} yönlü ve istatistiksel "
            f"olarak anlamlı bir ilişki var ({sembol} = {sayi(r)}, {p_yaz(p)}).",
            f"Yani '{x}' arttıkça '{y}' "
            + ("de artma eğiliminde." if r > 0 else "azalma eğiliminde."),
            "Not: Korelasyon nedensellik göstermez.",
        ]
    else:
        yorum = [
            f"'{x}' ile '{y}' arasında istatistiksel olarak anlamlı bir ilişki "
            f"bulunmadı ({sembol} = {sayi(r)}, {p_yaz(p)})."
        ]
    return {
        "tur": "korelasyon", "test": ad, "n": n,
        "istatistik": f"{sembol} = {sayi(r)}", "p": p, "anlamli": anlamli,
        "etki": f"{sembol} = {sayi(r)} ({guc})", "yorum": yorum,
        "notlar": [neden], "tablolar": {}, "x": x, "y": y,
    }


def _grup_karsilastirma(df, grup, sayisal, alfa):
    d = df[[grup, sayisal]].copy()
    d[sayisal] = pd.to_numeric(d[sayisal], errors="coerce")
    d = d.dropna()
    d[grup] = d[grup].astype(str)
    gruplar = {k: v[sayisal].to_numpy() for k, v in d.groupby(grup)}
    atilan = [k for k, v in gruplar.items() if len(v) < 2]
    gruplar = {k: v for k, v in gruplar.items() if len(v) >= 2}
    if len(gruplar) < 2:
        raise ValueError("Karşılaştırma için en az 2 gözlemli en az iki grup gerekli.")
    if len(gruplar) > 15:
        raise ValueError(f"'{grup}' değişkeninde çok fazla grup var ({len(gruplar)}). "
                         "Grup değişkeni olarak daha az kategorili bir sütun seçin.")
    d = d[d[grup].isin(gruplar)]
    n = len(d)

    ozet = (d.groupby(grup)[sayisal]
              .agg(n="count", Ortalama="mean", **{"Std. sapma": "std"}, Medyan="median")
              .sort_values("Ortalama", ascending=False)
              .reset_index().rename(columns={grup: "Grup"}))

    normal = all(normal_mi(v, alfa) for v in gruplar.values())
    k = len(gruplar)
    notlar, tablolar = [], {"Grup özeti": ozet}
    if atilan:
        notlar.append(f"Tek gözlemli gruplar analizden çıkarıldı: {', '.join(atilan)}.")
    normal_notu = ("Tüm gruplar normal dağılıma uyduğu için parametrik test kullanıldı."
                   if normal else
                   "En az bir grup normal dağılmadığı için (Shapiro-Wilk) parametrik "
                   "olmayan test kullanıldı.")
    notlar.insert(0, normal_notu)

    adlar = list(gruplar)
    if k == 2:
        a, b = gruplar[adlar[0]], gruplar[adlar[1]]
        if normal:
            t, p = stats.ttest_ind(a, b, equal_var=False)
            ss = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1))
                         / (len(a) + len(b) - 2))
            cd = (a.mean() - b.mean()) / ss if ss > 0 else 0.0
            test = "Bağımsız örneklem t-testi (Welch)"
            ist = f"t = {sayi(t)}"
            etki = f"Cohen's d = {sayi(abs(cd))} ({_buyukluk_d(cd)})"
            notlar.append("Welch düzeltmesi, grup varyanslarının eşit olmasını gerektirmez.")
        else:
            u, p = stats.mannwhitneyu(a, b, alternative="two-sided")
            rb = 2 * u / (len(a) * len(b)) - 1
            test = "Mann-Whitney U testi"
            ist = f"U = {sayi(u, 1)}"
            etki = f"Sıra-çift serili r = {sayi(abs(rb))} ({_buyukluk_r(rb)})"
    else:
        if normal:
            f, p = stats.f_oneway(*gruplar.values())
            tum = d[sayisal].to_numpy()
            ss_ara = sum(len(v) * (v.mean() - tum.mean()) ** 2 for v in gruplar.values())
            ss_top = ((tum - tum.mean()) ** 2).sum()
            eta = ss_ara / ss_top if ss_top > 0 else 0.0
            test = "Tek yönlü varyans analizi (ANOVA)"
            ist = f"F = {sayi(f)}"
            etki = f"η² = {sayi(eta, 3)} ({_buyukluk_eta(eta)})"
        else:
            h, p = stats.kruskal(*gruplar.values())
            eps = h / (n - 1)
            test = "Kruskal-Wallis H testi"
            ist = f"H = {sayi(h)}"
            etki = f"ε² = {sayi(eps, 3)} ({_buyukluk_eta(eps)})"

    anlamli = p < alfa
    en_yuksek, en_dusuk = ozet.iloc[0], ozet.iloc[-1]
    if anlamli:
        yorum = [
            f"'{grup}' gruplarına göre '{sayisal}' değerleri arasında istatistiksel "
            f"olarak anlamlı bir fark var ({ist}, {p_yaz(p)}).",
            f"En yüksek ortalama '{en_yuksek['Grup']}' grubunda ({sayi(en_yuksek['Ortalama'])}), "
            f"en düşük ortalama '{en_dusuk['Grup']}' grubunda ({sayi(en_dusuk['Ortalama'])}).",
            f"Etki büyüklüğü: {etki}.",
        ]
        if k > 2:
            tablolar["İkili karşılaştırmalar"] = _ikili(gruplar, normal)
            yorum.append("Hangi grupların birbirinden farklı olduğu aşağıdaki ikili "
                         "karşılaştırma tablosunda görülebilir.")
    else:
        yorum = [
            f"'{grup}' gruplarına göre '{sayisal}' değerleri arasında istatistiksel "
            f"olarak anlamlı bir fark bulunmadı ({ist}, {p_yaz(p)}).",
            "Gözlenen ortalama farkları rastlantısal olabilir.",
        ]
    return {
        "tur": "grup", "test": test, "n": n, "istatistik": ist, "p": p,
        "anlamli": anlamli, "etki": etki, "yorum": yorum, "notlar": notlar,
        "tablolar": tablolar, "x": grup, "y": sayisal,
    }


def _ikili(gruplar: dict, normal: bool) -> pd.DataFrame:
    adlar = list(gruplar)
    satirlar = []
    if normal:
        sonuc = stats.tukey_hsd(*gruplar.values())
        for i in range(len(adlar)):
            for j in range(i + 1, len(adlar)):
                satirlar.append({
                    "Grup 1": adlar[i], "Grup 2": adlar[j],
                    "Ortalama farkı": gruplar[adlar[i]].mean() - gruplar[adlar[j]].mean(),
                    "p (Tukey)": sonuc.pvalue[i, j],
                })
    else:
        m = len(adlar) * (len(adlar) - 1) / 2
        for i in range(len(adlar)):
            for j in range(i + 1, len(adlar)):
                p = stats.mannwhitneyu(gruplar[adlar[i]], gruplar[adlar[j]],
                                       alternative="two-sided").pvalue
                satirlar.append({
                    "Grup 1": adlar[i], "Grup 2": adlar[j],
                    "Medyan farkı": np.median(gruplar[adlar[i]]) - np.median(gruplar[adlar[j]]),
                    "p (Bonferroni)": min(1.0, p * m),
                })
    return pd.DataFrame(satirlar)


def _ki_kare(df, x, y, alfa):
    d = df[[x, y]].dropna().astype(str)
    tablo = pd.crosstab(d[x], d[y])
    if tablo.shape[0] < 2 or tablo.shape[1] < 2:
        raise ValueError("Her iki değişkende de en az iki kategori olmalı.")
    if tablo.shape[0] > 20 or tablo.shape[1] > 20:
        raise ValueError("Kategori sayısı çok fazla (20'den fazla). Daha az kategorili "
                         "değişkenler seçin.")
    n = int(tablo.values.sum())
    chi2, p, sd, beklenen = stats.chi2_contingency(tablo)
    v = np.sqrt(chi2 / (n * (min(tablo.shape) - 1)))
    test, ist = "Ki-kare bağımsızlık testi", f"χ²({sd}) = {sayi(chi2)}"
    notlar = ["İki kategorik değişken arasındaki ilişki için ki-kare testi kullanıldı."]
    dusuk = (beklenen < 5).mean()
    if dusuk > 0.2:
        if tablo.shape == (2, 2):
            _, p = stats.fisher_exact(tablo.values)
            test, ist = "Fisher'in kesin testi", "kesin test"
            notlar.append("Beklenen frekansı 5'ten küçük hücre oranı yüksek olduğu için "
                          "2×2 tabloda Fisher'in kesin testi kullanıldı.")
        else:
            notlar.append(f"Uyarı: Hücrelerin %{sayi(dusuk * 100, 0)}'inde beklenen frekans "
                          "5'ten küçük. Sonucu dikkatle yorumlayın veya kategorileri birleştirin.")
    anlamli = p < alfa
    yuzde = (pd.crosstab(d[x], d[y], normalize="index") * 100).round(1)
    if anlamli:
        yorum = [
            f"'{x}' ile '{y}' arasında istatistiksel olarak anlamlı bir ilişki var "
            f"({ist}, {p_yaz(p)}).",
            f"Yani '{y}' dağılımı '{x}' kategorilerine göre farklılaşıyor; satır "
            "yüzdeleri tablosu farkın nerede olduğunu gösterir.",
            f"Etki büyüklüğü: Cramér's V = {sayi(v)} ({_buyukluk_r(v)}).",
        ]
    else:
        yorum = [
            f"'{x}' ile '{y}' arasında istatistiksel olarak anlamlı bir ilişki "
            f"bulunmadı ({ist}, {p_yaz(p)}). İki değişken birbirinden bağımsız görünüyor."
        ]
    return {
        "tur": "capraz", "test": test, "n": n, "istatistik": ist, "p": p,
        "anlamli": anlamli, "etki": f"Cramér's V = {sayi(v)} ({_buyukluk_r(v)})",
        "yorum": yorum, "notlar": notlar,
        "tablolar": {"Çapraz tablo (frekans)": tablo.reset_index(),
                     "Satır yüzdeleri (%)": yuzde.reset_index()},
        "x": x, "y": y,
    }


def _varimax(yukler: np.ndarray, maksimum_dongu: int = 1000,
              tolerans: float = 1e-6) -> np.ndarray:
    """Kaiser varimax dik döndürmesini uygular."""
    p, k = yukler.shape
    if k < 2:
        return yukler.copy()
    r = np.eye(k)
    for _ in range(maksimum_dongu):
        b = yukler @ r
        d = np.diag((b * b).sum(axis=0)) - 1.0 / p
        u, s, vh = np.linalg.svd(yukler.T @ (b ** 3 - b @ d))
        r_yeni = u @ vh
        if np.abs(r_yeni - r).max() < tolerans:
            r = r_yeni
            break
        r = r_yeni
    return yukler @ r


def faktor_analizi(df: pd.DataFrame, sutunlar: list[str] | None = None,
                   faktor_sayisi: int | None = None, alfa: float = 0.05,
                   **secenekler) -> dict:
    """Keşfedici faktör analizini korelasyon matrisi, özdeğerler ve
    varimax dönüştürülmüş yükler üzerinden hesaplar.

    İlave anahtar adları uyumluluk için kabul edilir:
    n_factors, n_faktor, n_factor.
    """
    for ad in ("sutunlar", "degiskenler", "columns", "variables"):
        if ad in secenekler and secenekler[ad] is not None:
            sutunlar = secenekler[ad]
            break
    if sutunlar is None:
        sutunlar = [
            c for c in df.columns
            if pd.api.types.is_numeric_dtype(df[c])
            and not pd.api.types.is_bool_dtype(df[c])
            and degisken_turu(df[c]) == "sayısal"
        ]
    elif isinstance(sutunlar, str):
        sutunlar = [sutunlar]
    sutunlar = list(dict.fromkeys(sutunlar))
    for ad in ("n_factors", "n_faktor", "n_factor"):
        if ad in secenekler and secenekler[ad] is not None:
            faktor_sayisi = secenekler[ad]
    if len(sutunlar) < 2:
        raise ValueError("Faktör analizi için en az iki sayısal değişken seçin.")
    if len(set(sutunlar)) != len(sutunlar):
        raise ValueError("Her değişken yalnızca bir kez seçilmelidir.")
    for c in sutunlar:
        if c not in df.columns:
            raise ValueError(f"'{c}' veri içinde bulunamadı.")
        if not pd.api.types.is_numeric_dtype(df[c]) or pd.api.types.is_bool_dtype(df[c]):
            raise ValueError("Faktör analizindeki değişkenler sayısal olmalı.")

    d = df[sutunlar].replace([np.inf, -np.inf], np.nan).dropna()
    n = len(d)
    p = len(sutunlar)
    if n < 5:
        raise ValueError("Faktör analizi için en az 5 geçerli gözlem gerekli.")
    if p < 2:
        raise ValueError("Faktör analizi için en az iki değişken gerekli.")
    if n < p + 2:
        raise ValueError("Geçerli gözlem sayısı, değişken sayısından büyük olmalı.")

    veri = d.to_numpy(dtype=float)
    std = veri.std(axis=0, ddof=1)
    sabit = np.flatnonzero(std <= np.finfo(float).eps)
    if len(sabit):
        adlar = ", ".join(sutunlar[i] for i in sabit)
        raise ValueError(f"Sabit değişkenler faktör analizinde kullanılamaz: {adlar}.")
    z = (veri - veri.mean(axis=0)) / std
    r = np.corrcoef(z, rowvar=False)
    if r.ndim == 0:
        r = np.array([[r]])
    if not np.isfinite(r).all():
        raise ValueError("Değişkenlerin korelasyon matrisi hesaplanamadı.")
    if np.linalg.matrix_rank(r) < p:
        raise ValueError("Değişkenler arasında tam doğrusal bağımlılık var; "
                         "bir veya daha fazla değişkeni çıkarın.")

    inv_r = np.linalg.inv(r)
    partial = -inv_r / np.sqrt(np.outer(np.diag(inv_r), np.diag(inv_r)))
    np.fill_diagonal(partial, 0.0)
    r_off = r - np.diag(np.diag(r))
    kmo_parca = ((r_off ** 2).sum(axis=0) /
                 ((r_off ** 2).sum(axis=0) + (partial ** 2).sum(axis=0)))
    kmo = float((r_off ** 2).sum() / ((r_off ** 2).sum() + (partial ** 2).sum()))
    if not np.isfinite(kmo):
        kmo = 0.0

    determinant = float(np.linalg.det(r))
    bartlett_df = p * (p - 1) / 2
    bartlett_chi2 = -(n - 1 - (2 * p + 5) / 6) * np.log(max(determinant, np.finfo(float).tiny))
    bartlett_p = float(stats.chi2.sf(bartlett_chi2, bartlett_df))

    ozdegerler, eigenvektorler = np.linalg.eigh(r)
    sirali = np.argsort(ozdegerler)[::-1]
    ozdegerler = np.real(ozdegerler[sirali])
    eigenvektorler = np.real(eigenvektorler[:, sirali])

    if faktor_sayisi is None:
        faktor_sayisi = int(np.sum(ozdegerler > 1.0))
    if faktor_sayisi < 1:
        faktor_sayisi = 1
    if faktor_sayisi >= p:
        faktor_sayisi = p - 1
    pozitif = np.maximum(ozdegerler[:faktor_sayisi], 0)
    yukler_dondurulmemis = eigenvektorler[:, :faktor_sayisi] * np.sqrt(pozitif)
    yukler = _varimax(yukler_dondurulmemis)

    comunality = np.sum(yukler ** 2, axis=1)
    varyans = np.sum(yukler ** 2, axis=0)
    aciklanan_toplam = float(varyans.sum())
    varyans_yuzdesi = varyans / p * 100
    birikimli = np.cumsum(varyans_yuzdesi)

    yukler_tablosu = pd.DataFrame(
        yukler,
        index=sutunlar,
        columns=[f"Faktör {i + 1}" for i in range(faktor_sayisi)],
    ).reset_index().rename(columns={"index": "Değişken"})
    ozdeger_tablosu = pd.DataFrame({
        "Faktör": [i + 1 for i in range(p)],
        "Özdeğer": ozdegerler,
        "Varyans yüzdesi": ozdegerler / p * 100,
    })
    ozdeger_tablosu["Kümülatif varyans"] = ozdeger_tablosu["Varyans yüzdesi"].cumsum()
    varyans_tablosu = pd.DataFrame({
        "Faktör": [i + 1 for i in range(faktor_sayisi)],
        "Döndürülmüş yük kareler toplamı": varyans,
        "Varyans yüzdesi": varyans_yuzdesi,
        "Kümülatif varyans": birikimli,
    })
    suitability = pd.DataFrame([{
        "KMO": kmo,
        "Bartlett χ²": bartlett_chi2,
        "sd": bartlett_df,
        "Bartlett p": bartlett_p,
    }])
    msa = pd.DataFrame({"Değişken": sutunlar, "MSA": kmo_parca})
    communalities = pd.DataFrame({
        "Değişken": sutunlar,
        "Başlangıç": np.ones(p),
        "Çıkarma": comunality,
    })

    if kmo >= 0.8:
        kmo_yorum = "mükemmel"
    elif kmo >= 0.7:
        kmo_yorum = "iyi"
    elif kmo >= 0.6:
        kmo_yorum = "orta"
    elif kmo >= 0.5:
        kmo_yorum = "zayıf"
    else:
        kmo_yorum = "kabul edilemez"

    anlamli = bartlett_p < alfa
    yorum = [
        f"KMO örneklem uygunluğu ölçütü {sayi(kmo, 3)}; uygunluk düzeyi {kmo_yorum}.",
        ("Bartlett küresellik testi anlamlı; değişkenler ortak faktörler için "
         f"uygun olabilir ({p_yaz(bartlett_p)})."
         if anlamli else
         "Bartlett küresellik testi anlamlı değil; korelasyon matrisi ortak "
         f"faktör yapısı için yeterli görünmeyebilir ({p_yaz(bartlett_p)})."),
        f"Döndürülmüş {faktor_sayisi} faktör toplam varyansın "
        f"%{sayi(aciklanan_toplam / p * 100, 1)} kadarını açıklıyor.",
    ]
    notlar = [
        "Analiz korelasyon matrisi üzerinden PCA başlangıç özdeğerleri ve varimax "
        "dik döndürme ile yapılmıştır.",
        "Özdeğer kuralına göre 1'den büyük özdeğer sayısı faktör sayısı olarak "
        "kullanılmıştır; kullanıcı daha farklı bir sayıda faktör seçebilir.",
        "Eksik veya sonlu olmayan değer içeren satırlar analizden çıkarılmıştır.",
        f"{n} geçerli gözlem ve {p} değişken analiz edilmiştir.",
    ]
    if len(df) != n:
        notlar.append(f"Eksik veya sonlu olmayan değer içeren {len(df) - n} satır çıkarıldı.")
    if kmo < 0.6:
        notlar.append("Uyarı: KMO değeri 0,60'ın altında; faktör çözümünü dikkatle yorumlayın.")

    skorlar = z @ np.linalg.inv(r) @ yukler
    return {
        "tur": "faktor", "test": "Keşfedici faktör analizi",
        "n": n, "istatistik": f"KMO = {sayi(kmo, 3)}",
        "p": bartlett_p, "anlamli": anlamli,
        "etki": f"Kümülatif açıklanan varyans = %{sayi(birikimli[-1], 1)}",
        "yorum": yorum, "notlar": notlar,
        "tablolar": {
            "KMO ve Bartlett": suitability,
            "KMO (MSA)": msa,
            "Özdeğerler": ozdeger_tablosu,
            "Döndürülmüş varyans": varyans_tablosu,
            "Ortaklıklar": communalities,
            "Faktör yükleri": yukler_tablosu,
        },
        "x": ", ".join(sutunlar), "y": f"{faktor_sayisi} faktör",
        "sutunlar": sutunlar, "faktor_sayisi": faktor_sayisi,
        "kmo": kmo, "kmo_per_variable": kmo_parca,
        "bartlett_chi2": bartlett_chi2, "bartlett_p": bartlett_p,
        "kmo_degeri": kmo, "bartlett_chi_kare": bartlett_chi2,
        "bartlett_p_degeri": bartlett_p,
        "bartlett_sd": int(bartlett_df),
        "eigenvalues": ozdegerler, "ozdegerler": ozdegerler,
        "loadings": yukler, "yukler": yukler,
        "faktor_yukleri": yukler,
        "faktor_skorlari": skorlar, "factor_scores": skorlar,
        "correlation": r, "korelasyon_matrisi": r,
        "communalities": comunality,
        "aciklanan_varyans": birikimli[-1],
    }


# Kısa İngilizce yardımcı adı
factor_analysis = faktor_analizi
kesfedici_faktor_analizi = faktor_analizi


def dogrulayici_faktor_analizi(
    df: pd.DataFrame,
    faktorlar: dict[str, list[str]],
    alfa: float = 0.05,
) -> dict:
    """Belirtilen ölçüm modelini maksimum olabilirlikle tahmin eder.

    Her faktör en az üç göstergeye sahip olmalı; göstergeler faktörler arasında
    paylaşılmaz. Faktörler birbiriyle korelasyonlu, artıklar ilişkisiz kabul edilir.
    """
    from semopy import Model, calc_stats

    if not isinstance(faktorlar, dict) or not faktorlar:
        raise ValueError("En az bir faktör ve gösterge listesi belirtin.")

    temiz_faktorlar: dict[str, list[str]] = {}
    for ad, gostergeler in faktorlar.items():
        ad = str(ad).strip()
        if not ad or ad in temiz_faktorlar:
            raise ValueError("Faktör adları boş olamaz ve benzersiz olmalıdır.")
        if isinstance(gostergeler, str):
            gostergeler = [gostergeler]
        elif not isinstance(gostergeler, (list, tuple)):
            raise ValueError(f"'{ad}' faktörünün göstergeleri bir liste olmalıdır.")
        gostergeler = list(dict.fromkeys(gostergeler))
        if len(gostergeler) < 3:
            raise ValueError(f"'{ad}' faktörü için en az üç gösterge seçin.")
        temiz_faktorlar[ad] = gostergeler

    tum_gostergeler = [
        g for gostergeler in temiz_faktorlar.values() for g in gostergeler
    ]
    if len(set(tum_gostergeler)) != len(tum_gostergeler):
        raise ValueError("Bir gösterge birden fazla faktöre atanamaz.")
    for g in tum_gostergeler:
        if g not in df.columns:
            raise ValueError(f"'{g}' veri içinde bulunamadı.")
        if not pd.api.types.is_numeric_dtype(df[g]) or pd.api.types.is_bool_dtype(df[g]):
            raise ValueError("Doğrulayıcı faktör analizindeki göstergeler sayısal olmalı.")

    d = (df[tum_gostergeler].apply(pd.to_numeric, errors="coerce")
         .replace([np.inf, -np.inf], np.nan)
         .dropna())
    n, p = d.shape
    if n < 5:
        raise ValueError("Doğrulayıcı faktör analizi için en az 5 geçerli gözlem gerekli.")
    if n <= p:
        raise ValueError("Geçerli gözlem sayısı gösterge sayısından fazla olmalı.")

    std = d.std(axis=0, ddof=1)
    sabit = std.index[std <= np.finfo(float).eps].tolist()
    if sabit:
        raise ValueError("Sabit göstergeler analizde kullanılamaz: "
                         + ", ".join(map(str, sabit)) + ".")
    if np.linalg.matrix_rank(d.corr().to_numpy()) < p:
        raise ValueError("Göstergeler arasında tam doğrusal bağımlılık var; "
                         "bir veya daha fazla göstergeyi çıkarın.")

    observed_names = {name: f"x{i + 1}" for i, name in enumerate(tum_gostergeler)}
    factor_names = {name: f"F{i + 1}" for i, name in enumerate(temiz_faktorlar)}
    lines = [
        f"{factor_names[factor]} =~ "
        + " + ".join(observed_names[indicator] for indicator in indicators)
        for factor, indicators in temiz_faktorlar.items()
    ]
    latent = list(factor_names.values())
    lines.extend(
        f"{latent[i]} ~~ {latent[j]}"
        for i in range(len(latent))
        for j in range(i + 1, len(latent))
    )
    model = Model("\n".join(lines))
    data = d.rename(columns=observed_names)
    fit_result = model.fit(data)
    if not fit_result.success:
        raise ValueError(f"CFA modeli yakınsamadı: {fit_result.message}")

    estimates = model.inspect(std_est=True)
    standardized_column = "Est. Std" if "Est. Std" in estimates.columns else None
    loadings = estimates.loc[estimates["op"] == "~"].copy()
    loadings["Faktör"] = loadings["rval"].map({v: k for k, v in factor_names.items()})
    loadings["Gösterge"] = loadings["lval"].map({v: k for k, v in observed_names.items()})
    loading_table = pd.DataFrame({
        "Faktör": loadings["Faktör"],
        "Gösterge": loadings["Gösterge"],
        "Yük": loadings["Estimate"],
        "Standartlaştırılmış yük": (
            loadings[standardized_column] if standardized_column else loadings["Estimate"]
        ),
        "SH": loadings["Std. Err"] if "Std. Err" in loadings else np.nan,
        "z": loadings["z-value"] if "z-value" in loadings else np.nan,
        "p": loadings["p-value"] if "p-value" in loadings else np.nan,
    }).reset_index(drop=True)
    for column in ("Yük", "Standartlaştırılmış yük", "SH", "z", "p"):
        loading_table[column] = pd.to_numeric(loading_table[column], errors="coerce")

    latent_set = set(factor_names.values())
    correlations = estimates.loc[
        (estimates["op"] == "~~")
        & (estimates["lval"] != estimates["rval"])
        & estimates["lval"].isin(latent_set)
        & estimates["rval"].isin(latent_set)
    ].copy()
    correlation_table = pd.DataFrame({
        "Faktör 1": correlations["lval"].map({v: k for k, v in factor_names.items()}),
        "Faktör 2": correlations["rval"].map({v: k for k, v in factor_names.items()}),
        "Kovaryans": correlations["Estimate"],
        "Standartlaştırılmış korelasyon": (
            correlations[standardized_column] if standardized_column else np.nan
        ),
        "SH": correlations["Std. Err"] if "Std. Err" in correlations else np.nan,
        "z": correlations["z-value"] if "z-value" in correlations else np.nan,
        "p": correlations["p-value"] if "p-value" in correlations else np.nan,
    }).reset_index(drop=True)

    degrees = p * (p + 1) // 2 - (2 * p + len(latent) * (len(latent) - 1) // 2)
    if degrees > 0:
        fit = calc_stats(model).iloc[0]

        def fit_value(name: str) -> float | None:
            value = float(fit[name])
            return value if np.isfinite(value) else None

        chi2 = fit_value("chi2")
        p_value = fit_value("chi2 p-value")
        fit_values = {
            "χ²": chi2, "sd": degrees, "p": p_value,
            "CFI": fit_value("CFI"), "TLI": fit_value("TLI"),
            "RMSEA": fit_value("RMSEA"), "AIC": fit_value("AIC"),
            "BIC": fit_value("BIC"),
        }
        yorum = [
            f"Model ki-kare testi: χ²({degrees}) = {sayi(chi2)}, "
            f"{p_yaz(p_value) if p_value is not None else 'p hesaplanamadı'}.",
            "Uyum indeksleri modelin veriye uyumunu birlikte değerlendirmek için "
            "incelenmelidir; ki-kare testi örneklem büyüklüğüne duyarlıdır.",
            "İyi uyum tek başına modelin doğru olduğunu veya nedensel ilişkileri kanıtlamaz.",
        ]
    else:
        chi2 = p_value = None
        fit_values = {
            "χ²": None, "sd": degrees, "p": None, "CFI": None, "TLI": None,
            "RMSEA": None, "AIC": None, "BIC": None,
        }
        yorum = [
            "Model tam tanımlı; genel uyum indeksleri hesaplanamaz."
        ]
    fit_table = pd.DataFrame([fit_values])
    notlar = [
        "Sürekli ve yaklaşık normal göstergeler için maksimum olabilirlik tahmini kullanıldı.",
        "Eksik veya sonlu olmayan değer içeren satırlar analizden çıkarıldı.",
        "Faktörler korelasyonlu; faktörler içindeki artıklar ilişkisiz varsayıldı.",
        "Her gösterge yalnızca bir faktöre atanabilir; çapraz yükler bu arayüzde desteklenmez.",
        "Likert türü sıralı göstergeler bu analizde sürekli değişken gibi ele alınır.",
        f"{n} geçerli gözlem ve {p} gösterge analiz edildi.",
    ]
    if len(df) != n:
        notlar.append(f"Eksik veya sonlu olmayan değer içeren {len(df) - n} satır çıkarıldı.")

    return {
        "tur": "cfa",
        "test": "Doğrulayıcı faktör analizi (ML)",
        "n": n,
        "istatistik": (f"χ²({degrees}) = {sayi(chi2)}" if chi2 is not None
                       else f"χ²({degrees}) hesaplanamadı"),
        "p": p_value,
        "anlamli": p_value < alfa if p_value is not None else None,
        "etki": f"CFI = {sayi(fit_values['CFI'], 3)}, "
                f"TLI = {sayi(fit_values['TLI'], 3)}, "
                f"RMSEA = {sayi(fit_values['RMSEA'], 3)}",
        "yorum": yorum,
        "notlar": notlar,
        "tablolar": {
            "Model uyum indeksleri": fit_table,
            "Standartlaştırılmış faktör yükleri": loading_table,
            **({"Faktör korelasyonları": correlation_table}
               if not correlation_table.empty else {}),
        },
        "x": ", ".join(tum_gostergeler),
        "y": ", ".join(temiz_faktorlar),
        "sutunlar": tum_gostergeler,
        "faktorlar": temiz_faktorlar,
        "fit_indices": fit_values,
        "loadings": loading_table,
        "model_syntax": "\n".join(lines),
    }


confirmatory_factor_analysis = dogrulayici_faktor_analizi


def rapor_md(s: dict, alfa: float) -> str:
    """Sonucu indirilebilir Markdown rapora çevirir."""
    if s["tur"] == "cfa":
        baslik = f"# Analiz raporu: Doğrulayıcı faktör analizi ({len(s['sutunlar'])} gösterge)"
        etki_etiketi = "Model uyum özeti"
        etki = s["etki"]
    elif s["tur"] == "faktor":
        baslik = f"# Analiz raporu: Faktör analizi ({len(s['sutunlar'])} değişken)"
        etki_etiketi = "Etki büyüklüğü"
        etki = s["etki"]
    else:
        baslik = f"# Analiz raporu: {s['x']} × {s['y']}"
        etki_etiketi = "Etki büyüklüğü"
        etki = s["etki"]
    anlamlilik = (
        p_yaz(s["p"]) if s["p"] is not None
        else "genel uyum testi hesaplanamadı"
    )
    satirlar = [
        baslik, "",
        f"- **Test:** {s['test']}",
        f"- **Gözlem sayısı:** {s['n']}",
        f"- **Test istatistiği:** {s['istatistik']}",
        f"- **Anlamlılık:** {anlamlilik} (α = {sayi(alfa)})",
        f"- **{etki_etiketi}:** {etki}", "", "## Yorum", "",
    ]
    satirlar += [f"- {c}" for c in s["yorum"]]
    satirlar += ["", "## Yöntem notları", ""] + [f"- {c}" for c in s["notlar"]]
    for ad, t in s["tablolar"].items():
        satirlar += ["", f"## {ad}", "", t.round(3).to_markdown(index=False)]
    return "\n".join(satirlar) + "\n"
