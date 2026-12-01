"""Veri Analiz Asistanı — Streamlit arayüzü.

Çalıştırmak için:  streamlit run app.py
"""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import analiz as A
import rapor as R

st.set_page_config(page_title="Veri Analiz Asistanı", page_icon="📊", layout="wide")
st.title("📊 Veri Analiz Asistanı")
st.caption("Verinizi yükleyin. Uygun istatistiksel testi seçip sonucu sade Türkçeyle yorumlayalım.")


@st.cache_data
def yukle(ad: str, icerik: bytes) -> pd.DataFrame:
    return A.dosya_oku(ad, icerik)


if "rapor_analizleri" not in st.session_state:
    st.session_state["rapor_analizleri"] = []


# ------------------------------------------------------------------ kenar çubuğu
with st.sidebar:
    st.header("Veri")
    dosya = st.file_uploader("CSV veya Excel (.xlsx) dosyası", type=["csv", "xlsx"])
    st.header("Ayarlar")
    alfa = st.select_slider("Anlamlılık düzeyi (α)", options=[0.01, 0.05, 0.10], value=0.05)
    st.divider()
    st.caption("Türkçe Excel'den kaydedilen ';' ayırıcılı ve ondalık virgüllü "
               "CSV dosyaları otomatik tanınır.")

if dosya is not None:
    try:
        df = yukle(dosya.name, dosya.getvalue())
    except Exception as e:  # noqa: BLE001
        st.error(f"Dosya okunamadı: {e}")
        st.stop()
    kaynak = dosya.name
else:
    df = A.ornek_veri()
    kaynak = "örnek veri"
    st.info("Şu an **örnek veri** gösteriliyor (üç öğretim yönteminin sınav puanına etkisi). "
            "Kendi verinizi soldaki panelden yükleyebilirsiniz.")

with st.sidebar:
    st.header("Word raporu")
    rapor_baslik = st.text_input("Rapor başlığı", value="Veri Analiz Raporu")
    rapor_yazar = st.text_input("Yazar adı", value="")
    st.subheader("Rapordaki analizler")
    for i, item in enumerate(st.session_state["rapor_analizleri"]):
        sol, sag = st.columns([5, 1])
        sol.caption(item["baslik"])
        if sag.button("✖", key=f"rapor_sil_{i}", help="Analizi rapordan sil"):
            st.session_state["rapor_analizleri"].pop(i)
            st.rerun()
    if st.button("Raporu temizle", disabled=not st.session_state["rapor_analizleri"]):
        st.session_state["rapor_analizleri"].clear()
        st.rerun()
    kaynaklar = list(dict.fromkeys(
        (item.get("kaynak", kaynak), item.get("gozlem", len(df)))
        for item in st.session_state["rapor_analizleri"]
    ))
    rapor_kaynagi = ", ".join(ad for ad, _ in kaynaklar) if kaynaklar else kaynak
    rapor_gozlem = (kaynaklar[0][1] if len(kaynaklar) == 1 else
                    "; ".join(f"{ad}: {n}" for ad, n in kaynaklar) if kaynaklar else len(df))
    rapor_icerik = (R.word_raporu(st.session_state["rapor_analizleri"], rapor_baslik,
                                  rapor_yazar, rapor_kaynagi, rapor_gozlem)
                    if st.session_state["rapor_analizleri"] else b"")
    st.download_button(
        "📄 Word raporu indir",
        data=rapor_icerik,
        file_name="analiz_raporu.docx",
        mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        disabled=not st.session_state["rapor_analizleri"],
    )

turler = {c: A.degisken_turu(df[c]) for c in df.columns}

sekme_veri, sekme_betimsel, sekme_analiz, sekme_on_son, sekme_regresyon, sekme_faktor, sekme_cfa = st.tabs(
    ["🗂️ Veri", "📈 Betimsel istatistikler", "🔍 İki değişkenli analiz",
     "📝 Ön test – son test", "📐 Çoklu regresyon", "🧩 Faktör analizi",
     "✅ Doğrulayıcı faktör analizi"]
)

# ------------------------------------------------------------------ veri
with sekme_veri:
    c1, c2, c3 = st.columns(3)
    c1.metric("Gözlem (satır)", f"{len(df):,}".replace(",", "."))
    c2.metric("Değişken (sütun)", df.shape[1])
    c3.metric("Eksik hücre", int(df.isna().sum().sum()))
    st.subheader(f"Veri önizleme: {kaynak}")
    st.dataframe(df, width="stretch", height=320)
    st.subheader("Değişken türleri")
    st.dataframe(
        pd.DataFrame({
            "Değişken": df.columns,
            "Algılanan tür": [turler[c] for c in df.columns],
            "Farklı değer": [df[c].nunique() for c in df.columns],
            "Eksik": [int(df[c].isna().sum()) for c in df.columns],
        }),
        width="stretch", hide_index=True,
    )
    st.caption("En fazla 6 farklı değeri olan sayısal sütunlar (ör. 0/1, 1–5 Likert) "
               "kategorik kabul edilir.")

# ------------------------------------------------------------------ betimsel
with sekme_betimsel:
    sayisallar = [c for c, t in turler.items() if t == "sayısal"]
    kategorikler = [c for c, t in turler.items() if t == "kategorik"]

    if sayisallar:
        st.subheader("Sayısal değişkenler")
        st.dataframe(A.betimsel(df).round(2), width="stretch", hide_index=True)
        secili = st.selectbox("Dağılımını görmek istediğiniz değişken", sayisallar)
        fig = px.histogram(df, x=secili, nbins=25, marginal="box")
        fig.update_layout(bargap=0.05, yaxis_title="Frekans")
        st.plotly_chart(fig, width="stretch")

    if kategorikler:
        st.subheader("Kategorik değişkenler")
        secili_k = st.selectbox("Frekans tablosu", kategorikler)
        fr = A.frekans(df, secili_k)
        k1, k2 = st.columns([1, 2])
        k1.dataframe(fr, width="stretch", hide_index=True)
        k2.plotly_chart(px.bar(fr, x="Kategori", y="Frekans", text="Yüzde"),
                        width="stretch")

# ------------------------------------------------------------------ ön test – son test
with sekme_on_son:
    st.write("Aynı kişilerin ön ve son ölçümlerini içeren iki sayısal sütun seçin. "
             "Her satır bir ölçüm çiftini temsil etmelidir.")
    sayisal_sutunlar = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])
                        and not pd.api.types.is_bool_dtype(df[c])]
    if len(sayisal_sutunlar) < 2:
        st.warning("Bu analiz için en az iki sayısal sütun gerekli.")
    else:
        varsayilan_son = "son_test_puani" if "son_test_puani" in sayisal_sutunlar else None
        varsayilan_on = ("on_test_puani" if "on_test_puani" in sayisal_sutunlar
                         else next(c for c in sayisal_sutunlar if c != varsayilan_son))
        if varsayilan_son is None:
            varsayilan_son = next(c for c in sayisal_sutunlar if c != varsayilan_on)
        s1, s2 = st.columns(2)
        on = s1.selectbox("Ön test sütunu", sayisal_sutunlar,
                          index=sayisal_sutunlar.index(varsayilan_on))
        son = s2.selectbox("Son test sütunu", sayisal_sutunlar,
                           index=sayisal_sutunlar.index(varsayilan_son))
        try:
            esli_sonuc = A.on_test_son_test(df, on, son, alfa)
        except ValueError as e:
            st.warning(str(e))
        else:
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Kullanılan test", esli_sonuc["test"])
            m2.metric("Test istatistiği", esli_sonuc["istatistik"])
            m3.metric("Anlamlılık", A.p_yaz(esli_sonuc["p"]))
            m4.metric("Ölçüm çifti", esli_sonuc["n"])
            kutu = st.success if esli_sonuc["anlamli"] else st.warning
            kutu("**Sonuç:** " + " ".join(esli_sonuc["yorum"]))
            st.write(f"**Etki büyüklüğü:** {esli_sonuc['etki']}")
            for ad, tablo in esli_sonuc["tablolar"].items():
                st.subheader(ad)
                st.dataframe(tablo.round(3), width="stretch", hide_index=True)
            with st.expander("Neden bu test seçildi?"):
                for not_ in esli_sonuc["notlar"]:
                    st.write("• " + not_)
            st.download_button(
                "📄 Ön test – son test raporunu indir (Markdown)",
                data=A.rapor_md(esli_sonuc, alfa),
                file_name=f"rapor_{on}_{son}.md",
                mime="text/markdown",
            )
            if st.button("➕ Rapora ekle", key="rapora_ekle_eslestirilmis"):
                st.session_state["rapor_analizleri"].append({
                    "baslik": f"Ön test – son test: {on} ve {son}",
                    "sonuc": esli_sonuc,
                    "veri": df[[on, son]].copy(),
                    "kaynak": kaynak,
                    "gozlem": len(df),
                })
                st.rerun()

# ------------------------------------------------------------------ çoklu regresyon
with sekme_regresyon:
    st.write("Sayısal bir bağımlı değişken ve bir veya daha fazla bağımsız değişken seçin. "
             "En fazla 6 farklı değeri olan sayısal bağımsız değişkenler kategorik kabul edilir.")
    sayisal_sutunlar = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])
                        and not pd.api.types.is_bool_dtype(df[c])]
    if not sayisal_sutunlar:
        st.warning("Regresyon için sayısal bir bağımlı değişken gerekli.")
    else:
        varsayilan_y = "sinav_puani" if "sinav_puani" in sayisal_sutunlar else sayisal_sutunlar[0]
        bagimli = st.selectbox("Bağımlı değişken", sayisal_sutunlar,
                               index=sayisal_sutunlar.index(varsayilan_y))
        secenekler = [c for c in df.columns if c != bagimli]
        varsayilan_x = [c for c in ("haftalik_calisma_saati", "yontem", "cinsiyet")
                        if c in secenekler]
        bagimsizlar = st.multiselect("Bağımsız değişkenler", secenekler, default=varsayilan_x)
        try:
            regresyon = A.coklu_regresyon(df, bagimli, bagimsizlar, alfa)
        except ValueError as e:
            st.warning(str(e))
        else:
            ozet = regresyon["tablolar"]["Model özeti"].iloc[0]
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("R²", A.sayi(ozet["R²"], 3))
            m2.metric("Düzeltilmiş R²", A.sayi(ozet["Düzeltilmiş R²"], 3))
            m3.metric("F testi", f"F = {A.sayi(ozet['F'])}, {A.p_yaz(ozet['F p'])}")
            m4.metric("Regresyon gözlem sayısı", regresyon["n"])
            kutu = st.success if regresyon["anlamli"] else st.warning
            kutu("**Sonuç:** " + " ".join(regresyon["yorum"]))
            for ad, tablo in regresyon["tablolar"].items():
                st.subheader(ad)
                st.dataframe(tablo.round(3), width="stretch", hide_index=True)
            st.subheader("Varsayım kontrolleri ve yöntem notları")
            for not_ in regresyon["notlar"]:
                if not_.startswith(("Uyarı:", "Ciddi uyarı:")):
                    st.warning(not_)
                else:
                    st.write("• " + not_)
            grafik_veri = pd.DataFrame({"Tahmin edilen değer": regresyon["tahmin"],
                                       "Artık": regresyon["artik"]})
            st.subheader("Artıklar ve tahmin edilen değerler")
            fig = px.scatter(grafik_veri, x="Tahmin edilen değer", y="Artık", opacity=0.7)
            fig.add_hline(y=0)
            st.plotly_chart(fig, width="stretch")
            st.subheader("Artıkların histogramı")
            st.plotly_chart(px.histogram(grafik_veri, x="Artık", nbins=25),
                            width="stretch")
            st.download_button(
                "📄 Çoklu regresyon raporunu indir (Markdown)",
                data=A.rapor_md(regresyon, alfa),
                file_name=f"rapor_regresyon_{bagimli}.md",
                mime="text/markdown",
            )
            if st.button("➕ Rapora ekle", key="rapora_ekle_regresyon"):
                st.session_state["rapor_analizleri"].append({
                    "baslik": f"Çoklu regresyon: {bagimli}",
                    "sonuc": regresyon,
                    "veri": df[[bagimli] + bagimsizlar].copy(),
                    "kaynak": kaynak,
                    "gozlem": len(df),
                })
                st.rerun()

# ------------------------------------------------------------------ faktör analizi
with sekme_faktor:
    st.write("Birden fazla sayısal değişkendeki ortak yapıyı keşfedin. "
             "KMO ve Bartlett sonuçları faktör analizinin uygunluğunu kontrol eder.")
    sayisal_sutunlar = [
        c for c in df.columns
        if pd.api.types.is_numeric_dtype(df[c])
        and not pd.api.types.is_bool_dtype(df[c])
        and turler[c] == "sayısal"
    ]
    if len(sayisal_sutunlar) < 2:
        st.warning("Faktör analizi için en az iki sayısal değişken gerekli.")
    else:
        varsayilan_faktor = [
            c for c in ("memnuniyet_1_5", "haftalik_calisma_saati",
                        "sinav_puani", "on_test_puani", "son_test_puani")
            if c in sayisal_sutunlar
        ]
        if len(varsayilan_faktor) < 2:
            varsayilan_faktor = sayisal_sutunlar[:min(4, len(sayisal_sutunlar))]
        faktor_degiskeleri = st.multiselect(
            "Faktör analizindeki değişkenler",
            sayisal_sutunlar,
            default=varsayilan_faktor,
        )
        try:
            on_tahmin = A.faktor_analizi(df, faktor_degiskeleri)
            faktör_sayisi_max = max(1, len(faktor_degiskeleri) - 1)
        except ValueError as e:
            st.warning(str(e))
        else:
            varsayilan_sayi = on_tahmin["faktor_sayisi"]
            faktör_sayisi = st.number_input(
                "Faktör sayısı",
                min_value=1,
                max_value=faktör_sayisi_max,
                value=min(varsayilan_sayi, faktör_sayisi_max),
                step=1,
            )
            try:
                faktor = A.faktor_analizi(
                    df, faktor_degiskeleri, faktor_sayisi=int(faktör_sayisi), alfa=alfa
                )
            except ValueError as e:
                st.warning(str(e))
            else:
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("KMO", A.sayi(faktor["kmo"], 3))
                m2.metric("Bartlett χ²", A.sayi(faktor["bartlett_chi2"], 2))
                m3.metric("Bartlett anlamlılığı", A.p_yaz(faktor["bartlett_p"]))
                m4.metric("Faktör sayısı", faktor["faktor_sayisi"])
                kutu = st.success if faktor["kmo"] >= 0.6 and faktor["bartlett_p"] < alfa else st.warning
                kutu("**Sonuç:** " + " ".join(faktor["yorum"]))

                for ad, tablo in faktor["tablolar"].items():
                    st.subheader(ad)
                    st.dataframe(tablo.round(3), width="stretch", hide_index=True)

                st.subheader("Scree grafiği")
                scree = faktor["tablolar"]["Özdeğerler"]
                fig = px.scatter(scree, x="Faktör", y="Özdeğer")
                fig.add_trace(go.Scatter(
                    x=scree["Faktör"], y=scree["Özdeğer"],
                    mode="lines", name="Özdeğerler",
                ))
                fig.add_hline(y=1.0, line_dash="dash", annotation_text="Kaiser (1)")
                st.plotly_chart(fig, width="stretch")

                yukler = faktor["tablolar"]["Faktör yükleri"].set_index("Değişken")
                faktor_adlari = [c for c in yukler.columns]
                if faktor_adlari:
                    st.subheader("Faktör yükleri ısı haritası")
                    st.plotly_chart(
                        px.imshow(yukler[faktor_adlari], text_auto=".2f", aspect="auto",
                                  color_continuous_scale="RdBu_r",
                                  labels={"x": "Faktör", "y": "Değişken"}),
                        width="stretch",
                    )
                st.subheader("Yöntem notları")
                for not_ in faktor["notlar"]:
                    if not_.startswith("Uyarı:"):
                        st.warning(not_)
                    else:
                        st.write("• " + not_)
                st.download_button(
                    "📄 Faktör analizi raporunu indir (Markdown)",
                    data=A.rapor_md(faktor, alfa),
                    file_name="rapor_faktor_analizi.md",
                    mime="text/markdown",
                )
                if st.button("➕ Rapora ekle", key="rapora_ekle_faktor"):
                    st.session_state["rapor_analizleri"].append({
                        "baslik": "Keşfedici faktör analizi",
                        "sonuc": faktor,
                        "veri": df[faktor["sutunlar"]].copy(),
                        "kaynak": kaynak,
                        "gozlem": len(df),
                    })
                    st.rerun()

# -------------------------------------------------- doğrulayıcı faktör analizi
with sekme_cfa:
    st.write(
        "Önceden tanımladığınız faktör-gösterge yapısını test edin. "
        "Her faktör için en az üç sayısal gösterge seçin."
    )
    sayisal_sutunlar = [
        c for c in df.columns
        if pd.api.types.is_numeric_dtype(df[c])
        and not pd.api.types.is_bool_dtype(df[c])
        and turler[c] == "sayısal"
    ]
    if len(sayisal_sutunlar) < 3:
        st.warning("Doğrulayıcı faktör analizi için en az üç sayısal değişken gerekli.")
    else:
        faktor_sayisi_max = max(1, len(sayisal_sutunlar) // 3)
        cfa_faktor_sayisi = st.number_input(
            "Faktör sayısı",
            min_value=1,
            max_value=faktor_sayisi_max,
            value=1,
            step=1,
            key="cfa_faktor_sayisi",
        )
        faktorlar = {}
        for i in range(int(cfa_faktor_sayisi)):
            ad_col, gosterge_col = st.columns([1, 3])
            faktor_adi = ad_col.text_input(
                f"Faktör {i + 1} adı",
                value=f"F{i + 1}",
                key=f"cfa_faktor_adi_{i}",
            )
            baslangic = sayisal_sutunlar[i * 3:(i + 1) * 3]
            gostergeler = gosterge_col.multiselect(
                f"{faktor_adi or f'Faktör {i + 1}'} göstergeleri",
                sayisal_sutunlar,
                default=baslangic,
                key=f"cfa_gostergeler_{i}",
            )
            faktorlar[faktor_adi] = gostergeler

        try:
            cfa = A.dogrulayici_faktor_analizi(df, faktorlar, alfa=alfa)
        except ValueError as e:
            st.warning(str(e))
        else:
            uyum = cfa["fit_indices"]
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("χ²", A.sayi(uyum["χ²"], 2))
            m2.metric("CFI", A.sayi(uyum["CFI"], 3))
            m3.metric("TLI", A.sayi(uyum["TLI"], 3))
            m4.metric("RMSEA", A.sayi(uyum["RMSEA"], 3))
            if uyum["sd"] == 0:
                st.warning("Model tam tanımlı olduğu için genel uyum indeksleri "
                           "hesaplanamaz; standartlaştırılmış yükleri inceleyin.")
            else:
                st.info("Uyum indekslerini birlikte yorumlayın; χ² testi örneklem "
                        "büyüklüğüne duyarlıdır.")
            for ad, tablo in cfa["tablolar"].items():
                st.subheader(ad)
                st.dataframe(tablo.round(3), width="stretch", hide_index=True)

            yukler = cfa["tablolar"]["Standartlaştırılmış faktör yükleri"]
            st.subheader("Standartlaştırılmış faktör yükleri")
            st.plotly_chart(
                px.bar(
                    yukler, x="Standartlaştırılmış yük", y="Gösterge",
                    color="Faktör", orientation="h", barmode="group",
                ),
                width="stretch",
            )
            st.subheader("Yöntem notları")
            for not_ in cfa["notlar"]:
                st.write("• " + not_)
            st.download_button(
                "📄 Doğrulayıcı faktör analizi raporunu indir (Markdown)",
                data=A.rapor_md(cfa, alfa),
                file_name="rapor_dogrulayici_faktor_analizi.md",
                mime="text/markdown",
            )
            if st.button("➕ Rapora ekle", key="rapora_ekle_cfa"):
                st.session_state["rapor_analizleri"].append({
                    "baslik": "Doğrulayıcı faktör analizi",
                    "sonuc": cfa,
                    "veri": df[cfa["sutunlar"]].copy(),
                    "kaynak": kaynak,
                    "gozlem": len(df),
                })
                st.rerun()

# ------------------------------------------------------------------ analiz
with sekme_analiz:
    st.write("İki değişken seçin; uygulama türlerine bakarak uygun testi kendisi seçer.")
    sutunlar = list(df.columns)
    v1 = sutunlar.index("yontem") if "yontem" in sutunlar else 0
    v2 = sutunlar.index("sinav_puani") if "sinav_puani" in sutunlar else min(1, len(sutunlar) - 1)
    s1, s2 = st.columns(2)
    x = s1.selectbox("1. değişken", sutunlar, index=v1, format_func=lambda c: f"{c} ({turler[c]})")
    y = s2.selectbox("2. değişken", sutunlar, index=v2, format_func=lambda c: f"{c} ({turler[c]})")

    try:
        sonuc = A.analiz(df, x, y, alfa)
    except ValueError as e:
        st.warning(str(e))
        st.stop()

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Kullanılan test", sonuc["test"])
    m2.metric("Test istatistiği", sonuc["istatistik"])
    m3.metric("Anlamlılık", A.p_yaz(sonuc["p"]))
    m4.metric("Gözlem", sonuc["n"])

    kutu = st.success if sonuc["anlamli"] else st.warning
    kutu("**Sonuç:** " + " ".join(sonuc["yorum"]))
    st.write(f"**Etki büyüklüğü:** {sonuc['etki']}")

    # grafik
    gx, gy = sonuc["x"], sonuc["y"]
    if sonuc["tur"] == "korelasyon":
        d = df[[gx, gy]].apply(pd.to_numeric, errors="coerce").dropna()
        fig = px.scatter(d, x=gx, y=gy, opacity=0.7)
        egim, kesisim = np.polyfit(d[gx], d[gy], 1)
        xs = np.linspace(d[gx].min(), d[gx].max(), 50)
        fig.add_trace(go.Scatter(x=xs, y=egim * xs + kesisim, mode="lines",
                                 name="Doğrusal eğilim"))
    elif sonuc["tur"] == "grup":
        d = df[[gx, gy]].dropna().astype({gx: str})
        fig = px.box(d, x=gx, y=gy, points="all", color=gx)
        fig.update_layout(showlegend=False)
    else:
        d = df[[gx, gy]].dropna().astype(str)
        fig = px.histogram(d, x=gx, color=gy, barmode="group")
        fig.update_layout(yaxis_title="Frekans")
    st.plotly_chart(fig, width="stretch")

    for ad, tablo in sonuc["tablolar"].items():
        st.subheader(ad)
        st.dataframe(tablo.round(3), width="stretch", hide_index=True)

    with st.expander("Neden bu test seçildi?"):
        for n in sonuc["notlar"]:
            st.write("• " + n)

    st.download_button(
        "📄 Raporu indir (Markdown)",
        data=A.rapor_md(sonuc, alfa),
        file_name=f"rapor_{gx}_{gy}.md",
        mime="text/markdown",
    )
    if st.button("➕ Rapora ekle", key="rapora_ekle_iki_degisken"):
        st.session_state["rapor_analizleri"].append({
            "baslik": f"İki değişkenli analiz: {gx} ve {gy}",
            "sonuc": sonuc,
            "veri": df[[gx, gy]].copy(),
            "kaynak": kaynak,
            "gozlem": len(df),
        })
        st.rerun()
