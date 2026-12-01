import unittest
from io import BytesIO

import numpy as np
import pandas as pd
from docx import Document

import analiz as A
import rapor as R


class DogrulayiciFaktorAnaliziTest(unittest.TestCase):
    @staticmethod
    def veri_uret():
        rng = np.random.default_rng(42)
        latent = rng.multivariate_normal(
            [0, 0], [[1, 0.35], [0.35, 1]], size=500
        )
        return pd.DataFrame({
            "madde 1": latent[:, 0] + rng.normal(scale=0.4, size=500),
            "madde 2": latent[:, 0] + rng.normal(scale=0.4, size=500),
            "madde 3": latent[:, 0] + rng.normal(scale=0.4, size=500),
            "madde 4": latent[:, 1] + rng.normal(scale=0.4, size=500),
            "madde 5": latent[:, 1] + rng.normal(scale=0.4, size=500),
            "madde 6": latent[:, 1] + rng.normal(scale=0.4, size=500),
        })

    def test_iki_faktor_modelini_tahmin_eder_ve_raporlar(self):
        df = self.veri_uret()
        df.loc[0, "madde 1"] = np.nan
        sonuc = A.dogrulayici_faktor_analizi(df, {
            "Öz yeterlik": ["madde 1", "madde 2", "madde 3"],
            "Kaygı": ["madde 4", "madde 5", "madde 6"],
        })

        self.assertEqual(sonuc["n"], 499)
        self.assertEqual(sonuc["tur"], "cfa")
        self.assertEqual(len(sonuc["loadings"]), 6)
        self.assertEqual(len(sonuc["tablolar"]["Faktör korelasyonları"]), 1)
        self.assertTrue(np.isfinite(sonuc["fit_indices"]["CFI"]))
        self.assertIn("Standartlaştırılmış faktör yükleri",
                      A.rapor_md(sonuc, 0.05))
        belge = Document(BytesIO(R.word_raporu(
            [{"sonuc": sonuc, "veri": df[sonuc["sutunlar"]],
              "baslik": "Ölçüm modeli"}],
            "CFA Raporu", "Test", "veri.csv", sonuc["n"],
        )))
        self.assertTrue(any("APA istatistiği:" in p.text and "CFI" in p.text
                            for p in belge.paragraphs))
        self.assertEqual(len(belge.inline_shapes), 1)

    def test_gecersiz_model_tanimlarini_reddeder(self):
        df = self.veri_uret()
        with self.assertRaisesRegex(ValueError, "en az üç"):
            A.dogrulayici_faktor_analizi(df, {"F1": ["madde 1", "madde 2"]})
        with self.assertRaisesRegex(ValueError, "birden fazla faktöre"):
            A.dogrulayici_faktor_analizi(df, {
                "F1": ["madde 1", "madde 2", "madde 3"],
                "F2": ["madde 3", "madde 4", "madde 5"],
            })

    def test_tam_tanimli_modelde_global_uyum_indekslerini_hesaplamaz(self):
        df = self.veri_uret()
        sonuc = A.dogrulayici_faktor_analizi(
            df, {"F1": ["madde 1", "madde 2", "madde 3"]}
        )

        self.assertIsNone(sonuc["p"])
        self.assertIsNone(sonuc["fit_indices"]["CFI"])
        self.assertIn("tam tanımlı", " ".join(sonuc["yorum"]))
        self.assertIn("hesaplanamadı", A.rapor_md(sonuc, 0.05))


if __name__ == "__main__":
    unittest.main()
