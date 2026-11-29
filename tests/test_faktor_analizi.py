import unittest

import numpy as np
import pandas as pd

import analiz as A


class FaktorAnaliziTest(unittest.TestCase):
    def test_birinci_faktor_yapisi_ve_rapor(self):
        rng = np.random.default_rng(24)
        ortak = rng.normal(size=180)
        ikinci = rng.normal(size=180)
        df = pd.DataFrame({
            "a": ortak + rng.normal(scale=0.15, size=180),
            "b": ortak + rng.normal(scale=0.15, size=180),
            "c": ikinci + rng.normal(scale=0.15, size=180),
            "d": ikinci + rng.normal(scale=0.15, size=180),
        })
        df.loc[0, "a"] = np.nan
        sonuc = A.faktor_analizi(df, ["a", "b", "c", "d"], faktor_sayisi=2)

        self.assertEqual(sonuc["n"], 179)
        self.assertEqual(sonuc["faktor_sayisi"], 2)
        self.assertEqual(len(sonuc["eigenvalues"]), 4)
        self.assertEqual(sonuc["loadings"].shape, (4, 2))
        self.assertTrue(0 <= sonuc["kmo"] <= 1)
        self.assertTrue(0 <= sonuc["bartlett_p"] <= 1)
        self.assertEqual(sonuc["tablolar"]["Faktör yükleri"].shape[0], 4)
        rapor = A.rapor_md(sonuc, 0.05)
        self.assertIn("Faktör yükleri", rapor)
        self.assertIn("KMO", rapor)

    def test_gecersiz_veri(self):
        df = pd.DataFrame({"a": [1, 2, 3, 4, 5], "b": ["x"] * 5})
        with self.assertRaisesRegex(ValueError, "sayısal"):
            A.faktor_analizi(df, ["a", "b"])
        with self.assertRaisesRegex(ValueError, "en az"):
            A.faktor_analizi(df, ["a"])
        sabit = pd.DataFrame({"a": [1] * 20, "b": np.arange(20)})
        with self.assertRaisesRegex(ValueError, "Sabit"):
            A.faktor_analizi(sabit, ["a", "b"])


if __name__ == "__main__":
    unittest.main()
