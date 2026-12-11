"""Pruebas de la estandarización por cohorte, del R² de las variables de lote y de la
composición por protocolo (#28).

    python -m unittest discover -s tfm/tests -v

Usan matrices de juguete, así que no necesitan los datos.
"""

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import build_platform_map  # noqa: E402
import expression  # noqa: E402


class TestZScore(unittest.TestCase):
    def setUp(self):
        self.x = pd.DataFrame({"A": [1.0, 2.0, 3.0, 4.0], "B": [5.0, 5.0, 5.0, 5.0],
                               "C": [0.0, np.nan, 2.0, 4.0]}, index=list("pqrs"))

    def test_media_cero_y_de_uno(self):
        z = expression.ZScore().fit_transform(self.x)
        self.assertAlmostEqual(z["A"].mean(), 0.0)
        self.assertAlmostEqual(z["A"].std(ddof=1), 1.0)
        self.assertEqual(list(z.index), list("pqrs"))

    def test_gen_sin_variacion_queda_en_cero(self):
        zs = expression.ZScore().fit(self.x)
        self.assertEqual(zs.constantes_.tolist(), [False, True, False])
        self.assertTrue((zs.transform(self.x)["B"] == 0).all())

    def test_ausentes_se_conservan_o_pasan_a_cero(self):
        self.assertTrue(np.isnan(expression.ZScore().fit_transform(self.x).loc["q", "C"]))
        self.assertEqual(expression.ZScore(sustituir_nan=True).fit_transform(self.x).loc["q", "C"], 0.0)

    def test_test_con_medias_del_entrenamiento(self):
        """El pliegue de test se estandariza con la media y la DE del entrenamiento."""
        zs = expression.ZScore().fit(self.x.iloc[:3])
        z = zs.transform(self.x.iloc[3:])
        self.assertAlmostEqual(z.loc["s", "A"], (4.0 - 2.0) / np.std([1.0, 2.0, 3.0], ddof=1))

    def test_para_si_los_genes_no_coinciden(self):
        zs = expression.ZScore().fit(self.x)
        with self.assertRaises(ValueError):
            zs.transform(self.x[["C", "B", "A"]])


class TestR2Lotes(unittest.TestCase):
    def test_factor_que_explica_la_componente(self):
        grupos = np.array(["a"] * 50 + ["b"] * 50)
        rng = np.random.default_rng(0)
        pcs = np.column_stack([np.where(grupos == "a", -1.0, 1.0), rng.normal(size=100)])
        r2, n, k = build_platform_map.r2_por_componente(pcs, grupos)
        self.assertEqual((n, k), (100, 2))
        self.assertAlmostEqual(r2[0, 0], 1.0)
        self.assertLess(r2[1, 0], 0.1)

    def test_ignora_pacientes_sin_lote(self):
        grupos = np.array(["a", "a", "b", "b", None], dtype=object)
        pcs = np.array([[0.0], [0.0], [1.0], [1.0], [50.0]])
        r2, n, k = build_platform_map.r2_por_componente(pcs, grupos)
        self.assertEqual((n, k), (4, 2))
        self.assertAlmostEqual(r2[0, 0], 1.0)


class TestComposicionProtocolo(unittest.TestCase):
    def test_cuenta_por_protocolo(self):
        clinica = pd.DataFrame({
            "edad": [40, 50, 60, 70, 80],
            "pam50": ["LumA", "LumA", "Basal", "LumA", "Her2"],
            "er": ["Positivo", "Positivo", "Negativo", None, "Positivo"],
            "her2": ["Negativo"] * 4 + ["Positivo"],
            "ganglios": ["N0", "N+", "N0", "N0", "N+"],
            "t_cat": ["T1", "T2", "T1", "T1", "T3"],
            "grado": [1.0, 2.0, 3.0, None, 2.0],
        })
        protocolo = np.array(["dUTP", "dUTP", "dUTP", "TruSeq", "TruSeq"])
        t = build_platform_map.composicion_protocolo(clinica, protocolo)
        self.assertEqual(list(t.columns[:2]), ["cohorte", "protocolo"])
        pacientes = t[t["variable"] == "pacientes"].set_index("protocolo")["n"]
        self.assertEqual(pacientes.to_dict(), {"dUTP": 3, "TruSeq": 2})
        er = t[(t["protocolo"] == "TruSeq") & (t["variable"] == "er")].set_index("nivel")
        self.assertEqual(er.loc["No consta", "n"], 1)
        self.assertEqual(er.loc["No consta", "pct"], 50.0)
        edad = t[(t["protocolo"] == "dUTP") & (t["variable"] == "edad")]
        self.assertEqual(edad["valor"].item(), "50 (45-55)")


if __name__ == "__main__":
    unittest.main()
