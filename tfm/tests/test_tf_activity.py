"""Pruebas de las actividades de TF y sus controles (#29).

    python -m unittest discover -s tfm/tests -v

Usan una matriz y una red de juguete, así que no necesitan los datos.
"""

import sys
import unittest
from itertools import combinations
from pathlib import Path

import decoupler as dc
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import expression  # noqa: E402
import tf_activity  # noqa: E402

GENES = [f"G{i:02d}" for i in range(30)]


def red_juguete():
    rng = np.random.default_rng(1)
    filas = []
    for tf, n in [("TFA", 8), ("TFB", 6), ("TFC", 5), ("TFD", 3)]:   # TFD no llega a 5 dianas
        for g in rng.choice(GENES, n, replace=False):
            filas.append((tf, g, rng.choice([1.0, -1.0])))
    return pd.DataFrame(filas, columns=["source", "target", "weight"])


def matriz_juguete(n=12, semilla=0):
    rng = np.random.default_rng(semilla)
    x = pd.DataFrame(rng.normal(8, 2, size=(n, len(GENES))), columns=GENES,
                     index=[f"p{i}" for i in range(n)])
    x["G29"] = 5.0   # gen sin variación
    return x


class TestActividadTF(unittest.TestCase):
    def setUp(self):
        self.red, self.x = red_juguete(), matriz_juguete()

    def test_igual_que_decoupler(self):
        """fit_transform = z-score de la propia matriz + dc.mt.ulm."""
        a = tf_activity.ActividadTF(self.red).fit_transform(self.x)
        z = expression.ZScore(sustituir_nan=True).fit_transform(self.x)
        es, _ = dc.mt.ulm(z, self.red, tmin=5, empty=False)
        pd.testing.assert_frame_equal(a, es[a.columns], check_dtype=False)
        self.assertEqual(list(a.columns), ["TFA", "TFB", "TFC"])   # TFD fuera por tmin

    def test_test_con_medias_del_entrenamiento(self):
        entreno, prueba = self.x.iloc[:8], self.x.iloc[8:]
        a = tf_activity.ActividadTF(self.red).fit(entreno).transform(prueba)
        z = expression.ZScore(sustituir_nan=True).fit(entreno).transform(prueba)
        es, _ = dc.mt.ulm(z, self.red, tmin=5, empty=False)
        pd.testing.assert_frame_equal(a, es[a.columns], check_dtype=False)

    def test_funciona_clonado_en_un_pipeline(self):
        """La búsqueda de hiperparámetros clona el pipeline y lo reajusta en cada pliegue."""
        from sklearn.base import clone
        from sklearn.pipeline import Pipeline
        pipe = Pipeline([("r2", tf_activity.ActividadTF(self.red))])
        a = clone(pipe).fit(self.x.iloc[:8]).transform(self.x.iloc[8:])
        b = tf_activity.ActividadTF(self.red).fit(self.x.iloc[:8]).transform(self.x.iloc[8:])
        pd.testing.assert_frame_equal(a, b)

    def test_ausentes_y_genes_constantes_no_rompen(self):
        x = self.x.copy()
        x.iloc[0, 0] = np.nan
        a = tf_activity.ActividadTF(self.red).fit_transform(x)
        self.assertTrue(np.isfinite(a.to_numpy()).all())


class TestRedBarajada(unittest.TestCase):
    def setUp(self):
        self.red = red_juguete()
        self.barajada = tf_activity.barajar_red(self.red, GENES, semilla=1001)

    def test_conserva_tamanos_y_signos(self):
        for tf, sub in self.red.groupby("source"):
            otra = self.barajada[self.barajada.source == tf]
            self.assertEqual(len(sub), len(otra))
            self.assertEqual(sorted(sub.weight), sorted(otra.weight))

    def test_conserva_solapamientos(self):
        def solapes(red):
            dianas = red.groupby("source")["target"].apply(set)
            return {(a, b): len(dianas[a] & dianas[b]) for a, b in combinations(sorted(dianas.index), 2)}
        self.assertEqual(solapes(self.red), solapes(self.barajada))

    def test_cambia_las_dianas_y_es_reproducible(self):
        self.assertFalse((self.red.target.to_numpy() == self.barajada.target.to_numpy()).all())
        otra = tf_activity.barajar_red(self.red, GENES, semilla=1001)
        pd.testing.assert_frame_equal(self.barajada, otra)

    def test_para_si_hay_dianas_fuera_del_universo(self):
        with self.assertRaises(ValueError):
            tf_activity.barajar_red(self.red, GENES[:10], semilla=1)


class TestFiltrarRed(unittest.TestCase):
    def setUp(self):
        self.red = pd.DataFrame({
            "source": ["A", "A", "A", "B", "B"],
            "target": ["G01", "G02", "FUERA", "G01", "G03"],
            "weight": [1.0, -1.0, 1.0, 1.0, 1.0],
            "sign_decision": ["PMID", "default activation", "PMID", "regulon", "PMID"],
        })

    def test_universo_y_signo_pmid(self):
        completa = tf_activity.filtrar_red(self.red, GENES)
        self.assertEqual(list(completa.columns), ["source", "target", "weight"])
        self.assertEqual(len(completa), 4)                      # FUERA no está en el universo
        pmid = tf_activity.filtrar_red(self.red, GENES, solo_pmid=True)
        self.assertEqual(list(zip(pmid.source, pmid.target)), [("A", "G01"), ("B", "G03")])

    def test_para_con_pares_repetidos(self):
        repetida = pd.concat([self.red, self.red.iloc[[0]]])
        with self.assertRaises(ValueError):
            tf_activity.filtrar_red(repetida, GENES)


class TestGenesVariables(unittest.TestCase):
    def test_elige_los_mas_variables_del_entrenamiento(self):
        x = matriz_juguete()
        x["G00"] = np.linspace(0, 100, len(x))
        x["G01"] = np.linspace(0, 50, len(x))
        control = tf_activity.GenesVariables(k=2).fit(x)
        self.assertEqual(control.genes_, ["G00", "G01"])
        z = control.transform(x)
        self.assertEqual(list(z.columns), ["G00", "G01"])
        self.assertAlmostEqual(z["G00"].mean(), 0.0)


class TestReescalar(unittest.TestCase):
    def test_genes_variables_conserva_los_genes_del_entrenamiento(self):
        entreno, externa = matriz_juguete(semilla=0), matriz_juguete(semilla=5) * 3 + 1
        entreno["G00"] = np.linspace(0, 100, len(entreno))
        control = tf_activity.GenesVariables(k=3).fit(entreno)
        z = control.reescalar(externa).transform(externa)
        self.assertEqual(list(z.columns), control.genes_)
        np.testing.assert_allclose(z.mean().to_numpy(), 0, atol=1e-12)
        self.assertEqual(control.genes_, tf_activity.GenesVariables(k=3).fit(entreno).genes_)  # el original no cambia

    def test_actividad_reescalada_igual_que_ajustar_en_la_externa(self):
        red, entreno, externa = red_juguete(), matriz_juguete(semilla=0), matriz_juguete(semilla=5)
        a = tf_activity.ActividadTF(red).fit(entreno).reescalar(externa).transform(externa)
        b = tf_activity.ActividadTF(red).fit_transform(externa)
        pd.testing.assert_frame_equal(a, b)


class TestFueraDeRango(unittest.TestCase):
    def test_fracciones(self):
        ref = pd.DataFrame({"TF": [0.0, 1.0, 2.0]})
        ext = pd.DataFrame({"TF": [-1.0, 0.5, 1.5, 3.0]})
        f = tf_activity.fuera_de_rango(ref, ext).loc["TF"]
        self.assertEqual((f.por_debajo, f.por_encima, f.fuera), (0.25, 0.25, 0.5))


if __name__ == "__main__":
    unittest.main()
