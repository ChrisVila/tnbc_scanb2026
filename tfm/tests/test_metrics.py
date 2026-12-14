"""Pruebas de las métricas de supervivencia y del bootstrap pareado (#30).

    python -m unittest discover -s tfm/tests -v

Comparan con valores conocidos: el C de Harrell del tutorial de scikit-survival del
#27 (datos de veteranos que trae la librería), cálculos a mano sobre datos de juguete
y casos en los que el C de Uno y el Brier tienen valor exacto.
"""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import metrics  # noqa: E402


def harrell_a_mano(tiempo, evento, riesgo):
    """Parejas comparables (i muere antes que j) y concordantes; empates de riesgo cuentan 0,5."""
    concordantes, comparables = 0.0, 0
    for i in range(len(tiempo)):
        if not evento[i]:
            continue
        for j in range(len(tiempo)):
            if tiempo[j] > tiempo[i]:
                comparables += 1
                concordantes += 1.0 if riesgo[i] > riesgo[j] else 0.5 if riesgo[i] == riesgo[j] else 0.0
    return concordantes / comparables


class TestTutorial27(unittest.TestCase):
    def test_c_harrell_del_tutorial(self):
        from sksurv.datasets import load_veterans_lung_cancer
        from sksurv.linear_model import CoxPHSurvivalAnalysis
        from sksurv.preprocessing import OneHotEncoder

        x, y = load_veterans_lung_cancer()
        x = OneHotEncoder().fit_transform(x)
        riesgo = CoxPHSurvivalAnalysis().fit(x, y).predict(x)
        r = metrics.respuesta(y["Status"], y["Survival_in_days"])
        self.assertAlmostEqual(metrics.c_harrell(r, riesgo), 0.736, places=3)   # salida del notebook del #27


class TestMetricas(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        n = 60
        self.tiempo = rng.exponential(5, n) + 0.01   # sin empates de tiempo
        self.evento = rng.random(n) < 0.7
        self.riesgo = -self.tiempo + rng.normal(0, 2, n)

    def test_harrell_igual_que_a_mano(self):
        y = metrics.respuesta(self.evento, self.tiempo)
        self.assertAlmostEqual(metrics.c_harrell(y, self.riesgo),
                               harrell_a_mano(self.tiempo, self.evento, self.riesgo), places=10)

    def test_uno_sin_censura_es_harrell(self):
        # sin censura los pesos de censura valen 1 y, con tau después del último evento, coinciden
        evento = np.ones_like(self.evento)
        y = metrics.respuesta(evento, self.tiempo)
        tau = self.tiempo.max() + 1
        self.assertAlmostEqual(metrics.c_uno(y, self.riesgo, tau), metrics.c_harrell(y, self.riesgo), places=10)

    def test_ordenacion_perfecta(self):
        y = metrics.respuesta(self.evento, self.tiempo)
        perfecto = -self.tiempo
        self.assertAlmostEqual(metrics.c_harrell(y, perfecto), 1.0)
        self.assertAlmostEqual(metrics.c_uno(y, perfecto, 10.0), 1.0)
        self.assertAlmostEqual(metrics.auc_tiempo(y, perfecto, 5.0), 1.0)
        self.assertAlmostEqual(metrics.c_harrell(y, self.tiempo), 0.0)

    def test_uno_usa_la_censura_del_conjunto_evaluado(self):
        from sksurv.metrics import concordance_index_ipcw
        y = metrics.respuesta(self.evento, self.tiempo)
        esperado = concordance_index_ipcw(y, y, self.riesgo, tau=8.0)[0]
        self.assertAlmostEqual(metrics.c_uno(y, self.riesgo, 8.0), esperado, places=12)

    def test_brier_constante(self):
        # sin censura y con S(t) = 0,5 para todas, el Brier vale 0,25 en cada t, y su integral normalizada también
        y = metrics.respuesta(np.ones(len(self.tiempo), bool), self.tiempo)
        ibs = metrics.brier_integrado(y, lambda t: np.full((len(self.tiempo), len(t)), 0.5), hasta=5.0)
        self.assertAlmostEqual(ibs, 0.25, places=10)

    def test_brier_a_mano_sin_censura(self):
        y = metrics.respuesta(np.ones(len(self.tiempo), bool), self.tiempo)
        tiempos = metrics.rejilla_brier(y, 5.0)
        superv = np.exp(-np.outer(1 / 5 * np.ones(len(self.tiempo)), tiempos))
        brier = [np.mean(((self.tiempo > t).astype(float) - superv[:, j]) ** 2) for j, t in enumerate(tiempos)]
        esperado = np.trapezoid(brier, tiempos) / (tiempos[-1] - tiempos[0])
        self.assertAlmostEqual(metrics.brier_integrado(y, lambda t: superv, hasta=5.0), esperado, places=10)

    def test_rejilla_mensual_igual_en_todos_los_conjuntos(self):
        y = metrics.respuesta(self.evento, self.tiempo)
        t = metrics.rejilla_brier(y, 8.0)
        np.testing.assert_allclose(t, np.arange(1, 97) / 12)
        tardio = metrics.respuesta(self.evento, self.tiempo + 0.4)      # nadie antes de 0,4 años
        np.testing.assert_allclose(metrics.rejilla_brier(tardio, 8.0), t)
        with self.assertRaises(ValueError):                              # el seguimiento no pasa de 8 años
            metrics.rejilla_brier(metrics.respuesta(self.evento, np.minimum(self.tiempo, 8.0)), 8.0)

    def test_rejilla_cae_justo_en_meses_y_dias(self):
        # un tiempo de k meses (k / 12) o de 487 días (16 meses exactos) es el mismo número
        # que el punto de la rejilla, para que una muerte justo ahí cuente como T <= t
        t = metrics.rejilla_brier(metrics.respuesta(self.evento, self.tiempo), 8.0)
        self.assertTrue((t == np.arange(1, 97) / 12).all())
        self.assertEqual(t[15], 487 / 365.25)
        self.assertEqual(t[59], 60 / 12)

    def test_brier_igual_que_scikit_survival(self):
        # con seguimiento desde antes del primer mes, coincide con integrated_brier_score
        from sksurv.metrics import integrated_brier_score
        tiempo = np.concatenate([[0.02], self.tiempo])
        evento = np.concatenate([[False], self.evento])
        y = metrics.respuesta(evento, tiempo)
        tiempos = metrics.rejilla_brier(y, 5.0)
        superv = np.exp(-np.outer(np.exp(-self.riesgo.mean() + np.concatenate([[0.0], self.riesgo]) / 5), tiempos / 5))
        esperado = integrated_brier_score(y, y, superv, tiempos)
        self.assertAlmostEqual(metrics.brier_integrado(y, lambda t: superv, hasta=5.0), esperado, places=10)

    def test_brier_antes_del_primer_tiempo(self):
        # antes del primer tiempo observado nadie ha muerto ni se ha censurado: Brier = media de (1 - S)²
        tiempo = self.tiempo + 0.4
        y = metrics.respuesta(self.evento, tiempo)
        tiempos = metrics.rejilla_brier(y, 5.0)
        superv = np.exp(-np.outer(np.ones(len(tiempo)), tiempos) / 5)
        brier = metrics.brier_mensual(y, superv, tiempos)
        antes = tiempos < tiempo.min()
        self.assertTrue(antes.sum() >= 4)
        np.testing.assert_allclose(brier[antes], np.mean((1 - superv[:, antes]) ** 2, axis=0))
        from sksurv.metrics import brier_score
        _, esperado = brier_score(y, y, superv[:, ~antes], tiempos[~antes])
        np.testing.assert_allclose(brier[~antes], esperado)

    def test_metricas_por_cohorte(self):
        y = metrics.respuesta(self.evento, self.tiempo)
        m = metrics.metricas(y, self.riesgo, "tcga_brca")
        self.assertEqual(set(m), {"c_uno", "c_uno_5a", "c_uno_10a", "c_harrell", "auc_5a"})
        self.assertAlmostEqual(m["c_uno"], metrics.c_uno(y, self.riesgo, 5.0))
        self.assertAlmostEqual(m["c_uno_10a"], metrics.c_uno(y, self.riesgo, 10.0))
        m = metrics.metricas(y, self.riesgo, "metabric",
                             superv=lambda t: np.full((len(self.tiempo), len(t)), 0.5))
        self.assertIn("brier_integrado", m)
        self.assertEqual(m["c_uno"], m["c_uno_10a"])
        self.assertNotEqual(m["c_uno"], m["c_uno_5a"])

    def test_horizontes_del_plan(self):
        # #30: SCAN-B y TCGA-BRCA con tau = 5 y Brier hasta 5 años; METABRIC con tau = 10 y Brier hasta 8
        self.assertEqual(metrics.TAU, {"scanb": 5.0, "metabric": 10.0, "tcga_brca": 5.0})
        self.assertEqual(metrics.BRIER_HASTA, {"scanb": 5.0, "metabric": 8.0, "tcga_brca": 5.0})
        y = metrics.respuesta(self.evento, self.tiempo)
        self.assertEqual(metrics.metricas(y, self.riesgo, "scanb")["c_uno"], metrics.c_uno(y, self.riesgo, 5.0))


class TestBootstrap(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(1)
        n = 80
        self.y = metrics.respuesta(rng.random(n) < 0.6, rng.exponential(5, n) + 0.01)
        self.ra = rng.normal(size=n)
        self.rb = self.ra + rng.normal(0, 0.5, n)

    def test_indices_reproducibles(self):
        a = metrics.indices_bootstrap(80, semilla=2026, b=50)
        self.assertEqual(a.shape, (50, 80))
        np.testing.assert_array_equal(a, metrics.indices_bootstrap(80, semilla=2026, b=50))
        self.assertFalse(np.array_equal(a, metrics.indices_bootstrap(80, semilla=1, b=50)))

    def test_pareado_usa_los_mismos_remuestreos(self):
        idx = metrics.indices_bootstrap(80, semilla=2026, b=30)
        t = metrics.bootstrap_pareado(idx, lambda i: metrics.c_harrell(self.y[i], self.ra[i]),
                                      lambda i: metrics.c_harrell(self.y[i], self.rb[i]))
        self.assertEqual(len(t), 30)
        for fila, i in zip(t.itertuples(), idx):
            self.assertAlmostEqual(fila.a, metrics.c_harrell(self.y[i], self.ra[i]))
            self.assertAlmostEqual(fila.diferencia, fila.a - fila.b)
        mismo = metrics.bootstrap_pareado(idx, lambda i: metrics.c_harrell(self.y[i], self.ra[i]),
                                          lambda i: metrics.c_harrell(self.y[i], self.ra[i]))
        self.assertTrue((mismo["diferencia"] == 0).all())

    def test_indices_guardados(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            ruta = Path(d) / "bootstrap.npy"
            a = metrics.indices_guardados(ruta, 80, semilla=2026, b=20)
            self.assertTrue(ruta.exists())
            np.testing.assert_array_equal(a, metrics.indices_guardados(ruta, 80, semilla=2026, b=20))
            with self.assertRaises(ValueError):
                metrics.indices_guardados(ruta, 80, semilla=1, b=20)

    def test_ic_percentil(self):
        lo, hi = metrics.ic_percentil(np.arange(1001))
        self.assertAlmostEqual(lo, 25.0)
        self.assertAlmostEqual(hi, 975.0)

    def test_resumen_cv(self):
        r = metrics.resumen_cv([{"c_uno": 0.6}, {"c_uno": 0.7}, {"c_uno": 0.8}])
        self.assertAlmostEqual(r.loc["c_uno", "media"], 0.7)
        self.assertAlmostEqual(r.loc["c_uno", "de"], 0.1)
        self.assertEqual(r.loc["c_uno", "pliegues"], 3)


if __name__ == "__main__":
    unittest.main()
