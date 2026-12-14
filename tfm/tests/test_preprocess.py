"""Pruebas de las entradas de los modelos: todo se ajusta en el entrenamiento (#30).

    python -m unittest discover -s tfm/tests -v

Usan clínica, genes y una red de juguete, así que no necesitan los datos.
"""

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sksurv.linear_model import CoxnetSurvivalAnalysis

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import expression  # noqa: E402
import metrics  # noqa: E402
import preprocess  # noqa: E402
import tf_activity  # noqa: E402

GENES = [f"G{i:02d}" for i in range(30)]


def red_juguete():
    rng = np.random.default_rng(1)
    filas = []
    for tf, n in [("TFA", 8), ("TFB", 6), ("TFC", 5)]:
        for g in rng.choice(GENES, n, replace=False):
            filas.append((tf, g, rng.choice([1.0, -1.0])))
    return pd.DataFrame(filas, columns=["source", "target", "weight"])


def datos_juguete(n=80, semilla=0, desplazamiento=0.0):
    rng = np.random.default_rng(semilla)
    clinica = pd.DataFrame({
        "edad": rng.choice([40.0, 50.0, 60.0, 70.0], n),
        "t_cat": rng.choice(["T1", "T2", "T3"], n, p=[0.6, 0.3, 0.1]),
        "ganglios": rng.choice(["N0", "N+"], n),
        "er": rng.choice(["Positivo", "Negativo"], n, p=[0.8, 0.2]),
        "her2": rng.choice(["Negativo", "Positivo"], n, p=[0.85, 0.15]),
        "pam50": rng.choice(["LumA", "LumB", "Her2", "Basal", "Normal"], n),
        "grado": rng.choice([1.0, 2.0, 3.0], n),
        "quimio": rng.choice(["Sí", "No"], n),
        "endocrina": rng.choice(["Sí", "No"], n),
    }, index=[f"p{semilla}_{i}" for i in range(n)])
    genes = pd.DataFrame(rng.normal(8 + desplazamiento, 2, size=(n, len(GENES))), columns=GENES,
                         index=clinica.index)
    x = pd.concat([clinica, genes], axis=1)
    y = metrics.respuesta(rng.random(n) < 0.5, rng.exponential(5, n) + 0.01)
    return x, y


class TestClinica(unittest.TestCase):
    def test_columnas_y_codificacion(self):
        x, _ = datos_juguete()
        c = preprocess.Clinica().fit(x)
        self.assertEqual(list(c.get_feature_names_out()),
                         ["edad", "t_cat_T2", "t_cat_T3", "ganglios_N+", "er_Positivo", "her2_Positivo"])
        z = c.transform(x)
        np.testing.assert_array_equal(z["t_cat_T3"], (x["t_cat"] == "T3").astype(float))
        self.assertAlmostEqual(z["edad"].mean(), 0.0)
        self.assertAlmostEqual(z["edad"].std(ddof=1), 1.0)
        todas = preprocess.Clinica(pam50=True, extra=True).fit(x).get_feature_names_out()
        self.assertIn("pam50_Basal", todas)
        self.assertIn("grado_3", todas)
        self.assertIn("quimio_Sí", todas)
        self.assertNotIn("pam50_LumA", todas)   # referencia

    def test_imputa_con_lo_aprendido_en_el_entrenamiento(self):
        x, _ = datos_juguete()
        entrenamiento, test = x.iloc[:60].copy(), x.iloc[60:].copy()
        entrenamiento["her2"] = "Negativo"
        entrenamiento.iloc[:2, entrenamiento.columns.get_loc("her2")] = None
        test["her2"] = "Positivo"
        test.iloc[0, test.columns.get_loc("her2")] = None   # en test la mayoría es positiva
        test.iloc[1, test.columns.get_loc("edad")] = np.nan
        c = preprocess.Clinica().fit(entrenamiento)
        z = c.transform(test)
        self.assertEqual(z["her2_Positivo"].iloc[0], 0.0)    # moda del entrenamiento, no del test
        edad_imputada = (entrenamiento["edad"].median() - c.media_edad_) / c.de_edad_
        self.assertAlmostEqual(z["edad"].iloc[1], edad_imputada)

    def test_una_sola_paciente_no_rompe_la_edad(self):
        x, _ = datos_juguete()
        z = preprocess.Clinica().fit(x.iloc[:1]).transform(x.iloc[:3])
        self.assertTrue(np.isfinite(z["edad"]).all())

    def test_para_con_niveles_no_previstos(self):
        x, _ = datos_juguete()
        x.loc[x.index[0], "t_cat"] = "T4"
        with self.assertRaises(ValueError):
            preprocess.Clinica().fit(x)
        c = preprocess.Clinica().fit(datos_juguete()[0])
        with self.assertRaises(ValueError):
            c.transform(x)


class TestEntradas(unittest.TestCase):
    def setUp(self):
        self.x, self.y = datos_juguete()
        self.red = red_juguete()

    def test_r0_r1_r2_y_control(self):
        r0 = preprocess.entradas().fit(self.x)
        self.assertEqual(r0.transform(self.x).shape[1], 6)
        r1 = preprocess.entradas(genes=GENES).fit(self.x)
        self.assertEqual(r1.transform(self.x).shape[1], 6 + len(GENES))
        r2 = preprocess.entradas(genes=GENES, molecular=tf_activity.ActividadTF(self.red)).fit(self.x)
        salida = r2.transform(self.x)
        self.assertEqual(list(salida.columns[6:]), ["TFA", "TFB", "TFC"])
        # las actividades salen estandarizadas en el ajuste
        np.testing.assert_allclose(salida[["TFA", "TFB", "TFC"]].std(ddof=1), 1.0)
        ctrl = preprocess.entradas(genes=GENES, molecular=tf_activity.GenesVariables(k=3)).fit(self.x)
        self.assertEqual(ctrl.transform(self.x).shape[1], 9)

    def test_factor_penalizacion(self):
        r2 = preprocess.entradas(genes=GENES, molecular=tf_activity.ActividadTF(self.red), pam50=True).fit(self.x)
        factor = preprocess.factor_penalizacion(r2)
        self.assertEqual(list(factor), [0.0] * 10 + [1.0] * 3)
        np.testing.assert_array_equal(preprocess.penalizacion(3, pam50=True), factor)

    def test_test_con_lo_aprendido_en_el_entrenamiento(self):
        entrenamiento, test = self.x.iloc[:60], self.x.iloc[60:]
        r1 = preprocess.entradas(genes=GENES).fit(entrenamiento)
        z = r1.transform(test)
        esperado = (test["G00"] - entrenamiento["G00"].mean()) / entrenamiento["G00"].std(ddof=1)
        np.testing.assert_allclose(z["G00"], esperado)

    def test_dentro_de_un_pipeline_clonado(self):
        modelo = Pipeline([("entradas", preprocess.entradas(genes=GENES)),
                           ("modelo", CoxnetSurvivalAnalysis(l1_ratio=0.5, alpha_min_ratio=0.1))])
        a = clone(modelo).fit(self.x.iloc[:60], self.y[:60]).predict(self.x.iloc[60:])
        b = clone(modelo).fit(self.x.iloc[:60], self.y[:60]).predict(self.x.iloc[60:])
        np.testing.assert_allclose(a, b)


class TestParaExterna(unittest.TestCase):
    def setUp(self):
        self.x, self.y = datos_juguete()
        self.externa, _ = datos_juguete(n=50, semilla=3, desplazamiento=3.0)   # otra escala
        self.red = red_juguete()

    def _ajustar(self, molecular):
        e = preprocess.entradas(genes=GENES, molecular=molecular)
        modelo = Pipeline([("entradas", e), ("modelo", CoxnetSurvivalAnalysis(l1_ratio=0.5, alpha_min_ratio=0.1))])
        modelo.set_params(modelo__penalty_factor=None)
        return modelo.fit(self.x, self.y)

    def test_r2_estandariza_con_la_externa(self):
        modelo = self._ajustar(tf_activity.ActividadTF(self.red))
        externo = preprocess.para_externa(modelo, self.externa)
        salida = externo.named_steps["entradas"].transform(self.externa)
        # igual que calcular las actividades ajustando sobre la externa y estandarizarlas en ella
        act = tf_activity.ActividadTF(self.red).fit_transform(self.externa[GENES])
        esperado = expression.ZScore(sustituir_nan=True).fit_transform(act)
        np.testing.assert_allclose(salida[["TFA", "TFB", "TFC"]], esperado, atol=1e-10)
        # la clínica sigue con lo aprendido en SCAN-B (aquí, el entrenamiento)
        clinica = modelo.named_steps["entradas"].named_transformers_["clinica"].transform(self.externa)
        np.testing.assert_allclose(salida[clinica.columns], clinica)
        # el modelo final no cambia, y el original tampoco
        np.testing.assert_array_equal(externo.named_steps["modelo"].coef_, modelo.named_steps["modelo"].coef_)
        self.assertFalse(np.allclose(modelo.named_steps["entradas"].transform(self.externa)[["TFA"]], esperado[["TFA"]]))

    def test_control_conserva_los_genes_del_entrenamiento(self):
        modelo = self._ajustar(tf_activity.GenesVariables(k=4))
        elegidos = modelo.named_steps["entradas"].named_transformers_["molecular"].named_steps["representacion"].genes_
        externo = preprocess.para_externa(modelo, self.externa)
        salida = externo.named_steps["entradas"].transform(self.externa)
        self.assertEqual(list(salida.columns[6:]), elegidos)
        esperado = expression.ZScore().fit_transform(self.externa[elegidos])
        np.testing.assert_allclose(salida[elegidos], esperado, atol=1e-10)

    def test_r1_estandariza_con_la_externa(self):
        modelo = self._ajustar(None)
        salida = preprocess.para_externa(modelo, self.externa).named_steps["entradas"].transform(self.externa)
        np.testing.assert_allclose(salida[GENES].mean(), 0.0, atol=1e-10)

    def test_r0_no_cambia(self):
        modelo = Pipeline([("entradas", preprocess.entradas()),
                           ("modelo", CoxnetSurvivalAnalysis(l1_ratio=0.5, alpha_min_ratio=0.1))]).fit(self.x, self.y)
        np.testing.assert_allclose(preprocess.para_externa(modelo, self.externa).predict(self.externa),
                                   modelo.predict(self.externa))


if __name__ == "__main__":
    unittest.main()
