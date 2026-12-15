"""Pruebas del Cox de referencia, su contraste con R y la evaluación del #31.

    python -m unittest discover -s tfm/tests -v

Usan datos sintéticos generados con un Cox de coeficientes conocidos; no necesitan
los datos de las cohortes. El contraste con R se salta si no hay Rscript.
"""

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import build_reference  # noqa: E402
import cox_ref  # noqa: E402
import cv  # noqa: E402
import metrics  # noqa: E402
import registro  # noqa: E402
import score_external  # noqa: E402
from test_preprocess import datos_juguete  # noqa: E402

COMMIT = ("0" * 40, False)
META = {"familia": "cox", "representacion": "R0 + PAM50", "semillas": {}, "hiperparametros": {}}
VERDAD = {"ganglios_N+": 0.6, "er_Positivo": -0.5, "t_cat_T2": 0.4}


def datos_cox(n=1500, semilla=3):
    """Clínica de juguete con supervivencia de un Cox de coeficientes conocidos y censura uniforme."""
    rng = np.random.default_rng(semilla)
    x, _ = datos_juguete(n=n, semilla=semilla)
    lp = (0.03 * (x["edad"] - 55) + VERDAD["ganglios_N+"] * (x["ganglios"] == "N+")
          + VERDAD["er_Positivo"] * (x["er"] == "Positivo") + VERDAD["t_cat_T2"] * (x["t_cat"] == "T2"))
    t_evento = rng.exponential(8 * np.exp(-lp))
    t_censura = rng.uniform(1, 15, n)
    y = metrics.respuesta(t_evento <= t_censura, np.minimum(t_evento, t_censura))
    return x, y


def datos_no_proporcionales(n=3000, semilla=4):
    """Como datos_cox, pero el efecto del ER cambia de signo a los 3 años (HR 0,37 antes y 2,0 después)."""
    rng = np.random.default_rng(semilla)
    x, _ = datos_juguete(n=n, semilla=semilla)
    er = (x["er"] == "Positivo").to_numpy()
    base = 0.1 * np.exp(0.6 * (x["ganglios"] == "N+").to_numpy())
    antes, despues = base * np.where(er, np.exp(-1.0), 1.0), base * np.where(er, np.exp(0.7), 1.0)
    e = rng.exponential(size=n)                                    # H(T) ~ Exp(1)
    t_evento = np.where(e < antes * 3, e / antes, 3 + (e - antes * 3) / despues)
    t_censura = rng.uniform(1, 15, n)
    return x, metrics.respuesta(t_evento <= t_censura, np.minimum(t_evento, t_censura))


def hay_r():
    try:
        cox_ref.rscript()
        return True
    except FileNotFoundError:
        return False


class TestCoxLifelines(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.x, cls.y = datos_cox()
        cls.modelo = cox_ref.modelo_referencia(pam50=False).fit(cls.x, cls.y)
        cls.cox = cls.modelo.named_steps["modelo"]

    def test_recupera_los_coeficientes(self):
        coef = cox_ref.coeficientes(self.modelo).set_index("variable")["coef"]
        for variable, beta in VERDAD.items():
            self.assertAlmostEqual(coef[variable], beta, delta=0.2)
        self.assertEqual(list(coef.index), ["edad", "t_cat_T2", "t_cat_T3", "ganglios_N+", "er_Positivo",
                                            "her2_Positivo"])

    def test_pam50_anade_cuatro_variables(self):
        con = cox_ref.modelo_referencia(pam50=True).fit(self.x, self.y)
        self.assertEqual(len(cox_ref.coeficientes(con)), 10)

    def test_supervivencia(self):
        z = self.modelo.named_steps["entradas"].transform(self.x.iloc[:20])
        tiempos = np.arange(0, 97) / 12
        s = cox_ref.supervivencia(self.modelo, self.x.iloc[:20], tiempos)
        np.testing.assert_allclose(s[:, 0], 1.0)
        self.assertTrue((np.diff(s, axis=1) <= 1e-12).all())
        # en los tiempos de la basal, igual que lifelines; entre ellos, el valor del anterior (escalonada)
        nudos = self.cox.tiempos_basal_[1:40]
        esperado = self.cox.cph_.predict_survival_function(z, times=nudos).to_numpy().T
        np.testing.assert_allclose(cox_ref.supervivencia(self.modelo, self.x.iloc[:20], nudos), esperado, atol=1e-10)
        medio = (nudos[:-1] + nudos[1:]) / 2
        np.testing.assert_allclose(cox_ref.supervivencia(self.modelo, self.x.iloc[:20], medio), esperado[:, :-1],
                                   atol=1e-12)
        funciones = self.modelo.predict_survival_function(self.x.iloc[:20])
        np.testing.assert_allclose(np.vstack([f(tiempos) for f in funciones]), s, atol=1e-12)
        with self.assertRaises(ValueError):
            cox_ref.supervivencia(self.modelo, self.x.iloc[:2], [self.y["tiempo"].max() + 1])

    def test_riesgo_es_el_log_del_hazard_parcial(self):
        z = self.modelo.named_steps["entradas"].transform(self.x)
        lp = (z - z.mean()).to_numpy() @ self.cox.coef_
        np.testing.assert_allclose(self.modelo.predict(self.x), lp, atol=1e-8)

    def test_columnas_reservadas(self):
        z = self.modelo.named_steps["entradas"].transform(self.x).assign(_tiempo=1.0)
        with self.assertRaises(ValueError):
            cox_ref.CoxLifelines().fit(z, self.y)

    def test_comparar_coeficientes(self):
        coef = cox_ref.coeficientes(self.modelo)[["variable", "coef", "ee"]]
        tabla = cox_ref.comparar_coeficientes(self.modelo, coef)
        self.assertEqual(tabla["dif_coef"].max(), 0.0)
        mal = coef.assign(coef=coef["coef"] + np.r_[0.01, np.zeros(len(coef) - 1)])
        with self.assertRaises(ValueError):
            cox_ref.comparar_coeficientes(self.modelo, mal)

    def test_contraste_con_r_solo_en_private(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                cox_ref.contrastar_con_r(cox_ref.diseno(self.modelo, self.x, self.y), tmp, "prueba")

    @unittest.skipUnless(hay_r(), "sin Rscript")
    def test_coxph_de_r_y_cox_zph(self):
        with tempfile.TemporaryDirectory() as tmp:
            coef_r, zph, versiones = cox_ref.contrastar_con_r(cox_ref.diseno(self.modelo, self.x, self.y),
                                                              Path(tmp) / "private", "prueba")
        tabla = cox_ref.comparar_coeficientes(self.modelo, coef_r)
        self.assertLess(tabla["dif_coef"].max(), 1e-5)
        np.testing.assert_allclose(tabla["ee"], tabla["ee_r"], atol=1e-5)
        self.assertEqual(list(zph["variable"]), list(tabla["variable"]) + ["GLOBAL"])
        self.assertEqual(zph.set_index("variable").loc["GLOBAL", "df"], len(tabla))
        self.assertIn("survival", versiones)

    @unittest.skipUnless(hay_r(), "sin Rscript")
    def test_empates_de_efron_como_r(self):
        # tiempos en años enteros: muchos empates, donde Efron y Breslow se separan
        y = metrics.respuesta(self.y["evento"], np.ceil(self.y["tiempo"]))
        self.assertLess(len(np.unique(y["tiempo"])), 20)
        modelo = cox_ref.modelo_referencia(pam50=True).fit(self.x, y)
        with tempfile.TemporaryDirectory() as tmp:
            coef_r, _, _ = cox_ref.contrastar_con_r(cox_ref.diseno(modelo, self.x, y), Path(tmp) / "private", "e")
        tabla = cox_ref.comparar_coeficientes(modelo, coef_r)
        self.assertLess(tabla["dif_coef"].max(), 1e-5)
        np.testing.assert_allclose(tabla["ee"], tabla["ee_r"], atol=1e-5)

    @unittest.skipUnless(hay_r(), "sin Rscript")
    def test_cox_zph_detecta_un_efecto_que_cambia_con_el_tiempo(self):
        x, y = datos_no_proporcionales()
        modelo = cox_ref.modelo_referencia().fit(x, y)
        with tempfile.TemporaryDirectory() as tmp:
            _, zph, _ = cox_ref.contrastar_con_r(cox_ref.diseno(modelo, x, y), Path(tmp) / "private", "nph")
        p = zph.set_index("variable")["p"]
        self.assertLess(p["er_Positivo"], 1e-4)
        self.assertLess(p["GLOBAL"], 1e-3)
        self.assertGreater(p["ganglios_N+"], 1e-3)


class TestIgualQueLifelines(unittest.TestCase):
    def test_igual_que_lifelines_directo(self):
        x, y = datos_cox(n=400, semilla=8)
        modelo = cox_ref.modelo_referencia().fit(x, y)
        z = modelo.named_steps["entradas"].transform(x)
        directo = CoxPHFitter().fit(z.assign(t=y["tiempo"], e=y["evento"]), "t", "e")
        np.testing.assert_allclose(modelo.named_steps["modelo"].coef_, directo.params_[z.columns].to_numpy())


class TestPuntuarReferencia(unittest.TestCase):
    def test_score_external_guarda_riesgo_y_supervivencia(self):
        x, y = datos_cox(n=600)
        externa, _ = datos_cox(n=200, semilla=9)
        modelo = cox_ref.modelo_referencia(pam50=True).fit(x, y)
        with tempfile.TemporaryDirectory() as tmp:
            carpeta = Path(tmp)
            ruta = carpeta / "modelos" / "cox_r0_pam50.joblib"
            registro.guardar_modelo(modelo, ruta, META, commit=COMMIT)
            self.assertTrue(score_external.da_supervivencia(modelo))
            salida = score_external.puntuar(ruta, externa, "metabric", carpeta / "private", carpeta / "registro.tsv",
                                            commit=COMMIT)
            tabla = pd.read_parquet(salida)
        np.testing.assert_allclose(tabla["riesgo"], modelo.predict(externa))
        columnas = [c for c in tabla.columns if c.startswith("s_")]
        self.assertEqual(len(columnas), 96)
        np.testing.assert_allclose(tabla[columnas].to_numpy(),
                                   cox_ref.supervivencia(modelo, externa, np.arange(1, 97) / 12))


class TestEvaluacion(unittest.TestCase):
    def test_validacion_cruzada(self):
        x, y = datos_cox(n=800)
        p = cv.particiones(x.index, y["evento"], x["er"].fillna("NA"), semilla=2026)
        pliegues, resumen = build_reference.validacion_cruzada(x, y, p)
        self.assertEqual(len(pliegues), 10)
        self.assertEqual(set(resumen["metrica"]), set(build_reference.METRICAS))
        self.assertTrue((resumen["pliegues"] == 5).all())
        r0 = pliegues[pliegues["modelo"] == "R0"]
        self.assertGreater(r0["c_uno"].mean(), 0.6)

    def test_metricas_fijas_comprueba_la_rejilla(self):
        x, y = datos_cox(n=300)
        modelo = cox_ref.modelo_referencia().fit(x, y)
        tiempos = np.arange(1, 97) / 12
        s = cox_ref.supervivencia(modelo, x, tiempos)
        m = build_reference.metricas_fijas(y, modelo.predict(x), s, tiempos, "metabric")
        self.assertAlmostEqual(m["brier_integrado"], build_reference.evaluar(modelo, x, y, "metabric")["brier_integrado"])
        with self.assertRaises(ValueError):
            build_reference.metricas_fijas(y, modelo.predict(x), s[:, :60], tiempos[:60], "metabric")


class TestEvaluacionExterna(unittest.TestCase):
    """De los modelos finales guardados a referencia_externa y potencia, con dos cohortes sintéticas."""

    def test_de_principio_a_fin(self):
        x, y = datos_cox(n=800)
        externas = {"metabric": datos_cox(n=300, semilla=9), "tcga_brca": datos_cox(n=250, semilla=10)}
        originales = (build_reference.preprocess.datos_modelo, build_reference.metrics.indices_guardados)
        with tempfile.TemporaryDirectory() as tmp:
            cfg = {"paths": {"discovery": Path(tmp) / "01_discovery", "external_val": Path(tmp) / "03_external_val"},
                   "seeds": {"reproducibility": 2026}}
            build_reference.preprocess.datos_modelo = lambda cfg, cohorte, genes=True: externas[cohorte]
            build_reference.metrics.indices_guardados = (
                lambda ruta, n, semilla: originales[1](ruta, n, semilla, b=40))
            try:
                for nombre, (representacion, pam50) in build_reference.MODELOS.items():
                    modelo = cox_ref.modelo_referencia(pam50).fit(x, y)
                    ruta = build_reference.ruta_modelo(cfg, nombre)
                    registro.guardar_modelo(modelo, ruta, {**META, "representacion": representacion}, commit=COMMIT)
                    with self.assertRaises(ValueError):                   # sin puntuación definitiva todavía
                        build_reference.puntuaciones(cfg, nombre, "metabric", externas["metabric"][0].index)
                    for cohorte, (xc, _) in externas.items():
                        score_external.puntuar(ruta, xc, cohorte, cfg["paths"]["external_val"] / "private",
                                               score_external.ruta_registro(cfg), commit=COMMIT)
                externa, potencia = build_reference.evaluacion_externa(cfg)
            finally:
                build_reference.preprocess.datos_modelo, build_reference.metrics.indices_guardados = originales
        self.assertEqual(len(externa), 2 * len(build_reference.METRICAS) * 3)
        self.assertTrue((externa["ic_inf"] <= externa["ic_sup"]).all())
        # la estimación es la del conjunto completo, igual que evaluando el modelo directamente
        modelo = cox_ref.modelo_referencia(False).fit(x, y)
        xm, ym = externas["metabric"]
        directo = build_reference.evaluar(modelo, xm, ym, "metabric")
        fila = externa.set_index(["cohorte", "modelo", "metrica"])["estimacion"]
        for metrica in build_reference.METRICAS:
            self.assertAlmostEqual(fila[("METABRIC", "R0", metrica)], directo[metrica], places=10)
            self.assertAlmostEqual(fila[("METABRIC", "R0 + PAM50 menos R0", metrica)],
                                   fila[("METABRIC", "R0 + PAM50", metrica)] - fila[("METABRIC", "R0", metrica)],
                                   places=12)
        self.assertEqual(fila[("METABRIC", "R0", "c_uno")], fila[("METABRIC", "R0", "c_uno_10a")])
        self.assertEqual(fila[("TCGA-BRCA", "R0", "c_uno")], fila[("TCGA-BRCA", "R0", "c_uno_5a")])
        self.assertEqual(len(potencia), 3)
        for _, r in potencia.iterrows():
            self.assertAlmostEqual(r["delta_minimo"], metrics.delta_minimo(metrics.ee_pareado(r["ee_c_uno"],
                                                                                             r["ee_c_uno"], r["rho"])))


class TestNoEntrenaConCambiosSinCommit(unittest.TestCase):
    def test_para_antes_de_leer_datos(self):
        originales = (build_reference.registro.commit_actual, build_reference.load_config,
                      build_reference.log_versions, build_reference.preprocess.datos_modelo)
        def no_leer(*args, **kwargs):
            raise AssertionError("no debería leer datos")
        build_reference.registro.commit_actual = lambda repo=None: ("1" * 40, True)
        build_reference.load_config = lambda: {"paths": {"report": Path(".")}}
        build_reference.log_versions = lambda cfg: None
        build_reference.preprocess.datos_modelo = no_leer
        try:
            with self.assertRaises(RuntimeError):
                build_reference.main(["cv"])
        finally:
            (build_reference.registro.commit_actual, build_reference.load_config,
             build_reference.log_versions, build_reference.preprocess.datos_modelo) = originales


class TestModelosFinales(unittest.TestCase):
    @unittest.skipUnless(hay_r(), "sin Rscript")
    def test_guarda_contrasta_y_no_sobrescribe(self):
        x, y = datos_cox(n=500)
        with tempfile.TemporaryDirectory() as tmp:
            cfg = {"paths": {"discovery": Path(tmp) / "01_discovery"}}
            original = registro.commit_actual
            registro.commit_actual = lambda repo=None: COMMIT
            try:
                coef, zph, fichas = build_reference.modelos_finales(cfg, x, y)
                ruta = build_reference.ruta_modelo(cfg, "cox_r0")
                self.assertTrue(ruta.exists())
                self.assertIn("private", ruta.parts)
                modelo, ficha = registro.cargar_modelo(ruta)
                self.assertEqual(ficha["representacion"], "R0")
                self.assertEqual(ficha["familia"], "cox")
                self.assertIn("survival", ficha["versiones"])
                self.assertEqual(list(fichas["sha256"])[0], ficha["modelo_sha256"])
                self.assertLess(coef["dif_coef"].max(), 1e-5)
                self.assertEqual(set(coef["modelo"]), {"R0", "R0 + PAM50"})
                self.assertEqual((zph["variable"] == "GLOBAL").sum(), 2)
                # otra vez: no sobrescribe y comprueba que el ajuste es el mismo
                _, _, otra = build_reference.modelos_finales(cfg, x, y)
                pd.testing.assert_frame_equal(otra, fichas)
                # con otros datos el ajuste cambia y para
                with self.assertRaises(ValueError):
                    build_reference.modelos_finales(cfg, x.iloc[:400], y[:400])
            finally:
                registro.commit_actual = original


class TestPotencia(unittest.TestCase):
    def test_numeros_del_plan(self):
        # plan, sección 7: EE(C) 0,017 y correlación 0,8-0,9 dan EE pareado 0,007-0,011 y delta 0,02-0,03
        ee = 0.017
        self.assertAlmostEqual(metrics.ee_pareado(ee, ee, 0.8), 0.01075, places=4)
        self.assertAlmostEqual(metrics.ee_pareado(ee, ee, 0.9), 0.00760, places=4)
        self.assertAlmostEqual(metrics.delta_minimo(metrics.ee_pareado(ee, ee, 0.8)), 0.0301, places=3)
        self.assertAlmostEqual(metrics.delta_minimo(metrics.ee_pareado(ee, ee, 0.9)), 0.0213, places=3)

    def test_umbral_con_rho_08_y_observada_no_aplicable(self):
        p = build_reference.tabla_potencia(0.010, 0.957)
        self.assertEqual(list(p["rho"]), [0.8, 0.9, 0.957])
        self.assertEqual(list(p["uso"]), ["umbral de detección", "referencia", "no aplicable al ΔC principal"])
        # a mano: z(0,975) + z(0,8) = 1,95996 + 0,84162, EE de la diferencia = EE * raíz(2 (1 - rho))
        umbral = p.loc[p["uso"] == "umbral de detección"].iloc[0]
        self.assertAlmostEqual(umbral["ee_diferencia"], 0.010 * np.sqrt(0.4), places=12)
        self.assertAlmostEqual(umbral["delta_minimo"], (1.959964 + 0.841621) * 0.010 * np.sqrt(0.4), places=6)
        self.assertEqual((p["uso"] == "umbral de detección").sum(), 1)


class TestCargarParticiones(unittest.TestCase):
    def test_ida_y_vuelta(self):
        x, y = datos_cox(n=120)
        p = cv.particiones(x.index, y["evento"], x["er"].fillna("NA"), semilla=2026)
        with tempfile.TemporaryDirectory() as tmp:
            ruta = Path(tmp) / "particiones.tsv"
            ruta.write_text(p.to_csv(sep="\t", lineterminator="\n"), encoding="utf-8")
            leida = cv.cargar(ruta, x.index)
            pd.testing.assert_frame_equal(leida, p.rename_axis("paciente"), check_names=False)
            with self.assertRaises(ValueError):
                cv.cargar(ruta, x.index[::-1])


if __name__ == "__main__":
    unittest.main()
