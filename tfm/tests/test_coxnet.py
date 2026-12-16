"""Pruebas del elastic-net Cox y de su elección de hiperparámetros (#32).

    python -m unittest discover -s tfm/tests -v

Usan los datos de juguete de test_preprocess, así que no necesitan los datos.
"""

import sys
import unittest
from pathlib import Path
from unittest import mock

import joblib
import numpy as np
import pandas as pd
from sksurv.linear_model import CoxnetSurvivalAnalysis

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import build_coxnet  # noqa: E402
import coxnet  # noqa: E402
import cv  # noqa: E402
import metrics  # noqa: E402
import preprocess  # noqa: E402
import score_external  # noqa: E402
import tf_activity  # noqa: E402
from test_preprocess import GENES, datos_juguete, red_juguete  # noqa: E402


def con_senal(n=150, semilla=0):
    """Datos de juguete en los que G00 y G01 llevan el riesgo."""
    x, _ = datos_juguete(n=n, semilla=semilla)
    rng = np.random.default_rng(semilla + 10)
    lineal = 0.8 * (x["G00"] - 8) / 2 - 0.6 * (x["G01"] - 8) / 2
    tiempo = rng.exponential(5 * np.exp(-lineal))
    censura = rng.exponential(8, n)
    y = metrics.respuesta(tiempo <= censura, np.minimum(tiempo, censura) + 0.01)
    return x, y


def pliegues(n, k=3, semilla=0):
    orden = np.random.default_rng(semilla).permutation(n)
    trozos = np.array_split(orden, k)
    return [(np.sort(np.concatenate(trozos[:j] + trozos[j + 1:])), np.sort(trozos[j])) for j in range(k)]


class TestCoxnetElegido(unittest.TestCase):
    def setUp(self):
        self.x, self.y = con_senal()
        self.e = preprocess.entradas(genes=GENES).fit(self.x)
        self.xe = self.e.transform(self.x)
        self.factor = preprocess.factor_penalizacion(self.e)
        self.camino = CoxnetSurvivalAnalysis(l1_ratio=0.5, penalty_factor=self.factor).fit(
            self.xe.to_numpy(), self.y).alphas_

    def test_predice_con_el_alpha_elegido(self):
        i = 10
        m = coxnet.CoxnetElegido(l1_ratio=0.5, alphas=self.camino, alpha=self.camino[i],
                                 clinicas=coxnet.clinicas()).fit(self.xe, self.y)
        ref = CoxnetSurvivalAnalysis(l1_ratio=0.5, alphas=self.camino, penalty_factor=self.factor).fit(
            self.xe.to_numpy(), self.y)
        np.testing.assert_allclose(m.predict(self.xe), ref.predict(self.xe.to_numpy(), alpha=self.camino[i]))
        np.testing.assert_allclose(m.coef_, ref.coef_[:, i])
        self.assertEqual(m.indice_, i)

    def test_clinica_sin_penalizar(self):
        # con el primer alpha del camino, ningún gen entra y la clínica sí
        m = coxnet.CoxnetElegido(l1_ratio=0.5, alphas=self.camino, alpha=self.camino[0],
                                 clinicas=coxnet.clinicas()).fit(self.xe, self.y)
        c = m.coeficientes()
        self.assertEqual(m.n_moleculares(), 0)
        self.assertTrue((c[list(coxnet.clinicas())] != 0).all())
        ultimo = coxnet.CoxnetElegido(l1_ratio=0.5, alphas=self.camino, alpha=self.camino[-1],
                                      clinicas=coxnet.clinicas()).fit(self.xe, self.y)
        self.assertGreater(ultimo.n_moleculares(), 0)

    def test_alpha_fuera_del_camino(self):
        m = coxnet.CoxnetElegido(l1_ratio=0.5, alphas=self.camino, alpha=self.camino[3] * 1.01,
                                 clinicas=coxnet.clinicas())
        with self.assertRaises(ValueError):
            m.fit(self.xe, self.y)

    def test_supervivencia_y_puntuacion_externa(self):
        rep = coxnet.Representacion("R2", tf_activity.ActividadTF(red_juguete()))
        eleccion = {"l1_ratio": 0.5, "alpha": None, "camino": None}
        e = rep.entradas(GENES).fit(self.x)
        xe = e.transform(self.x)
        camino = CoxnetSurvivalAnalysis(l1_ratio=0.5, penalty_factor=preprocess.factor_penalizacion(e)).fit(
            xe.to_numpy(), self.y).alphas_
        eleccion.update(alpha=camino[5], camino=camino)
        modelo = coxnet.modelo(rep, eleccion, GENES).fit(self.x, self.y)
        tiempos = np.arange(1, 25) / 12
        s = coxnet.supervivencia(modelo, self.x.iloc[:20], tiempos)
        self.assertEqual(s.shape, (20, len(tiempos)))
        self.assertTrue(((s >= 0) & (s <= 1)).all() and (np.diff(s, axis=1) <= 1e-12).all())
        self.assertTrue(score_external.da_supervivencia(modelo))
        externa, _ = datos_juguete(n=40, semilla=5, desplazamiento=3.0)
        externo = preprocess.para_externa(modelo, externa)
        np.testing.assert_array_equal(externo.named_steps["modelo"].coef_, modelo.named_steps["modelo"].coef_)
        self.assertEqual(len(externo.predict(externa)), 40)


class TestSeleccionar(unittest.TestCase):
    def setUp(self):
        self.x, self.y = con_senal(n=180)
        self.rep = coxnet.Representacion("R1")
        self.todos = np.arange(len(self.y))

    def test_elige_la_media_mas_alta_con_la_rejilla_fija(self):
        eleccion, curvas = coxnet.seleccionar(self.x, self.y, self.todos, pliegues(len(self.y)), self.rep, GENES)
        media = curvas.groupby(["l1_ratio", "indice"])["c_uno"].mean()
        self.assertAlmostEqual(eleccion["c_uno_validacion"], media.max())
        self.assertAlmostEqual(media.loc[(eleccion["l1_ratio"], eleccion["indice"])], media.max())
        self.assertEqual(tuple(sorted(curvas["l1_ratio"].unique())), coxnet.L1_RATIOS)
        if eleccion["indice"] == eleccion["longitud_camino"] - 1:
            self.assertTrue(eleccion["camino_cortado"])
        self.assertEqual(curvas["pliegue"].nunique(), 3)

    def test_rejilla_del_plan_v102(self):
        self.assertEqual(coxnet.L1_RATIOS, (0.01, 0.05, 0.1, 0.5, 0.9, 1.0))

    def test_con_procesos_da_lo_mismo(self):
        a, ca = coxnet.seleccionar(self.x, self.y, self.todos, pliegues(len(self.y)), self.rep, GENES)
        b, cb = coxnet.seleccionar(self.x, self.y, self.todos, pliegues(len(self.y)), self.rep, GENES, procesos=3)
        self.assertEqual({k: v for k, v in a.items() if k != "camino"}, {k: v for k, v in b.items() if k != "camino"})
        np.testing.assert_array_equal(a["camino"], b["camino"])
        orden = ["l1_ratio", "pliegue", "indice"]
        pd.testing.assert_frame_equal(ca.sort_values(orden).reset_index(drop=True),
                                      cb.sort_values(orden).reset_index(drop=True))

    def test_el_camino_sale_del_entrenamiento(self):
        # el mismo camino que Coxnet sobre el conjunto de la elección, con su preprocesado
        _, curvas = coxnet.seleccionar(self.x, self.y, self.todos, pliegues(len(self.y)), self.rep, GENES)
        e = preprocess.entradas(genes=GENES).fit(self.x)
        ref = CoxnetSurvivalAnalysis(l1_ratio=0.5, penalty_factor=preprocess.factor_penalizacion(e)).fit(
            e.transform(self.x).to_numpy(), self.y).alphas_
        alphas = curvas[(curvas["l1_ratio"] == 0.5) & (curvas["pliegue"] == 1)].sort_values("indice")["alpha"]
        np.testing.assert_allclose(alphas.to_numpy()[:len(ref)], ref)

    def test_pliegues_fuera_del_entrenamiento(self):
        malos = [(np.arange(0, 100), np.arange(90, 150))]   # se solapan
        with self.assertRaises(ValueError):
            coxnet.seleccionar(self.x, self.y, self.todos, malos, self.rep, GENES)
        fuera = [(np.arange(0, 60), np.arange(60, 100))]
        with self.assertRaises(ValueError):
            coxnet.seleccionar(self.x, self.y, np.arange(80), fuera, self.rep, GENES)

    @staticmethod
    def _camino_de_mentira(largo):
        def camino(xe, y, l1, columnas, alphas=None):
            return (np.geomspace(1, 0.01, largo) if alphas is None else np.asarray(alphas)), False
        return camino

    def _con_curvas(self, c_uno, largo=10):
        """seleccionar con caminos y curvas de mentira: c_uno(l1_ratio, índice) es el C de cada alpha."""
        def curva(xt, yt, xv, yv, columnas, l1, alphas, pliegue):
            return [{"l1_ratio": l1, "indice": i, "alpha": a, "pliegue": pliegue, "c_uno": c_uno(l1, i),
                     "camino_ajustado": len(alphas), "avisos_convergencia": 0} for i, a in enumerate(alphas)]
        with mock.patch.object(coxnet, "_camino", self._camino_de_mentira(largo)), \
                mock.patch.object(coxnet, "_curva", curva):
            return coxnet.seleccionar(self.x, self.y, self.todos, pliegues(len(self.y), 2), self.rep, GENES)

    def test_alarga_el_camino_si_gana_el_ultimo_alpha(self):
        """El C sube hasta el índice 15 de un camino de 10 y crece con l1_ratio: gana 1 (lasso)."""
        eleccion, curvas = self._con_curvas(lambda l1, i: -abs(i - 15) + l1)
        self.assertEqual(eleccion["l1_ratio"], 1.0)
        self.assertEqual(eleccion["indice"], 15)
        self.assertTrue(eleccion["l1_en_borde"])          # 1 es el límite: se acepta
        self.assertFalse(eleccion["alpha_en_borde"])
        self.assertEqual(curvas.groupby("l1_ratio").size().to_dict(),
                         {0.01: 20, 0.05: 20, 0.1: 20, 0.5: 20, 0.9: 20, 1.0: 120})
        self.assertEqual(eleccion["longitud_camino"], 10 + coxnet.AMPLIAR_ALPHA)
        np.testing.assert_allclose(eleccion["camino"][10:], 0.01 * np.logspace(0, -1, coxnet.AMPLIAR_ALPHA + 1)[1:])
        self.assertEqual(eleccion["ampliaciones"], 1)

    def test_acepta_001_en_el_borde_sin_ampliar_l1(self):
        eleccion, curvas = self._con_curvas(lambda l1, i: -l1 - abs(i - 4))
        self.assertEqual(eleccion["l1_ratio"], 0.01)
        self.assertEqual(eleccion["indice"], 4)
        self.assertTrue(eleccion["l1_en_borde"])
        self.assertEqual(eleccion["ampliaciones"], 0)
        self.assertEqual(tuple(sorted(curvas["l1_ratio"].unique())), coxnet.L1_RATIOS)

    def test_para_si_no_sale_del_borde(self):
        with self.assertRaises(RuntimeError):
            self._con_curvas(lambda l1, i: i - abs(l1 - 0.5), largo=5)   # siempre gana el último alpha


class TestRepresentaciones(unittest.TestCase):
    def test_nombres_completos_y_semillas(self):
        cfg = {"seeds": {"shuffled_regulons": [11, 12]}}
        reps = coxnet.representaciones(cfg, universo=GENES, red=red_juguete())
        self.assertEqual(list(reps), ["R1", "R2", "Genes variables", "R2 barajada 1", "R2 barajada 2"])
        self.assertEqual(reps["R2 barajada 2"].semillas, {"regulones_barajados": 12})
        self.assertEqual(reps["R2"].semillas, {})
        self.assertEqual(reps["Genes variables"].molecular.k, 3)   # los TFs de la red de juguete
        barajada = reps["R2 barajada 1"].molecular.red
        np.testing.assert_array_equal(barajada.groupby("source").size(), red_juguete().groupby("source").size())

    def test_entradas_sin_ajustar_y_distintas(self):
        rep = coxnet.representaciones({"seeds": {"shuffled_regulons": [1]}}, universo=GENES, red=red_juguete())["R2"]
        a, b = rep.entradas(GENES), rep.entradas(GENES)
        self.assertIsNot(a, b)
        x, _ = datos_juguete()
        a.fit(x)
        self.assertFalse(hasattr(rep.molecular, "tfs_"))


class TestDeExtremoAExtremo(unittest.TestCase):
    """CV por pliegues, modelo final e informe con datos de juguete, en una carpeta temporal."""

    def test_cv_finales_e_informe(self):
        import tempfile
        x, y = con_senal(n=200)
        evento = y["evento"] & (y["tiempo"] <= 10)
        particiones = cv.particiones(x.index, evento, None, semilla=1)
        reps = {"R1": coxnet.Representacion("R1"),
                "R2 barajada 1": coxnet.Representacion("R2 barajada 1", tf_activity.ActividadTF(red_juguete())),
                "R2 barajada 2": coxnet.Representacion("R2 barajada 2", tf_activity.ActividadTF(red_juguete()))}
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            cfg = {"paths": {"internal_val": d / "02", "discovery": d / "01", "report": d / "04"},
                   "seeds": {"reproducibility": 1}}
            (d / "04").mkdir()
            pd.DataFrame([{"modelo": "R0", "metrica": "c_uno", "media": 0.7, "de": 0.01, "pliegues": 5}]).to_csv(
                d / "04" / "referencia_cv.tsv", sep="\t", index=False)
            limpio = ("0" * 40, False)
            with mock.patch.object(build_coxnet.registro, "commit_actual", return_value=limpio):
                for rep in reps.values():
                    build_coxnet.validacion_cruzada(cfg, x, y, particiones, rep, GENES, pliegues=[1, 2], procesos=2)
                    build_coxnet.validacion_cruzada(cfg, x, y, particiones, rep, GENES, pliegues=[3, 4, 5])
                    build_coxnet.modelo_final(cfg, x, y, particiones, rep, GENES, procesos=2)
                # el modelo final ya existe: se comprueba en lugar de sobrescribirlo
                build_coxnet.modelo_final(cfg, x, y, particiones, reps["R1"], GENES)
                build_coxnet.informe(cfg, list(reps))
            pliegues = pd.read_csv(d / "04" / "coxnet_cv_pliegues.tsv", sep="\t")
            self.assertEqual(len(pliegues), 15)
            self.assertTrue({"l1_ratio", "alpha", "c_uno", "brier_integrado", "n_moleculares"} <= set(pliegues.columns))
            self.assertTrue(set(pliegues["l1_ratio"]) <= set(coxnet.L1_RATIOS))
            tabla = pd.read_csv(d / "04" / "coxnet_cv.tsv", sep="\t")
            self.assertEqual(tabla["modelo"].iloc[0], "R0")
            self.assertIn("R2 barajada (media y DE de las 5 redes)", set(tabla["modelo"]))
            hiper = pd.read_csv(d / "04" / "coxnet_hiperparametros.tsv", sep="\t")
            self.assertEqual(len(hiper), 18)
            fichas = pd.read_csv(d / "04" / "coxnet_modelos_finales.tsv", sep="\t")
            self.assertEqual(list(fichas["modelo"]), list(reps))
            modelo, ficha = build_coxnet.registro.cargar_modelo(build_coxnet.ruta_modelo(cfg, "R2 barajada 2"))
            self.assertEqual(ficha["representacion"], "R2 barajada 2")
            self.assertEqual(ficha["hiperparametros"]["l1_ratios"], list(coxnet.L1_RATIOS))
            self.assertTrue(score_external.da_supervivencia(modelo))
            # con cambios sin commit, el informe se niega
            sucio = joblib.load(build_coxnet.ruta_cv(cfg, "R1", 3))
            sucio["cambios_sin_commit"] = True
            joblib.dump(sucio, build_coxnet.ruta_cv(cfg, "R1", 3))
            with self.assertRaises(RuntimeError):
                build_coxnet.informe(cfg, list(reps))


class TestBuild(unittest.TestCase):
    def test_nombre_fichero(self):
        self.assertEqual(build_coxnet.nombre_fichero("R2 barajada 3"), "r2_barajada_3")
        self.assertEqual(build_coxnet.nombre_fichero("Genes variables"), "genes_variables")
        self.assertEqual(build_coxnet.nombre_fichero("R1"), "r1")

    def test_tareas_del_array(self):
        t = build_coxnet.tareas(["R1", "R2"])
        self.assertEqual(len(t), 12)
        self.assertEqual(t[:5], [("cv", "R1", k) for k in range(1, 6)])
        self.assertEqual(t[-2:], [("finales", "R1", None), ("finales", "R2", None)])

    def test_resumen_barajadas(self):
        filas = [{"modelo": f"R2 barajada {i}", "metrica": "c_uno", "media": m, "de": 0.01, "pliegues": 5}
                 for i, m in enumerate([0.70, 0.72, 0.74], start=1)]
        filas.append({"modelo": "R2", "metrica": "c_uno", "media": 0.9, "de": 0.01, "pliegues": 5})
        r = build_coxnet.resumen_barajadas(pd.DataFrame(filas))
        self.assertEqual(len(r), 1)
        self.assertAlmostEqual(r["media"].iloc[0], 0.72)
        self.assertAlmostEqual(r["de"].iloc[0], 0.02)
        self.assertEqual(r["pliegues"].iloc[0], 3)


if __name__ == "__main__":
    unittest.main()
