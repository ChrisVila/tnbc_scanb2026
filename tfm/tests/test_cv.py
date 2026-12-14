"""Pruebas de las particiones de la CV anidada y de los pacientes en riesgo (#30).

    python -m unittest discover -s tfm/tests -v

Usan pacientes de juguete, así que no necesitan los datos.
"""

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import cv  # noqa: E402


def cohorte_juguete(n=600, semilla=0):
    rng = np.random.default_rng(semilla)
    pacientes = [f"p{i:04d}" for i in range(n)]
    evento = rng.random(n) < 0.15
    protocolo = rng.choice(["dUTP", "TruSeq", "NeoPrep"], n, p=[0.5, 0.33, 0.17])
    return pacientes, evento, protocolo


class TestParticiones(unittest.TestCase):
    def setUp(self):
        self.pacientes, self.evento, self.protocolo = cohorte_juguete()
        self.tabla = cv.particiones(self.pacientes, self.evento, self.protocolo, semilla=2026)

    def test_es_una_particion_valida(self):
        cv.comprobar(self.tabla)
        self.assertEqual(list(self.tabla.index), self.pacientes)
        self.assertEqual(sorted(self.tabla["externo"].unique()), [1, 2, 3, 4, 5])

    def test_cada_paciente_es_test_una_vez(self):
        vistos = np.concatenate([test for _, _, test in cv.pliegues_externos(self.tabla)])
        self.assertEqual(sorted(vistos), list(range(len(self.pacientes))))

    def test_internos_solo_con_el_entrenamiento_del_externo(self):
        for k, entrenamiento, test in cv.pliegues_externos(self.tabla):
            vistos = []
            for _, ent, val in cv.pliegues_internos(self.tabla, k):
                self.assertFalse(np.intersect1d(ent, test).size or np.intersect1d(val, test).size)
                self.assertFalse(np.intersect1d(ent, val).size)
                self.assertEqual(len(ent) + len(val), len(entrenamiento))
                vistos.append(val)
            self.assertEqual(sorted(np.concatenate(vistos)), sorted(entrenamiento))

    def test_estratifica_por_evento_y_protocolo(self):
        estrato = cv.estratos(self.evento, self.protocolo)
        for nivel in np.unique(estrato):
            por_pliegue = pd.Series(self.tabla["externo"].to_numpy()[estrato == nivel]).value_counts()
            self.assertLessEqual(por_pliegue.max() - por_pliegue.min(), 1, nivel)
        for k, entrenamiento, _ in cv.pliegues_externos(self.tabla):
            interno = self.tabla[f"interno_{k}"].to_numpy()[entrenamiento].astype(int)
            for nivel in np.unique(estrato[entrenamiento]):
                n = pd.Series(interno[estrato[entrenamiento] == nivel]).value_counts()
                self.assertLessEqual(n.max() - n.min(), 1, (k, nivel))

    def test_reproducible_con_la_semilla(self):
        otra = cv.particiones(self.pacientes, self.evento, self.protocolo, semilla=2026)
        pd.testing.assert_frame_equal(self.tabla, otra)
        distinta = cv.particiones(self.pacientes, self.evento, self.protocolo, semilla=7)
        self.assertFalse(self.tabla["externo"].equals(distinta["externo"]))

    def test_para_con_pacientes_repetidos_o_sin_protocolo(self):
        with self.assertRaises(ValueError):
            cv.particiones(self.pacientes[:-1] + [self.pacientes[0]], self.evento, self.protocolo, 1)
        protocolo = self.protocolo.astype(object)
        protocolo[3] = None
        with self.assertRaises(ValueError):
            cv.particiones(self.pacientes, self.evento, protocolo, 1)

    def test_comprobar_detecta_mezclas(self):
        mala = self.tabla.copy()
        k = int(mala["externo"].iloc[0])
        mala.loc[mala.index[0], f"interno_{k}"] = 1   # una paciente de test con pliegue interno
        with self.assertRaises(ValueError):
            cv.comprobar(mala)

    def test_resumen(self):
        r = cv.resumen(self.tabla, self.evento, self.protocolo, tiempo=np.full(len(self.evento), 10.0))
        self.assertEqual(r["pacientes"].sum(), len(self.pacientes))
        self.assertEqual(r["eventos_10a"].sum(), int(self.evento.sum()))
        self.assertEqual(r["en_riesgo_10a"].sum(), len(self.pacientes))
        self.assertEqual(r.filter(like="protocolo_").to_numpy().sum(), len(self.pacientes))


class TestEnRiesgo(unittest.TestCase):
    def test_cuenta_seguimiento_mayor_o_igual(self):
        tiempo = np.array([1.0, 4.0, 5.0, 7.0, 8.0, 10.0, 10.0])
        evento = np.array([1, 0, 1, 1, 0, 0, 0])
        t = cv.en_riesgo(tiempo, evento).set_index("anos")
        self.assertEqual(t.loc[5.0, "en_riesgo"], 5)
        self.assertEqual(t.loc[8.0, "en_riesgo"], 3)
        self.assertEqual(t.loc[10.0, "en_riesgo"], 2)
        self.assertEqual(t.loc[10.0, "eventos_antes"], 3)
        self.assertEqual(t.loc[10.0, "censuras_antes"], 2)
        # Kaplan-Meier de la censura a mano: censuras en 4 (6 en riesgo) y 8 (3 en riesgo)
        self.assertAlmostEqual(t.loc[5.0, "prob_no_censura"], round(5 / 6, 4))
        self.assertAlmostEqual(t.loc[8.0, "prob_no_censura"], round(5 / 6, 4))
        self.assertAlmostEqual(t.loc[10.0, "prob_no_censura"], round(5 / 6 * 2 / 3, 4))


if __name__ == "__main__":
    unittest.main()
