"""Pruebas de la unidad de análisis y la armonización clínica.

    python -m unittest discover -s tfm/tests -v

Usan tablas de juguete, así que no necesitan los datos.
"""

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import clinical  # noqa: E402


class TestUnicidad(unittest.TestCase):
    def test_pasa_si_cada_paciente_aparece_una_vez(self):
        t = pd.DataFrame({"paciente": ["P1", "P2"], "muestra": ["S1", "S2"]})
        self.assertIs(clinical.assert_una_por_paciente(t), t)

    def test_para_si_una_paciente_se_repite(self):
        t = pd.DataFrame({"paciente": ["P1", "P1", "P2"], "muestra": ["S1", "S2", "S3"]})
        with self.assertRaisesRegex(clinical.DuplicadoError, "paciente.*P1"):
            clinical.assert_una_por_paciente(t, "prueba")

    def test_para_si_una_muestra_se_repite(self):
        t = pd.DataFrame({"paciente": ["P1", "P2"], "muestra": ["S1", "S1"]})
        with self.assertRaisesRegex(clinical.DuplicadoError, "muestra"):
            clinical.assert_una_por_paciente(t)


class TestMuestraTCGA(unittest.TestCase):
    def test_vial_A_y_placa_mas_alta(self):
        f = pd.DataFrame({
            "file_id": ["f1", "f2", "f3", "f4"],
            "case_submitter_id": ["TCGA-X", "TCGA-X", "TCGA-X", "TCGA-Y"],
            "sample_submitter_id": ["TCGA-X-01B", "TCGA-X-01A", "TCGA-X-01A", "TCGA-Y-01A"],
            "aliquot_submitter_id": ["TCGA-X-01B-11R-A999-07", "TCGA-X-01A-11R-A00Z-07",
                                     "TCGA-X-01A-11R-A277-07", "TCGA-Y-01A-11R-A100-07"],
            "sample_type": "Primary Tumor",
        })
        elegidos = clinical.tcga_una_muestra(f).set_index("case_submitter_id")["file_id"]
        self.assertEqual(elegidos.to_dict(), {"TCGA-X": "f3", "TCGA-Y": "f4"})


class TestSexo(unittest.TestCase):
    def test_cromosoma_y(self):
        fpkm = pd.DataFrame({"mujer": 0.1, "hombre": 30.0},
                            index=[f"{e}.3" for e in clinical.GENES_Y] + ["ENSG00000000003.14"])
        fpkm.loc["ENSG00000000003.14"] = 50.0
        puntuacion = clinical.puntuacion_y(fpkm)
        self.assertAlmostEqual(puntuacion["hombre"], np.log2(31))   # sin el gen autosómico
        sexo = clinical.sexo_por_cromosoma_y(puntuacion)
        self.assertEqual(sexo.to_dict(), {"mujer": "Mujer", "hombre": "Hombre"})

    def test_falla_si_faltan_genes_y(self):
        fpkm = pd.DataFrame({"m": [1.0]}, index=["ENSG00000129824.1"])
        with self.assertRaises(ValueError):
            clinical.puntuacion_y(fpkm)

    def test_solo_mujeres_cuenta_los_hombres(self):
        t = pd.DataFrame({"paciente": ["P1", "P2", "P3"], "muestra": ["S1", "S2", "S3"],
                          "sexo": ["Mujer", "Hombre", "Mujer"], "puntuacion_y": [0.1, 2.5, 0.4]})
        r = clinical.solo_mujeres(t, "scanb")
        self.assertEqual(r["paciente"].tolist(), ["P1", "P3"])
        self.assertEqual(r.attrs["hombres_excluidos"], 1)
        self.assertEqual(r.attrs["hueco_y"], (0.4, 2.5))

    def test_para_si_falta_el_sexo(self):
        t = pd.DataFrame({"paciente": ["P1"], "muestra": ["S1"], "sexo": [None], "puntuacion_y": [np.nan]})
        with self.assertRaises(ValueError):
            clinical.solo_mujeres(t, "metabric")


class TestEndpoints(unittest.TestCase):
    def test_censura_a_10_anos(self):
        tiempo = pd.Series([2.0, 12.0, 12.0, np.nan, 5.0])
        evento = pd.Series([1, 1, 0, 1, np.nan])
        t, e = clinical.censurar(tiempo, evento)
        self.assertEqual(t.tolist()[:3], [2.0, 10.0, 10.0])
        self.assertEqual(e.tolist()[:3], [1.0, 0.0, 0.0])   # la muerte a los 12 años no cuenta
        self.assertTrue(np.isnan(t[3]) and np.isnan(e[3]))
        self.assertTrue(np.isnan(t[4]) and np.isnan(e[4]))  # sin evento registrado no se inventa


class TestCovariables(unittest.TestCase):
    def test_t_desde_pt(self):
        t = clinical.t_desde_pt(["T1mi", "T1c", "T2b", "T4d", "TX", None])
        self.assertEqual(t.tolist(), ["T1", "T1", "T2", "T4", None, None])

    def test_t4_agrupado_en_t3(self):
        t = clinical.t_desde_pt(["T4b", "T3", "T2"], t4_en_t3=True)
        self.assertEqual(t.tolist(), ["T3", "T3", "T2"])

    def test_edad_en_tramos_como_scanb(self):
        edad = clinical.edad_tramo([31, 35, 35.9, 36, 62.4, 85.0, np.nan])
        self.assertEqual(edad.tolist()[:6], [35, 35, 35, 40, 65, 85])
        self.assertTrue(np.isnan(edad.iloc[6]))

    def test_t_desde_tamano(self):
        t = clinical.t_desde_tamano(pd.Series([20, 21, 50, 51, np.nan]))
        self.assertEqual(t.tolist()[:4], ["T1", "T2", "T2", "T3"])
        self.assertTrue(pd.isna(t.iloc[4]))

    def test_her2_solo_con_amplificacion(self):
        her2 = clinical.her2_por_amplificacion(pd.Series([2, 1, 0, -1, np.nan]))
        self.assertEqual(her2.tolist()[:4], ["Positivo", "Negativo", "Negativo", "Negativo"])
        self.assertTrue(pd.isna(her2.iloc[4]))


if __name__ == "__main__":
    unittest.main()
