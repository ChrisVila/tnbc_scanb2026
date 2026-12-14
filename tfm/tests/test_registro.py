"""Pruebas de los modelos finales con huella y del registro de puntuaciones (#30).

    python -m unittest discover -s tfm/tests -v

Usan un modelo de juguete en una carpeta temporal y un commit ficticio, así que no
necesitan los datos ni tocan el registro real.
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sksurv.linear_model import CoxnetSurvivalAnalysis

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import preprocess  # noqa: E402
import registro  # noqa: E402
import score_external  # noqa: E402
from test_preprocess import GENES, datos_juguete  # noqa: E402

COMMIT = ("0" * 40, False)


def modelo_juguete():
    x, y = datos_juguete()
    modelo = Pipeline([("entradas", preprocess.entradas(genes=GENES)),
                       ("modelo", CoxnetSurvivalAnalysis(l1_ratio=0.5, alpha_min_ratio=0.1, fit_baseline_model=True))])
    return modelo.fit(x, y), x, y


META = {"semillas": {"reproducibility": 2026}, "hiperparametros": {}}


class TestGuardarModelo(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.carpeta = Path(self.dir.name)
        self.modelo, self.x, self.y = modelo_juguete()

    def tearDown(self):
        self.dir.cleanup()

    def test_ficha_con_hash_y_metadatos(self):
        ruta = self.carpeta / "r1.joblib"
        meta = {"representacion": "R1", "semillas": {"reproducibility": 2026}, "hiperparametros": {"l1_ratio": 0.5}}
        sha = registro.guardar_modelo(self.modelo, ruta, meta, datos={"x": self.x, "y": self.y}, commit=COMMIT)
        ficha = json.loads(registro.ruta_ficha(ruta).read_text(encoding="utf-8"))
        self.assertEqual(ficha["modelo_sha256"], sha)
        self.assertEqual(sha, registro.sha256(ruta))
        self.assertEqual(ficha["representacion"], "R1")
        self.assertEqual(ficha["semillas"], {"reproducibility": 2026})
        self.assertEqual(ficha["hiperparametros"], {"l1_ratio": 0.5})
        self.assertEqual(ficha["commit"], COMMIT[0])
        self.assertEqual(ficha["huellas_datos"]["x"], registro.huella_datos(self.x))
        cargado, _ = registro.cargar_modelo(ruta)
        np.testing.assert_allclose(cargado.predict(self.x), self.modelo.predict(self.x))

    def test_exige_semillas_e_hiperparametros(self):
        ruta = self.carpeta / "sin_meta.joblib"
        with self.assertRaises(ValueError):
            registro.guardar_modelo(self.modelo, ruta, {"semillas": {}}, commit=COMMIT)
        self.assertFalse(ruta.exists())

    def test_no_sobrescribe_y_detecta_cambios(self):
        ruta = self.carpeta / "r1.joblib"
        registro.guardar_modelo(self.modelo, ruta, META, commit=COMMIT)
        with self.assertRaises(FileExistsError):
            registro.guardar_modelo(self.modelo, ruta, META, commit=COMMIT)
        with open(ruta, "ab") as f:
            f.write(b"0")
        with self.assertRaises(ValueError):
            registro.cargar_modelo(ruta)

    def test_huella_de_los_datos(self):
        self.assertEqual(registro.huella_datos(self.x), registro.huella_datos(self.x.copy()))
        otro = self.x.copy()
        otro.iloc[0, -1] += 1e-6
        self.assertNotEqual(registro.huella_datos(self.x), registro.huella_datos(otro))
        self.assertNotEqual(registro.huella_datos(self.x), registro.huella_datos(self.x.iloc[::-1]))
        self.assertEqual(registro.huella_datos(np.arange(5)), registro.huella_datos(np.arange(5)))


class TestRegistro(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.ruta = Path(self.dir.name) / "registro.tsv"

    def tearDown(self):
        self.dir.cleanup()

    def test_una_sola_vez_salvo_exploratoria(self):
        registro.anotar(self.ruta, "abc", "metabric", modelo="r1", commit=COMMIT)
        with self.assertRaises(registro.YaPuntuado):
            registro.anotar(self.ruta, "abc", "metabric", modelo="r1", commit=COMMIT)
        registro.anotar(self.ruta, "abc", "metabric", modelo="r1", exploratorio=True, commit=COMMIT)
        registro.anotar(self.ruta, "abc", "tcga_brca", modelo="r1", commit=COMMIT)   # otra cohorte
        registro.anotar(self.ruta, "def", "metabric", modelo="r2", commit=COMMIT)    # otro modelo
        r = registro.leer(self.ruta)
        self.assertEqual(list(r.columns), registro.COLUMNAS)
        self.assertEqual(len(r), 4)
        self.assertEqual(list(r["exploratorio"]), ["no", "sí", "no", "no"])

    def test_commit_con_cambios_queda_marcado(self):
        registro.anotar(self.ruta, "abc", "metabric", commit=("1" * 40, True), exploratorio=True)
        self.assertTrue(registro.leer(self.ruta)["commit"].iloc[0].endswith("+cambios"))


class TestPuntuar(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        carpeta = Path(self.dir.name)
        self.modelo, _, _ = modelo_juguete()
        self.ruta_modelo = carpeta / "modelos" / "r1.joblib"
        self.sha = registro.guardar_modelo(self.modelo, self.ruta_modelo, META, commit=COMMIT)
        self.salida, self.reg = carpeta / "private", carpeta / "registro.tsv"
        self.externa, _ = datos_juguete(n=40, semilla=5, desplazamiento=2.0)

    def tearDown(self):
        self.dir.cleanup()

    def _puntuar(self, **kw):
        return score_external.puntuar(self.ruta_modelo, self.externa, "metabric", self.salida, self.reg,
                                      commit=kw.pop("commit", COMMIT), **kw)

    def test_puntua_una_vez_y_anota(self):
        ruta = self._puntuar()
        tabla = pd.read_parquet(ruta)
        self.assertEqual(list(tabla.index), list(self.externa.index))
        externo = preprocess.para_externa(self.modelo, self.externa)
        np.testing.assert_allclose(tabla["riesgo"], externo.predict(self.externa))
        self.assertEqual(tabla.filter(like="s_").shape[1], 96)   # rejilla mensual hasta 8 años
        r = registro.leer(self.reg)
        self.assertEqual((r["modelo_sha256"].iloc[0], r["cohorte"].iloc[0]), (self.sha, "metabric"))
        with self.assertRaises(registro.YaPuntuado):
            self._puntuar()
        ruta_exp = self._puntuar(exploratorio=True)
        self.assertIn("_exploratorio", ruta_exp.name)
        self.assertEqual(len(registro.leer(self.reg)), 2)

    def test_exploratorias_no_se_sobrescriben(self):
        import time
        a = self._puntuar(exploratorio=True)
        time.sleep(1.1)
        b = self._puntuar(exploratorio=True)
        self.assertNotEqual(a, b)
        self.assertTrue(a.exists() and b.exists())

    def test_modelo_sin_funcion_de_supervivencia(self):
        x, y = datos_juguete()
        modelo = Pipeline([("entradas", preprocess.entradas(genes=GENES)),
                           ("modelo", CoxnetSurvivalAnalysis(l1_ratio=0.5, alpha_min_ratio=0.1))]).fit(x, y)
        self.assertFalse(score_external.da_supervivencia(modelo))
        self.assertTrue(score_external.da_supervivencia(self.modelo))
        ruta = Path(self.dir.name) / "sin_base.joblib"
        registro.guardar_modelo(modelo, ruta, META, commit=COMMIT)
        salida = score_external.puntuar(ruta, self.externa, "metabric", self.salida, self.reg, commit=COMMIT)
        self.assertEqual(list(pd.read_parquet(salida).columns), ["riesgo"])

    def test_para_con_cambios_sin_commit(self):
        with self.assertRaises(RuntimeError):
            self._puntuar(commit=("1" * 40, True))
        self.assertFalse(self.reg.exists())
        self._puntuar(commit=("1" * 40, True), exploratorio=True)   # exploratoria sí

    def test_para_si_el_modelo_ha_cambiado(self):
        with open(self.ruta_modelo, "ab") as f:
            f.write(b"0")
        with self.assertRaises(ValueError):
            self._puntuar()

    def test_solo_cohortes_externas(self):
        with self.assertRaises(ValueError):
            score_external.puntuar(self.ruta_modelo, self.externa, "scanb", self.salida, self.reg, commit=COMMIT)


if __name__ == "__main__":
    unittest.main()
