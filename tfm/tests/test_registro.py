"""Pruebas de los modelos finales con huella y del registro de puntuaciones (#30).

    python -m unittest discover -s tfm/tests -v

Usan un modelo de juguete en una carpeta temporal y un commit ficticio, así que no
necesitan los datos ni tocan el registro real. TestPuntuarEnGit crea un repositorio
de git temporal para comprobar los cambios sin commit como en la puntuación real.
"""

import json
import subprocess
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


META = {"familia": "coxnet", "representacion": "R1", "semillas": {"reproducibility": 2026}, "hiperparametros": {}}


def ficha(sha, familia="coxnet", representacion="R1", semillas=None):
    return {"modelo_sha256": sha, "familia": familia, "representacion": representacion,
            "semillas": {"reproducibility": 2026} if semillas is None else semillas}


class TestGuardarModelo(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.carpeta = Path(self.dir.name)
        self.modelo, self.x, self.y = modelo_juguete()

    def tearDown(self):
        self.dir.cleanup()

    def test_ficha_con_hash_y_metadatos(self):
        ruta = self.carpeta / "r1.joblib"
        meta = {"familia": "coxnet", "representacion": "R1", "semillas": {"reproducibility": 2026},
                "hiperparametros": {"l1_ratio": 0.5}}
        sha = registro.guardar_modelo(self.modelo, ruta, meta, datos={"x": self.x, "y": self.y}, commit=COMMIT)
        ficha = json.loads(registro.ruta_ficha(ruta).read_text(encoding="utf-8"))
        self.assertEqual(ficha["modelo_sha256"], sha)
        self.assertEqual(sha, registro.sha256(ruta))
        self.assertEqual(ficha["representacion"], "R1")
        self.assertEqual(ficha["familia"], "coxnet")
        self.assertEqual(ficha["semillas"], {"reproducibility": 2026})
        self.assertEqual(ficha["hiperparametros"], {"l1_ratio": 0.5})
        self.assertEqual(ficha["commit"], COMMIT[0])
        self.assertEqual(ficha["huellas_datos"]["x"], registro.huella_datos(self.x))
        cargado, _ = registro.cargar_modelo(ruta)
        np.testing.assert_allclose(cargado.predict(self.x), self.modelo.predict(self.x))

    def test_exige_los_metadatos_obligatorios(self):
        ruta = self.carpeta / "sin_meta.joblib"
        for falta in registro.METADATOS_OBLIGATORIOS:
            meta = {k: v for k, v in META.items() if k != falta}
            with self.assertRaises(ValueError, msg=falta):
                registro.guardar_modelo(self.modelo, ruta, meta, commit=COMMIT)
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
        registro.anotar(self.ruta, ficha("abc"), "metabric", modelo="r1", commit=COMMIT)
        with self.assertRaises(registro.YaPuntuado):
            registro.anotar(self.ruta, ficha("abc"), "metabric", modelo="r1", commit=COMMIT)
        registro.anotar(self.ruta, ficha("abc"), "metabric", modelo="r1", exploratorio=True, commit=COMMIT)
        registro.anotar(self.ruta, ficha("abc"), "tcga_brca", modelo="r1", commit=COMMIT)   # otra cohorte
        registro.anotar(self.ruta, ficha("def", representacion="R2"), "metabric", modelo="r2",
                        commit=COMMIT)                                                       # otro modelo
        r = registro.leer(self.ruta)
        self.assertEqual(list(r.columns), registro.COLUMNAS)
        self.assertEqual(len(r), 4)
        self.assertEqual(list(r["exploratorio"]), ["no", "sí", "no", "no"])
        self.assertEqual(r["semillas"].iloc[0], '{"reproducibility":2026}')
        self.assertTrue(registro.ya_puntuado(self.ruta, ficha("abc"), "metabric"))
        self.assertFalse(registro.ya_puntuado(self.ruta, ficha("ghi", representacion="R3"), "metabric"))

    def test_reentrenado_de_la_misma_familia_representacion_y_semillas(self):
        # otro hash, pero la misma familia, representación y semillas: solo exploratoria
        registro.anotar(self.ruta, ficha("abc"), "metabric", commit=COMMIT)
        with self.assertRaises(registro.YaPuntuado):
            registro.anotar(self.ruta, ficha("xyz"), "metabric", commit=COMMIT)
        self.assertFalse(registro.ya_puntuado(self.ruta, ficha("xyz"), "metabric"))
        registro.anotar(self.ruta, ficha("xyz"), "metabric", exploratorio=True, commit=COMMIT)
        # cambia la semilla, la representación o la familia: es otro modelo del plan
        registro.anotar(self.ruta, ficha("s2", semillas={"reproducibility": 7}), "metabric", commit=COMMIT)
        registro.anotar(self.ruta, ficha("r2", representacion="R2"), "metabric", commit=COMMIT)
        registro.anotar(self.ruta, ficha("rsf", familia="rsf"), "metabric", commit=COMMIT)
        # las semillas se comparan sin depender del orden de las claves
        registro.anotar(self.ruta, ficha("d1", familia="deepsurv", semillas={"a": 1, "b": 2}), "metabric",
                        commit=COMMIT)
        with self.assertRaises(registro.YaPuntuado):
            registro.anotar(self.ruta, ficha("d2", familia="deepsurv", semillas={"b": 2, "a": 1}), "metabric",
                            commit=COMMIT)
        # sin semillas (el Cox): dos Cox R0 reentrenados también cuentan como el mismo
        registro.anotar(self.ruta, ficha("c1", familia="cox", representacion="R0", semillas={}), "metabric",
                        commit=COMMIT)
        with self.assertRaises(registro.YaPuntuado):
            registro.anotar(self.ruta, ficha("c2", familia="cox", representacion="R0", semillas={}), "metabric",
                            commit=COMMIT)

    def test_sensibilidades_con_su_nombre(self):
        # las sensibilidades que reentrenan un modelo llevan el nombre completo en la representación,
        # con la misma familia y semillas que el modelo principal: cada una tiene su puntuación definitiva
        nombres = ["R1", "R1 z por protocolo", "R1 ComBat", "R2", "R2 PMID", "R2 barajada 1", "R2 barajada 3"]
        for i, nombre in enumerate(nombres):
            registro.anotar(self.ruta, ficha(f"m{i}", representacion=nombre), "metabric", commit=COMMIT)
        r = registro.leer(self.ruta)
        self.assertEqual(list(r["representacion"]), nombres)
        self.assertEqual(list(r["exploratorio"]), ["no"] * len(nombres))
        # y cada variante sigue sin poder puntuarse dos veces
        for i, nombre in enumerate(nombres):
            with self.assertRaises(registro.YaPuntuado, msg=nombre):
                registro.anotar(self.ruta, ficha(f"otro{i}", representacion=nombre), "metabric", commit=COMMIT)

    def test_ficha_incompleta(self):
        with self.assertRaises(ValueError):
            registro.anotar(self.ruta, {"modelo_sha256": "abc", "semillas": {}}, "metabric", commit=COMMIT)

    def test_commit_con_cambios_queda_marcado(self):
        registro.anotar(self.ruta, ficha("abc"), "metabric", commit=("1" * 40, True), exploratorio=True)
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

    def test_reentrenado_solo_exploratorio(self):
        self._puntuar()
        modelo, x, y = modelo_juguete()
        otro = Path(self.dir.name) / "modelos" / "r1_reentrenado.joblib"
        modelo.set_params(modelo__l1_ratio=0.9).fit(x, y)
        sha = registro.guardar_modelo(modelo, otro, META, commit=COMMIT)
        self.assertNotEqual(sha, self.sha)
        with self.assertRaises(registro.YaPuntuado):
            score_external.puntuar(otro, self.externa, "metabric", self.salida, self.reg, commit=COMMIT)
        salida = score_external.puntuar(otro, self.externa, "metabric", self.salida, self.reg, commit=COMMIT,
                                        exploratorio=True)
        self.assertIn("_exploratorio", salida.name)
        self.assertEqual(list(registro.leer(self.reg)["exploratorio"]), ["no", "sí"])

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



def git(carpeta, *args):
    subprocess.run(["git", "-c", "user.name=prueba", "-c", "user.email=prueba@example.com", *args], cwd=carpeta,
                   check=True, capture_output=True)


class TestPuntuarEnGit(unittest.TestCase):
    """Varias puntuaciones definitivas seguidas en un repositorio limpio, como en el #31."""

    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.repo = Path(self.dir.name)
        git(self.repo, "init", "-q")
        (self.repo / ".gitignore").write_text("private/\n*.joblib\n", encoding="utf-8")
        (self.repo / "externa").mkdir()
        (self.repo / "externa" / ".gitkeep").write_text("", encoding="utf-8")
        git(self.repo, "add", ".")
        git(self.repo, "commit", "-q", "-m", "inicio")
        modelo, x, y = modelo_juguete()
        self.modelos = []
        for representacion, l1_ratio in (("R1", 0.5), ("R2", 0.9)):              # dos modelos distintos
            modelo.set_params(modelo__l1_ratio=l1_ratio).fit(x, y)
            ruta = self.repo / "private" / f"{representacion}.joblib"
            registro.guardar_modelo(modelo, ruta, {**META, "representacion": representacion},
                                    commit=registro.commit_actual(self.repo))
            self.modelos.append(ruta)
        self.reg = self.repo / "externa" / "registro_puntuaciones.tsv"
        self.externa, _ = datos_juguete(n=40, semilla=5, desplazamiento=2.0)

    def tearDown(self):
        self.dir.cleanup()

    def _puntuar(self, ruta, cohorte):
        return score_external.puntuar(ruta, self.externa, cohorte, self.repo / "private", self.reg, repo=self.repo)

    def test_el_registro_no_cuenta_como_cambio(self):
        commit = registro.commit_actual(self.repo)
        self.assertEqual(commit[1], False)
        for ruta in self.modelos:                        # cuatro definitivas seguidas, sin commit entre medias
            for cohorte in ("metabric", "tcga_brca"):
                self._puntuar(ruta, cohorte)
        r = registro.leer(self.reg)
        self.assertEqual(len(r), 4)
        self.assertEqual(r["modelo_sha256"].nunique(), 2)
        self.assertTrue((r["exploratorio"] == "no").all())
        self.assertTrue((r["commit"] == commit[0]).all())    # sin "+cambios"
        # el registro sí es un cambio para cualquier otra comprobación
        self.assertTrue(registro.commit_actual(self.repo)[1])
        self.assertFalse(registro.commit_actual(self.repo, ignorar=[self.reg])[1])

    def test_otros_cambios_si_cuentan(self):
        self._puntuar(self.modelos[0], "metabric")
        (self.repo / "externa" / "otro.tsv").write_text("x\n", encoding="utf-8")      # fichero nuevo
        with self.assertRaises(RuntimeError):
            self._puntuar(self.modelos[0], "tcga_brca")
        (self.repo / "externa" / "otro.tsv").unlink()
        (self.repo / ".gitignore").write_text("private/\n", encoding="utf-8")         # fichero cambiado
        with self.assertRaises(RuntimeError):
            self._puntuar(self.modelos[0], "tcga_brca")
        self.assertEqual(len(registro.leer(self.reg)), 1)

    def test_registro_ya_en_git_y_modificado(self):
        self._puntuar(self.modelos[0], "metabric")
        git(self.repo, "add", ".")
        git(self.repo, "commit", "-q", "-m", "registro")
        self._puntuar(self.modelos[0], "tcga_brca")                             # el registro ya versionado cambia
        self.assertEqual(len(registro.leer(self.reg)), 2)


if __name__ == "__main__":
    unittest.main()
