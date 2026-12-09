"""Los cargadores leen el snapshot y paran con un error claro si falta o cambia.

    python -m unittest discover -s tfm/tests -v

Trabaja sobre una carpeta temporal (TFM_DATA_DIR), así que no toca los datos.
"""

import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import data  # noqa: E402
from config import load_config  # noqa: E402


class TestSnapshots(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        os.environ["TFM_DATA_DIR"] = self.tmp.name
        self.cfg = load_config()
        # Snapshot de prueba de la tabla de HGNC, anotado en el manifiesto
        self.relativo = self.cfg["datasets"]["hgnc"]["table"]
        self.ruta = Path(self.tmp.name) / self.relativo
        self.ruta.parent.mkdir(parents=True)
        self.ruta.write_text("hgnc_id\tsymbol\nHGNC:5\tA1BG\n", encoding="utf-8")
        fila = {"fichero": self.relativo, "url": "prueba", "version": "prueba", "fecha": "2026-12-09",
                "sha256": data.huellas(self.ruta)["sha256"]}
        data.escribir_manifiesto(self.tmp.name, {self.relativo: fila})

    def tearDown(self):
        del os.environ["TFM_DATA_DIR"]
        self.tmp.cleanup()

    def test_lee_el_snapshot(self):
        tabla = data.hgnc(self.cfg, verificar=True)
        self.assertEqual(list(tabla["symbol"]), ["A1BG"])

    def test_falla_si_se_borra(self):
        self.ruta.unlink()
        with self.assertRaises(data.SnapshotError) as error:
            data.hgnc(self.cfg)
        mensaje = str(error.exception)
        self.assertIn(f"Falta el snapshot {self.relativo}", mensaje)
        self.assertIn("python tfm/src/download_data.py hgnc", mensaje)

    def test_falla_si_cambia(self):
        self.ruta.write_text("hgnc_id\tsymbol\nHGNC:5\tOTRO\n", encoding="utf-8")
        with self.assertRaises(data.SnapshotError) as error:
            data.hgnc(self.cfg, verificar=True)
        self.assertIn("no coincide con el SHA-256", str(error.exception))

    def test_cada_cohorte_indica_su_descarga(self):
        relativo = self.cfg["datasets"]["tcga_brca"]["clinical"]
        with self.assertRaises(data.SnapshotError) as error:
            data.tcga_clinical(self.cfg)
        self.assertIn(f"Falta el snapshot {relativo}", str(error.exception))
        self.assertIn("download_data.py tcga", str(error.exception))


if __name__ == "__main__":
    unittest.main()
