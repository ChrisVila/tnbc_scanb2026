"""Pruebas del mapeo de genes, el colapso por varianza y assert_scale().

    python -m unittest discover -s tfm/tests -v

Usan una tabla de HGNC y matrices de juguete, así que no necesitan los datos.
"""

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import genes  # noqa: E402

HGNC = pd.DataFrame({
    "symbol": ["TSPAN6", "TNMD", "SOD2", "NUCLEOLIN"],
    "ensembl_gene_id": ["ENSG00000000003", "ENSG00000000005", "ENSG00000291237", "ENSG00000115053"],
    "entrez_id": ["7105", "64102", "6648", "4691"],
    "prev_symbol": [None, None, None, "NCL"],
})


class TestMapeo(unittest.TestCase):
    def setUp(self):
        self.maps = genes.hgnc_maps(HGNC)

    def test_ensembl_sin_version_y_par_y(self):
        m = genes.map_ensembl(["ENSG00000000003.14", "ENSG00000000003.15_PAR_Y",
                               "ENSG00000112096.17"], self.maps)
        self.assertEqual(list(m.simbolo[:2]), ["TSPAN6", "TSPAN6"])
        self.assertTrue(pd.isna(m.simbolo[2]))   # Ensembl retirado: sin mapear, no se rescata

    def test_metabric_entrez_y_luego_simbolo(self):
        m = genes.map_metabric(["TSPAN6", "TNMD", "XYZ"], [7105, None, 999999], self.maps)
        self.assertEqual(list(m.metodo), ["entrez", "simbolo", None])
        self.assertEqual(list(m.simbolo[:2]), ["TSPAN6", "TNMD"])

    def test_collectri_traduce_simbolos_previos(self):
        red = pd.DataFrame({"source": ["AP1", "TSPAN6"], "target": ["NCL", "TNMD"], "weight": [1, -1]})
        nueva, cambios = genes.collectri_hgnc(red, self.maps)
        self.assertEqual(list(nueva.target), ["NUCLEOLIN", "TNMD"])
        self.assertEqual(list(nueva.source), ["AP1", "TSPAN6"])   # los complejos no se tocan
        self.assertEqual(cambios.to_dict("records"), [{"collectri": "NCL", "hgnc": "NUCLEOLIN"}])


class TestColapso(unittest.TestCase):
    def test_conserva_la_de_mayor_varianza_y_no_pierde_ninguna(self):
        mapeo = pd.DataFrame({"feature": ["a", "b", "c"], "clave": ["a", "b", "c"],
                              "simbolo": ["G1", "G1", None], "metodo": ["ensembl", "ensembl", None]})
        matriz = pd.DataFrame([[1.0, 1.1, 0.9], [0.0, 5.0, 10.0], [2.0, 3.0, 4.0]])
        por_simbolo, mapeo = genes.collapse(matriz, mapeo)
        self.assertEqual(list(mapeo.estado), ["colapsada", "conservada", "sin_mapear"])
        self.assertEqual(list(por_simbolo.loc["G1"]), [0.0, 5.0, 10.0])
        fila = genes.resumen("prueba", mapeo, 10.0)
        self.assertEqual(fila["entrada"], fila["sin_mapear"] + fila["colapsadas"] + fila["genes"])


class TestEscala(unittest.TestCase):
    def test_acepta_log2(self):
        fpkm = pd.DataFrame([[0.0, 10.0], [1e6, 3.0]])
        self.assertLess(genes.assert_scale(np.log2(fpkm + 1), "rnaseq"), genes.MAX_LOG2)

    def test_falla_sin_log2(self):
        with self.assertRaises(genes.EscalaError):
            genes.assert_scale(pd.DataFrame([[0.0, 1e6]]), "rnaseq")

    def test_falla_con_negativos(self):
        with self.assertRaises(genes.EscalaError):
            genes.assert_scale(pd.DataFrame([[-3.0, 12.0]]), "rnaseq")

    def test_falla_con_doble_log2(self):
        fpkm = pd.DataFrame([[0.0, 10.0], [1e6, 3.0]])
        with self.assertRaisesRegex(genes.EscalaError, "dos veces"):
            genes.assert_scale(np.log2(np.log2(fpkm + 1) + 1), "rnaseq")


if __name__ == "__main__":
    unittest.main()
