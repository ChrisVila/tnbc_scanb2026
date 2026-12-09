"""Mapea las tres cohortes a HGNC y construye el universo común de genes (#24).

    python tfm/src/build_gene_universe.py

Escribe en tfm/01_discovery/genes/ (tablas por gen, sin datos de pacientes):
- mapeo_<cohorte>.tsv: cada feature de entrada con su símbolo, método, varianza
  y estado (conservada, colapsada o sin_mapear).
- resumen_mapeo.tsv: por cohorte, features de entrada, mapeadas, sin mapear,
  colapsadas, genes finales y máximo en log2 (assert_scale superado).
- universo_comun.txt: símbolos presentes en las tres cohortes.
- collectri_simbolos.tsv: símbolos de CollecTRI traducidos al símbolo actual.
- collectri_dianas.tsv: dianas de cada TF dentro del universo común.
- resumen_universo.tsv: tamaño del universo y TFs con al menos 5 dianas.
"""

import logging

import pandas as pd

import data
import genes
from config import load_config, log_versions

COHORTES = ["scanb", "tcga_brca", "metabric"]
MIN_DIANAS = 5

log = logging.getLogger("tfm")


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    cfg = load_config()
    log_versions(cfg)
    salida = cfg["paths"]["discovery"] / "genes"
    salida.mkdir(parents=True, exist_ok=True)

    maps = genes.hgnc_maps(data.hgnc(cfg))
    filas, conjuntos = [], {}
    for cohorte in COHORTES:
        log.info("== %s", cohorte)
        por_simbolo, mapeo, maximo = genes.expression_hgnc(cfg, cohorte, maps)
        mapeo.to_csv(salida / f"mapeo_{cohorte}.tsv", sep="\t", index=False, lineterminator="\n")
        fila = genes.resumen(cohorte, mapeo, maximo)
        log.info("   %s", fila)
        filas.append(fila)
        conjuntos[cohorte] = set(por_simbolo.index)

    pd.DataFrame(filas).to_csv(salida / "resumen_mapeo.tsv", sep="\t", index=False, lineterminator="\n")

    universo = sorted(set.intersection(*conjuntos.values()))
    (salida / "universo_comun.txt").write_text("\n".join(universo) + "\n", encoding="utf-8")

    red, cambios = genes.collectri_hgnc(data.collectri(cfg), maps)
    cambios.to_csv(salida / "collectri_simbolos.tsv", sep="\t", index=False, lineterminator="\n")
    dianas, n_tfs = genes.tfs_con_dianas(red, set(universo), MIN_DIANAS)
    dianas.rename("dianas_en_universo").rename_axis("tf").sort_index().to_csv(
        salida / "collectri_dianas.tsv", sep="\t", lineterminator="\n")

    universo_resumen = pd.DataFrame([
        {"medida": "genes_universo_comun", "valor": len(universo)},
        {"medida": "tfs_collectri", "valor": red.source.nunique()},
        {"medida": f"tfs_con_al_menos_{MIN_DIANAS}_dianas", "valor": n_tfs},
        {"medida": "simbolos_collectri_traducidos", "valor": len(cambios)},
    ])
    universo_resumen.to_csv(salida / "resumen_universo.tsv", sep="\t", index=False, lineterminator="\n")
    log.info("Universo común: %d genes; %d de %d TFs con al menos %d dianas",
             len(universo), n_tfs, red.source.nunique(), MIN_DIANAS)
    log.info("Tablas en %s", salida)


if __name__ == "__main__":
    main()
