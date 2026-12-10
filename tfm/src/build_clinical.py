"""Unidad de análisis, clínica armonizada y recuento de eventos (#25).

    python tfm/src/build_clinical.py

Escribe:
- tfm/01_discovery/private/clinica_<cohorte>.tsv: una fila por paciente con la
  muestra de expresión, los endpoints y las covariables armonizadas. Es dato por
  paciente, así que queda fuera de git.
- tfm/04_report/ (solo tablas agregadas):
  - hombres_excluidos.tsv: cómo se determina el sexo y cuántos hombres se excluyen.
  - disponibilidad_covariables.tsv: % de pacientes con cada covariable registrada.
  - composicion_cohortes.tsv: subtipos PAM50, edad, ER, HER2, ganglios, T y grado.
  - eventos_10_anos.tsv: pacientes y eventos a 10 años, en total y en el subgrupo basal.

Antes de escribir nada comprueba que ninguna paciente ni muestra se repite.
"""

import logging

import clinical
from config import load_config, log_versions

log = logging.getLogger("tfm")


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    cfg = load_config()
    log_versions(cfg)

    tablas = clinical.cohortes(cfg)
    for nombre, tabla in tablas.items():
        clinical.assert_una_por_paciente(tabla, nombre)
        log.info("%s: %d pacientes, %d muertes a 10 años", nombre, len(tabla), tabla["os_evento"].sum())

    privado = cfg["paths"]["discovery"] / "private"
    privado.mkdir(parents=True, exist_ok=True)
    for nombre, tabla in tablas.items():
        tabla.to_csv(privado / f"clinica_{nombre}.tsv", sep="\t", index=False, lineterminator="\n")

    informe = cfg["paths"]["report"]
    informe.mkdir(parents=True, exist_ok=True)
    salidas = {
        "hombres_excluidos.tsv": clinical.exclusiones(tablas),
        "disponibilidad_covariables.tsv": clinical.disponibilidad(tablas),
        "composicion_cohortes.tsv": clinical.composicion(tablas),
        "eventos_10_anos.tsv": clinical.eventos(tablas),
    }
    for fichero, tabla in salidas.items():
        tabla.to_csv(informe / fichero, sep="\t", index=fichero.startswith("disponibilidad"),
                     lineterminator="\n")
        log.info("Escrito %s", informe / fichero)


if __name__ == "__main__":
    main()
