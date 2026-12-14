"""Particiones de la CV anidada de SCAN-B y pacientes en riesgo (#30).

    python tfm/src/build_cv.py

Escribe:
  - 02_internal_val/private/particiones_scanb.tsv (por paciente, fuera de git):
    pliegue externo y pliegue interno dentro de cada externo.
  - 04_report/particiones.tsv: pacientes, eventos a 10 años, pacientes en riesgo a 10
    años y protocolo de librería por pliegue externo.
  - 04_report/en_riesgo.tsv: pacientes en riesgo a 5, 8 y 10 años en cada cohorte y,
    en SCAN-B, por protocolo de librería.

Si el fichero de particiones ya existe, lo vuelve a generar y para si no sale igual:
las particiones no cambian una vez fijadas.
"""

import argparse
import logging

import pandas as pd

import build_platform_map
import cv
import expression
from config import load_config, log_versions

log = logging.getLogger("tfm")


def protocolo_scanb(cfg, clinica):
    return build_platform_map.lotes(cfg, "scanb", clinica)["protocolo_libreria"].to_numpy()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    cfg = load_config()
    log_versions(cfg)
    semilla = cfg["seeds"]["reproducibility"]
    informe = cfg["paths"]["report"]
    privado = cfg["paths"]["internal_val"] / "private"
    privado.mkdir(parents=True, exist_ok=True)

    # 1. Particiones de SCAN-B
    cl = expression.clinica(cfg, "scanb")
    protocolo = protocolo_scanb(cfg, cl)
    tabla = cv.particiones(cl["paciente"], cl["os_evento"], protocolo, semilla)
    cv.comprobar(tabla)
    ruta = privado / "particiones_scanb.tsv"
    texto = tabla.to_csv(sep="\t", lineterminator="\n")
    if ruta.exists():
        if ruta.read_text(encoding="utf-8") != texto:
            raise ValueError(f"{ruta} existe y no coincide con las particiones que salen ahora")
        log.info("Particiones iguales a las guardadas")
    else:
        ruta.write_text(texto, encoding="utf-8", newline="")
        log.info("Particiones guardadas en %s", ruta)
    resumen = cv.resumen(tabla, cl["os_evento"], protocolo, cl["os_anos"])
    resumen.to_csv(informe / "particiones.tsv", sep="\t", index=False, lineterminator="\n")
    log.info("Pliegues externos:\n%s", resumen.to_string(index=False))

    # 2. Pacientes en riesgo a 5, 8 y 10 años
    filas = []
    for cohorte in expression.COHORTES:
        c = expression.clinica(cfg, cohorte)
        t = cv.en_riesgo(c["os_anos"], c["os_evento"])
        t.insert(0, "grupo", "todas")
        t.insert(0, "cohorte", expression.NOMBRES[cohorte])
        filas.append(t)
        if cohorte == "scanb":
            for nivel in pd.Series(protocolo).value_counts().index:
                m = protocolo == nivel
                t = cv.en_riesgo(c["os_anos"][m], c["os_evento"][m])
                t.insert(0, "grupo", f"protocolo {nivel}")
                t.insert(0, "cohorte", expression.NOMBRES[cohorte])
                filas.append(t)
    en_riesgo = pd.concat(filas, ignore_index=True)
    en_riesgo.to_csv(informe / "en_riesgo.tsv", sep="\t", index=False, lineterminator="\n")
    log.info("Pacientes en riesgo:\n%s", en_riesgo.to_string(index=False))


if __name__ == "__main__":
    main()
