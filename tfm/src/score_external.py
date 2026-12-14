"""Puntúa un modelo final en una cohorte externa, una sola vez (#30, plan, sección 5).

    python tfm/src/score_external.py --modelo <ruta.joblib> --cohorte metabric
    python tfm/src/score_external.py --modelo <ruta.joblib> --cohorte metabric --exploratorio

Comprueba el SHA-256 del modelo con su ficha, para si ya hay una puntuación
definitiva en esa cohorte del modelo o de otro de su familia, representación y
semillas (salvo --exploratorio) y, si no es exploratoria, si hay cambios sin commit,
porque el registro tiene que apuntar al código que se usó. Los cambios del propio
registro no cuentan, para poder puntuar varios modelos seguidos y hacer commit del
registro después. Estandariza la parte molecular con la propia cohorte
(preprocess.para_externa), calcula el riesgo de cada paciente y, si el modelo da
funciones de supervivencia, la supervivencia en una rejilla mensual.

Escribe:
  - 03_external_val/private/puntuaciones_<modelo>_<cohorte>.parquet (por paciente,
    fuera de git); las exploratorias llevan _exploratorio_<fecha> y no se sobrescriben.
  - 03_external_val/registro_puntuaciones.tsv (va al repo): fecha, hash, familia,
    representación y semillas del modelo, cohorte, commit y si es exploratoria.
"""

import argparse
import logging
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

import metrics
import preprocess
import registro
from config import load_config, log_versions

log = logging.getLogger("tfm")
EXTERNAS = ("metabric", "tcga_brca")


def ruta_registro(cfg):
    return cfg["paths"]["external_val"] / "registro_puntuaciones.tsv"


def da_supervivencia(modelo):
    """True si el estimador final puede dar funciones de supervivencia.

    scikit-survival añade predict_survival_function a todos los Pipeline, así que se
    mira el estimador final; Coxnet solo las da si se ajustó con fit_baseline_model=True.
    """
    final = modelo.steps[-1][1] if hasattr(modelo, "steps") else modelo
    return hasattr(final, "predict_survival_function") and getattr(final, "fit_baseline_model", True)


def puntuar(ruta_modelo, x, cohorte, carpeta, ruta_reg, exploratorio=False, commit=None, repo=None):
    """Puntúa x con el modelo, guarda las puntuaciones y anota el registro. Devuelve la ruta."""
    if cohorte not in EXTERNAS:
        raise ValueError(f"{cohorte} no es una cohorte externa {EXTERNAS}")
    modelo, ficha = registro.cargar_modelo(ruta_modelo)
    registro.reservar(ruta_reg, ficha, cohorte, exploratorio)
    # los cambios del propio registro no cuentan: así se puntúan varios modelos seguidos
    commit = commit if commit is not None else registro.commit_actual(repo, ignorar=[ruta_reg])
    if not exploratorio and commit[1]:
        raise RuntimeError("Hay cambios sin commit: haz commit antes de una puntuación que no es exploratoria")
    nombre = Path(ruta_modelo).stem
    sufijo = "_exploratorio_" + datetime.now().strftime("%Y%m%d-%H%M%S") if exploratorio else ""
    salida = Path(carpeta) / f"puntuaciones_{nombre}_{cohorte}{sufijo}.parquet"
    if salida.exists():
        raise FileExistsError(f"{salida} ya existe")

    externo = preprocess.para_externa(modelo, x)
    tabla = pd.DataFrame({"riesgo": np.asarray(externo.predict(x), dtype=float)}, index=x.index)
    if da_supervivencia(externo):
        tiempos = np.arange(1, int(round(metrics.BRIER_HASTA[cohorte] * 12)) + 1) / 12
        funciones = externo.predict_survival_function(x)
        superv = np.vstack([f(tiempos) for f in funciones])
        for j, t in enumerate(tiempos):
            tabla[f"s_{t:.4f}"] = superv[:, j]
    salida.parent.mkdir(parents=True, exist_ok=True)
    tabla.to_parquet(salida)
    registro.anotar(ruta_reg, ficha, cohorte, modelo=nombre, exploratorio=exploratorio, commit=commit)
    log.info("%s en %s: %d pacientes puntuadas%s -> %s", nombre, cohorte, len(tabla),
             " (exploratoria)" if exploratorio else "", salida)
    return salida


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--modelo", required=True, type=Path)
    parser.add_argument("--cohorte", required=True, choices=EXTERNAS)
    parser.add_argument("--exploratorio", action="store_true",
                        help="permite volver a puntuar; la salida y el registro quedan marcados")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    cfg = load_config()
    log_versions(cfg)
    x, _ = preprocess.datos_modelo(cfg, args.cohorte)
    puntuar(args.modelo, x, args.cohorte, cfg["paths"]["external_val"] / "private", ruta_registro(cfg),
            exploratorio=args.exploratorio)


if __name__ == "__main__":
    main()
