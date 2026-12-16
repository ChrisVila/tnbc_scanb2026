"""Elastic-net Cox con R1, R2 y los controles en la CV de SCAN-B (#32).

    python tfm/src/build_coxnet.py cv --representacion R1 [--pliegue 1] [--procesos 18]
    python tfm/src/build_coxnet.py finales --representacion R1 [--procesos 30]
    python tfm/src/build_coxnet.py tarea 7 --procesos 18      # una tarea del array de Slurm
    python tfm/src/build_coxnet.py tareas                     # lista de tareas del array
    python tfm/src/build_coxnet.py informe

Representaciones: R1, R2, Genes variables y R2 barajada 1 a 5 (coxnet.representaciones).
Sin --representacion, todas, una detrás de otra; sin --pliegue, los 5 pliegues externos.
--procesos: ajustes de Coxnet a la vez, repartidos entre las combinaciones de l1_ratio y
pliegue de validación (coxnet.seleccionar). En el CESGA, coxnet.sbatch lanza cada
representación y pliegue externo como una tarea de un array (tarea N).

cv:
  - CV anidada de SCAN-B con las particiones del #30: en cada pliegue externo se eligen
    l1_ratio y alpha con los 3 pliegues internos (coxnet.seleccionar), se ajusta el
    modelo en el entrenamiento externo y se evalúa en su test.
  - Guarda en 02_internal_val/private/coxnet/cv_<representación>_p<k>.joblib (fuera de
    git) las métricas y la elección del pliegue, el C de cada alpha en cada pliegue
    interno y el riesgo de cada paciente en su pliegue de test.
finales:
  - Elige l1_ratio y alpha en toda SCAN-B con los 5 pliegues externos como pliegues de
    validación, ajusta el modelo con toda SCAN-B y lo guarda con su SHA-256
    (registro.guardar_modelo) en 01_discovery/private/modelos/. No se puntúa fuera: eso
    abre el Sprint 3. Si el modelo ya existe, no se sobrescribe: se comprueba que el
    ajuste da los mismos coeficientes.
  cv y finales paran si hay cambios sin commit, porque los resultados y la ficha de cada
  modelo apuntan a su commit.
informe:
  Junta lo anterior en 04_report/: coxnet_cv.tsv (media y DE de los 5 pliegues, con R0
  y R0 + PAM50 de referencia_cv.tsv y el resumen de las cinco redes barajadas),
  coxnet_cv_pliegues.tsv (métricas, l1_ratio y alpha de cada pliegue externo),
  coxnet_hiperparametros.tsv (elección de cada pliegue y de los modelos finales),
  coxnet_coeficientes.tsv (variables con coeficiente distinto de 0 en los modelos
  finales) y coxnet_modelos_finales.tsv (hash y commit).
"""

import argparse
import logging
import re
from importlib.metadata import version

import joblib
import numpy as np
import pandas as pd

import coxnet
import cv
import expression
import metrics
import preprocess
import registro
from config import load_config, log_versions

log = logging.getLogger("tfm")

METRICAS = ["c_uno", "c_uno_5a", "c_uno_10a", "c_harrell", "auc_5a", "brier_integrado"]
COLUMNAS_ELECCION = ["l1_ratio", "alpha", "indice", "longitud_camino", "camino_cortado", "c_uno_validacion",
                     "l1_en_borde", "alpha_en_borde", "ampliaciones"]
N_PLIEGUES = cv.N_EXTERNOS


def nombre_fichero(representacion):
    """'R2 barajada 3' -> 'r2_barajada_3'."""
    return re.sub(r"[^a-z0-9]+", "_", representacion.lower()).strip("_")


def carpeta_cv(cfg):
    return cfg["paths"]["internal_val"] / "private" / "coxnet"


def ruta_modelo(cfg, representacion):
    return cfg["paths"]["discovery"] / "private" / "modelos" / f"coxnet_{nombre_fichero(representacion)}.joblib"


def evaluar(modelo, x, y, cohorte="scanb"):
    return metrics.metricas(y, modelo.predict(x), cohorte, superv=lambda t: coxnet.supervivencia(modelo, x, t))


def pliegue_externo(x, y, particiones, k, entrenamiento, test, rep, genes, procesos=1):
    """Elección en los internos, ajuste en el entrenamiento externo y métricas en el test."""
    internos = [(tr, va) for _, tr, va in cv.pliegues_internos(particiones, k)]
    eleccion, curvas = coxnet.seleccionar(x, y, entrenamiento, internos, rep, genes, procesos=procesos)
    modelo = coxnet.modelo(rep, eleccion, genes).fit(x.iloc[entrenamiento], y[entrenamiento])
    final = modelo.named_steps["modelo"]
    fila = {"modelo": rep.nombre, "pliegue": k, **evaluar(modelo, x.iloc[test], y[test]),
            **{c: eleccion[c] for c in COLUMNAS_ELECCION}, "n_moleculares": final.n_moleculares(),
            "avisos_convergencia": final.avisos_convergencia_}
    riesgo = pd.DataFrame({"modelo": rep.nombre, "pliegue": k, "riesgo": modelo.predict(x.iloc[test])},
                          index=x.index[test])
    log.info("%s, pliegue %d: l1_ratio %g, alpha %.4g (%d de %d), %d variables, C de Uno %.3f", rep.nombre, k,
             eleccion["l1_ratio"], eleccion["alpha"], eleccion["indice"] + 1, eleccion["longitud_camino"],
             fila["n_moleculares"], fila["c_uno"])
    return fila, curvas.assign(modelo=rep.nombre, externo=k), riesgo


def ruta_cv(cfg, representacion, k):
    return carpeta_cv(cfg) / f"cv_{nombre_fichero(representacion)}_p{k}.joblib"


def validacion_cruzada(cfg, x, y, particiones, rep, genes, pliegues=None, procesos=1):
    """Pliegues externos de la CV de una representación (todos si pliegues es None), uno a uno."""
    commit = registro.commit_actual()
    carpeta_cv(cfg).mkdir(parents=True, exist_ok=True)
    for k, tr, te in cv.pliegues_externos(particiones):
        if pliegues is not None and k not in pliegues:
            continue
        fila, curvas, riesgo = pliegue_externo(x, y, particiones, k, tr, te, rep, genes, procesos)
        joblib.dump({"pliegue": fila, "curvas": curvas, "riesgo": riesgo, "commit": commit[0],
                     "cambios_sin_commit": commit[1]}, ruta_cv(cfg, rep.nombre, k))
        log.info("%s: pliegue %d hecho", rep.nombre, k)


def modelo_final(cfg, x, y, particiones, rep, genes, procesos=1):
    """Elige con los 5 pliegues externos, ajusta con toda SCAN-B y guarda (o comprueba) el modelo."""
    todos = np.arange(len(y))
    externos = [(tr, te) for _, tr, te in cv.pliegues_externos(particiones)]
    eleccion, curvas = coxnet.seleccionar(x, y, todos, externos, rep, genes, procesos=procesos)
    modelo = coxnet.modelo(rep, eleccion, genes).fit(x, y)
    final = modelo.named_steps["modelo"]
    ruta = ruta_modelo(cfg, rep.nombre)
    if ruta.exists():
        guardado, ficha = registro.cargar_modelo(ruta)
        if not np.allclose(guardado.named_steps["modelo"].coef_, final.coef_, rtol=0, atol=1e-10):
            raise ValueError(f"{ruta} existe y no coincide con el ajuste de ahora")
        log.info("%s: modelo final igual al guardado (%s)", rep.nombre, ficha["modelo_sha256"][:12])
    else:
        hiper = {"l1_ratio": eleccion["l1_ratio"], "alpha": eleccion["alpha"],
                 "indice_alpha": eleccion["indice"], "longitud_camino": eleccion["longitud_camino"],
                 "l1_ratios": list(coxnet.L1_RATIOS), "ampliaciones_camino": eleccion["ampliaciones"],
                 "origen": ("build_coxnet.py finales: media más alta del C de Uno con tau = 5 años en los 5 "
                            "pliegues externos de SCAN-B como validación (particiones del #30, semilla "
                            f"{cfg['seeds']['reproducibility']}); camino de alpha de Coxnet sobre toda SCAN-B")}
        metadatos = {"modelo": "Elastic-net Cox (CoxnetSurvivalAnalysis) con la clínica sin penalizar",
                     "familia": "coxnet", "representacion": rep.nombre, "descripcion": rep.descripcion,
                     "semillas": rep.semillas, "hiperparametros": hiper,
                     "versiones": {"scikit-survival": version("scikit-survival"),
                                   "scikit-learn": version("scikit-learn"), "decoupler": version("decoupler")}}
        registro.guardar_modelo(modelo, ruta, metadatos, datos={"x": x, "y": y})
        ficha = registro.cargar_modelo(ruta)[1]
        log.info("%s: modelo final guardado (%s)", rep.nombre, ficha["modelo_sha256"][:12])
    resultado = {"eleccion": {"modelo": rep.nombre, "pliegue": "toda SCAN-B",
                              **{c: eleccion[c] for c in COLUMNAS_ELECCION},
                              "n_moleculares": final.n_moleculares(),
                              "avisos_convergencia": final.avisos_convergencia_},
                 "curvas": curvas.assign(modelo=rep.nombre, externo="toda SCAN-B"),
                 "coeficientes": final.coeficientes().rename_axis("variable").reset_index().assign(modelo=rep.nombre),
                 "ficha": {"modelo": rep.nombre, "fichero": ruta.name, "sha256": ficha["modelo_sha256"],
                           "commit": ficha["commit"], "cambios_sin_commit": ficha["cambios_sin_commit"]}}
    carpeta_cv(cfg).mkdir(parents=True, exist_ok=True)
    joblib.dump(resultado, carpeta_cv(cfg) / f"final_{nombre_fichero(rep.nombre)}.joblib")
    return resultado


def resumen_cv(pliegues):
    filas = []
    for representacion, g in pliegues.groupby("modelo", sort=False):
        r = metrics.resumen_cv(g[METRICAS].to_dict("records"))
        filas.append(r.rename_axis("metrica").reset_index().assign(modelo=representacion))
    return pd.concat(filas)[["modelo", "metrica", "media", "de", "pliegues"]]


def resumen_barajadas(resumen):
    """Media y DE (ddof = 1) de las medias de CV de las cinco redes barajadas (plan, sección 3)."""
    b = resumen[resumen["modelo"].str.startswith("R2 barajada ")]
    if b.empty:
        return b
    t = b.groupby("metrica", sort=False)["media"].agg(media="mean", de=lambda v: v.std(ddof=1), pliegues="count")
    # aquí pliegues es el número de redes, cada una con la media de sus 5 pliegues
    return t.reset_index().assign(modelo="R2 barajada (media y DE de las 5 redes)")[
        ["modelo", "metrica", "media", "de", "pliegues"]]


def informe(cfg, nombres):
    carpeta, salida = carpeta_cv(cfg), cfg["paths"]["report"]
    cvs = {}
    for n in nombres:
        rutas = [ruta_cv(cfg, n, k) for k in range(1, N_PLIEGUES + 1)]
        if all(r.exists() for r in rutas):
            partes = [joblib.load(r) for r in rutas]
            cvs[n] = {"pliegues": pd.DataFrame([p["pliegue"] for p in partes]),
                      "cambios_sin_commit": any(p["cambios_sin_commit"] for p in partes)}
    finales = {n: joblib.load(carpeta / f"final_{nombre_fichero(n)}.joblib") for n in nombres
               if (carpeta / f"final_{nombre_fichero(n)}.joblib").exists()}
    sucios = [n for n, r in cvs.items() if r["cambios_sin_commit"]] + \
             [n for n, r in finales.items() if r["ficha"]["cambios_sin_commit"]]
    if sucios:
        raise RuntimeError(f"Resultados hechos con cambios sin commit: {sucios}")
    faltan = [n for n in nombres if n not in cvs or n not in finales]
    if faltan:
        log.warning("Faltan resultados de %s", faltan)
    pliegues = pd.concat([r["pliegues"] for r in cvs.values()], ignore_index=True)
    resumen = resumen_cv(pliegues)
    referencia = pd.read_csv(salida / "referencia_cv.tsv", sep="\t")
    barajadas = resumen_barajadas(resumen)
    tabla = pd.concat([referencia, resumen, barajadas], ignore_index=True)
    tabla.to_csv(salida / "coxnet_cv.tsv", sep="\t", index=False, lineterminator="\n")
    pliegues.to_csv(salida / "coxnet_cv_pliegues.tsv", sep="\t", index=False, lineterminator="\n")
    eleccion = pd.concat([pliegues[["modelo", "pliegue", *COLUMNAS_ELECCION, "n_moleculares", "avisos_convergencia"]],
                          pd.DataFrame([r["eleccion"] for r in finales.values()])], ignore_index=True)
    eleccion.to_csv(salida / "coxnet_hiperparametros.tsv", sep="\t", index=False, lineterminator="\n")
    if finales:
        coef = pd.concat([r["coeficientes"] for r in finales.values()], ignore_index=True)
        coef = coef[coef["coef"] != 0][["modelo", "variable", "coef"]]
        coef.to_csv(salida / "coxnet_coeficientes.tsv", sep="\t", index=False, lineterminator="\n")
        pd.DataFrame([r["ficha"] for r in finales.values()]).to_csv(
            salida / "coxnet_modelos_finales.tsv", sep="\t", index=False, lineterminator="\n")
    log.info("CV:\n%s", tabla[tabla["metrica"] == "c_uno"].to_string(index=False))


def tareas(nombres):
    """Tareas del array de Slurm: cada representación y pliegue externo, y después cada modelo final."""
    return ([("cv", n, k) for n in nombres for k in range(1, N_PLIEGUES + 1)] +
            [("finales", n, None) for n in nombres])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("paso", choices=["cv", "finales", "tarea", "tareas", "informe"])
    parser.add_argument("indice", nargs="?", type=int, help="número de tarea (paso tarea)")
    parser.add_argument("--representacion", action="append", help="una o varias; por defecto, todas")
    parser.add_argument("--pliegue", type=int, action="append", help="pliegues externos (paso cv); por defecto, los 5")
    parser.add_argument("--procesos", type=int, default=1, help="ajustes de Coxnet a la vez")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cfg = load_config()
    genes = expression.universo(cfg)
    reps = coxnet.representaciones(cfg, genes)
    nombres = args.representacion or list(reps)
    desconocidas = set(nombres) - set(reps)
    if desconocidas:
        raise ValueError(f"Representaciones desconocidas: {sorted(desconocidas)}; hay {list(reps)}")
    lista = tareas(nombres)
    if args.paso == "tareas":
        for i, (paso, nombre, k) in enumerate(lista):
            print(i, paso, nombre, "" if k is None else k, sep="\t")
        return
    log_versions(cfg)
    if args.paso == "informe":
        informe(cfg, nombres)
        return
    if args.paso == "tarea":
        if args.indice is None or not 0 <= args.indice < len(lista):
            raise ValueError(f"Indica un número de tarea entre 0 y {len(lista) - 1} (ver el paso tareas)")
        paso, nombre, k = lista[args.indice]
        log.info("Tarea %d: %s, %s%s", args.indice, paso, nombre, "" if k is None else f", pliegue {k}")
        nombres, pliegues = [nombre], (None if k is None else [k])
    else:
        paso, pliegues = args.paso, args.pliegue
    if registro.commit_actual()[1]:
        raise RuntimeError("Hay cambios sin commit: haz commit antes de la CV y de los modelos finales")
    x, y = preprocess.datos_modelo(cfg, "scanb")
    particiones = cv.cargar(cv.ruta_particiones(cfg), x.index)
    for nombre in nombres:
        if paso == "cv":
            validacion_cruzada(cfg, x, y, particiones, reps[nombre], genes, pliegues, args.procesos)
        else:
            modelo_final(cfg, x, y, particiones, reps[nombre], genes, args.procesos)


if __name__ == "__main__":
    main()
