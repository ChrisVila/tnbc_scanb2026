"""Modelos de referencia: Cox con R0 y con R0 + PAM50 (#31).

    python tfm/src/build_reference.py cv
    python tfm/src/score_external.py --modelo tfm/01_discovery/private/modelos/cox_r0.joblib --cohorte metabric
    ...                                     (los dos modelos en METABRIC y en TCGA-BRCA)
    python tfm/src/build_reference.py externa

cv:
  - CV de SCAN-B con las particiones del #30. El Cox no tiene hiperparámetros, así
    que no hay pliegues internos: se ajusta en cada entrenamiento externo y se evalúa
    en su test.
  - Modelos finales con toda SCAN-B, contrastados con coxph de R y con cox.zph, y
    guardados con su SHA-256 (registro.guardar_modelo). Si ya existen, no se
    sobrescriben: se comprueba que el ajuste da los mismos coeficientes. Para si hay
    cambios sin commit, porque la ficha de cada modelo final apunta a su commit; por
    eso las tablas se escriben al final. Antes de puntuar con score_external.py, que
    también exige el árbol limpio, hay que hacer commit de esas tablas.
  Escribe 04_report/referencia_cv.tsv (media y DE de los 5 pliegues),
  referencia_cv_pliegues.tsv, referencia_coeficientes.tsv, referencia_cox_zph.tsv y
  modelos_finales.tsv.

externa (después de puntuar con score_external.py, que deja el registro):
  - Métricas en METABRIC y TCGA-BRCA con IC por bootstrap pareado: los mismos 1.000
    remuestreos para los dos modelos, con los índices guardados.
  - Potencia de la sección 7 del plan con el error estándar observado en METABRIC
    del C de Uno con tau = 10. El umbral de detección es el ΔC mínimo con la
    correlación de 0,8 (tabla_potencia).
  c_uno es el C de Uno con el tau de cada cohorte (5 años en SCAN-B y TCGA-BRCA, 10 en
  METABRIC); c_uno_5a y c_uno_10a, a los dos horizontes, para la brecha de
  generalización y la sensibilidad 2.
  Escribe 04_report/referencia_externa.tsv y potencia.tsv.
"""

import argparse
import logging
from importlib.metadata import version

import joblib
import numpy as np
import pandas as pd

import cox_ref
import cv
import expression
import metrics
import preprocess
import registro
import score_external
from config import load_config, log_versions

log = logging.getLogger("tfm")

MODELOS = {"cox_r0": ("R0", False), "cox_r0_pam50": ("R0 + PAM50", True)}
EXTERNAS = ("metabric", "tcga_brca")
METRICAS = ["c_uno", "c_uno_5a", "c_uno_10a", "c_harrell", "auc_5a", "brier_integrado"]
RHO_PLAN = (0.8, 0.9)   # correlación entre los C de los dos modelos que supone el plan (sección 7)


def carpeta_modelos(cfg):
    return cfg["paths"]["discovery"] / "private" / "modelos"


def ruta_modelo(cfg, nombre):
    return carpeta_modelos(cfg) / f"{nombre}.joblib"


def evaluar(modelo, x, y, cohorte):
    """Métricas del plan de un pipeline de referencia en un conjunto."""
    return metrics.metricas(y, modelo.predict(x), cohorte,
                            superv=lambda tiempos: cox_ref.supervivencia(modelo, x, tiempos))


def validacion_cruzada(x, y, particiones):
    filas = []
    for nombre, (representacion, pam50) in MODELOS.items():
        for k, entrenamiento, test in cv.pliegues_externos(particiones):
            modelo = cox_ref.modelo_referencia(pam50).fit(x.iloc[entrenamiento], y[entrenamiento])
            filas.append({"modelo": representacion, "pliegue": k,
                          **evaluar(modelo, x.iloc[test], y[test], "scanb")})
        log.info("%s: CV hecha", representacion)
    pliegues = pd.DataFrame(filas)
    resumen = []
    for representacion, g in pliegues.groupby("modelo", sort=False):
        r = metrics.resumen_cv(g[METRICAS].to_dict("records"))
        resumen.append(r.rename_axis("metrica").reset_index().assign(modelo=representacion))
    resumen = pd.concat(resumen)[["modelo", "metrica", "media", "de", "pliegues"]]
    return pliegues, resumen


def modelos_finales(cfg, x, y):
    """Ajusta, contrasta con R y guarda (o comprueba) los dos modelos finales."""
    coeficientes, zph, fichas = [], [], []
    privado = cfg["paths"]["discovery"] / "private" / "r"
    for nombre, (representacion, pam50) in MODELOS.items():
        modelo = cox_ref.modelo_referencia(pam50).fit(x, y)
        coef_r, tabla_zph, versiones_r = cox_ref.contrastar_con_r(cox_ref.diseno(modelo, x, y), privado, nombre)
        tabla = cox_ref.comparar_coeficientes(modelo, coef_r)
        log.info("%s: coeficientes de lifelines y R iguales hasta %.1e (%s, survival %s)", representacion,
                 tabla["dif_coef"].max(), versiones_r.get("R"), versiones_r.get("survival"))
        coeficientes.append(tabla.assign(modelo=representacion))
        zph.append(tabla_zph.assign(modelo=representacion))
        ruta = ruta_modelo(cfg, nombre)
        if ruta.exists():
            guardado, ficha = registro.cargar_modelo(ruta)
            if not np.allclose(guardado.named_steps["modelo"].coef_, modelo.named_steps["modelo"].coef_,
                               rtol=0, atol=1e-10):
                raise ValueError(f"{ruta} existe y no coincide con el ajuste de ahora")
            log.info("%s: modelo final igual al guardado (%s)", representacion, ficha["modelo_sha256"][:12])
        else:
            metadatos = {"modelo": "Cox sin penalizar de lifelines", "familia": "cox",
                         "representacion": representacion,
                         "semillas": {}, "hiperparametros": {},
                         "nota": "El Cox no tiene hiperparámetros ni partes aleatorias",
                         "versiones": {"lifelines": version("lifelines"), "scikit-learn": version("scikit-learn"),
                                       "scikit-survival": version("scikit-survival"), **versiones_r}}
            registro.guardar_modelo(modelo, ruta, metadatos, datos={"x": x, "y": y})
            ficha = registro.cargar_modelo(ruta)[1]
            log.info("%s: modelo final guardado (%s)", representacion, ficha["modelo_sha256"][:12])
        fichas.append({"modelo": representacion, "fichero": ruta.name, "sha256": ficha["modelo_sha256"],
                       "commit": ficha["commit"], "cambios_sin_commit": ficha["cambios_sin_commit"]})
    columnas = ["modelo", "variable", "coef", "ee", "hr", "hr_ic_inf", "hr_ic_sup", "p", "coef_r", "ee_r", "dif_coef"]
    return (pd.concat(coeficientes)[columnas], pd.concat(zph)[["modelo", "variable", "chisq", "df", "p"]],
            pd.DataFrame(fichas))


def puntuaciones(cfg, nombre, cohorte, pacientes):
    """Riesgo y supervivencia de la puntuación definitiva (no exploratoria) de un modelo en una cohorte."""
    ficha = registro.cargar_modelo(ruta_modelo(cfg, nombre))[1]
    if not registro.ya_puntuado(score_external.ruta_registro(cfg), ficha, cohorte):
        raise ValueError(f"{nombre} no tiene una puntuación definitiva en {cohorte}: usa score_external.py")
    tabla = pd.read_parquet(cfg["paths"]["external_val"] / "private" / f"puntuaciones_{nombre}_{cohorte}.parquet")
    if list(tabla.index) != list(pacientes):
        raise ValueError(f"Las puntuaciones de {nombre} en {cohorte} no siguen el orden de la clínica")
    columnas = [c for c in tabla.columns if c.startswith("s_")]
    tiempos = np.array([float(c[2:]) for c in columnas])
    return tabla["riesgo"].to_numpy(), tabla[columnas].to_numpy(), tiempos


def metricas_fijas(y, riesgo, superv, tiempos, cohorte):
    """Métricas del plan con la supervivencia ya calculada en la rejilla del Brier."""
    rejilla = metrics.rejilla_brier(y, metrics.BRIER_HASTA[cohorte])
    if len(rejilla) != len(tiempos) or not np.allclose(rejilla, tiempos, atol=1e-4):
        raise ValueError("La supervivencia guardada no está en la rejilla del Brier")
    return metrics.metricas(y, riesgo, cohorte, superv=lambda t: superv)


def evaluacion_externa(cfg):
    semilla = cfg["seeds"]["reproducibility"]
    filas, potencia = [], None
    for cohorte in EXTERNAS:
        x, y = preprocess.datos_modelo(cfg, cohorte, genes=False)
        datos = {nombre: puntuaciones(cfg, nombre, cohorte, x.index) for nombre in MODELOS}
        indices = metrics.indices_guardados(cfg["paths"]["external_val"] / "private" / f"bootstrap_{cohorte}.npy",
                                            len(y), semilla)
        estimas = {n: metricas_fijas(y, r, s, t, cohorte) for n, (r, s, t) in datos.items()}
        remuestreos = {n: pd.DataFrame([metricas_fijas(y[i], r[i], s[i], t, cohorte) for i in indices])
                       for n, (r, s, t) in datos.items()}
        joblib.dump(remuestreos, cfg["paths"]["external_val"] / "private" / f"bootstrap_metricas_{cohorte}.joblib")
        a, b = "cox_r0_pam50", "cox_r0"
        for metrica in METRICAS:
            for nombre, (representacion, _) in MODELOS.items():
                lo, hi = metrics.ic_percentil(remuestreos[nombre][metrica])
                filas.append({"cohorte": expression.NOMBRES[cohorte], "modelo": representacion, "metrica": metrica,
                              "estimacion": estimas[nombre][metrica], "ic_inf": lo, "ic_sup": hi,
                              "ee_bootstrap": remuestreos[nombre][metrica].std(ddof=1)})
            dif = remuestreos[a][metrica] - remuestreos[b][metrica]
            lo, hi = metrics.ic_percentil(dif)
            filas.append({"cohorte": expression.NOMBRES[cohorte], "modelo": "R0 + PAM50 menos R0", "metrica": metrica,
                          "estimacion": estimas[a][metrica] - estimas[b][metrica], "ic_inf": lo, "ic_sup": hi,
                          "ee_bootstrap": dif.std(ddof=1)})
        if cohorte == "metabric":
            ca, cb = remuestreos[a]["c_uno"], remuestreos[b]["c_uno"]
            ee = float(np.mean([ca.std(ddof=1), cb.std(ddof=1)]))
            rho = float(np.corrcoef(ca, cb)[0, 1])
            potencia = tabla_potencia(ee, rho)
            log.info("METABRIC: EE del C de Uno %.4f, correlación R0 / R0 + PAM50 %.3f", ee, rho)
        log.info("%s: evaluación externa hecha", expression.NOMBRES[cohorte])
    return pd.DataFrame(filas), potencia


def tabla_potencia(ee, rho_observada):
    """ΔC mínimo detectable en METABRIC con el EE bootstrap del C de Uno (plan, sección 7).

    El umbral de detección es el ΔC mínimo con RHO_PLAN[0] = 0,8, el extremo conservador
    de la correlación que supone el plan, fijado en el #31 antes de puntuar R1 y R2. La
    correlación observada entre R0 y R0 + PAM50 se da como dato, pero no vale para el ΔC
    principal: esos dos modelos solo se diferencian en los cuatro indicadores del PAM50.
    """
    filas = []
    for fuente, r, uso in [("correlación supuesta en el plan", RHO_PLAN[0], "umbral de detección"),
                           ("correlación supuesta en el plan", RHO_PLAN[1], "referencia"),
                           ("correlación observada entre R0 y R0 + PAM50", rho_observada,
                            "no aplicable al ΔC principal")]:
        ee_dif = metrics.ee_pareado(ee, ee, r)
        filas.append({"fuente": fuente, "ee_c_uno": ee, "rho": r, "ee_diferencia": ee_dif,
                      "delta_minimo": metrics.delta_minimo(ee_dif), "uso": uso})
    return pd.DataFrame(filas)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("paso", choices=["cv", "externa"])
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    cfg = load_config()
    log_versions(cfg)
    informe = cfg["paths"]["report"]
    if args.paso == "cv":
        if registro.commit_actual()[1]:
            raise RuntimeError("Hay cambios sin commit: haz commit antes de entrenar los modelos finales")
        x, y = preprocess.datos_modelo(cfg, "scanb", genes=False)
        particiones = cv.cargar(cv.ruta_particiones(cfg), x.index)
        pliegues, resumen = validacion_cruzada(x, y, particiones)
        coeficientes, zph, fichas = modelos_finales(cfg, x, y)
        pliegues.to_csv(informe / "referencia_cv_pliegues.tsv", sep="\t", index=False, lineterminator="\n")
        resumen.to_csv(informe / "referencia_cv.tsv", sep="\t", index=False, lineterminator="\n")
        coeficientes.to_csv(informe / "referencia_coeficientes.tsv", sep="\t", index=False, lineterminator="\n")
        zph.to_csv(informe / "referencia_cox_zph.tsv", sep="\t", index=False, lineterminator="\n")
        fichas.to_csv(informe / "modelos_finales.tsv", sep="\t", index=False, lineterminator="\n")
    else:
        externa, potencia = evaluacion_externa(cfg)
        externa.to_csv(informe / "referencia_externa.tsv", sep="\t", index=False, lineterminator="\n")
        potencia.to_csv(informe / "potencia.tsv", sep="\t", index=False, lineterminator="\n")


if __name__ == "__main__":
    main()
