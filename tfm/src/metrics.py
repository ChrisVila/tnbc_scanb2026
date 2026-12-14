"""Métricas de supervivencia y bootstrap pareado (#30, plan, sección 6).

    import metrics
    y = metrics.respuesta(evento, tiempo)
    m = metrics.metricas(y, riesgo, "metabric", superv=modelo_superv)
    idx = metrics.indices_bootstrap(len(y), semilla=cfg["seeds"]["reproducibility"])
    b = metrics.bootstrap_pareado(idx, lambda i: metrics.c_uno(y[i], ra[i], 10),
                                       lambda i: metrics.c_uno(y[i], rb[i], 10))

Las funciones de scikit-survival que estiman la distribución de la censura la sacan
del argumento survival_train. Aquí se les pasa siempre el conjunto que se evalúa (la
cohorte externa, el pliegue de test o el remuestreo bootstrap), nunca SCAN-B, porque
la censura es lo que más cambia entre cohortes.

Contraste con R (tests/test_metricas_r.py). Sin tiempos empatados, el C de Harrell, el
AUC y el Brier coinciden con survival, timeROC y riskRegression hasta 1e-10, y el C de
Uno con survC1 hasta 1e-6. Cuando una muerte cae el mismo día que una o más censuras,
scikit-survival la pesa con la censura estimada en ese día, G(T), y esos paquetes con
la de justo antes, G(T-), como en Uno y en Graf. Se deja la de scikit-survival. En las
cohortes, contando muertes antes de los 10 años, quedan empatadas con alguna censura
376 de 997 muertes en SCAN-B, 41 de 760 en METABRIC y 44 de 138 en TCGA-BRCA, y su
peso 1/G sube como mucho un 1,25 %, un 0,18 % y un 0,74 %.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sksurv.metrics import brier_score, concordance_index_censored, concordance_index_ipcw, cumulative_dynamic_auc
from sksurv.util import Surv

# Horizonte del C de Uno, tiempo del AUC y final del Brier integrado, en años (plan, sección 6).
# SCAN-B y TCGA-BRCA usan tau = 5 porque a 10 años queda en riesgo una parte pequeña de las
# pacientes y la G de la censura es baja (0,14 y 0,07); METABRIC, tau = 10 (G 0,81). La
# brecha de generalización (H3) usa el C a 5 años en las tres cohortes y la sensibilidad 2,
# el otro horizonte (#30).
TAU = {"scanb": 5.0, "metabric": 10.0, "tcga_brca": 5.0}
HORIZONTES = (5.0, 10.0)
T_AUC = 5.0
BRIER_HASTA = {"scanb": 5.0, "metabric": 8.0, "tcga_brca": 5.0}
MESES_ANO = 12                 # rejilla mensual del Brier: k / 12 años
N_BOOTSTRAP = 1000


def respuesta(evento, tiempo):
    """Array estructurado de scikit-survival (evento, tiempo)."""
    return Surv.from_arrays(np.asarray(evento).astype(bool), np.asarray(tiempo, dtype=float),
                            name_event="evento", name_time="tiempo")


def _partes(y):
    nombres = y.dtype.names
    return y[nombres[0]].astype(bool), y[nombres[1]].astype(float)


def c_uno(y, riesgo, tau):
    """C de Uno truncado en tau, con la censura estimada en el propio conjunto evaluado."""
    return float(concordance_index_ipcw(y, y, np.asarray(riesgo, dtype=float), tau=tau)[0])


def c_harrell(y, riesgo):
    evento, tiempo = _partes(y)
    return float(concordance_index_censored(evento, tiempo, np.asarray(riesgo, dtype=float))[0])


def auc_tiempo(y, riesgo, t=T_AUC):
    """AUC acumulado/dinámico en t, con la censura estimada en el propio conjunto evaluado."""
    auc, _ = cumulative_dynamic_auc(y, y, np.asarray(riesgo, dtype=float), [t])
    return float(auc[0])


def rejilla_brier(y, hasta, por_ano=MESES_ANO):
    """Tiempos mensuales del Brier integrado: de 1 mes a `hasta`, iguales en todos los conjuntos.

    Para si el seguimiento del conjunto evaluado no llega más allá de `hasta`.
    """
    _, tiempo = _partes(y)
    if tiempo.max() <= hasta:
        raise ValueError(f"El seguimiento acaba en {tiempo.max():.2f} años y el Brier llega a {hasta}")
    # k / 12 y no k * (1/12): así un tiempo de k meses (meses / 12, o días / 365,25 cuando
    # caen en un mes exacto) es el mismo número que el punto de la rejilla
    return np.arange(1, int(round(hasta * por_ano)) + 1) / por_ano


def brier_mensual(y, probabilidades, tiempos):
    """Brier en cada tiempo, con la censura estimada en el propio conjunto evaluado.

    scikit-survival no admite tiempos anteriores al primer tiempo observado. Antes de
    él nadie ha muerto ni se ha censurado (G = 1), así que el Brier es exactamente la
    media de (1 - S(t))²; desde él se usa brier_score de scikit-survival.
    """
    _, tiempo = _partes(y)
    tiempos = np.asarray(tiempos, dtype=float)
    antes = tiempos < tiempo.min()
    brier = np.empty(len(tiempos))
    brier[antes] = np.mean((1.0 - probabilidades[:, antes]) ** 2, axis=0)
    if (~antes).any():
        _, brier[~antes] = brier_score(y, y, probabilidades[:, ~antes], tiempos[~antes])
    return brier


def brier_integrado(y, superv, hasta):
    """Brier integrado de 1 mes a `hasta`, mes a mes (regla del trapecio, dividido por la longitud).

    superv(tiempos) devuelve la probabilidad de supervivencia de cada paciente en
    cada tiempo (pacientes x tiempos).
    """
    tiempos = rejilla_brier(y, hasta)
    probabilidades = np.asarray(superv(tiempos), dtype=float)
    if probabilidades.shape != (len(y), len(tiempos)):
        raise ValueError(f"superv devolvió {probabilidades.shape} y se esperaba {(len(y), len(tiempos))}")
    brier = brier_mensual(y, probabilidades, tiempos)
    return float(np.trapezoid(brier, tiempos) / (tiempos[-1] - tiempos[0]))


def metricas(y, riesgo, cohorte, superv=None):
    """Métricas del plan para un conjunto evaluado: C de Uno, C de Harrell, AUC a 5 años y Brier integrado.

    c_uno es el C de Uno con el tau de la cohorte (TAU). c_uno_5a y c_uno_10a son el C
    de Uno a 5 y a 10 años, para la brecha de generalización (siempre a 5) y para la
    sensibilidad 2 (el otro horizonte). El Brier solo se calcula si se da superv
    (función de supervivencia del modelo).
    """
    m = {"c_uno": c_uno(y, riesgo, TAU[cohorte])}
    m.update({f"c_uno_{h:g}a": c_uno(y, riesgo, h) for h in HORIZONTES})
    m.update({"c_harrell": c_harrell(y, riesgo), "auc_5a": auc_tiempo(y, riesgo, T_AUC)})
    if superv is not None:
        m["brier_integrado"] = brier_integrado(y, superv, BRIER_HASTA[cohorte])
    return m


def indices_bootstrap(n, semilla, b=N_BOOTSTRAP):
    """b remuestreos con reemplazo de n pacientes (b x n), siempre los mismos con la misma semilla."""
    return np.random.default_rng(semilla).integers(0, n, size=(b, n), dtype=np.int32)


def indices_guardados(ruta, n, semilla, b=N_BOOTSTRAP):
    """Índices del bootstrap guardados en ruta (.npy): los crea la primera vez y, después,
    los carga y para si no coinciden con los que da la semilla."""
    ruta = Path(ruta)
    indices = indices_bootstrap(n, semilla, b)
    if ruta.exists():
        guardados = np.load(ruta)
        if not np.array_equal(guardados, indices):
            raise ValueError(f"{ruta} no coincide con los índices de la semilla {semilla}")
        return guardados
    ruta.parent.mkdir(parents=True, exist_ok=True)
    np.save(ruta, indices)
    return indices


def bootstrap_pareado(indices, metrica_a, metrica_b):
    """Métrica de dos modelos sobre los mismos remuestreos, y su diferencia (a - b)."""
    filas = [(metrica_a(i), metrica_b(i)) for i in indices]
    tabla = pd.DataFrame(filas, columns=["a", "b"])
    tabla["diferencia"] = tabla["a"] - tabla["b"]
    return tabla


def ic_percentil(valores, nivel=0.95):
    """Intervalo de confianza por percentiles del bootstrap."""
    alfa = (1 - nivel) / 2
    valores = np.asarray(valores, dtype=float)
    return float(np.quantile(valores, alfa)), float(np.quantile(valores, 1 - alfa))


def ee_pareado(ee_a, ee_b, rho):
    """Error estándar de la diferencia entre dos métricas con correlación rho."""
    return float(np.sqrt(ee_a ** 2 + ee_b ** 2 - 2 * rho * ee_a * ee_b))


def delta_minimo(ee_diferencia, alfa=0.05, potencia=0.8):
    """Diferencia mínima detectable con un contraste bilateral (plan, sección 7)."""
    from scipy.stats import norm
    return float((norm.ppf(1 - alfa / 2) + norm.ppf(potencia)) * ee_diferencia)


def resumen_cv(por_pliegue):
    """Media y DE (ddof = 1) de cada métrica sobre los pliegues externos."""
    tabla = pd.DataFrame(por_pliegue)
    return pd.DataFrame({"media": tabla.mean(), "de": tabla.std(ddof=1), "pliegues": tabla.count()})
