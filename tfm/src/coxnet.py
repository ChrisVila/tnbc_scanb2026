"""Elastic-net Cox con R1, R2 y los controles en la CV de SCAN-B (#32, plan, secciones 3 a 5).

    import coxnet
    rep = coxnet.representaciones(cfg)["R2"]                 # cómo se construyen sus entradas
    eleccion, curvas = coxnet.seleccionar(x, y, entrenamiento, pliegues, rep, genes, procesos=6)
    modelo = coxnet.modelo(rep, eleccion, genes).fit(x.iloc[entrenamiento], y[entrenamiento])
    riesgo = modelo.predict(x.iloc[test])                    # con el alpha elegido
    s = coxnet.supervivencia(modelo, x.iloc[test], tiempos)  # pacientes x tiempos

CoxnetSurvivalAnalysis de scikit-survival con la clínica sin penalizar (penalty_factor 0)
y las variables moleculares con penalty_factor 1 (plan, sección 4).

Elección de hiperparámetros (plan, secciones 4 y 5):
  - l1_ratio en L1_RATIOS, una rejilla fija, y alpha en el camino que da Coxnet sobre el conjunto en el
    que se elige (el entrenamiento de un pliegue externo o toda SCAN-B): N_ALPHAS
    valores en escala logarítmica desde el alpha que deja a cero todas las variables
    moleculares, con el alpha_min_ratio por defecto de scikit-survival (0,01 si hay
    más variables que pacientes, como en R1, y 0,0001 si no). Coxnet corta el camino
    antes si el ajuste deja de cambiar.
  - En cada pliegue de validación se ajusta con ese mismo camino y se calcula el C de
    Uno con tau = 5 años para cada alpha. Se elige la pareja (l1_ratio, alpha) con la
    media más alta sobre los pliegues; si empatan, la de alpha más alto (el modelo más
    penalizado) y después la de l1_ratio más bajo.
  - Borde de la rejilla (plan, sección 4): si gana el alpha más bajo de un camino que
    no se cortó, el camino se alarga AMPLIAR_ALPHA valores más, hasta un alpha diez
    veces menor, y se repite. El alpha más alto del camino no se amplía: con un alpha
    mayor el modelo es el mismo, solo con la clínica. l1_ratio no se amplía: está
    acotado (0 < l1_ratio <= 1) y la rejilla ya llega a 1 (lasso) y a 0,01, que se
    acepta aunque gane en el borde (#32, plan v1.0.2).
  - Las combinaciones de l1_ratio y pliegue de validación se reparten entre procesos
    con joblib (procesos); Coxnet trabaja en un solo hilo.

Dentro de la CV, el preprocesado de cada representación se ajusta en el pliegue de
entrenamiento (preprocess.entradas). Los modelos son Pipeline de preprocess.entradas
y CoxnetElegido, que guarda el camino entero y predice con el alpha elegido, así que
score_external.py y preprocess.para_externa los tratan como al resto.
"""

import logging
import warnings
from dataclasses import dataclass, field

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.exceptions import ConvergenceWarning
from sklearn.pipeline import Pipeline
from sksurv.linear_model import CoxnetSurvivalAnalysis

import expression
import metrics
import preprocess
import tf_activity

log = logging.getLogger("tfm")

# Rejilla de l1_ratio (plan, sección 4, v1.0.2). La del plan v1.0 era {0,1, 0,5, 0,9}.
# Origen de la ampliación: build_coxnet.pliegue_externo en el pliegue externo 1 de SCAN-B,
# solo con su entrenamiento (media del C de Uno con tau = 5 en sus 3 pliegues internos),
# antes de ver ningún test (#32). Con la rejilla del plan ganaba 0,1 en R1, R2 y genes
# variables; al ampliar ganó 0,05 en R1 y 0,01 en R2 y genes variables. El C cambia como
# mucho 0,0034 entre l1_ratio en R2 y genes variables, y 0,0004 en R1 entre 0,05 y 0,9
# (0,010 menos con 0,01). Se fija esta rejilla para todas las representaciones, pliegues
# y modelos finales, sin ampliarla más: 0,01 es el límite inferior y se acepta aunque
# gane en el borde (acordado en el #32). Con 1 no se probó ninguna representación.
L1_RATIOS = (0.01, 0.05, 0.1, 0.5, 0.9, 1.0)
N_ALPHAS = 100                                # valor por defecto de scikit-survival
AMPLIAR_ALPHA = 50                            # valores que se añaden al final del camino si gana el último
MAX_AMPLIACIONES = 10
TAU_ELECCION = metrics.TAU["scanb"]           # C de Uno con tau = 5 años (plan, sección 5, v1.0.1)


@dataclass
class Representacion:
    """Cómo se construyen las entradas de una representación y qué va en su ficha."""
    nombre: str
    molecular: object = None                  # None: R1 (todos los genes); si no, un transformador sin ajustar
    semillas: dict = field(default_factory=dict)
    descripcion: str = ""

    def entradas(self, genes):
        molecular = None if self.molecular is None else clone(self.molecular)
        return preprocess.entradas(genes=genes, molecular=molecular)


def representaciones(cfg, universo=None, red=None):
    """R1, R2 y los controles del #29, con el nombre completo que va al registro (#31)."""
    universo = universo if universo is not None else expression.universo(cfg)
    red = red if red is not None else tf_activity.red_collectri(cfg)
    k = len(tf_activity.tfs_validos(red, universo))
    reps = {
        "R1": Representacion("R1", None, descripcion=f"expresión de los {len(universo)} genes del universo común"),
        "R2": Representacion("R2", tf_activity.ActividadTF(red),
                             descripcion=f"actividades de los {k} TFs de CollecTRI con al menos 5 dianas (ULM)"),
        "Genes variables": Representacion("Genes variables", tf_activity.GenesVariables(k),
                                          descripcion=f"los {k} genes más variables del entrenamiento"),
    }
    for i, semilla in enumerate(cfg["seeds"]["shuffled_regulons"], start=1):
        nombre = f"R2 barajada {i}"
        reps[nombre] = Representacion(nombre, tf_activity.ActividadTF(tf_activity.barajar_red(red, universo, semilla)),
                                      semillas={"regulones_barajados": semilla},
                                      descripcion=f"R2 con las dianas permutadas (semilla {semilla})")
    return reps


def _coxnet(l1_ratio, clinicas, columnas, alphas=None, baseline=False):
    clinicas = set(clinicas)
    factor = np.array([0.0 if c in clinicas else 1.0 for c in columnas])
    if factor.sum() == 0:
        raise ValueError("No hay variables moleculares que penalizar")
    return CoxnetSurvivalAnalysis(l1_ratio=l1_ratio, alphas=alphas, n_alphas=N_ALPHAS, penalty_factor=factor,
                                  fit_baseline_model=baseline)


def _ajustar(estimador, X, y):
    """Ajusta y devuelve cuántos avisos de convergencia dio Coxnet."""
    with warnings.catch_warnings(record=True) as avisos:
        warnings.simplefilter("always", ConvergenceWarning)
        estimador.fit(X, y)
    return sum(issubclass(a.category, ConvergenceWarning) for a in avisos)


class CoxnetElegido(BaseEstimator):
    """Coxnet ajustado con todo el camino de alpha que predice con el alpha elegido.

    clinicas: nombres de las columnas clínicas, que van sin penalizar. alphas: el camino
    de la elección. alpha: el elegido, que tiene que estar en el camino.
    """

    fit_baseline_model = True   # da funciones de supervivencia (score_external.da_supervivencia)

    def __init__(self, l1_ratio=0.5, alphas=None, alpha=None, clinicas=()):
        self.l1_ratio = l1_ratio
        self.alphas = alphas
        self.alpha = alpha
        self.clinicas = clinicas

    def fit(self, X, y):
        X = pd.DataFrame(X)
        faltan = set(self.clinicas) - set(X.columns)
        if faltan:
            raise KeyError(f"Faltan columnas clínicas: {sorted(faltan)}")
        if self.alphas is None or self.alpha is None:
            raise ValueError("CoxnetElegido necesita el camino de alpha y el alpha elegido")
        self.coxnet_ = _coxnet(self.l1_ratio, self.clinicas, X.columns, alphas=np.asarray(self.alphas, dtype=float),
                               baseline=True)
        self.avisos_convergencia_ = _ajustar(self.coxnet_, X.to_numpy(dtype=float), y)
        cerca = np.flatnonzero(np.isclose(self.alpha, self.coxnet_.alphas_, rtol=1e-12, atol=0))
        if cerca.size == 0:
            raise ValueError(f"El alpha elegido {self.alpha} no está en el camino ajustado")
        self.indice_ = int(cerca[0])
        self.alpha_ = float(self.coxnet_.alphas_[self.indice_])
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.coef_ = self.coxnet_.coef_[:, self.indice_].copy()
        return self

    def _x(self, X):
        return pd.DataFrame(X)[list(self.feature_names_in_)].to_numpy(dtype=float)

    def predict(self, X):
        """Riesgo (predictor lineal) con el alpha elegido: más alto, más riesgo."""
        return self.coxnet_.predict(self._x(X), alpha=self.alpha_)

    def predict_survival_function(self, X, return_array=False):
        return self.coxnet_.predict_survival_function(self._x(X), alpha=self.alpha_, return_array=return_array)

    def coeficientes(self):
        """Coeficientes con el alpha elegido, con el nombre de cada variable."""
        return pd.Series(self.coef_, index=self.feature_names_in_, name="coef")

    def n_moleculares(self):
        """Variables moleculares con coeficiente distinto de 0."""
        c = self.coeficientes()
        return int((c[~c.index.isin(set(self.clinicas))] != 0).sum())


def clinicas():
    """Columnas clínicas de R0 que salen de preprocess.entradas (sin PAM50)."""
    return tuple(preprocess.Clinica()._nombres())


def modelo(rep, eleccion, genes):
    """Pipeline sin ajustar de una representación con la (l1_ratio, alpha) elegida."""
    return Pipeline([("entradas", rep.entradas(genes)),
                     ("modelo", CoxnetElegido(l1_ratio=eleccion["l1_ratio"], alphas=eleccion["camino"],
                                              alpha=eleccion["alpha"], clinicas=clinicas()))])


def supervivencia(modelo, X, tiempos):
    """Supervivencia de un pipeline de elastic-net (pacientes x tiempos)."""
    funciones = modelo.predict_survival_function(X)
    return np.vstack([f(np.asarray(tiempos, dtype=float)) for f in funciones])


def _camino(xe, y, l1_ratio, columnas, alphas=None):
    """Camino de alpha que ajusta Coxnet sobre xe (array) y si lo cortó antes de llegar al final.

    Sin alphas, el camino por defecto de N_ALPHAS valores; con alphas, ese camino.
    """
    m = _coxnet(l1_ratio, clinicas(), columnas, alphas=alphas)
    _ajustar(m, xe, y)
    pedidos = N_ALPHAS if alphas is None else len(alphas)
    return m.alphas_.copy(), len(m.alphas_) < pedidos


def _alargar(camino):
    """El camino con AMPLIAR_ALPHA valores más, siguiendo la escala logarítmica hasta un alpha diez veces menor."""
    nuevos = camino[-1] * np.logspace(0, -1, AMPLIAR_ALPHA + 1)[1:]
    return np.concatenate([camino, nuevos])


def _curva(xt, yt, xv, yv, columnas, l1_ratio, camino, pliegue):
    """C de Uno (tau = 5) de cada alpha del camino en un pliegue de validación."""
    m = _coxnet(l1_ratio, clinicas(), columnas, alphas=camino)
    avisos = _ajustar(m, xt, yt)
    filas = []
    for i, a in enumerate(camino):
        # si Coxnet cortó el camino antes, predict usa el último alpha ajustado
        filas.append({"l1_ratio": l1_ratio, "indice": i, "alpha": a, "pliegue": pliegue,
                      "c_uno": metrics.c_uno(yv, m.predict(xv, alpha=a), TAU_ELECCION),
                      "camino_ajustado": len(m.alphas_), "avisos_convergencia": avisos})
    return filas


class _Pliegues:
    """Entradas de cada pliegue de validación, ajustadas en su entrenamiento, para no rehacerlas.

    Se guardan como arrays: joblib los pasa a los procesos como memmap, sin copiarlos.
    """

    def __init__(self, x, y, pliegues, rep, genes):
        self.datos, self.columnas = [], None
        for entrenamiento, validacion in pliegues:
            e = rep.entradas(genes).fit(x.iloc[entrenamiento])
            xt = e.transform(x.iloc[entrenamiento])
            self.columnas = list(xt.columns)
            self.datos.append((xt.to_numpy(dtype=float), y[entrenamiento],
                               e.transform(x.iloc[validacion]).to_numpy(dtype=float), y[validacion]))

    def curvas(self, caminos, procesos=1):
        """Filas del C de cada alpha para cada (l1_ratio, camino) de caminos y cada pliegue."""
        tareas = [(l1, j) for l1 in caminos for j in range(len(self.datos))]
        salidas = _paralelo(procesos, [(_curva, (*self.datos[j], self.columnas, l1, caminos[l1], j + 1))
                                       for l1, j in tareas])
        return [f for filas in salidas for f in filas]


def _paralelo(procesos, tareas):
    """Ejecuta (función, argumentos) en procesos con joblib; con 1, en este proceso."""
    if procesos <= 1 or len(tareas) <= 1:
        return [f(*args) for f, args in tareas]
    return joblib.Parallel(n_jobs=min(procesos, len(tareas)))(joblib.delayed(f)(*args) for f, args in tareas)


def seleccionar(x, y, entrenamiento, pliegues, rep, genes, l1_ratios=L1_RATIOS, procesos=1):
    """Elige l1_ratio y alpha con la media del C de Uno (tau = 5) en los pliegues de validación.

    entrenamiento: posiciones del conjunto en el que se elige; de ahí sale el camino de
    alpha. pliegues: lista de (posiciones de entrenamiento, posiciones de validación),
    todas dentro de entrenamiento. procesos: cuántos ajustes de Coxnet a la vez. Devuelve
    la elección (l1_ratio, alpha, su índice, el camino, la media del C, si quedó en un
    borde y cuántas veces se alargó el camino) y la tabla con el C de cada alpha en cada
    pliegue.
    """
    todas = set(map(int, entrenamiento))
    for tr, va in pliegues:
        if not (set(map(int, tr)) | set(map(int, va))) <= todas or set(map(int, tr)) & set(map(int, va)):
            raise ValueError("Los pliegues de validación tienen que estar dentro del entrenamiento y separados")
    e = rep.entradas(genes).fit(x.iloc[entrenamiento])
    xe = e.transform(x.iloc[entrenamiento])
    columnas, ye, xe = list(xe.columns), y[entrenamiento], xe.to_numpy(dtype=float)
    datos = _Pliegues(x, y, pliegues, rep, genes)
    l1_ratios = tuple(sorted(l1_ratios))
    caminos = dict(zip(l1_ratios, _paralelo(procesos, [(_camino, (xe, ye, l1, columnas)) for l1 in l1_ratios])))
    cortados = {l1: c for l1, (_, c) in caminos.items()}
    caminos = {l1: camino for l1, (camino, _) in caminos.items()}
    filas = datos.curvas(caminos, procesos)
    ampliaciones = 0
    while True:
        curvas = pd.DataFrame(filas)
        media = curvas.groupby(["l1_ratio", "indice"], as_index=False).agg(alpha=("alpha", "first"),
                                                                           c_uno=("c_uno", "mean"))
        # el más alto; si empatan, alpha más alto (índice más bajo) y l1_ratio más bajo
        media = media.sort_values(["c_uno", "indice", "l1_ratio"], ascending=[False, True, True], kind="stable")
        mejor = media.iloc[0]
        l1, indice = float(mejor["l1_ratio"]), int(mejor["indice"])
        camino = caminos[l1]
        if indice < len(camino) - 1 or cortados[l1]:
            break
        ampliaciones += 1
        if ampliaciones > MAX_AMPLIACIONES:
            raise RuntimeError(f"{rep.nombre}: el camino se ha alargado {MAX_AMPLIACIONES} veces "
                               "y sigue ganando el último alpha")
        log.info("%s: gana el último alpha con l1_ratio %g; alargo el camino", rep.nombre, l1)
        caminos[l1], cortados[l1] = _camino(xe, ye, l1, columnas, alphas=_alargar(camino))
        filas = [f for f in filas if f["l1_ratio"] != l1] + datos.curvas({l1: caminos[l1]}, procesos)
    camino = caminos[l1]
    eleccion = {"l1_ratio": l1, "alpha": float(camino[indice]), "indice": indice, "camino": camino,
                "longitud_camino": len(camino), "camino_cortado": cortados[l1],
                "c_uno_validacion": float(mejor["c_uno"]),
                "l1_en_borde": l1 in (l1_ratios[0], l1_ratios[-1]), "alpha_en_borde": indice in (0, len(camino) - 1),
                "ampliaciones": ampliaciones}
    return eleccion, pd.DataFrame(filas)
