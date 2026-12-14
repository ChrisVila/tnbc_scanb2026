"""Entradas de los modelos, ajustadas siempre dentro del pliegue de entrenamiento (#30).

    import preprocess
    x, y = preprocess.datos_modelo(cfg, "scanb")           # clínica + genes, y respuesta
    r2 = preprocess.entradas(genes=universo, molecular=tf_activity.ActividadTF(red))
    modelo = Pipeline([("entradas", r2), ("modelo", CoxnetSurvivalAnalysis(...))])
    modelo.fit(x.iloc[entrenamiento], y[entrenamiento])
    externo = preprocess.para_externa(modelo, x_metabric)   # z-score con la propia cohorte

Todo lo que aprende de los datos está dentro del pipeline: la imputación y la
codificación de la clínica, el z-score de los genes, los genes más variables y el
z-score de las variables moleculares. Al ajustar el pipeline en un pliegue, todo se
ajusta solo con ese pliegue.

En una cohorte externa, la clínica se imputa y codifica con lo aprendido en SCAN-B,
pero la parte molecular se estandariza con la propia cohorte (plan, secciones 2 y 3):
para_externa devuelve una copia del modelo con esos z-score rehechos sobre ella, y las
variables (genes elegidos, TFs) y los coeficientes intactos.
"""

import copy

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

import expression
import metrics

# Covariables principales del plan (sección 2), PAM50 y las de la sensibilidad 4
PRINCIPALES = ["edad", "t_cat", "ganglios", "er", "her2"]
SUBTIPO = ["pam50"]
EXTRA = ["grado", "quimio", "endocrina"]

# Niveles de cada covariable categórica; el primero es la referencia y no lleva columna
NIVELES = {
    "t_cat": ["T1", "T2", "T3"],
    "ganglios": ["N0", "N+"],
    "er": ["Negativo", "Positivo"],
    "her2": ["Negativo", "Positivo"],
    "pam50": ["LumA", "LumB", "Her2", "Basal", "Normal"],
    "grado": ["1", "2", "3"],
    "quimio": ["No", "Sí"],
    "endocrina": ["No", "Sí"],
}


def _categorica(serie, variable):
    if variable == "grado":
        return serie.map(lambda v: None if pd.isna(v) else str(int(v)))
    return serie.astype(object).where(serie.notna(), None)


class Clinica(BaseEstimator, TransformerMixin):
    """Imputación y codificación de la clínica, aprendidas en el ajuste.

    - Edad (tramo de 5 años, como número): ausentes con la mediana del ajuste y
      z-score con su media y DE.
    - Categóricas: ausentes con la clase más frecuente del ajuste y una columna 0/1
      por nivel salvo la referencia (T1, N0, ER-, HER2-, LumA, grado 1, sin quimio,
      sin endocrina). Un nivel que no está en NIVELES para el proceso.
    """

    def __init__(self, pam50=False, extra=False):
        self.pam50 = pam50
        self.extra = extra

    def columnas(self):
        return PRINCIPALES + (SUBTIPO if self.pam50 else []) + (EXTRA if self.extra else [])

    def _comprobar(self, X):
        faltan = [c for c in self.columnas() if c not in X.columns]
        if faltan:
            raise KeyError(f"Faltan columnas clínicas: {faltan}")
        for variable in self.columnas():
            if variable == "edad":
                continue
            valores = set(_categorica(X[variable], variable).dropna())
            raros = valores - set(NIVELES[variable])
            if raros:
                raise ValueError(f"{variable}: niveles no previstos {sorted(raros)}")

    def fit(self, X, y=None):
        self._comprobar(X)
        edad = pd.to_numeric(X["edad"], errors="coerce")
        self.mediana_edad_ = float(edad.median())
        edad = edad.fillna(self.mediana_edad_)
        de = float(edad.std(ddof=1)) if len(edad) > 1 else 0.0
        self.media_edad_, self.de_edad_ = float(edad.mean()), de if de > 0 else 1.0
        self.moda_ = {}
        for variable in self.columnas():
            if variable == "edad":
                continue
            cuenta = _categorica(X[variable], variable).value_counts()
            if cuenta.empty:
                raise ValueError(f"{variable}: sin ningún valor en el ajuste")
            # la más frecuente; si empatan, la primera en NIVELES
            maximo = cuenta.max()
            self.moda_[variable] = next(n for n in NIVELES[variable] if cuenta.get(n, 0) == maximo)
        self.feature_names_out_ = np.asarray(self._nombres(), dtype=object)
        return self

    def _nombres(self):
        nombres = []
        for variable in self.columnas():
            if variable == "edad":
                nombres.append("edad")
            else:
                nombres += [f"{variable}_{nivel}" for nivel in NIVELES[variable][1:]]
        return nombres

    def transform(self, X):
        self._comprobar(X)
        salida = {}
        edad = pd.to_numeric(X["edad"], errors="coerce").fillna(self.mediana_edad_)
        salida["edad"] = (edad.to_numpy(dtype=float) - self.media_edad_) / self.de_edad_
        for variable in self.columnas():
            if variable == "edad":
                continue
            valores = _categorica(X[variable], variable).fillna(self.moda_[variable]).to_numpy()
            for nivel in NIVELES[variable][1:]:
                salida[f"{variable}_{nivel}"] = (valores == nivel).astype(float)
        return pd.DataFrame(salida, index=X.index)[list(self.feature_names_out_)]

    def get_feature_names_out(self, input_features=None):
        return self.feature_names_out_


def entradas(genes=None, molecular=None, pam50=False, extra=False):
    """Transformador de las entradas de un modelo.

    - Sin genes: solo clínica (R0, o R0 + PAM50 con pam50=True).
    - Con genes y sin molecular: R1, el z-score de todos los genes.
    - Con genes y molecular (ActividadTF, GenesVariables...): esa representación y
      luego el z-score de sus variables, de modo que las entradas moleculares quedan
      estandarizadas (plan, sección 3).
    """
    clinica = Clinica(pam50=pam50, extra=extra)
    partes = [("clinica", clinica, clinica.columnas())]
    if genes is not None:
        pasos = ([("representacion", molecular)] if molecular is not None else [])
        pasos.append(("escala", expression.ZScore(sustituir_nan=True)))
        partes.append(("molecular", Pipeline(pasos), list(genes)))
    ct = ColumnTransformer(partes, remainder="drop", verbose_feature_names_out=False)
    return ct.set_output(transform="pandas")


def _entradas(modelo):
    if isinstance(modelo, ColumnTransformer):
        return modelo
    if isinstance(modelo, Pipeline) and isinstance(modelo.steps[0][1], ColumnTransformer):
        return modelo.steps[0][1]
    raise TypeError("Se esperaba un ColumnTransformer de entradas() o un Pipeline que empiece por él")


def factor_penalizacion(modelo):
    """0 para las columnas clínicas y 1 para las moleculares, en el orden de salida."""
    ct = _entradas(modelo)
    clinicas = set(ct.named_transformers_["clinica"].get_feature_names_out())
    return np.array([0.0 if n in clinicas else 1.0 for n in ct.get_feature_names_out()])


def penalizacion(n_molecular, pam50=False, extra=False):
    """penalty_factor de Coxnet antes de ajustar: 0 para la clínica y 1 para las n variables moleculares."""
    n_clinicas = len(Clinica(pam50=pam50, extra=extra)._nombres())
    return np.concatenate([np.zeros(n_clinicas), np.ones(n_molecular)])


def para_externa(modelo, X):
    """Copia del modelo ajustado con la parte molecular estandarizada sobre la cohorte X.

    La clínica, las variables elegidas y el modelo final no cambian. Cada paso molecular
    con reescalar(X) se sustituye por su copia reescalada, y el z-score final se rehace
    con las variables que salen de los pasos anteriores en X.
    """
    copia = copy.deepcopy(modelo)
    ct = _entradas(copia)
    for i, (nombre, transformador, columnas) in enumerate(ct.transformers_):
        if nombre != "molecular":
            continue
        actual = X[columnas]
        nuevos = []
        for paso, t in transformador.steps:
            if hasattr(t, "reescalar"):
                t = t.reescalar(actual)
            elif isinstance(t, expression.ZScore):
                t = expression.ZScore(sustituir_nan=t.sustituir_nan).fit(actual)
            else:
                raise TypeError(f"No sé reescalar el paso {paso} ({type(t).__name__})")
            nuevos.append((paso, t))
            actual = t.transform(actual)
        transformador.steps = nuevos
        ct.transformers_[i] = (nombre, transformador, columnas)
    return copia


def datos_modelo(cfg, cohorte, genes=True):
    """Clínica (y genes del universo) de una cohorte, y su respuesta de supervivencia global a 10 años."""
    cl = expression.clinica(cfg, cohorte).set_index("paciente")
    x = cl[PRINCIPALES + SUBTIPO + EXTRA]
    if genes:
        g = expression.cargar(cfg, cohorte)
        if not g.index.equals(x.index):
            raise ValueError(f"{cohorte}: la expresión y la clínica no tienen las mismas pacientes en el mismo orden")
        x = pd.concat([x, g], axis=1)
    return x, metrics.respuesta(cl["os_evento"], cl["os_anos"])
