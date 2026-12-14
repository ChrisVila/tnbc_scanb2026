"""Actividades de TF (R2) y sus dos controles, como transformadores de scikit-learn (#29).

    import tf_activity
    red = tf_activity.red_collectri(cfg)            # CollecTRI traducida, dianas en el universo
    r2 = tf_activity.ActividadTF(red).fit(x_train)  # guarda medias y DE de cada gen
    a = r2.transform(x_test)                        # z-score con las del ajuste + ULM

- ActividadTF: z-score por gen con la media y la DE del ajuste y ULM de decoupler
  2.2.0 con la red. Dentro de la CV de SCAN-B se ajusta en el pliegue de
  entrenamiento; en METABRIC y TCGA-BRCA, sobre la propia cohorte (plan, sección 2).
- barajar_red: control de regulones barajados. Permuta las etiquetas de los genes
  del universo, así que cada TF conserva su número de dianas, sus signos y sus
  solapamientos con los demás; solo cambia qué genes son.
- GenesVariables: control de expresión de igual dimensión. Los k genes de mayor
  varianza en el ajuste (k = TFs con al menos TMIN dianas), con su z-score.

En una cohorte externa, el plan estandariza con la media y la DE de esa cohorte, pero
las variables tienen que ser las del entrenamiento. reescalar(X) devuelve una copia
del transformador ajustado con el z-score rehecho sobre X y lo demás intacto: en
GenesVariables conserva los genes elegidos en SCAN-B.
"""

import copy

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

import data
import decoupler as dc
import expression
import genes

TMIN = 5   # dianas mínimas de cada TF dentro del universo común (plan, sección 3)
SIGNO_PMID = "PMID"   # signo decidido por la mayoría de las publicaciones (columna sign_decision)


def red_collectri(cfg, maps=None, solo_pmid=False):
    """CollecTRI con los símbolos traducidos (#24) y solo las dianas del universo común.

    Con solo_pmid=True se queda con las aristas cuyo signo viene de las publicaciones
    (sign_decision = PMID): la sensibilidad 8 del plan (v1.0.1, a partir del #29).
    """
    maps = maps or genes.hgnc_maps(data.hgnc(cfg))
    red, _ = genes.collectri_hgnc(data.collectri(cfg), maps)
    return filtrar_red(red, expression.universo(cfg), solo_pmid)


def filtrar_red(red, universo, solo_pmid=False):
    """Dianas del universo y, si se pide, solo aristas de signo PMID; columnas source, target y weight."""
    red = red[red["target"].isin(set(universo))]
    if solo_pmid:
        red = red[red["sign_decision"] == SIGNO_PMID]
    red = red[["source", "target", "weight"]]
    if red.duplicated(["source", "target"]).any():
        raise ValueError("La red tiene pares TF-diana repetidos")
    return red.reset_index(drop=True)


def tfs_validos(red, genes_matriz, tmin=TMIN):
    """TFs con al menos tmin dianas entre los genes de la matriz, en orden alfabético."""
    n = red[red["target"].isin(set(genes_matriz))].groupby("source").size()
    return sorted(n[n >= tmin].index)


def barajar_red(red, universo, semilla):
    """Red con las etiquetas de los genes del universo permutadas.

    Es una biyección sobre el universo aplicada a las dianas: cada TF conserva su
    número de dianas, sus pesos y sus solapamientos con los demás TFs. Los nombres
    de los TFs (source) no cambian, porque son las columnas de la representación.
    """
    universo = np.asarray(sorted(universo))
    permutado = np.random.default_rng(semilla).permutation(universo)
    mapa = dict(zip(universo, permutado))
    faltan = set(red["target"]) - set(mapa)
    if faltan:
        raise ValueError(f"{len(faltan)} dianas fuera del universo; filtra la red antes de barajarla")
    barajada = red.copy()
    barajada["target"] = barajada["target"].map(mapa)
    return barajada


class ActividadTF(BaseEstimator, TransformerMixin):
    """z-score por gen con las medias y DE del ajuste, y ULM de decoupler con la red.

    Los genes sin variación en el ajuste quedan en 0 y los ausentes también (media
    del ajuste). Todos los genes entran en el ULM, aunque sean 0 en todas las
    muestras, para que el universo sea el mismo en cualquier pliegue y cohorte.
    """

    def __init__(self, red, tmin=TMIN):
        self.red = red
        self.tmin = tmin

    def fit(self, X, y=None):
        if not isinstance(X, pd.DataFrame):
            raise TypeError("ActividadTF necesita un DataFrame con los genes como columnas")
        self.zscore_ = expression.ZScore(sustituir_nan=True).fit(X)
        self.tfs_ = tfs_validos(self.red, X.columns, self.tmin)
        self.n_features_in_ = X.shape[1]
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def transform(self, X):
        z = self.zscore_.transform(X)
        es, _ = dc.mt.ulm(z, self.red, tmin=self.tmin, empty=False)
        return es.reindex(columns=self.tfs_)

    def reescalar(self, X):
        """Copia con el z-score ajustado sobre X (cohorte externa) y los mismos TFs."""
        otro = copy.deepcopy(self)
        otro.zscore_ = expression.ZScore(sustituir_nan=True).fit(X[list(self.feature_names_in_)])
        return otro

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.tfs_, dtype=object)


class GenesVariables(BaseEstimator, TransformerMixin):
    """Los k genes de mayor varianza en el ajuste, con su z-score.

    La varianza se calcula en log2, antes de estandarizar, y solo con los datos del
    ajuste: dentro de la CV, con el pliegue de entrenamiento.
    """

    def __init__(self, k):
        self.k = k

    def fit(self, X, y=None):
        if not isinstance(X, pd.DataFrame):
            raise TypeError("GenesVariables necesita un DataFrame con los genes como columnas")
        varianza = X.var(axis=0, ddof=1).sort_values(ascending=False, kind="stable")
        self.genes_ = list(varianza.index[: self.k])
        self.zscore_ = expression.ZScore(sustituir_nan=True).fit(X[self.genes_])
        self.n_features_in_ = X.shape[1]
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def transform(self, X):
        return self.zscore_.transform(X[self.genes_])

    def reescalar(self, X):
        """Copia con el z-score ajustado sobre X (cohorte externa) y los genes del ajuste."""
        otro = copy.deepcopy(self)
        otro.zscore_ = expression.ZScore(sustituir_nan=True).fit(X[self.genes_])
        return otro

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.genes_, dtype=object)


def fuera_de_rango(referencia, externa):
    """Fracción de valores de cada variable por debajo y por encima del rango de la referencia."""
    minimo, maximo = referencia.min(), referencia.max()
    externa = externa[referencia.columns]
    abajo, arriba = (externa < minimo).mean(), (externa > maximo).mean()
    return pd.DataFrame({"por_debajo": abajo, "por_encima": arriba, "fuera": abajo + arriba})
