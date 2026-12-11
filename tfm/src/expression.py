"""Expresión sobre el universo común y estandarización por cohorte (#28).

Cada cohorte se queda con los genes del universo común (#24) y con las pacientes
de la unidad de análisis (#25), en el mismo orden que su tabla clínica:

    import expression
    x = expression.cargar(cfg, "metabric")        # pacientes x genes, log2
    z = expression.ZScore().fit_transform(x)       # z-score por gen

Las matrices en log2 se guardan en 01_discovery/private/ como caché, porque
leerlas desde los snapshots (más de mil ficheros en TCGA-BRCA) es lento.

El z-score no se guarda: se ajusta donde se usa. En METABRIC y TCGA-BRCA se ajusta
sobre la propia cohorte, que es la armonización que fija el plan; dentro de la CV
de SCAN-B, sobre el pliegue de entrenamiento, y el de test se estandariza con esas
medias y desviaciones.
"""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

import genes

COHORTES = ["scanb", "metabric", "tcga_brca"]
NOMBRES = {"scanb": "SCAN-B", "metabric": "METABRIC", "tcga_brca": "TCGA-BRCA"}


def universo(cfg):
    """Símbolos del universo común, en orden alfabético."""
    ruta = cfg["paths"]["discovery"] / "genes" / "universo_comun.txt"
    return ruta.read_text(encoding="utf-8").split()


def clinica(cfg, cohorte):
    """Tabla clínica armonizada de la cohorte (salida de build_clinical.py)."""
    ruta = cfg["paths"]["discovery"] / "private" / f"clinica_{cohorte}.tsv"
    if not ruta.is_file():
        raise FileNotFoundError(f"Falta {ruta}. Ejecuta antes: python tfm/src/build_clinical.py")
    return pd.read_csv(ruta, sep="\t")


def _cache(cfg, cohorte):
    return cfg["paths"]["discovery"] / "private" / f"expresion_universo_{cohorte}.parquet"


def expresion_universo(cfg, cohorte, maps=None):
    """Pacientes x genes del universo común, en log2, en el orden de la tabla clínica.

    En TCGA-BRCA la columna de expresión es el fichero del GDC elegido en el #25,
    porque hay muestras con dos ficheros.
    """
    cl = clinica(cfg, cohorte)
    por_simbolo, _, _ = genes.expression_hgnc(cfg, cohorte, maps, tcga_por_fichero=True)
    columna = "fichero" if cohorte == "tcga_brca" else "muestra"
    ids = cl[columna].astype(str)
    faltan = set(ids) - set(por_simbolo.columns)
    if faltan:
        raise KeyError(f"{cohorte}: {len(faltan)} pacientes sin expresión, por ejemplo {sorted(faltan)[:3]}")
    x = por_simbolo.loc[universo(cfg), ids.to_numpy()].T
    x.index = pd.Index(cl["paciente"].astype(str), name="paciente")
    x.columns.name = "gen"
    return x.astype("float32")


def guardar(cfg, cohorte, x):
    ruta = _cache(cfg, cohorte)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    x.to_parquet(ruta)
    return ruta


def cargar(cfg, cohorte):
    """Matriz en log2 sobre el universo común, desde la caché de build_platform_map.py."""
    ruta = _cache(cfg, cohorte)
    if not ruta.is_file():
        raise FileNotFoundError(f"Falta {ruta}. Ejecuta antes: python tfm/src/build_platform_map.py")
    x = pd.read_parquet(ruta)
    pacientes = clinica(cfg, cohorte)["paciente"].astype(str).to_numpy()
    if not np.array_equal(x.index.to_numpy(), pacientes):
        raise ValueError(f"{ruta} no tiene las pacientes de la clínica actual. Vuelve a generarla.")
    return x


class ZScore(BaseEstimator, TransformerMixin):
    """z-score por gen con la media y la desviación típica del ajuste.

    Un gen sin variación en el ajuste queda en 0 en lugar de dividir por 0. Los
    valores ausentes se conservan; si sustituir_nan=True pasan a 0, que es la media
    del ajuste.
    """

    def __init__(self, sustituir_nan=False):
        self.sustituir_nan = sustituir_nan

    def fit(self, X, y=None):
        valores = np.asarray(X, dtype=float)
        self.media_ = np.nanmean(valores, axis=0)
        de = np.nanstd(valores, axis=0, ddof=1)
        self.constantes_ = ~(de > 0)
        self.de_ = np.where(self.constantes_, 1.0, de)
        self.n_features_in_ = valores.shape[1]
        if isinstance(X, pd.DataFrame):
            self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def transform(self, X):
        valores = np.asarray(X, dtype=float)
        if valores.shape[1] != self.n_features_in_:
            raise ValueError(f"{valores.shape[1]} genes y el ajuste tenía {self.n_features_in_}")
        if isinstance(X, pd.DataFrame) and hasattr(self, "feature_names_in_"):
            if not np.array_equal(np.asarray(X.columns, dtype=object), self.feature_names_in_):
                raise ValueError("Los genes no coinciden con los del ajuste")
        z = (valores - self.media_) / self.de_
        z[:, self.constantes_] = 0.0
        if self.sustituir_nan:
            z = np.nan_to_num(z, nan=0.0)
        if isinstance(X, pd.DataFrame):
            return pd.DataFrame(z, index=X.index, columns=X.columns)
        return z

    def get_feature_names_out(self, input_features=None):
        return getattr(self, "feature_names_in_", input_features)
