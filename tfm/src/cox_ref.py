"""Modelos de Cox de referencia con R0 y R0 + PAM50 (#31, plan, secciones 3 y 4).

    import cox_ref
    modelo = cox_ref.modelo_referencia(pam50=False)        # entradas clínicas + Cox de lifelines
    modelo.fit(x.iloc[entrenamiento], y[entrenamiento])
    riesgo = modelo.predict(x.iloc[test])                  # log del hazard parcial
    s = cox_ref.supervivencia(modelo, x.iloc[test], tiempos)   # pacientes x tiempos

El Cox no tiene penalización ni hiperparámetros (plan, sección 4). Se ajusta con
lifelines, que trata los empates con el método de Efron como coxph de R, y va dentro del mismo pipeline que el
resto de modelos, así que la imputación y la codificación de la clínica se aprenden en
el pliegue de entrenamiento (#30). La función de supervivencia de cada paciente es la
basal de lifelines (Breslow, escalonada) elevada a su hazard parcial,
S(t) = S0(t) ^ exp((x - media) · beta). Entre dos tiempos de la basal se toma el valor
del anterior; lifelines, si se le piden tiempos, interpola entre ellos.

En R, cox_ref.R ajusta coxph sobre la misma matriz de diseño para contrastar los
coeficientes y comprueba la proporcionalidad con cox.zph (plan, sección 10).
"""

import glob
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter
from sklearn.base import BaseEstimator
from sklearn.pipeline import Pipeline
from sksurv.functions import StepFunction

import preprocess

TIEMPO, EVENTO = "_tiempo", "_evento"
SCRIPT_R = Path(__file__).resolve().with_name("cox_ref.R")
TOLERANCIA_R = 1e-4   # diferencia máxima admitida entre los coeficientes de lifelines y de coxph


class CoxLifelines(BaseEstimator):
    """Cox sin penalizar de lifelines con la interfaz de scikit-survival (predict y funciones de supervivencia)."""

    fit_baseline_model = True   # siempre da funciones de supervivencia (score_external.da_supervivencia)

    def fit(self, X, y):
        X = pd.DataFrame(X)
        if {TIEMPO, EVENTO} & set(X.columns):
            raise ValueError(f"Las columnas {TIEMPO} y {EVENTO} están reservadas")
        nombres = y.dtype.names
        datos = X.assign(**{TIEMPO: y[nombres[1]].astype(float), EVENTO: y[nombres[0]].astype(bool)})
        self.cph_ = CoxPHFitter(penalizer=0.0).fit(datos, duration_col=TIEMPO, event_col=EVENTO)
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.coef_ = self.cph_.params_.reindex(X.columns).to_numpy()
        basal = self.cph_.baseline_survival_.iloc[:, 0]
        self.tiempos_basal_ = np.concatenate([[0.0], basal.index.to_numpy(dtype=float)])
        self.superv_basal_ = np.concatenate([[1.0], basal.to_numpy(dtype=float)])
        return self

    def _x(self, X):
        return pd.DataFrame(X)[list(self.feature_names_in_)]

    def predict(self, X):
        """Log del hazard parcial: más alto, más riesgo."""
        return np.asarray(self.cph_.predict_log_partial_hazard(self._x(X)), dtype=float)

    def supervivencia(self, X, tiempos):
        """Probabilidad de supervivencia de cada paciente en cada tiempo (pacientes x tiempos)."""
        tiempos = np.asarray(tiempos, dtype=float)
        if tiempos.min() < 0 or tiempos.max() > self.tiempos_basal_[-1]:
            raise ValueError("Tiempos fuera del seguimiento del ajuste")
        s0 = self.superv_basal_[np.searchsorted(self.tiempos_basal_, tiempos, side="right") - 1]
        hazard = np.exp(self.predict(X))
        return s0[np.newaxis, :] ** hazard[:, np.newaxis]

    def predict_survival_function(self, X, return_array=False):
        hazard = np.exp(self.predict(X))
        curvas = self.superv_basal_[np.newaxis, :] ** hazard[:, np.newaxis]
        if return_array:
            return curvas
        return np.array([StepFunction(self.tiempos_basal_, c) for c in curvas])


def modelo_referencia(pam50=False):
    """Pipeline de R0 (pam50=False) o R0 + PAM50: entradas clínicas y Cox de lifelines."""
    return Pipeline([("entradas", preprocess.entradas(pam50=pam50)), ("modelo", CoxLifelines())])


def supervivencia(modelo, X, tiempos):
    """Supervivencia de un pipeline de referencia (pacientes x tiempos)."""
    return modelo.named_steps["modelo"].supervivencia(modelo.named_steps["entradas"].transform(X), tiempos)


def diseno(modelo, X, y):
    """Matriz de diseño que ve el Cox (clínica codificada), con tiempo y evento, para coxph de R."""
    d = modelo.named_steps["entradas"].transform(X).copy()
    nombres = y.dtype.names
    d["tiempo"] = y[nombres[1]].astype(float)
    d["evento"] = y[nombres[0]].astype(int)
    return d


def coeficientes(modelo):
    """Coeficientes, error estándar, HR e IC 95 % del Cox de lifelines."""
    resumen = modelo.named_steps["modelo"].cph_.summary
    return pd.DataFrame({"variable": resumen.index, "coef": resumen["coef"].to_numpy(),
                         "ee": resumen["se(coef)"].to_numpy(), "hr": resumen["exp(coef)"].to_numpy(),
                         "hr_ic_inf": resumen["exp(coef) lower 95%"].to_numpy(),
                         "hr_ic_sup": resumen["exp(coef) upper 95%"].to_numpy(), "p": resumen["p"].to_numpy()})


def rscript():
    """Ruta de Rscript: TFM_RSCRIPT, el PATH o la versión más reciente en C:/Program Files/R."""
    if os.environ.get("TFM_RSCRIPT"):
        return os.environ["TFM_RSCRIPT"]
    en_path = shutil.which("Rscript")
    if en_path:
        return en_path
    candidatos = sorted(glob.glob("C:/Program Files/R/R-*/bin/Rscript.exe"),
                        key=lambda r: [int(n) for n in Path(r).parents[1].name[2:].split(".")])
    if not candidatos:
        raise FileNotFoundError("No encuentro Rscript; indica la ruta con TFM_RSCRIPT")
    return candidatos[-1]


def contrastar_con_r(d, carpeta, nombre):
    """Ajusta coxph y cox.zph en R sobre la matriz de diseño d.

    Escribe la matriz en carpeta (que tiene que ser privada) y devuelve los coeficientes
    de R, la tabla de cox.zph y las versiones de R y survival.
    """
    carpeta = Path(carpeta)
    if "private" not in carpeta.parts:
        raise ValueError("La matriz de diseño es por paciente: tiene que ir en una carpeta private/")
    carpeta.mkdir(parents=True, exist_ok=True)
    entrada = carpeta / f"diseno_{nombre}.tsv"
    salida_coef, salida_zph = carpeta / f"coxph_{nombre}.tsv", carpeta / f"cox_zph_{nombre}.tsv"
    d.to_csv(entrada, sep="\t", index=False, lineterminator="\n")
    r = subprocess.run([rscript(), str(SCRIPT_R), str(entrada), str(salida_coef), str(salida_zph)],
                       capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"cox_ref.R falló:\n{r.stderr}")
    versiones = dict(linea.split("\t") for linea in r.stdout.strip().splitlines() if "\t" in linea)
    return (pd.read_csv(salida_coef, sep="\t"), pd.read_csv(salida_zph, sep="\t"), versiones)


def comparar_coeficientes(modelo, coef_r, tolerancia=TOLERANCIA_R):
    """Une los coeficientes de lifelines y de R y para si difieren más que la tolerancia."""
    propios = coeficientes(modelo)
    if sorted(propios["variable"]) != sorted(coef_r["variable"]):
        raise ValueError("lifelines y R no tienen las mismas variables")
    tabla = propios.merge(coef_r.rename(columns={"coef": "coef_r", "ee": "ee_r"}), on="variable", how="left",
                          validate="one_to_one")
    tabla["dif_coef"] = (tabla["coef"] - tabla["coef_r"]).abs()
    if tabla["dif_coef"].max() > tolerancia:
        raise ValueError(f"Los coeficientes de lifelines y R difieren hasta {tabla['dif_coef'].max():.2e}")
    return tabla
