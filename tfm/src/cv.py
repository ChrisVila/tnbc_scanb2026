"""Particiones de la CV anidada de SCAN-B y pacientes en riesgo (#30).

    import cv
    p = cv.particiones(pacientes, evento_10a, protocolo, semilla)  # pliegues de cada paciente
    p = cv.cargar(cv.ruta_particiones(cfg), pacientes)              # o las guardadas por build_cv.py
    for k, entrenamiento, test in cv.pliegues_externos(p): ...
    for j, entrenamiento, validacion in cv.pliegues_internos(p, k): ...

Cinco pliegues externos y tres internos dentro del entrenamiento de cada externo,
estratificados por el evento de supervivencia global a 10 años y por el protocolo de
librería de SCAN-B (v1.0.1 del plan, a partir del #28). Los pliegues internos se
estratifican igual, con la misma semilla.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sksurv.nonparametric import CensoringDistributionEstimator
from sksurv.util import Surv

N_EXTERNOS = 5
N_INTERNOS = 3
TIEMPOS_EN_RIESGO = (5.0, 8.0, 10.0)


def estratos(evento, protocolo=None):
    """Etiqueta de estrato: evento a 10 años y, si se da, protocolo de librería."""
    evento = np.asarray(evento).astype(int).astype(str)
    if protocolo is None:
        return evento
    protocolo = np.asarray(protocolo, dtype=object)
    if pd.isna(protocolo).any():
        raise ValueError("Hay pacientes sin protocolo; no se pueden estratificar")
    return np.char.add(np.char.add(evento, "|"), protocolo.astype(str))


def particiones(pacientes, evento, protocolo, semilla, n_externos=N_EXTERNOS, n_internos=N_INTERNOS):
    """Pliegue externo (1..n) de cada paciente y su pliegue interno dentro de cada externo.

    Devuelve una tabla con una fila por paciente: `externo` es el pliegue de test al
    que pertenece y `interno_<k>` el pliegue interno que le toca cuando el externo k
    es el de test (vacío en su propio externo, porque ahí es test).
    """
    pacientes = pd.Index(pacientes, name="paciente")
    if pacientes.has_duplicates:
        raise ValueError("Hay pacientes repetidos")
    grupos = estratos(evento, protocolo)
    tabla = pd.DataFrame(index=pacientes)
    tabla["estrato"] = grupos
    tabla["externo"] = 0
    externos = StratifiedKFold(n_splits=n_externos, shuffle=True, random_state=semilla)
    for k, (_, test) in enumerate(externos.split(np.zeros(len(grupos)), grupos), start=1):
        tabla.iloc[test, tabla.columns.get_loc("externo")] = k
    for k in range(1, n_externos + 1):
        columna = f"interno_{k}"
        tabla[columna] = pd.array([pd.NA] * len(tabla), dtype="Int64")
        entrenamiento = np.flatnonzero(tabla["externo"].to_numpy() != k)
        internos = StratifiedKFold(n_splits=n_internos, shuffle=True, random_state=semilla)
        for j, (_, val) in enumerate(internos.split(np.zeros(len(entrenamiento)), grupos[entrenamiento]), start=1):
            tabla.iloc[entrenamiento[val], tabla.columns.get_loc(columna)] = j
    return tabla


def pliegues_externos(tabla):
    """(k, posiciones de entrenamiento, posiciones de test) de cada pliegue externo."""
    externo = tabla["externo"].to_numpy()
    for k in sorted(np.unique(externo)):
        yield int(k), np.flatnonzero(externo != k), np.flatnonzero(externo == k)


def pliegues_internos(tabla, k):
    """(j, posiciones de entrenamiento, posiciones de validación) dentro del externo k.

    Las posiciones se refieren a la tabla completa, no al entrenamiento del externo.
    """
    interno = tabla[f"interno_{k}"].to_numpy(dtype="float", na_value=np.nan)
    for j in sorted(np.unique(interno[~np.isnan(interno)])):
        yield int(j), np.flatnonzero(~np.isnan(interno) & (interno != j)), np.flatnonzero(interno == j)


def comprobar(tabla, n_externos=N_EXTERNOS, n_internos=N_INTERNOS):
    """Para si los pliegues no son una partición o si test y entrenamiento se mezclan."""
    if sorted(tabla["externo"].unique()) != list(range(1, n_externos + 1)):
        raise ValueError("Los pliegues externos no son 1..n")
    for k, entrenamiento, test in pliegues_externos(tabla):
        if np.intersect1d(entrenamiento, test).size or len(entrenamiento) + len(test) != len(tabla):
            raise ValueError(f"El externo {k} no separa entrenamiento y test")
        interno = tabla[f"interno_{k}"]
        if interno.iloc[test].notna().any() or interno.iloc[entrenamiento].isna().any():
            raise ValueError(f"Los internos del externo {k} incluyen pacientes de test")
        if sorted(interno.dropna().unique()) != list(range(1, n_internos + 1)):
            raise ValueError(f"Los internos del externo {k} no son 1..n")


def ruta_particiones(cfg):
    return cfg["paths"]["internal_val"] / "private" / "particiones_scanb.tsv"


def cargar(ruta, pacientes):
    """Particiones guardadas por build_cv.py, en el orden de `pacientes`; para si no coinciden."""
    tabla = pd.read_csv(ruta, sep="\t", index_col="paciente", dtype={"estrato": str})
    if list(tabla.index) != list(pacientes):
        raise ValueError("Las particiones guardadas no tienen las mismas pacientes en el mismo orden")
    for columna in [c for c in tabla.columns if c.startswith("interno_")]:
        tabla[columna] = tabla[columna].astype("Int64")
    comprobar(tabla)
    return tabla


def resumen(tabla, evento, protocolo=None, tiempo=None):
    """Pacientes, eventos y, si se dan, protocolo, pacientes en riesgo y G(10-) por pliegue externo."""
    datos = pd.DataFrame({"externo": tabla["externo"].to_numpy(), "evento": np.asarray(evento).astype(int)})
    if tiempo is not None:
        datos["en_riesgo_10"] = (np.asarray(tiempo) >= 10.0).astype(int)
    filas = []
    for k, g in datos.groupby("externo"):
        fila = {"pliegue": int(k), "pacientes": len(g), "eventos_10a": int(g["evento"].sum()),
                "fraccion_eventos": round(float(g["evento"].mean()), 4)}
        if tiempo is not None:
            fila["en_riesgo_10a"] = int(g["en_riesgo_10"].sum())
            r = en_riesgo(np.asarray(tiempo, dtype=float)[g.index], g["evento"].to_numpy(), tiempos=(10.0,))
            fila["prob_no_censura_10a"] = r["prob_no_censura"].iloc[0]
        if protocolo is not None:
            for nivel, n in pd.Series(np.asarray(protocolo)[g.index]).value_counts().sort_index().items():
                fila[f"protocolo_{nivel}"] = int(n)
        filas.append(fila)
    return pd.DataFrame(filas)


def en_riesgo(tiempo, evento, tiempos=TIEMPOS_EN_RIESGO):
    """Pacientes en riesgo en cada tiempo (seguimiento >= t), con eventos y censuras antes de t.

    prob_no_censura es G(t-), la probabilidad de seguir sin censurar justo antes de t
    (Kaplan-Meier de la censura). Los pesos del C de Uno son 1 / G², así que dice cuánto
    pesan las parejas cerca de t.
    """
    tiempo, evento = np.asarray(tiempo, dtype=float), np.asarray(evento).astype(bool)
    censura = CensoringDistributionEstimator().fit(Surv.from_arrays(evento, tiempo))
    g = censura.predict_proba(np.asarray(tiempos, dtype=float) - 1e-9)
    filas = []
    for t, g_t in zip(tiempos, g):
        antes = tiempo < t
        filas.append({"anos": t, "pacientes": len(tiempo), "en_riesgo": int((tiempo >= t).sum()),
                      "eventos_antes": int((antes & evento).sum()), "censuras_antes": int((antes & ~evento).sum()),
                      "prob_no_censura": round(float(g_t), 4)})
    return pd.DataFrame(filas)
