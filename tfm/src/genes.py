"""Mapeo de genes a símbolos aprobados de HGNC, escala de la expresión y universo común.

Reglas (issue #24 y plan, sección de identificadores):
- SCAN-B y TCGA-BRCA se mapean por Ensembl sin versión. METABRIC por Entrez y,
  si no lo hay en HGNC, por su símbolo cuando es un símbolo aprobado.
- Si varias features caen en el mismo símbolo, se conserva la de mayor varianza
  en esa cohorte (sobre log2, con todas las muestras de la matriz).
- Ninguna feature se descarta en silencio: la tabla de mapeo marca cada una como
  conservada, colapsada o sin mapear.
- La expresión se usa en log2: log2(FPKM + 1) en SCAN-B y TCGA, METABRIC tal
  cual. assert_scale() para si el máximo supera 25 (falta el log2) o no llega
  a 10 (log2 aplicado dos veces).
"""

import numpy as np
import pandas as pd

import data

MAX_LOG2 = 25
MIN_MAX_LOG2 = 10   # con doble log2 el máximo bajaría a unos 4
VERSION_ENSEMBL = r"\.\d+(_PAR_Y)?$"   # ENSG00000000003.14 y ENSG..._PAR_Y -> ENSG...


class EscalaError(ValueError):
    """La matriz no está en la escala log2 esperada."""


# ---------------------------------------------------------------- HGNC

def hgnc_maps(hgnc):
    """Diccionarios Ensembl -> símbolo, Entrez -> símbolo y símbolo previo -> actual.

    Un identificador que HGNC asigna a más de un símbolo se deja fuera, para no
    elegir al azar. Lo mismo con los símbolos previos que comparten varios genes.
    """
    def unicos(claves, simbolos):
        tabla = pd.DataFrame({"clave": claves, "simbolo": simbolos}).dropna()
        tabla = tabla[~tabla.clave.duplicated(keep=False)]
        return dict(zip(tabla.clave, tabla.simbolo))

    previos = (hgnc[["symbol", "prev_symbol"]].dropna()
               .assign(prev_symbol=lambda t: t.prev_symbol.str.split("|"))
               .explode("prev_symbol"))
    previos = previos[~previos.prev_symbol.isin(hgnc.symbol)]   # nunca pisar un símbolo vigente
    return {
        "ensembl": unicos(hgnc.ensembl_gene_id, hgnc.symbol),
        "entrez": unicos(hgnc.entrez_id, hgnc.symbol),
        "previo": unicos(previos.prev_symbol, previos.symbol),
        "aprobados": set(hgnc.symbol),
    }


def map_ensembl(features, maps):
    """Mapeo de features Ensembl (con o sin versión): feature, clave, simbolo, metodo."""
    features = pd.Index(features)
    clave = features.str.replace(VERSION_ENSEMBL, "", regex=True)
    simbolo = clave.map(maps["ensembl"])
    return pd.DataFrame({
        "feature": features,
        "clave": clave,
        "simbolo": simbolo,
        "metodo": np.where(pd.isna(simbolo), None, "ensembl"),
    })


def map_metabric(simbolos, entrez, maps):
    """Mapeo de METABRIC: primero Entrez y, si no está en HGNC, el símbolo aprobado."""
    simbolos = pd.Series(simbolos).reset_index(drop=True)
    entrez = pd.Series(entrez).reset_index(drop=True).astype("Int64").astype(str)
    por_entrez = entrez.map(maps["entrez"])
    por_simbolo = simbolos.where(simbolos.isin(maps["aprobados"]))
    simbolo = por_entrez.fillna(por_simbolo)
    metodo = np.select([por_entrez.notna(), por_simbolo.notna()], ["entrez", "simbolo"], None)
    return pd.DataFrame({
        "feature": simbolos + "|" + entrez,
        "clave": entrez,
        "simbolo": simbolo,
        "metodo": metodo,
    })


# ---------------------------------------------------------------- escala y colapso

def assert_scale(matriz, cohorte):
    """Para si la matriz no parece log2: máximo fuera de [MIN_MAX_LOG2, MAX_LOG2] o valores negativos."""
    valores = matriz.to_numpy(dtype=float)
    if np.isnan(valores).all():
        raise EscalaError(f"{cohorte}: la matriz no tiene ningún valor")
    maximo, minimo = np.nanmax(valores), np.nanmin(valores)
    if maximo > MAX_LOG2:
        raise EscalaError(f"{cohorte}: máximo {maximo:.1f} > {MAX_LOG2}. ¿Falta pasar a log2?")
    if maximo < MIN_MAX_LOG2:
        raise EscalaError(f"{cohorte}: máximo {maximo:.1f} < {MIN_MAX_LOG2}. ¿Se ha aplicado log2 dos veces?")
    if minimo < 0:
        raise EscalaError(f"{cohorte}: mínimo {minimo:.2f} < 0. No es una escala log2(x + 1) ni de microarray.")
    return maximo


def collapse(matriz, mapeo):
    """Una fila por símbolo: la feature de mayor varianza en la cohorte.

    matriz: features x muestras, en log2, con el mismo orden que mapeo.
    Devuelve la matriz por símbolo y el mapeo con la varianza y el estado de cada feature.
    """
    mapeo = mapeo.copy()
    mapeo["varianza"] = matriz.var(axis=1, skipna=True).to_numpy()
    mapeo["estado"] = "sin_mapear"
    mapeadas = mapeo[mapeo.simbolo.notna()].sort_values(
        ["simbolo", "varianza", "feature"], ascending=[True, False, True])
    elegidas = mapeadas.drop_duplicates("simbolo").index
    mapeo.loc[mapeadas.index, "estado"] = "colapsada"
    mapeo.loc[elegidas, "estado"] = "conservada"

    filas = mapeo.loc[elegidas]
    por_simbolo = matriz.iloc[filas.index.to_numpy()].set_axis(filas.simbolo.to_numpy(), axis=0)
    return por_simbolo.sort_index(), mapeo


def resumen(cohorte, mapeo, maximo):
    """Fila de la tabla de mapeo: entrada, mapeadas, sin mapear, colapsadas y genes."""
    estado = mapeo.estado.value_counts()
    return {
        "cohorte": cohorte,
        "entrada": len(mapeo),
        "mapeadas": int(mapeo.simbolo.notna().sum()),
        "sin_mapear": int(estado.get("sin_mapear", 0)),
        "colapsadas": int(estado.get("colapsada", 0)),
        "genes": int(estado.get("conservada", 0)),
        "max_log2": round(float(maximo), 2),
    }


# ---------------------------------------------------------------- cohortes

def expression_hgnc(cfg, cohorte, maps=None, tcga_por_fichero=False):
    """Expresión en log2 por símbolo HGNC (genes x muestras) y su tabla de mapeo.

    En TCGA-BRCA, tcga_por_fichero=True nombra las columnas por el file_id del GDC.
    """
    maps = maps or hgnc_maps(data.hgnc(cfg))
    if cohorte == "scanb":
        crudo = data.scanb_expression(cfg)
        mapeo = map_ensembl(crudo.index, maps)
        matriz = np.log2(crudo + 1)
    elif cohorte == "tcga_brca":
        crudo = data.tcga_expression(cfg, por_fichero=tcga_por_fichero)
        mapeo = map_ensembl(crudo.index, maps)
        matriz = np.log2(crudo + 1)
    elif cohorte == "metabric":
        crudo = data.metabric_expression(cfg)
        mapeo = map_metabric(crudo.Hugo_Symbol, crudo.Entrez_Gene_Id, maps)
        matriz = crudo.drop(columns=["Hugo_Symbol", "Entrez_Gene_Id"])   # ya en log2
    else:
        raise ValueError(f"Cohorte desconocida: {cohorte}")
    matriz = matriz.reset_index(drop=True)
    maximo = assert_scale(matriz, cohorte)
    por_simbolo, mapeo = collapse(matriz, mapeo)
    return por_simbolo, mapeo, maximo


# ---------------------------------------------------------------- CollecTRI

def collectri_hgnc(red, maps):
    """CollecTRI con los símbolos renombrados por HGNC traducidos al símbolo actual.

    Solo se traducen los que no son símbolos aprobados y tienen un único símbolo
    actual como previo. Los complejos (AP1, NFKB) y los microRNA se dejan igual.
    Devuelve la red y la tabla de cambios.
    """
    red = red.copy()
    nombres = pd.unique(pd.concat([red.source, red.target]))
    cambios = {n: maps["previo"][n] for n in nombres
               if n not in maps["aprobados"] and n in maps["previo"]}
    red["source"] = red.source.replace(cambios)
    red["target"] = red.target.replace(cambios)
    tabla = pd.DataFrame(sorted(cambios.items()), columns=["collectri", "hgnc"])
    return red, tabla


def tfs_con_dianas(red, universo, minimo=5):
    """Número de dianas de cada TF dentro del universo, y cuántos llegan al mínimo."""
    dentro = red[red.target.isin(universo)].drop_duplicates(["source", "target"])
    dianas = dentro.groupby("source").size().reindex(red.source.unique(), fill_value=0)
    return dianas, int((dianas >= minimo).sum())
