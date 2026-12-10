"""Unidad de análisis y clínica armonizada de las tres cohortes (#25).

Cada cohorte se reduce a una fila por paciente, con la columna de expresión que
le corresponde y las mismas variables en las tres:

    cohorte, paciente, muestra
    os_anos, os_evento        supervivencia global, censura administrativa a 10 años
    rec_anos, rec_evento      endpoint secundario de recaída, con la misma censura (#26):
                              BCFi en SCAN-B, RFS en METABRIC y PFI del CDR en TCGA
    edad, t_cat, tamano_mm, ganglios, er, her2, grado, quimio, endocrina, pam50, sexo

Valores: t_cat T1-T4; ganglios N0/N+; er y her2 Positivo/Negativo; quimio y
endocrina Sí/No; pam50 LumA/LumB/Her2/Basal/Normal. Lo que no consta queda vacío.

Solo entran mujeres en las tres cohortes. METABRIC y TCGA-BRCA registran el sexo;
SCAN-B no, así que se infiere de la expresión de genes del cromosoma Y.

    import clinical
    tablas = clinical.cohortes(cfg)   # {"scanb": DataFrame, "metabric": ..., "tcga_brca": ...}
"""

import numpy as np
import pandas as pd

import data

HORIZONTE = 10.0          # años, censura administrativa
DIAS_ANO = 365.25
COLUMNAS = ["cohorte", "paciente", "muestra", "os_anos", "os_evento", "rec_anos", "rec_evento",
            "edad", "t_cat", "tamano_mm", "ganglios", "er", "her2", "grado",
            "quimio", "endocrina", "pam50", "sexo", "puntuacion_y"]
COVARIABLES = ["edad", "t_cat", "tamano_mm", "ganglios", "er", "her2", "grado",
               "quimio", "endocrina", "pam50"]
# Conjunto principal de covariables clínicas (#25, decidido solo por disponibilidad).
# HER2 entra porque consta en más del 97 % en SCAN-B y METABRIC, el par de la
# comparación principal; en TCGA se imputa con el modelo ajustado en SCAN-B.
# HER2 es IHC/ISH en SCAN-B y TCGA, y amplificación de ERBB2 por SNP6 en METABRIC
# (el HER2_STATUS de cBioPortal sale de la expresión de ERBB2 del propio array, #26).
COVARIABLES_PRINCIPALES = ["edad", "t_cat", "ganglios", "er", "her2"]
# Endpoint secundario de recaída (#26). Lo que los separa está en el plan de análisis.
ENDPOINT_RECAIDA = {"scanb": "BCFi", "metabric": "RFS (cBioPortal)", "tcga_brca": "PFI (CDR)"}
PAM50 = ["LumA", "LumB", "Her2", "Basal", "Normal"]

# Genes del cromosoma Y fuera de las regiones pseudoautosómicas, que solo se
# expresan en hombres. Umbral sobre la media de log2(FPKM + 1), calibrado en
# TCGA-BRCA con el sexo registrado: mujeres hasta 0,75 y hombres desde 2,37.
GENES_Y = {"ENSG00000129824": "RPS4Y1", "ENSG00000067048": "DDX3Y", "ENSG00000012817": "KDM5D",
           "ENSG00000183878": "UTY", "ENSG00000198692": "EIF1AY"}
UMBRAL_Y = 1.0
METODO_SEXO = {"scanb": "inferido de la expresión del cromosoma Y",
               "metabric": "registrado (cBioPortal)", "tcga_brca": "registrado (CDR)"}


class DuplicadoError(ValueError):
    """Una paciente o una muestra aparece más de una vez en una cohorte."""


def assert_una_por_paciente(tabla, cohorte=""):
    """Para el pipeline si alguna paciente o alguna muestra se repite."""
    for columna in ("paciente", "muestra"):
        repetidos = tabla.loc[tabla[columna].duplicated(keep=False), columna]
        if len(repetidos):
            ejemplos = ", ".join(map(str, sorted(set(repetidos))[:5]))
            raise DuplicadoError(
                f"{cohorte}: {repetidos.nunique()} valores de {columna} repetidos ({ejemplos})")
    return tabla


def censurar(tiempo, evento, horizonte=HORIZONTE):
    """Censura administrativa: tiempo = min(t, horizonte); evento solo si ocurre antes."""
    tiempo = pd.to_numeric(tiempo, errors="coerce")
    evento = pd.to_numeric(evento, errors="coerce")
    falta = tiempo.isna() | evento.isna()
    nuevo = ((evento == 1) & (tiempo <= horizonte)).astype(float).mask(falta)
    return tiempo.clip(upper=horizonte).mask(falta), nuevo


def her2_por_amplificacion(gistic):
    """HER2 Positivo si ERBB2 está amplificado (GISTIC = 2); la ganancia (1) no cuenta."""
    g = pd.to_numeric(gistic, errors="coerce")
    return pd.Series(np.where(g == 2, "Positivo", "Negativo"), index=g.index).where(g.notna(), None)


def t_desde_tamano(mm):
    """Categoría T aproximada por tamaño (T1 <= 20 mm, T2 <= 50 mm, T3 > 50 mm).

    No distingue T4, que depende de la invasión de piel o pared torácica.
    """
    mm = pd.to_numeric(mm, errors="coerce")
    return pd.Series(np.select([mm <= 20, mm <= 50, mm > 50], ["T1", "T2", "T3"], None),
                     index=mm.index).where(mm.notna())


def t_desde_pt(pt, t4_en_t3=False):
    """T1mi, T1a, T1c... -> T1; TX y valores no estándar -> vacío.

    Con t4_en_t3, T4 se agrupa en T3, que es lo que la regla por tamaño no
    puede separar (T3 incluye entonces todo tumor > 50 mm o con invasión local).
    """
    t = pd.Series(pt, dtype="object").astype(str).str.extract(r"^(T[1-4])", expand=False)
    if t4_en_t3:
        t = t.replace("T4", "T3")
    return t.where(t.notna(), None)


def edad_tramo(edad):
    """Límite superior del tramo de 5 años, el convenio de SCAN-B: 31-35 -> 35, 36 -> 40.

    Se aplica a la edad en años cumplidos, igual en las tres cohortes.
    """
    anos = np.floor(pd.to_numeric(pd.Series(edad), errors="coerce"))
    return 5 * np.ceil(anos / 5)


def _mapear(serie, mapa):
    return serie.map(mapa).astype("object").where(lambda s: s.notna(), None)


def puntuacion_y(fpkm):
    """Media de log2(FPKM + 1) de GENES_Y por columna.

    fpkm tiene genes Ensembl (con o sin versión) en el índice y muestras en columnas.
    """
    claves = pd.Index(fpkm.index).astype(str)
    filas = claves.str.replace(r"\.\d+$", "", regex=True).isin(GENES_Y)   # sin las copias _PAR_Y
    if filas.sum() < len(GENES_Y):
        raise ValueError(f"Faltan genes del cromosoma Y: hay {filas.sum()} de {len(GENES_Y)}")
    return np.log2(fpkm[filas].astype(float) + 1).mean()


def sexo_por_cromosoma_y(puntuacion):
    """Mujer u Hombre según la puntuación del cromosoma Y.

    Limitación: el tumor de un hombre que haya perdido el cromosoma Y pasaría por mujer.
    """
    return pd.Series(np.where(puntuacion > UMBRAL_Y, "Hombre", "Mujer"), index=puntuacion.index)


def solo_mujeres(tabla, cohorte):
    """Deja solo a las mujeres y anota cuántos hombres se han excluido."""
    sin_sexo = int(tabla["sexo"].isna().sum())
    if sin_sexo:
        raise ValueError(f"{cohorte}: {sin_sexo} pacientes sin sexo; no se excluyen en silencio")
    hombres = int((tabla["sexo"] == "Hombre").sum())
    y = tabla["puntuacion_y"]
    hueco = (y[tabla["sexo"] == "Mujer"].max(), y[tabla["sexo"] == "Hombre"].min())
    tabla = tabla[tabla["sexo"] == "Mujer"].reset_index(drop=True)
    tabla.attrs["hombres_excluidos"] = hombres
    tabla.attrs["metodo_sexo"] = METODO_SEXO[cohorte]
    tabla.attrs["hueco_y"] = hueco
    return assert_una_por_paciente(tabla, cohorte)


# ---------------------------------------------------------------- SCAN-B

def scanb(cfg):
    """Mujeres de la cohorte de seguimiento de Staaf et al. 2022 con OS registrada."""
    c = data.scanb_clinical(cfg)
    c = c[c["Follow.up.cohort"] == True]   # noqa: E712 (columna booleana de Excel)
    c = c[c["OS_days"].notna()]
    edad = [col for col in c.columns if col.startswith("Age")][0]
    os_t, os_e = censurar(c["OS_days"] / DIAS_ANO, c["OS_event"])
    rec_t, rec_e = censurar(c["BCFi_days"] / DIAS_ANO, c["BCFi_event"])
    trat = c["TreatGroup"].astype("object")
    y = puntuacion_y(data.scanb_expression(cfg)).reindex(c["GEX.assay"]).to_numpy()
    t = pd.DataFrame({
        "cohorte": "scanb",
        "paciente": c["Patient"],
        "muestra": c["GEX.assay"],
        "os_anos": os_t, "os_evento": os_e, "rec_anos": rec_t, "rec_evento": rec_e,
        "edad": edad_tramo(c[edad]).to_numpy(),               # ya viene como límite del tramo
        "t_cat": t_desde_tamano(c["Size.mm"]),                 # misma regla que METABRIC
        "tamano_mm": pd.to_numeric(c["Size.mm"], errors="coerce"),
        "ganglios": _mapear(c["LN"], {0: "N0", 1: "N+"}),
        "er": _mapear(c["ER"], {"Positive": "Positivo", "Negative": "Negativo"}),
        "her2": _mapear(c["HER2"], {"Positive": "Positivo", "Negative": "Negativo"}),
        "grado": pd.to_numeric(c["NHG"], errors="coerce"),
        "quimio": trat.map(lambda x: None if pd.isna(x) else ("Sí" if "Chemo" in x else "No")),
        "endocrina": trat.map(lambda x: None if pd.isna(x) else ("Sí" if "Endo" in x else "No")),
        # SSP.PAM50: PAM50 de 5 clases (SSP.Subtype reparte las Normal entre las otras 4)
        "pam50": _mapear(c["SSP.PAM50"], {k: k for k in PAM50}),
        "sexo": sexo_por_cromosoma_y(pd.Series(y)).to_numpy(),
        "puntuacion_y": y,
    })
    return solo_mujeres(t[COLUMNAS], "scanb")


# ---------------------------------------------------------------- METABRIC

def metabric(cfg):
    """Pacientes con perfil de expresión y OS registrada."""
    paciente, muestra = data.metabric_clinical(cfg)
    expr = data.metabric_expression(cfg)
    con_expr = set(expr.columns) - {"Hugo_Symbol", "Entrez_Gene_Id"}
    c = paciente.merge(muestra, on="PATIENT_ID", how="left", validate="one_to_one")
    c = c[c["PATIENT_ID"].isin(con_expr) & c["OS_MONTHS"].notna()]
    os_e = c["OS_STATUS"].astype(str).str.startswith("1").astype(float)
    os_t, os_e = censurar(c["OS_MONTHS"] / 12, os_e)
    # RFS: recaída locorregional o a distancia, o muerte por la enfermedad
    rec = c["RFS_STATUS"].map({"1:Recurred": 1.0, "0:Not Recurred": 0.0})
    rec_t, rec_e = censurar((c["RFS_MONTHS"] / 12).where(rec.notna()), rec)
    # HER2: amplificación de ERBB2 (GISTIC = 2), no el HER2_STATUS de cBioPortal
    erbb2 = data.metabric_cna(cfg, ["ERBB2"]).loc["ERBB2"].reindex(c["PATIENT_ID"])
    her2 = her2_por_amplificacion(erbb2.set_axis(c.index))
    # PAM50 original de Curtis et al. 2012: cBioPortal pone claudin-low en su lugar
    curtis = data.metabric_curtis(cfg).set_index("METABRIC_ID")["Pam50Subtype"]
    pam50 = curtis.reindex(c["PATIENT_ID"]).to_numpy()
    ganglios = pd.to_numeric(c["LYMPH_NODES_EXAMINED_POSITIVE"], errors="coerce")
    t = pd.DataFrame({
        "cohorte": "metabric",
        "paciente": c["PATIENT_ID"],
        "muestra": c["PATIENT_ID"],
        "os_anos": os_t, "os_evento": os_e, "rec_anos": rec_t, "rec_evento": rec_e,
        "edad": edad_tramo(c["AGE_AT_DIAGNOSIS"]).to_numpy(),
        "t_cat": t_desde_tamano(c["TUMOR_SIZE"]),
        "tamano_mm": pd.to_numeric(c["TUMOR_SIZE"], errors="coerce"),
        "ganglios": pd.Series(np.where(ganglios > 0, "N+", "N0"), index=c.index).where(ganglios.notna(), None),
        # "Positve" es la errata original de cBioPortal
        "er": _mapear(c["ER_IHC"], {"Positve": "Positivo", "Positive": "Positivo", "Negative": "Negativo"}),
        "her2": her2,
        "grado": pd.to_numeric(c["GRADE"], errors="coerce"),
        "quimio": _mapear(c["CHEMOTHERAPY"], {"YES": "Sí", "NO": "No"}),
        "endocrina": _mapear(c["HORMONE_THERAPY"], {"YES": "Sí", "NO": "No"}),
        # NC (no clasificado) queda vacío
        "pam50": _mapear(pd.Series(pam50, index=c.index), {k: k for k in PAM50}),
        "sexo": _mapear(c["SEX"], {"Female": "Mujer", "Male": "Hombre"}),
        "puntuacion_y": np.nan,
    })
    return solo_mujeres(t[COLUMNAS], "metabric")


# ---------------------------------------------------------------- TCGA-BRCA

def tcga_una_muestra(ficheros):
    """Un fichero de tumor primario por paciente.

    1. Vial más bajo (01A antes que 01B o 01C): en TCGA-BRCA los viales B y C de
       las pacientes con dos muestras son FFPE y el A está congelado.
    2. Si la misma muestra tiene dos ficheros (secuenciada dos veces), el de la
       alícuota con el código de placa más alto, que es la regla habitual del
       Broad GDAC Firehose.
    """
    f = ficheros[ficheros["sample_type"] == "Primary Tumor"]
    f = f.sort_values(["case_submitter_id", "sample_submitter_id", "aliquot_submitter_id"],
                      ascending=[True, True, False])
    return f.drop_duplicates("case_submitter_id", keep="first")


def tcga_brca(cfg):
    """Mujeres con tumor primario y expresión, una muestra por paciente, con OS en el CDR."""
    ficheros = tcga_una_muestra(data.tcga_files(cfg))
    cdr = data.tcga_clinical(cfg)
    cdr = cdr[cdr["type"] == "BRCA"].set_index("bcr_patient_barcode")
    cbio = data.tcga_cbioportal(cfg)
    pac = cbio["brca_tcga/data_clinical_patient"].set_index("PATIENT_ID")
    pancan = cbio["brca_tcga_pan_can_atlas_2018/data_clinical_patient"].set_index("PATIENT_ID")

    ids = ficheros["case_submitter_id"]
    c = cdr.reindex(ids)
    p = pac.reindex(ids)
    os_t, os_e = censurar(c["OS.time"] / DIAS_ANO, c["OS"])
    # PFI: progresión, recaída, metástasis, nuevo primario o muerte con tumor
    rec_t, rec_e = censurar(c["PFI.time"] / DIAS_ANO, c["PFI"])

    # HER2: IHC; los equívocos se resuelven con FISH
    ihc = p["IHC_HER2"].map({"Positive": "Positivo", "Negative": "Negativo"})
    fish = p["HER2_FISH_STATUS"].map(
        {"Positive": "Positivo", "Negative": "Negativo"})
    her2 = ihc.where(ihc.notna(), fish.where(p["IHC_HER2"] == "Equivocal"))

    pn = p["AJCC_NODES_PATHOLOGIC_PN"].astype(str)
    ganglios = pd.Series(np.select([pn.str.startswith("N0"), pn.str.match(r"^N[1-3]")],
                                   ["N0", "N+"], None), index=p.index)   # N0(i+) es N0; N1mi es N+

    t = pd.DataFrame({
        "cohorte": "tcga_brca",
        "paciente": ids.to_numpy(),
        "muestra": ficheros["sample_submitter_id"].to_numpy(),
        "fichero": ficheros["file_id"].to_numpy(),
        "os_anos": os_t.to_numpy(), "os_evento": os_e.to_numpy(),
        "rec_anos": rec_t.to_numpy(), "rec_evento": rec_e.to_numpy(),
        "edad": edad_tramo(c["age_at_initial_pathologic_diagnosis"]).to_numpy(),
        "t_cat": t_desde_pt(p["AJCC_TUMOR_PATHOLOGIC_PT"], t4_en_t3=True).to_numpy(),   # sin tamaño
        "tamano_mm": np.nan,
        "ganglios": ganglios.to_numpy(),
        "er": p["ER_STATUS_BY_IHC"].map({"Positive": "Positivo", "Negative": "Negativo"}).to_numpy(),
        "her2": her2.to_numpy(),
        "grado": np.nan,                      # no consta en TCGA-BRCA
        "quimio": None, "endocrina": None,    # solo hay "tratamiento adyuvante" genérico
        "pam50": pancan["SUBTYPE"].reindex(ids).str.removeprefix("BRCA_").to_numpy(),
        "sexo": c["gender"].map({"FEMALE": "Mujer", "MALE": "Hombre"}).to_numpy(),
        "puntuacion_y": np.nan,
    })
    t = t[t["os_anos"].notna()]
    return solo_mujeres(t[COLUMNAS + ["fichero"]], "tcga_brca")


COHORTES = {"scanb": scanb, "metabric": metabric, "tcga_brca": tcga_brca}


def cohortes(cfg):
    return {nombre: funcion(cfg) for nombre, funcion in COHORTES.items()}


# ---------------------------------------------------------------- tablas agregadas

def _pct(serie):
    return round(100 * serie.notna().mean(), 1)


def exclusiones(tablas):
    """Hombres excluidos y pacientes que quedan, por cohorte.

    Donde el sexo se infiere (SCAN-B), también el hueco de la puntuación del
    cromosoma Y: la más alta entre mujeres y la más baja entre hombres.
    """
    return pd.DataFrame([{"cohorte": n, "sexo": t.attrs["metodo_sexo"],
                          "hombres_excluidos": t.attrs["hombres_excluidos"], "pacientes": len(t),
                          "puntuacion_y_max_mujeres": round(t.attrs["hueco_y"][0], 2),
                          "puntuacion_y_min_hombres": round(t.attrs["hueco_y"][1], 2)}
                         for n, t in tablas.items()])


def disponibilidad(tablas):
    """Porcentaje de pacientes con cada covariable registrada, por cohorte."""
    return pd.DataFrame({n: {v: _pct(t[v]) for v in COVARIABLES} for n, t in tablas.items()}) \
        .rename_axis("covariable")


def composicion(tablas):
    """Subtipos PAM50, edad y otras características, por cohorte (n y %)."""
    filas = []
    for n, t in tablas.items():
        total = len(t)
        filas.append({"cohorte": n, "variable": "pacientes", "nivel": "", "n": total, "pct": 100.0})
        edad = t["edad"].dropna()
        filas.append({"cohorte": n, "variable": "edad", "nivel": "mediana (RIC)",
                      "n": len(edad), "pct": None,
                      "valor": f"{edad.median():.0f} ({edad.quantile(.25):.0f}-{edad.quantile(.75):.0f})"})
        for variable in ["pam50", "er", "her2", "ganglios", "t_cat", "grado"]:
            valores = t[variable].astype("Int64") if variable == "grado" else t[variable]
            cuenta = valores.astype("object").where(valores.notna(), "No consta").astype(str).value_counts()
            cuenta = cuenta.reindex(sorted(cuenta.index, key=lambda x: (x == "No consta", x)))
            for nivel, k in cuenta.items():
                filas.append({"cohorte": n, "variable": variable, "nivel": nivel,
                              "n": int(k), "pct": round(100 * k / total, 1)})
    return pd.DataFrame(filas, columns=["cohorte", "variable", "nivel", "n", "pct", "valor"])


def eventos(tablas):
    """Pacientes y eventos a 10 años por cohorte, en total y en el subgrupo basal."""
    filas = []
    for n, t in tablas.items():
        for grupo, sub in [("todas", t), ("basal", t[t["pam50"] == "Basal"])]:
            rec = sub[sub["rec_evento"].notna()]
            filas.append({
                "cohorte": n, "grupo": grupo, "pacientes": len(sub),
                "muertes_10a": int(sub["os_evento"].sum()),
                "seguimiento_mediano_anos_corte10": round(_seguimiento_mediano(sub), 1),
                "endpoint_recaida": ENDPOINT_RECAIDA[n],
                "pacientes_recaida": len(rec),
                "eventos_recaida_10a": int(rec["rec_evento"].sum()),
            })
    return pd.DataFrame(filas)


def _seguimiento_mediano(t):
    """Seguimiento mediano por Kaplan-Meier inverso (censuras como eventos), con el corte a 10 años."""
    if t.empty:
        return float("nan")
    tiempo = t["os_anos"].to_numpy()
    censura = 1 - t["os_evento"].to_numpy()
    orden = np.argsort(tiempo)
    tiempo, censura = tiempo[orden], censura[orden]
    en_riesgo = len(tiempo) - np.arange(len(tiempo))
    s = np.cumprod(1 - censura / en_riesgo)
    debajo = np.nonzero(s <= 0.5)[0]
    return tiempo[debajo[0]] if len(debajo) else tiempo[-1]
