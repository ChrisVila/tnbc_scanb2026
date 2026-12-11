"""Cargadores de los snapshots de tfm/00_data.

Nunca descargan nada. Si falta un fichero, se paran y dicen cómo descargarlo
(python tfm/src/download_data.py <sección>). Con verificar=True comprueban
además que el fichero coincide con el SHA-256 de MANIFEST.tsv.

    from config import load_config
    import data

    cfg = load_config()
    clinica = data.scanb_clinical(cfg)

Los cargadores devuelven los ficheros tal cual; la limpieza y el mapeo de
genes se hacen en los pasos de análisis.
"""

import csv
import hashlib
import zipfile
from pathlib import Path

import pandas as pd

from config import data_path

MANIFEST = "MANIFEST.tsv"
COLUMNAS_MANIFEST = ["fichero", "url", "version", "fecha", "sha256"]

# primera carpeta de la ruta -> sección de download_data.py
SECCION = {
    "scanb": "scanb",
    "metabric": "metabric",
    "tcga_brca": "tcga",
    "collectri": "collectri",
    "hgnc": "hgnc",
}


class SnapshotError(FileNotFoundError):
    """Falta un snapshot o no coincide con el manifiesto."""


# ---------------------------------------------------------------- manifiesto

def huellas(ruta):
    """SHA-256 y md5 de un fichero, leyéndolo una sola vez."""
    sha256, md5 = hashlib.sha256(), hashlib.md5()
    with open(ruta, "rb") as fh:
        for bloque in iter(lambda: fh.read(1 << 22), b""):
            sha256.update(bloque)
            md5.update(bloque)
    return {"sha256": sha256.hexdigest(), "md5": md5.hexdigest()}


def leer_manifiesto(data_dir):
    """Filas de MANIFEST.tsv indexadas por la ruta del fichero."""
    ruta = Path(data_dir) / MANIFEST
    if not ruta.is_file():
        return {}
    with open(ruta, encoding="utf-8", newline="") as fh:
        return {fila["fichero"]: fila for fila in csv.DictReader(fh, delimiter="\t")}


def escribir_manifiesto(data_dir, filas):
    """Escribe MANIFEST.tsv ordenado por fichero."""
    ruta = Path(data_dir) / MANIFEST
    ruta.parent.mkdir(parents=True, exist_ok=True)
    tmp = ruta.with_name(MANIFEST + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="") as fh:
        escritor = csv.DictWriter(fh, COLUMNAS_MANIFEST, delimiter="\t", lineterminator="\n")
        escritor.writeheader()
        for clave in sorted(filas):
            escritor.writerow({c: filas[clave][c] for c in COLUMNAS_MANIFEST})
    tmp.replace(ruta)


# ---------------------------------------------------------------- snapshots

def snapshot(cfg, relativo, verificar=False):
    """Ruta de un snapshot. Para con un error claro si falta o no coincide."""
    ruta = data_path(cfg, relativo)
    seccion = SECCION.get(Path(relativo).parts[0], "todo")
    descarga = f"python tfm/src/download_data.py {seccion}"
    if not ruta.is_file():
        raise SnapshotError(
            f"Falta el snapshot {relativo} en {cfg['paths']['data']}.\n"
            f"Descárgalo con: {descarga}"
        )
    if verificar:
        fila = leer_manifiesto(cfg["paths"]["data"]).get(relativo)
        if fila is None:
            raise SnapshotError(f"{relativo} no está en {MANIFEST}. Vuelve a descargarlo con: {descarga}")
        if huellas(ruta)["sha256"] != fila["sha256"]:
            raise SnapshotError(
                f"{relativo} no coincide con el SHA-256 de {MANIFEST} "
                f"(descargado el {fila['fecha']}). Vuelve a descargarlo con: {descarga}"
            )
    return ruta


# ---------------------------------------------------------------- SCAN-B

def scanb_expression(cfg, verificar=False):
    """Matriz FPKM sin ajustar: genes (Ensembl) x muestras."""
    ds = cfg["datasets"]["scanb"]
    return pd.read_csv(snapshot(cfg, ds["expression"], verificar), sep="\t", index_col=0)


def scanb_clinical(cfg, verificar=False):
    ds = cfg["datasets"]["scanb"]
    return pd.read_excel(snapshot(cfg, ds["clinical"], verificar), sheet_name=ds["clinical_sheet"])


def scanb_gene_annotation(cfg, verificar=False):
    ds = cfg["datasets"]["scanb"]
    return pd.read_csv(snapshot(cfg, ds["gene_annotation"], verificar), sep="\t")


# ---------------------------------------------------------------- METABRIC

def metabric_expression(cfg, verificar=False):
    """Perfil completo Illumina HT-12 (log2): Hugo_Symbol, Entrez_Gene_Id y muestras."""
    ds = cfg["datasets"]["metabric"]
    return pd.read_csv(snapshot(cfg, ds["expression"], verificar), sep="\t")


def metabric_clinical(cfg, verificar=False):
    """Tablas clínicas de paciente y de muestra (sin las cabeceras # de cBioPortal)."""
    ds = cfg["datasets"]["metabric"]
    paciente = pd.read_csv(snapshot(cfg, ds["clinical_patient"], verificar), sep="\t", comment="#")
    muestra = pd.read_csv(snapshot(cfg, ds["clinical_sample"], verificar), sep="\t", comment="#")
    return paciente, muestra


def metabric_cna(cfg, genes, verificar=False):
    """Estado GISTIC (-2 a 2) de los genes pedidos: genes x muestras.

    El fichero completo pesa unos 100 MB; solo se leen las filas de esos genes.
    """
    ds = cfg["datasets"]["metabric"]
    buscados, filas = set(genes), []
    with open(snapshot(cfg, ds["cna"], verificar), encoding="utf-8") as fh:
        cabecera = fh.readline().rstrip("\n").split("\t")
        for linea in fh:
            if linea.split("\t", 1)[0] in buscados:
                filas.append(linea.rstrip("\n").split("\t"))
    tabla = pd.DataFrame(filas, columns=cabecera).set_index("Hugo_Symbol").drop(columns="Entrez_Gene_Id")
    faltan = buscados - set(tabla.index)
    if faltan:
        raise KeyError(f"{ds['cna']} no tiene {sorted(faltan)}")
    return tabla.apply(pd.to_numeric, errors="coerce")


def metabric_curtis(cfg, verificar=False):
    """Clínica de Curtis et al. 2012 (tablas S2 y S3), con el Pam50Subtype original."""
    c = cfg["datasets"]["metabric"]["curtis2012"]
    with zipfile.ZipFile(snapshot(cfg, c["file"], verificar)) as z:
        tablas = [pd.read_csv(z.open(t), sep="\t") for t in c["tables"]]
    return pd.concat(tablas, ignore_index=True)


# ---------------------------------------------------------------- TCGA-BRCA

def tcga_files(cfg, verificar=False):
    """Listado de ficheros STAR - Counts del GDC (file_id, muestra, md5...)."""
    ds = cfg["datasets"]["tcga_brca"]
    return pd.read_csv(snapshot(cfg, ds["expression_manifest"], verificar), sep="\t", comment="#")


def tcga_expression(cfg, verificar=False, por_fichero=False):
    """Matriz fpkm_unstranded: genes (Ensembl) x ficheros, con el código de muestra TCGA.

    Hay muestras con más de un fichero; se devuelven todos (columnas con el mismo
    nombre) y la elección se hace al definir la unidad de análisis. Con
    por_fichero=True las columnas se llaman por el file_id del GDC, que es único.
    """
    ds = cfg["datasets"]["tcga_brca"]
    columnas = []
    for fila in tcga_files(cfg, verificar).itertuples():
        relativo = f"{ds['expression_dir']}/{fila.file_id}/{fila.file_name}"
        tabla = pd.read_csv(snapshot(cfg, relativo, verificar), sep="\t", comment="#",
                            usecols=["gene_id", ds["expression_unit"]], index_col="gene_id")
        tabla = tabla[~tabla.index.str.startswith("N_")]   # filas resumen de STAR
        columnas.append(tabla[ds["expression_unit"]].rename(fila.file_id if por_fichero else fila.sample_submitter_id))
    return pd.concat(columnas, axis=1)


def tcga_clinical(cfg, verificar=False):
    """TCGA Clinical Data Resource (Liu et al. 2018), todas las cohortes del TCGA."""
    ds = cfg["datasets"]["tcga_brca"]
    return pd.read_excel(snapshot(cfg, ds["clinical"], verificar), sheet_name=ds["clinical_sheet"])


def tcga_cbioportal(cfg, verificar=False):
    """Tablas clínicas de cBioPortal para TCGA-BRCA, por estudio y fichero.

    Devuelve un dict {"brca_tcga/data_clinical_patient": tabla, ...}.
    """
    tablas = {}
    for estudio, ficheros in cfg["datasets"]["tcga_brca"]["cbioportal"]["files"].items():
        for relativo in ficheros:
            nombre = f"{estudio}/{Path(relativo).stem}"
            tablas[nombre] = pd.read_csv(snapshot(cfg, relativo, verificar), sep="	", comment="#")
    return tablas


# ---------------------------------------------------------------- conocimiento previo

def collectri(cfg, verificar=False):
    """Red CollecTRI humana (source, target, weight...) tal como la da decoupler."""
    ds = cfg["datasets"]["collectri"]
    return pd.read_csv(snapshot(cfg, ds["network"], verificar), sep="\t")


def hgnc(cfg, verificar=False):
    """Tabla completa de HGNC (símbolos aprobados, previos, alias e identificadores)."""
    ds = cfg["datasets"]["hgnc"]
    return pd.read_csv(snapshot(cfg, ds["table"], verificar), sep="\t", dtype=str)
