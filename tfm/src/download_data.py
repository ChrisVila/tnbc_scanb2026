"""Descarga los datos del TFM de sus fuentes originales y escribe el manifiesto.

    python tfm/src/download_data.py scanb metabric tcga collectri hgnc
    python tfm/src/download_data.py todo

Cada fichero se comprueba contra la huella que publica la fuente (SHA-256 en
Mendeley y en Git LFS, md5 en el GDC y en Zenodo; si la fuente no la publica,
la fijada en config.yaml) y se anota en
00_data/MANIFEST.tsv con su URL, versión, fecha y SHA-256. Los ficheros que ya
están y coinciden no se vuelven a descargar, así que se puede relanzar.

Las versiones se leen de tfm/config.yaml. Si una fuente ya no sirve la versión
fijada, el script se para en lugar de descargar otra.
"""

import datetime
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

from config import load_config
from data import escribir_manifiesto, huellas, leer_manifiesto

GDC = "https://api.gdc.cancer.gov"
HOY = datetime.date.today().isoformat()
CABECERAS = {"User-Agent": "tfm-download (python-requests)"}


def usar_certificados_del_sistema():
    """Valida TLS con los certificados del sistema operativo.

    Hace falta si un antivirus intercepta las conexiones seguras. Se quitan
    además las variables de certificados que apuntan a ficheros inexistentes.
    """
    for var in ("REQUESTS_CA_BUNDLE", "SSL_CERT_FILE", "CURL_CA_BUNDLE"):
        if os.environ.get(var) and not Path(os.environ[var]).is_file():
            del os.environ[var]
    try:
        import truststore
        truststore.inject_into_ssl()
    except ImportError:
        pass


def get_json(url, **params):
    r = requests.get(url, params=params or None, headers=CABECERAS, timeout=120)
    r.raise_for_status()
    return r.json()


class Descarga:
    """Descarga ficheros a la carpeta de datos y lleva el manifiesto."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.dir = Path(cfg["paths"]["data"])
        self.manifiesto = leer_manifiesto(self.dir)

    def fila(self, relativo, url, version, sha256):
        """Fila del manifiesto; conserva la fecha si el fichero no ha cambiado."""
        previa = self.manifiesto.get(relativo)
        fecha = previa["fecha"] if previa and previa["sha256"] == sha256 else HOY
        return {"fichero": relativo, "url": url, "version": version, "fecha": fecha, "sha256": sha256}

    def anotar(self, *filas):
        for f in filas:
            self.manifiesto[f["fichero"]] = f

    def guardar(self):
        escribir_manifiesto(self.dir, self.manifiesto)

    def fichero(self, url, relativo, version, sha256=None, md5=None, size=None, reintentos=3):
        """Descarga url en relativo si falta o no coincide, y devuelve su fila."""
        destino = self.dir / relativo
        if destino.is_file():
            h = huellas(destino)
            if not _diferencias(h, destino.stat().st_size, sha256, md5, size):
                return self.fila(relativo, url, version, h["sha256"])
            print(f"[otra] {relativo}: no coincide con la fuente, se descarga de nuevo", flush=True)

        destino.parent.mkdir(parents=True, exist_ok=True)
        parcial = destino.with_name(destino.name + ".part")
        for intento in range(1, reintentos + 1):
            try:
                with requests.get(url, stream=True, headers=CABECERAS, timeout=300) as r:
                    r.raise_for_status()
                    with open(parcial, "wb") as fh:
                        for bloque in r.iter_content(1 << 20):
                            fh.write(bloque)
                h = huellas(parcial)
                fallos = _diferencias(h, parcial.stat().st_size, sha256, md5, size)
                if fallos:
                    raise ValueError("; ".join(fallos))
                parcial.replace(destino)
                print(f"[ok  ] {relativo}", flush=True)
                return self.fila(relativo, url, version, h["sha256"])
            except (requests.RequestException, ValueError) as e:
                print(f"[fallo {intento}/{reintentos}] {relativo}: {e}", flush=True)
                time.sleep(10 * intento)
        parcial.unlink(missing_ok=True)
        raise RuntimeError(f"No se pudo descargar {relativo} desde {url}")

    def generado(self, relativo, url, version):
        """Fila de un fichero que ha escrito el propio script."""
        return self.fila(relativo, url, version, huellas(self.dir / relativo)["sha256"])


def _diferencias(h, tamano, sha256, md5, size):
    """Lista de diferencias con la huella publicada por la fuente."""
    fallos = []
    if size is not None and tamano != int(size):
        fallos.append(f"tamaño {tamano} != {size}")
    if sha256 and h["sha256"] != sha256.lower():
        fallos.append("SHA-256 distinto del de la fuente")
    if md5 and h["md5"] != md5.lower():
        fallos.append("md5 distinto del de la fuente")
    return fallos


# ---------------------------------------------------------------- SCAN-B

def scanb(d):
    ds = d.cfg["datasets"]["scanb"]
    api = f"https://data.mendeley.com/public-api/datasets/{ds['mendeley_id']}"
    version = f"Mendeley {ds['mendeley_id']} v{ds['version']}"
    buscados = {Path(ds[k]).name: ds[k]
                for k in ("expression", "clinical", "clinical_readme", "gene_annotation")}
    for carpeta in get_json(f"{api}/folders/{ds['version']}"):
        for f in get_json(f"{api}/files", folder_id=carpeta["id"], version=ds["version"]):
            relativo = buscados.pop(f["filename"], None)
            if relativo:
                c = f["content_details"]
                d.anotar(d.fichero(c["download_url"], relativo, version,
                                   sha256=c["sha256_hash"], size=c["size"]))
    if buscados:
        raise SystemExit(f"Mendeley {version} no tiene: {sorted(buscados)}")


# ---------------------------------------------------------------- METABRIC

def datahub(d, commit, estudio, relativo):
    """Descarga un fichero del cBioPortal datahub en un commit fijado.

    Los ficheros grandes están en Git LFS: el puntero da su SHA-256 y su tamaño,
    y el contenido se baja de media.githubusercontent.com en ese mismo commit.
    """
    version = f"cBioPortal datahub {commit}"
    ruta = f"public/{estudio}/{Path(relativo).name}"
    raw = f"https://raw.githubusercontent.com/cBioPortal/datahub/{commit}/{ruta}"
    r = requests.get(raw, headers=CABECERAS, timeout=120)
    r.raise_for_status()
    if r.content.startswith(b"version https://git-lfs"):
        puntero = dict(linea.split(" ", 1) for linea in r.text.splitlines() if " " in linea)
        media = f"https://media.githubusercontent.com/media/cBioPortal/datahub/{commit}/{ruta}"
        return d.fichero(media, relativo, version,
                         sha256=puntero["oid"].removeprefix("sha256:"), size=puntero["size"])
    return d.fichero(raw, relativo, version)


def metabric(d):
    ds = d.cfg["datasets"]["metabric"]
    for clave in ("expression", "clinical_patient", "clinical_sample", "cna", "license"):
        d.anotar(datahub(d, ds["version"], "brca_metabric", ds[clave]))

    # PAM50 original de Curtis et al. 2012, del material suplementario de Nature
    c = ds["curtis2012"]
    d.anotar(d.fichero(c["url"], c["file"], c["version"], sha256=c["sha256"], size=c["size"]))


# ---------------------------------------------------------------- TCGA-BRCA

def tcga(d):
    ds = d.cfg["datasets"]["tcga_brca"]
    release = get_json(f"{GDC}/status")["data_release"]
    actual = re.search(r"Data Release ([\d.]+)", release).group(1)
    if actual != ds["gdc_release"]:
        raise SystemExit(
            f"El GDC está en {release} y config.yaml fija la {ds['gdc_release']}. "
            "No descargo para no mezclar versiones; si quieres cambiar de release, "
            "actualiza config.yaml."
        )
    version = f"GDC {release}"

    # Clínica: TCGA-CDR (Liu et al. 2018). Es un fichero de publicación que el
    # GDC sirve pero no indexa en /files, así que su md5 está fijado en config.yaml.
    d.anotar(d.fichero(f"{GDC}/data/{ds['clinical_file_id']}", ds["clinical"], version,
                       md5=ds["clinical_md5"], size=ds["clinical_size"]))

    # Covariables que el CDR no trae (T, N, ER, PR, HER2, tratamiento, FFPE y
    # PAM50), de cBioPortal en el mismo commit del datahub que METABRIC
    cbio = ds["cbioportal"]
    for estudio, ficheros in cbio["files"].items():
        for relativo in ficheros:
            d.anotar(datahub(d, cbio["commit"], estudio, relativo))

    # Expresión: STAR - Counts abiertos de tumores primarios
    filtros = {"op": "and", "content": [
        {"op": "=", "content": {"field": "cases.project.project_id", "value": "TCGA-BRCA"}},
        {"op": "=", "content": {"field": "data_type", "value": "Gene Expression Quantification"}},
        {"op": "=", "content": {"field": "analysis.workflow_type", "value": "STAR - Counts"}},
        {"op": "=", "content": {"field": "access", "value": "open"}},
        {"op": "=", "content": {"field": "cases.samples.sample_type", "value": "Primary Tumor"}},
    ]}
    consulta = {"filters": filtros, "format": "JSON", "size": "5000",
                "fields": "file_id,file_name,md5sum,file_size,cases.submitter_id,"
                          "cases.samples.submitter_id,cases.samples.sample_type,"
                          "cases.samples.portions.analytes.aliquots.submitter_id"}
    r = requests.post(f"{GDC}/files", json=consulta, headers=CABECERAS, timeout=300)
    r.raise_for_status()
    filas = []
    for h in r.json()["data"]["hits"]:
        caso, muestra = h["cases"][0], h["cases"][0]["samples"][0]
        # La alícuota distingue los ficheros de una misma muestra secuenciada dos veces
        alicuota = muestra["portions"][0]["analytes"][0]["aliquots"][0]["submitter_id"]
        filas.append([h["file_id"], h["file_name"], h["md5sum"], str(h["file_size"]),
                      caso["submitter_id"], muestra["submitter_id"], muestra["sample_type"], alicuota])
    filas.sort()
    listado = d.dir / ds["expression_manifest"]
    listado.parent.mkdir(parents=True, exist_ok=True)
    with open(listado, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(f"# GDC {release}\n")
        fh.write("file_id\tfile_name\tmd5sum\tfile_size\tcase_submitter_id\t"
                 "sample_submitter_id\tsample_type\taliquot_submitter_id\n")
        fh.writelines("\t".join(f) + "\n" for f in filas)
    d.anotar(d.generado(ds["expression_manifest"], f"{GDC}/files (consulta STAR - Counts, Primary Tumor)", version))
    print(f"{version}: {len(filas)} ficheros STAR - Counts", flush=True)

    def bajar(f):
        relativo = f"{ds['expression_dir']}/{f[0]}/{f[1]}"
        return d.fichero(f"{GDC}/data/{f[0]}", relativo, version, md5=f[2], size=f[3])

    hechos, fallidos = [], []
    with ThreadPoolExecutor(max_workers=4) as pool:
        futuros = {pool.submit(bajar, f): f[0] for f in filas}
        for futuro, file_id in futuros.items():
            try:
                hechos.append(futuro.result())
            except RuntimeError:
                fallidos.append(file_id)
    d.anotar(*hechos)
    if fallidos:
        d.guardar()
        raise SystemExit(f"{len(fallidos)} ficheros del GDC fallaron; relanza para reintentar: {fallidos[:5]}")


# ---------------------------------------------------------------- CollecTRI

def collectri(d):
    import decoupler as dc

    ds = d.cfg["datasets"]["collectri"]
    if dc.__version__ != ds["decoupler"]:
        raise SystemExit(f"Hay decoupler {dc.__version__} y config.yaml fija la {ds['decoupler']}.")
    registro = get_json(f"https://zenodo.org/api/records/{ds['zenodo_record']}")
    nombre = Path(ds["raw"]).name
    f = next(f for f in registro["files"] if f["key"] == nombre)
    # La misma URL que usa decoupler 2.2.0 en dc.op.collectri
    url = f"https://zenodo.org/records/{ds['zenodo_record']}/files/{nombre}?download=1"
    version = f"Zenodo {ds['zenodo_record']} v{registro['metadata']['version']}"
    d.anotar(d.fichero(url, ds["raw"], version,
                       md5=f["checksum"].removeprefix("md5:"), size=f["size"]))

    red = d.dir / ds["network"]
    if not red.is_file():
        dc.op.collectri(organism="human").to_csv(red, sep="\t", index=False, lineterminator="\n")
        print(f"[ok  ] {ds['network']}", flush=True)
    d.anotar(d.generado(ds["network"], f"decoupler {dc.__version__}: dc.op.collectri(organism='human')",
                        f"{version}, decoupler {dc.__version__}"))


# ---------------------------------------------------------------- HGNC

def hgnc(d):
    ds = d.cfg["datasets"]["hgnc"]
    d.anotar(d.fichero(ds["url"], ds["table"], f"HGNC {ds['version']}"))


SECCIONES = {"scanb": scanb, "metabric": metabric, "tcga": tcga, "collectri": collectri, "hgnc": hgnc}


def main(argv):
    if not argv or any(a not in SECCIONES and a != "todo" for a in argv):
        print(__doc__)
        print(f"Secciones: {', '.join(SECCIONES)} o todo")
        return 2
    usar_certificados_del_sistema()
    cfg = load_config()
    d = Descarga(cfg)
    print(f"Destino: {d.dir}", flush=True)
    for nombre in (list(SECCIONES) if "todo" in argv else argv):
        print(f"== {nombre}", flush=True)
        SECCIONES[nombre](d)
        d.guardar()
    print(f"Manifiesto: {d.dir / 'MANIFEST.tsv'} ({len(d.manifiesto)} ficheros)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
