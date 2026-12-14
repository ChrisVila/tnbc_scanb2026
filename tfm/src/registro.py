"""Modelos finales con huella y registro de puntuaciones de las cohortes externas (#30).

    import registro
    sha = registro.guardar_modelo(modelo, ruta, {"representacion": "R2", "semillas": {...},
                                                 "hiperparametros": {...}}, datos={"x": x, "y": y})
    registro.reservar(ruta_registro, sha, "metabric", exploratorio=False)   # para si ya se puntuó
    ...                                                                     # puntuar y guardar
    registro.anotar(ruta_registro, sha, "metabric", modelo="...", exploratorio=False)

Cada modelo final se guarda con su SHA-256 y un fichero de metadatos al lado
(<modelo>.json): semillas, hiperparámetros, commit y huellas de los datos de entrada.
Cada cohorte externa se puntúa una sola vez por modelo (plan, sección 5). El registro
es un TSV que va al repo, con el hash del modelo, la cohorte, la fecha y el commit, y
se niega a puntuar dos veces el mismo modelo en la misma cohorte salvo que la
puntuación se marque como exploratoria.
"""

import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

COLUMNAS = ["fecha", "modelo_sha256", "modelo", "cohorte", "commit", "exploratorio"]
METADATOS_OBLIGATORIOS = ("semillas", "hiperparametros")


class YaPuntuado(RuntimeError):
    """El modelo ya se puntuó en esa cohorte y la nueva puntuación no es exploratoria."""


def sha256(ruta):
    h = hashlib.sha256()
    with open(ruta, "rb") as f:
        for bloque in iter(lambda: f.read(1 << 20), b""):
            h.update(bloque)
    return h.hexdigest()


def huella_datos(obj):
    """SHA-256 del contenido de un DataFrame, Series o array (no depende de cómo se guarde)."""
    h = hashlib.sha256()
    if isinstance(obj, (pd.DataFrame, pd.Series)):
        h.update(pd.util.hash_pandas_object(obj, index=True).to_numpy().tobytes())
        nombres = obj.columns if isinstance(obj, pd.DataFrame) else [obj.name]
        h.update("\t".join(map(str, nombres)).encode())
    else:
        arr = np.asarray(obj)
        h.update(str(arr.dtype).encode())
        h.update(str(arr.shape).encode())
        h.update(np.ascontiguousarray(arr).tobytes())
    return h.hexdigest()


def commit_actual(repo=None):
    """Hash del commit actual y si hay cambios sin commit (incluidos ficheros nuevos no ignorados)."""
    repo = repo or Path(__file__).resolve().parents[2]
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True,
                            check=True).stdout.strip()
    cambios = subprocess.run(["git", "status", "--porcelain"], cwd=repo,
                             capture_output=True, text=True, check=True).stdout.strip()
    return commit, bool(cambios)


def guardar_modelo(modelo, ruta, metadatos, datos=None, commit=None):
    """Guarda el modelo con joblib y, al lado, <ruta>.json con su SHA-256 y los metadatos.

    metadatos tiene que incluir semillas e hiperparametros. datos: diccionario
    nombre -> DataFrame/array de entrada, del que se guarda la huella.
    Devuelve el SHA-256 del fichero del modelo.
    """
    faltan = [k for k in METADATOS_OBLIGATORIOS if k not in metadatos]
    if faltan:
        raise ValueError(f"Faltan metadatos obligatorios: {faltan}")
    ruta = Path(ruta)
    if ruta.exists():
        raise FileExistsError(f"{ruta} ya existe; un modelo final no se sobrescribe")
    ruta.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(modelo, ruta)
    sha = sha256(ruta)
    commit, cambios = commit if commit is not None else commit_actual()
    ficha = {"modelo_sha256": sha, "fichero": ruta.name,
             "fecha": datetime.now(timezone.utc).isoformat(timespec="seconds"),
             "commit": commit, "cambios_sin_commit": cambios,
             "huellas_datos": {k: huella_datos(v) for k, v in (datos or {}).items()},
             **metadatos}
    ruta_ficha(ruta).write_text(json.dumps(ficha, indent=2, ensure_ascii=False, default=str) + "\n",
                                encoding="utf-8")
    return sha


def ruta_ficha(ruta):
    ruta = Path(ruta)
    return ruta.with_name(ruta.name + ".json")


def cargar_modelo(ruta):
    """Carga el modelo tras comprobar que su SHA-256 coincide con el de su ficha."""
    ruta = Path(ruta)
    ficha = json.loads(ruta_ficha(ruta).read_text(encoding="utf-8"))
    sha = sha256(ruta)
    if sha != ficha["modelo_sha256"]:
        raise ValueError(f"{ruta.name}: el SHA-256 no coincide con el de su ficha; el modelo ha cambiado")
    return joblib.load(ruta), ficha


def leer(ruta_registro):
    ruta_registro = Path(ruta_registro)
    if not ruta_registro.exists():
        return pd.DataFrame(columns=COLUMNAS)
    return pd.read_csv(ruta_registro, sep="\t", dtype=str, keep_default_na=False)


def ya_puntuado(ruta_registro, sha, cohorte):
    """True si el modelo ya tiene una puntuación no exploratoria en la cohorte."""
    r = leer(ruta_registro)
    return bool(((r["modelo_sha256"] == sha) & (r["cohorte"] == cohorte) & (r["exploratorio"] == "no")).any())


def reservar(ruta_registro, sha, cohorte, exploratorio=False):
    """Para con YaPuntuado si el modelo ya se puntuó en la cohorte y esta vez no es exploratoria."""
    if not exploratorio and ya_puntuado(ruta_registro, sha, cohorte):
        raise YaPuntuado(f"El modelo {sha[:12]} ya se puntuó en {cohorte}. Una nueva puntuación solo "
                         "puede ser exploratoria (--exploratorio).")


def anotar(ruta_registro, sha, cohorte, modelo="", exploratorio=False, commit=None):
    """Añade una fila al registro (después de guardar las puntuaciones)."""
    reservar(ruta_registro, sha, cohorte, exploratorio)
    commit, cambios = commit if commit is not None else commit_actual()
    fila = pd.DataFrame([{"fecha": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                          "modelo_sha256": sha, "modelo": modelo, "cohorte": cohorte,
                          "commit": commit + ("+cambios" if cambios else ""),
                          "exploratorio": "sí" if exploratorio else "no"}], columns=COLUMNAS)
    ruta_registro = Path(ruta_registro)
    ruta_registro.parent.mkdir(parents=True, exist_ok=True)
    nuevo = not ruta_registro.exists()
    fila.to_csv(ruta_registro, sep="\t", index=False, header=nuevo, mode="a", lineterminator="\n")
    return fila.iloc[0].to_dict()
