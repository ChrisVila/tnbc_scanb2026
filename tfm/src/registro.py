"""Modelos finales con huella y registro de puntuaciones de las cohortes externas (#30).

    import registro
    registro.guardar_modelo(modelo, ruta, {"familia": "coxnet", "representacion": "R2",
                                           "semillas": {...}, "hiperparametros": {...}},
                            datos={"x": x, "y": y})
    modelo, ficha = registro.cargar_modelo(ruta)
    registro.reservar(ruta_registro, ficha, "metabric", exploratorio=False)   # para si ya se puntuó
    ...                                                                       # puntuar y guardar
    registro.anotar(ruta_registro, ficha, "metabric", modelo="...", exploratorio=False)

Cada modelo final se guarda con su SHA-256 y un fichero de metadatos al lado
(<modelo>.json): familia, representación, semillas, hiperparámetros, commit y huellas
de los datos de entrada. Cada cohorte externa se puntúa una sola vez por modelo (plan,
sección 5). El registro es un TSV que va al repo, con el hash del modelo, su familia,
representación y semillas, la cohorte, la fecha y el commit. Se niega a dar una
segunda puntuación definitiva en la misma cohorte al mismo modelo o a otro de la misma
familia, representación y semillas (un modelo reentrenado tiene otro hash), salvo que
la puntuación se marque como exploratoria.

La representación lleva el nombre completo de la variante (#31), para que las
sensibilidades que reentrenan un modelo no cuenten como el modelo principal: "R1",
"R1 z por protocolo", "R2", "R2 PMID", "R2 barajada 3" (la tercera permutación de
regulones), "R0 + PAM50", etc.
"""

import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

COLUMNAS = ["fecha", "modelo_sha256", "modelo", "familia", "representacion", "semillas", "cohorte", "commit",
            "exploratorio"]
METADATOS_OBLIGATORIOS = ("familia", "representacion", "semillas", "hiperparametros")


class YaPuntuado(RuntimeError):
    """El modelo, u otro de su familia, representación y semillas, ya se puntuó en esa cohorte."""


def clave(ficha):
    """Familia, representación y semillas de la ficha de un modelo, como texto para el registro."""
    faltan = [k for k in ("modelo_sha256", "familia", "representacion", "semillas") if k not in ficha]
    if faltan:
        raise ValueError(f"A la ficha le faltan {faltan}")
    return {"modelo_sha256": ficha["modelo_sha256"], "familia": str(ficha["familia"]),
            "representacion": str(ficha["representacion"]),
            "semillas": json.dumps(ficha["semillas"], sort_keys=True, ensure_ascii=False, separators=(",", ":"))}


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


def _git(repo, *args):
    return subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True, check=True).stdout


def commit_actual(repo=None, ignorar=()):
    """Hash del commit actual y si hay cambios sin commit (incluidos ficheros nuevos no ignorados).

    ignorar: ficheros cuyos cambios no cuentan. score_external.py ignora el propio
    registro de puntuaciones, que cada puntuación modifica, para poder puntuar varios
    modelos seguidos antes de hacer commit del registro.
    """
    repo = repo or Path(__file__).resolve().parents[2]
    raiz = Path(_git(repo, "rev-parse", "--show-toplevel").strip()).resolve()
    commit = _git(repo, "rev-parse", "HEAD").strip()
    ignorados = {Path(f).resolve().relative_to(raiz).as_posix() for f in ignorar}
    entradas = _git(repo, "status", "--porcelain=v1", "-z", "--untracked-files=all").split("\0")
    cambiados, i = [], 0
    while i < len(entradas):
        entrada = entradas[i]
        i += 1
        if not entrada:
            continue
        cambiados.append(entrada[3:])
        if entrada[0] in "RC":                      # renombrado o copiado: la ruta de origen va detrás
            cambiados.append(entradas[i])
            i += 1
    return commit, any(c not in ignorados for c in cambiados)


def guardar_modelo(modelo, ruta, metadatos, datos=None, commit=None):
    """Guarda el modelo con joblib y, al lado, <ruta>.json con su SHA-256 y los metadatos.

    metadatos tiene que incluir familia, representacion, semillas e hiperparametros
    (un diccionario vacío si no hay: el Cox no tiene ni semillas ni hiperparámetros). datos: diccionario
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


def puntuacion_definitiva(ruta_registro, ficha, cohorte):
    """Fila de la puntuación no exploratoria en la cohorte del modelo, o de otro de su familia,
    representación y semillas; None si no la hay."""
    k = clave(ficha)
    r = leer(ruta_registro)
    r = r[(r["cohorte"] == cohorte) & (r["exploratorio"] == "no")]
    mismo = r["modelo_sha256"] == k["modelo_sha256"]
    gemelo = ((r["familia"] == k["familia"]) & (r["representacion"] == k["representacion"])
              & (r["semillas"] == k["semillas"]))
    r = r[mismo | gemelo]
    return None if r.empty else r.iloc[0].to_dict()


def ya_puntuado(ruta_registro, ficha, cohorte):
    """True si ese modelo tiene la puntuación definitiva de la cohorte (el mismo hash)."""
    fila = puntuacion_definitiva(ruta_registro, ficha, cohorte)
    return fila is not None and fila["modelo_sha256"] == ficha["modelo_sha256"]


def reservar(ruta_registro, ficha, cohorte, exploratorio=False):
    """Para con YaPuntuado si ya hay una puntuación definitiva y esta vez no es exploratoria."""
    if exploratorio:
        return
    fila = puntuacion_definitiva(ruta_registro, ficha, cohorte)
    if fila is None:
        return
    sha = ficha["modelo_sha256"]
    if fila["modelo_sha256"] == sha:
        motivo = f"El modelo {sha[:12]} ya se puntuó en {cohorte}."
    else:
        motivo = (f"El modelo {sha[:12]} tiene la misma familia, representación y semillas que "
                  f"{fila['modelo_sha256'][:12]}, que ya se puntuó en {cohorte}.")
    raise YaPuntuado(motivo + " Una nueva puntuación solo puede ser exploratoria (--exploratorio).")


def anotar(ruta_registro, ficha, cohorte, modelo="", exploratorio=False, commit=None):
    """Añade una fila al registro (después de guardar las puntuaciones)."""
    reservar(ruta_registro, ficha, cohorte, exploratorio)
    commit, cambios = commit if commit is not None else commit_actual()
    fila = pd.DataFrame([{"fecha": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                          "modelo": modelo, **clave(ficha), "cohorte": cohorte,
                          "commit": commit + ("+cambios" if cambios else ""),
                          "exploratorio": "sí" if exploratorio else "no"}], columns=COLUMNAS)
    ruta_registro = Path(ruta_registro)
    ruta_registro.parent.mkdir(parents=True, exist_ok=True)
    nuevo = not ruta_registro.exists()
    fila.to_csv(ruta_registro, sep="\t", index=False, header=nuevo, mode="a", lineterminator="\n")
    return fila.iloc[0].to_dict()
