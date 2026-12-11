"""Lectura de tfm/config.yaml.

Uso en los scripts:

    from config import load_config, log_versions
    cfg = load_config()
    log_versions(cfg)

Ejecutado directamente (python tfm/src/config.py) imprime las versiones
de cada dataset y las semillas.
"""

import logging
import os
from pathlib import Path

import yaml

TFM_DIR = Path(__file__).resolve().parents[1]
CONFIG_FILE = TFM_DIR / "config.yaml"

log = logging.getLogger("tfm")


def load_config(path=CONFIG_FILE):
    """Lee config.yaml y convierte las rutas en absolutas.

    Las rutas de paths son relativas a tfm/. TFM_DATA_DIR, si existe,
    sustituye a paths.data.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"No se encuentra la configuración: {path}")
    with open(path, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)

    cfg["paths"] = {k: TFM_DIR / v for k, v in cfg["paths"].items()}
    data_dir = os.environ.get("TFM_DATA_DIR")
    if data_dir:
        cfg["paths"]["data"] = Path(data_dir)
    return cfg


def data_path(cfg, relative):
    """Ruta absoluta de un fichero de datos dado en config.yaml."""
    return cfg["paths"]["data"] / relative


def log_versions(cfg, logger=log):
    """Escribe en el log la versión de cada dataset y las semillas."""
    logger.info("Configuración: %s", CONFIG_FILE)
    logger.info("Datos: %s", cfg["paths"]["data"])
    for name, ds in cfg["datasets"].items():
        version = ds.get("version") or "PENDIENTE"
        extra = [f"{k}={ds[k]}" for k in ("clinical_version", "downloaded") if ds.get(k)]
        suffix = f" ({', '.join(extra)})" if extra else ""
        logger.info("  %-10s %s%s", name, version, suffix)
    seeds = cfg["seeds"]
    logger.info("Semillas: reproducibilidad=%s, modelos=%s, regulones barajados=%s",
                seeds["reproducibility"], seeds["models"], seeds.get("shuffled_regulons"))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    log_versions(load_config())
