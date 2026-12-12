"""Actividades de TF de las tres cohortes y valores fuera del rango de SCAN-B (#29).

    python tfm/src/build_tf_activity.py [--rehacer]

Cada cohorte se ajusta sobre sí misma (z-score con sus medias y DE, y ULM), que es
la armonización que fija el plan para METABRIC y TCGA-BRCA. En SCAN-B, ajustar sobre
toda la cohorte solo sirve para describir y para la referencia de rango: en la CV el
transformador se ajusta en cada pliegue de entrenamiento.

Salidas:
  - private/actividades_<cohorte>.parquet: pacientes x 769 TFs.
  - 04_report/fuera_de_rango_tf.tsv: por TF, fracción de valores de METABRIC y de
    TCGA-BRCA por debajo y por encima del rango de SCAN-B. Se mide sobre las entradas
    del modelo, es decir, con las actividades estandarizadas dentro de cada cohorte
    (plan, sección 3).
  - 04_report/fuera_de_rango.tsv: resumen por cohorte (cuantiles de esa fracción y
    TFs que superan el 1 %, el 5 % y el 10 %).
  - 04_report/actividades_tf.tsv: dimensiones y comprobaciones de cada cohorte, y
    de la red barajada con cada semilla.
  - 04_report/collectri_signos.tsv: cómo se decidió el signo de las aristas de la red
    (columna sign_decision de CollecTRI) y cuántos TFs dependen del signo por defecto.
  - 04_report/validacion_tf.tsv: AUC de un panel de TFs conocidos en cáncer de mama
    frente al estado ER o al grado 3, con la expresión del TF y con su actividad
    calculada con todas las dianas, solo las de signo PMID o solo las de signo por defecto.
  - 04_report/esr1_proliferacion.tsv: si la inversión de ESR1 frente al ER viene de las
    dianas de signo por defecto que son genes de proliferación (hipótesis del #29). Quita
    esas dianas con tres definiciones (dianas de E2F1 o FOXM1 en CollecTRI; Spearman >= 0,3
    con la puntuación de proliferación de PAM50, en toda la cohorte o solo en ER+) y, como
    control, el mismo número de dianas más altas en ER- que no van con la proliferación.
"""

import argparse
import logging
import sys
import time
from pathlib import Path

import decoupler as dc
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))

import data  # noqa: E402
import expression  # noqa: E402
import genes  # noqa: E402
import tf_activity  # noqa: E402
from config import load_config, log_versions  # noqa: E402

log = logging.getLogger("tf_activity")
UMBRALES = (0.01, 0.05, 0.10)


def ruta_actividades(cfg, cohorte):
    return cfg["paths"]["discovery"] / "private" / f"actividades_{cohorte}.parquet"


def red_con_signo(cfg, maps, universo):
    """CollecTRI traducida con la columna sign_decision, dianas en el universo y TFs válidos."""
    red, _ = genes.collectri_hgnc(data.collectri(cfg), maps)
    red = red[red["target"].isin(set(universo))]
    return red[red["source"].isin(tf_activity.tfs_validos(red, universo))]


def signos_collectri(red):
    """Origen del signo de las aristas: PMID (artículos), regulon (mayoría del TF) o por defecto."""
    filas = [{"medida": f"aristas con signo '{k}'", "valor": int(n), "fraccion": round(n / len(red), 4)}
             for k, n in red["sign_decision"].value_counts().items()]
    por_defecto = red["sign_decision"].eq("default activation").groupby(red["source"]).mean()
    n_tfs = len(por_defecto)
    filas += [
        {"medida": "TFs con al menos 5 dianas", "valor": n_tfs, "fraccion": 1.0},
        {"medida": "TFs con más de la mitad de dianas con signo por defecto",
         "valor": int((por_defecto > 0.5).sum()), "fraccion": round(float((por_defecto > 0.5).mean()), 4)},
    ]
    pmid = red[red["sign_decision"] == "PMID"]
    n = len(tf_activity.tfs_validos(pmid, pmid["target"].unique()))
    filas.append({"medida": "TFs con al menos 5 dianas usando solo aristas con signo PMID",
                  "valor": n, "fraccion": round(n / n_tfs, 4)})
    return pd.DataFrame(filas)


# TFs con un comportamiento conocido en cáncer de mama: más activos en los tumores ER+
# (programa luminal) o en los de grado 3 (proliferación)
PANEL = {"er": ["ESR1", "GATA3", "FOXA1", "MYB", "PGR", "SPDEF", "XBP1"],
         "grado 3": ["E2F1", "E2F2", "E2F3", "TFDP1", "FOXM1", "MYBL2", "MYC"]}
SUBREDES = {"completa": None, "pmid": "PMID", "defecto": "default activation"}


def validacion_tf(cfg, red, actividades):
    """AUC de la expresión y de la actividad de los TFs del panel frente al estado ER o al grado 3.

    La actividad se calcula con todas las dianas y con solo las de signo PMID o solo las
    de signo por defecto. TCGA-BRCA no tiene grado, así que solo entra frente a ER.
    """
    filas = []
    tfs = sorted({tf for lista in PANEL.values() for tf in lista})
    sub = red[red["source"].isin(tfs)]
    for cohorte in expression.COHORTES:
        x = expression.cargar(cfg, cohorte)
        cl = expression.clinica(cfg, cohorte)
        z = expression.ZScore(sustituir_nan=True).fit_transform(x)
        act = {}
        for nombre, signo in SUBREDES.items():
            r = sub if signo is None else sub[sub["sign_decision"] == signo]
            act[nombre], _ = dc.mt.ulm(z, r[["source", "target", "weight"]], tmin=tf_activity.TMIN, empty=False)
        guardada = actividades[cohorte][act["completa"].columns].to_numpy()
        if not np.allclose(act["completa"].to_numpy(), guardada, atol=1e-4):
            raise ValueError(f"{cohorte}: la actividad del panel no coincide con la guardada")
        er = cl["er"].to_numpy()
        grado = pd.to_numeric(cl["grado"], errors="coerce").to_numpy()
        clases = {"er": (np.isin(er, ["Positivo", "Negativo"]), er == "Positivo"),
                  "grado 3": (np.isin(grado, [1, 2, 3]), grado == 3)}
        for frente_a, lista in PANEL.items():
            ok, positivo = clases[frente_a]
            y = positivo[ok].astype(int)
            if y.sum() == 0 or y.sum() == len(y):
                continue
            for tf in lista:
                dianas = sub[sub["source"] == tf]
                fila = {"cohorte": expression.NOMBRES[cohorte], "frente_a": frente_a, "tf": tf,
                        "positivos": int(y.sum()), "negativos": int(len(y) - y.sum()), "dianas": len(dianas),
                        "dianas_signo_defecto": int((dianas["sign_decision"] == "default activation").sum()),
                        "auc_expresion": round(roc_auc_score(y, x[tf].to_numpy()[ok]), 3)}
                for nombre, es in act.items():
                    fila[f"auc_actividad_{nombre}"] = (round(roc_auc_score(y, es[tf].to_numpy()[ok]), 3)
                                                       if tf in es else np.nan)
                filas.append(fila)
        log.info("%s: panel de validación calculado", expression.NOMBRES[cohorte])
    return pd.DataFrame(filas)


# Los 11 genes de proliferación de PAM50 (Nielsen et al. 2010); su media en z es la puntuación de proliferación
PROLIFERACION_PAM50 = ["BIRC5", "CCNB1", "CDC20", "NUF2", "CEP55", "NDC80", "MKI67", "PTTG1", "RRM2", "TYMS", "UBE2C"]
CORRELACION_PROLIFERACION = 0.3   # Spearman mínima de una diana con la puntuación de proliferación
CONTROL_SIN_PROLIFERACION = 0.1   # las dianas del control tienen Spearman menor que esto dentro de ER+


def conjuntos_proliferacion(z, positivo, dianas, red):
    """Dianas de signo por defecto de ESR1 que cuentan como proliferación, con tres definiciones, y un control.

    z: pacientes x genes en z-score; positivo: booleano ER+ (ER desconocido, False);
    dianas: dianas de signo por defecto de ESR1. El control son tantas dianas como en la
    definición dentro de ER+, las más altas en ER- entre las que no van con la proliferación.
    """
    prolif = z[PROLIFERACION_PAM50].mean(axis=1)
    zd = z[list(dianas)]
    r_todas = zd.rank().corrwith(prolif.rank())
    r_er_pos = zd[positivo].rank().corrwith(prolif[positivo].rank())
    conjuntos = {
        "dianas de E2F1 o FOXM1": set(red.loc[red["source"].isin(["E2F1", "FOXM1"]), "target"]) & set(dianas),
        f"Spearman >= {CORRELACION_PROLIFERACION} con la proliferación": set(r_todas[r_todas >= CORRELACION_PROLIFERACION].index),
        f"Spearman >= {CORRELACION_PROLIFERACION} con la proliferación dentro de ER+":
            set(r_er_pos[r_er_pos >= CORRELACION_PROLIFERACION].index),
    }
    return conjuntos, r_er_pos


def esr1_proliferacion(cfg, red):
    """AUC de la actividad de ESR1 frente al ER quitando dianas de signo por defecto de proliferación, y un control."""
    esr1 = red[red["source"] == "ESR1"]
    defecto = esr1["sign_decision"] == "default activation"
    dianas = esr1.loc[defecto, "target"].tolist()
    filas = []
    for cohorte in expression.COHORTES:
        x = expression.cargar(cfg, cohorte)
        cl = expression.clinica(cfg, cohorte)
        z = expression.ZScore(sustituir_nan=True).fit_transform(x)
        ok = cl["er"].isin(["Positivo", "Negativo"]).to_numpy()
        positivo = (cl["er"] == "Positivo").to_numpy()
        y = positivo[ok]
        conjuntos, r_er_pos = conjuntos_proliferacion(z, positivo, dianas, red)
        dentro = conjuntos[f"Spearman >= {CORRELACION_PROLIFERACION} con la proliferación dentro de ER+"]
        auc_dianas = pd.Series({g: roc_auc_score(y, z[g].to_numpy()[ok]) for g in dianas})
        candidatas = auc_dianas[~auc_dianas.index.isin(dentro) & (r_er_pos.reindex(auc_dianas.index) < CONTROL_SIN_PROLIFERACION)]
        conjuntos["control: mismo número que dentro de ER+, dianas más altas en ER- sin proliferación"] = set(
            candidatas.nsmallest(len(dentro)).index)
        redes = [("ninguna", "completa", esr1), ("ninguna", "solo signo PMID", esr1[esr1["sign_decision"] == "PMID"]),
                 ("ninguna", "solo signo por defecto", esr1[defecto])]
        for nombre, quitar in conjuntos.items():
            fuera = esr1["target"].isin(quitar)
            redes += [(nombre, "solo signo por defecto", esr1[defecto & ~fuera]),
                      (nombre, "completa", esr1[~(defecto & fuera)])]
        for quitadas, nombre, r in redes:
            es, _ = dc.mt.ulm(z, r[["source", "target", "weight"]], tmin=tf_activity.TMIN, empty=False)
            n_fuera = 0 if quitadas == "ninguna" else len(conjuntos[quitadas])
            filas.append({"cohorte": expression.NOMBRES[cohorte], "dianas_por_defecto_quitadas": quitadas,
                          "n_quitadas": n_fuera, "red_esr1": nombre, "dianas": len(r),
                          "auc_actividad_er": round(roc_auc_score(y, es["ESR1"].to_numpy()[ok]), 3)})
        log.info("%s: ESR1 y dianas de proliferación calculado", expression.NOMBRES[cohorte])
    return pd.DataFrame(filas)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--rehacer", action="store_true", help="recalcula aunque existan las actividades")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    cfg = load_config()
    log_versions(cfg, log)

    maps = genes.hgnc_maps(data.hgnc(cfg))
    red = tf_activity.red_collectri(cfg, maps)
    universo = expression.universo(cfg)
    log.info("Red: %d pares TF-diana dentro del universo, %d TFs con al menos %d dianas",
             len(red), len(tf_activity.tfs_validos(red, universo)), tf_activity.TMIN)

    actividades, filas = {}, []
    for cohorte in expression.COHORTES:
        ruta = ruta_actividades(cfg, cohorte)
        x = expression.cargar(cfg, cohorte)   # caché de build_platform_map.py (#28)
        if ruta.exists() and not args.rehacer:
            a = pd.read_parquet(ruta)
        else:
            t = time.time()
            a = tf_activity.ActividadTF(red).fit_transform(x).astype("float32")
            ruta.parent.mkdir(parents=True, exist_ok=True)
            a.to_parquet(ruta)
            log.info("%s: ULM en %.0f s", expression.NOMBRES[cohorte], time.time() - t)
        if list(a.index) != list(x.index):
            raise ValueError(f"{cohorte}: las actividades no tienen las pacientes de la expresión")
        actividades[cohorte] = a
        filas.append({"cohorte": expression.NOMBRES[cohorte], "red": "CollecTRI", "pacientes": a.shape[0],
                      "tfs": a.shape[1], "valores_no_finitos": int((~np.isfinite(a.to_numpy())).sum()),
                      "media": round(float(a.to_numpy().mean()), 3), "de": round(float(a.to_numpy().std()), 3)})
        log.info("%s: %d x %d", expression.NOMBRES[cohorte], *a.shape)

    # La red barajada se comprueba en SCAN-B: mismos TFs y poca relación con las actividades reales
    x = expression.cargar(cfg, "scanb")
    real = actividades["scanb"]
    for semilla in cfg["seeds"]["shuffled_regulons"]:
        barajada = tf_activity.barajar_red(red, universo, semilla)
        a = tf_activity.ActividadTF(barajada).fit_transform(x).reindex(columns=real.columns)
        cor = [np.corrcoef(real[tf], a[tf])[0, 1] for tf in real.columns]
        filas.append({"cohorte": "SCAN-B", "red": f"barajada (semilla {semilla})", "pacientes": a.shape[0],
                      "tfs": int(a.notna().all().sum()), "valores_no_finitos": int((~np.isfinite(a.to_numpy())).sum()),
                      "media": round(float(np.nanmean(a.to_numpy())), 3), "de": round(float(np.nanstd(a.to_numpy())), 3),
                      "cor_mediana_con_real": round(float(np.nanmedian(np.abs(cor))), 3)})
        log.info("Red barajada %d: |r| mediana con la real = %.3f", semilla, np.nanmedian(np.abs(cor)))

    informe = cfg["paths"]["report"]
    pd.DataFrame(filas).to_csv(informe / "actividades_tf.tsv", sep="\t", index=False, lineterminator="\n")

    # Fuera del rango de SCAN-B, sobre las actividades estandarizadas en cada cohorte
    entradas = {c: expression.ZScore().fit_transform(a) for c, a in actividades.items()}
    por_tf, resumen = [], []
    for cohorte in ("metabric", "tcga_brca"):
        f = tf_activity.fuera_de_rango(entradas["scanb"], entradas[cohorte])
        por_tf.append(f.add_prefix(f"{cohorte}_"))
        fila = {"cohorte": expression.NOMBRES[cohorte], "tfs": len(f), "valores": int(actividades[cohorte].size),
                "fraccion_global": round(float(f.fuera.mean()), 4)}
        for q in (0.5, 0.9, 0.99, 1.0):
            fila[f"tf_q{int(q * 100)}"] = round(float(f.fuera.quantile(q)), 4)
        for u in UMBRALES:
            fila[f"tfs_mas_{int(u * 100)}pct"] = int((f.fuera > u).sum())
        resumen.append(fila)
        log.info("%s: %.2f %% de los valores fuera del rango de SCAN-B; %d TFs por encima del 5 %%",
                 expression.NOMBRES[cohorte], 100 * fila["fraccion_global"], fila["tfs_mas_5pct"])
    pd.concat(por_tf, axis=1).round(4).rename_axis("tf").to_csv(informe / "fuera_de_rango_tf.tsv", sep="\t", lineterminator="\n")
    pd.DataFrame(resumen).to_csv(informe / "fuera_de_rango.tsv", sep="\t", index=False, lineterminator="\n")

    # Origen de los signos de CollecTRI y su efecto sobre TFs de comportamiento conocido
    red_signo = red_con_signo(cfg, maps, universo)
    signos_collectri(red_signo).to_csv(informe / "collectri_signos.tsv", sep="\t", index=False, lineterminator="\n")
    validacion_tf(cfg, red_signo, actividades).to_csv(informe / "validacion_tf.tsv", sep="\t", index=False, lineterminator="\n")
    esr1_proliferacion(cfg, red_signo).to_csv(informe / "esr1_proliferacion.tsv", sep="\t", index=False,
                                              lineterminator="\n")


if __name__ == "__main__":
    main()
