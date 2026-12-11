"""Estandarización por cohorte y mapa de plataformas (#28).

    python tfm/src/build_platform_map.py            # usa la caché de expresión si existe
    python tfm/src/build_platform_map.py --rehacer  # la vuelve a generar desde los snapshots

Escribe:
- tfm/01_discovery/private/ (por paciente, fuera de git):
  - expresion_universo_<cohorte>.parquet: pacientes x genes del universo común, en log2.
  - pca_cohortes.tsv: coordenadas de la PCA conjunta antes y después del z-score.
  - pca_lotes.tsv: coordenadas de la PCA de cada cohorte, sobre su z-score.
- tfm/04_report/ (agregado):
  - pca_cohortes.png: PCA de las tres cohortes juntas, antes y después del z-score.
  - pca_lotes.png: PCA de cada cohorte, coloreada por sus variables de lote.
  - pca_varianza.tsv: varianza explicada por las 10 primeras componentes de cada PCA.
  - lotes_r2.tsv: R² de cada variable de lote (y de la cohorte en la PCA conjunta)
    sobre las 10 primeras componentes, y su media ponderada por la varianza. El PAM50
    se incluye como referencia biológica con la que comparar.
  - expresion_universo.tsv: pacientes, genes, valores ausentes y genes sin variación.
  - composicion_protocolo.tsv: composición clínica de SCAN-B por protocolo de librería
    (covariables principales, grado y PAM50), con el formato de composicion_cohortes.tsv.
    Justifica corregir el protocolo con un z-score por protocolo como sensibilidad.

Las variables de lote se reportan, pero no entran en ningún modelo (plan, sección 2).
"""

import argparse
import logging

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402

import clinical  # noqa: E402
import data  # noqa: E402
import expression  # noqa: E402
import genes  # noqa: E402
from config import load_config, log_versions  # noqa: E402

log = logging.getLogger("tfm")
N_COMPONENTES = 10
COLORES = {"scanb": "#1b6ca8", "metabric": "#d1495b", "tcga_brca": "#66a182"}


# ---------------------------------------------------------------- variables de lote

def lotes(cfg, cohorte, clinica):
    """Variables de lote conocidas de cada paciente, en el orden de la tabla clínica."""
    if cohorte == "scanb":
        c = data.scanb_clinical(cfg).set_index("GEX.assay")
        filas = c.reindex(clinica["muestra"])
        return pd.DataFrame({"secuenciador": filas["SequencerSerial"].to_numpy(),
                             "protocolo_libreria": filas["LibraryProtocol"].to_numpy()},
                            index=clinica["paciente"])
    if cohorte == "metabric":
        paciente, _ = data.metabric_clinical(cfg)
        sub = paciente.set_index("PATIENT_ID")["COHORT"].reindex(clinica["paciente"])
        return pd.DataFrame({"subcohorte": sub.map(lambda v: None if pd.isna(v) else f"{int(v)}").to_numpy()},
                            index=clinica["paciente"])
    if cohorte == "tcga_brca":
        # TCGA-XX-XXXX: XX es el centro de origen (tissue source site)
        return pd.DataFrame({"centro_origen": clinica["paciente"].str.slice(5, 7).to_numpy()},
                            index=clinica["paciente"])
    raise ValueError(cohorte)


def composicion_protocolo(clinica, protocolo):
    """Composición clínica de SCAN-B por protocolo de librería (n y %), sin datos por paciente."""
    protocolo = pd.Series(np.asarray(protocolo), index=clinica.index)
    orden = protocolo.value_counts().index
    tablas = {p: clinica[protocolo == p] for p in orden}
    tabla = clinical.composicion(tablas).rename(columns={"cohorte": "protocolo"})
    tabla.insert(0, "cohorte", "scanb")
    return tabla


def r2_por_componente(componentes, grupos):
    """R² y R² ajustado de un factor sobre cada componente (ANOVA de una vía)."""
    ok = pd.notna(grupos)
    pcs, g = np.asarray(componentes, dtype=float)[ok], pd.Series(np.asarray(grupos)[ok])
    n, k = len(g), g.nunique()
    filas = []
    for j in range(pcs.shape[1]):
        y = pcs[:, j]
        medias = pd.Series(y).groupby(g.to_numpy()).transform("mean").to_numpy()
        total = np.sum((y - y.mean()) ** 2)
        r2 = 1 - np.sum((y - medias) ** 2) / total
        ajustado = 1 - (1 - r2) * (n - 1) / (n - k) if n > k else np.nan
        filas.append((r2, ajustado))
    return np.array(filas), n, k


def filas_r2(cohorte, variable, componentes, varianza, grupos):
    r2, n, k = r2_por_componente(componentes, grupos)
    varianza = np.asarray(varianza, dtype=float)
    filas = [{"cohorte": cohorte, "variable": variable, "niveles": k, "pacientes": n,
              "componente": f"PC{j + 1}", "varianza_explicada": round(float(varianza[j]), 4),
              "r2": round(float(r2[j, 0]), 4), "r2_ajustado": round(float(r2[j, 1]), 4)} for j in range(len(varianza))]
    peso = varianza / varianza.sum()
    filas.append({"cohorte": cohorte, "variable": variable, "niveles": k, "pacientes": n,
                  "componente": f"PC1-{len(varianza)} ponderado", "varianza_explicada": round(float(varianza.sum()), 4),
                  "r2": round(float(peso @ r2[:, 0]), 4), "r2_ajustado": round(float(peso @ r2[:, 1]), 4)})
    return filas


# ---------------------------------------------------------------- PCA

def pca(matriz, semilla):
    modelo = PCA(n_components=N_COMPONENTES, svd_solver="randomized", random_state=semilla)
    coordenadas = modelo.fit_transform(matriz)
    return coordenadas, modelo.explained_variance_ratio_


def rellenar_con_media(x):
    """Ausentes de cada gen sustituidos por su media en la cohorte (solo para la PCA)."""
    return x.fillna(x.mean())


def tabla_coordenadas(coordenadas, cohortes, pacientes, **extra):
    t = pd.DataFrame(coordenadas, columns=[f"PC{j + 1}" for j in range(coordenadas.shape[1])])
    t.insert(0, "paciente", pacientes)
    t.insert(0, "cohorte", cohortes)
    for k, v in reversed(list(extra.items())):
        t.insert(0, k, v)
    return t


def figura_cohortes(coord, varianza, ruta):
    fig, ejes = plt.subplots(1, 2, figsize=(11, 5))
    for eje, momento, titulo in zip(ejes, ["log2", "zscore"],
                                    ["Antes: log2 de cada plataforma", "Después: z-score por gen en cada cohorte"]):
        sub = coord[coord["momento"] == momento]
        for cohorte in expression.COHORTES:
            c = sub[sub["cohorte"] == cohorte]
            eje.scatter(c["PC1"], c["PC2"], s=3, alpha=0.4, color=COLORES[cohorte],
                        label=f"{expression.NOMBRES[cohorte]} (n = {len(c):,})".replace(",", "."), rasterized=True)
        v = varianza[momento]
        eje.set_xlabel(f"PC1 ({100 * v[0]:.1f} %)")
        eje.set_ylabel(f"PC2 ({100 * v[1]:.1f} %)")
        eje.set_title(titulo, fontsize=11)
    ejes[0].legend(markerscale=4, frameon=False, fontsize=9)
    fig.suptitle("PCA de las tres cohortes sobre el universo común (18.318 genes)", fontsize=12)
    fig.tight_layout()
    fig.savefig(ruta, dpi=150)
    plt.close(fig)


def figura_lotes(paneles, ruta, max_niveles=8):
    fig, ejes = plt.subplots(1, len(paneles), figsize=(5 * len(paneles), 4.6))
    for eje, (titulo, coord, varianza, grupos) in zip(np.atleast_1d(ejes), paneles):
        g = pd.Series(grupos).fillna("no consta").astype(str)
        frecuentes = g.value_counts().index[:max_niveles]
        g = g.where(g.isin(frecuentes), "otros")
        for nivel in list(frecuentes) + (["otros"] if (g == "otros").any() else []):
            m = (g == nivel).to_numpy()
            eje.scatter(coord[m, 0], coord[m, 1], s=3, alpha=0.5, label=f"{nivel} ({m.sum()})", rasterized=True)
        eje.set_xlabel(f"PC1 ({100 * varianza[0]:.1f} %)")
        eje.set_ylabel(f"PC2 ({100 * varianza[1]:.1f} %)")
        eje.set_title(titulo, fontsize=10)
        eje.legend(markerscale=4, frameon=False, fontsize=7)
    fig.suptitle("PCA de cada cohorte (z-score) coloreada por sus variables de lote", fontsize=12)
    fig.tight_layout()
    fig.savefig(ruta, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- main

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rehacer", action="store_true", help="regenerar la caché de expresión")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    cfg = load_config()
    log_versions(cfg)
    semilla = cfg["seeds"]["reproducibility"]
    privado = cfg["paths"]["discovery"] / "private"
    informe = cfg["paths"]["report"]
    privado.mkdir(parents=True, exist_ok=True)
    informe.mkdir(parents=True, exist_ok=True)

    # 1. Expresión sobre el universo común
    matrices, resumen, maps = {}, [], None
    for cohorte in expression.COHORTES:
        try:
            if args.rehacer:
                raise FileNotFoundError
            x = expression.cargar(cfg, cohorte)
        except (FileNotFoundError, ValueError):
            log.info("== %s: generando la expresión sobre el universo común", cohorte)
            maps = maps or genes.hgnc_maps(data.hgnc(cfg))
            x = expression.expresion_universo(cfg, cohorte, maps)
            expression.guardar(cfg, cohorte, x)
        z = expression.ZScore().fit(x)
        resumen.append({"cohorte": cohorte, "pacientes": x.shape[0], "genes": x.shape[1],
                        "valores_ausentes": int(x.isna().to_numpy().sum()),
                        "genes_con_ausentes": int(x.isna().any().sum()),
                        "genes_sin_variacion": int(z.constantes_.sum())})
        log.info("%s", resumen[-1])
        matrices[cohorte] = x
    pd.DataFrame(resumen).to_csv(informe / "expresion_universo.tsv", sep="\t", index=False, lineterminator="\n")

    cohortes = np.concatenate([[c] * len(matrices[c]) for c in expression.COHORTES])
    pacientes = np.concatenate([matrices[c].index.to_numpy() for c in expression.COHORTES])

    # 2. PCA conjunta antes y después del z-score
    juntas = {
        "log2": pd.concat([rellenar_con_media(matrices[c]) for c in expression.COHORTES]).to_numpy(np.float32),
        "zscore": np.vstack([expression.ZScore(sustituir_nan=True).fit_transform(matrices[c]).to_numpy(np.float32)
                             for c in expression.COHORTES]),
    }
    coord, varianzas, filas_lotes, filas_var = [], {}, [], []
    for momento, matriz in juntas.items():
        componentes, varianza = pca(matriz, semilla)
        varianzas[momento] = varianza
        coord.append(tabla_coordenadas(componentes, cohortes, pacientes, momento=momento))
        filas_lotes += filas_r2(f"todas ({momento})", "cohorte", componentes, varianza, cohortes)
        filas_var += [{"pca": f"conjunta ({momento})", "componente": f"PC{j + 1}",
                       "varianza_explicada": round(float(v), 4)} for j, v in enumerate(varianza)]
        log.info("PCA conjunta (%s): R² de la cohorte en PC1 = %.3f", momento, filas_lotes[-N_COMPONENTES - 1]["r2"])
    del juntas
    coord = pd.concat(coord, ignore_index=True)
    coord.to_csv(privado / "pca_cohortes.tsv", sep="\t", index=False, lineterminator="\n", float_format="%.5g")
    figura_cohortes(coord, varianzas, informe / "pca_cohortes.png")

    # 3. Dentro de cada cohorte, variables de lote frente a las 10 primeras componentes
    paneles, coord_lotes = [], []
    for cohorte in expression.COHORTES:
        x = matrices[cohorte]
        cl = expression.clinica(cfg, cohorte)
        lote = lotes(cfg, cohorte, cl)
        componentes, varianza = pca(expression.ZScore(sustituir_nan=True).fit_transform(x).to_numpy(np.float32), semilla)
        coord_lotes.append(tabla_coordenadas(componentes, cohorte, x.index.to_numpy()))
        filas_var += [{"pca": expression.NOMBRES[cohorte], "componente": f"PC{j + 1}",
                       "varianza_explicada": round(float(v), 4)} for j, v in enumerate(varianza)]
        # PAM50 como referencia biológica con la que comparar el peso de los lotes
        filas_lotes += filas_r2(cohorte, "pam50 (referencia biológica)", componentes, varianza,
                                cl["pam50"].to_numpy(dtype=object))
        for variable in lote.columns:
            filas_lotes += filas_r2(cohorte, variable, componentes, varianza, lote[variable].to_numpy())
            paneles.append((f"{expression.NOMBRES[cohorte]}: {variable.replace('_', ' ')}",
                            componentes, varianza, lote[variable].to_numpy()))
            log.info("%s, %s: %s", cohorte, variable, lote[variable].value_counts(dropna=False).head(8).to_dict())
        if cohorte == "scanb":
            log.info("SCAN-B, secuenciador x protocolo:\n%s", pd.crosstab(lote["secuenciador"], lote["protocolo_libreria"]))
            composicion_protocolo(cl, lote["protocolo_libreria"]).to_csv(
                informe / "composicion_protocolo.tsv", sep="\t", index=False, lineterminator="\n")
    pd.concat(coord_lotes, ignore_index=True).to_csv(privado / "pca_lotes.tsv", sep="\t", index=False,
                                                     lineterminator="\n", float_format="%.5g")
    figura_lotes(paneles, informe / "pca_lotes.png")

    pd.DataFrame(filas_lotes).to_csv(informe / "lotes_r2.tsv", sep="\t", index=False, lineterminator="\n")
    pd.DataFrame(filas_var).to_csv(informe / "pca_varianza.tsv", sep="\t", index=False, lineterminator="\n")
    log.info("Tablas y figuras en %s", informe)


if __name__ == "__main__":
    main()
