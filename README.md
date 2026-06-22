# Caracterización transcriptómica del cáncer de mama triple negativo mediante el análisis bioinformático de la cohorte SCAN-B

TFG de Christian Sendón (c.sendon@udc.es)

Pipeline en **R / Bioconductor** que parte de los datos FPKM de RNA-seq de la cohorte
SCAN-B y, comparando el subtipo molecular **Basal** (proxy del TNBC) frente al resto de
subtipos, obtiene su firma de expresión diferencial, la interpreta funcionalmente con GSEA
y evalúa su valor pronóstico mediante análisis de supervivencia.

> Si solo quieres reproducir el trabajo, ve directamente a
> [Cómo reproducir el análisis](#cómo-reproducir-el-análisis). El contexto biológico y la
> justificación metodológica están en [Contexto del proyecto](#contexto-del-proyecto).

---

## Cómo reproducir el análisis

### 1. Requisitos del entorno

| Componente | Versión recomendada |
|------------|---------------------|
| R          | ≥ 4.3               |
| RStudio    | Cualquier versión reciente (knit de los `.Rmd`) |
| RAM        | ≥ 16 GB (la matriz de expresión completa es pesada) |

El proyecto usa paquetes de **CRAN** y de **Bioconductor**. Instálalos una sola vez:

```r
# CRAN
install.packages(c(
  "tidyverse", "data.table", "readxl", "irlba", "pheatmap",
  "ggrepel", "ggVennDiagram", "knitr", "msigdbr",
  "survival", "survminer", "mice"
))

# Bioconductor
if (!requireNamespace("BiocManager", quietly = TRUE)) install.packages("BiocManager")
BiocManager::install(c(
  "limma", "edgeR", "org.Hs.eg.db",
  "clusterProfiler", "enrichplot", "fgsea"
))
```

### 2. Conseguir los datos

Los datos **no se versionan** en este repositorio (están en `.gitignore` por tamaño y por
licencia). Tras clonar, hay que descargarlos del dataset de SCAN-B en Mendeley Data y
colocarlos bajo `data/`:

> **Fuente:** <https://data.mendeley.com/datasets/yzxtxn4nmd/3>

El pipeline espera estos dos ficheros de entrada:

| Ruta esperada | Contenido |
|---------------|-----------|
| `data/StringTie FPKM Gene Data unadjusted/SCANB.9206.mymatrix.txt` | Matriz de expresión FPKM (genes × muestras) |
| `data/Supplemental Data Table/Supplementary Data Table 1 - 2023-01-13.xlsx` | Metadatos clínicos (subtipo PAM50, IHC, supervivencia, variables técnicas) |

La carpeta `data/processed/` se crea automáticamente al ejecutar el primer documento; ahí se
guardan los objetos intermedios (`.rds`) que conectan unos análisis con otros.

### 3. Orden de ejecución

Los cuatro documentos `.Rmd` están numerados y **deben ejecutarse en orden**, porque cada uno
consume los `.rds` que generan los anteriores. Se ejecutan haciendo *Knit* en RStudio (o con
`rmarkdown::render("...")`).

| Orden | Documento | Qué hace | Depende de |
|:-----:|-----------|----------|------------|
| 1 | [`01_initial_analysis.Rmd`](01_initial_analysis.Rmd) | Carga FPKM y metadatos, transforma `log2(FPKM+1)`, alinea muestras, limpia genes, explora el **efecto lote** por PCA y guarda la matriz lista para `limma`. | Datos crudos en `data/` |
| 2 | [`02_DEA_GSEA.Rmd`](02_DEA_GSEA.Rmd) | **DEA** Basal vs nonBasal (PAM50) con `limma-trend` corrigiendo por *batch*, y **GSEA** (GO:BP + Hallmarks). Volcano, heatmap, boxplots. | Salidas de `01` |
| 3 | [`03_sensitivity.Rmd`](03_sensitivity.Rmd) | **Análisis de sensibilidad**: repite el DEA usando la definición clínica IHC (TNBC vs REST) y la compara con PAM50 (Venn, correlación de logFC, muestras discordantes). | Salidas de `01` y `02` |
| 4 | [`04_survival.Rmd`](04_survival.Rmd) | **Supervivencia**: Kaplan-Meier y modelos de Cox (uni/multivariante) sobre un *score* de la firma Basal, con endpoints DRFi/OS/BCFi. | Salidas de `01` y `02` |

`03` y `04` son independientes entre sí (ambos solo necesitan `01` + `02`), así que su orden
relativo es indiferente.

### 4. Outputs generados

Todos los documentos crean automáticamente las carpetas `results/`, `figures/` y
`data/processed/` si no existen.

**`data/processed/` — objetos intermedios (`.rds`, no versionados):**

| Fichero | Generado por | Uso |
|---------|:------------:|-----|
| `expr_for_limma.rds`, `meta_for_limma.rds` | `01` | Entrada de `02`, `03`, `04` |
| `results_PAM50.rds`, `sig_genes_PAM50.rds`, `gene_stat_PAM50.rds` | `02` | Entrada de `03` y `04` |

**`results/` — tablas para la memoria (`.tsv`):**

| Fichero | Origen | Contenido |
|---------|:------:|-----------|
| `DEA_PAM50_full.tsv` / `DEA_PAM50_significant.tsv` | `02` | DEA completo / solo genes significativos |
| `GSEA_GO_BP_PAM50.tsv` / `GSEA_Hallmarks_PAM50.tsv` | `02` | Enriquecimiento GO:BP y Hallmarks |
| `gsea_bp_PAM50.rds` | `02` | Objeto GSEA para reanálisis sin recalcular |
| `top20_PAM50.tsv` / `top20_IHC.tsv` | `03` | Top-20 genes DE por cada definición |
| `cox_DRFi.tsv` / `cox_OS.tsv` / `cox_BCFi.tsv` | `04` | HR, IC 95% y p-valor por endpoint |

**`figures/` — gráficos (`.png`, 300 dpi):**

- `02`: `volcano_PAM50`, `heatmap_top25_PAM50`, `boxplot_top6_PAM50`,
  `mean_variance_trend`, `GSEA_GO_BP_dotplot`, `GSEA_GO_BP_ridgeplot`
- `03`: `venn_PAM50_vs_IHC`, `scatter_logFC_PAM50_vs_IHC`,
  `discordantes_TNBC_no_Basal`, `discordantes_Basal_no_TNBC`
- `04`: `KM_DRFi_Basal_vs_nonBasal`, `KM_DRFi_cuartiles`,
  `forest_DRFi`, `forest_OS`, `forest_BCFi`

Cada `.Rmd` produce además su propio informe `.html` al hacer *Knit* (no versionado).

---

## Contexto del proyecto

### Por qué el TNBC

El cáncer de mama no es una enfermedad única, sino un grupo heterogéneo de patologías con
comportamientos clínicos radicalmente distintos. El Cáncer de Mama Triple Negativo (TNBC)
representa aproximadamente el 15-20% de los casos, pero es responsable de una cantidad
desproporcionada de las muertes por cáncer de mama.

A diferencia de los subtipos luminales (sensibles a terapia hormonal) o el subtipo HER2+
(sensible a anticuerpos monoclonales como el trastuzumab), el TNBC se define por lo que no
tiene: carece de receptores de estrógeno (ER), de progesterona (PR) y de la sobreexpresión de
la proteína HER2. Esto deja a las pacientes en un "limbo terapéutico" donde la quimioterapia
convencional sigue siendo la principal herramienta de tratamiento. El TNBC presenta:

- Una mayor tasa de recaída temprana.
- Una tendencia superior a la metástasis (especialmente a pulmón y cerebro).
- Una enorme heterogeneidad molecular que impide que todas las pacientes respondan de la
  misma forma al tratamiento.

La cohorte **SCAN-B** (Sweden Cancerome Analysis Network - Breast) es uno de los mayores
esfuerzos mundiales de secuenciación de RNA en un entorno clínico real. Su uso en este TFG
permite clasificar por perfilado transcriptómico (**PAM50**) en lugar de por
inmunohistoquímica, identificar el subtipo Basal-like con una resolución mucho más fina y
extraer la firma biológica que hace al TNBC tan agresivo.

> **Nota sobre TNBC vs Basal:** TNBC es una definición clínica (inmunohistoquímica) y
> "Basal-like" es una definición molecular (PAM50), con un solapamiento del 75-80%. El
> análisis principal compara **Basal vs resto de subtipos** (`02`), y la equivalencia entre
> ambas definiciones se valida explícitamente en el análisis de sensibilidad (`03`).

### Objetivos

1. **Procesamiento de datos:** limpieza y normalización de la cohorte SCAN-B (FPKM) para
   asegurar la comparabilidad entre muestras.
2. **Firma molecular:** análisis de expresión diferencial (DEA) para identificar genes
   específicos del fenotipo basal/triple negativo.
3. **Análisis de rutas (GSEA):** determinar qué procesos biológicos (ciclo celular, respuesta
   inmune, EMT) están significativamente activados en este subtipo.
4. **Interpretación clínica:** correlacionar la firma obtenida con la supervivencia y las
   características de agresividad.

### Decisiones metodológicas clave

- **FPKM + limma-trend:** como los datos ya vienen normalizados como FPKM, se aplica
  `log2(FPKM + 1)` para estabilizar la varianza y se usa la aproximación **limma-trend**
  (no `voom`, pensado para conteos crudos).
- **Efecto lote:** se detecta visualmente por **PCA** (`01`) y se controla incluyendo el
  *batch* como covariable en el modelo lineal (`~ 0 + group_DE + batch`), en lugar de
  pre-corregir la matriz (evita la doble corrección).
- **Umbrales:** p-valor ajustado < 0.05 y |log2FC| > 1.
- **GSEA sobre la lista completa** de genes ordenada por el estadístico *t* de `limma`; no se
  corta por un p-valor arbitrario. Colecciones: GO:BP y MSigDB Hallmarks. Se esperan rutas de
  proliferación (MYC/E2F targets), EMT y evasión inmune.
- **Supervivencia:** endpoint primario **DRFi** (estándar en biomarcadores pronósticos de
  mama, usado en Staaf et al. 2022); OS y BCFi como secundarios.

### Fases del trabajo

- **Fase 1 — Revisión bibliográfica y entorno** (≈1 mes): estado del arte del TNBC y
  preparación del entorno R.
- **Fase 2 — Análisis estadístico** (≈1.5 meses): modelos lineales con `limma` y lista de
  genes significativos.
- **Fase 3 — Análisis funcional e interpretación** (≈1 mes): GSEA contra MSigDB y redacción
  de resultados.
- **Fase 4 — Redacción de la memoria** (≈1 mes).
