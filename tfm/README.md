# TFM: modelos profundos de supervivencia y actividades de factores de transcripción

*Benchmarking deep survival models and transcription factor activity representations for cross-platform breast cancer prognosis.*
Trabajo Fin de Máster, Máster en Inteligencia Artificial (Universidade da Coruña).

El código del TFG queda en la raíz del repositorio, fijado con el tag `tfg-v1.0`. Todo el trabajo del TFM vive en esta carpeta.

## Estructura

| Carpeta | Contenido |
|---|---|
| `00_data/` | Datos descargados y copias fijas del conocimiento previo. **Fuera de git**, salvo `MANIFEST.tsv` |
| `01_discovery/` | Armonización, mapeo de genes, universo común e inferencia de actividades de TF |
| `02_internal_val/` | Validación cruzada anidada en SCAN-B |
| `03_external_val/` | Validación externa en METABRIC y TCGA-BRCA |
| `04_report/` | Tablas agregadas y figuras para la memoria |
| `src/` | Código compartido por los scripts |
| `docs/` | Plan de análisis y notas |
| `config.yaml` | Rutas, versión de cada dataset y semillas |

El repositorio es público. A GitHub solo llegan código, el manifiesto y tablas agregadas. Los modelos entrenados y cualquier resultado a nivel de paciente quedan fuera de git: estos últimos se guardan siempre en una carpeta `private/`.

## Configuración

Todos los scripts leen `config.yaml` a través de `src/config.py` y escriben en el log las versiones que usan. Para comprobar la configuración:

```bash
python tfm/src/config.py
```

Si los datos están en otra ruta (por ejemplo, en el CESGA), se indica con la variable de entorno `TFM_DATA_DIR`.

El Cox de referencia se contrasta con R (`src/cox_ref.R`) y los tests comparan las métricas con paquetes de R. Se usaron R 4.4.3 con survival 3.8.3, survC1 1.0.3, timeROC 0.4.1 y riskRegression 2026.3.11. `Rscript` se busca en la variable de entorno `TFM_RSCRIPT`, después en el `PATH` y, en Windows, en `C:/Program Files/R`. Sin R, los tests que lo necesitan se saltan.

Los tests se ejecutan con:

```bash
python -m unittest discover -s tfm/tests -v
```

## Procedencia

Para cada fichero derivado, qué script lo genera y a partir de qué fuente.

| Fichero derivado | Script | Fuente |
|---|---|---|
| `00_data/MANIFEST.tsv` | `src/download_data.py` | Mendeley, datahub de cBioPortal, material suplementario de Curtis et al. 2012 en Nature, GDC, Zenodo y HGNC, con las versiones de `config.yaml` |
| `00_data/tcga_brca/gdc_star_counts_manifest.tsv` | `src/download_data.py` | API del GDC (STAR - Counts, Primary Tumor) |
| `00_data/collectri/collectri_human.tsv` | `src/download_data.py` | `dc.op.collectri(organism="human")` de decoupler sobre Zenodo 8192729 |
| `01_discovery/genes/mapeo_<cohorte>.tsv`, `resumen_mapeo.tsv` | `src/build_gene_universe.py` | Expresión de cada cohorte y tabla de HGNC |
| `01_discovery/genes/universo_comun.txt`, `resumen_universo.tsv`, `collectri_simbolos.tsv`, `collectri_dianas.tsv` | `src/build_gene_universe.py` | Mapeo de las tres cohortes, CollecTRI y HGNC |
| `01_discovery/private/clinica_<cohorte>.tsv` (fuera de git) | `src/build_clinical.py` | Clínica de SCAN-B, METABRIC (cBioPortal, con HER2 por amplificación de ERBB2 en `data_cna.txt` y PAM50 de Curtis et al. 2012) y TCGA-BRCA (CDR y cBioPortal) |
| `04_report/hombres_excluidos.tsv`, `disponibilidad_covariables.tsv`, `composicion_cohortes.tsv`, `eventos_10_anos.tsv` | `src/build_clinical.py` | Tablas `clinica_<cohorte>.tsv` y, para el sexo en SCAN-B, su expresión |
| `01_discovery/private/expresion_universo_<cohorte>.parquet`, `pca_cohortes.tsv`, `pca_lotes.tsv` (fuera de git) | `src/build_platform_map.py` | Expresión de cada cohorte sobre el universo común, para las pacientes de `clinica_<cohorte>.tsv` |
| `04_report/pca_cohortes.png`, `pca_lotes.png`, `pca_varianza.tsv`, `lotes_r2.tsv`, `expresion_universo.tsv`, `composicion_protocolo.tsv` | `src/build_platform_map.py` | Las matrices anteriores y las variables de lote de la clínica de cada cohorte |
| `01_discovery/private/actividades_<cohorte>.parquet` (fuera de git) | `src/build_tf_activity.py` | `expresion_universo_<cohorte>.parquet` y CollecTRI traducida (#24), ULM con `tmin = 5`, cada cohorte ajustada sobre sí misma |
| `04_report/actividades_tf.tsv`, `fuera_de_rango.tsv`, `fuera_de_rango_tf.tsv`, `collectri_signos.tsv`, `validacion_tf.tsv`, `esr1_proliferacion.tsv` | `src/build_tf_activity.py` | Las actividades anteriores, la columna `sign_decision` de CollecTRI y el estado ER y el grado de `clinica_<cohorte>.tsv`; la red barajada con las semillas `seeds.shuffled_regulons` de `config.yaml` |
| `02_internal_val/private/particiones_scanb.tsv` (fuera de git) | `src/build_cv.py` | `clinica_scanb.tsv` (evento a 10 años) y protocolo de librería de la clínica de SCAN-B, con la semilla `seeds.reproducibility` de `config.yaml` |
| `04_report/particiones.tsv`, `en_riesgo.tsv` | `src/build_cv.py` | Las particiones anteriores y `clinica_<cohorte>.tsv` |
| `03_external_val/private/puntuaciones_<modelo>_<cohorte>.parquet` (fuera de git), `03_external_val/registro_puntuaciones.tsv` | `src/score_external.py` | Cada modelo final con su ficha `<modelo>.json` (SHA-256), `expresion_universo_<cohorte>.parquet` y `clinica_<cohorte>.tsv` |
| `01_discovery/private/modelos/cox_r0.joblib`, `cox_r0_pam50.joblib` y sus fichas `.json` (fuera de git), `04_report/referencia_cv.tsv`, `referencia_cv_pliegues.tsv`, `referencia_coeficientes.tsv`, `referencia_cox_zph.tsv`, `modelos_finales.tsv` | `src/build_reference.py cv` (con `src/cox_ref.R`) | `clinica_scanb.tsv` y las particiones del #30 |
| `04_report/referencia_externa.tsv`, `potencia.tsv`; `03_external_val/private/bootstrap_<cohorte>.npy` y `bootstrap_metricas_<cohorte>.joblib` (fuera de git) | `src/build_reference.py externa` | Las puntuaciones de los dos modelos en METABRIC y TCGA-BRCA y `clinica_<cohorte>.tsv` |
| `02_internal_val/private/coxnet/cv_<representación>_p<pliegue>.joblib` (fuera de git) | `src/build_coxnet.py cv` (en el CESGA, `src/coxnet.sbatch`) | `clinica_scanb.tsv`, `expresion_universo_scanb.parquet`, CollecTRI traducida, las semillas `seeds.shuffled_regulons` y las particiones del #30 |
| `01_discovery/private/modelos/coxnet_<representación>.joblib` y sus fichas `.json`, `02_internal_val/private/coxnet/final_<representación>.joblib` (fuera de git) | `src/build_coxnet.py finales` (en el CESGA, `src/coxnet.sbatch`) | Lo mismo que el paso anterior |
| `04_report/coxnet_cv.tsv`, `coxnet_cv_pliegues.tsv`, `coxnet_hiperparametros.tsv`, `coxnet_coeficientes.tsv`, `coxnet_modelos_finales.tsv` | `src/build_coxnet.py informe` | Las salidas de los dos pasos anteriores y `referencia_cv.tsv` |
