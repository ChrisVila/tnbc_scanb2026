Repositorio para realización de TFG de Christian Sendón (c.sendon@udc.es)

# Caracterización transcriptómica del cáncer de mama triple negativo mediante el análisis bioinformático de la cohorte SCAN-B.

## 1. Breve descripción
El cáncer de mama no es una enfermedad única, sino un grupo heterogéneo de patologías con
comportamientos clínicos radicalmente distintos. Dentro de esta clasificación, el Cáncer de Mama Triple
Negativo (TNBC) representa aproximadamente el 15-20% de los casos, pero es responsable de una cantidad
desproporcionada de las muertes por cáncer de mama.
A diferencia de los subtipos luminales (sensibles a terapia hormonal) o el subtipo HER2+ (sensible a
anticuerpos monoclonales como el trastuzumab), el TNBC se define por lo que no tiene: carece de receptores
de estrógeno (ER), de progesterona (PR) y de la sobreexpresión de la proteína HER2. Esto deja a las pacientes
en un "limbo terapéutico" donde la quimioterapia convencional, altamente citotóxica y poco específica, sigue
siendo la principal herramienta de tratamiento. El TNBC presenta:

- Una mayor tasa de recaída temprana.
- Una tendencia superior a la metástasis (especialmente a pulmón y cerebro).
- Una enorme heterogeneidad molecular que impide que todas las pacientes respondan de la misma forma al tratamiento

Para avanzar en la medicina de precisión, necesitamos datos masivos y de alta calidad. La cohorte SCAN-B
(Sweden Cancerome Analysis Network - Breast) es uno de los mayores esfuerzos mundiales de secuenciación
de RNA en un entorno clínico real. El uso de esta cohorte en este TFG permite:

- Mientras que la clínica clasifica por inmunohistoquímica, nosotros usaremos el perfilado
transcriptómico (PAM50) para identificar el subtipo Basal-like, permitiendo una resolución mucho más
fina de la biología del tumor.
- Mediante el análisis de expresión diferencial con limma y el enriquecimiento funcional con GSEA, este
trabajo busca identificar las rutas metabólicas y de señalización que el TNBC utiliza para evadir el
sistema inmune y resistir a la muerte celular.
- El procesamiento de miles de muestras de RNA-seq requiere un flujo de trabajo bioinformático
riguroso. Este TFG no solo busca resultados biológicos, sino la implementación de un pipeline
computacional robusto capaz de gestionar el efecto lote (batch effect) y transformar datos crudos en
conocimiento clínico accionable

En definitiva, este trabajo se posiciona en la intersección de la ciencia de datos y la oncología molecular,
aportando claridad sobre un subtipo de cáncer que, por su agresividad y falta de opciones, sigue siendo uno
de los mayores retos de la medicina contemporánea.

## 2. Objetivos concretos
1. **Procesamiento de datos:** Limpieza y normalización de la cohorte SCAN-B (datos FPKM) para asegurar
la comparabilidad entre muestras.
2. **Identificación de la firma molecular:** Realizar un análisis de expresión diferencial (DEA) para
identificar genes específicos del fenotipo basal/triple negativo.
3. **Análisis de rutas (Enrichment):** Determinar mediante GSEA qué procesos biológicos (ciclo celular,
respuesta inmune, EMT) están significativamente activados en este subtipo.
4. **Interpretación clínica:** Correlacionar, si la cohorte lo permite, la firma obtenida con la supervivencia o
características biológicas de agresividad.

## 3. Método de trabajo
El trabajo será eminentemente computacional, siguiendo el flujo de trabajo estándar en bioinformática:
- **Lenguaje de programación:** Uso de R y el ecosistema Bioconductor.
- **Análisis Diferencial:** Se utilizará el paquete limma. Al trabajar con FPKM, aplicaremos una
transformación logarítmica log2(FPKM + 1) y evaluaremos la necesidad de usar voom o pesos de calidad de array si se
detecta heterocedasticidad.
- **Visualización:** Generación de volcano plots, mapas de calor (heatmaps) y
diagramas de cajas para los genes top.
- **Anotación:** Mapeo de identificadores de genes (Ensembl/Entrez) a símbolos oficiales de HUGO

## 4. Fases principales del trabajo
- **Fase 1:** Revisión bibliográfica y descarga (1 mes): Estudio del estado del arte del TNBC y preparación
del entorno de R.
- **Fase 2:** Análisis Estadístico (1.5 meses): Ejecución de los modelos lineales con limma y obtención de
la lista de genes significativos (p-valor ajustado < 0.05 y |log2FC| > 1).
- **Fase 3:** Análisis Funcional e Interpretación (1 mes): Ejecución de GSEA contra bases de datos como
MSigDB (Hallmarks, GO) y redacción de resultados.
- **Fase 4:** Redacción de la memoria (1 mes): Documentación de la metodología, resultados y
conclusiones.

## 5. Material y medios necesarios
- **Hardware:** Computador personal con al menos 16GB de RAM (o acceso a los nodos de computación
del CITIC o del CESGA para procesos pesados de memoria).
- **Software:** RStudio, Git para control de versiones.
- **Fuentes de datos:** Cohorte SCAN-B alojada en Mendeley Data y metadatos clínicos asociados.
- **Bibliografía:** Acceso a las bases de datos de la Biblioteca de la UDC (Web of Science, PubMed).

# NOTAS
Aunque TNBC es una definición clínica (basada en inmunohistoquímica) y "Basal-like" es una definición
molecular (PAM50), hay un solapamiento de entre el 75% y el 80%. En el TFG, podemos centrar el tiro
comparando el subtipo Basal (representativo del TNBC) frente al resto de subtipos luminales y HER2 para
extraer la firma biológica que lo hace tan agresivo.

## 1. FPKM y Limma
Aunque limma nació para microarrays y su extensión voom está pensada para conteos en bruto (counts),
trabajar con FPKM en SCAN-B es perfectamente viable si sabemos lo que hacemos:
- **La transformación:** No podemos meter los FPKM tal cual. Aplicaremos una transformación logarítmica:
Esto estabiliza la varianza y aproxima los datos a una distribución normal, que es lo que le gusta a los
modelos lineales de limma.
- **Limma-trend:** En lugar de usar voom, utilizaremos la aproximación limma-trend. Calcularemos los
pesos de precisión basados en la relación media-varianza. Esto es técnicamente más correcto cuando
los datos ya han pasado por un proceso de normalización previo

## 2. Control de calidad y efecto lote

Si al hacer el PCA (Análisis de Componentes Principales) vemos que las muestras se agrupan por "año de
secuenciación" o "centro de procedencia" en lugar de por subtipo molecular (Basal, Luminal, etc.),
corregiremos el efecto lote (batch effect):
- **Detección:** Usaremos el PCA para identificar visualmente si el factor biológico (PAM50) queda
enmascarado por un factor técnico.
- **Corrección:** Utilizaremos herramientas potentes como ComBat (del paquete sva) o, más sencillo aún,
incluiremos el batch como una covariable dentro del diseño del modelo lineal en limma:
model.matrix(~ 0 + Subtipo + Batch).
- **Resultado:** Al eliminar el ruido técnico, la firma del Triple Negativo (Basal) emergerá con mucha más
fuerza y pureza, pero puede que no exista

## 3. GSEA: de los genes a la biología real
No queremos una lista de 500 genes que no dicen nada. Queremos entender el fenotipo.
- **GSEA (Gene Set Enrichment Analysis):** A diferencia de los métodos de "sobre-representación"
clásicos, el GSEA no necesita que cortemos la lista por un p-valor arbitrario. Analiza la lista completa de
genes ordenados (por su Fold-Change) y busca si ciertos grupos (ej. genes de la ruta de la Epithelial
Mesenchymal Transition) están desplazados hacia los extremos.
- **¿Qué buscamos en el subtipo Basal?:** Esperamos encontrar enriquecimiento en rutas de proliferación
celular (MYC targets, E2F targets) y, muy probablemente, en rutas de evasión inmune. Esto es lo que le
da el valor traslacional a tu TFG
