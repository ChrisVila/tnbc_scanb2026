Repositorio para realización de TFG de Christian Sendón (c.sendon@udc.es)

# Caracterización transcriptómica del cáncer de mama triple negativo mediante el análisis bioinformático de la cohorte SCAN-B.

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
de los mayores retos de la medicina contemporánea
