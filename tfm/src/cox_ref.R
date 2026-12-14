# Cox de referencia en R: contraste de coeficientes y proporcionalidad (#31, plan, sección 10).
#
#   Rscript cox_ref.R <diseno.tsv> <coeficientes.tsv> <cox_zph.tsv>
#
# Lee la matriz de diseño que ve el Cox de lifelines (columnas tiempo, evento y una
# por variable), ajusta coxph con empates de Efron, como lifelines, y con x = TRUE y
# model = TRUE para que cox.zph no falle en silencio, y escribe los coeficientes y la
# tabla de cox.zph (por variable y global). Cualquier aviso, por ejemplo de que coxph
# no converge, para el script. Escribe en la salida estándar las versiones de R y de
# survival.

options(warn = 2)
suppressPackageStartupMessages(library(survival))

args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 3) stop("Uso: Rscript cox_ref.R <diseno.tsv> <coeficientes.tsv> <cox_zph.tsv>")

d <- read.delim(args[1], check.names = FALSE)
variables <- setdiff(names(d), c("tiempo", "evento"))
# nombres seguros (ganglios_N+ no vale en una fórmula); se devuelven los originales
seguros <- sprintf("v%d", seq_along(variables))
names(d)[match(variables, names(d))] <- seguros
formula <- as.formula(paste("Surv(tiempo, evento) ~", paste(seguros, collapse = " + ")))

modelo <- coxph(formula, data = d, ties = "efron", x = TRUE, model = TRUE)
if (any(is.na(coef(modelo)))) stop("coxph devolvió coeficientes NA")

coeficientes <- data.frame(variable = variables, coef = unname(coef(modelo)[seguros]),
                           ee = unname(sqrt(diag(vcov(modelo)))[match(seguros, names(coef(modelo)))]))
write.table(coeficientes, args[2], sep = "\t", row.names = FALSE, quote = FALSE)

zph <- cox.zph(modelo, transform = "km", terms = TRUE)
tabla <- as.data.frame(zph$table)
tabla$variable <- ifelse(rownames(tabla) == "GLOBAL", "GLOBAL", variables[match(rownames(tabla), seguros)])
tabla <- tabla[, c("variable", "chisq", "df", "p")]
write.table(tabla, args[3], sep = "\t", row.names = FALSE, quote = FALSE)

cat("R\t", R.version.string, "\n", sep = "")
cat("survival\t", as.character(packageVersion("survival")), "\n", sep = "")
