# Métricas de supervivencia calculadas con paquetes de R, para contrastar metrics.py (#31).
#
#   Rscript metricas_referencia.R <datos.tsv> <salida.tsv> <tau> <t_auc>
#
# datos.tsv tiene las columnas tiempo, evento, riesgo y una s_<t> por cada tiempo de
# la rejilla del Brier con la supervivencia de cada paciente. Escribe una fila por
# métrica (metrica, valor):
#   - c_harrell: survival::concordance (reverse = TRUE: más riesgo, menos tiempo).
#   - c_uno: survC1::Est.Cval, el C de Uno truncado en tau.
#   - auc: timeROC::timeROC, AUC acumulado/dinámico en t_auc con pesos de la censura
#     (weighting = "marginal").
#   - brier_<t>: riskRegression::Score, Brier en cada tiempo con la censura por
#     Kaplan-Meier (cens.model = "km").
# Escribe en la salida estándar las versiones de los paquetes.

suppressPackageStartupMessages({
  library(survival)
  library(survC1)
  library(timeROC)
  library(riskRegression)
  library(prodlim)
})

args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 4) stop("Uso: Rscript metricas_referencia.R <datos.tsv> <salida.tsv> <tau> <t_auc>")
d <- read.delim(args[1], check.names = FALSE)
tau <- as.numeric(args[3])
t_auc <- as.numeric(args[4])

harrell <- concordance(Surv(tiempo, evento) ~ riesgo, data = d, reverse = TRUE)$concordance
uno <- Est.Cval(cbind(d$tiempo, d$evento, d$riesgo), tau = tau, nofit = TRUE)$Dhat
roc <- timeROC(T = d$tiempo, delta = d$evento, marker = d$riesgo, cause = 1, weighting = "marginal",
               times = t_auc, iid = FALSE)
auc <- unname(roc$AUC[length(roc$AUC)])
if (!isTRUE(all.equal(roc$times[length(roc$times)], t_auc))) stop("timeROC no devolvió el AUC en t_auc")

columnas <- grep("^s_", names(d), value = TRUE)
tiempos <- as.numeric(sub("^s_", "", columnas))
riesgos <- 1 - as.matrix(d[, columnas])
puntos <- Score(list(modelo = riesgos), formula = Hist(tiempo, evento) ~ 1, data = d, metrics = "brier",
                times = tiempos, cens.model = "km", null.model = FALSE, se.fit = FALSE, conf.int = FALSE)
brier <- as.data.frame(puntos$Brier$score)
brier <- brier[brier$model == "modelo", ]
if (nrow(brier) != length(tiempos)) stop("riskRegression no devolvió el Brier en todos los tiempos")

salida <- rbind(data.frame(metrica = c("c_harrell", "c_uno", "auc"), valor = c(harrell, uno, auc)),
                data.frame(metrica = sprintf("brier_%.17g", brier$times), valor = brier$Brier))
if (!identical(brier$times, tiempos)) stop("riskRegression devolvió el Brier en otros tiempos")
write.table(salida, args[2], sep = "\t", row.names = FALSE, quote = FALSE)

for (p in c("survival", "survC1", "timeROC", "riskRegression")) {
  cat(p, "\t", as.character(packageVersion(p)), "\n", sep = "")
}
