"""Contraste de metrics.py con paquetes de R independientes (#31).

    python -m unittest discover -s tfm/tests -v

Genera datos sintéticos, calcula las métricas con metrics.py (scikit-survival) y con
metricas_referencia.R, y las compara:
  - C de Harrell con survival::concordance.
  - C de Uno con survC1::Est.Cval.
  - AUC acumulado/dinámico a 5 años con timeROC::timeROC (pesos de la censura).
  - Brier en cada mes de la rejilla con riskRegression::Score, también antes del
    primer tiempo observado, y el Brier integrado como la integral de esos valores.

Sin tiempos empatados, Harrell, AUC y Brier coinciden hasta 1e-10. El C de Uno de
survC1 difiere en torno a 1e-8; no viene de los pesos ni de los datos y no he
localizado en su código compilado de dónde sale, así que se compara hasta 1e-6. Los
datos se ponen en una rejilla que survC1 no altera: su código redondea los tiempos a
milésimas y el riesgo a 1e-5 antes de comparar.

Con empates entre una muerte y una censura el mismo día, como en las cohortes, solo
el C de Harrell coincide exactamente. scikit-survival pesa cada muerte con la
censura estimada en su tiempo, G(T), y los paquetes de R con la de justo antes,
G(T-), que es la del estimador de Uno y de Graf. Esa prueba solo fija que la
diferencia es pequeña. Además, timeROC no cuenta como caso a quien muere justo en
t = 5 años (scikit-survival sí, T <= t); en las cohortes nadie muere justo a los 5 años.

Se salta si no hay Rscript o faltan esos paquetes.
"""

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import cox_ref  # noqa: E402
import metrics  # noqa: E402

SCRIPT = Path(__file__).resolve().with_name("metricas_referencia.R")
PAQUETES = ("survival", "survC1", "timeROC", "riskRegression", "prodlim")
EXACTO = 1e-10
UNO_SURVC1 = 1e-6
CON_EMPATES = 1e-3


def hay_paquetes():
    try:
        r = cox_ref.rscript()
    except FileNotFoundError:
        return False
    codigo = "for (p in c(%s)) if (!requireNamespace(p, quietly = TRUE)) quit(status = 1)" % (
        ", ".join(f'"{p}"' for p in PAQUETES))
    return subprocess.run([r, "-e", codigo], capture_output=True).returncode == 0


def datos(n, semilla, desplazamiento=0.0, censura=(0.5, 14.0), escala=8.0, dias=False):
    """Supervivencia exponencial con riesgo conocido y censura uniforme.

    Sin `dias`, tiempos en milésimas de año distintas (+0,0005) y riesgo en pasos de
    1e-5 distintos y positivos, para que el redondeo interno de survC1 no cambie nada.
    Con `dias`, tiempos en días enteros / 365,25, con empates como en las cohortes.
    """
    rng = np.random.default_rng(semilla)
    lp = rng.normal(0, 1, n)
    t_evento = rng.exponential(escala * np.exp(-lp)) + desplazamiento
    t_censura = rng.uniform(*censura, n) + desplazamiento
    riesgo = lp + rng.normal(0, 0.7, n)                       # el modelo ve el riesgo con ruido
    riesgo = 10 + (np.floor(riesgo * 1e5) + 0.5) / 1e5
    tiempo = np.minimum(t_evento, t_censura)
    evento = t_evento <= t_censura
    if dias:
        tiempo = np.ceil(tiempo * 365.25) / 365.25
        return tiempo, evento, riesgo
    tiempo = (np.floor(tiempo * 1000) + 0.5) / 1000
    unicos = ~pd.Series(tiempo).duplicated(keep=False).to_numpy() & ~pd.Series(riesgo).duplicated(keep=False).to_numpy()
    return tiempo[unicos], evento[unicos], riesgo[unicos]


def en_r(tiempo, evento, riesgo, superv, tiempos, tau, t_auc):
    tabla = pd.DataFrame({"tiempo": tiempo, "evento": evento.astype(int), "riesgo": riesgo})
    for j, t in enumerate(tiempos):
        tabla[f"s_{float(t)!r}"] = superv[:, j]                # repr: R lee el mismo número
    with tempfile.TemporaryDirectory() as tmp:
        entrada, salida = Path(tmp) / "datos.tsv", Path(tmp) / "salida.tsv"
        tabla.to_csv(entrada, sep="\t", index=False, float_format="%.17g")
        r = subprocess.run([cox_ref.rscript(), str(SCRIPT), str(entrada), str(salida), str(tau), str(t_auc)],
                           capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(r.stderr)
        res = pd.read_csv(salida, sep="\t")
    valores = dict(zip(res["metrica"], res["valor"]))
    brier = res.loc[res["metrica"].str.startswith("brier_"), "valor"].to_numpy()   # en el orden de la rejilla
    return valores, brier


@unittest.skipUnless(hay_paquetes(), "sin Rscript o sin survC1, timeROC y riskRegression")
class TestMetricasContraR(unittest.TestCase):
    def comparar(self, tiempo, evento, riesgo, tau, hasta, tolerancia=EXACTO):
        y = metrics.respuesta(evento, tiempo)
        tiempos = metrics.rejilla_brier(y, hasta)
        superv = np.exp(-np.exp(riesgo - 10)[:, np.newaxis] / 8.0 * tiempos[np.newaxis, :])
        r, brier_r = en_r(tiempo, evento, riesgo, superv, tiempos, tau, metrics.T_AUC)
        self.assertAlmostEqual(metrics.c_harrell(y, riesgo), r["c_harrell"], delta=EXACTO)
        self.assertAlmostEqual(metrics.c_uno(y, riesgo, tau), r["c_uno"], delta=max(tolerancia, UNO_SURVC1))
        self.assertAlmostEqual(metrics.auc_tiempo(y, riesgo), r["auc"], delta=tolerancia)
        brier = metrics.brier_mensual(y, superv, tiempos)
        np.testing.assert_allclose(brier, brier_r, rtol=0, atol=tolerancia)
        integrado_r = np.trapezoid(brier_r, tiempos) / (tiempos[-1] - tiempos[0])
        self.assertAlmostEqual(metrics.brier_integrado(y, lambda t: superv, hasta), integrado_r, delta=tolerancia)
        return y, tiempos

    def test_cohorte_tipica(self):
        self.comparar(*datos(400, semilla=1), tau=10.0, hasta=8.0)

    def test_seguimiento_que_empieza_tarde(self):
        # nadie antes de 0,4 años: el Brier de los primeros meses sale de la fórmula exacta
        tiempo, evento, riesgo = datos(300, semilla=2, desplazamiento=0.4)
        _, tiempos = self.comparar(tiempo, evento, riesgo, tau=10.0, hasta=8.0)
        self.assertGreaterEqual((tiempos < tiempo.min()).sum(), 4)

    def test_mucha_censura_como_tcga(self):
        # censura temprana y fuerte, tau = 5 y Brier hasta 5 años
        self.comparar(*datos(500, semilla=3, censura=(0.1, 9.0), escala=20.0), tau=5.0, hasta=5.0)

    def test_censura_que_corta_en_tau(self):
        # como SCAN-B: muchas pacientes censuradas antes de tau, pesos 1/G² grandes
        self.comparar(*datos(500, semilla=4, censura=(4.0, 10.5)), tau=10.0, hasta=8.0)

    def test_empates_por_dias(self):
        # Harrell exacto; Uno, AUC y Brier difieren solo por G(T) frente a G(T-)
        tiempo, evento, riesgo = datos(500, semilla=5, dias=True)
        self.assertGreater(len(tiempo) - len(np.unique(tiempo)), 10)
        self.comparar(tiempo, evento, riesgo, tau=10.0, hasta=8.0, tolerancia=CON_EMPATES)


if __name__ == "__main__":
    unittest.main()
