"""Compatibilidad de pycox 0.3.0 con las versiones actuales de SciPy.

pycox 0.3.0 (la última publicada) integra el Brier score y la NBLL con
scipy.integrate.simps, que SciPy eliminó en la 1.14. Su sustituta es
scipy.integrate.simpson, que en las versiones nuevas recibe x solo por nombre.

    import compat
    compat.parchear_pycox()

Se llama antes de evaluar con pycox. No cambia ningún resultado: simps era un
alias de la misma regla de Simpson.
"""

import scipy.integrate


def parchear_pycox():
    """Añade scipy.integrate.simps si falta, con la firma que usa pycox."""
    if not hasattr(scipy.integrate, "simps"):
        def simps(y, x=None, dx=1.0, axis=-1):
            return scipy.integrate.simpson(y, x=x, dx=dx, axis=axis)
        scipy.integrate.simps = simps
