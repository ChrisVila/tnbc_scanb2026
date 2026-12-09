"""Comprueba el entorno del TFM: versiones de las librerías y acceso a la GPU."""
import importlib
import platform
import sys
from importlib.metadata import version

import torch

# módulo que se importa -> nombre del paquete instalado
LIBRERIAS = {
    "torch": "torch",
    "pycox": "pycox",
    "sksurv": "scikit-survival",
    "lifelines": "lifelines",
    "decoupler": "decoupler",
    "sklearn": "scikit-learn",
    "shap": "shap",
    "pandas": "pandas",
    "numpy": "numpy",
}

print(f"Python {sys.version.split()[0]} en {platform.node()}")
for modulo, paquete in LIBRERIAS.items():
    importlib.import_module(modulo)
    print(f"{paquete:16s} {version(paquete)}")

print(f"torch compilado con CUDA {torch.version.cuda}")
print(f"torch.cuda.is_available(): {torch.cuda.is_available()}")
if not torch.cuda.is_available():
    sys.exit("No se detecta la GPU")

print(f"GPU: {torch.cuda.get_device_name(0)}")
# Cálculo pequeño con gradiente para comprobar que los kernels se ejecutan
x = torch.randn(1024, 1024, device="cuda", requires_grad=True)
(x @ x).sum().backward()
torch.cuda.synchronize()
print("Cálculo en GPU: OK")
