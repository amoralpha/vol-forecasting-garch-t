import sys
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.garch_scratch import fit_garch11_t

try:
    from arch import arch_model
    HAS_ARCH = True
except ImportError:
    HAS_ARCH = False
    print("arch package not available, skipping arch comparison")

# load returns, demean
r = np.loadtxt("data/nifty_returns_snapshot.csv", delimiter=",", skiprows=1, usecols=1)
r = r - np.mean(r)

print("Fitting t-GARCH(1,1) on NIFTY returns...")
result = fit_garch11_t(r)
print(f"Params (omega, alpha, beta, nu): {result['params']}")
print(f"NLL: {result['nll']}")
print(f"Success: {result['success']}")
print(f"Message: {result['message']}")

if HAS_ARCH:
    print("\nFitting with arch package for comparison...")
    am = arch_model(r, mean="Zero", vol="GARCH", p=1, q=1, dist="t", rescale=False)
    res = am.fit(update_freq=0, show_warning=False)
    print(f"arch params: {res.params}")
    print(f"arch loglikelihood: {res.loglikelihood}")