import sys
import numpy as np
from pathlib import Path
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.garch_scratch import garch11_variance, garch11_nll, garch11_t_nll, fit_garch11_t


def check_density():
    """Test that garch11_t_nll matches scipy.stats.t logpdf."""
    print("Running check_density...")
    np.random.seed(42)
    omega, alpha, beta, nu = 0.05, 0.08, 0.90, 7.0
    n = 5000
    eps = np.random.standard_t(nu, n)
    sigma2 = garch11_variance((omega, alpha, beta), eps)
    
    c = np.sqrt(nu / (nu - 2))
    logpdf_scipy = stats.t.logpdf(eps / np.sqrt(sigma2) * c, nu) + np.log(c) - 0.5 * np.log(sigma2)
    nll_scipy = -np.sum(logpdf_scipy)
    nll_ours = garch11_t_nll((omega, alpha, beta, nu), eps)
    
    diff = abs(nll_scipy - nll_ours)
    print(f"  scipy nll: {nll_scipy:.6f}, our nll: {nll_ours:.6f}, diff: {diff:.2e}")
    assert diff < 1e-8, f"Density check failed: diff={diff}"
    print("  PASSED")


def check_gaussian_limit():
    """Test that Student-t converges to Gaussian as nu -> infinity."""
    print("Running check_gaussian_limit...")
    np.random.seed(123)
    eps = np.random.randn(2000)
    omega, alpha, beta = 0.1, 0.1, 0.85
    
    nll_gauss = garch11_nll((omega, alpha, beta), eps)
    nll_t = garch11_t_nll((omega, alpha, beta, 1e5), eps)
    
    diff = abs(nll_gauss - nll_t)
    print(f"  Gaussian nll: {nll_gauss:.6f}, t (nu=1e5) nll: {nll_t:.6f}, diff: {diff:.2e}")
    assert diff < 1e-2, f"Gaussian limit check failed: diff={diff}"
    print("  PASSED")


def check_recovery(nseeds=20):
    """Test parameter recovery on simulated t-GARCH data."""
    print(f"Running check_recovery with {nseeds} seeds...")
    true_params = np.array([0.05, 0.08, 0.90, 7.0])
    n = 3000
    estimates = []
    
    for seed in range(nseeds):
        np.random.seed(seed)
        nu = true_params[3]
        z = np.random.standard_t(nu, n) / np.sqrt(nu / (nu - 2))
        eps = np.zeros(n)
        sigma2 = np.zeros(n)
        sigma2[0] = true_params[0] / (1 - true_params[1] - true_params[2])
        eps[0] = np.sqrt(sigma2[0]) * z[0]
        
        for t in range(1, n):
            sigma2[t] = true_params[0] + true_params[1] * eps[t - 1] ** 2 + true_params[2] * sigma2[t - 1]
            eps[t] = np.sqrt(sigma2[t]) * z[t]
        
        result = fit_garch11_t(eps)
        if result["success"]:
            estimates.append(result["params"])
    
    estimates = np.array(estimates)
    if len(estimates) > 0:
        mean_est = np.mean(estimates, axis=0)
        std_est = np.std(estimates, axis=0)
        print(f"  True params:    {true_params}")
        print(f"  Mean estimates: {mean_est}")
        print(f"  Std estimates:  {std_est}")
        print(f"  Successful fits: {len(estimates)}/{nseeds}")
    else:
        print("  No successful fits")


if __name__ == "__main__":
    check_density()
    check_gaussian_limit()
    check_recovery(20)
    print("\nAll checks completed.")