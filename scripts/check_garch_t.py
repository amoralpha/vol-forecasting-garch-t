import sys
import numpy as np
from pathlib import Path
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.garch_scratch import garch11_variance, garch11_nll, garch11_t_nll, fit_garch11_t


def check_density():
    """Test that garch11_t_nll matches scipy.stats.t logpdf (note spec)."""
    print("Running check_density...")
    rng = np.random.default_rng(0)
    eps = rng.standard_normal(200)
    omega, alpha, beta, nu = 0.05, 0.08, 0.90, 7.0
    sigma2_init = float(np.var(eps))
    sigma2 = garch11_variance((omega, alpha, beta), eps, sigma2_init=sigma2_init)

    c = np.sqrt(nu / (nu - 2))
    logpdf_scipy = stats.t.logpdf(eps / np.sqrt(sigma2) * c, nu) + np.log(c) - 0.5 * np.log(sigma2)
    nll_scipy = -np.sum(logpdf_scipy)
    nll_ours = garch11_t_nll((omega, alpha, beta, nu), eps, sigma2_init=sigma2_init)

    diff = abs(nll_scipy - nll_ours)
    print(f"  density check: n={len(eps)}, seed=0, standard_normal")
    print(f"  scipy nll: {nll_scipy:.6f}, our nll: {nll_ours:.6f}, diff: {diff:.2e}")
    assert diff < 1e-8, f"Density check failed: diff={diff}"
    print("  PASSED")


def check_gaussian_limit():
    """Test that Student-t converges to Gaussian as nu -> infinity (note spec)."""
    print("Running check_gaussian_limit...")
    rng = np.random.default_rng(1)
    eps = rng.standard_normal(1000)
    omega, alpha, beta = 0.05, 0.08, 0.90
    sigma2_init = float(np.var(eps))

    nll_gauss = garch11_nll((omega, alpha, beta), eps, sigma2_init=sigma2_init)
    nll_t = garch11_t_nll((omega, alpha, beta, 1e5), eps, sigma2_init=sigma2_init)

    diff = abs(nll_gauss - nll_t)
    print(f"  gaussian limit: n={len(eps)}, seed=1, standard_normal, nu=1e5")
    print(f"  Gaussian nll: {nll_gauss:.6f}, t (nu=1e5) nll: {nll_t:.6f}, diff: {diff:.2e}")
    assert diff < 1e-2, f"Gaussian limit check failed: diff={diff}"
    print("  PASSED")


def check_recovery(nseeds=20):
    """Test parameter recovery on simulated t-GARCH data (demeaned before fit)."""
    print(f"Running check_recovery with {nseeds} seeds...")
    true_params = np.array([0.05, 0.08, 0.90, 7.0])
    n = 3000
    estimates = []
    boundary_hits = 0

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

        # Demean simulated path before fitting (matches extra_checks.py and note).
        eps_fit = eps - np.mean(eps)
        result = fit_garch11_t(eps_fit)
        if result["success"]:
            p = result["params"]
            estimates.append(p)
            if (p[1] + p[2] >= 0.999) or (p[0] >= 999.0) or (p[3] <= 2.06) or (p[3] >= 499.0):
                boundary_hits += 1

    estimates = np.array(estimates)
    if len(estimates) > 0:
        mean_est = np.mean(estimates, axis=0)
        std_est = np.std(estimates, axis=0)
        print(f"  recovery: n={n}, seeds=0..{nseeds - 1}, demeaned before fit")
        print(f"  True params:    {true_params}")
        print(f"  Mean estimates: {mean_est}")
        print(f"  Std estimates:  {std_est}")
        print(f"  Successful fits: {len(estimates)}/{nseeds}")
        print(f"  Boundary hits (alpha+beta>=0.999 or omega>=999 or nu<=2.06 or nu>=499): {boundary_hits}/{len(estimates)}")
    else:
        print("  No successful fits")


if __name__ == "__main__":
    check_density()
    check_gaussian_limit()
    check_recovery(20)
    print("\nAll checks completed.")