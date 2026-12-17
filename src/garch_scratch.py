import numpy as np
from scipy.optimize import minimize
from scipy.special import gammaln

PENALTY = 1e10


def garch11_variance(params, eps, sigma2_init=None):
    # variance recursion
    omega, alpha, beta = params
    if not (omega > 0 and alpha >= 0 and beta >= 0 and np.isfinite(omega) and np.isfinite(alpha) and np.isfinite(beta)):
        raise FloatingPointError("Invalid parameters")

    eps = np.asarray(eps, dtype=float)
    T = len(eps)
    if sigma2_init is None:
        sigma2_init = float(np.var(eps))

    sigma2 = np.empty(T)
    sigma2[0] = sigma2_init
    with np.errstate(over="ignore", invalid="ignore"):
        for t in range(1, T):
            sigma2[t] = omega + alpha * eps[t - 1] ** 2 + beta * sigma2[t - 1]

    if not np.all(np.isfinite(sigma2)) or np.any(sigma2 <= 0):
        raise FloatingPointError("Non-finite or non-positive variance")
    return sigma2


def garch11_nll(params, eps, sigma2_init=None):
    # gaussian nll
    try:
        sigma2 = garch11_variance(params, eps, sigma2_init)
    except FloatingPointError:
        return PENALTY

    T = len(eps)
    nll = 0.5 * T * np.log(2 * np.pi) + 0.5 * np.sum(np.log(sigma2)) + 0.5 * np.sum(eps ** 2 / sigma2)
    return nll if np.isfinite(nll) else PENALTY


def garch11_t_nll(params, eps, sigma2_init=None):
    # standardized student-t nll (gammaln avoids overflow for large nu)
    if len(params) != 4:
        return PENALTY
    omega, alpha, beta, nu = params

    if not (omega > 0 and alpha >= 0 and beta >= 0 and nu > 2 and
            np.isfinite(omega) and np.isfinite(alpha) and np.isfinite(beta) and np.isfinite(nu)):
        return PENALTY

    try:
        sigma2 = garch11_variance((omega, alpha, beta), eps, sigma2_init)
    except FloatingPointError:
        return PENALTY

    T = len(eps)
    log_c = gammaln((nu + 1) / 2) - gammaln(nu / 2) - 0.5 * np.log(np.pi * (nu - 2))
    nll = -T * log_c + 0.5 * np.sum(np.log(sigma2)) + 0.5 * (nu + 1) * np.sum(
        np.log(1 + eps ** 2 / ((nu - 2) * sigma2))
    )
    return nll if np.isfinite(nll) else PENALTY


def fit_garch11_t(eps, sigma2_init=None):
    # slsqp fit with bounds and constraint
    eps = np.asarray(eps, dtype=float)
    if sigma2_init is None:
        sigma2_init = float(np.var(eps))

    var_eps = float(np.var(eps))
    alpha0 = 0.08
    beta0 = 0.85
    omega0 = max(var_eps * (1 - alpha0 - beta0), 1e-8)
    nu0 = 7.0
    x0 = np.array([omega0, alpha0, beta0, nu0])

    omega_upper = min(max(10.0 * var_eps, 1e-4), 1000.0)  # avoid slsqp escaping via penalty
    bounds = [(1e-8, omega_upper), (0.0, None), (0.0, None), (2.05, 500.0)]
    constraints = [{"type": "ineq", "fun": lambda x: 1.0 - x[1] - x[2] - 1e-6}]

    def objective(x):
        return garch11_t_nll(x, eps, sigma2_init)

    result = minimize(
        objective,
        x0,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"maxiter": 1000, "ftol": 1e-8, "disp": False},
    )

    sigma2_final = None
    if result.success:
        try:
            sigma2_final = garch11_variance(result.x[:3], eps, sigma2_init)
        except FloatingPointError:
            pass

    return {
        "params": result.x,
        "nll": float(result.fun) if np.isfinite(result.fun) else PENALTY,
        "success": bool(result.success),
        "message": str(result.message),
        "sigma2": sigma2_final
    }