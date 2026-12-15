# vol-forecasting-garch-t

GARCH(1,1) with standardized Student-t innovations from scratch, checked against `arch` on Nifty 50 returns.

## Model

r_t = sigma_t z_t
sigma_t^2 = omega + alpha r_{t-1}^2 + beta sigma_{t-1}^2

z_t ~ standardized Student-t(nu), mean 0, variance 1, nu > 2.
Params: (omega, alpha, beta, nu).

## Density and NLL

Ordinary t has variance nu/(nu-2). To make variance 1, set s = sqrt(nu/(nu-2)).
Using z = t/s (Jacobian s), standardized density is:

f_Z(z) = Gamma((nu+1)/2) / [sqrt((nu-2)pi) Gamma(nu/2)] * (1 + z^2/(nu-2))^(-(nu+1)/2)

Given past, sigma_t is known and z_t = r_t/sigma_t (Jacobian 1/sigma_t):

f(r_t | past) = (1/sigma_t) f_Z(r_t/sigma_t)

NLL (conditional on initial sigma_1^2):

NLL = -T [lnGamma((nu+1)/2) - lnGamma(nu/2) - 0.5 ln(pi(nu-2))]
      + 0.5 sum_t ln(sigma_t^2)
      + 0.5(nu+1) sum_t ln(1 + r_t^2 / ((nu-2) sigma_t^2))

Constraints:
- omega > 0, alpha >= 0, beta >= 0
- alpha + beta < 1 (covariance stationarity, uncond var = omega/(1-alpha-beta))
- nu > 2 (finite variance, needed for standardization)
- nu > 4 gives finite kurtosis = 3 + 6/(nu-4)
As nu -> inf, standardized t -> N(0,1).

Initial variance: used sample variance. Effect decays like beta^(t-1), so small for long samples.

## Code

- src/garch_scratch.py: variance recursion, gaussian NLL, t NLL, SLSQP fit
- scripts/make_snapshot.py: downloads ^NSEI, saves data/nifty_returns_snapshot.csv
- scripts/check_garch_t.py: density, gaussian limit, recovery checks
- scripts/fit_nifty.py: fits scratch model and compares with arch

Implementation notes: used gammaln to avoid overflow for large nu. Invalid params/variance return penalty 1e10. Capped omega upper bound so SLSQP doesn't escape into penalty region.

## Tests

- Density check vs scipy.stats.t.logpdf: diff 0.00e+00
- Gaussian limit (nu=1e5) vs gaussian NLL: diff 1.60e-03 (< 1e-2)
- Recovery (20 seeds, T=3000, true omega=0.05, alpha=0.08, beta=0.90, nu=7):
  mean omega=0.46, alpha=0.14, beta=0.86, nu=7.48.
  True alpha+beta=0.98 is near unit root, so estimates pile near boundary; nu is noisiest (tail info from extremes).

## Nifty fit

T = 4161 percent log returns, 2010-01-05 to 2026-12-14, demeaned.

Param | Scratch   | arch
omega | 0.020178  | 0.020192
alpha | 0.075224  | 0.075233
beta  | 0.904737  | 0.904710
nu    | 7.488695  | 7.489094
NLL   | 5474.271  | 5474.252

alpha+beta ~ 0.980, uncond variance ~ 1.01 (%^2), annualized vol ~ 16%, kurtosis ~ 4.72.

## Run

python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/make_snapshot.py
python scripts/check_garch_t.py
python scripts/fit_nifty.py