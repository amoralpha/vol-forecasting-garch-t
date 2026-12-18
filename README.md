# vol-forecasting-garch-t

GARCH(1,1) with standardized Student-t innovations from scratch, checked against `arch` on Nifty 50 returns.

## Model

$$
r_t = \sigma_t z_t, \qquad \sigma_t^2 = \omega + \alpha r_{t-1}^2 + \beta \sigma_{t-1}^2
$$

where $z_t$ is i.i.d. standardized Student-t (mean $0$, variance $1$, $\nu > 2$). Params: $(\omega, \alpha, \beta, \nu)$.

## Density and NLL

Ordinary $t$ has variance $\frac{\nu}{\nu-2}$. To make variance $1$, set $s = \sqrt{\frac{\nu}{\nu-2}}$. Using $z = t/s$ (Jacobian $s$), the standardized density is:

$$
f_Z(z) = \frac{\Gamma\left(\frac{\nu+1}{2}\right)}{\sqrt{(\nu-2)\pi}\,\Gamma\left(\frac{\nu}{2}\right)}
\left(1 + \frac{z^2}{\nu-2}\right)^{-\frac{\nu+1}{2}}, \qquad \nu > 2.
$$

Given past, $\sigma_t$ is known and $z_t = r_t/\sigma_t$ (Jacobian $1/\sigma_t$):

$$
f(r_t \mid \text{past}) = \frac{1}{\sigma_t} f_Z\left(\frac{r_t}{\sigma_t}\right).
$$

NLL (conditional on initial $\sigma_1^2$):

$$
\text{NLL} = -T\left[\ln\Gamma\left(\frac{\nu+1}{2}\right) - \ln\Gamma\left(\frac{\nu}{2}\right) - \frac{1}{2}\ln\big(\pi(\nu-2)\big)\right] + \frac{1}{2}\sum_{t=1}^{T}\ln\sigma_t^2 + \frac{\nu+1}{2}\sum_{t=1}^{T}\ln\left(1 + \frac{r_t^2}{(\nu-2)\sigma_t^2}\right).
$$

Constraints:

- $\omega > 0$, $\alpha \ge 0$, $\beta \ge 0$
- $\alpha + \beta < 1$ (covariance stationarity, unconditional variance is $\omega/(1-\alpha-\beta)$)
- $\nu > 2$ (finite variance, needed for standardization)
- $\nu > 4$ gives finite kurtosis $3 + 6/(\nu-4)$. As $\nu \to \infty$, standardized $t \to N(0,1)$.

Initial variance: own fit uses fixed sample variance `Var(r) = 1.0788397` (data-only, independent of omega/alpha/beta); `arch` default uses parameter-dependent `sigma_1^2 = omega + (alpha+beta)*b` with EWMA backcast `b = 1.0553524` (first 75 obs, decay 0.94; see `results/init_values.csv`). Effect decays like $\beta^{t-1}$, so small for long samples.

## Code

- `src/garch_scratch.py`: variance recursion, Gaussian NLL, t NLL, SLSQP fit
- `scripts/make_snapshot.py`: downloads `^NSEI`, saves `data/nifty_returns_snapshot.csv`
- `scripts/check_garch_t.py`: density, Gaussian limit, recovery checks
- `scripts/fit_nifty.py`: fits scratch model and compares with `arch`
- `scripts/extra_checks.py`: initialization and recovery cross-checks (own vs arch)

Implementation notes: used `gammaln` to avoid overflow for large $\nu$. Invalid params/variance return penalty `1e10`. Capped $\omega$ upper bound so SLSQP doesn't escape into penalty region.

## Tests

- Density check vs `scipy.stats.t.logpdf` (200 standard-normal draws, seed 0, `sigma2_init=Var(eps)`): diff `0.00e+00` (< `1e-8`).
- Gaussian limit (`nu = 1e5`, 1000 standard-normal draws, seed 1, `sigma2_init=Var(eps)`) vs Gaussian NLL: diff `7.19e-04` (< `1e-2`).
- Recovery (20 seeds, `T=3000`, true `omega=0.05, alpha=0.08, beta=0.90, nu=7`; standardized t innovations; demeaned before fit): mean estimates `omega~0.05663`, `alpha~0.08486`, `beta~0.89304`, `nu~7.00618` (20/20 converged, 0 boundary hits; finite-sample parameter recovery only; not consistency or forecasting performance).

## Nifty fit

$T = 4162$ percent log returns, 2010-01-05 to 2026-12-15, demeaned.

| Param | Scratch | arch (default) |
|---|---:|---:|
| $\omega$ | 0.020215 | 0.020229 |
| $\alpha$ | 0.075269 | 0.075278 |
| $\beta$ | 0.904634 | 0.904608 |
| $\nu$ | 7.486627 | 7.487074 |
| NLL | 5475.176 | 5475.157 |

$\alpha + \beta \approx 0.980$, unconditional variance $\approx 1.01$ (% squared), annualized vol $\approx 16\%$, kurtosis $\approx 4.72$.

## Run

Offline reproduction from the pushed commit (uses `data/nifty_returns_snapshot.csv`; no download/network required):

```bash
git clone https://github.com/amoralpha/vol-forecasting-garch-t && cd vol-forecasting-garch-t
git checkout 554c12049f43eef4c5ce4f27826d88280a46c809
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/check_garch_t.py
python scripts/fit_nifty.py
python scripts/extra_checks.py
```

Optional (network): regenerate the Nifty snapshot with `python scripts/make_snapshot.py`.
