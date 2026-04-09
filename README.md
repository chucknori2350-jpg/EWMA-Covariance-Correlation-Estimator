# EWMA-Covariance-Correlation-Estimator
A rigorous Python implementation of the exponentially weighted moving average covariance filter for pairs of daily interest-rate series, grounded in the RiskMetrics IGARCH(1,1) framework. Includes proper burn-in initialisation, explicit unit handling, optional quasi-likelihood-based λ selection

The estimator implements the zero-intercept IGARCH(1,1) recursion

```
Q_t = λ · Q_{t-1} + (1 − λ) · z_{t-1} · z_{t-1}ᵀ
```

with time-varying correlation extracted as

```
ρ_t = q_{12,t} / √(q_{11,t} · q_{22,t})
```

**Primary sources:** RiskMetrics Technical Document, 4th ed., J.P. Morgan/Reuters (1996), §5.1; Engle and Bollerslev (1986), *Econometrica* 54(1), eq. (2.9).

---

## Features

- Proper burn-in initialisation from sample covariance (not from zeros)
- Explicit unit handling — inputs in decimal rates, outputs in basis points squared
- Optional demeaning of shock series, with mean estimated over the post-burn-in window only
- Data-driven λ selection via univariate IGARCH quasi-log-likelihood
- Numerical output validation with `RuntimeWarning` on constraint violations
- Self-contained numerical illustration with hand-verified recursion step (tolerance 10⁻¹⁰)
- Clean `EWMAResult` dataclass exposing variances, covariance, correlation, and annualised volatilities as aligned `pandas` time series

---

## Requirements

```
python >= 3.9
numpy
pandas
```

Install dependencies:

```bash
pip install numpy pandas
```

No further dependencies are required.

---

## Quick start

```python
import pandas as pd
from ewma_correlation import EWMACorrelation

# rate1, rate2: pd.Series with DatetimeIndex, values as decimal rates
# e.g. 0.0325 for 3.25 %

estimator = EWMACorrelation(
    lam          = 0.94,   # decay parameter; 0.94 is the RiskMetrics daily convention
    burnin       = 63,     # trading days used to initialise Q_0 (≈ one quarter)
    demean       = False,  # set True for lower-frequency data with visible drift
    scale_to_bps = True,   # express shocks in basis points; covariance output in (bp)²
    ann_factor   = 252.0,  # trading days per year, for annualised vol only
)

result = estimator.fit(rate1, rate2)

# Latest estimates
print(result.latest())

# Full time series as a DataFrame
df = result.summary()
print(df.tail())
```

Running the built-in numerical illustration (no external data required):

```bash
python ewma_correlation.py
```

---

## API reference

### `EWMACorrelation(lam, burnin, demean, scale_to_bps, ann_factor)`

| Parameter | Type | Default | Description |
|---|---|---|---|
| `lam` | float | `0.94` | Decay parameter λ ∈ (0, 1). Higher values give smoother, slower-adapting estimates. |
| `burnin` | int | `63` | Observations used to initialise Q₀ by sample covariance. Must be ≥ 5. |
| `demean` | bool | `False` | Subtract sample mean from shock series before recursion. Usually unnecessary for daily rates. |
| `scale_to_bps` | bool | `True` | Multiply decimal rate changes by 10,000. Correlation is unaffected; variances are in (bp)². |
| `ann_factor` | float | `252.0` | Trading days per year, used only for annualised volatility output. |

#### `.fit(rate1, rate2) → EWMAResult`

Accepts two `pd.Series` with a `DatetimeIndex` of daily rate **levels** (decimal). Inner-joins on common dates, drops pairwise NaNs, first-differences to obtain shocks, and runs the EWMA recursion.

**Timing convention (forecasting):** the estimate at position *t* uses shocks observed through end of day *t − 1*. The last row is a one-step-ahead forecast for the next trading day.

#### `.optimal_lambda(rate1, rate2, lambda_grid) → (float, DataFrame)`

Searches `lambda_grid` (default 0.85 to 0.99 in steps of 0.01) and selects the λ that minimises the average per-observation negative IGARCH quasi-log-likelihood across both series. Returns the optimal λ and the full search grid. See Engle (2002), *Journal of Business and Economic Statistics* 20(3) for the bivariate MLE extension (DCC-GARCH).

### `EWMAResult`

| Attribute | Description |
|---|---|
| `dates` | `DatetimeIndex` of the estimation window (post burn-in) |
| `var1`, `var2` | EWMA variance of each series: Q₁₁,ₜ and Q₂₂,ₜ |
| `covariance` | EWMA covariance: Q₁₂,ₜ |
| `correlation` | Time-varying correlation: ρₜ ∈ [−1, 1] |
| `vol1`, `vol2` | Annualised volatility: √(ann_factor · Qᵢᵢ,ₜ) |
| `shocks` | (T × 2) array of demeaned daily shocks fed to the filter |
| `lam`, `burnin`, `units` | Estimation metadata |

`.summary()` returns all series as a tidy `DataFrame`. `.latest()` returns the most recent estimates as a plain `dict`.

---

## Implementation decisions

Every design choice is explicit and documented in the source. Key decisions:

**Series.** The filter operates on first-differences of rate levels, not on levels themselves. Short-horizon risk and hedge design depend on rate *movements*, not on absolute levels.

**Initialisation.** Q₀ is the sample covariance of the burn-in window (ddof=1). Initialising from zeros distorts early estimates by biasing the recursion toward zero covariance until the filter forgets the starting state.

**Mean treatment.** The zero-mean approximation is appropriate for daily interest-rate changes, where the mean drift is negligible relative to daily volatility. When `demean=True`, the mean is estimated over the post-burn-in window only, not the burn-in window.

**Timing.** Q_t is updated with z_{t−1}. This is the forecasting convention: the estimate at date t is formed from information available after close of business on day t − 1.

**Numerical guards.** Correlation is clamped to [−1, 1] via `np.clip` to absorb floating-point error. Negative variances and out-of-range correlations trigger `RuntimeWarning`.

---

## Known limitations

This module implements a reduced-form filter, not a structural model. The following limitations apply:

- **No structural-break handling.** The filter adapts at rate 1 − λ per day. Abrupt regime shifts are attenuated slowly. The correct framework for break-date estimation is outside the scope of this module.
- **Total co-movement.** If both series are driven by a common curve-level factor, the filter measures total covariance including that factor. To isolate direct dependence, residualise each series against curve principal components before calling `fit()`.
- **Physical measure only.** The output is a historical estimate under the physical probability measure. It cannot be used directly in risk-neutral derivative pricing without additional assumptions.
- **Univariate λ selection.** `optimal_lambda()` fits λ to each marginal series independently. The joint bivariate optimum may differ; see Engle (2002) for the full DCC-GARCH likelihood.
- **Mean dynamics suppressed.** The zero-mean approximation is inappropriate for lower-frequency data or series with a visible trend.

---

## References

- J.P. Morgan / Reuters (1996). *RiskMetrics Technical Document*, 4th edition. §5.1–5.2.
- Engle, R. F. and Bollerslev, T. (1986). Modelling the persistence of conditional variances. *Econometrica*, 54(1), 1–50. Equation (2.9).
- Engle, R. F. (2002). Dynamic conditional correlation: a simple class of multivariate generalized autoregressive conditional heteroskedasticity models. *Journal of Business and Economic Statistics*, 20(3), 339–350.

---

## License

MIT
