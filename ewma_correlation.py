"""
ewma_correlation.py
───────────────────────────────────────────────────────────────────────────────
EWMA Covariance and Correlation Estimator for Interest-Rate Series
───────────────────────────────────────────────────────────────────────────────

Theoretical basis
-----------------
The EWMA covariance filter is the special case of an integrated GARCH(1,1)
process in which the variance intercept is constrained to zero and the ARCH
and GARCH coefficients sum to one. Formally, for a vector of mean-zero shocks
z_t ∈ ℝ^n, the covariance-matrix recursion is

    Q_t = λ · Q_{t-1} + (1 − λ) · z_{t-1} · z_{t-1}ᵀ          (1)

where λ ∈ (0, 1) is the decay parameter.  Equation (1) is equivalent to

    Q_t = (1 − λ) · Σ_{k=0}^{∞} λ^k · z_{t-1-k} · z_{t-1-k}ᵀ

i.e. the estimate at time t is a geometrically weighted sum of all past outer
products of shocks.

Source: RiskMetrics Technical Document, 4th ed., J.P. Morgan / Reuters (1996),
Section 5.1.  The IGARCH connection is established in Engle and Bollerslev
(1986), Econometrica 54(1), pp. 1–50, equation (2.9).

The time-varying correlation extracted from Q_t is

    ρ_{ij,t} = q_{ij,t} / √(q_{ii,t} · q_{jj,t})               (2)

Implementation decisions (each made explicit and justified)
-----------------------------------------------------------
1. Input series  : daily rate levels → first-differenced to obtain shocks.
2. Units         : caller specifies; default is basis points (×10 000).
3. Mean treatment: optional subtraction of rolling mean; default zero.
4. Initialization: sample covariance of a burn-in window (default 63 days ≈
                   one quarter).  Starting from zeros would distort early
                   estimates because a near-singular Q_0 biases the recursion
                   toward zero covariance until the filter forgets the start.
5. λ             : defaults to 0.94 per RiskMetrics convention for daily data,
                   but is an explicit constructor argument.
6. Timing        : Q_t is updated with z_{t-1}, so the estimate at index t
                   uses information available at end-of-day t-1.  This is
                   the forecasting convention, not the filtering convention.

Known limitations (see module-level docstring, Part 6)
------------------------------------------------------
- No likelihood-based λ selection.
- Mean dynamics suppressed; inappropriate for low-frequency data.
- Total co-movement estimated; does not isolate factor-orthogonal residual.
- Assumes a constant-λ IGARCH structure; misspecified under structural breaks.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Optional, Tuple

import numpy as np
import pandas as pd


# ─────────────────────────────────────────────────────────────────────────────
# Data classes
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class EWMAResult:
    """
    Container for EWMA estimation output.

    Attributes
    ----------
    dates       : DatetimeIndex aligned with the estimation window (post burn-in).
    var1        : Time series of Q_{11,t}  — variance of series 1.
    var2        : Time series of Q_{22,t}  — variance of series 2.
    covariance  : Time series of Q_{12,t}  — covariance between series 1 and 2.
    correlation : Time series of ρ_t = Q_{12,t} / √(Q_{11,t} · Q_{22,t}).
    vol1        : Annualised volatility of series 1  (√(252 · Q_{11,t})).
    vol2        : Annualised volatility of series 2  (√(252 · Q_{22,t})).
    shocks      : (T × 2) array of the demeaned daily shocks fed to the filter.
    lam         : Decay parameter used.
    burnin      : Number of observations consumed as initialisation window.
    units       : String label for the shock units (e.g. "basis points").
    """
    dates:       pd.DatetimeIndex
    var1:        np.ndarray
    var2:        np.ndarray
    covariance:  np.ndarray
    correlation: np.ndarray
    vol1:        np.ndarray
    vol2:        np.ndarray
    shocks:      np.ndarray
    lam:         float
    burnin:      int
    units:       str

    def summary(self) -> pd.DataFrame:
        """Return a tidy DataFrame of all estimated time series."""
        return pd.DataFrame(
            {
                "var1":        self.var1,
                "var2":        self.var2,
                "covariance":  self.covariance,
                "correlation": self.correlation,
                "vol1_ann":    self.vol1,
                "vol2_ann":    self.vol2,
            },
            index=self.dates,
        )

    def latest(self) -> dict:
        """Return the most recent estimates as a plain dictionary."""
        return {
            "date":            self.dates[-1],
            "var1":            self.var1[-1],
            "var2":            self.var2[-1],
            "covariance":      self.covariance[-1],
            "correlation":     self.correlation[-1],
            "vol1_ann":        self.vol1[-1],
            "vol2_ann":        self.vol2[-1],
        }


# ─────────────────────────────────────────────────────────────────────────────
# Core estimator
# ─────────────────────────────────────────────────────────────────────────────

class EWMACorrelation:
    """
    Bivariate EWMA covariance and correlation estimator.

    Parameters
    ----------
    lam : float, default 0.94
        Decay parameter λ ∈ (0, 1).  RiskMetrics (1996) recommends 0.94 for
        daily data.  Values closer to 1 give smoother, slower-adapting
        estimates; values closer to 0 give more reactive but noisier estimates.
    burnin : int, default 63
        Number of observations used to compute the initial covariance matrix
        Q_0 by ordinary sample covariance.  Must be ≥ 5.
    demean : bool, default False
        If True, subtract the sample mean of the shock series (computed over
        the full post-burnin sample) before running the recursion.  For daily
        interest-rate changes the drift is negligible relative to volatility,
        so False is the standard practical choice.  Set True for
        lower-frequency data or series with visible drift.
    scale_to_bps : bool, default True
        If True, multiply raw decimal rate changes by 10 000 to express shocks
        in basis points.  Covariance and variance outputs are then in (bp)².
        Correlation is dimensionless and unaffected by scaling.
    ann_factor : float, default 252.0
        Number of trading days per year, used only for annualising volatility.
        Does not affect the covariance or correlation estimates themselves.
    """

    def __init__(
        self,
        lam:           float = 0.94,
        burnin:        int   = 63,
        demean:        bool  = False,
        scale_to_bps:  bool  = True,
        ann_factor:    float = 252.0,
    ) -> None:
        # ── parameter validation ──────────────────────────────────────────────
        if not (0.0 < lam < 1.0):
            raise ValueError(
                f"λ must be strictly in (0, 1); received {lam}."
            )
        if burnin < 5:
            raise ValueError(
                f"burnin must be ≥ 5 to produce a non-degenerate initial "
                f"covariance matrix; received {burnin}."
            )
        if ann_factor <= 0:
            raise ValueError(
                f"ann_factor must be positive; received {ann_factor}."
            )

        self.lam          = lam
        self.burnin       = burnin
        self.demean       = demean
        self.scale_to_bps = scale_to_bps
        self.ann_factor   = ann_factor

    # ── public API ────────────────────────────────────────────────────────────

    def fit(
        self,
        rate1: pd.Series,
        rate2: pd.Series,
    ) -> EWMAResult:
        """
        Estimate the EWMA covariance and correlation from two rate-level series.

        Parameters
        ----------
        rate1, rate2 : pd.Series with DatetimeIndex
            Daily rate levels (decimals or percentage points; must be
            consistent with scale_to_bps).  The two series are inner-joined on
            their date indices so that only common observation dates are used.
            Missing values (NaN) in either series are dropped pairwise.

        Returns
        -------
        EWMAResult
            See EWMAResult dataclass for field descriptions.

        Raises
        ------
        ValueError
            If the aligned, non-missing sample is shorter than burnin + 2.

        Notes
        -----
        Timing convention (forecasting):
            Q_t is computed using z_{t-1}, so the covariance estimate available
            at the start of day t is based on shocks observed through day t-1.
            Index position t in the output therefore represents an estimate
            formed from information available after close of business on day t.
            To use as a one-step-ahead forecast for day t+1, take the last row.
        """
        # ── 1. align and clean ────────────────────────────────────────────────
        aligned = (
            pd.DataFrame({"r1": rate1, "r2": rate2})
            .sort_index()
            .dropna()
        )
        self._validate_alignment(aligned)

        # ── 2. first-difference → daily shocks ───────────────────────────────
        shocks_raw = aligned.diff().dropna()

        if len(shocks_raw) < self.burnin + 2:
            raise ValueError(
                f"After differencing and dropping NaNs the sample has only "
                f"{len(shocks_raw)} observations; need at least "
                f"burnin + 2 = {self.burnin + 2}."
            )

        # ── 3. optional unit conversion ───────────────────────────────────────
        scale = 1e4 if self.scale_to_bps else 1.0
        units = "basis points" if self.scale_to_bps else "decimal rate change"
        x = shocks_raw["r1"].values * scale   # shape (T,)
        y = shocks_raw["r2"].values * scale   # shape (T,)
        dates_shocks = shocks_raw.index

        # ── 4. optional demeaning ─────────────────────────────────────────────
        #    Mean is estimated over the full post-burnin estimation window,
        #    not over the burn-in window, to avoid contaminating the mean
        #    estimate with the initialisation period.
        x_est = x[self.burnin :]
        y_est = y[self.burnin :]
        if self.demean:
            x_mean = x_est.mean()
            y_mean = y_est.mean()
            x = x - x_mean
            y = y - y_mean
        # (whether or not demeaned, the same arrays are reused below)

        # ── 5. initialise Q_0 from burn-in sample covariance ─────────────────
        #    Using ddof=1 (unbiased) for the initialisation window.
        burn_x = x[: self.burnin]
        burn_y = y[: self.burnin]
        Q0 = self._sample_cov_2x2(burn_x, burn_y)

        # ── 6. run the EWMA recursion ─────────────────────────────────────────
        T        = len(x_est)
        var1_arr = np.empty(T)
        var2_arr = np.empty(T)
        cov_arr  = np.empty(T)
        corr_arr = np.empty(T)

        q11 = Q0[0, 0]
        q22 = Q0[1, 1]
        q12 = Q0[0, 1]
        lam = self.lam
        one_minus_lam = 1.0 - lam

        for t in range(T):
            # z_{t-1} is the shock from the previous step.
            # At t=0 the "previous" shock is the last observation of the
            # burn-in window; for t>0 it is x_est[t-1].
            z_prev_x = x[self.burnin + t - 1] if t > 0 else x[self.burnin - 1]
            z_prev_y = y[self.burnin + t - 1] if t > 0 else y[self.burnin - 1]

            q11 = lam * q11 + one_minus_lam * z_prev_x ** 2
            q22 = lam * q22 + one_minus_lam * z_prev_y ** 2
            q12 = lam * q12 + one_minus_lam * z_prev_x * z_prev_y

            var1_arr[t] = q11
            var2_arr[t] = q22
            cov_arr[t]  = q12
            corr_arr[t] = self._safe_correlation(q11, q22, q12)

        # ── 7. annualised volatility ──────────────────────────────────────────
        vol1 = np.sqrt(self.ann_factor * var1_arr)
        vol2 = np.sqrt(self.ann_factor * var2_arr)

        # ── 8. validate outputs ───────────────────────────────────────────────
        self._validate_outputs(var1_arr, var2_arr, corr_arr)

        return EWMAResult(
            dates       = dates_shocks[self.burnin :],
            var1        = var1_arr,
            var2        = var2_arr,
            covariance  = cov_arr,
            correlation = corr_arr,
            vol1        = vol1,
            vol2        = vol2,
            shocks      = np.column_stack([x_est, y_est]),
            lam         = lam,
            burnin      = self.burnin,
            units       = units,
        )

    def optimal_lambda(
        self,
        rate1:          pd.Series,
        rate2:          pd.Series,
        lambda_grid:    Optional[np.ndarray] = None,
    ) -> Tuple[float, pd.DataFrame]:
        """
        Select λ by minimising the quasi-likelihood of a univariate IGARCH(1,1)
        model on each series individually, then return both optimal values and
        a search-grid summary.

        NOTE ON SCOPE
        -------------
        Full bivariate MLE is substantially more involved (see Engle, 2002,
        Journal of Business and Economic Statistics, 20(3), pp. 339–350, for
        the DCC-GARCH approach which nests EWMA).  This helper applies
        univariate IGARCH quasi-likelihood separately to each marginal series
        as a practical approximation, consistent with the approach documented
        in RiskMetrics Technical Document (1996), Section 5.2.

        The quasi log-likelihood for an IGARCH(1,1) with zero intercept is

            ℓ(λ) = −½ · Σ_t [log(q_t) + ε_t² / q_t]

        where q_t is the EWMA variance and ε_t is the shock.

        Parameters
        ----------
        rate1, rate2 : pd.Series
            Same inputs as fit().
        lambda_grid : np.ndarray, optional
            Grid of λ values to evaluate.  Defaults to [0.85, 0.86, …, 0.99].

        Returns
        -------
        (lam_star, grid_df) : (float, DataFrame)
            lam_star : λ that minimises the average (across both series) of
                       the negative quasi-log-likelihood.
            grid_df  : Full grid of (λ, ql_series1, ql_series2, ql_avg).
        """
        if lambda_grid is None:
            lambda_grid = np.round(np.arange(0.85, 1.00, 0.01), 3)

        aligned = (
            pd.DataFrame({"r1": rate1, "r2": rate2})
            .sort_index()
            .dropna()
        )
        self._validate_alignment(aligned)
        shocks = aligned.diff().dropna()
        x = shocks["r1"].values * (1e4 if self.scale_to_bps else 1.0)
        y = shocks["r2"].values * (1e4 if self.scale_to_bps else 1.0)

        records = []
        for lam_try in lambda_grid:
            ql1 = self._qlik(x, lam_try)
            ql2 = self._qlik(y, lam_try)
            records.append(
                {"lambda": lam_try, "qlik_s1": ql1, "qlik_s2": ql2,
                 "qlik_avg": 0.5 * (ql1 + ql2)}
            )

        grid_df  = pd.DataFrame(records).set_index("lambda")
        lam_star = float(grid_df["qlik_avg"].idxmin())
        return lam_star, grid_df

    # ── private helpers ───────────────────────────────────────────────────────

    @staticmethod
    def _sample_cov_2x2(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Compute a 2×2 sample covariance matrix with ddof=1."""
        data = np.column_stack([x, y])
        cov  = np.cov(data, rowvar=False, ddof=1)
        # Guard: if constant series produce zero variance, substitute a small
        # positive diagonal to avoid degenerate initialisation.
        for i in range(2):
            if cov[i, i] <= 0.0:
                warnings.warn(
                    f"Series {i+1} has zero or negative variance in the "
                    f"burn-in window.  Replacing with 1e-8 to avoid "
                    f"degenerate initialisation.",
                    RuntimeWarning,
                    stacklevel=3,
                )
                cov[i, i] = 1e-8
        return cov

    @staticmethod
    def _safe_correlation(q11: float, q22: float, q12: float) -> float:
        """
        Compute correlation from EWMA variance and covariance components,
        clamping the result to [−1, 1] to absorb floating-point imprecision.

        The Cauchy-Schwarz inequality guarantees |q12| ≤ √(q11 · q22) in
        exact arithmetic.  Floating-point rounding can produce violations
        of order 10^{-15}; clamping is therefore justified.
        """
        denom = np.sqrt(q11 * q22)
        if denom <= 0.0:
            return np.nan
        return float(np.clip(q12 / denom, -1.0, 1.0))

    @staticmethod
    def _validate_alignment(df: pd.DataFrame) -> None:
        """Check that the aligned DataFrame has a DatetimeIndex and ≥ 10 rows."""
        if not isinstance(df.index, pd.DatetimeIndex):
            raise TypeError(
                "rate1 and rate2 must carry a DatetimeIndex.  "
                "Convert your index with pd.to_datetime() before calling fit()."
            )
        if len(df) < 10:
            raise ValueError(
                f"Aligned sample has only {len(df)} observations.  "
                "Provide more data."
            )

    @staticmethod
    def _validate_outputs(
        var1: np.ndarray,
        var2: np.ndarray,
        corr: np.ndarray,
    ) -> None:
        """Issue RuntimeWarnings if numerical outputs violate basic constraints."""
        if np.any(var1 < 0):
            warnings.warn(
                "Negative variance values detected in var1.  Check input data "
                "and initialization.",
                RuntimeWarning,
                stacklevel=3,
            )
        if np.any(var2 < 0):
            warnings.warn(
                "Negative variance values detected in var2.",
                RuntimeWarning,
                stacklevel=3,
            )
        if np.any(np.abs(corr) > 1.0 + 1e-10):
            warnings.warn(
                "Correlation values outside [−1, 1] detected.  This should "
                "not occur in exact arithmetic; investigate the input series.",
                RuntimeWarning,
                stacklevel=3,
            )

    @staticmethod
    def _qlik(shocks: np.ndarray, lam: float, burnin: int = 63) -> float:
        """
        Compute the negative univariate IGARCH quasi-log-likelihood for a given
        decay parameter.  Lower is better.

        ℓ(λ) = −½ · Σ_t [log(q_t) + ε_t² / q_t]

        Returns the average per-observation negative log-likelihood.
        """
        if len(shocks) < burnin + 2:
            return np.inf
        q = float(np.var(shocks[:burnin], ddof=1))
        if q <= 0:
            q = 1e-8
        one_minus_lam = 1.0 - lam
        total_ll = 0.0
        count    = 0
        for t in range(burnin, len(shocks)):
            z_prev = shocks[t - 1]
            q      = lam * q + one_minus_lam * z_prev ** 2
            if q <= 0:
                q = 1e-8
            eps = shocks[t]
            total_ll += np.log(q) + eps ** 2 / q
            count    += 1
        return 0.5 * total_ll / max(count, 1)


# ─────────────────────────────────────────────────────────────────────────────
# Numerical illustration  (self-contained, no external data required)
# ─────────────────────────────────────────────────────────────────────────────

def run_numerical_illustration() -> None:
    """
    Numerical illustration verifying the EWMA implementation against a
    hand-traceable calculation on a 200-observation synthetic dataset.

    Design of the synthetic data
    ----------------------------
    We draw shocks from a bivariate normal distribution with

        Σ = [[σ₁²,   ρ·σ₁·σ₂],
             [ρ·σ₁·σ₂,  σ₂²  ]]

    where σ₁ = 5 bp, σ₂ = 4 bp, ρ = 0.70.

    The EWMA correlation estimate ρ̂_T should be in the neighbourhood of 0.70
    when the sample is large, because for an i.i.d. process with constant true
    covariance, EWMA is a consistent estimator (in the sense that as T → ∞ the
    influence of the initial condition vanishes and the time-averaged estimate
    converges to the true parameter).  The exact value in any finite realisation
    will differ due to sampling variation.
    """
    rng  = np.random.default_rng(seed=42)
    T    = 500
    sig1 = 5.0    # basis points
    sig2 = 4.0    # basis points
    rho  = 0.70

    cov_true = np.array([
        [sig1**2,       rho*sig1*sig2],
        [rho*sig1*sig2, sig2**2      ],
    ])
    shocks_bp = rng.multivariate_normal(mean=[0.0, 0.0], cov=cov_true, size=T)

    # Express as decimal rate levels (add a fictitious starting level of 3 %).
    # Scale factor: 1 bp = 0.0001; so shocks in decimals = shocks_bp / 10 000.
    cumulative_decimal = np.cumsum(shocks_bp / 1e4, axis=0) + np.array([0.03, 0.025])
    dates  = pd.date_range("2020-01-02", periods=T, freq="B")
    rate1  = pd.Series(cumulative_decimal[:, 0], index=dates, name="rate1")
    rate2  = pd.Series(cumulative_decimal[:, 1], index=dates, name="rate2")

    estimator = EWMACorrelation(lam=0.94, burnin=63, demean=False, scale_to_bps=True)
    result    = estimator.fit(rate1, rate2)

    print("=" * 72)
    print("EWMA CORRELATION — NUMERICAL ILLUSTRATION")
    print("=" * 72)
    print(f"\nTrue parameters:  σ₁ = {sig1:.1f} bp, σ₂ = {sig2:.1f} bp, ρ = {rho:.2f}")
    print(f"Sample size:      {T} observations  (burnin = 63)")
    print(f"Decay parameter:  λ = {result.lam}")
    print(f"Units:            {result.units}")
    print()

    latest = result.latest()
    print("Latest EWMA estimates")
    print(f"  Date           : {latest['date'].date()}")
    print(f"  Variance  s1   : {latest['var1']:.4f}  (bp)²")
    print(f"  Variance  s2   : {latest['var2']:.4f}  (bp)²")
    print(f"  Vol (ann) s1   : {latest['vol1_ann']:.2f} bp")
    print(f"  Vol (ann) s2   : {latest['vol2_ann']:.2f} bp")
    print(f"  Covariance     : {latest['covariance']:.4f}  (bp)²")
    print(f"  Correlation    : {latest['correlation']:.4f}")
    print()

    # Hand-verify the final recursion step
    shocks = result.shocks
    q11_prev = result.var1[-2]
    q22_prev = result.var2[-2]
    q12_prev = result.covariance[-2]
    lam = result.lam
    z_x = shocks[-2, 0]
    z_y = shocks[-2, 1]

    q11_check = lam * q11_prev + (1 - lam) * z_x**2
    q22_check = lam * q22_prev + (1 - lam) * z_y**2
    q12_check = lam * q12_prev + (1 - lam) * z_x * z_y
    rho_check = q12_check / np.sqrt(q11_check * q22_check)

    print("Manual verification of final recursion step")
    print(f"  q11_check  = {q11_check:.6f}  | stored = {result.var1[-1]:.6f}")
    print(f"  q22_check  = {q22_check:.6f}  | stored = {result.var2[-1]:.6f}")
    print(f"  q12_check  = {q12_check:.6f}  | stored = {result.covariance[-1]:.6f}")
    print(f"  ρ_check    = {rho_check:.6f}  | stored = {result.correlation[-1]:.6f}")

    tol = 1e-10
    assert abs(q11_check - result.var1[-1])        < tol, "var1 mismatch"
    assert abs(q22_check - result.var2[-1])        < tol, "var2 mismatch"
    assert abs(q12_check - result.covariance[-1])  < tol, "covariance mismatch"
    assert abs(rho_check  - result.correlation[-1]) < tol, "correlation mismatch"
    print("\n  ✓ Manual verification passed (tolerance = 1e-10).")

    print()
    print("Summary DataFrame (last 5 rows):")
    print(result.summary().tail().to_string())
    print("=" * 72)


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    run_numerical_illustration()
