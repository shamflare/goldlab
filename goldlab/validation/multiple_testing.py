"""Multiple-testing correction: Probabilistic and Deflated Sharpe Ratio.

Bailey, D. H. & Lopez de Prado, M. (2014), "The Deflated Sharpe Ratio:
Correcting for Selection Bias, Backtest Overfitting and Non-Normality",
Journal of Portfolio Management 40(5).

Testing many strategy/timeframe pairs guarantees that some look good by
luck. DSR is the probability that the true Sharpe ratio exceeds the Sharpe
ratio we would expect from the BEST of N skill-less trials.
"""
from __future__ import annotations

import math

from scipy.stats import norm

EULER_GAMMA = 0.5772156649015329


def probabilistic_sharpe(sr: float, T: int, skew: float, kurt: float, sr_star: float = 0.0) -> float:
    """PSR with per-period (non-annualised) Sharpe ratios. kurt is Pearson (normal = 3)."""
    if T is None or T < 3 or sr is None or not math.isfinite(sr):
        return float("nan")
    skew = 0.0 if skew is None or not math.isfinite(skew) else skew
    kurt = 3.0 if kurt is None or not math.isfinite(kurt) else kurt
    var = 1.0 - skew * sr + (kurt - 1.0) / 4.0 * sr * sr
    if var <= 0:
        var = 1e-12
    return float(norm.cdf((sr - sr_star) * math.sqrt(T - 1) / math.sqrt(var)))


def expected_max_sharpe(n_trials: int, T: int) -> float:
    """Expected maximum per-period Sharpe of n_trials skill-less strategies
    (null variance of the SR estimator ~ 1/(T-1))."""
    if n_trials <= 1:
        return 0.0
    sd = math.sqrt(1.0 / (T - 1))
    return sd * ((1 - EULER_GAMMA) * norm.ppf(1 - 1.0 / n_trials)
                 + EULER_GAMMA * norm.ppf(1 - 1.0 / (n_trials * math.e)))


def deflated_sharpe(sr: float, T: int, skew: float, kurt: float, n_trials: int) -> float:
    if T is None or T < 3:
        return float("nan")
    return probabilistic_sharpe(sr, T, skew, kurt, expected_max_sharpe(n_trials, T))
