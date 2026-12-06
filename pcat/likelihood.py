"""Shared likelihood calculations for PCAT inference workflows."""

import numpy as np
from scipy.special import gammaln, xlogy
from tdpy.numerics import has_masked_or_complex_values
from tdpy.statistics import sum_squared_normalized_residuals


def gaussian_chi_squared(observed, expected, uncertainty, *, axis=None):
    """Return sums of squared Gaussian residuals; callers validate inputs."""
    return sum_squared_normalized_residuals(observed - expected, uncertainty, axis=axis)


def gaussian_log_likelihood(observed, expected, uncertainty, *, axis=None):
    """Return unnormalized Gaussian log likelihoods along an axis; callers validate inputs."""
    return -0.5 * gaussian_chi_squared(observed, expected, uncertainty, axis=axis)


def poisson_log_likelihood(observed_counts, expected_counts, *, include_constant=False):
    """Return per-bin Poisson log likelihoods, optionally including log(k!).

    Data-only constants are omitted by default. Set ``include_constant=True``
    for normalized count probabilities, including count priors. Inputs must be
    unmasked and real.
    """
    for values in (observed_counts, expected_counts):
        if has_masked_or_complex_values(values):
            raise ValueError("Poisson inputs must contain unmasked real values")
        raw = np.asanyarray(values)
        if raw.dtype.kind == 'O' and any(has_masked_or_complex_values(value) for value in raw.flat):
            raise ValueError("Poisson inputs must contain unmasked real values")
    observed = np.asarray(observed_counts, dtype=float)
    expected = np.asarray(expected_counts, dtype=float)
    if observed.shape != expected.shape:
        raise ValueError("Poisson observations and expected counts must have matching shapes")
    if not np.isfinite(observed).all() or (observed < 0.0).any():
        raise ValueError("Poisson observations must be finite and nonnegative")
    if not np.isfinite(expected).all() or (expected < 0.0).any():
        raise ValueError("Poisson expected counts must be finite and nonnegative")
    result = xlogy(observed, expected) - expected
    if include_constant:
        result = result - gammaln(observed + 1.0)
    return result