"""Shared unit-coordinate proposal calculations."""

import numpy as np
from scipy.special import ndtri
from scipy.stats import norm, truncnorm

from tdpy.numerics import gaussian_peak_profile
from tdpy.statistics import normalize_log_weights, standard_gaussian_integral


def bounded_cdf_index(cumulative, quantile, maximum_index, *, as_int=True):
    """Find a CDF index and cap it at the caller's final valid index."""
    index = np.searchsorted(cumulative, quantile)
    if as_int:
        index = int(index)
    return min(index, maximum_index)


def truncated_unit_normal_density(unit, mean, stdv, *, sequential_normalization=False,
                                  normalization_mass=None):
    """Evaluate the normal density on the unit interval, optionally using cached mass."""
    mass = (norm.cdf((1.0 - mean) / stdv) - norm.cdf(-mean / stdv)
            if normalization_mass is None else normalization_mass)
    numerator = gaussian_peak_profile(unit, mean, stdv)
    scale = standard_gaussian_integral(use_numpy=True) * stdv
    if sequential_normalization:
        return numerator / scale / mass
    return numerator / (scale * mass)


def draw_truncated_unit_normal(mean, stdv):
    """Draw from a normal distribution truncated to the unit interval."""
    return truncnorm.rvs(-mean / stdv, (1.0 - mean) / stdv, loc=mean, scale=stdv)


def truncated_normal_quantile(uniform, mean, stdv, lower_cdf, upper_cdf):
    """Map uniform values through a normal distribution between supplied CDF bounds."""
    probability = lower_cdf + uniform * (upper_cdf - lower_cdf)
    probability = np.clip(probability, np.nextafter(0.0, 1.0), np.nextafter(1.0, 0.0))
    return mean + stdv * ndtri(probability)