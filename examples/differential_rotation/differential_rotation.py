"""Fit an illustrative two-spot differential-rotation light curve with PCAT."""

import numpy as np

from pcat.fixed import sample_fixed_chains
from pcat.likelihood import gaussian_log_likelihood
from pcat.time_series import evaluate_rotating_spot_profile


LATITUDES = np.deg2rad([0.0, 60.0])  # [rad]
DEPTHS = np.array([0.02, 0.015])
EPOCHS = np.array([0.3, 1.1])  # [day]
WIDTHS = np.array([0.20, 0.24])  # [day]
TRUTH = np.array([2.3, 0.15])


def spot_flux(parameters, time_days):
    """Evaluate fixed spots under omega(latitude) = omega_equator * (1 - shear sin²(latitude))."""
    equatorial_period_days, shear = parameters
    periods = equatorial_period_days / (1.0 - shear * np.sin(LATITUDES)**2)  # [day]
    return 1.0 + evaluate_rotating_spot_profile(time_days, DEPTHS, EPOCHS, WIDTHS, periods).sum(axis=1)


def simulate_observations(seed=73):
    """Generate synthetic normalized fluxes with independent Gaussian noise."""
    time_days = np.linspace(0.0, 35.0, 501)  # [day]
    error = np.full(time_days.size, 0.0015)
    flux = spot_flux(TRUTH, time_days) + np.random.default_rng(seed).normal(0.0, error)
    return time_days, flux, error


def log_likelihood(parameters, observations):
    time_days, flux, error = observations
    return gaussian_log_likelihood(flux, spot_flux(parameters, time_days), error)


def fit_rotation(observations, *, sample_count=1000, burn_count=500, seed=73):
    """Sample equatorial period and shear with fixed spot properties and latitudes."""
    return sample_fixed_chains(
        observations, log_likelihood, None,
        ('equatorial_period_days', 'shear'), ('self', 'self'),
        np.array([2.15, 0.0]), np.array([2.45, 0.3]), None, None,
        np.array([[2.28, 0.12], [2.32, 0.18]]), 2, sample_count, burn_count,
        seed=seed, boolcheckconv=False, boolmakeplot=False,
        boolmakeplotinit=False, boolmakeplotfram=False, makeanim=False,
    )