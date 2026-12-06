"""Simple visibility-amplitude models for exploratory interferometry fits."""

import numpy as np
from astropy import units as u
from scipy.optimize import minimize_scalar
from scipy.special import i0e, j0
from tdpy.numerics import has_masked_or_complex_values


def _contains_masked_or_complex(value):
    if np.ma.is_masked(value):
        return True
    if isinstance(value, np.ndarray) and value.dtype.kind != 'O':
        return has_masked_or_complex_values(value)
    if any(np.ma.is_masked(item) for item in np.asarray(value, dtype=object).flat):
        return True
    return has_masked_or_complex_values(value)


def thin_ring_visibility_amplitude(baseline_wavelengths, flux_jy, diameter_microarcsec):
    """Return the amplitude of an infinitesimally thin circular ring [Jy]."""
    values = (baseline_wavelengths, flux_jy, diameter_microarcsec)
    if any(_contains_masked_or_complex(value) for value in values):
        raise ValueError('Visibility inputs must be unmasked and real')
    baseline = np.asarray(baseline_wavelengths)
    flux = np.asarray(flux_jy)
    diameter = np.asarray(diameter_microarcsec)
    if (baseline.dtype.kind not in 'iuf' or flux.dtype.kind not in 'iuf'
            or diameter.dtype.kind not in 'iuf' or flux.ndim != 0 or diameter.ndim != 0
            or not np.isfinite(baseline).all() or np.any(baseline < 0)
            or not np.isfinite(flux) or flux <= 0 or not np.isfinite(diameter) or diameter <= 0):
        raise ValueError('Baselines must be finite and nonnegative; flux and diameter must be positive finite scalars')
    angle = float(diameter) * u.uas.to(u.rad)
    return float(flux) * np.abs(j0(np.pi * baseline * angle))


def visibility_amplitude_log_likelihood(observed, expected, uncertainty):
    """Sum independent Rice log densities for visibility amplitudes [Jy]."""
    values = (observed, expected, uncertainty)
    if any(_contains_masked_or_complex(value) for value in values):
        raise ValueError('Visibility amplitudes and uncertainties must be unmasked and real')
    observed, expected, uncertainty = (np.asarray(value) for value in values)
    if (any(value.dtype.kind not in 'iuf' for value in (observed, expected, uncertainty))
            or observed.shape != expected.shape or observed.shape != uncertainty.shape
            or observed.size == 0 or any(not np.isfinite(value).all() for value in (observed, expected, uncertainty))
            or np.any(observed < 0) or np.any(expected < 0) or np.any(uncertainty <= 0)):
        raise ValueError('Visibility amplitudes must be aligned, finite, and nonnegative with positive uncertainties')
    observed, expected, uncertainty = (value.astype(float, copy=False)
                                       for value in (observed, expected, uncertainty))
    with np.errstate(divide='ignore', over='ignore', under='ignore'):
        argument = np.zeros_like(observed)
        np.multiply(observed / uncertainty, expected / uncertainty, out=argument,
                    where=(observed > 0) & (expected > 0))
        log_bessel = np.log(i0e(argument))
        overflow = np.isinf(argument)
        if np.any(overflow):
            log_argument = (np.log(observed[overflow]) + np.log(expected[overflow])
                            - 2 * np.log(uncertainty[overflow]))
            log_bessel = np.asarray(log_bessel)
            log_bessel[overflow] = -0.5 * (np.log(2 * np.pi) + log_argument)
        log_density = (np.log(observed) - 2 * np.log(uncertainty)
                       - 0.5 * ((observed - expected) / uncertainty)**2
                       + log_bessel)
    return float(np.sum(log_density))


def profile_ring_likelihood(baseline, observed, uncertainty, diameters, flux_bounds):
    """Maximize over the closed flux interval at each supplied diameter."""
    if any(_contains_masked_or_complex(value) for value in (diameters, flux_bounds)):
        raise ValueError('Diameter grid and flux bounds must be unmasked and real')
    raw_diameters = np.asarray(diameters, dtype=object)
    diameters = np.asarray(diameters)
    bounds = np.asarray(flux_bounds)
    if (diameters.ndim != 1 or diameters.size == 0 or diameters.dtype.kind not in 'iuf'
            or not np.isfinite(diameters).all() or np.any(diameters <= 0)
            or np.any(diameters[1:] <= diameters[:-1])
            or any(isinstance(value, (bool, np.bool_)) for value in np.asarray(flux_bounds, dtype=object).flat)
            or any(isinstance(value, (bool, np.bool_)) for value in raw_diameters.flat)
            or bounds.shape != (2,) or bounds.dtype.kind not in 'iuf'
            or not np.isfinite(bounds).all() or bounds[0] <= 0 or bounds[0] >= bounds[1]):
        raise ValueError('Diameters and flux bounds must be finite, positive, and increasing')
    fluxes = np.empty(diameters.shape, dtype=float)
    log_likelihoods = np.empty(diameters.shape, dtype=float)
    for index, diameter in enumerate(diameters):
        unit_amplitude = thin_ring_visibility_amplitude(baseline, 1., diameter)
        result = minimize_scalar(
            lambda flux: -visibility_amplitude_log_likelihood(observed, unit_amplitude * flux, uncertainty),
            bounds=tuple(bounds), method='bounded', options={'xatol': 1e-8},
        )
        if not result.success or not np.isfinite(result.fun):
            raise RuntimeError(f'Flux optimization failed for diameter {diameter}')
        candidate_fluxes = (result.x, bounds[0], bounds[1])
        candidate_scores = (-result.fun, *(
            visibility_amplitude_log_likelihood(observed, unit_amplitude * flux, uncertainty)
            for flux in bounds
        ))
        best = int(np.argmax(candidate_scores))
        fluxes[index] = candidate_fluxes[best]
        log_likelihoods[index] = candidate_scores[best]
    return fluxes, log_likelihoods