"""Time-series transient profiles for PCAT element populations."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from tdpy.exoplanet import centered_time_phase
from tdpy.numerics import gaussian_sigma_from_fwhm
from tdpy.statistics import cumulative_sum_fraction

from .likelihood import gaussian_log_likelihood
from .proposals import bounded_cdf_index, draw_truncated_unit_normal, gaussian_peak_profile, truncated_unit_normal_density


TransitTimePredictor = Callable[[np.ndarray, np.ndarray], np.ndarray]


def log_likelihood_transit_times(observed_times, predicted_times, timing_errors):
    """Return the Gaussian transit-time log likelihood up to a constant."""

    observed = np.asarray(observed_times, dtype=float)
    predicted = np.asarray(predicted_times, dtype=float)
    errors = np.asarray(timing_errors, dtype=float)
    if observed.ndim != 1 or observed.shape != predicted.shape or observed.shape != errors.shape:
        raise ValueError("observed, predicted, and timing errors must be matching one-dimensional arrays")
    if not np.isfinite(observed).all() or not np.isfinite(errors).all() or np.any(errors <= 0):
        raise ValueError("observed times must be finite and timing errors must be finite and positive")
    if not np.isfinite(predicted).all():
        return -np.inf
    return float(gaussian_log_likelihood(observed, predicted, errors))


def make_transit_time_likelihood(
    transit_time_predictor: TransitTimePredictor,
) -> Callable[[np.ndarray, tuple[np.ndarray, np.ndarray, np.ndarray]], float]:
    """Build a PCAT callback for unbinned observed and predicted transit times."""

    if not callable(transit_time_predictor):
        raise TypeError("transit_time_predictor must be callable")

    def likelihood(parameters, data) -> float:
        if not isinstance(data, (tuple, list)) or len(data) != 3:
            raise ValueError(
                "TTV data must contain epochs, observed times, and timing errors"
            )
        transit_epochs, observed_times, timing_errors = data
        predicted_times = transit_time_predictor(parameters, transit_epochs)
        return log_likelihood_transit_times(
            observed_times,
            predicted_times,
            timing_errors,
        )

    return likelihood


FLARE_PROFILE_PARAMETERS = {
    "flargauss": ("flux", "elin", "fwhm"),
    "flarexpd": ("flux", "elin", "scalfall"),
    "flarfred": ("flux", "elin", "scalrise", "scalfall"),
    "flardav": ("flux", "elin", "fwhm"),
}
ROTATING_SPOT_PARAMETERS = {"spotrot": ("flux", "elin", "fwhm")}


def flare_profile_parameters(profile: str) -> tuple[str, ...]:
    """Return sampled element parameters for one supported flare profile."""
    try:
        return FLARE_PROFILE_PARAMETERS[profile]
    except KeyError as exception:
        raise ValueError(
            f"Unknown flare profile {profile!r}; choose from {tuple(FLARE_PROFILE_PARAMETERS)}."
        ) from exception

def rotating_spot_parameters(profile: str) -> tuple[str, ...]:
    """Return sampled parameters for a rotating stellar-spot profile."""

    try:
        return ROTATING_SPOT_PARAMETERS[profile]
    except KeyError as exception:
        raise ValueError(
            f"Unknown rotating spot profile {profile!r}; "
            f"choose from {tuple(ROTATING_SPOT_PARAMETERS)}."
        ) from exception

def evaluate_rotating_spot_profile(
    time_days,
    depth_counts,
    phase_epoch_days,
    fwhm_days,
    period_days,
    reference_time_days=0.0,  # [day]
):
    """Return periodic Gaussian dimmings with a shared or per-spot period."""

    time_days = np.asarray(time_days, dtype=float).reshape(-1, 1)
    depth_counts = np.atleast_1d(np.asarray(depth_counts, dtype=float))
    phase_epoch_days = np.atleast_1d(np.asarray(phase_epoch_days, dtype=float))
    fwhm_days = np.atleast_1d(np.asarray(fwhm_days, dtype=float))
    period_days = np.asarray(period_days, dtype=float)
    reference_time_days = float(reference_time_days)
    if (time_days.size == 0 or not np.isfinite(time_days).all()
            or depth_counts.size != phase_epoch_days.size or depth_counts.size != fwhm_days.size):
        raise ValueError("time and spot parameter arrays must be finite and have matching sizes")
    if (not np.isfinite(depth_counts).all() or np.any(depth_counts <= 0.0)
            or not np.isfinite(phase_epoch_days).all() or not np.isfinite(fwhm_days).all()
            or np.any(fwhm_days <= 0.0)):
        raise ValueError("spot depths, epochs, and widths must be finite and positive")
    if (period_days.ndim > 1 or (period_days.ndim == 1 and period_days.size != depth_counts.size)
            or not np.isfinite(period_days).all() or np.any(period_days <= 0.0)
            or not np.isfinite(reference_time_days)):
        raise ValueError("period must be a finite positive scalar or one value per spot, and reference time finite")
    if np.any(fwhm_days >= period_days):
        raise ValueError("spot widths must be shorter than the rotation period")

    phase_offset_days = centered_time_phase(
        time_days - reference_time_days, period_days, phase_epoch_days[None, :]
    )
    sigma_days = gaussian_sigma_from_fwhm(fwhm_days)  # [day]
    profile = gaussian_peak_profile(phase_offset_days, 0.0, sigma_days[None, :])
    return -depth_counts[None, :] * profile


def evaluate_flare_profile(
    time,
    profile: str,
    amplitude,
    peak_time,
    rise_time=None,
    decay_time=None,
    fwhm=None,
):
    """Return peak-amplitude-normalized flare profiles on a time axis."""
    time = np.asarray(time, dtype=float).reshape(-1, 1)
    amplitude = np.atleast_1d(np.asarray(amplitude, dtype=float))
    peak_time = np.atleast_1d(np.asarray(peak_time, dtype=float))
    if time.size == 0 or amplitude.size != peak_time.size or not np.isfinite(time).all():
        raise ValueError("time must be finite and amplitude/peak_time arrays must have equal nonzero length")
    if not np.isfinite(amplitude).all() or not np.isfinite(peak_time).all():
        raise ValueError("flare amplitudes and peak times must be finite")
    offset = time - peak_time[None, :]

    def positive(values, name):
        values = np.atleast_1d(np.asarray(values, dtype=float))
        if values.size != amplitude.size or not np.isfinite(values).all() or np.any(values <= 0.0):
            raise ValueError(f"{name} must contain one finite positive value per flare")
        return values

    if profile == "flargauss":
        fwhm = positive(fwhm, "fwhm")
        sigma = gaussian_sigma_from_fwhm(fwhm)
        shape = gaussian_peak_profile(offset, 0.0, sigma)
    elif profile == "flarexpd":
        decay_time = positive(decay_time, "decay_time")
        shape = np.where(offset >= 0.0, np.exp(-offset / decay_time), 0.0)
    elif profile == "flarfred":
        rise_time = positive(rise_time, "rise_time")
        decay_time = positive(decay_time, "decay_time")
        shape = np.where(offset < 0.0, np.exp(offset / rise_time), np.exp(-offset / decay_time))
    elif profile == "flardav":
        fwhm = positive(fwhm, "fwhm")
        phase = offset / fwhm
        rise = 1.0 + 1.941 * phase - 0.175 * phase**2 - 2.246 * phase**3 - 1.125 * phase**4
        decay = 0.689 * np.exp(-1.600 * phase) + 0.303 * np.exp(-0.2783 * phase)
        shape = np.where(phase < -1.0, 0.0, np.where(phase <= 0.0, rise, decay))
        shape = np.clip(shape, 0.0, None)
    else:
        flare_profile_parameters(profile)
        raise AssertionError("unreachable")
    return amplitude[None, :] * shape


def retr_dictpropelemtmpl(residual, variance, templates, flux_minimum, flux_maximum,
                          index_position, index_flux, number_parameters, fraction_uniform=0.1,
                          fraction_gaussian=0.5, stdv_log_flux=0.5, exponent=1.0):
    """Return PCAT keywords for a data-informed birth, death, and jump density.

    ``templates`` holds one unit-amplitude element profile per cell of a grid
    uniform in the position unit interval. Positions are drawn with weight
    proportional to the matched-filter chi-squared reduction mixed with a
    uniform fraction; log fluxes [same unit as ``residual``] are drawn around
    the matched-filter amplitude, mixed with the prior. Other element
    parameters are drawn from the prior. The density does not depend on the
    sampler state, so PCAT's Hastings term keeps the chain exact.
    """
    residual = np.asarray(residual, dtype=float).ravel()
    weight = 1.0 / np.asarray(variance, dtype=float).ravel()
    templates = np.asarray(templates, dtype=float)
    if templates.ndim != 2 or templates.shape[1] != residual.size or weight.size != residual.size:
        raise ValueError("templates must have shape (grid, data) matching residual and variance")
    if not 0.0 < fraction_uniform <= 1.0 or not 0.0 <= fraction_gaussian <= 1.0:
        raise ValueError("proposal mixture fractions must lie in the unit interval")
    norm = templates**2 @ weight
    numerator = templates @ (weight * residual)
    amplitude = np.divide(
        numerator,
        norm,
        out=np.zeros_like(numerator),
        where=np.isfinite(norm) & (norm > np.finfo(float).tiny),
    )  # [same unit as residual]
    delta_chi2 = np.maximum(amplitude, 0.0) ** 2 * norm
    score = delta_chi2**exponent
    density = fraction_uniform + (1.0 - fraction_uniform) * score / max(np.mean(score), 1e-300)
    log_range = np.log(flux_maximum / flux_minimum)
    unit_flux = np.log(np.clip(amplitude, flux_minimum, flux_maximum) / flux_minimum) / log_range
    return dict(
        pdfnposipropelem=density,
        cdfnposipropelem=cumulative_sum_fraction(density),
        numbposipropelem=density.size,
        unitfluxpropelem=unit_flux,
        stdvunitfluxpropelem=stdv_log_flux / log_range,
        fracgauspropelem=fraction_gaussian,
        indxposipropelem=int(index_position),
        indxfluxpropelem=int(index_flux),
        numbparapropelem=int(number_parameters),
        retr_drawpropelem=retr_drawpropelemtmpl,
        retr_lpdfpropelem=retr_lpdfpropelemtmpl,
    )


def template_birth_proposal_from_counts(observed_counts, baseline_counts, templates, flux_minimum, flux_maximum,
                                        *args, variance_floor=1.0, **kwargs):
    """Build a template proposal using floored observed counts as the variance."""
    return retr_dictpropelemtmpl(observed_counts - baseline_counts, np.maximum(observed_counts, variance_floor),
                                templates, flux_minimum, flux_maximum, *args, **kwargs)


def _retr_pdfntruncunit(unit, mean, stdv):
    """Normal density truncated to the unit interval."""
    return truncated_unit_normal_density(unit, mean, stdv)


def retr_drawpropelemtmpl(gdat):
    """Draw unit-cube element parameters from the template-matched density."""
    index = bounded_cdf_index(gdat.cdfnposipropelem, np.random.rand(), gdat.numbposipropelem - 1)
    unit = np.random.rand(gdat.numbparapropelem)
    unit[gdat.indxposipropelem] = (index + np.random.rand()) / gdat.numbposipropelem
    if np.random.rand() < gdat.fracgauspropelem:
        mean = gdat.unitfluxpropelem[index]
        stdv = gdat.stdvunitfluxpropelem
        unit[gdat.indxfluxpropelem] = draw_truncated_unit_normal(mean, stdv)
    return unit


def retr_lpdfpropelemtmpl(gdat, unit):
    """Return the log density [unit cube] of the template-matched element proposal."""
    index = min(int(unit[gdat.indxposipropelem] * gdat.numbposipropelem), gdat.numbposipropelem - 1)
    density_position = gdat.pdfnposipropelem[index] / np.mean(gdat.pdfnposipropelem)
    fraction = gdat.fracgauspropelem
    density_flux = 1.0 - fraction + fraction * _retr_pdfntruncunit(
        unit[gdat.indxfluxpropelem], gdat.unitfluxpropelem[index], gdat.stdvunitfluxpropelem
    )
    return float(np.log(density_position) + np.log(density_flux))


__all__ = [
    "FLARE_PROFILE_PARAMETERS",
    "ROTATING_SPOT_PARAMETERS",
    "evaluate_flare_profile",
    "evaluate_rotating_spot_profile",
    "flare_profile_parameters",
    "make_transit_time_likelihood",
    "rotating_spot_parameters",
    "log_likelihood_transit_times",
    "retr_dictpropelemtmpl",
    "retr_drawpropelemtmpl",
    "retr_lpdfpropelemtmpl",
    "template_birth_proposal_from_counts",
]
