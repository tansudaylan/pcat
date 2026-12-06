"""Compact Roman strong-lens injection and probabilistic-catalog benchmark."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import chalcedon
import numpy as np
from scipy.ndimage import convolve, gaussian_filter
from scipy.special import expit
from tdpy.dynamics import circular_position
from tdpy.gaussian import elliptical_gaussian_peak
from tdpy.numerics import gaussian_from_squared_distance, has_masked_or_complex_values
from tdpy.statistics import finite_pair_mask, sum_of_products, sum_squared_residuals_over_variance

from .diagnostics import binomial_wilson_interval
from .likelihood import poisson_log_likelihood
from .psf import _gaussian_sigma_approx


@dataclass(frozen=True)
class RomanLensConfig:
    """Instrument and population assumptions for the synthetic benchmark."""

    number_side: int = 31
    pixel_scale: float = 0.11  # [arcsec pixel^-1]
    psf_fwhm: float = 0.105  # [arcsec]
    psf_fwhm_minor: float | None = None  # [arcsec]
    psf_angle: float = 0.0  # [rad counterclockwise from the positive x pixel axis]
    background: float = 30.0  # [electron pixel^-1]
    read_noise: float = 6.0  # [electron pixel^-1]
    source_counts: float = 8.0e4  # [electron]
    subhalo_fraction: float = 0.5
    reference_einstein_radius: float = 0.03  # [arcsec]
    number_candidates: int = 12
    # even sub-pixel sampling integrates each pixel and never evaluates the singular lens center
    subpixel_sampling: int = 4


@dataclass(frozen=True)
class LensImagePipelineResult:
    """Posterior state and visual products from a PCAT lens-image run."""

    posterior: object
    draws: np.ndarray
    median_parameters: np.ndarray
    model_counts: np.ndarray
    image_fit_path: Path
    parameter_path: Path


def coordinate_grid(config: RomanLensConfig, subpixel_sampling: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Return a square grid of (sub-)pixel centers centered on zero in arcseconds."""
    number = config.number_side * subpixel_sampling
    coordinate = (np.arange(number) - (number - 1) / 2) * config.pixel_scale / subpixel_sampling
    return np.meshgrid(coordinate, coordinate, indexing="xy")


def _psf_sigma_pixels(fwhm, pixel_scale):
    """Convert angular FWHM to pixel sigma using the existing 2.355 approximation."""
    return _gaussian_sigma_approx(fwhm, pixel_scale)


def _deflect(
    x_grid: np.ndarray,
    y_grid: np.ndarray,
    einstein_radius: float,
    subhalo: tuple[float, float, float] | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the deflection of a singular isothermal sphere plus an optional cored point-mass subhalo."""
    deflection = chalcedon.retr_deflsie(x_grid.ravel(), y_grid.ravel(), 0.0, 0.0, einstein_radius).reshape(x_grid.shape + (2,))
    if subhalo is not None:
        x_subhalo, y_subhalo, subhalo_einstein_radius = subhalo
        core_radius = 0.03  # [arcsec]
        deflection = deflection + chalcedon.retr_deflplum(
            x_grid, y_grid, x_subhalo, y_subhalo, subhalo_einstein_radius, core_radius
        )
    return deflection[..., 0], deflection[..., 1]


def render_lens(
    config: RomanLensConfig,
    einstein_radius: float,
    source_x: float,
    source_y: float,
    source_size: float,
    axis_ratio: float,
    source_angle: float,
    subhalo: tuple[float, float, float] | None = None,
) -> np.ndarray:
    """Render a PSF-convolved lensed Gaussian source in detector electrons, integrated over each pixel."""
    sampling = config.subpixel_sampling
    if sampling < 1 or (config.number_side % 2 == 1 and sampling % 2 == 1 and sampling > 1):
        raise ValueError("subpixel_sampling must be 1 or even for an odd number of pixels per side")
    x_grid, y_grid = coordinate_grid(config, sampling)
    alpha_x, alpha_y = _deflect(x_grid, y_grid, einstein_radius, subhalo)
    beta_x = x_grid - alpha_x - source_x  # [arcsec]
    beta_y = y_grid - alpha_y - source_y  # [arcsec]
    cosine = np.cos(source_angle)
    sine = np.sin(source_angle)
    major = cosine * beta_x + sine * beta_y  # [arcsec]
    minor = -sine * beta_x + cosine * beta_y  # [arcsec]
    profile = elliptical_gaussian_peak(major, minor, source_size, axis_ratio * source_size)
    side = config.number_side
    profile = profile.reshape(side, sampling, side, sampling).mean(axis=(1, 3))
    profile *= config.source_counts / profile.sum()
    psf_sigma = _psf_sigma_pixels(config.psf_fwhm, config.pixel_scale)  # [pixel]
    if config.psf_fwhm_minor is None:
        return gaussian_filter(profile, psf_sigma, mode="constant")

    minor_fwhm = config.psf_fwhm_minor
    if minor_fwhm <= 0.0 or config.psf_fwhm <= 0.0:
        raise ValueError("Elliptical PSF FWHM values must be positive.")
    sigma_minor = _psf_sigma_pixels(minor_fwhm, config.pixel_scale)  # [pixel]
    radius = max(1, int(np.ceil(4.0 * max(psf_sigma, sigma_minor))))  # [pixel]
    coordinate = np.arange(-radius, radius + 1)
    x_grid, y_grid = np.meshgrid(coordinate, coordinate, indexing="xy")
    cosine = np.cos(config.psf_angle)
    sine = np.sin(config.psf_angle)
    major_coordinate = x_grid * cosine + y_grid * sine  # [pixel]
    minor_coordinate = -x_grid * sine + y_grid * cosine  # [pixel]
    kernel = elliptical_gaussian_peak(major_coordinate, minor_coordinate, psf_sigma, sigma_minor)
    kernel /= kernel.sum()
    return convolve(profile, kernel, mode="constant", cval=0.0)


def render_lens_counts(
    config: RomanLensConfig,
    parameters: np.ndarray,
    source_size: float,
    source_axis_ratio: float,
    source_angle: float,
) -> np.ndarray:
    """Return PSF-convolved lens and uniform background counts per pixel."""
    return render_lens(
        config, *parameters, source_size, source_axis_ratio, source_angle
    ) + config.background


def render_source_plane_catalog(
    config: RomanLensConfig, einstein_radius: float, source_components, source_sigma: float,
    *, subhalo_components=None,
) -> np.ndarray:
    """Render Gaussian source components through an SIS lens and optional subhalos.

    Each row contains source-plane x and y [arcsec] and unlensed integrated
    flux [electron]. Subhalo rows contain lens-plane x, y and Einstein radius
    [arcsec] for cored point masses with 0.03 arcsec cores. The output excludes
    background and uses a circular PSF.
    """
    if any(has_masked_or_complex_values(value)
           for value in (source_components, subhalo_components, einstein_radius, source_sigma)):
        raise ValueError('Source catalog and lens parameters must be unmasked and real')
    components = np.asarray(source_components, dtype=float)
    if (components.ndim != 2 or components.shape[1] != 3 or not np.isfinite(components).all()
            or np.any(components[:, 2] < 0)):
        raise ValueError('Source catalog must contain finite x, y, and nonnegative flux rows')
    subhalos = (np.empty((0, 3)) if subhalo_components is None
                else np.asarray(subhalo_components, dtype=float))
    if (subhalos.ndim != 2 or subhalos.shape[1] != 3 or not np.isfinite(subhalos).all()
            or np.any(subhalos[:, 2] < 0)):
        raise ValueError('Subhalo catalog must contain finite x, y, and nonnegative Einstein radius rows')
    if (not np.isfinite(einstein_radius) or einstein_radius < 0
            or not np.isfinite(source_sigma) or source_sigma <= 0
            or not np.isfinite(config.pixel_scale) or config.pixel_scale <= 0
            or not np.isfinite(config.psf_fwhm) or config.psf_fwhm < 0
            or config.psf_fwhm_minor is not None):
        raise ValueError('Require a nonnegative lens radius, positive source and pixel scales, and circular PSF')
    sampling = config.subpixel_sampling
    if (not isinstance(sampling, int) or isinstance(sampling, bool) or sampling < 1
            or not isinstance(config.number_side, int) or isinstance(config.number_side, bool)
            or config.number_side < 1
            or (einstein_radius > 0 and config.number_side % 2 == 1 and sampling % 2 == 1)):
        raise ValueError('Subpixel grid must avoid the singular lens center')
    if not len(components):
        return np.zeros((config.number_side, config.number_side))
    grid_x, grid_y = coordinate_grid(config, sampling)
    image_x, image_y = grid_x, grid_y
    if einstein_radius > 0:
        alpha_x, alpha_y = _deflect(image_x, image_y, einstein_radius, None)
        image_x, image_y = image_x - alpha_x, image_y - alpha_y
    if len(subhalos):
        for subhalo_x, subhalo_y, subhalo_radius in subhalos:
            deflection = chalcedon.retr_deflplum(grid_x, grid_y, subhalo_x, subhalo_y, subhalo_radius, 0.03)
            image_x = image_x - deflection[..., 0]
            image_y = image_y - deflection[..., 1]
    brightness = np.zeros_like(image_x)
    for source_x, source_y, flux in components:
        distance_squared = (image_x - source_x)**2 + (image_y - source_y)**2
        brightness += flux * gaussian_from_squared_distance(distance_squared, source_sigma) / (2 * np.pi * source_sigma**2)
    side = config.number_side
    pixels = brightness.reshape(side, sampling, side, sampling).mean(axis=(1, 3)) * config.pixel_scale**2
    return gaussian_filter(pixels, _psf_sigma_pixels(config.psf_fwhm, config.pixel_scale), mode='constant')


def poisson_lens_log_likelihood(state: object, model_name: str, parameters: np.ndarray) -> float:
    """Evaluate a Poisson lens-image likelihood up to data-only terms."""
    model_counts = render_lens_counts(
        state.lens_config,
        parameters,
        state.lens_source_size,
        state.lens_source_axis_ratio,
        state.lens_source_angle,
    )
    observed_counts = state.lens_observed_counts
    return float(np.sum(poisson_log_likelihood(observed_counts, model_counts)))


def gaussian_lens_log_likelihood(state: object, model_name: str, parameters: np.ndarray) -> float:
    """Evaluate a Gaussian likelihood on usable data pixels.

    Masked data pixels are excluded. Masked or nonfinite model predictions on
    usable pixels have zero likelihood. An image without usable pixels raises
    ValueError.
    """
    model_image = render_lens_counts(
        state.lens_config,
        parameters,
        state.lens_source_size,
        state.lens_source_axis_ratio,
        state.lens_source_angle,
    )
    observed = state.lens_observed_image
    variance = state.lens_variance
    valid = np.ma.filled(finite_pair_mask(observed, variance) & (variance > 0.0), False)
    if not np.any(valid):
        raise ValueError("Gaussian lens likelihood requires at least one usable pixel")
    if np.ma.is_masked(model_image[valid]) or not np.isfinite(model_image[valid]).all():
        return -np.inf
    residual = observed - model_image
    return float(-0.5 * np.sum(residual[valid] ** 2 / variance[valid] + np.log(variance[valid])))


def run_lens_image_pipeline(
    config: RomanLensConfig,
    observed_counts: np.ndarray,
    source_size: float,
    source_axis_ratio: float,
    source_angle: float,
    true_parameters: np.ndarray,
    output_root: Path,
    run_name: str,
    visual_stem: str,
    typefileplot: str = "png",
    numbswep: int = 400,
    numbburn: int = 150,
    numbsamp: int = 250,
    initial_parameters: tuple[float, float, float] | None = (),
    numbframanim: int | None = None,
) -> LensImagePipelineResult:
    """Sample a Poisson lens image and write PCAT fit and posterior figures.

    ``initial_parameters`` defaults to the field center with half the maximum
    Einstein radius; pass ``None`` to start from a random draw from the prior.
    ``numbframanim`` records whole-run animation snapshots.
    """
    from .main import sample
    from .plotting import plot_lens_image_fit, plot_lens_parameter_recovery

    output_root = Path(output_root)
    half_width = (config.number_side - 1) * config.pixel_scale / 2.0  # [arcsec]
    if initial_parameters == ():
        initial_parameters = (0.5 * half_width, 0.0, 0.0)  # [arcsec]
    posterior = sample(
        typeexpr="gener",
        retr_llik=poisson_lens_log_likelihood,
        lens_config=config,
        lens_observed_counts=observed_counts,
        lens_source_size=source_size,
        lens_source_axis_ratio=source_axis_ratio,
        lens_source_angle=source_angle,
        parameter_names=("einstein_radius", "source_x", "source_y"),
        prior_types=("self", "self", "self"),
        prior_minima=(0.1, -0.3 * half_width, -0.3 * half_width),  # [arcsec]
        prior_maxima=(0.9 * half_width, 0.3 * half_width, 0.3 * half_width),  # [arcsec]
        initial_values=initial_parameters,  # [arcsec]
        proposal_scales=(0.08, 0.03, 0.03),  # [arcsec]
        propwithsing=True,
        probpropblock=0.0,
        pathbase=str(output_root),
        strgcnfg=run_name,
        numbproc=1,
        numbswep=numbswep,
        numbburn=numbburn,
        numbsamp=numbsamp,
        booladaptstdp=True,
        numbframanim=numbframanim,
        typeseed=42,
        typeverb=-1,
    )
    draws = np.asarray(posterior.listpostparagenrscalbase)
    median_parameters = np.median(draws, axis=0)  # [arcsec]
    model_counts = render_lens_counts(
        config, median_parameters, source_size, source_axis_ratio, source_angle
    )
    visual_root = output_root / "visuals"
    image_fit_path = plot_lens_image_fit(
        visual_root / f"{visual_stem}_image_fit",
        observed_counts,
        model_counts,
        model_counts,
        config.pixel_scale,
        typefileplot,
    )
    parameter_path = plot_lens_parameter_recovery(
        visual_root / f"{visual_stem}_posterior",
        draws,
        np.asarray(true_parameters),
        typefileplot,
    )
    return LensImagePipelineResult(
        posterior=posterior,
        draws=draws,
        median_parameters=median_parameters,
        model_counts=model_counts,
        image_fit_path=image_fit_path,
        parameter_path=parameter_path,
    )


def candidate_positions(einstein_radius: float, number_candidates: int) -> np.ndarray:
    """Place candidate perturbers around the macro Einstein ring."""
    angle = np.linspace(0.0, 2.0 * np.pi, number_candidates, endpoint=False)  # [rad]
    return np.column_stack(circular_position(einstein_radius, angle))


def infer_catalog_probability(
    data: np.ndarray,
    macro_image: np.ndarray,
    templates: np.ndarray,
    variance: np.ndarray,
) -> tuple[float, int, float]:
    """Approximate the posterior for a zero- versus one-perturber catalog."""
    residual = data - macro_image
    weighted_templates = templates / variance
    information = sum_of_products(templates, weighted_templates, axis=(1, 2))
    projection = sum_of_products(residual, weighted_templates, axis=(1, 2))
    # A null template contributes no evidence and should not contaminate the catalog odds.
    amplitudes = np.zeros_like(projection)
    np.divide(projection, information, out=amplitudes, where=information > 0.0)
    amplitudes = np.maximum(amplitudes, 0.0)
    delta_chi_squared = amplitudes**2 * information
    best_index = int(np.argmax(delta_chi_squared))
    parameter_penalty = 3.0 * np.log(data.size)
    look_elsewhere_penalty = 2.0 * np.log(templates.shape[0])
    log_odds = 0.5 * (delta_chi_squared[best_index] - parameter_penalty - look_elsewhere_penalty)
    probability = float(expit(np.clip(log_odds, -40.0, 40.0)))
    return probability, best_index, float(amplitudes[best_index])


def simulate_population(
    number_lenses: int = 500,
    seed: int = 814,
    config: RomanLensConfig | None = None,
) -> tuple[list[dict[str, float | int | bool]], dict[str, np.ndarray]]:
    """Simulate and analyze an ensemble with a zero-or-one perturber catalog."""
    config = config or RomanLensConfig()
    number_injected = round(number_lenses * config.subhalo_fraction)
    if not 0 < number_injected < number_lenses:
        raise ValueError("The benchmark requires at least one injected and null lens.")
    random = np.random.default_rng(seed)
    records: list[dict[str, float | int | bool]] = []
    examples: dict[str, np.ndarray] = {}

    for lens_index in range(number_lenses):
        einstein_radius = random.uniform(0.6, 1.2)  # [arcsec]
        source_x, source_y = random.normal(0.0, 0.08, size=2)  # [arcsec]
        source_size = random.uniform(0.06, 0.14)  # [arcsec]
        axis_ratio = random.uniform(0.55, 1.0)
        source_angle = random.uniform(0.0, np.pi)  # [rad]
        has_subhalo = lens_index < number_injected
        positions = candidate_positions(einstein_radius, config.number_candidates)
        injected_index = int(random.integers(config.number_candidates))
        subhalo_einstein_radius = random.uniform(0.015, 0.045) if has_subhalo else 0.0  # [arcsec]
        subhalo = (*positions[injected_index], subhalo_einstein_radius) if has_subhalo else None

        macro_signal = render_lens(
            config, einstein_radius, source_x, source_y, source_size, axis_ratio, source_angle
        )
        true_signal = render_lens(
            config, einstein_radius, source_x, source_y, source_size, axis_ratio, source_angle, subhalo
        )
        expectation = true_signal + config.background  # [electron pixel^-1]
        data = random.poisson(expectation) + random.normal(0.0, config.read_noise, expectation.shape)
        macro_image = macro_signal + config.background  # [electron pixel^-1]
        variance = expectation + config.read_noise**2  # [electron^2 pixel^-2]
        injected_signal_to_noise = float(
            np.sqrt(sum_squared_residuals_over_variance(true_signal - macro_signal, variance))
        )
        templates = np.stack(
            [
                render_lens(
                    config,
                    einstein_radius,
                    source_x,
                    source_y,
                    source_size,
                    axis_ratio,
                    source_angle,
                    (*position, config.reference_einstein_radius),
                )
                - macro_signal
                for position in positions
            ]
        )
        probability, recovered_index, recovered_scale = infer_catalog_probability(
            data, macro_image, templates, variance
        )
        records.append(
            {
                "lens_index": lens_index,
                "has_subhalo": has_subhalo,
                "macro_einstein_radius_arcsec": einstein_radius,
                "source_size_arcsec": source_size,
                "source_axis_ratio": axis_ratio,
                "injected_index": injected_index if has_subhalo else -1,
                "subhalo_einstein_radius_arcsec": subhalo_einstein_radius,
                "injected_signal_to_noise": injected_signal_to_noise,
                "posterior_one": probability,
                "recovered_index": recovered_index,
                "recovered_scale": recovered_scale,
            }
        )
        if lens_index in (0, number_injected):
            examples[f"lens_{lens_index}_data"] = data
            examples[f"lens_{lens_index}_macro"] = macro_image
            examples[f"lens_{lens_index}_residual"] = data - macro_image

    return records, examples


def summarize_population(
    records: list[dict[str, float | int | bool]],
    detection_threshold: float = 0.5,
) -> dict[str, float | int]:
    """Return detection and localization metrics at a posterior threshold.

    Each posterior_one value must be an unmasked finite real scalar in [0, 1].
    Each has_subhalo value must be an unmasked Boolean or real scalar 0 or 1.
    Localization indices must be unmasked integer-valued scalars; fractional
    values are rejected rather than truncated. Integer strings remain valid.
    The detection threshold must be an unmasked finite real scalar in [0, 1].
    """
    if np.ma.is_masked(detection_threshold):
        raise ValueError("detection_threshold must be unmasked and between zero and one.")
    threshold = np.asarray(detection_threshold)
    if (threshold.ndim != 0 or threshold.dtype.kind not in 'biuf' or not np.isfinite(threshold)
            or not 0.0 <= threshold <= 1.0):
        raise ValueError("detection_threshold must be a finite real scalar between zero and one.")
    truth_values = [record["has_subhalo"] for record in records]
    if any(np.ma.is_masked(value) or np.ndim(value) != 0 for value in truth_values):
        raise ValueError("has_subhalo values must be unmasked binary real scalars")
    truth_flags = np.asarray(truth_values)
    if truth_flags.dtype.kind not in 'biuf' or not np.isin(truth_flags, (0, 1)).all():
        raise ValueError("has_subhalo values must be unmasked binary real scalars")
    truth = truth_flags.astype(bool)
    probabilities = [record["posterior_one"] for record in records]
    if any(np.ma.is_masked(value) or np.ndim(value) != 0 or np.iscomplexobj(value)
           for value in probabilities):
        raise ValueError("Posterior probabilities must be unmasked real scalars")
    probability = np.array(probabilities, dtype=float)
    if (probability.shape != (len(records),) or not np.isfinite(probability).all()
            or np.any((probability < 0.0) | (probability > 1.0))):
        raise ValueError("Posterior probabilities must be finite scalars between zero and one")
    detected = probability >= detection_threshold
    index_arrays = []
    for field in ("injected_index", "recovered_index"):
        values = [record[field] for record in records]
        if any(np.ma.is_masked(value) or np.ndim(value) != 0 for value in values):
            raise ValueError(f"{field} values must be unmasked integer-valued scalars")
        scalars = [np.asarray(value) for value in values]
        if any(value.dtype.kind not in 'biufUS' or
               (value.dtype.kind == 'f' and (not np.isfinite(value) or value != np.floor(value)))
               for value in scalars):
            raise ValueError(f"{field} values must be unmasked integer-valued scalars")
        index_arrays.append(np.array(values, dtype=int))
    injected_index, recovered_index = index_arrays
    number_injected = int(truth.sum())
    number_null = len(records) - number_injected
    true_positive_interval = binomial_wilson_interval(int(detected[truth].sum()), number_injected)
    false_positive_interval = binomial_wilson_interval(int(detected[~truth].sum()), number_null)
    return {
        "number_lenses": len(records),
        "number_injected": number_injected,
        "true_positive_rate": float(detected[truth].mean()),
        "true_positive_rate_lower": true_positive_interval[0],
        "true_positive_rate_upper": true_positive_interval[1],
        "false_positive_rate": float(detected[~truth].mean()),
        "false_positive_rate_lower": false_positive_interval[0],
        "false_positive_rate_upper": false_positive_interval[1],
        "localization_rate": float((recovered_index[truth] == injected_index[truth]).mean()),
        "mean_posterior_injected": float(probability[truth].mean()),
        "mean_posterior_null": float(probability[~truth].mean()),
    }


from .plotting import plot_detection_diagnostic
