#!/usr/bin/env python
"""Run a genuine PCAT Chandra-style source-detection pipeline example and let it produce the figures."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from tdpy.numerics import has_masked_or_complex_values
from tdpy.paths import utc_random_run_tag
from tdpy.statistics import exp_relative_to_max, positive_rate_poisson_log_kernel, quantile_triplet, sum_log_density, sum_of_products

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pcat.likelihood import poisson_log_likelihood
from pcat.proposals import normalize_log_weights
from pcat.diagnostics import catalog_count_probabilities

RUN_NAME = "chandra_point_source_catalog"
OUTPUT_ROOT = Path(__file__).resolve().parents[1] / RUN_NAME


def make_faint_source_background_scene(seed: int = 173) -> dict[str, object]:
    """Make one synthetic Chandra-style image with a known faint population."""
    from pcat.image import forward_model_image, make_gaussian_scene

    image_shape = (24, 24)
    true_background = 2.0  # [count pixel^-1]
    psf_sigma_pixels = 0.8  # [pixel]
    intrinsic_sigma_pixels = 0.35  # [pixel]
    bright_sources = np.array(((6.0, 6.0, 650.0), (17.0, 18.0, 450.0)))
    source_coordinates = np.linspace(2.5, 20.5, 8)
    faint_xpos, faint_ypos = np.meshgrid(source_coordinates, source_coordinates)
    faint_sources = np.column_stack((
        faint_xpos.ravel(),
        faint_ypos.ravel(),
        np.full(faint_xpos.size, 4.0),
    ))
    source_parameters = np.vstack((bright_sources, faint_sources))
    true_source_image = make_gaussian_scene(
        image_shape, source_parameters, intrinsic_sigma_pixels
    )
    true_source_counts = forward_model_image(
        true_source_image, psf_sigma_pixels
    )["observed_image"]
    rng = np.random.default_rng(seed)
    observed_counts = rng.poisson(true_source_counts + true_background).astype(float)

    source_counts_by_cut = {}
    for flux_cut in (1.0, 10.0):
        retained_sources = source_parameters[source_parameters[:, 2] >= flux_cut]
        retained_image = make_gaussian_scene(
            image_shape, retained_sources, intrinsic_sigma_pixels
        )
        source_counts_by_cut[flux_cut] = forward_model_image(
            retained_image, psf_sigma_pixels
        )["observed_image"]

    omitted_surface_brightness = float(np.mean(
        source_counts_by_cut[1.0] - source_counts_by_cut[10.0]
    ))
    return {
        "image_shape": image_shape,
        "true_background": true_background,
        "psf_sigma_pixels": psf_sigma_pixels,
        "intrinsic_sigma_pixels": intrinsic_sigma_pixels,
        "source_parameters": source_parameters,
        "observed_counts": observed_counts,
        "true_source_counts": true_source_counts,
        "source_counts_by_cut": source_counts_by_cut,
        "omitted_surface_brightness": omitted_surface_brightness,
    }


def make_single_star_scene(seed: int = 173) -> dict[str, object]:
    """Simulate one centered point source in a 15-by-15 Poisson image."""
    from pcat.image import forward_model_image, make_gaussian_scene

    image_shape = (15, 15)
    source_position = (7.0, 7.0)  # [pixel]
    true_source_flux = 120.0  # [count]
    true_background = 0.6  # [count pixel^-1]
    psf_sigma_pixels = 0.8  # [pixel]
    intrinsic_sigma_pixels = 0.2  # [pixel]
    source_parameters = np.array([[*source_position, true_source_flux]])
    source_image = make_gaussian_scene(image_shape, source_parameters, intrinsic_sigma_pixels)
    source_counts = forward_model_image(source_image, psf_sigma_pixels)["observed_image"]
    unit_source_image = make_gaussian_scene(
        image_shape, [[*source_position, 1.0]], intrinsic_sigma_pixels
    )
    unit_source_template = forward_model_image(
        unit_source_image, psf_sigma_pixels
    )["observed_image"]
    rng = np.random.default_rng(seed)
    observed_counts = rng.poisson(source_counts + true_background).astype(float)
    return {
        "image_shape": image_shape,
        "source_position_pixels": source_position,
        "true_source_flux_counts": true_source_flux,
        "true_background_counts_per_pixel": true_background,
        "psf_sigma_pixels": psf_sigma_pixels,
        "intrinsic_sigma_pixels": intrinsic_sigma_pixels,
        "source_parameters": source_parameters,
        "unit_source_image": unit_source_image,
        "unit_source_template": unit_source_template,
        "source_counts": source_counts,
        "observed_counts": observed_counts,
    }


def _background_log_likelihood(gdat, strgmodl, values) -> float:
    """Score Poisson pixels with a fixed source image and fitted background."""
    background = float(values[0])
    if not np.isfinite(background) or background <= 0.0:
        return -np.inf
    expected_counts = np.asarray(gdat.source_counts, dtype=float) + background
    observed_counts = np.asarray(gdat.observed_counts, dtype=float)
    if expected_counts.shape != observed_counts.shape or np.any(expected_counts <= 0.0):
        return -np.inf
    return float(np.sum(poisson_log_likelihood(observed_counts, expected_counts)))


def _single_star_log_likelihood(gdat, strgmodl, values) -> float:
    """Score a known-position source with sampled flux, background, and optional PSF width."""
    values = np.asarray(values, dtype=float)
    if values.shape not in {(2,), (3,)}:
        return -np.inf
    source_flux, background = values[:2]
    if not np.isfinite(source_flux) or source_flux <= 0.0:
        return -np.inf
    if not np.isfinite(background) or background <= 0.0:
        return -np.inf
    if values.size == 3:
        psf_sigma_pixels = values[2]
        if not np.isfinite(psf_sigma_pixels) or psf_sigma_pixels <= 0.0:
            return -np.inf
        from pcat.image import forward_model_image

        unit_source_template = forward_model_image(
            gdat.unit_source_image, psf_sigma_pixels
        )["observed_image"]
    else:
        unit_source_template = gdat.unit_source_template
    expected_counts = unit_source_template * source_flux + background
    observed_counts = np.asarray(gdat.observed_counts, dtype=float)
    if expected_counts.shape != observed_counts.shape or np.any(expected_counts <= 0.0):
        return -np.inf
    return float(np.sum(poisson_log_likelihood(observed_counts, expected_counts)))


def _single_star_posterior_mean_field(scene, samples):
    from pcat.image import forward_model_image

    if samples.shape[1] == 2:
        return scene['unit_source_template'] * samples[:, 0].mean() + samples[:, 1].mean()
    total = np.zeros(scene['image_shape'])
    for flux, background, width in samples:
        template = forward_model_image(scene['unit_source_image'], width)['observed_image']
        total += template * flux + background
    return total / len(samples)


def _background_reference_quantiles(observed_counts, source_counts, grid):
    expected_counts = source_counts[None, :, :] + grid[:, None, None]
    log_likelihood = np.sum(
        observed_counts[None, :, :] * np.log(expected_counts) - expected_counts,
        axis=(1, 2),
    )
    weights = exp_relative_to_max(log_likelihood)
    cumulative = np.cumsum(weights)
    cumulative /= cumulative[-1]
    return np.interp((0.16, 0.5, 0.84), cumulative, grid)


def run_background_cut_comparison(
    output_root: Path | None = None,
    *,
    seed: int = 173,
    numbswep: int = 6000,
    typefileplot: str = "png",
    example_root: Path = OUTPUT_ROOT,
) -> dict[str, object]:
    """Sample the background with and without a synthetic faint source population."""
    import matplotlib.pyplot as plt

    from pcat.fixed import sample_fixed
    from pcat.demo import configure_example_style, save_example_figure
    from tdpy.verbosity import print

    if numbswep < 500:
        raise ValueError("numbswep must be at least 500 for the background comparison")
    if typefileplot not in {"png", "pdf"}:
        raise ValueError("typefileplot must be 'png' or 'pdf'")
    scene = make_faint_source_background_scene(seed)
    output_root = (
        Path(output_root) if output_root is not None
        else Path(example_root) / "data" / "faint_source_background"
    )
    run_tag = utc_random_run_tag()
    run_directory = output_root / run_tag
    run_directory.mkdir(parents=True, exist_ok=False)
    scene_path = run_directory / "synthetic_scene.npz"
    print(f"Writing to {scene_path}...")
    np.savez_compressed(
        scene_path,
        source_parameters=scene["source_parameters"],
        observed_counts=scene["observed_counts"],
        true_source_counts=scene["true_source_counts"],
        model_source_counts_fmin_1=scene["source_counts_by_cut"][1.0],
        model_source_counts_fmin_10=scene["source_counts_by_cut"][10.0],
    )

    prior_bounds = (0.01, 6.0)  # [count pixel^-1]
    background_grid = np.linspace(*prior_bounds, 6001)
    burn_count = numbswep // 5
    fit_results = {}
    for index, flux_cut in enumerate((1.0, 10.0)):
        source_counts = scene["source_counts_by_cut"][flux_cut]
        posterior = sample_fixed(
            retr_llik=_background_log_likelihood,
            observed_counts=scene["observed_counts"],
            source_counts=source_counts,
            parameter_names=("background",),
            prior_types=("self",),
            prior_minima=(prior_bounds[0],),
            prior_maxima=(prior_bounds[1],),
            initial_values=(scene["true_background"],),
            proposal_scales=(0.03,),
            pathbase=run_directory,
            strgcnfg=f"background_fmin_{flux_cut:g}",
            typeseed=seed + index,
            numbproc=1,
            numbswep=numbswep,
            numbburn=burn_count,
            numbsamp=numbswep - burn_count,
            booladaptstdp=True,
            boolmakeplot=False,
            makeanim=False,
            typeverb=0,
        )
        samples = np.asarray(posterior.listpostparagenrscalbase, dtype=float).reshape(-1)
        reference_quantiles = _background_reference_quantiles(
            scene["observed_counts"], source_counts, background_grid
        )
        sample_quantiles = quantile_triplet(samples)
        fit_results[str(flux_cut)] = {
            "sample_quantiles": sample_quantiles.tolist(),
            "grid_reference_quantiles": reference_quantiles.tolist(),
        }

    summary = {
        "seed": seed,
        "numbswep": numbswep,
        "image_shape": list(scene["image_shape"]),
        "true_background_counts_per_pixel": scene["true_background"],
        "faint_source_count": 64,
        "faint_source_flux_counts": 4.0,
        "bright_source_fluxes_counts": [650.0, 450.0],
        "omitted_faint_surface_brightness_counts_per_pixel": scene["omitted_surface_brightness"],
        "interpretation": "Synthetic fixed-catalog experiment; source positions and retained-source fluxes are known, and only the constant background is sampled.",
        "fits": fit_results,
    }
    summary_path = run_directory / "summary.json"
    print(f"Writing to {summary_path}...")
    summary_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    configure_example_style("white")
    figure, axis = plt.subplots(figsize=(7.2, 4.6))
    colors = {"1.0": "#006D77", "10.0": "#C44536"}
    for flux_cut, result in fit_results.items():
        quantiles = result["sample_quantiles"]
        axis.errorbar(
            quantiles[1], float(flux_cut),
            xerr=[[quantiles[1] - quantiles[0]], [quantiles[2] - quantiles[1]]],
            fmt="o", color=colors[flux_cut], capsize=3,
            label=f"PCAT samples, $f_{{min}}={float(flux_cut):g}$",
        )
        reference = result["grid_reference_quantiles"]
        axis.plot(reference[1], float(flux_cut), marker="|", color="black", ms=13)
    axis.axvline(scene["true_background"], color="#222222", ls="--", label="True background")
    axis.axvline(
        scene["true_background"] + scene["omitted_surface_brightness"],
        color="#7A5195", ls=":", label="True background + omitted faint mean",
    )
    axis.set_yticks((1.0, 10.0), labels=("Include faint sources", "Omit faint sources"))
    axis.set_xlabel("Inferred background [counts pixel$^{-1}$]")
    axis.set_title("Faint-source omission shifts the fitted background")
    axis.legend(frameon=False, loc="best")
    figure_path = save_example_figure(
        figure, Path(example_root), f"faint_source_background_{run_tag}", typefileplot
    )
    return {
        "run_directory": run_directory,
        "figure_path": figure_path,
        "summary": summary,
    }


def run_single_star_15x15(
    output_root: Path | None = None,
    *,
    seed: int = 173,
    numbswep: int = 6000,
    typefileplot: str = "png",
    float_psf: bool = False,
    example_root: Path = OUTPUT_ROOT,
) -> dict[str, object]:
    """Fit one centered source with fixed or sampled PSF width in a synthetic image."""
    import matplotlib.pyplot as plt

    from pcat.demo import configure_example_style, save_example_figure
    from pcat.fixed import sample_fixed
    from tdpy.verbosity import print

    if numbswep < 500:
        raise ValueError("numbswep must be at least 500 for the single-star fit")
    if typefileplot not in {"png", "pdf"}:
        raise ValueError("typefileplot must be 'png' or 'pdf'")
    if not isinstance(float_psf, bool):
        raise ValueError("float_psf must be a boolean")
    scene = make_single_star_scene(seed)
    output_root = (
        Path(output_root) if output_root is not None
        else Path(example_root) / "data" / "single_star_15x15"
    )
    run_tag = utc_random_run_tag()
    run_directory = output_root / run_tag
    run_directory.mkdir(parents=True, exist_ok=False)
    scene_path = run_directory / "synthetic_scene.npz"
    print(f"Writing to {scene_path}...")
    np.savez_compressed(
        scene_path,
        source_parameters=scene["source_parameters"],
        unit_source_image=scene["unit_source_image"],
        unit_source_template=scene["unit_source_template"],
        source_counts=scene["source_counts"],
        observed_counts=scene["observed_counts"],
    )

    burn_count = numbswep // 5
    parameter_names = ["source_flux", "background"]
    prior_minima = [0.01, 0.01]
    prior_maxima = [300.0, 3.0]
    initial_values = [scene["true_source_flux_counts"], scene["true_background_counts_per_pixel"]]
    proposal_scales = [2.0, 0.05]
    if float_psf:
        parameter_names.append("psf_sigma_pixels")
        prior_minima.append(0.4)
        prior_maxima.append(1.2)
        initial_values.append(scene["psf_sigma_pixels"])
        proposal_scales.append(0.03)

    posterior = sample_fixed(
        retr_llik=_single_star_log_likelihood,
        observed_counts=scene["observed_counts"],
        unit_source_image=scene["unit_source_image"],
        unit_source_template=scene["unit_source_template"],
        parameter_names=tuple(parameter_names),
        prior_types=("self",) * len(parameter_names),
        prior_minima=tuple(prior_minima),
        prior_maxima=tuple(prior_maxima),
        initial_values=tuple(initial_values),
        proposal_scales=tuple(proposal_scales),
        pathbase=run_directory,
        strgcnfg="single_star_15x15",
        typeseed=seed,
        numbproc=1,
        numbswep=numbswep,
        numbburn=burn_count,
        numbsamp=numbswep - burn_count,
        booladaptstdp=True,
        boolmakeplot=False,
        makeanim=False,
        typeverb=0,
    )
    samples = np.asarray(posterior.listpostparagenrscalbase, dtype=float).reshape(
        -1, len(parameter_names)
    )
    true_field = scene['source_counts'] + scene['true_background_counts_per_pixel']
    posterior_mean_field = _single_star_posterior_mean_field(scene, samples)
    field_path = run_directory / 'field_comparison.npz'
    print(f"Writing to {field_path}...")
    np.savez_compressed(field_path, true_expected_counts=true_field,
                        posterior_mean_counts=posterior_mean_field)
    quantiles = quantile_triplet(samples, axis=0)
    posterior_quantiles = {
        name: quantiles[:, index].tolist()
        for index, name in enumerate(("source_flux_counts", "background_counts_per_pixel"))
    }
    if float_psf:
        posterior_quantiles["psf_sigma_pixels"] = quantiles[:, 2].tolist()
    summary = {
        "seed": seed,
        "numbswep": numbswep,
        "image_shape": list(scene["image_shape"]),
        "source_count": 1,
        "source_position_pixels": list(scene["source_position_pixels"]),
        "true_source_flux_counts": scene["true_source_flux_counts"],
        "true_background_counts_per_pixel": scene["true_background_counts_per_pixel"],
        "true_psf_sigma_pixels": scene["psf_sigma_pixels"],
        "psf_mode": "sampled" if float_psf else "fixed",
        "psf_prior_pixels": [0.4, 1.2] if float_psf else None,
        "posterior_quantiles": posterior_quantiles,
        "retained_draws": len(samples),
        "field_comparison_file": field_path.name,
        "interpretation": (
            "Synthetic fixed-position one-source fit; PCAT samples source flux and constant background. "
            + ("PSF width is sampled with a uniform 0.4-to-1.2-pixel prior. " if float_psf else
               "PSF width is fixed at the injected value. ")
            + "Source position is known and the source count is fixed at one."
        ),
    }
    summary_path = run_directory / "summary.json"
    print(f"Writing to {summary_path}...")
    summary_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    configure_example_style("white")
    median_flux, median_background = quantiles[1, :2]
    if float_psf:
        from pcat.image import forward_model_image

        model_template = forward_model_image(
            scene["unit_source_image"], quantiles[1, 2]
        )["observed_image"]
    else:
        model_template = scene["unit_source_template"]
    model_counts = model_template * median_flux + median_background
    figure, axes = plt.subplots(1, 4 if float_psf else 3,
                                figsize=(12.0 if float_psf else 10.0, 3.5), constrained_layout=True)
    maximum_counts = max(float(scene["observed_counts"].max()), float(model_counts.max()))
    image = axes[0].imshow(scene["observed_counts"], origin="lower", cmap="magma",
                           vmin=0.0, vmax=maximum_counts)
    axes[0].scatter(*scene["source_position_pixels"], marker="x", color="cyan", s=55)
    axes[0].set_title("Observed counts")
    axes[1].imshow(model_counts, origin="lower", cmap="magma", vmin=0.0, vmax=maximum_counts)
    axes[1].set_title("Posterior median model")
    for axis in axes[:2]:
        axis.set(xlabel="x [pixel]", xlim=(-0.5, 14.5), ylim=(-0.5, 14.5))
        axis.set_aspect("equal")
    axes[0].set_ylabel("y [pixel]")
    figure.colorbar(image, ax=axes[:2], label="Counts [count]", shrink=0.85)
    axes[2].hist(samples[:, 0], bins=35, color="#007360", alpha=0.85)
    axes[2].axvline(scene["true_source_flux_counts"], color="#A51417", linestyle="--",
                    label="Injected value")
    axes[2].axvline(median_flux, color="black", label="Posterior median")
    axes[2].set(xlabel="Source flux [count]", ylabel="Posterior draws [count]")
    if float_psf:
        axes[3].hist(samples[:, 2], bins=30, color="#0072B2", alpha=0.85)
        axes[3].axvline(scene["psf_sigma_pixels"], color="#A51417", linestyle="--",
                        label="Injected width")
        axes[3].axvline(quantiles[1, 2], color="black", label="Posterior median")
        axes[3].set(xlabel="PSF width [pixel]", ylabel="Posterior draws [count]",
                    xlim=(0.4, 1.2))
        axes[3].set_title("Sampled PSF width")
    else:
        axes[2].set_title(f"PSF fixed at {scene['psf_sigma_pixels']:.1f} pixel")
    handles, labels = axes[2].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncols=2,
                  fancybox=True, framealpha=1.)
    figure.suptitle("One centered point source in a 15-by-15 image")
    figure_path = save_example_figure(
        figure, Path(example_root), f"single_star_15x15_{run_tag}", typefileplot
    )
    comparison, axis = plt.subplots(figsize=(5.0, 4.5), constrained_layout=True)
    axis.scatter(true_field.ravel(), posterior_mean_field.ravel(), s=12, color="#007360", alpha=0.7)
    maximum = max(float(true_field.max()), float(posterior_mean_field.max()))
    axis.plot([0, maximum], [0, maximum], color="black", linestyle="--", label="Equal counts")
    axis.set(xlabel="True expected counts [count pixel$^{-1}$]",
             ylabel="Posterior mean counts [count pixel$^{-1}$]", xlim=(0, maximum * 1.05),
             ylim=(0, maximum * 1.05), title="Synthetic one-source image")
    axis.grid(False)
    comparison_path = save_example_figure(
        comparison, Path(example_root), f"single_star_field_comparison_{run_tag}", typefileplot
    )
    return {"run_directory": run_directory, "figure_path": figure_path, "summary": summary,
            "field_comparison_path": comparison_path}


def source_count_information() -> dict[str, np.ndarray]:
    """Calculate exact count-space information for the notebook's one-bin toy model."""
    from scipy.special import gammaln

    counts = np.arange(5)
    penalties = np.linspace(0.0, 3.0, 31)
    log_prior = -penalties[:, None] * counts - gammaln(counts + 1)
    log_prior = normalize_log_weights(log_prior, axis=1)
    rate = 1.0 + 2.0 * counts
    log_likelihood = positive_rate_poisson_log_kernel(4, rate)
    log_posterior = log_prior + log_likelihood
    log_posterior = normalize_log_weights(log_posterior, axis=1)
    posterior = np.exp(log_posterior)
    information = sum_of_products(posterior, log_posterior - log_prior, axis=1)
    return {'counts': counts, 'penalties': penalties, 'prior': np.exp(log_prior),
            'posterior': posterior, 'information_nats': information}


def _pixel_histogram_log_likelihood(histogram, maximum_sources, background, source_flux):
    """Sum histogram probabilities for uniformly placed, equal-flux one-pixel sources."""
    from scipy.special import gammaln

    bins = np.flatnonzero(histogram)
    target = tuple(int(histogram[index]) for index in bins)
    number_pixels = int(np.sum(histogram))
    states = {(tuple(0 for _ in bins), 0): 0.0}
    for _ in range(number_pixels):
        updated = {}
        for (used, total_sources), log_weight in states.items():
            for index, observed in enumerate(bins):
                if used[index] == target[index]:
                    continue
                next_used = list(used)
                next_used[index] += 1
                for local_sources in range(maximum_sources - total_sources + 1):
                    rate = background + source_flux * local_sources
                    value = (log_weight + observed * np.log(rate) - rate
                             - gammaln(observed + 1) - gammaln(local_sources + 1))
                    key = (tuple(next_used), total_sources + local_sources)
                    updated[key] = np.logaddexp(updated.get(key, -np.inf), value)
        states = updated
    counts = np.arange(maximum_sources + 1)
    return np.array([states[(target, int(count))] for count in counts]) + gammaln(counts + 1) - counts * np.log(number_pixels)


def compare_source_count_methods(*, seed: int = 173, numbswep: int = 30000) -> dict[str, object]:
    """Compare catalog, summed-count, image, and histogram inference on a synthetic image."""
    from itertools import product
    from scipy.special import logsumexp
    from pcat.transdimensional import poisson_count_log_weights, sample_catalog

    if not isinstance(seed, (int, np.integer)) or isinstance(seed, (bool, np.bool_)) or seed < 0:
        raise ValueError('seed must be a nonnegative integer')
    if not isinstance(numbswep, (int, np.integer)) or isinstance(numbswep, (bool, np.bool_)) or numbswep < 5:
        raise ValueError('numbswep must be an integer of at least five')
    number_pixels, maximum_sources = 4, 5
    background, source_flux, prior_mean = 1.0, 3.0, 2.0  # [count pixel^-1], [count], dimensionless
    injected_pixels = np.array([0, 2])
    expected = background + source_flux * np.bincount(injected_pixels, minlength=number_pixels)
    observed = np.random.default_rng(seed).poisson(expected)
    source_counts = np.arange(maximum_sources + 1)
    log_prior = poisson_count_log_weights(source_counts, prior_mean)

    def likelihood(base, catalog):
        locations = np.minimum(catalog[:, 0].astype(int), number_pixels - 1)
        rates = background + source_flux * np.bincount(locations, minlength=number_pixels)
        return float(np.sum(positive_rate_poisson_log_kernel(observed, rates)))

    pixel_log_likelihood = []
    fixed_count_mean_fields = []
    for count in source_counts:
        assignments = np.asarray(list(product(range(number_pixels), repeat=count)), dtype=int).reshape(
            number_pixels ** count, count
        )
        rates = np.array([background + source_flux * np.bincount(row, minlength=number_pixels)
                          for row in assignments])
        log_values = np.sum(positive_rate_poisson_log_kernel(observed, rates), axis=1)
        pixel_log_likelihood.append(logsumexp(log_values) - count * np.log(number_pixels))
        assignment_weights = np.exp(normalize_log_weights(log_values))
        fixed_count_mean_fields.append(assignment_weights @ rates)
    total_rates = number_pixels * background + source_flux * source_counts
    stacked_log_likelihood = positive_rate_poisson_log_kernel(observed.sum(), total_rates)
    pixel_count_histogram = np.bincount(observed)
    histogram_log_likelihood = _pixel_histogram_log_likelihood(
        pixel_count_histogram, maximum_sources, background, source_flux,
    )
    pixel_posterior = np.exp(normalize_log_weights(log_prior + pixel_log_likelihood))
    stacked_posterior = np.exp(normalize_log_weights(log_prior + stacked_log_likelihood))
    histogram_posterior = np.exp(normalize_log_weights(log_prior + histogram_log_likelihood))
    samples = sample_catalog(
        likelihood, [[0.0, 1.0]], [[0.0, float(number_pixels)]],
        maximum_components=maximum_sources, count_prior_mean=prior_mean,
        number_steps=int(numbswep), burn_steps=int(numbswep) // 5, thinning=1, seed=int(seed),
    )
    catalog_posterior = catalog_count_probabilities(
        samples['component_counts'], minlength=maximum_sources + 1
    )
    catalog_fields = [background + source_flux * np.bincount(
        np.minimum(catalog[:, 0].astype(int), number_pixels - 1), minlength=number_pixels
    ) for catalog in samples['catalog_samples']]
    return {'observed': observed, 'expected': expected, 'injected_pixels': injected_pixels,
            'source_counts': source_counts, 'background': background, 'source_flux': source_flux,
            'prior_mean': prior_mean, 'stacked_posterior': stacked_posterior,
            'pixel_posterior': pixel_posterior, 'catalog_posterior': catalog_posterior,
            'pixel_count_histogram': pixel_count_histogram,
            'histogram_log_likelihood': histogram_log_likelihood,
            'histogram_posterior': histogram_posterior,
            'fixed_count_mean_fields': np.asarray(fixed_count_mean_fields),
            'catalog_mean_field': np.mean(catalog_fields, axis=0),
            'sampler': samples}


def plot_source_count_dimensionality(result):
    """Compare posterior mean pixel rates for four source-count assumptions."""
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(2, 2, figsize=(9, 6), sharex=True, sharey=True,
                                constrained_layout=True)
    pixels = np.arange(len(result['observed']))
    panels = (
        ('Fixed 2 sources, exact', result['fixed_count_mean_fields'][2]),
        ('Variable sources, PCAT', result['catalog_mean_field']),
        ('Fixed 1 source, exact', result['fixed_count_mean_fields'][1]),
        ('Fixed 3 sources, exact', result['fixed_count_mean_fields'][3]),
    )
    for axis, (title, field) in zip(axes.flat, panels):
        axis.bar(pixels, field, color='#007360', label='Posterior mean')
        axis.plot(pixels, result['expected'], 'x', color='#b23b37', markersize=8,
                  label='True expected counts')
        axis.plot(pixels, result['observed'], 'o', color='black', markersize=4,
                  label='Observed counts')
        axis.set_title(title)
        axis.set_xticks(pixels)
        axis.grid(False)
    figure.supxlabel('Pixel index')
    figure.supylabel('Counts [count]')
    handles, labels = axes.flat[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc='outside upper center', ncols=3, fancybox=True, framealpha=1.)
    return figure


def compare_source_centered_stacking(*, seed: int = 173, numbswep: int = 30000,
                                     psf_sigma_pixels=None, flux_bounds=None) -> dict[str, object]:
    """Compare source-centered stacking and catalog inference with a fixed PSF."""
    from itertools import product
    from scipy.special import logsumexp
    from pcat.transdimensional import poisson_count_log_weights, sample_catalog

    if not isinstance(seed, (int, np.integer)) or isinstance(seed, (bool, np.bool_)) or seed < 0:
        raise ValueError('seed must be a nonnegative integer')
    if not isinstance(numbswep, (int, np.integer)) or isinstance(numbswep, (bool, np.bool_)) or numbswep < 5:
        raise ValueError('numbswep must be an integer of at least five')
    if psf_sigma_pixels is not None:
        if has_masked_or_complex_values(psf_sigma_pixels):
            raise ValueError('psf_sigma_pixels must be an unmasked positive finite scalar')
        sigma = np.asarray(psf_sigma_pixels)
        if sigma.shape != () or sigma.dtype.kind not in 'iuf' or not np.isfinite(sigma) or sigma <= 0:
            raise ValueError('psf_sigma_pixels must be an unmasked positive finite scalar')
        psf_sigma_pixels = float(sigma)
    if flux_bounds is not None:
        if has_masked_or_complex_values(flux_bounds):
            raise ValueError('flux_bounds must contain two unmasked positive finite values')
        raw_bounds = np.asarray(flux_bounds, dtype=object)
        bounds = np.asarray(flux_bounds)
        if (bounds.shape != (2,) or bounds.dtype.kind not in 'iuf'
                or any(isinstance(value, (bool, np.bool_)) for value in raw_bounds.flat)
                or not np.isfinite(bounds).all() or bounds[0] <= 0 or bounds[0] >= bounds[1]):
            raise ValueError('flux_bounds must contain two increasing positive finite values')
        flux_bounds = tuple(float(value) for value in bounds)
    background, source_flux, prior_mean = 1.0, 3.0, 2.0  # [count pixel^-1], [count], dimensionless
    template = np.zeros((3, 3))
    template[1, 1] = 1.0
    if psf_sigma_pixels is not None:
        from pcat.image import forward_model_image
        template = forward_model_image(template, psf_sigma_pixels)['observed_image']
    if flux_bounds is None:
        true_fluxes = np.full(2, source_flux)
        expected = np.broadcast_to(background + source_flux * template, (2, 3, 3)).copy()
    else:
        lower, upper = flux_bounds
        true_fluxes = lower + (upper - lower) * np.array([0.25, 0.75])
        expected = background + true_fluxes[:, None, None] * template
    cutouts = np.random.default_rng(seed).poisson(expected)
    observed_centers = cutouts[:, 1, 1]
    stacked_cutout = cutouts.sum(axis=0)
    counts = np.arange(5)
    log_prior = poisson_count_log_weights(counts, prior_mean)

    def log_likelihood(occupancy):
        if psf_sigma_pixels is None:
            rates = background + source_flux * occupancy
            return np.sum(positive_rate_poisson_log_kernel(observed_centers, rates), axis=-1)
        rates = background + source_flux * occupancy[..., :, None, None] * template
        return np.sum(positive_rate_poisson_log_kernel(cutouts, rates), axis=(-3, -2, -1))

    def likelihood(base, catalog):
        locations = np.minimum(catalog[:, 0].astype(int), 1)
        if flux_bounds is None:
            return float(log_likelihood(np.bincount(locations, minlength=2)))
        flux_by_target = np.bincount(locations, weights=catalog[:, 1], minlength=2)
        return float(log_likelihood(flux_by_target / source_flux))

    full_log_likelihood = []
    stack_log_likelihood = []
    if flux_bounds is not None:
        nodes, weights = np.polynomial.legendre.leggauss(12)
        flux_nodes = lower + (upper - lower) * (nodes + 1.) / 2.
        log_weights = np.log(weights / 2.)
    for count in counts:
        assignments = np.asarray(list(product(range(2), repeat=count)), dtype=int).reshape(2 ** count, count)
        if flux_bounds is None:
            occupancy = np.array([np.bincount(row, minlength=2) for row in assignments])
            log_values = log_likelihood(occupancy)
            total_flux = source_flux * count
            sample_log_weights = np.array([0.])
        else:
            indices = np.asarray(list(product(range(len(nodes)), repeat=count)), dtype=int).reshape(len(nodes) ** count, count)
            flux_samples = flux_nodes[indices]
            sample_log_weights = np.sum(log_weights[indices], axis=1)
            total_flux = flux_samples.sum(axis=1)
            log_values = []
            for assignment in assignments:
                flux_by_target = np.stack([flux_samples[:, assignment == target].sum(axis=1)
                                           for target in range(2)], axis=1)
                log_values.append(logsumexp(sample_log_weights + log_likelihood(flux_by_target / source_flux)))
        full_log_likelihood.append(logsumexp(log_values) - count * np.log(2))
        if psf_sigma_pixels is None:
            rates = 2 * background + total_flux
            values = positive_rate_poisson_log_kernel(stacked_cutout[1, 1], rates)
        else:
            rates = 2 * background + np.atleast_1d(total_flux)[:, None, None] * template
            values = np.sum(positive_rate_poisson_log_kernel(stacked_cutout, rates), axis=(-2, -1))
        stack_log_likelihood.append(logsumexp(sample_log_weights + values))
    component_bounds = [[0.0, 2.0]] if flux_bounds is None else [[0.0, 2.0], list(flux_bounds)]
    samples = sample_catalog(
        likelihood, [[0.0, 1.0]], component_bounds, maximum_components=4,
        count_prior_mean=prior_mean, number_steps=int(numbswep), burn_steps=int(numbswep) // 5,
        thinning=1, seed=int(seed),
    )
    return {
        'cutouts': cutouts, 'stacked_cutout': stacked_cutout, 'expected': expected,
        'source_counts': counts, 'background': background,
        'source_flux': source_flux if flux_bounds is None else None,
        'true_source_fluxes': true_fluxes, 'flux_bounds': flux_bounds,
        'prior_mean': prior_mean, 'psf_template': template, 'psf_sigma_pixels': psf_sigma_pixels,
        'catalog_reference_method': 'exact' if flux_bounds is None else 'quadrature',
        'stacked_posterior': np.exp(normalize_log_weights(log_prior + stack_log_likelihood)),
        'exact_catalog_posterior': np.exp(normalize_log_weights(log_prior + full_log_likelihood)),
        'catalog_posterior': catalog_count_probabilities(samples['component_counts'], minlength=5),
        'sampler': samples,
    }


def plot_source_centered_stacking(result):
    """Plot the summed cutouts and the count posteriors from the two analyses."""
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 2, figsize=(8.0, 4.2), layout='constrained')
    image = axes[0].imshow(result['stacked_cutout'], origin='lower', cmap='magma',
                           extent=(-1.5, 1.5, -1.5, 1.5))
    axes[0].set(title='Summed target cutouts', xlabel='x offset [pixel]', ylabel='y offset [pixel]')
    axes[0].set_xticks([-1, 0, 1])
    axes[0].set_yticks([-1, 0, 1])
    figure.colorbar(image, ax=axes[0], label='Counts [count]')
    stack_label = 'Stacked center counts' if result['psf_sigma_pixels'] is None else 'Stacked pixels'
    catalog_label = f"Catalog likelihood, {result['catalog_reference_method']}"
    for key, label, marker, color, offset in (
        ('stacked_posterior', stack_label, 's', '#A51417', -0.2),
        ('exact_catalog_posterior', catalog_label, 'x', '#007360', 0.0),
        ('catalog_posterior', 'PCAT catalog samples', 'o', 'black', 0.2),
    ):
        axes[1].plot(result['source_counts'] + offset, result[key], marker=marker, linestyle='none',
                     color=color, markerfacecolor='none' if key == 'catalog_posterior' else color,
                     markersize=7, label=label)
    axes[1].axvline(2, color='0.5', linestyle=':', label='Injected count')
    maximum = max(float(np.max(result[key])) for key in
                  ('stacked_posterior', 'exact_catalog_posterior', 'catalog_posterior'))
    axes[1].set(xlabel='Source count', ylabel='Posterior probability', ylim=(0., min(1., maximum * 1.15)))
    axes[1].set_xticks(result['source_counts'])
    for axis in axes:
        axis.grid(False)
    figure.legend(*axes[1].get_legend_handles_labels(), loc='outside lower center',
                  ncols=2, fancybox=True, framealpha=1.)
    return figure


def source_flux_floor_information() -> dict[str, np.ndarray]:
    """Compute quadrature-based joint count-and-flux information for a one-bin toy model."""
    from scipy.integrate import quad
    from scipy.special import gammaln

    floors = np.linspace(0.1, 5.0, 25)  # [count]
    maximum_flux = 8.0  # [count]
    background = 1.0  # [count]
    observed = 4  # [count]

    def log_likelihood(flux):
        rate = background + flux
        return positive_rate_poisson_log_kernel(observed, rate) - gammaln(observed + 1)

    null_log_likelihood = log_likelihood(0.0)
    null_likelihood = np.exp(null_log_likelihood)
    evidence = []
    information = []
    for floor in floors:
        mean_likelihood = quad(
            lambda flux: np.exp(log_likelihood(flux)), floor, maximum_flux
        )[0] / (maximum_flux - floor)
        mean_likelihood_log = quad(
            lambda flux: np.exp(log_likelihood(flux)) * log_likelihood(flux), floor, maximum_flux
        )[0] / (maximum_flux - floor)
        normalization = 0.5 * (null_likelihood + mean_likelihood)
        expected_log_likelihood = (
            0.5 * (null_likelihood * null_log_likelihood + mean_likelihood_log) / normalization
        )
        evidence.append(normalization)
        information.append(expected_log_likelihood - np.log(normalization))
    return {'floors': floors, 'maximum_flux': maximum_flux, 'background': background,
            'observed': observed, 'evidence': np.asarray(evidence),
            'information_nats': np.asarray(information)}


def run_double_power_law_flux_example(*, seed: int = 173, numbswep: int = 6000,
                                      infer_normalization: bool = False) -> dict[str, object]:
    """Infer slopes and optionally the Poisson rate of a complete synthetic catalog."""
    from scipy.integrate import quad
    from scipy.special import gammaln
    from tdpy.numerics import pdfn_dpow
    from pcat.transdimensional import sample_catalog

    if not isinstance(seed, (int, np.integer)) or isinstance(seed, (bool, np.bool_)) or seed < 0:
        raise ValueError('seed must be a nonnegative integer')
    if not isinstance(numbswep, (int, np.integer)) or isinstance(numbswep, (bool, np.bool_)) or numbswep < 5:
        raise ValueError('numbswep must be an integer of at least five')
    if not isinstance(infer_normalization, (bool, np.bool_)):
        raise ValueError('infer_normalization must be Boolean')
    minimum, break_flux, maximum = 1.0, 10.0, 100.0  # [count]
    true_slopes = np.array([0.5, 2.0])
    lower_fraction = quad(lambda flux: pdfn_dpow(
        flux, minimum, maximum, break_flux, *true_slopes), minimum, break_flux)[0]
    generator = np.random.default_rng(seed)
    source_count = generator.poisson(100.) if infer_normalization else 100
    lower = generator.random(source_count) < lower_fraction
    uniform = generator.random(source_count)
    fluxes = np.empty(source_count)
    for selected, low, high, slope in (
        (lower, minimum, break_flux, true_slopes[0]),
        (~lower, break_flux, maximum, true_slopes[1]),
    ):
        exponent = 1.0 - slope
        fluxes[selected] = low * np.exp(
            np.log1p(uniform[selected] * np.expm1(exponent * np.log(high / low))) / exponent
        )

    def log_likelihood(parameters, catalog):
        result = sum_log_density(pdfn_dpow(fluxes, minimum, maximum, break_flux, *parameters[:2]))
        if infer_normalization:
            rate = parameters[2]
            result += positive_rate_poisson_log_kernel(source_count, rate) - gammaln(source_count + 1)
        return float(result)

    bounds = [[0.0, 2.0], [0.5, 4.0]]
    initial = [1.0, 1.0]
    if infer_normalization:
        bounds.append([50.0, 150.0])
        initial.append(100.0)
    posterior = sample_catalog(
        log_likelihood, bounds, [[0.0, 1.0]],
        maximum_components=0, number_steps=int(numbswep), burn_steps=int(numbswep) // 5,
        thinning=1, seed=int(seed), initial_base=initial,
    )
    return {'fluxes': fluxes, 'samples': posterior['base_samples'],
            'log_posterior': posterior['log_posterior'], 'component_counts': posterior['component_counts'],
            'true_slopes': true_slopes, 'flux_bounds': (minimum, maximum), 'break_flux': break_flux}


def run_legacy_flux_floor_comparison(output_root: Path, *, seed: int = 173, numbswep: int = 1000,
                                     typefileplot: str = 'png') -> dict[str, object]:
    """Fit one seeded synthetic Chandra scene with two legacy flux minima."""
    import os
    import matplotlib.pyplot as plt
    from pcat import main as sampler
    from tdpy.plotting import plot_style, save_figure
    from tdpy.serialization import file_sha256
    from tdpy.verbosity import print

    if (not isinstance(seed, (int, np.integer)) or isinstance(seed, (bool, np.bool_)) or not 0 <= seed < 2**32
            or not isinstance(numbswep, (int, np.integer)) or isinstance(numbswep, (bool, np.bool_))
            or numbswep < 12 or typefileplot not in ('png', 'pdf')):
        raise ValueError('Choose an integer seed in [0, 2**32), at least 12 sweeps, and png or pdf')
    seed, numbswep = int(seed), int(numbswep)
    sources = (Path(__file__), Path(sampler.__file__))
    hashes = {source.name: file_sha256(source) for source in sources}
    run_tag = utc_random_run_tag()
    run = Path(output_root).resolve() / run_tag
    run.mkdir(parents=True, exist_ok=False)
    random_state = np.random.get_state()
    previous_path = os.environ.get('PCAT_PATH')
    os.environ['PCAT_PATH'] = str(run)
    fits = []
    try:
        for label, floor in (('low', 1e-12), ('high', 1e-8)):
            np.random.seed(seed)
            result = sampler.sample(
                pathbase=str(run), strgcnfg=f'legacy_flux_floor_{label}', typeexpr='chan',
                typeelem=['lghtpnts'], typedata='simu', typepixl='cart', boolbindspat=True,
                booldiag=False, typeverb=0, truenumbelempop0=2, fittminmnumbelempop0=1,
                fittmaxmnumbelempop0=3, dicttrue={'typeelemspateval': ['full']},
                dictfitt={'typeelemspateval': ['full']}, fittminmflux=floor, numbsidecart=8,
                numbproc=1, numbswep=numbswep, numbburn=numbswep // 2, numbsamp=numbswep // 2,
                numbswepplot=max(1, numbswep // 4), boolcheckconv=False, boolcondcatl=False,
                boolmakeplot=False, makeanim=False, typeseed=seed, typeseedelem=seed,
            )
            posterior = sampler.readfile(result.pathoutpcnfg + 'gdatfinlpost')
            fits.append((floor, result, posterior))
    finally:
        np.random.set_state(random_state)
        if previous_path is None:
            os.environ.pop('PCAT_PATH', None)
        else:
            os.environ['PCAT_PATH'] = previous_path
    if any(file_sha256(source) != hashes[source.name] for source in sources):
        raise RuntimeError('Source changed during sampling')
    observed = np.asarray(fits[0][2].cntpdata)
    truth = np.asarray(fits[0][2].refr.dictelem[0]['flux'])[0]
    if not np.array_equal(observed, fits[1][2].cntpdata) or not np.array_equal(
        truth, np.asarray(fits[1][2].refr.dictelem[0]['flux'])[0]
    ):
        raise RuntimeError('The two fits did not use the same synthetic scene')
    arrays = {'observed_counts': observed, 'true_fluxes': truth}
    bins = np.geomspace(1e-12, 1e-7, 26)
    summary = {'seed': seed, 'numbswep': numbswep, 'burn_sweeps': numbswep // 2,
               'true_minimum_flux': 1e-11, 'true_fluxes': truth.tolist(), 'fitted_minimum_fluxes': [1e-12, 1e-8],
               'flux_unit': 'cm^-2 s^-1 keV^-1', 'source_sha256': hashes, 'fits': {},
               'scope': 'Synthetic Chandra-style scene, one short chain per floor; convergence not established.'}
    for label, (floor, result, posterior) in zip(('low', 'high'), fits):
        counts = np.asarray(posterior.listpostnumbelem)[:, 0]
        if (not np.isfinite(counts).all() or np.any(counts != np.floor(counts))
                or np.any((counts < 1) | (counts > 3))):
            raise RuntimeError('Posterior source counts must be integers between one and three')
        counts = counts.astype(int)
        fluxes = [np.asarray(catalog[0]['flux']) for catalog in posterior.listpostdictelem]
        if not len(counts) or len(fluxes) != len(counts) or not np.isfinite(posterior.listpostlpostotl).all():
            raise RuntimeError('Posterior samples are incomplete or nonfinite')
        if any(np.any(flux < floor) for flux in fluxes):
            raise RuntimeError('A retained source lies below the fitted minimum')
        concatenated = np.concatenate(fluxes) if any(len(flux) for flux in fluxes) else np.array([])
        arrays[f'{label}_source_counts'] = counts
        arrays[f'{label}_source_fluxes'] = concatenated
        summary['fits'][label] = {'fitted_minimum_flux': floor, 'retained_draws': len(counts),
                                  'count_changes': int(np.count_nonzero(np.diff(counts))),
                                  'count_probabilities': catalog_count_probabilities(counts, minlength=4).tolist(),
                                  'posterior_path': str(Path(result.pathoutpcnfg).relative_to(run) / 'gdatfinlpost')}
    arrays_path = run / 'comparison_arrays.npz'
    print(f'Writing to {arrays_path}...')
    np.savez_compressed(arrays_path, **arrays)
    with plot_style('white'):
        figure, axes = plt.subplots(1, 3, figsize=(10, 4), layout='constrained')
        image = axes[0].imshow(observed.sum(axis=(0, 2)).reshape(8, 8), origin='lower', cmap='magma')
        axes[0].set(xlabel='x [pixel]', ylabel='y [pixel]', title='Synthetic counts')
        figure.colorbar(image, ax=axes[0], label='Counts [count]')
        for index, label in enumerate(('low', 'high')):
            color = ('#007360', '#B54C32')[index]
            axes[1].bar(np.arange(4) + (index - .5) * .35, summary['fits'][label]['count_probabilities'],
                        width=.35, color=color, label=f"Minimum {summary['fits'][label]['fitted_minimum_flux']:.0e}")
            counts, _ = np.histogram(arrays[f'{label}_source_fluxes'], bins=bins)
            axes[2].stairs(counts / summary['fits'][label]['retained_draws'], bins, color=color)
        for index, value in enumerate(truth):
            axes[2].axvline(value, color='black', linestyle=':', label='True sources' if index == 0 else None)
        axes[1].set(xlabel='Source count', ylabel='Retained fraction', xticks=np.arange(4))
        axes[2].set(xlabel=r'Source flux [cm$^{-2}$ s$^{-1}$ keV$^{-1}$]', ylabel='Mean sources per bin', xscale='log')
        for axis in axes:
            axis.grid(False)
        handles, labels = axes[1].get_legend_handles_labels()
        true_handles, true_labels = axes[2].get_legend_handles_labels()
        figure.legend(handles + true_handles, labels + true_labels, loc='outside lower center', ncols=3, fontsize=9)
        figure_path = run / f'comparison.{typefileplot}'
        try:
            from pcat.paths import prefix_visual_filename

            figure_path = prefix_visual_filename(figure_path)
            save_figure(figure, figure_path, typefileplot=typefileplot, typeplotback='white')
        finally:
            plt.close(figure)
    if any(file_sha256(source) != hashes[source.name] for source in sources):
        raise RuntimeError('Source changed during output generation')
    summary['arrays_sha256'] = file_sha256(arrays_path)
    summary['figure_sha256'] = file_sha256(figure_path)
    summary_path = run / 'summary.json'
    print(f'Writing to {summary_path}...')
    summary_path.write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    return {'run_directory': run, 'figure': figure_path, 'summary': summary}


def run_flux_floor_catalog_comparison(
    output_root: Path | None = None, *, seed: int = 173, numbswep: int = 6000,
    sampler_seed: int | None = None, typefileplot: str = "png", example_root: Path = OUTPUT_ROOT,
    null_sources: bool = False,
) -> dict[str, object]:
    """Fit the same synthetic image with two variable-catalog flux floors."""
    import astropy
    import matplotlib.pyplot as plt
    import pcat.image as image_module
    import pcat.transdimensional as sampler_module
    import scipy

    from pcat.demo import configure_example_style, save_example_figure
    from pcat.image import forward_model_image, make_gaussian_scene
    from pcat.transdimensional import sample_catalog
    from tdpy.serialization import file_sha256
    from tdpy.verbosity import print

    if not isinstance(numbswep, (int, np.integer)) or isinstance(numbswep, (bool, np.bool_)) or numbswep < 500:
        raise ValueError("numbswep must be an integer of at least 500")
    if not isinstance(seed, (int, np.integer)) or isinstance(seed, (bool, np.bool_)) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    seed, numbswep = int(seed), int(numbswep)
    if sampler_seed is None:
        sampler_seed = seed
    if (not isinstance(sampler_seed, (int, np.integer)) or isinstance(sampler_seed, (bool, np.bool_))
            or sampler_seed < 0):
        raise ValueError("sampler_seed must be a nonnegative integer")
    sampler_seed = int(sampler_seed)
    if typefileplot not in {"png", "pdf"}:
        raise ValueError("typefileplot must be 'png' or 'pdf'")
    if not isinstance(null_sources, (bool, np.bool_)):
        raise ValueError("null_sources must be boolean")
    source_files = {
        "example": Path(__file__), "sampler": Path(sampler_module.__file__),
        "image_model": Path(image_module.__file__),
    }

    def source_hashes():
        hashes = {}
        for name, path in source_files.items():
            hashes[name] = file_sha256(path)
        return hashes

    initial_hashes = source_hashes()
    image_shape = (9, 9)
    true_sources = (np.empty((0, 3)) if null_sources
                    else np.array([[2.5, 2.5, 20.], [6., 6., 70.]]))
    intrinsic_sigma = 0.3  # [pixel]
    psf_sigma = 0.7  # [pixel]
    background = 1.0  # [count pixel^-1]
    true_image = (np.zeros(image_shape) if null_sources
                  else make_gaussian_scene(image_shape, true_sources, intrinsic_sigma))
    true_counts = forward_model_image(true_image, psf_sigma, background)["observed_image"]
    observed = np.random.default_rng(seed).poisson(true_counts)

    def log_likelihood(base, catalog):
        source_image = (make_gaussian_scene(image_shape, catalog, intrinsic_sigma)
                        if len(catalog) else np.zeros(image_shape))
        model = forward_model_image(source_image, psf_sigma, base[0])["observed_image"]
        return float(np.sum(positive_rate_poisson_log_kernel(observed, model)))

    floors = (5., 40.)  # [count]
    posteriors = {}
    for index, floor in enumerate(floors):
        posteriors[str(floor)] = sample_catalog(
            log_likelihood, [[0.1, 3.]], [[0., 8.], [0., 8.], [floor, 100.]],
            maximum_components=3, count_prior_mean=2., number_steps=numbswep,
            burn_steps=numbswep // 5, thinning=1, seed=sampler_seed + index, initial_base=[background],
        )
    if source_hashes() != initial_hashes:
        raise RuntimeError("Comparison source changed during sampling; refusing to publish outputs")

    output_root = (Path(output_root) if output_root is not None
                   else Path(example_root) / "data" / ("null_source_catalog" if null_sources else "flux_floor_catalog"))
    run_tag = utc_random_run_tag()
    run_directory = output_root / run_tag
    run_directory.mkdir(parents=True, exist_ok=False)
    arrays = {"observed_counts": observed, "true_sources": true_sources, "true_counts": true_counts}
    summary = {
        "seed": seed, "sampler_seed": sampler_seed, "numbswep": numbswep,
        "true_minimum_flux": None if null_sources else 20.,
        "fitted_minimum_fluxes": list(floors), "maximum_flux": 100.,
        "true_sources": true_sources.tolist(), "background_counts_per_pixel": background,
        "intrinsic_sigma_pixels": intrinsic_sigma, "psf_sigma_pixels": psf_sigma,
        "background_prior_counts_per_pixel": [0.1, 3.], "position_prior_pixels": [0., 8.],
        "maximum_components": 3, "count_prior_mean": 2., "burn_steps": numbswep // 5,
        "thinning": 1,
        "source_sha256": initial_hashes,
        "versions": {"numpy": np.__version__, "scipy": scipy.__version__, "astropy": astropy.__version__},
        "interpretation": ("Synthetic background-only image; " if null_sources else "Synthetic two-source image; ")
        + "source count, position, flux, and background are sampled. Short chains do not establish convergence. "
        + "An unchanged retained count does not demonstrate exploration.",
        "fits": {},
    }
    for floor, posterior in posteriors.items():
        padded = np.full((len(posterior['catalog_samples']), 3, 3), np.nan)
        for sample_index, catalog in enumerate(posterior['catalog_samples']):
            padded[sample_index, :len(catalog)] = catalog
        tag = str(int(float(floor)))
        arrays[f"catalogs_fmin_{tag}"] = padded
        arrays[f"counts_fmin_{tag}"] = posterior['component_counts']
        arrays[f"background_fmin_{tag}"] = posterior['base_samples'][:, 0]
        arrays[f"count_trace_fmin_{tag}"] = posterior['count_trace']
        arrays[f"log_posterior_fmin_{tag}"] = posterior['log_posterior']
        summary['fits'][floor] = {
            'retained_draws': len(posterior['catalog_samples']),
            'retained_count_changes': int(np.count_nonzero(np.diff(posterior['component_counts']))),
            'background_quantiles': quantile_triplet(posterior['base_samples'][:, 0]).tolist(),
            'count_probabilities': catalog_count_probabilities(
                posterior['component_counts'], minlength=4
            ).tolist(),
            'proposal_counts': {name: int(count) for name, count in posterior['proposal_counts'].items()},
            'acceptance_counts': {name: int(count) for name, count in posterior['acceptance_counts'].items()},
        }
    data_path = run_directory / "samples.npz"
    print(f"Writing to {data_path}...")
    np.savez_compressed(data_path, **arrays)
    summary_path = run_directory / "summary.json"
    print(f"Writing to {summary_path}...")
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    configure_example_style("white")
    figure, axes = plt.subplots(1, 3, figsize=(10, 3.8), constrained_layout=True)
    image = axes[0].imshow(observed, origin="lower", cmap="magma")
    axes[0].set(xlabel="x [pixel]", ylabel="y [pixel]",
                title="Background-only counts" if null_sources else "Synthetic counts")
    figure.colorbar(image, ax=axes[0], label="Counts [count]")
    background_bins = np.histogram_bin_edges(
        np.concatenate([posterior['base_samples'][:, 0] for posterior in posteriors.values()]), bins=30,
    )
    for index, (floor, posterior) in enumerate(posteriors.items()):
        color = ("#007360", "#B54C32")[index]
        axes[1].bar(np.arange(4) + (index - 0.5) * 0.35, summary['fits'][floor]['count_probabilities'],
                    width=0.35, color=color, label=f"Flux floor {float(floor):g} counts")
        axes[2].hist(posterior['base_samples'][:, 0], bins=background_bins, density=True, histtype="step",
                     color=color, linewidth=1.5)
    axes[1].set(xlabel="Source count", ylabel="Retained fraction", xticks=np.arange(4))
    axes[1].set_title("Retained count changes\n5 counts %d, 40 counts %d" % (
        summary['fits']['5.0']['retained_count_changes'], summary['fits']['40.0']['retained_count_changes']))
    axes[2].axvline(background, color="black", linestyle="--", label="Injected background")
    axes[2].set(xlabel="Background [count pixel$^{-1}$]", ylabel="Posterior density")
    for axis in axes:
        axis.grid(False)
    handles, labels = axes[1].get_legend_handles_labels()
    background_handles, background_labels = axes[2].get_legend_handles_labels()
    figure.legend(handles + background_handles, labels + background_labels, loc="outside lower center",
                  ncols=3, fancybox=True, framealpha=1.)
    figure_stem = "null_source_catalog" if null_sources else "flux_floor_catalog"
    figure_path = save_example_figure(figure, Path(example_root), f"{figure_stem}_{run_tag}", typefileplot)
    return {"run_directory": run_directory, "figure_path": figure_path, "summary": summary, "posteriors": posteriors}


def main(argv=None) -> None:
    from pcat.demo import run_pipeline_demo

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-root', type=Path)
    parser.add_argument('--seed', type=int)
    parser.add_argument('--faint-source-background', action='store_true')
    parser.add_argument('--single-star-15x15', action='store_true')
    parser.add_argument('--legacy-flux-floor', action='store_true')
    parser.add_argument('--float-psf', action='store_true')
    parser.add_argument('--numbswep', type=int, default=6000)
    parser.add_argument('--typefileplot', choices=('png', 'pdf'), default='png')
    arguments = parser.parse_args(argv)
    if arguments.legacy_flux_floor:
        if arguments.single_star_15x15 or arguments.faint_source_background or arguments.float_psf:
            parser.error('--legacy-flux-floor cannot be combined with the other example modes')
        output_root = arguments.output_root or OUTPUT_ROOT / 'data' / 'legacy_flux_floor'
        run_legacy_flux_floor_comparison(
            output_root, seed=173 if arguments.seed is None else arguments.seed,
            numbswep=arguments.numbswep, typefileplot=arguments.typefileplot,
        )
        return
    if arguments.float_psf and not arguments.single_star_15x15:
        parser.error('--float-psf requires --single-star-15x15')
    if arguments.single_star_15x15:
        output_root = arguments.output_root or OUTPUT_ROOT / 'data' / 'single_star_15x15'
        run_single_star_15x15(
            output_root=output_root,
            seed=173 if arguments.seed is None else arguments.seed,
            numbswep=arguments.numbswep,
            typefileplot=arguments.typefileplot,
            float_psf=arguments.float_psf,
        )
        return
    if arguments.faint_source_background:
        output_root = arguments.output_root or OUTPUT_ROOT / 'data' / 'faint_source_background'
        run_background_cut_comparison(
            output_root=output_root,
            seed=173 if arguments.seed is None else arguments.seed,
            numbswep=arguments.numbswep,
            typefileplot=arguments.typefileplot,
        )
        return
    cfg = {
        "typeexpr": "chan",
        "typeelem": ["lghtpnts"],
        "truenumbelempop0": 2,
        "fittminmnumbelempop0": 1,
        "fittmaxmnumbelempop0": 3,
        "dicttrue": {"typeelemspateval": ["full"]},
        "dictfitt": {"typeelemspateval": ["full"]},
        "probspmr": 0.4,
        "numbswep": 250,
        "numbsamp": 50,
        "numbswepplot": 25,
        "numbsidecart": 8,
        "strgcnfg": RUN_NAME,
    }
    if arguments.seed is not None:
        cfg['typeseed'] = arguments.seed
    run_pipeline_demo(arguments.output_root or OUTPUT_ROOT, **cfg)


if __name__ == "__main__":
    main()
