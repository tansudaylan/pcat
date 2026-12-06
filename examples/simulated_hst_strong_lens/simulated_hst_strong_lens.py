#!/usr/bin/env python
"""Run a genuine HST lensing image example so the pipeline writes its own figures."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

RUN_NAME = "simulated_hst_strong_lens"
OUTPUT_ROOT = Path(__file__).resolve().parent


def source_plane_birth_proposal(config, lens_radius, source_sigma, observed, *, grid_size=9):
    """Return data-guided source draws and their normalized selection density."""
    import numpy as np
    from pcat.roman_lens import render_source_plane_catalog
    from tdpy.numerics import arithmetic_midpoint, has_masked_or_complex_values

    if not isinstance(grid_size, int) or isinstance(grid_size, bool) or grid_size < 1:
        raise ValueError('grid_size must be a positive integer')
    if has_masked_or_complex_values(observed):
        raise ValueError('observed must contain unmasked real values')
    observed = np.asarray(observed, dtype=float).copy()
    if observed.shape != (config.number_side, config.number_side) or not np.isfinite(observed).all() or np.any(observed < 0):
        raise ValueError('observed must be a finite nonnegative image matching the configuration')
    edges = np.linspace(-0.25, 0.25, grid_size + 1)
    cell_width = edges[1] - edges[0]  # [arcsec]
    centers = arithmetic_midpoint(edges[:-1], edges[1:], divide=True)
    templates = np.array([
        render_source_plane_catalog(config, lens_radius, [[source_x, source_y, 1.0]], source_sigma)
        for source_y in centers for source_x in centers
    ])

    def weights(base, catalog):
        model = render_source_plane_catalog(config, lens_radius, catalog, source_sigma) + base[0]
        candidate = 30.0 * templates
        scores = np.sum(observed * np.log1p(candidate / model) - candidate, axis=(1, 2))
        probabilities = np.exp((scores - scores.max()) / 4.0)
        probabilities /= probabilities.sum()
        return 0.9 * probabilities + 0.1 / probabilities.size

    def draw(base, catalog, generator):
        index = generator.choice(grid_size**2, p=weights(base, catalog))
        row, column = divmod(index, grid_size)
        return np.array([edges[column] + generator.random() * cell_width,
                         edges[row] + generator.random() * cell_width,
                         generator.uniform(10.0, 100.0)])

    def log_density(base, catalog, component):
        source_x, source_y, flux = component
        if not (-0.25 <= source_x <= 0.25 and -0.25 <= source_y <= 0.25 and 10.0 <= flux <= 100.0):
            return -np.inf
        column = min(int((source_x + 0.25) / cell_width), grid_size - 1)
        row = min(int((source_y + 0.25) / cell_width), grid_size - 1)
        return float(np.log(weights(base, catalog)[row * grid_size + column])
                     - np.log(cell_width**2 * 90.0))

    return draw, log_density


def run_source_plane_catalog(*, seed: int = 31, sampler_seed: int | None = None,
                             number_steps: int = 6000, guided_births: bool = False) -> dict:
    """Fit a variable number of synthetic source-plane clumps behind a fixed lens."""
    import numpy as np
    from pcat.roman_lens import RomanLensConfig, render_source_plane_catalog
    from pcat.transdimensional import sample_catalog
    from tdpy.statistics import positive_rate_poisson_log_kernel

    config = RomanLensConfig(number_side=18, pixel_scale=0.1, psf_fwhm=0.15, subpixel_sampling=2)
    lens_radius = 0.6  # [arcsec]
    source_sigma = 0.08  # [arcsec]
    background = 2.0  # [electron pixel^-1]
    true_sources = np.array([[0.10, -0.06, 45.0], [-0.12, 0.10, 70.0]])
    true_model = render_source_plane_catalog(config, lens_radius, true_sources, source_sigma) + background
    observed = np.random.default_rng(seed).poisson(true_model)
    if sampler_seed is None:
        sampler_seed = seed
    if not isinstance(guided_births, (bool, np.bool_)):
        raise ValueError('guided_births must be boolean')
    draw_component, log_component_density = (source_plane_birth_proposal(
        config, lens_radius, source_sigma, observed) if guided_births else (None, None))

    def log_likelihood(base, sources):
        model = render_source_plane_catalog(config, lens_radius, sources, source_sigma) + base[0]
        return float(np.sum(positive_rate_poisson_log_kernel(observed, model)))

    posterior = sample_catalog(
        log_likelihood, [[0.5, 4.0]], [[-0.25, 0.25], [-0.25, 0.25], [10.0, 100.0]],
        maximum_components=3, count_prior_mean=2.0, number_steps=number_steps,
        burn_steps=number_steps // 5, thinning=1, seed=sampler_seed, initial_base=[background],
        draw_component=draw_component, log_component_density=log_component_density,
    )
    return {'config': config, 'lens_radius': lens_radius, 'source_sigma': source_sigma,
            'true_sources': true_sources, 'true_model': true_model,
            'observed_counts': observed, 'posterior': posterior}


def joint_catalog_components(catalog):
    """Convert tagged unit-strength rows into source and subhalo parameters."""
    import numpy as np
    from tdpy.numerics import has_masked_or_complex_values

    if has_masked_or_complex_values(catalog):
        raise ValueError('Joint catalog must contain unmasked real values')
    catalog = np.asarray(catalog, dtype=float)
    if (catalog.ndim != 2 or catalog.shape[1] != 4 or not np.isfinite(catalog).all()
            or np.any((catalog[:, 0] < 0) | (catalog[:, 0] >= 2))
            or np.any((catalog[:, 3] < 0) | (catalog[:, 3] > 1))):
        raise ValueError('Joint catalog needs finite tag, position and unit-strength rows')
    source_rows = catalog[catalog[:, 0] < 1]
    halo_rows = catalog[catalog[:, 0] >= 1]
    sources = np.column_stack((source_rows[:, 1:3], 10.0 + 90.0 * source_rows[:, 3]))
    subhalos = np.column_stack((halo_rows[:, 1:3], 0.005 + 0.145 * halo_rows[:, 3]))
    return sources, subhalos


def run_joint_source_subhalo(*, seed: int = 31, sampler_seed: int | None = None,
                             number_steps: int = 6000) -> dict:
    """Fit synthetic source clumps and cored subhalos as a tagged catalog."""
    import numpy as np
    from pcat.roman_lens import RomanLensConfig, render_source_plane_catalog
    from pcat.transdimensional import sample_catalog
    from tdpy.statistics import positive_rate_poisson_log_kernel

    config = RomanLensConfig(number_side=18, pixel_scale=0.1, psf_fwhm=0.15, subpixel_sampling=2)
    lens_radius = 0.6  # [arcsec]
    source_sigma = 0.08  # [arcsec]
    background = 2.0  # [electron pixel^-1]
    true_sources = np.array([[0.10, -0.06, 45.0], [-0.12, 0.10, 70.0]])  # [arcsec, arcsec, electron]
    true_subhalos = np.array([[0.30, -0.10, 0.08]])  # [arcsec]
    true_model = render_source_plane_catalog(
        config, lens_radius, true_sources, source_sigma, subhalo_components=true_subhalos,
    ) + background
    observed = np.random.default_rng(seed).poisson(true_model)

    def log_likelihood(base, catalog):
        sources, subhalos = joint_catalog_components(catalog)
        model = render_source_plane_catalog(
            config, lens_radius, sources, source_sigma, subhalo_components=subhalos,
        ) + base[0]
        return float(np.sum(positive_rate_poisson_log_kernel(observed, model)))

    posterior = sample_catalog(
        log_likelihood, [[0.5, 4.0]], [[0.0, 2.0], [-0.4, 0.4], [-0.4, 0.4], [0.0, 1.0]],
        maximum_components=4, count_prior_mean=2.0, number_steps=number_steps,
        burn_steps=number_steps // 5, thinning=1, seed=seed if sampler_seed is None else sampler_seed,
        initial_base=[background],
    )
    return {'config': config, 'lens_radius': lens_radius, 'source_sigma': source_sigma,
            'background': background, 'true_sources': true_sources, 'true_subhalos': true_subhalos,
            'true_model': true_model, 'observed_counts': observed, 'posterior': posterior}


def run_joint_source_subhalo_chains(*, seed: int = 31, sampler_seeds=(31, 32, 33, 34),
                                    number_steps: int = 120000) -> dict:
    """Compare independent joint-catalog chains on one synthetic image."""
    import numpy as np
    from pcat.diagnostics import gelman_rubin

    seeds = tuple(sampler_seeds)
    if (len(seeds) < 2 or any(isinstance(value, (bool, np.bool_))
                             or not isinstance(value, (int, np.integer)) or value < 0 for value in seeds)
            or len(set(seeds)) != len(seeds)):
        raise ValueError('sampler_seeds must contain at least two distinct nonnegative integers')
    chains = [run_joint_source_subhalo(seed=seed, sampler_seed=int(value), number_steps=number_steps)
              for value in seeds]
    if any(not np.array_equal(chains[0]['observed_counts'], chain['observed_counts']) for chain in chains[1:]):
        raise RuntimeError('Synthetic observations differ across chains')
    catalogs = [chain['posterior']['catalog_samples'] for chain in chains]
    summaries = {
        'source_counts': np.column_stack([[np.count_nonzero(catalog[:, 0] < 1) for catalog in chain]
                                          for chain in catalogs]),
        'subhalo_counts': np.column_stack([[np.count_nonzero(catalog[:, 0] >= 1) for catalog in chain]
                                           for chain in catalogs]),
        'source_flux': np.column_stack([[np.sum(10.0 + 90.0 * catalog[catalog[:, 0] < 1, 3])
                                         for catalog in chain] for chain in catalogs]),
        'subhalo_strength': np.column_stack([[np.sum(0.005 + 0.145 * catalog[catalog[:, 0] >= 1, 3])
                                              for catalog in chain] for chain in catalogs]),
        'background': np.column_stack([chain['posterior']['base_samples'][:, 0] for chain in chains]),
    }
    return {'chains': chains, 'sampler_seeds': seeds, **summaries,
            'rhat': {name: gelman_rubin(values) for name, values in summaries.items()}}


def run_source_plane_chains(*, seed: int = 31, sampler_seeds=(31, 32, 33, 34),
                            number_steps: int = 30000, guided_births: bool = True) -> dict:
    """Compare independent catalog chains on the same simulated image."""
    import numpy as np
    from pcat.diagnostics import gelman_rubin

    seeds = tuple(sampler_seeds)
    if (len(seeds) < 2 or any(isinstance(value, (bool, np.bool_))
                             or not isinstance(value, (int, np.integer)) or value < 0 for value in seeds)
            or len(set(seeds)) != len(seeds)):
        raise ValueError('sampler_seeds must contain at least two distinct nonnegative integers')
    chains = [run_source_plane_catalog(seed=seed, sampler_seed=int(value), number_steps=number_steps,
                                       guided_births=guided_births) for value in seeds]
    if any(not np.array_equal(chains[0]['observed_counts'], chain['observed_counts']) for chain in chains[1:]):
        raise RuntimeError('Synthetic observations differ across chains')
    counts = np.column_stack([chain['posterior']['component_counts'] for chain in chains])
    return {'chains': chains, 'sampler_seeds': seeds,
            'count_changes': np.count_nonzero(np.diff(counts, axis=0), axis=0),
            'count_rhat': gelman_rubin(counts)}


def main() -> None:
    from pcat.demo import run_pipeline_demo

    cfg = {
        "typeexpr": "HST_WFC3_IR",
        "typeelem": ["lens"],
        "numbsidecart": 80,
        "numbpixl": 80**2,
        "numbpixlcart": 80**2,
        "strgcnfg": RUN_NAME,
        "inittype": "refr",
        "truenumbelempop0": 3,
        "numbelempop0": 2,
        "fittminmnumbelem": 1,
        "fittminmnumbelempop0": 1,
        "fittmaxmnumbelempop0": 3,
        "numbswep": 100,
        "numbsamp": 20,
        "numbswepplot": 10,
        "probtran": 0.7,
        "probspmr": 0.4,
        "fittminmdefs": 0.005 / (3600.0 * 180.0 / 3.141592653589793),
        "minmdefs": 0.005 / (3600.0 * 180.0 / 3.141592653589793),
    }
    run_pipeline_demo(OUTPUT_ROOT, **cfg)


if __name__ == "__main__":
    main()
