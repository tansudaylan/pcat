"""Compare known-position source detection as independent exposures accumulate."""

from time import perf_counter

import numpy as np

from pcat.diagnostics import gelman_rubin
from pcat.transdimensional import sample_catalog
from point_source_detection import (
    BACKGROUND_BOUNDS, MAXIMUM_FLUX, MAXIMUM_SOURCES, SOURCE_PIXELS,
    catalog_image_log_likelihood, point_source_templates, simulate_image, source_image,
)


def exposure_log_likelihood(exposures, background, catalog, templates):
    """Score the mean image, up to a parameter-independent constant."""
    return len(exposures) * catalog_image_log_likelihood(
        np.mean(exposures, axis=0), background, catalog, templates,
    )


def posterior_mean_image(chains, templates, image_shape):
    """Average the model image over every retained draw in both chains."""
    models = [base[0] + source_image(catalog, templates)
              for chain in chains
              for base, catalog in zip(chain['base_samples'], chain['catalog_samples'])]
    return np.mean(models, axis=0).reshape(image_shape)


def run_exposure_comparison(exposure_counts=(1, 4, 16), *, number_steps=4000, seed=19):
    """Fit four paired synthetic scenes with two chains at each exposure count."""
    exposure_counts = tuple(exposure_counts)
    if (not exposure_counts or any(isinstance(count, (bool, np.bool_))
                                   or not isinstance(count, (int, np.integer)) or count < 1
                                   for count in exposure_counts)):
        raise ValueError('Exposure counts must be positive integers')
    templates = point_source_templates()
    truth_catalogs = ([], [[0.25, 100.]], [[0.75, 100.]], [[0.25, 100.], [0.75, 100.]])
    scenes = [np.stack([simulate_image(seed + 1000 * scene + exposure, catalog)[0]
                        for exposure in range(max(exposure_counts))])
              for scene, catalog in enumerate(truth_catalogs)]
    truth = np.array([[0, 0], [1, 0], [0, 1], [1, 1]], dtype=int)
    results = []
    for count in exposure_counts:
        probabilities = []
        count_rhats = []
        sampled_chains = []
        start = perf_counter()
        for scene, exposures in enumerate(scenes):
            selected = exposures[:count]

            def log_likelihood(base, catalog):
                return exposure_log_likelihood(selected, base[0], catalog, templates)

            chains = [sample_catalog(
                log_likelihood, [BACKGROUND_BOUNDS], [[0., 1.], [0., MAXIMUM_FLUX]],
                maximum_components=MAXIMUM_SOURCES, count_prior_mean=1., number_steps=number_steps,
                burn_steps=number_steps // 2, thinning=5, seed=seed + 100 * scene + chain,
            ) for chain in range(2)]
            sampled_chains.append(chains)
            count_rhats.append(gelman_rubin(np.column_stack([chain['component_counts'] for chain in chains])))
            occupied = []
            for chain in chains:
                for catalog in chain['catalog_samples']:
                    indices = np.minimum((catalog[:, 0] * len(SOURCE_PIXELS)).astype(int), len(SOURCE_PIXELS) - 1)
                    occupied.append([index in indices for index in range(len(SOURCE_PIXELS))])
            probabilities.append(np.mean(occupied, axis=0))
        elapsed = perf_counter() - start
        true_residuals = []
        posterior_residuals = []
        for scene, chains in enumerate(sampled_chains):
            observed = np.mean(scenes[scene][:count], axis=0)
            expected = (100. + source_image(truth_catalogs[scene], templates)).reshape(observed.shape)
            true_residuals.append(observed - expected)
            posterior_residuals.append(observed - posterior_mean_image(chains, templates, observed.shape))
        probabilities = np.asarray(probabilities)
        recovered = probabilities > 0.5
        true_positive = np.count_nonzero(recovered & truth.astype(bool))
        detected_count = np.count_nonzero(recovered)
        results.append({
            'exposures': int(count), 'precision': true_positive / detected_count if detected_count else np.nan,
            'recall': true_positive / np.count_nonzero(truth), 'count_rhat': np.asarray(count_rhats),
            'elapsed_seconds': elapsed, 'probabilities': probabilities, 'truth': truth.copy(),
            'true_residuals': np.asarray(true_residuals),
            'posterior_residuals': np.asarray(posterior_residuals),
        })
    return results