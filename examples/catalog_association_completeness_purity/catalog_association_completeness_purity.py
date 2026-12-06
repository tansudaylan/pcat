#!/usr/bin/env python3
"""Measure catalog-association completeness and purity versus match radius."""

from __future__ import annotations

from tdpy.verbosity import print

import argparse
import json
from tdpy.cli import add_plot_arguments
from tdpy.numerics import find_nearest_index, has_masked_or_complex_values
from tdpy.paths import utc_random_run_tag
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from pcat.associate import associate_catalogs, associate_reference_catalogs
from pcat.paths import prefix_visual_filename


def simulate_catalogs(
    number_sources: int = 80,
    seed: int = 814,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return seeded reference and measured catalogs with contaminants."""
    catalogs, _ = _simulate_catalogs_with_identity(number_sources, seed)
    return catalogs


def _simulate_catalogs_with_identity(number_sources, seed):
    random = np.random.default_rng(seed)
    coordinates_source = random.uniform(-2.0, 2.0, size=(number_sources, 2))  # [arcsec]
    magnitude_source = random.uniform(19.0, 24.0, size=number_sources)  # [mag]

    recovered = random.random(number_sources) < 0.8
    coordinates_recovered = coordinates_source[recovered] + random.normal(
        0.0, 0.08, size=(recovered.sum(), 2)
    )  # [arcsec]
    magnitude_recovered = magnitude_source[recovered] + random.normal(
        0.0, 0.12, size=recovered.sum()
    )  # [mag]

    number_contaminants = 24
    coordinates_contaminants = random.uniform(
        -2.0, 2.0, size=(number_contaminants, 2)
    )  # [arcsec]
    magnitude_contaminants = random.uniform(19.0, 24.0, size=number_contaminants)  # [mag]
    coordinates_target = np.vstack((coordinates_recovered, coordinates_contaminants))
    magnitude_target = np.concatenate((magnitude_recovered, magnitude_contaminants))
    target_is_genuine = np.concatenate(
        (np.ones(recovered.sum(), dtype=bool), np.zeros(number_contaminants, dtype=bool))
    )
    catalogs = (
        coordinates_source,
        magnitude_source,
        coordinates_target,
        magnitude_target,
        target_is_genuine,
    )
    source_indices = np.concatenate((np.flatnonzero(recovered), np.full(number_contaminants, -1, dtype=int)))
    return catalogs, source_indices


def association_rates(
    coordinates_source: np.ndarray,
    magnitude_source: np.ndarray,
    coordinates_target: np.ndarray,
    magnitude_target: np.ndarray,
    target_is_genuine: np.ndarray,
    radii: np.ndarray,
    magnitude_difference_maximum: float = 0.5,  # [mag]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return completeness, purity, and FDR; empty denominators yield NaN.

    Radii must be finite and nonnegative. Truth flags must be Boolean or 0/1.
    """
    from pergamon import estimate_detection_performance

    if has_masked_or_complex_values(radii):
        raise ValueError("radii must be an unmasked, finite, nonnegative vector")
    radii = np.asarray(radii)
    if (radii.ndim != 1 or radii.size == 0 or radii.dtype.kind not in "iuf"
            or not np.isfinite(radii).all() or np.any(radii < 0)):
        raise ValueError("radii must be an unmasked, finite, nonnegative vector")
    if has_masked_or_complex_values(target_is_genuine):
        raise ValueError("target_is_genuine must contain an unmasked Boolean flag per target")
    target_is_genuine = np.asarray(target_is_genuine)
    if (target_is_genuine.shape != (coordinates_target.shape[0],)
            or target_is_genuine.dtype.kind not in "buif"
            or not np.isin(target_is_genuine, [0, 1]).all()):
        raise ValueError("target_is_genuine must contain an unmasked Boolean flag per target")
    target_is_genuine = target_is_genuine.astype(bool)

    completeness = np.empty(radii.size)
    false_discovery_rate = np.empty(radii.size)
    number_false_targets = np.count_nonzero(~target_is_genuine)
    source_truth = np.concatenate((
        np.ones(coordinates_source.shape[0], dtype=int),
        np.zeros(number_false_targets, dtype=int),
    ))
    for index, radius in enumerate(radii):
        _, genuine_source = associate_catalogs(
            coordinates_source,
            magnitude_source,
            coordinates_target,
            magnitude_target,
            radius,
            magnitude_difference_maximum,
            confidence_target=target_is_genuine,
        )
        matched_target = associate_catalogs(
            coordinates_target,
            magnitude_target,
            coordinates_source,
            magnitude_source,
            radius,
            magnitude_difference_maximum,
        )
        source_recovered = np.concatenate((
            (genuine_source > 0.5).astype(int),
            matched_target[~target_is_genuine].astype(int),
        ))
        if not coordinates_source.shape[0]:
            completeness[index] = np.nan
        elif not source_recovered.any():
            completeness[index] = 0.0
        elif number_false_targets:
            source_metrics = estimate_detection_performance(source_truth, source_recovered)
            completeness[index] = source_metrics["completeness"]
        else:
            completeness[index] = float(np.mean(genuine_source > 0.5))
        if not matched_target.any():
            false_discovery_rate[index] = np.nan
        elif target_is_genuine.any() and (~target_is_genuine).any():
            target_metrics = estimate_detection_performance(
                target_is_genuine.astype(int), matched_target.astype(int)
            )
            false_discovery_rate[index] = target_metrics["false_discovery_rate"]
        else:
            false_discovery_rate[index] = float(np.mean(~target_is_genuine[matched_target]))
    purity = 1.0 - false_discovery_rate
    return completeness, purity, false_discovery_rate


def _validated_source_indices(target_source_indices, magnitude_source, magnitude_target):
    if has_masked_or_complex_values(target_source_indices):
        raise ValueError('target_source_indices must contain unmasked integer source indices')
    indices = np.asarray(target_source_indices)
    number_sources = len(magnitude_source)
    if (indices.shape != (len(magnitude_target),) or indices.dtype.kind not in 'iu'
            or np.any(indices < -1) or np.any(indices >= number_sources)):
        raise ValueError('target_source_indices must contain valid source indices or -1')
    return indices, number_sources


def identity_association_rates(
    coordinates_source, magnitude_source, coordinates_target, magnitude_target,
    target_source_indices, radii, magnitude_difference_maximum=0.5,
):
    """Measure correct one-to-one links; -1 identifies a contaminant target."""
    from pergamon import estimate_detection_performance

    indices, number_sources = _validated_source_indices(target_source_indices, magnitude_source, magnitude_target)
    if has_masked_or_complex_values(radii):
        raise ValueError('radii must be an unmasked, finite, positive vector')
    radii = np.asarray(radii)
    if (radii.ndim != 1 or not radii.size or radii.dtype.kind not in 'iuf'
            or not np.isfinite(radii).all() or np.any(radii <= 0)):
        raise ValueError('radii must be an unmasked, finite, positive vector')

    completeness = np.empty(radii.size)
    false_discovery_rate = np.empty(radii.size)
    for index, radius in enumerate(radii):
        matched = associate_reference_catalogs(
            coordinates_target, magnitude_target, [(coordinates_source, magnitude_source)],
            radius, magnitude_difference_maximum,
        )[0]
        model_indices, reference_indices = matched['model_indices'], matched['reference_indices']
        correct = indices[model_indices] == reference_indices
        correct_source = np.zeros(number_sources, dtype=int)
        correct_source[reference_indices[correct]] = 1
        incorrect_count = np.count_nonzero(~correct)
        if not number_sources:
            completeness[index] = np.nan
        elif incorrect_count:
            truth = np.concatenate((np.ones(number_sources, dtype=int), np.zeros(incorrect_count, dtype=int)))
            recovered = np.concatenate((correct_source, np.ones(incorrect_count, dtype=int)))
            metrics = estimate_detection_performance(truth, recovered)
            completeness[index] = metrics['completeness']
        else:
            completeness[index] = np.mean(correct_source)
        if not len(model_indices):
            false_discovery_rate[index] = np.nan
        elif incorrect_count and number_sources:
            false_discovery_rate[index] = metrics['false_discovery_rate']
        else:
            false_discovery_rate[index] = 0.
    return completeness, 1. - false_discovery_rate, false_discovery_rate


def detection_precision_recall(
    coordinates_source, magnitude_source, coordinates_target, magnitude_target,
    target_source_indices, radius, magnitude_difference_maximum=0.5,
):
    """Score correctly identified sources against all detections and all true sources."""
    indices, number_sources = _validated_source_indices(target_source_indices, magnitude_source, magnitude_target)
    match = associate_reference_catalogs(
        coordinates_target, magnitude_target, [(coordinates_source, magnitude_source)],
        radius, magnitude_difference_maximum,
    )[0]
    correct = np.count_nonzero(indices[match['model_indices']] == match['reference_indices'])
    precision = correct / len(magnitude_target) if len(magnitude_target) else np.nan
    recall = correct / number_sources if number_sources else np.nan
    return precision, recall


def run_density_comparison(output_path, source_counts=(20, 40, 80, 160), *, replicates=8, seed=814):
    """Plot identity-aware recovery in simulated catalogs, without running PCAT."""
    output_path = Path(output_path)
    if output_path.suffix not in ('.png', '.pdf'):
        raise ValueError("Output format must be 'png' or 'pdf'.")
    figure_path = prefix_visual_filename(output_path)
    arrays_path = output_path.with_suffix('.npz')
    metadata_path = output_path.with_suffix('.json')
    for path in (output_path, figure_path, arrays_path, metadata_path):
        if path.exists() or path.is_symlink():
            raise FileExistsError(f'Refusing to overwrite {path}')
    if has_masked_or_complex_values(source_counts):
        raise ValueError('source_counts must be a nonempty vector of positive integers')
    counts = np.asarray(source_counts)
    if (counts.ndim != 1 or counts.size == 0 or counts.dtype.kind not in 'iu'
            or np.any(counts <= 0)):
        raise ValueError('source_counts must be a nonempty vector of positive integers')
    if isinstance(replicates, (bool, np.bool_)) or not isinstance(replicates, (int, np.integer)) or replicates < 1:
        raise ValueError('replicates must be a positive integer')
    seed_sequence = np.random.SeedSequence(seed)
    seeds = seed_sequence.spawn(counts.size * replicates)
    precision = np.empty((counts.size, replicates))
    recall = np.empty_like(precision)
    for index, count in enumerate(counts):
        for replicate in range(replicates):
            catalogs, identities = _simulate_catalogs_with_identity(
                int(count), seeds[index * replicates + replicate],
            )
            precision[index, replicate], recall[index, replicate] = detection_precision_recall(
                *catalogs[:4], identities, 0.2,
            )
    density = counts / 16.0  # [arcsec^-2]
    figure, axes = plt.subplots(1, 2, figsize=(7.2, 4.0), sharey=True, layout='constrained')
    for axis, values, color, label in zip(axes, (precision, recall), ('#007360', '#A51417'),
                                           ('Detection precision', 'Source recall')):
        axis.errorbar(density, values.mean(axis=1), yerr=values.std(axis=1), fmt='o',
                      color=color, capsize=3)
        axis.set(xlabel='True source density [arcsec$^{-2}$]', ylim=(0., 1.05), title=label)
        axis.grid(False)
    axes[0].set_ylabel('Fraction')
    figure_path.parent.mkdir(parents=True, exist_ok=True)
    print(f'Writing to {figure_path}...')
    figure.savefig(figure_path, dpi=300, bbox_inches='tight')
    plt.close(figure)
    result = {'source_counts': counts.copy(), 'density': density, 'precision': precision, 'recall': recall}
    print(f'Writing to {arrays_path}...')
    np.savez_compressed(arrays_path, **result)
    metadata = {'seed_entropy': np.asarray(seed_sequence.entropy).tolist(),
                'seed_spawn_key': list(seed_sequence.spawn_key), 'replicates': int(replicates),
                'numpy_version': np.__version__,
                'field_area_arcsec2': 16., 'contaminants_per_realization': 24,
                'match_radius_arcsec': 0.2, 'magnitude_difference_maximum': 0.5,
                'interpretation': 'Synthetic catalog association, not PCAT inference.'}
    print(f'Writing to {metadata_path}...')
    metadata_path.write_text(json.dumps(metadata, indent=2) + '\n', encoding='utf-8')
    return result


def run_example(
    output_path: Path,
    number_sources: int = 80,
    seed: int = 814,
) -> dict[str, float | int]:
    """Simulate two catalogs and plot their association performance."""
    catalogs, source_indices = _simulate_catalogs_with_identity(number_sources, seed)
    radii = np.linspace(0.02, 0.40, 20)  # [arcsec]
    completeness, purity, false_discovery_rate = association_rates(*catalogs, radii)
    link_completeness, link_purity, link_fdr = identity_association_rates(
        *catalogs[:4], source_indices, radii,
    )

    figure, axis = plt.subplots(figsize=(7.0, 5.0), facecolor="white", layout="constrained")
    axis.plot(radii, completeness, color="#A51417", linewidth=2.0, label="Nearby-source completeness")
    axis.plot(radii, purity, color="#007360", linewidth=2.0, label="Genuine-target purity")
    axis.plot(radii, false_discovery_rate, color="#2166AC", linewidth=2.0,
              label="Contaminant-target FDR")
    axis.plot(radii, link_completeness, color="#A51417", linewidth=2.0,
              linestyle="--", label="Correct-link completeness")
    axis.plot(radii, link_purity, color="#007360", linewidth=2.0,
              linestyle="--", label="Correct-link purity")
    axis.plot(radii, link_fdr, color="#2166AC", linewidth=2.0,
              linestyle="--", label="Incorrect-link FDR")
    axis.set_xlabel("Association radius [arcsec]")
    axis.set_ylabel("Catalog fraction")
    axis.set_ylim(0.0, 1.03)
    axis.grid(False)
    figure.legend(*axis.get_legend_handles_labels(), loc="outside upper center", ncol=2,
                  frameon=True, fancybox=True, framealpha=1.0)

    output_path = Path(output_path)
    if output_path.suffix not in (".png", ".pdf"):
        raise ValueError("Output format must be 'png' or 'pdf'.")
    output_path = prefix_visual_filename(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Writing to {output_path}...")
    figure.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(figure)

    reference_index = find_nearest_index(radii, 0.20)
    return {
        "number_sources": number_sources,
        "number_targets": catalogs[2].shape[0],
        "reference_radius_arcsec": float(radii[reference_index]),
        "completeness": float(completeness[reference_index]),
        "purity": float(purity[reference_index]),
        "false_discovery_rate": float(false_discovery_rate[reference_index]),
        "correct_link_completeness": float(link_completeness[reference_index]),
        "correct_link_purity": float(link_purity[reference_index]),
        "incorrect_link_fdr": float(link_fdr[reference_index]),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    add_plot_arguments(parser)
    parser.add_argument('--density', action='store_true', help='Plot synthetic recovery versus source density')
    arguments = parser.parse_args()
    if arguments.density:
        tag = utc_random_run_tag()
        output_path = Path(__file__).with_name('visuals') / f'catalog_association_density_{tag}.{arguments.typefileplot}'
        print(run_density_comparison(output_path))
        return 0
    output_path = Path(__file__).with_name("visuals") / (
        f"catalog_association_completeness_purity.{arguments.typefileplot}"
    )
    print(run_example(output_path))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())