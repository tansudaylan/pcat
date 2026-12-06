"""Sample an unbinned two-component Gaussian mixture of simulated event positions."""

from tdpy.verbosity import print

from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle
from scipy.special import logsumexp
from tdpy.numerics import logmeanexp
from tdpy.paths import utc_microsecond_timestamp
from tdpy.serialization import file_sha256
from tdpy.statistics import standard_gaussian_integral, sum_log_values, sum_of_squares

from pcat.fixed import sample_fixed_chains
from pcat.demo import run_example_cli
from pcat.likelihood import gaussian_log_likelihood
from pcat.paths import prefix_visual_filename
from pcat.plotting import animation_phase_labels, animation_states


ROOT = Path(__file__).resolve().parent
WIDTH = 0.24


def simulate_events():
    """Return individual, unbinned 2D events from two known Gaussian components."""

    rng = np.random.default_rng(19)
    centers = np.array([[-0.9, -0.35], [0.8, 0.65]])
    component = rng.integers(0, 2, size=140)
    return centers[component] + rng.normal(0.0, WIDTH, (component.size, 2))


def event_log_likelihood(centers_flat, events):
    """Sum event log-densities directly, without spatial bins or count maps."""

    centers = np.asarray(centers_flat).reshape(2, 2)
    component_log_likelihood = gaussian_log_likelihood(events[:, None, :], centers[None, :, :], WIDTH, axis=2)
    return float(np.sum(logsumexp(component_log_likelihood, axis=1) - np.log(4 * np.pi * WIDTH**2)))


def render_posterior_frames(events, snapshots, output_directory: Path, *, run_tag=None):
    """Plot events and component centers with common limits covering every frame."""

    centers_by_frame = [np.asarray(snapshot["paragenrscalfull"][:4]).reshape(2, 2)
                        for snapshot in snapshots]
    limit = max(2., np.max(np.abs(events), initial=0.) + .05,
                max((np.max(np.abs(centers)) + 2 * WIDTH + .05
                     for centers in centers_by_frame), default=0.))
    if run_tag is None:
        run_tag = utc_microsecond_timestamp()
    paths = [prefix_visual_filename(output_directory / f"gmix_events_{run_tag}_swep{snapshot['cntrswep']:09d}.png")
             for snapshot in snapshots]
    if len(set(paths)) != len(paths) or any(path.exists() or path.is_symlink() for path in paths):
        raise FileExistsError("Refusing to overwrite Gaussian mixture frames")
    output_directory.mkdir(parents=True, exist_ok=True)
    phase_labels = animation_phase_labels(snapshots)
    for centers, phase_label, path in zip(centers_by_frame, phase_labels, paths):
        figure, axis = plt.subplots(figsize=(5.2, 5.2), facecolor="white")
        axis.scatter(events[:, 0], events[:, 1], s=10, color="#424E54", alpha=0.55,
                     label="Simulated individual events")
        for index, center in enumerate(centers):
            color = ("#B24A37", "#167D72")[index]
            axis.add_patch(Circle(center, 2 * WIDTH, fill=False, linewidth=2.0,
                                  edgecolor=color, label=f"PCAT component {index + 1}"))
            axis.plot(*center, marker="x", markersize=9, color=color)
        axis.set(xlim=(-limit, limit), ylim=(-limit, limit), xlabel="Event coordinate x", ylabel="Event coordinate y")
        axis.set_title(phase_label, loc="left", fontfamily="monospace")
        axis.set_aspect("equal")
        axis.grid(False)
        axis.legend(loc="upper left", framealpha=1.0, facecolor="white", edgecolor="black", fontsize=8)
        print(f"Writing to {path}...")
        figure.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
        plt.close(figure)
    return paths


def run_example(smoke: bool = False):
    """Run PCAT on simulated individual events from a prior draw and return its frames."""
    run_tag = utc_microsecond_timestamp()
    posterior_path = ROOT / "data" / f"pcat_unbinned_gmm_posterior_{run_tag}.npz"
    manifest_path = ROOT / "data" / f"pcat_unbinned_gmm_frames_{run_tag}.json"
    for path in (posterior_path, manifest_path):
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"Refusing to overwrite Gaussian mixture output: {path}")
    events = simulate_events()
    sample_count, burn_count = (200, 100) if smoke else (2000, 1000)
    chain, _, state = sample_fixed_chains(
        events, event_log_likelihood, None,
        ("center_x_1", "center_y_1", "center_x_2", "center_y_2"), ("self",) * 4,
        np.full(4, -1.6), np.full(4, 1.6), None, None,
        None, 4, sample_count, burn_count,
        pathbase=str(ROOT), typeverb=0, boolmakeplot=False,
        boolmakeplotinit=False, boolmakeplotfram=False, makeanim=False,
        numbframanim=24, return_state=True,
    )
    posterior_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Writing to {posterior_path}...")
    with posterior_path.open('xb') as stream:
        np.savez_compressed(stream, events=events, chain=chain)
    frames = render_posterior_frames(events, animation_states(state), ROOT / "visuals", run_tag=run_tag)
    if len(frames) >= 2:
        record = {"native_frame_paths": [path.name for path in frames],
                  "native_frame_sha256": {path.name: file_sha256(path) for path in frames}}
        print(f"Writing to {manifest_path}...")
        with manifest_path.open('x', encoding='utf-8') as stream:
            json.dump(record, stream, indent=2)
            stream.write('\n')
    return events, chain, frames


def simulate_phase_space(seed=42):
    """Draw two equal-weight toy clusters and a broad Gaussian background."""
    generator = np.random.default_rng(seed)
    centers = np.array([[-0.7] * 6, [0.7] * 6])
    membership = generator.integers(0, 2, size=12)
    clusters = centers[membership] + generator.normal(0., 0.9, (12, 6))
    background = generator.normal(0., 1.5, (12, 6))
    return np.vstack((clusters, background)), centers


def phase_space_log_likelihood(base, catalog, observations, *, measurement_covariances=None):
    """Evaluate the Gaussian mixture with optional per-observation error covariances."""
    likelihood = _prepare_phase_space_likelihood(observations, measurement_covariances)
    return likelihood(base, catalog)


def _prepare_phase_space_likelihood(observations, measurement_covariances=None):
    """Prepare observation-dependent terms once for repeated catalog evaluations."""
    from tdpy.numerics import has_masked_or_complex_values

    if any(has_masked_or_complex_values(value) for value in (observations, measurement_covariances)):
        raise ValueError('Inputs must contain unmasked real values')
    observations = np.asarray(observations, dtype=float).copy()
    if observations.ndim != 2 or observations.shape[1] != 6 or not np.isfinite(observations).all():
        raise ValueError('Provide finite six-dimensional observations, catalog centers, and a mixture fraction in (0, 1)')
    if measurement_covariances is None:
        background = (gaussian_log_likelihood(observations, 0., 1.5, axis=1)
                      - 6 * np.log(1.5 * standard_gaussian_integral(use_numpy=True)))
    else:
        covariances = np.asarray(measurement_covariances, dtype=float)
        if covariances.shape == (6, 6):
            covariances = np.broadcast_to(covariances, (len(observations), 6, 6))
        if covariances.shape != (len(observations), 6, 6) or not np.isfinite(covariances).all():
            raise ValueError('Measurement covariances must be finite symmetric positive-semidefinite 6 by 6 matrices')
        variances = np.diagonal(covariances, axis1=-2, axis2=-1)
        if np.any(variances < 0.):
            raise ValueError('Measurement covariances must have nonnegative variances')
        zero_variance = variances == 0.
        if np.any((zero_variance[:, :, None] | zero_variance[:, None, :]) & (covariances != 0.)):
            raise ValueError('A zero-variance coordinate must have zero covariances')
        scales = np.where(zero_variance, 1., np.sqrt(variances))
        with np.errstate(over='ignore', invalid='ignore'):
            correlations = covariances / scales[:, :, None] / scales[:, None, :]
        if (not np.isfinite(correlations).all()
                or not np.allclose(correlations, correlations.swapaxes(-1, -2),
                                   rtol=64 * np.finfo(float).eps, atol=64 * np.finfo(float).eps)):
            raise ValueError('Measurement covariances must be finite symmetric positive-semidefinite 6 by 6 matrices')
        covariances = 0.5 * covariances + 0.5 * covariances.swapaxes(-1, -2)
        correlations = 0.5 * correlations + 0.5 * correlations.swapaxes(-1, -2)
        eigenvalues = np.linalg.eigvalsh(correlations)
        tolerance = 64 * np.finfo(float).eps * np.max(np.abs(eigenvalues), axis=-1)
        if np.any(eigenvalues < -tolerance[:, None]):
            raise ValueError('Measurement covariances must be finite symmetric positive-semidefinite 6 by 6 matrices')
        identity = np.eye(6)
        background_factor = np.linalg.cholesky(covariances + 1.5**2 * identity)
        whitened = np.linalg.solve(background_factor, observations[..., None])[..., 0]
        background = (-0.5 * sum_of_squares(whitened, axis=-1) - 3 * np.log(2 * np.pi)
                      - sum_log_values(np.diagonal(background_factor, axis1=-2, axis2=-1), axis=-1))
        cluster_factor = np.linalg.cholesky(covariances + 0.9**2 * identity)
        cluster_logdet = sum_log_values(np.diagonal(cluster_factor, axis1=-2, axis2=-1), axis=-1)

    def likelihood(base, catalog):
        if any(has_masked_or_complex_values(value) for value in (base, catalog)):
            raise ValueError('Inputs must contain unmasked real values')
        base = np.asarray(base, dtype=float)
        catalog = np.asarray(catalog, dtype=float)
        if (base.shape != (1,) or not np.isfinite(base).all() or not 0. < base[0] < 1.
                or catalog.ndim != 2 or catalog.shape[1] != 6 or not np.isfinite(catalog).all()):
            raise ValueError('Provide finite six-dimensional observations, catalog centers, and a mixture fraction in (0, 1)')
        if not len(catalog) or not len(observations):
            return float(background.sum())
        if measurement_covariances is None:
            components = (gaussian_log_likelihood(observations[:, None, :], catalog[None, :, :], 0.9, axis=2)
                          - 6 * np.log(0.9 * standard_gaussian_integral(use_numpy=True)))
        else:
            residual = observations[:, None, :] - catalog[None, :, :]
            whitened = np.linalg.solve(cluster_factor[:, None, :, :], residual[..., None])[..., 0]
            components = (-0.5 * sum_of_squares(whitened, axis=-1) - 3 * np.log(2 * np.pi)
                          - cluster_logdet[:, None])
        cluster = logmeanexp(components, axis=1)
        return float(np.logaddexp(np.log1p(-base[0]) + background, np.log(base[0]) + cluster).sum())

    return likelihood


def run_phase_space_example(*, data_seed=42, sampler_seed=5, number_steps=12000,
                            measurement_noise=False, noise_seed=83):
    """Run a short synthetic chain, optionally including correlated measurement noise."""
    from pcat.transdimensional import sample_catalog

    if not isinstance(measurement_noise, (bool, np.bool_)):
        raise ValueError('measurement_noise must be Boolean')
    observations, true_centers = simulate_phase_space(data_seed)
    covariances = None
    if measurement_noise:
        factors = np.tile(np.eye(6) * 0.12, (len(observations), 1, 1))
        factors[:, 1, 0] = np.linspace(-0.08, 0.08, len(observations))
        covariances = factors @ factors.transpose(0, 2, 1)
        noise = np.random.default_rng(noise_seed).normal(size=(len(observations), 6, 1))
        observations = observations + (factors @ noise)[..., 0]
    likelihood = _prepare_phase_space_likelihood(observations, covariances)
    result = sample_catalog(
        likelihood,
        [[0.05, 0.95]], [[-2., 2.]] * 6, maximum_components=4,
        number_steps=number_steps, burn_steps=2000, thinning=10, seed=sampler_seed,
    )
    return observations, true_centers, result


def compare_phase_space_chains(*, data_seed=42, sampler_seeds=(5, 6, 7, 8), number_steps=12000,
                               measurement_noise=False, noise_seed=83):
    """Compare count traces from independent short chains on one synthetic data set."""
    from pcat.diagnostics import catalog_count_probabilities, gelman_rubin

    seeds = tuple(sampler_seeds)
    if (len(seeds) < 2 or any(isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer))
                              or seed < 0 for seed in seeds) or len(set(seeds)) != len(seeds)):
        raise ValueError('sampler_seeds must contain at least two distinct nonnegative integers')
    if (isinstance(number_steps, (bool, np.bool_)) or not isinstance(number_steps, (int, np.integer))
            or number_steps < 2020):
        raise ValueError('number_steps must retain at least two samples after burn-in')
    runs = [run_phase_space_example(data_seed=data_seed, sampler_seed=int(seed), number_steps=int(number_steps),
                                    measurement_noise=measurement_noise, noise_seed=noise_seed) for seed in seeds]
    observations, true_centers = runs[0][:2]
    if any(not np.array_equal(run[0], observations) or not np.array_equal(run[1], true_centers) for run in runs[1:]):
        raise RuntimeError('Independent chains must use identical synthetic observations')
    counts = np.column_stack([run[2]['component_counts'] for run in runs])
    return {'observations': observations, 'true_centers': true_centers, 'counts': counts,
            'count_rhat': gelman_rubin(counts),
            'count_indicator_rhat': np.array([gelman_rubin((counts == count).astype(float))
                              for count in range(5)]),
            'count_fractions': np.vstack([catalog_count_probabilities(counts[:, index], minlength=5)
                                          for index in range(len(seeds))]),
            'acceptance_counts': [run[2]['acceptance_counts'] for run in runs]}


def main():
    run_example_cli(run_example, description=__doc__)


if __name__ == "__main__":
    main()