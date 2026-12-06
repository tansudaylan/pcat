"""Tests for the explicitly synthetic six-dimensional catalog example."""

import numpy as np
import pytest
from scipy.special import logsumexp
from scipy.stats import multivariate_normal

from pcat.demo import load_example_namespace


@pytest.fixture
def example():
    return load_example_namespace('unbinned_gaussian_mixture/unbinned_gaussian_mixture.py')


@pytest.mark.parametrize('empty', ['none', 'observations', 'catalog'])
@pytest.mark.parametrize('per_observation', [False, True])
def test_measured_phase_space_likelihood_reuses_log_sum(example, monkeypatch, empty, per_observation):
    from unittest.mock import Mock
    from tdpy.statistics import sum_log_values

    observations, centers = example['simulate_phase_space']()
    if empty == 'observations':
        observations = observations[:0]
    elif empty == 'catalog':
        centers = centers[:0]
    covariance = np.eye(6) * .04
    if per_observation:
        covariance = np.repeat(covariance[None, :, :], len(observations), axis=0)
    originals = observations.copy(), centers.copy(), covariance.copy()
    assert example['sum_log_values'] is sum_log_values
    monkeypatch.setitem(example, 'sum_log_values', lambda values, *, axis: np.log(values).sum(axis=axis))
    expected = example['phase_space_log_likelihood']([.5], centers, observations,
                                                      measurement_covariances=covariance)
    shared = Mock(wraps=sum_log_values)
    monkeypatch.setitem(example, 'sum_log_values', shared)
    actual = example['phase_space_log_likelihood']([.5], centers, observations,
                                                    measurement_covariances=covariance)
    assert actual == expected and type(actual) is type(expected)
    assert shared.call_count == 2
    assert all(call.kwargs == {'axis': -1} for call in shared.call_args_list)
    for array, original in zip((observations, centers, covariance), originals):
        np.testing.assert_array_equal(array, original)


@pytest.mark.parametrize('empty', ['none', 'observations', 'catalog'])
def test_measured_phase_space_likelihood_shares_sum_of_squares(example, monkeypatch, empty):
    from unittest.mock import Mock
    from tdpy.statistics import sum_of_squares

    observations, centers = example['simulate_phase_space']()
    if empty == 'observations':
        observations = observations[:0]
    elif empty == 'catalog':
        centers = centers[:0]
    originals = observations.copy(), centers.copy()
    covariance = np.eye(6) * 0.04
    assert example['sum_of_squares'] is sum_of_squares
    monkeypatch.setitem(example, 'sum_of_squares', lambda values, *, axis: np.sum(values**2, axis=axis))
    expected = example['phase_space_log_likelihood']([0.5], centers, observations,
                                                       measurement_covariances=covariance)
    shared = Mock(wraps=sum_of_squares)
    monkeypatch.setitem(example, 'sum_of_squares', shared)
    actual = example['phase_space_log_likelihood']([0.5], centers, observations,
                                                     measurement_covariances=covariance)
    assert actual == expected
    assert shared.call_count == (2 if empty == 'none' else 1)
    assert all(call.kwargs == {'axis': -1} for call in shared.call_args_list)
    np.testing.assert_array_equal(observations, originals[0])
    np.testing.assert_array_equal(centers, originals[1])


@pytest.mark.parametrize('empty', [False, True])
def test_six_dimensional_likelihood_reuses_numpy_gaussian_integral(example, monkeypatch, empty):
    from unittest.mock import Mock
    from tdpy.statistics import standard_gaussian_integral

    observations, centers = example['simulate_phase_space']()
    if empty:
        centers = centers[:0]
    monkeypatch.setitem(example, 'standard_gaussian_integral', lambda *, use_numpy: np.sqrt(2 * np.pi))
    expected = example['phase_space_log_likelihood']([0.5], centers, observations)
    shared = Mock(wraps=standard_gaussian_integral)
    monkeypatch.setitem(example, 'standard_gaussian_integral', shared)
    actual = example['phase_space_log_likelihood']([0.5], centers, observations)
    assert actual == expected
    assert shared.call_count == (1 if empty else 2)
    assert all(call.kwargs == {'use_numpy': True} and not call.args for call in shared.call_args_list)


@pytest.mark.parametrize('measured', [False, True])
@pytest.mark.parametrize('empty', [False, True])
def test_six_dimensional_likelihood_reuses_logmeanexp(example, monkeypatch, measured, empty):
    from unittest.mock import Mock
    from tdpy.numerics import logmeanexp

    observations, centers = example['simulate_phase_space']()
    if empty:
        observations = observations[:0]
    original = observations.copy(), centers.copy()
    covariance = np.eye(6) * 0.04 if measured else None
    assert example['logmeanexp'] is logmeanexp
    monkeypatch.setitem(example, 'logmeanexp', lambda values, axis: logsumexp(values, axis=axis) - np.log(values.shape[axis]))
    expected = example['phase_space_log_likelihood']([0.5], centers, observations, measurement_covariances=covariance)
    shared = Mock(wraps=logmeanexp)
    monkeypatch.setitem(example, 'logmeanexp', shared)
    actual = example['phase_space_log_likelihood']([0.5], centers, observations, measurement_covariances=covariance)
    assert actual == expected
    if empty:
        shared.assert_not_called()
        assert actual == 0.
    else:
        shared.assert_called_once()
        assert shared.call_args.args[0].shape == (len(observations), len(centers))
        assert shared.call_args.kwargs == {'axis': 1}
    np.testing.assert_array_equal(observations, original[0])
    np.testing.assert_array_equal(centers, original[1])


def test_six_dimensional_likelihood_matches_independent_gaussian_mixture(example):
    observations, centers = example['simulate_phase_space']()
    log_likelihood = example['phase_space_log_likelihood']
    background = multivariate_normal.logpdf(observations, mean=np.zeros(6), cov=1.5**2 * np.eye(6))
    cluster = np.column_stack([multivariate_normal.logpdf(observations, mean=center, cov=0.9**2 * np.eye(6))
                               for center in centers])
    expected = np.logaddexp(np.log(0.5) + background,
                            np.log(0.5) + logsumexp(cluster, axis=1) - np.log(2)).sum()
    assert log_likelihood([0.5], centers, observations) == pytest.approx(expected, abs=1.e-12)
    assert log_likelihood([0.5], centers[::-1], observations) == pytest.approx(expected, abs=1.e-12)
    assert log_likelihood([0.5], np.empty((0, 6)), observations) == pytest.approx(background.sum(), abs=1.e-12)


def test_six_dimensional_likelihood_marginalizes_measurement_covariances(example):
    observations, centers = example['simulate_phase_space']()
    factors = np.tile(np.eye(6) * 0.12, (len(observations), 1, 1))
    factors[:, 1, 0] = np.linspace(-0.08, 0.08, len(observations))
    covariances = factors @ factors.transpose(0, 2, 1)
    background = np.array([multivariate_normal.logpdf(point, mean=np.zeros(6), cov=cov + 1.5**2 * np.eye(6))
                           for point, cov in zip(observations, covariances)])
    cluster = np.array([[multivariate_normal.logpdf(point, mean=center, cov=cov + 0.9**2 * np.eye(6))
                         for center in centers] for point, cov in zip(observations, covariances)])
    expected = np.logaddexp(np.log(0.5) + background,
                            np.log(0.5) + logsumexp(cluster, axis=1) - np.log(2)).sum()
    likelihood = example['phase_space_log_likelihood']
    assert likelihood([0.5], centers, observations, measurement_covariances=covariances) == pytest.approx(expected, abs=1.e-12)
    assert likelihood([0.5], np.empty((0, 6)), observations, measurement_covariances=covariances) == pytest.approx(background.sum(), abs=1.e-12)
    assert likelihood([0.5], centers, observations, measurement_covariances=np.zeros((6, 6))) == pytest.approx(
        likelihood([0.5], centers, observations), abs=1.e-12)


@pytest.mark.parametrize('bad_covariance', [
    np.diag([-1.e-15, 0., 0., 0., 0., 0.]),
    np.diag([-1.e-3, 0., 0., 0., 0., 0.]),
    np.full((6, 6), np.nan), np.eye(5),
    np.triu(np.ones((6, 6))),
    np.ma.array(np.eye(6), mask=np.eye(6, dtype=bool)),
    np.eye(6, dtype=complex),
])
def test_six_dimensional_likelihood_rejects_invalid_covariance(example, bad_covariance):
    observations, centers = example['simulate_phase_space']()
    with pytest.raises(ValueError):
        example['phase_space_log_likelihood']([0.5], centers, observations, measurement_covariances=bad_covariance)


@pytest.mark.parametrize('index', range(6))
@pytest.mark.parametrize('negative', [-1.e-20, -np.nextafter(0., 1.)])
@pytest.mark.parametrize('per_observation', [False, True])
def test_six_dimensional_likelihood_rejects_negative_variance(example, index, negative, per_observation):
    observations, centers = example['simulate_phase_space']()
    covariance = np.eye(6)
    covariance[index, index] = negative
    if per_observation:
        covariance = np.tile(covariance, (len(observations), 1, 1))
    with pytest.raises(ValueError, match='nonnegative variances'):
        example['phase_space_log_likelihood']([0.5], centers, observations, measurement_covariances=covariance)


@pytest.mark.parametrize('per_observation', [False, True])
def test_six_dimensional_likelihood_rejects_covariance_with_zero_variance(example, per_observation):
    observations, centers = example['simulate_phase_space']()
    covariance = np.eye(6)
    covariance[0, 0] = 0.
    covariance[0, 1] = covariance[1, 0] = 1.e-8
    if per_observation:
        covariance = np.tile(covariance, (len(observations), 1, 1))
    with pytest.raises(ValueError, match='zero-variance'):
        example['phase_space_log_likelihood']([0.5], centers, observations, measurement_covariances=covariance)


@pytest.mark.parametrize('per_observation', [False, True])
def test_six_dimensional_likelihood_rejects_impossible_unequal_scale_correlation(example, per_observation):
    observations, centers = example['simulate_phase_space']()
    covariance = np.eye(6)
    covariance[0, 0] = 1.e-30
    covariance[0, 1] = covariance[1, 0] = 1.e-8
    if per_observation:
        covariance = np.tile(covariance, (len(observations), 1, 1))
    with pytest.raises(ValueError, match='positive-semidefinite'):
        example['phase_space_log_likelihood']([0.5], centers, observations, measurement_covariances=covariance)


def test_six_dimensional_likelihood_rejects_unequal_scale_asymmetry(example):
    observations, centers = example['simulate_phase_space']()
    covariance = np.eye(6)
    covariance[0, 0] = 1.e-30
    covariance[0, 1] = 1.e-15
    covariance[1, 0] = 0.5e-15
    with pytest.raises(ValueError, match='symmetric'):
        example['phase_space_log_likelihood']([0.5], centers, observations, measurement_covariances=covariance)


def test_six_dimensional_likelihood_accepts_valid_unequal_scale_covariance(example):
    observations, centers = example['simulate_phase_space']()
    covariance = np.diag([1.e-20, 1.e4, 0.2, 0.3, 0.4, 0.5])
    covariance[0, 1] = covariance[1, 0] = 0.5e-8
    background = multivariate_normal.logpdf(observations, mean=np.zeros(6), cov=covariance + 1.5**2 * np.eye(6))
    cluster = np.column_stack([multivariate_normal.logpdf(observations, mean=center,
                                                          cov=covariance + 0.9**2 * np.eye(6))
                               for center in centers])
    expected = np.logaddexp(np.log(0.5) + background,
                            np.log(0.5) + logsumexp(cluster, axis=1) - np.log(2)).sum()
    actual = example['phase_space_log_likelihood']([0.5], centers, observations,
                                                    measurement_covariances=covariance)
    assert actual == pytest.approx(expected, abs=1.e-10)


def test_six_dimensional_likelihood_accepts_singular_covariance_without_mutation(example):
    observations, centers = example['simulate_phase_space']()
    vector = np.array([0.1, -0.2, 0., 0.3, 0., 0.])
    covariance = np.outer(vector, vector)
    original = covariance.copy()
    value = example['phase_space_log_likelihood']([0.5], centers, observations,
                                                   measurement_covariances=covariance)
    background = multivariate_normal.logpdf(observations, mean=np.zeros(6), cov=covariance + 1.5**2 * np.eye(6))
    cluster = np.column_stack([multivariate_normal.logpdf(observations, mean=center,
                                                          cov=covariance + 0.9**2 * np.eye(6))
                               for center in centers])
    expected = np.logaddexp(np.log(0.5) + background,
                            np.log(0.5) + logsumexp(cluster, axis=1) - np.log(2)).sum()
    assert value == pytest.approx(expected, abs=1.e-12)
    np.testing.assert_array_equal(covariance, original)


def test_prepared_likelihood_reuses_factors_and_copies_inputs(example, monkeypatch):
    from unittest.mock import Mock

    observations, centers = example['simulate_phase_space']()
    covariance = np.eye(6) * 0.02
    expected = example['phase_space_log_likelihood']([0.5], centers, observations,
                                                     measurement_covariances=covariance)
    cholesky = Mock(wraps=np.linalg.cholesky)
    eigenvalues = Mock(wraps=np.linalg.eigvalsh)
    monkeypatch.setattr(np.linalg, 'cholesky', cholesky)
    monkeypatch.setattr(np.linalg, 'eigvalsh', eigenvalues)
    likelihood = example['_prepare_phase_space_likelihood'](observations, covariance)
    assert cholesky.call_count == 2 and eigenvalues.call_count == 1
    observations[:] = 100.
    covariance[:] = 0.
    for _ in range(3):
        assert likelihood([0.5], centers) == expected
    assert cholesky.call_count == 2 and eigenvalues.call_count == 1


def test_synthetic_phase_space_sampling_with_correlated_measurement_errors(example):
    from unittest.mock import Mock

    latent, _ = example['simulate_phase_space']()
    factors = np.tile(np.eye(6) * 0.12, (len(latent), 1, 1))
    factors[:, 1, 0] = np.linspace(-0.08, 0.08, len(latent))
    covariances = factors @ factors.transpose(0, 2, 1)
    noise = np.random.default_rng(83).normal(size=(len(latent), 6, 1))
    observations = latent + (factors @ noise)[..., 0]
    prepare = Mock(wraps=example['_prepare_phase_space_likelihood'])
    example['_prepare_phase_space_likelihood'] = prepare
    actual, centers, result = example['run_phase_space_example'](measurement_noise=True, number_steps=3000)
    np.testing.assert_array_equal(actual, observations)
    assert centers.shape == (2, 6)
    assert result['component_counts'].shape == (100,)
    assert np.unique(result['component_counts']).size > 1
    assert result['acceptance_counts']['birth'] > 0 and result['acceptance_counts']['death'] > 0
    prepare.assert_called_once()
    np.testing.assert_array_equal(prepare.call_args.args[1], covariances)


@pytest.mark.parametrize('invalid', [0, 1, 'yes', None])
def test_synthetic_phase_space_rejects_nonboolean_noise_flag(example, invalid):
    with pytest.raises(ValueError, match='measurement_noise'):
        example['run_phase_space_example'](measurement_noise=invalid)


def test_synthetic_phase_space_sampler_explores_catalog_counts(example):
    observations, centers, result = example['run_phase_space_example']()
    assert observations.shape == (24, 6) and centers.shape == (2, 6)
    assert result['component_counts'].shape == (1000,)
    assert np.unique(result['component_counts']).size > 1
    assert result['acceptance_counts']['birth'] > 0 and result['acceptance_counts']['death'] > 0
    assert all(catalog.shape == (count, 6)
               for catalog, count in zip(result['catalog_samples'], result['component_counts']))


def test_synthetic_phase_space_run_repeats_with_the_same_seeds(example):
    first_observations, first_centers, first = example['run_phase_space_example']()
    second_observations, second_centers, second = example['run_phase_space_example']()
    np.testing.assert_array_equal(first_observations, second_observations)
    np.testing.assert_array_equal(first_centers, second_centers)
    np.testing.assert_array_equal(first['component_counts'], second['component_counts'])
    np.testing.assert_array_equal(first['base_samples'], second['base_samples'])
    for first_catalog, second_catalog in zip(first['catalog_samples'], second['catalog_samples']):
        np.testing.assert_array_equal(first_catalog, second_catalog)


@pytest.mark.parametrize('measurement_noise', [False, True])
def test_synthetic_phase_space_compares_independent_chains(example, measurement_noise):
    comparison = example['compare_phase_space_chains'](sampler_seeds=(5, 6), number_steps=3000,
                                                        measurement_noise=measurement_noise)
    counts = comparison['counts']
    assert counts.shape == (100, 2)
    within = np.var(counts, axis=0, ddof=1).mean()
    between = len(counts) * np.var(counts.mean(axis=0), ddof=1)
    expected_rhat = np.sqrt(((len(counts) - 1.) * within + between) / (len(counts) * within))
    assert comparison['count_rhat'] == pytest.approx(expected_rhat)
    expected = np.vstack([np.bincount(counts[:, index], minlength=5) / len(counts) for index in range(2)])
    np.testing.assert_array_equal(comparison['count_fractions'], expected)
    for count, actual in enumerate(comparison['count_indicator_rhat']):
        indicator = (counts == count).astype(float)
        within = np.var(indicator, axis=0, ddof=1).mean()
        between = len(counts) * np.var(indicator.mean(axis=0), ddof=1)
        expected_indicator = (np.sqrt(((len(counts) - 1.) * within + between) / (len(counts) * within))
                      if within else (np.inf if between else np.nan))
        assert actual == pytest.approx(expected_indicator, nan_ok=True)
    assert all(item['birth'] > 0 and item['death'] > 0 for item in comparison['acceptance_counts'])


def test_synthetic_phase_space_comparison_preserves_undefined_indicators(example):
    def fixed_run(*, sampler_seed, **kwargs):
        count = sampler_seed - 5
        return np.zeros((2, 6)), np.zeros((2, 6)), {
            'component_counts': np.full(100, count), 'acceptance_counts': {'birth': 0, 'death': 0}}

    example['run_phase_space_example'] = fixed_run
    comparison = example['compare_phase_space_chains'](sampler_seeds=(5, 6), number_steps=3000)
    assert np.isinf(comparison['count_rhat'])
    assert np.isinf(comparison['count_indicator_rhat'][:2]).all()
    assert np.isnan(comparison['count_indicator_rhat'][2:]).all()


@pytest.mark.parametrize('seeds', [(), (5,), (5, 5), (True, 5), (-1, 5), (1.5, 5)])
def test_synthetic_phase_space_comparison_rejects_bad_seeds(example, seeds):
    with pytest.raises(ValueError, match='sampler_seeds'):
        example['compare_phase_space_chains'](sampler_seeds=seeds)


@pytest.mark.parametrize('number_steps', [True, 2010, 2020.5])
def test_synthetic_phase_space_comparison_rejects_short_chains(example, number_steps):
    with pytest.raises(ValueError, match='number_steps'):
        example['compare_phase_space_chains'](number_steps=number_steps)


@pytest.mark.parametrize('name', ['base', 'catalog', 'observations'])
@pytest.mark.parametrize('kind', ['masked', 'complex'])
def test_six_dimensional_likelihood_rejects_missing_or_complex_inputs(example, name, kind):
    observations, centers = example['simulate_phase_space']()
    inputs = {'base': np.array([0.5]), 'catalog': centers, 'observations': observations}
    value = inputs[name]
    if kind == 'masked':
        value = np.ma.array(value, mask=np.zeros(value.shape, dtype=bool))
        value.mask.flat[0] = True
    else:
        value = value.astype(complex)
    inputs[name] = value
    with pytest.raises(ValueError, match='unmasked real'):
        example['phase_space_log_likelihood'](inputs['base'], inputs['catalog'], inputs['observations'])


def test_unbinned_notebook_displays_its_own_run(tmp_path):
    import base64
    from pathlib import Path
    import sys
    from jupyter_client import KernelManager
    from jupyter_client.kernelspec import KernelSpec

    nbformat = pytest.importorskip('nbformat')
    nbclient = pytest.importorskip('nbclient')
    example_directory = Path(__file__).resolve().parents[1] / 'examples' / 'unbinned_gaussian_mixture'
    notebook_path = example_directory / 'unbinned_gaussian_mixture.ipynb'
    original = notebook_path.read_bytes()
    notebook = nbformat.reads(original.decode('utf-8'), as_version=4)
    nbformat.validate(notebook)
    sources = [cell.source for cell in notebook.cells if 'events, chain, frames = run_example' in cell.source]
    assert len(sources) == 1
    bootstrap = f'''
import sys
from pathlib import Path
sys.path.insert(0, {str(example_directory)!r})
import unbinned_gaussian_mixture as example
example.ROOT = Path({str(tmp_path / 'unbinned_gaussian_mixture')!r})
original_sampler = example.sample_fixed_chains
def sample_three_frames(*args, **kwargs):
    kwargs['numbframanim'] = 3
    return original_sampler(*args, **kwargs)
example.sample_fixed_chains = sample_three_frames
'''
    checks = '''
assert frame == frames[-1]
assert len(frames) == 3
assert np.array_equal(centers, chain.reshape(-1, 2, 2))
assert np.isfinite(centers).all()
'''
    scratch = nbformat.v4.new_notebook(cells=[nbformat.v4.new_code_cell(bootstrap + sources[0] + checks)])
    manager = KernelManager(kernel_name='python3')
    manager._kernel_spec = KernelSpec(argv=[sys.executable, '-m', 'ipykernel_launcher', '-f', '{connection_file}'],
                                      display_name='Test Python', language='python')
    nbclient.NotebookClient(scratch, km=manager, timeout=120,
                            resources={'metadata': {'path': str(tmp_path)}}).execute()
    images = [output['data']['image/png'] for output in scratch.cells[0].outputs
              if 'image/png' in output.get('data', {})]
    assert len(images) == 1
    frames = sorted((tmp_path / 'unbinned_gaussian_mixture' / 'visuals').glob('*.png'))
    assert len(frames) == 3
    assert base64.b64decode(images[0]) == frames[-1].read_bytes()
    assert notebook_path.read_bytes() == original


@pytest.mark.parametrize('measurement_noise', [False, True])
def test_six_dimensional_notebook_cell_runs_in_isolated_kernel(tmp_path, measurement_noise):
    import base64
    import io
    from pathlib import Path
    import sys
    from jupyter_client import KernelManager
    from jupyter_client.kernelspec import KernelSpec
    from PIL import Image

    nbformat = pytest.importorskip('nbformat')
    nbclient = pytest.importorskip('nbclient')
    path = (Path(__file__).resolve().parents[1] / 'examples' / 'unbinned_gaussian_mixture'
            / 'unbinned_gaussian_mixture.ipynb')
    original = path.read_bytes()
    notebook = nbformat.reads(original.decode('utf-8'), as_version=4)
    nbformat.validate(notebook)
    assert len({cell.id for cell in notebook.cells}) == len(notebook.cells)
    for cell in notebook.cells:
        assert cell.metadata['id'] == cell.id
        assert cell.metadata['language'] == ('markdown' if cell.cell_type == 'markdown' else 'python')
    sources = [cell.source for cell in notebook.cells if 'run_six_dimensional = False' in cell.source]
    assert len(sources) == 1
    source = sources[0].replace('run_six_dimensional = False', 'run_six_dimensional = True')
    if measurement_noise:
        source = source.replace('measurement_noise = False', 'measurement_noise = True')
    source += '''
from matplotlib.backends.backend_agg import FigureCanvasAgg
canvas = FigureCanvasAgg(figure)
canvas.draw()
renderer = canvas.get_renderer()
np.testing.assert_array_equal(axes[0].collections[0].get_offsets(), observations[:, :2])
np.testing.assert_allclose([patch.get_height() for patch in axes[1].patches], probabilities)
assert np.isclose(probabilities.sum(), 1.)
assert all(not figure.legends[0].get_window_extent(renderer).overlaps(axis.get_tightbbox(renderer)) for axis in axes)
if measurement_noise:
    latent, _ = example['simulate_phase_space']()
    factors = np.tile(np.eye(6) * 0.12, (len(latent), 1, 1))
    factors[:, 1, 0] = np.linspace(-0.08, 0.08, len(latent))
    noise = np.random.default_rng(83).normal(size=(len(latent), 6, 1))
    np.testing.assert_array_equal(observations, latent + (factors @ noise)[..., 0])
'''
    scratch = nbformat.v4.new_notebook(cells=[nbformat.v4.new_code_cell(source)])
    manager = KernelManager(kernel_name='python3')
    manager._kernel_spec = KernelSpec(argv=[sys.executable, '-m', 'ipykernel_launcher', '-f', '{connection_file}'],
                                      display_name='Test Python', language='python')
    nbclient.NotebookClient(scratch, km=manager, timeout=120,
                            resources={'metadata': {'path': str(tmp_path)}}).execute()
    images = [output['data']['image/png'] for output in scratch.cells[0].outputs
              if 'image/png' in output.get('data', {})]
    assert len(images) == 1
    image = Image.open(io.BytesIO(base64.b64decode(images[0]))).convert('RGB')
    assert image.getpixel((0, 0)) == (255, 255, 255)
    assert np.any(np.asarray(image) != 255)
    assert path.read_bytes() == original


def test_six_dimensional_chain_comparison_notebook_runs_in_isolated_kernel(tmp_path):
    import base64
    import io
    from pathlib import Path
    import sys
    from jupyter_client import KernelManager
    from jupyter_client.kernelspec import KernelSpec
    from PIL import Image

    nbformat = pytest.importorskip('nbformat')
    nbclient = pytest.importorskip('nbclient')
    path = (Path(__file__).resolve().parents[1] / 'examples' / 'unbinned_gaussian_mixture'
            / 'unbinned_gaussian_mixture.ipynb')
    original = path.read_bytes()
    notebook = nbformat.reads(original.decode('utf-8'), as_version=4)
    nbformat.validate(notebook)
    sources = [cell.source for cell in notebook.cells if 'run_chain_comparison = False' in cell.source]
    assert len(sources) == 1
    source = sources[0].replace('run_chain_comparison = False', 'run_chain_comparison = True')
    source += '''
from matplotlib.backends.backend_agg import FigureCanvasAgg
canvas = FigureCanvasAgg(figure)
canvas.draw()
renderer = canvas.get_renderer()
np.testing.assert_allclose(np.array([patch.get_height() for patch in axis.patches]).reshape(4, 5), fractions)
assert np.allclose(fractions.sum(axis=1), 1.)
assert not figure.legends[0].get_window_extent(renderer).overlaps(axis.get_tightbbox(renderer))
'''
    scratch = nbformat.v4.new_notebook(cells=[nbformat.v4.new_code_cell(source)])
    manager = KernelManager(kernel_name='python3')
    manager._kernel_spec = KernelSpec(argv=[sys.executable, '-m', 'ipykernel_launcher', '-f', '{connection_file}'],
                                      display_name='Test Python', language='python')
    nbclient.NotebookClient(scratch, km=manager, timeout=120,
                            resources={'metadata': {'path': str(tmp_path)}}).execute()
    images = [output['data']['image/png'] for output in scratch.cells[0].outputs
              if 'image/png' in output.get('data', {})]
    assert len(images) == 1
    image = Image.open(io.BytesIO(base64.b64decode(images[0]))).convert('RGB')
    assert image.getpixel((0, 0)) == (255, 255, 255)
    assert np.any(np.asarray(image) != 255)
    statistics = next(str(output.get('data', {})) for output in scratch.cells[0].outputs
                      if 'ordinary_count_rhat' in str(output.get('data', {})))
    assert 'indicator_rhat_by_count' in statistics
    assert all(f'{count}:' in statistics for count in range(5))
    assert path.read_bytes() == original