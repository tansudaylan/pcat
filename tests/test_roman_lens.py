import numpy as np
import pytest
import pickle
from types import SimpleNamespace

from pcat.roman_lens import (
    RomanLensConfig,
    gaussian_lens_log_likelihood,
    infer_catalog_probability,
    poisson_lens_log_likelihood,
    render_lens,
    render_lens_counts,
    run_lens_image_pipeline,
    simulate_population,
    summarize_population,
)


@pytest.mark.parametrize('radius', [0., 0.6, -0.6, np.float32(0.6)])
@pytest.mark.parametrize('count', [0, 1, 7, 12])
def test_candidate_positions_reuse_circular_position(radius, count, monkeypatch):
    from unittest.mock import Mock
    import pcat.roman_lens as roman_lens
    from tdpy.dynamics import circular_position

    assert roman_lens.circular_position is circular_position
    shared = Mock(wraps=circular_position)
    monkeypatch.setattr(roman_lens, 'circular_position', shared)
    angle = np.linspace(0.0, 2.0 * np.pi, count, endpoint=False)
    expected = np.column_stack((radius * np.cos(angle), radius * np.sin(angle)))
    actual = roman_lens.candidate_positions(radius, count)
    np.testing.assert_array_equal(actual, expected)
    assert actual.dtype == expected.dtype
    assert actual.shape == (count, 2)
    assert shared.call_args.args[0] is radius
    np.testing.assert_array_equal(shared.call_args.args[1], angle)
    shared.assert_called_once()


@pytest.mark.parametrize('parameters', [
    (1.25206314, -0.10124299, 0.47754056),
    (0.90013761, 0.05964050, -0.04077969),
])
def test_roman_animation_model_contains_lensed_source_and_sky_only(parameters):
    config = RomanLensConfig()
    lens = render_lens(config, *parameters, 0.09, 0.8, 0.35)
    counts = render_lens_counts(config, np.asarray(parameters), 0.09, 0.8, 0.35)

    np.testing.assert_array_equal(counts, lens + config.background)
    assert config.background == 30.0
    assert lens.max() > 100.0
    assert lens[15, 15] < 1e-8


def test_lens_image_pipeline_writes_fit_and_parameter_visuals(tmp_path, monkeypatch):
    from pcat import main

    config = RomanLensConfig(number_side=24, pixel_scale=0.2, psf_fwhm=0.7)
    truth = np.array((1.2, 0.1, -0.2))  # [arcsec]
    observed = render_lens_counts(config, truth, 0.3, 0.7, 0.4)
    draws = np.tile(truth, (20, 1)) + np.linspace(-0.02, 0.02, 20)[:, None]
    posterior = SimpleNamespace(listpostparagenrscalbase=draws)
    def sample_with_visible_ring(**configuration):
        assert configuration["prior_minima"][0] < truth[0] < configuration["prior_maxima"][0]
        assert configuration["prior_maxima"][0] < config.number_side * config.pixel_scale / 2
        return posterior

    monkeypatch.setattr(main, "sample", sample_with_visible_ring)

    result = run_lens_image_pipeline(
        config=config,
        observed_counts=observed,
        source_size=0.3,
        source_axis_ratio=0.7,
        source_angle=0.4,
        true_parameters=truth,
        output_root=tmp_path,
        run_name="lens_test",
        visual_stem="lens_test",
    )

    assert result.posterior is posterior
    assert result.image_fit_path.is_file()
    assert result.parameter_path.is_file()
    assert result.model_counts.shape == observed.shape


def test_cluster_poisson_likelihood_prefers_the_injected_lens():
    config = RomanLensConfig(number_side=32, pixel_scale=0.2, psf_fwhm=0.7)
    true_parameters = np.array((1.2, 0.1, -0.2))  # [arcsec]
    source_size = 0.3  # [arcsec]
    observed = render_lens_counts(config, true_parameters, source_size, 0.7, 0.4)
    state = SimpleNamespace(
        lens_config=config,
        lens_observed_counts=observed,
        lens_source_size=source_size,
        lens_source_axis_ratio=0.7,
        lens_source_angle=0.4,
    )

    assert poisson_lens_log_likelihood(state, "fitt", true_parameters) > poisson_lens_log_likelihood(
        state, "fitt", np.array((1.6, 0.1, -0.2))
    )
    assert pickle.loads(pickle.dumps(poisson_lens_log_likelihood)) is poisson_lens_log_likelihood


def test_roman_poisson_likelihood_retains_omitted_constants_and_zero_pixels(monkeypatch):
    import pcat.roman_lens as roman_lens
    from scipy.special import gammaln
    from scipy.stats import poisson

    model = np.array([[0.0, 2.0], [3.0, 7.0]])
    observed = np.array([[0.0, 1.0], [4.0, 9.0]])
    monkeypatch.setattr(roman_lens, "render_lens_counts", lambda *args: model)
    state = SimpleNamespace(
        lens_config=None, lens_observed_counts=observed,
        lens_source_size=0.3, lens_source_axis_ratio=0.7, lens_source_angle=0.4,
    )
    expected = np.sum(poisson.logpmf(observed, model) + gammaln(observed + 1.0))
    assert poisson_lens_log_likelihood(state, "fitt", np.array([])) == pytest.approx(expected, rel=1e-14)
    observed[0, 0] = 1.0
    assert np.isneginf(poisson_lens_log_likelihood(state, "fitt", np.array([])))
    model[0, 0] = -1.0
    with pytest.raises(ValueError, match="nonnegative"):
        poisson_lens_log_likelihood(state, "fitt", np.array([]))


def test_simulated_roman_source_produces_bright_einstein_arc():
    config = RomanLensConfig()
    image = render_lens(config, 0.9, 0.06, -0.04, 0.09, 0.8, 0.35)
    row, column = np.indices(image.shape)
    radius = np.hypot(row - 15, column - 15) * config.pixel_scale  # [arcsec]
    assert image[(radius > 0.8) & (radius < 1.2)].mean() > 3 * image[radius < 0.2].mean()


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('lensed', [False, True])
@pytest.mark.parametrize('empty', [False, True])
def test_source_plane_catalog_reuses_squared_distance_gaussian(dtype, lensed, empty, monkeypatch):
    from unittest.mock import Mock
    import pcat.roman_lens as roman_lens
    from tdpy.numerics import gaussian_from_squared_distance, has_masked_or_complex_values

    config = RomanLensConfig(number_side=18, pixel_scale=0.1, psf_fwhm=0.2, subpixel_sampling=2)
    sources = np.array([[0.08, -0.03, 30.0], [-0.12, 0.06, 50.0]], dtype=dtype)
    if empty:
        sources = sources[:0]
    original = sources.copy()
    lens_radius = 0.8 if lensed else 0.0
    assert roman_lens.gaussian_from_squared_distance is gaussian_from_squared_distance
    monkeypatch.setattr(roman_lens, 'has_masked_or_complex_values',
                        lambda value: np.ma.is_masked(value) or np.iscomplexobj(value))
    monkeypatch.setattr(roman_lens, 'gaussian_from_squared_distance',
                        lambda distance_squared, width: np.exp(-0.5 * distance_squared / width**2))
    expected = roman_lens.render_source_plane_catalog(config, lens_radius, sources, dtype(0.12))
    shared = Mock(wraps=gaussian_from_squared_distance)
    shared_validation = Mock(wraps=has_masked_or_complex_values)
    monkeypatch.setattr(roman_lens, 'gaussian_from_squared_distance', shared)
    monkeypatch.setattr(roman_lens, 'has_masked_or_complex_values', shared_validation)

    actual = roman_lens.render_source_plane_catalog(config, lens_radius, sources, dtype(0.12))

    np.testing.assert_array_equal(actual, expected)
    assert actual.dtype == expected.dtype
    assert shared.call_count == len(sources)
    assert len(shared_validation.call_args_list) == 4
    assert shared_validation.call_args_list[0].args[0] is sources
    assert shared_validation.call_args_list[1].args[0] is None
    assert shared_validation.call_args_list[2].args[0] == lens_radius
    assert shared_validation.call_args_list[3].args[0] == dtype(0.12)
    assert all(call.args[1] == dtype(0.12) for call in shared.call_args_list)
    np.testing.assert_array_equal(sources, original)


def test_source_plane_catalog_lensing_is_linear_and_preserves_input():
    from scipy.ndimage import gaussian_filter
    from pcat.roman_lens import coordinate_grid, render_source_plane_catalog

    config = RomanLensConfig(number_side=18, pixel_scale=0.1, psf_fwhm=0.2, subpixel_sampling=2)
    sources = np.array([[0.08, -0.03, 30.0], [-0.12, 0.06, 50.0]])
    original = sources.copy()
    image = render_source_plane_catalog(config, 0.0, sources, source_sigma=0.12)
    individual = sum(render_source_plane_catalog(config, 0.0, row[None, :], source_sigma=0.12)
                     for row in sources)
    x_grid, y_grid = coordinate_grid(config, config.subpixel_sampling)
    expected = sum(flux * np.exp(-0.5 * ((x_grid - xpos)**2 + (y_grid - ypos)**2) / 0.12**2)
                   / (2 * np.pi * 0.12**2) for xpos, ypos, flux in sources)
    expected = expected.reshape(18, 2, 18, 2).mean(axis=(1, 3)) * config.pixel_scale**2
    expected = gaussian_filter(expected, config.psf_fwhm / (2.355 * config.pixel_scale), mode='constant')
    np.testing.assert_allclose(image, expected, rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(image, individual, rtol=1e-14, atol=1e-14)
    np.testing.assert_array_equal(sources, original)
    np.testing.assert_array_equal(render_source_plane_catalog(config, 0.0, np.empty((0, 3)), 0.12),
                                  np.zeros((18, 18)))


def test_source_plane_catalog_produces_lensed_ring():
    from pcat.roman_lens import render_source_plane_catalog

    config = RomanLensConfig(number_side=32, pixel_scale=0.08, psf_fwhm=0.0, subpixel_sampling=2)
    source = np.array([[0.0, 0.0, 100.0]])
    lensed = render_source_plane_catalog(config, 0.8, source, 0.1)
    unlensed = render_source_plane_catalog(config, 0.0, source, 0.1)
    row, column = np.indices(lensed.shape)
    radius = np.hypot(row - 15.5, column - 15.5) * config.pixel_scale
    assert lensed[(radius > 0.7) & (radius < 0.9)].mean() > 10 * lensed[radius < 0.2].mean()
    assert lensed.sum() > unlensed.sum()


@pytest.mark.parametrize('bad_sources', [
    np.array([[0.0, 0.0, -1.0]]), np.array([[0.0, np.nan, 1.0]]),
    np.ma.array([[0.0, 0.0, 1.0]], mask=[[False, True, False]]),
    np.array([[0.0, 0.0, 1.0 + 0j]]),
])
def test_source_plane_catalog_rejects_invalid_components(bad_sources, monkeypatch):
    from unittest.mock import Mock
    from tdpy.numerics import has_masked_or_complex_values
    from pcat import roman_lens

    shared = Mock(wraps=has_masked_or_complex_values)
    monkeypatch.setattr(roman_lens, 'has_masked_or_complex_values', shared)
    with pytest.raises(ValueError):
        roman_lens.render_source_plane_catalog(RomanLensConfig(number_side=16, subpixel_sampling=2), 0.8, bad_sources, 0.1)
    assert shared.call_args_list[0].args[0] is bad_sources
    assert shared.call_count == (1 if has_masked_or_complex_values(bad_sources) else 4)


@pytest.mark.parametrize('field', ['source_components', 'subhalo_components', 'einstein_radius', 'source_sigma'])
@pytest.mark.parametrize('invalid_kind', ['masked', 'complex'])
def test_source_plane_catalog_checks_each_input_in_order(field, invalid_kind, monkeypatch):
    from unittest.mock import Mock
    from tdpy.numerics import has_masked_or_complex_values
    from pcat import roman_lens

    values = {'source_components': np.array([[0., 0., 1.]]),
              'subhalo_components': np.array([[0., 0., 0.1]]),
              'einstein_radius': np.array(0.8), 'source_sigma': np.array(0.1)}
    values[field] = (np.ma.array(values[field], mask=True) if invalid_kind == 'masked'
                     else values[field].astype(complex))
    shared = Mock(wraps=has_masked_or_complex_values)
    monkeypatch.setattr(roman_lens, 'has_masked_or_complex_values', shared)
    with pytest.raises(ValueError, match='unmasked and real'):
        roman_lens.render_source_plane_catalog(
            RomanLensConfig(number_side=16, subpixel_sampling=2), values['einstein_radius'],
            values['source_components'], values['source_sigma'], subhalo_components=values['subhalo_components'])
    checked = list(values.values())[:list(values).index(field) + 1]
    assert len(shared.call_args_list) == len(checked)
    assert all(call.args[0] is value for call, value in zip(shared.call_args_list, checked))


@pytest.mark.parametrize('function_name', ['run_source_plane_catalog', 'run_joint_source_subhalo'])
def test_hst_catalog_likelihood_reuses_poisson_kernel(function_name, monkeypatch):
    from unittest.mock import Mock
    from examples.simulated_hst_strong_lens import simulated_hst_strong_lens as example
    import tdpy.statistics as statistics

    function = getattr(example, function_name)
    original = statistics.positive_rate_poisson_log_kernel
    monkeypatch.setattr(statistics, 'positive_rate_poisson_log_kernel',
                        lambda observed, rate: observed * np.log(rate) - rate)
    expected = function(seed=31, number_steps=60)
    shared = Mock(wraps=original)
    monkeypatch.setattr(statistics, 'positive_rate_poisson_log_kernel', shared)
    actual = function(seed=31, number_steps=60)
    for key in ('observed_counts', 'true_model'):
        np.testing.assert_array_equal(actual[key], expected[key])
    for key in ('component_counts', 'count_trace', 'base_samples', 'log_posterior'):
        np.testing.assert_array_equal(actual['posterior'][key], expected['posterior'][key])
    for actual_catalog, expected_catalog in zip(actual['posterior']['catalog_samples'],
                                                expected['posterior']['catalog_samples'], strict=True):
        np.testing.assert_array_equal(actual_catalog, expected_catalog)
    assert actual['posterior']['proposal_counts'] == expected['posterior']['proposal_counts']
    assert actual['posterior']['acceptance_counts'] == expected['posterior']['acceptance_counts']
    assert shared.call_count > 0
    assert all(np.all(call.args[1] > 0) for call in shared.call_args_list)


def test_synthetic_source_plane_catalog_runs_pcat_deterministically():
    from examples.simulated_hst_strong_lens.simulated_hst_strong_lens import run_source_plane_catalog

    first = run_source_plane_catalog(seed=31, number_steps=500)
    repeated = run_source_plane_catalog(seed=31, number_steps=500)
    np.testing.assert_array_equal(first['observed_counts'], repeated['observed_counts'])
    np.testing.assert_array_equal(first['posterior']['component_counts'], repeated['posterior']['component_counts'])
    assert first['observed_counts'].shape == (18, 18)
    assert first['true_sources'].shape == (2, 3)
    assert len(first['posterior']['catalog_samples']) == 400
    assert set(first['posterior']['proposal_counts']) == {'within', 'birth', 'death'}
    assert np.isfinite(first['posterior']['log_posterior']).all()


def test_source_plane_sampler_seed_does_not_change_synthetic_observation():
    from examples.simulated_hst_strong_lens.simulated_hst_strong_lens import run_source_plane_catalog

    first = run_source_plane_catalog(seed=31, sampler_seed=1, number_steps=500)
    second = run_source_plane_catalog(seed=31, sampler_seed=2, number_steps=500)
    np.testing.assert_array_equal(first['observed_counts'], second['observed_counts'])
    assert not np.array_equal(first['posterior']['count_trace'], second['posterior']['count_trace'])


def test_joint_source_subhalo_example_runs_native_catalog_sampler():
    from examples.simulated_hst_strong_lens.simulated_hst_strong_lens import run_joint_source_subhalo
    from pcat.roman_lens import render_source_plane_catalog

    result = run_joint_source_subhalo(seed=31, number_steps=250)
    expected = render_source_plane_catalog(
        result['config'], result['lens_radius'], result['true_sources'], result['source_sigma'],
        subhalo_components=result['true_subhalos'],
    ) + result['background']
    np.testing.assert_array_equal(result['true_model'], expected)
    np.testing.assert_array_equal(result['observed_counts'], np.random.default_rng(31).poisson(expected))
    assert result['true_sources'].shape == (2, 3)
    assert result['true_subhalos'].shape == (1, 3)
    assert len(result['posterior']['catalog_samples']) == 200
    assert np.isfinite(result['posterior']['log_posterior']).all()
    assert all(catalog.shape[1] == 4 for catalog in result['posterior']['catalog_samples'])
    assert all(np.all((catalog[:, 0] >= 0) & (catalog[:, 0] <= 2))
               for catalog in result['posterior']['catalog_samples'])


def test_joint_catalog_maps_source_and_subhalo_parameters_without_mutation():
    from examples.simulated_hst_strong_lens.simulated_hst_strong_lens import joint_catalog_components

    catalog = np.array([[0.5, 0.1, -0.2, 0.0], [1.5, 0.3, -0.1, 1.0],
                        [0.2, -0.1, 0.2, 1.0]])
    original = catalog.copy()
    sources, subhalos = joint_catalog_components(catalog)
    np.testing.assert_allclose(sources, [[0.1, -0.2, 10.], [-0.1, 0.2, 100.]])
    np.testing.assert_allclose(subhalos, [[0.3, -0.1, 0.15]])
    np.testing.assert_array_equal(catalog, original)
    empty_sources, empty_subhalos = joint_catalog_components(np.empty((0, 4)))
    assert empty_sources.shape == empty_subhalos.shape == (0, 3)


def test_joint_sampler_likelihood_uses_both_populations(monkeypatch):
    import pcat.transdimensional as sampler
    from examples.simulated_hst_strong_lens.simulated_hst_strong_lens import run_joint_source_subhalo
    from pcat.roman_lens import render_source_plane_catalog

    captured = {}

    def capture_likelihood(likelihood, base_bounds, component_bounds, **kwargs):
        captured.update(likelihood=likelihood, base_bounds=base_bounds, component_bounds=component_bounds,
                        options=kwargs)
        return {'catalog_samples': []}

    monkeypatch.setattr(sampler, 'sample_catalog', capture_likelihood)
    result = run_joint_source_subhalo(seed=31, number_steps=250)
    catalog = np.array([[0.5, 0.1, -0.2, 0.5], [1.5, 0.3, -0.1, 0.5]])
    original = catalog.copy()
    model = render_source_plane_catalog(
        result['config'], result['lens_radius'], [[0.1, -0.2, 55.]], result['source_sigma'],
        subhalo_components=[[0.3, -0.1, 0.0775]],
    ) + 2.
    expected = np.sum(result['observed_counts'] * np.log(model) - model)
    assert captured['likelihood'](np.array([2.]), catalog) == pytest.approx(expected)
    assert captured['base_bounds'] == [[0.5, 4.0]]
    assert captured['component_bounds'] == [[0., 2.], [-0.4, 0.4], [-0.4, 0.4], [0., 1.]]
    assert captured['options']['maximum_components'] == 4
    assert captured['options']['count_prior_mean'] == 2.
    np.testing.assert_array_equal(catalog, original)


@pytest.mark.parametrize('catalog', [
    [[2., 0., 0., .5]], [[-0.1, 0., 0., .5]], [[0.5, 0., 0., 1.1]],
    [[0.5, np.nan, 0., .5]], [[0.5, 0., 0.]],
    np.ma.array([[0.5, 0., 0., .5]], mask=[[False, True, False, False]]),
    np.array([[0.5, 0., 0., .5]], dtype=complex),
])
def test_joint_catalog_rejects_invalid_rows(catalog, monkeypatch):
    from unittest.mock import Mock
    from examples.simulated_hst_strong_lens.simulated_hst_strong_lens import joint_catalog_components
    from tdpy import numerics

    shared = Mock(wraps=numerics.has_masked_or_complex_values)
    monkeypatch.setattr(numerics, 'has_masked_or_complex_values', shared)
    with pytest.raises(ValueError, match='Joint catalog'):
        joint_catalog_components(catalog)
    assert shared.call_args.args[0] is catalog
    shared.assert_called_once()


def test_joint_source_subhalo_sampler_seed_keeps_observations_fixed():
    from examples.simulated_hst_strong_lens.simulated_hst_strong_lens import run_joint_source_subhalo

    first = run_joint_source_subhalo(seed=31, sampler_seed=1, number_steps=250)
    second = run_joint_source_subhalo(seed=31, sampler_seed=2, number_steps=250)
    np.testing.assert_array_equal(first['observed_counts'], second['observed_counts'])
    assert not np.array_equal(first['posterior']['count_trace'], second['posterior']['count_trace'])


def test_joint_source_subhalo_chains_report_shared_data_and_aggregate_statistics():
    from examples.simulated_hst_strong_lens.simulated_hst_strong_lens import run_joint_source_subhalo_chains
    from pcat.diagnostics import gelman_rubin

    result = run_joint_source_subhalo_chains(seed=31, sampler_seeds=(1, 2), number_steps=250)
    assert result['sampler_seeds'] == (1, 2)
    assert len(result['chains']) == 2
    np.testing.assert_array_equal(result['chains'][0]['observed_counts'], result['chains'][1]['observed_counts'])
    for index, fit in enumerate(result['chains']):
        catalogs = fit['posterior']['catalog_samples']
        np.testing.assert_array_equal(result['source_counts'][:, index],
                                      [np.count_nonzero(catalog[:, 0] < 1) for catalog in catalogs])
        np.testing.assert_array_equal(result['subhalo_counts'][:, index],
                                      [np.count_nonzero(catalog[:, 0] >= 1) for catalog in catalogs])
        np.testing.assert_allclose(result['source_flux'][:, index],
                                   [np.sum(10. + 90. * catalog[catalog[:, 0] < 1, 3]) for catalog in catalogs])
        np.testing.assert_allclose(result['subhalo_strength'][:, index],
                                   [np.sum(.005 + .145 * catalog[catalog[:, 0] >= 1, 3]) for catalog in catalogs])
        np.testing.assert_array_equal(result['background'][:, index], fit['posterior']['base_samples'][:, 0])
    for name in ('source_counts', 'subhalo_counts', 'source_flux', 'subhalo_strength', 'background'):
        np.testing.assert_equal(result['rhat'][name], gelman_rubin(result[name]))


@pytest.mark.parametrize('seeds', [(), (1,), (1, 1), (False, 1), (-1, 2)])
def test_joint_source_subhalo_chains_reject_invalid_seeds_before_sampling(seeds, monkeypatch):
    from examples.simulated_hst_strong_lens import simulated_hst_strong_lens as example

    monkeypatch.setattr(example, 'run_joint_source_subhalo', lambda **kwargs: pytest.fail('Sampling started'))
    with pytest.raises(ValueError, match='sampler_seeds'):
        example.run_joint_source_subhalo_chains(sampler_seeds=seeds)


def test_joint_source_subhalo_notebook_runs_in_fresh_kernel(tmp_path):
    import sys
    from pathlib import Path
    from jupyter_client import KernelManager
    from jupyter_client.kernelspec import KernelSpec

    nbformat = pytest.importorskip('nbformat')
    nbclient = pytest.importorskip('nbclient')
    path = (Path(__file__).resolve().parents[1] / 'examples' / 'simulated_hst_strong_lens'
            / 'simulated_hst_strong_lens.ipynb')
    original = path.read_bytes()
    notebook = nbformat.reads(original.decode('utf-8'), as_version=4)
    nbformat.validate(notebook)
    for cell in notebook.cells:
        assert cell.metadata['id'] == cell.id
        assert cell.metadata['language'] == ('python' if cell.cell_type == 'code' else 'markdown')
    cell, = [cell for cell in notebook.cells if cell.source.startswith('run_joint_catalog = False')]
    assert not cell.outputs
    source = cell.source.replace('run_joint_catalog = False', 'run_joint_catalog = True')
    source = source.replace('number_steps=120000', 'number_steps=250')
    source += '''
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from pcat.diagnostics import gelman_rubin
assert source_counts.shape == subhalo_counts.shape == (200, 4)
for index, chain in enumerate(fits):
    np.testing.assert_array_equal(source_counts[:, index],
        [np.count_nonzero(catalog[:, 0] < 1) for catalog in chain['posterior']['catalog_samples']])
    np.testing.assert_array_equal(subhalo_counts[:, index],
        [np.count_nonzero(catalog[:, 0] >= 1) for catalog in chain['posterior']['catalog_samples']])
np.testing.assert_equal(source_rhat, gelman_rubin(source_counts))
np.testing.assert_equal(subhalo_rhat, gelman_rubin(subhalo_counts))
for name in ('source_counts', 'subhalo_counts', 'source_flux', 'subhalo_strength', 'background'):
    np.testing.assert_equal(comparison['rhat'][name], gelman_rubin(comparison[name]))
np.testing.assert_array_equal(axes[0, 0].images[0].get_array(), fit['observed_counts'])
np.testing.assert_array_equal(axes[0, 1].images[0].get_array(), model)
for axis, counts in ((axes[1, 0], source_counts), (axes[1, 1], subhalo_counts)):
    assert ':' not in axis.get_title()
    for index, line in enumerate(axis.lines[:4]):
        np.testing.assert_array_equal(line.get_ydata(), np.bincount(counts[:, index], minlength=5) / counts.shape[0])
canvas = FigureCanvasAgg(figure)
canvas.draw()
legend = figure.legends[0].get_window_extent(canvas.get_renderer())
for axis in axes.flat:
    assert not legend.overlaps(axis.get_tightbbox(canvas.get_renderer()))
for axis in axes[1]:
    for left, right in zip(axis.lines[:3], axis.lines[1:4]):
        left_x = axis.transData.transform((left.get_xdata()[0], 0))[0]
        right_x = axis.transData.transform((right.get_xdata()[0], 0))[0]
        minimum = (left.get_markersize() + right.get_markersize()) * figure.dpi / 144.
        assert right_x - left_x > minimum
'''
    scratch = nbformat.v4.new_notebook(cells=[nbformat.v4.new_code_cell(source)])
    manager = KernelManager(kernel_name='python3')
    manager._kernel_spec = KernelSpec(argv=[sys.executable, '-m', 'ipykernel_launcher', '-f', '{connection_file}'],
                                      display_name='Test Python', language='python')
    nbclient.NotebookClient(scratch, km=manager, timeout=120,
                            resources={'metadata': {'path': str(tmp_path)}}).execute()
    assert sum('image/png' in output.get('data', {}) for output in scratch.cells[0].outputs) == 1
    assert path.read_bytes() == original


def test_source_plane_chains_share_data_and_report_count_changes():
    from examples.simulated_hst_strong_lens.simulated_hst_strong_lens import run_source_plane_chains
    from pcat.diagnostics import gelman_rubin

    result = run_source_plane_chains(seed=31, sampler_seeds=(31, 32), number_steps=500)
    assert len(result['chains']) == 2
    np.testing.assert_array_equal(result['chains'][0]['observed_counts'], result['chains'][1]['observed_counts'])
    for chain, changes in zip(result['chains'], result['count_changes']):
        assert changes == np.count_nonzero(np.diff(chain['posterior']['component_counts']))
    counts = np.column_stack([chain['posterior']['component_counts'] for chain in result['chains']])
    np.testing.assert_equal(result['count_rhat'], gelman_rubin(counts))


@pytest.mark.parametrize('seeds', [(), (1,), (1, 1), (False, 1), (-1, 2)])
def test_source_plane_chains_reject_invalid_seeds_before_sampling(seeds, monkeypatch):
    from examples.simulated_hst_strong_lens import simulated_hst_strong_lens as example

    monkeypatch.setattr(example, 'run_source_plane_catalog', lambda **kwargs: pytest.fail('sampling was reached'))
    with pytest.raises(ValueError, match='sampler_seeds'):
        example.run_source_plane_chains(sampler_seeds=seeds)


@pytest.mark.parametrize('grid_size', [1, 3, 5])
def test_source_plane_birth_proposal_reuses_midpoints(grid_size, monkeypatch):
    from unittest.mock import Mock
    from examples.simulated_hst_strong_lens.simulated_hst_strong_lens import source_plane_birth_proposal
    from tdpy import numerics

    config = RomanLensConfig(number_side=8, pixel_scale=0.1, psf_fwhm=0.15, subpixel_sampling=2)
    observed = np.full((8, 8), 2.)
    original = observed.copy()
    midpoint = numerics.arithmetic_midpoint
    monkeypatch.setattr(numerics, 'arithmetic_midpoint', lambda lower, upper, *, divide: (lower + upper) / 2)
    old_draw, old_density = source_plane_birth_proposal(config, 0.25, 0.08, observed, grid_size=grid_size)
    shared = Mock(wraps=midpoint)
    monkeypatch.setattr(numerics, 'arithmetic_midpoint', shared)
    draw, log_density = source_plane_birth_proposal(config, 0.25, 0.08, observed, grid_size=grid_size)
    edges = np.linspace(-0.25, 0.25, grid_size + 1)
    shared.assert_called_once()
    np.testing.assert_array_equal(shared.call_args.args[0], edges[:-1])
    np.testing.assert_array_equal(shared.call_args.args[1], edges[1:])
    assert shared.call_args.kwargs == {'divide': True}
    old_rng, rng = np.random.default_rng(42), np.random.default_rng(42)
    base, catalog = np.array([2.]), np.empty((0, 3))
    for _ in range(10):
        expected = old_draw(base, catalog, old_rng)
        actual = draw(base, catalog, rng)
        np.testing.assert_array_equal(actual, expected)
        assert log_density(base, catalog, actual) == old_density(base, catalog, expected)
    assert rng.random() == old_rng.random()
    np.testing.assert_array_equal(observed, original)


def test_source_plane_birth_proposal_has_normalized_matching_density():
    from examples.simulated_hst_strong_lens.simulated_hst_strong_lens import source_plane_birth_proposal

    config = RomanLensConfig(number_side=18, pixel_scale=0.1, psf_fwhm=0.15, subpixel_sampling=2)
    observed = np.full((18, 18), 2)
    draw, log_density = source_plane_birth_proposal(config, 0.6, 0.08, observed, grid_size=5)
    base = np.array([2.0])
    catalog = np.empty((0, 3))
    edges = np.linspace(-0.25, 0.25, 6)
    midpoint = (edges[:-1] + edges[1:]) / 2
    cell_volume = (edges[1] - edges[0])**2 * 90.0
    integral = sum(np.exp(log_density(base, catalog, np.array([xpos, ypos, 55.0]))) * cell_volume
                   for ypos in midpoint for xpos in midpoint)
    assert integral == pytest.approx(1.0, rel=1e-14)
    generator = np.random.default_rng(42)
    for _ in range(20):
        proposal = draw(base, catalog, generator)
        assert np.all(proposal >= [-0.25, -0.25, 10.0])
        assert np.all(proposal <= [0.25, 0.25, 100.0])
        assert np.isfinite(log_density(base, catalog, proposal))


def test_source_plane_birth_proposal_preserves_known_count_prior():
    from examples.simulated_hst_strong_lens.simulated_hst_strong_lens import source_plane_birth_proposal
    from pcat.transdimensional import sample_catalog

    config = RomanLensConfig(number_side=8, pixel_scale=0.1, psf_fwhm=0.15, subpixel_sampling=2)
    draw, log_density = source_plane_birth_proposal(config, 0.25, 0.08, np.full((8, 8), 2), grid_size=3)
    result = sample_catalog(
        lambda base, catalog: 0.0, [[1.9, 2.1]], [[-0.25, 0.25], [-0.25, 0.25], [10.0, 100.0]],
        maximum_components=2, count_prior_mean=1.0, number_steps=30000, burn_steps=5000,
        thinning=1, seed=7, initial_base=[2.0], draw_component=draw, log_component_density=log_density,
    )
    actual = np.bincount(result['component_counts'], minlength=3) / len(result['component_counts'])
    np.testing.assert_allclose(actual, [0.4, 0.4, 0.2], atol=0.035, rtol=0.0)


@pytest.mark.parametrize('bad_observed', [
    np.ma.array(np.ones((8, 8)), mask=np.eye(8, dtype=bool)),
    np.ones((8, 8), dtype=complex),
])
def test_source_plane_birth_proposal_rejects_masked_or_complex_data(bad_observed, monkeypatch):
    from unittest.mock import Mock
    from examples.simulated_hst_strong_lens.simulated_hst_strong_lens import source_plane_birth_proposal
    from tdpy import numerics

    shared = Mock(wraps=numerics.has_masked_or_complex_values)
    monkeypatch.setattr(numerics, 'has_masked_or_complex_values', shared)
    config = RomanLensConfig(number_side=8, pixel_scale=0.1, psf_fwhm=0.15, subpixel_sampling=2)
    with pytest.raises(ValueError, match='unmasked real'):
        source_plane_birth_proposal(config, 0.25, 0.08, bad_observed, grid_size=3)
    assert shared.call_args.args[0] is bad_observed
    shared.assert_called_once()


def test_source_plane_guided_and_uniform_runs_use_same_synthetic_image():
    from examples.simulated_hst_strong_lens.simulated_hst_strong_lens import run_source_plane_catalog

    uniform = run_source_plane_catalog(seed=31, sampler_seed=31, number_steps=500)
    guided = run_source_plane_catalog(seed=31, sampler_seed=31, number_steps=500, guided_births=True)
    np.testing.assert_array_equal(uniform['observed_counts'], guided['observed_counts'])
    assert guided['posterior']['proposal_counts']['birth'] > 0
    assert np.isfinite(guided['posterior']['log_posterior']).all()


@pytest.mark.parametrize('sampling', [1, 2])
@pytest.mark.parametrize('elliptical_psf', [False, True])
def test_render_lens_reuses_elliptical_gaussian_without_changing_image(sampling, elliptical_psf, monkeypatch):
    from unittest.mock import Mock
    import pcat.roman_lens as roman_lens
    from tdpy.gaussian import elliptical_gaussian_peak

    config = RomanLensConfig(number_side=20, pixel_scale=0.1, psf_fwhm=0.2,
                             psf_fwhm_minor=0.12 if elliptical_psf else None,
                             psf_angle=0.4, subpixel_sampling=sampling)
    parameters = (0.9, 0.06, -0.04, 0.12, 0.7, 0.35)
    assert roman_lens.elliptical_gaussian_peak is elliptical_gaussian_peak
    monkeypatch.setattr(roman_lens, 'elliptical_gaussian_peak',
                        lambda xpos, ypos, width_x, width_y:
                        np.exp(-0.5 * ((xpos / width_x)**2 + (ypos / width_y)**2)))
    expected = render_lens(config, *parameters)
    shared = Mock(wraps=elliptical_gaussian_peak)
    monkeypatch.setattr(roman_lens, 'elliptical_gaussian_peak', shared)

    actual = render_lens(config, *parameters)

    np.testing.assert_array_equal(actual, expected)
    assert actual.dtype == expected.dtype
    assert shared.call_count == (2 if elliptical_psf else 1)


def test_elliptical_psf_render_preserves_flux_and_uses_orientation():
    circular_config = RomanLensConfig(
        number_side=64, pixel_scale=0.08, psf_fwhm=0.16, source_counts=1.0
    )
    elliptical_config = RomanLensConfig(
        number_side=64,
        pixel_scale=0.08,
        psf_fwhm=0.16,
        psf_fwhm_minor=0.10,
        psf_angle=np.pi / 4,
        source_counts=1.0,
    )
    parameters = (1.2, 0.0, 0.0, 0.12, 0.65, 0.3)

    circular = render_lens(circular_config, *parameters)
    elliptical = render_lens(elliptical_config, *parameters)

    assert np.isclose(elliptical.sum(), circular.sum(), rtol=1e-3)
    assert not np.allclose(elliptical, circular)


@pytest.mark.parametrize('masked_input', ['none', 'observed', 'variance'])
@pytest.mark.parametrize('model_kind', ['finite', 'nonfinite', 'masked', 'nonfinite_excluded', 'masked_excluded'])
def test_gaussian_lens_likelihood_reuses_paired_finite_mask(masked_input, model_kind, monkeypatch):
    from unittest.mock import Mock
    import pcat.roman_lens as roman_lens
    from tdpy.statistics import finite_pair_mask

    observed = np.array([[10., 12., np.nan], [8., 4., 6.]])
    variance = np.array([[4., 1., 2.], [0., np.inf, 9.]])
    if masked_input == 'observed':
        observed = np.ma.array(observed, mask=[[False, True, False], [False, False, False]])
    elif masked_input == 'variance':
        variance = np.ma.array(variance, mask=[[False, True, False], [False, False, False]])
    model = np.array([[9., 10., 0.], [0., 0., 3.]])
    if model_kind == 'nonfinite':
        model[0, 0] = np.nan
    elif model_kind == 'masked':
        model = np.ma.array(model, mask=[[True, False, False], [False, False, False]])
    elif model_kind == 'nonfinite_excluded':
        model[0, 2] = np.nan
    elif model_kind == 'masked_excluded':
        model = np.ma.array(model, mask=[[False, False, True], [False, False, False]])
    originals = [array.copy() for array in (observed, variance, model)]
    valid = np.ma.filled(np.isfinite(observed) & np.isfinite(variance) & (variance > 0.0), False)
    if model_kind in ('finite', 'nonfinite_excluded', 'masked_excluded'):
        residual = observed - model
        expected = float(-0.5 * np.sum(residual[valid]**2 / variance[valid] + np.log(variance[valid])))
    else:
        expected = -np.inf
    state = SimpleNamespace(lens_config=None, lens_observed_image=observed, lens_variance=variance,
                            lens_source_size=None, lens_source_axis_ratio=None, lens_source_angle=None)
    monkeypatch.setattr(roman_lens, 'render_lens_counts', lambda *args: model)
    assert roman_lens.finite_pair_mask is finite_pair_mask
    shared = Mock(wraps=finite_pair_mask)
    monkeypatch.setattr(roman_lens, 'finite_pair_mask', shared)

    actual = roman_lens.gaussian_lens_log_likelihood(state, 'fitt', np.array([]))

    assert actual == expected
    shared.assert_called_once()
    assert shared.call_args.args[0] is observed and shared.call_args.args[1] is variance
    for array, original in zip((observed, variance, model), originals):
        np.testing.assert_equal(array, original)
        np.testing.assert_array_equal(np.ma.getmaskarray(array), np.ma.getmaskarray(original))


@pytest.mark.parametrize('invalid', ['observed', 'variance', 'masked'])
def test_gaussian_lens_likelihood_rejects_images_without_usable_pixels(invalid, monkeypatch):
    import pcat.roman_lens as roman_lens

    observed = np.ones((2, 2))
    variance = np.ones((2, 2))
    if invalid == 'observed':
        observed[:] = np.nan
    elif invalid == 'variance':
        variance[:] = 0.
    else:
        observed = np.ma.masked_all((2, 2))
    state = SimpleNamespace(lens_config=None, lens_observed_image=observed, lens_variance=variance,
                            lens_source_size=None, lens_source_axis_ratio=None, lens_source_angle=None)
    monkeypatch.setattr(roman_lens, 'render_lens_counts', lambda *args: np.ones((2, 2)))
    with pytest.raises(ValueError, match='at least one usable pixel'):
        roman_lens.gaussian_lens_log_likelihood(state, 'fitt', np.array([]))


def test_gaussian_lens_likelihood_uses_variance_and_ignores_invalid_pixels():
    config = RomanLensConfig(number_side=24, background=0.0)
    true_parameters = np.array((0.9, 0.04, -0.03))  # [arcsec]
    image = render_lens_counts(config, true_parameters, 0.1, 0.8, 0.2)
    variance = np.full_like(image, 4.0)  # [nJy^2 pixel^-2]
    variance[0, 0] = np.nan
    state = SimpleNamespace(
        lens_config=config,
        lens_observed_image=image,
        lens_variance=variance,
        lens_source_size=0.1,
        lens_source_axis_ratio=0.8,
        lens_source_angle=0.2,
    )

    assert gaussian_lens_log_likelihood(state, "fitt", true_parameters) > gaussian_lens_log_likelihood(
        state, "fitt", np.array((1.2, 0.04, -0.03))
    )


def test_injected_perturber_raises_catalog_probability():
    config = RomanLensConfig(number_side=21, source_counts=2.0e5, number_candidates=1)
    parameters = (config, 0.8, 0.05, -0.03, 0.09, 0.7, 0.4)
    macro = render_lens(*parameters)
    perturbed = render_lens(*parameters, subhalo=(0.8, 0.0, 0.03))
    variance = perturbed + config.background + config.read_noise**2
    template = (perturbed - macro)[None, :, :]
    null_probability = infer_catalog_probability(macro + config.background, macro + config.background, template, variance)[0]
    perturbed_probability = infer_catalog_probability(perturbed + config.background, macro + config.background, template, variance)[0]

    assert np.isfinite(perturbed_probability)
    assert perturbed_probability > null_probability


@pytest.mark.parametrize('signal', [-4.0, 0.0, 1.0, 10.0, 1e4])
def test_catalog_probability_preserves_penalties_amplitude_and_clipping(signal):
    data = np.full((2, 2), signal)
    templates = np.stack((np.ones((2, 2)), np.eye(2)))
    amplitude = max(signal, 0.0)
    log_odds = 0.5 * (4.0 * amplitude**2 - 3.0 * np.log(4.0) - 2.0 * np.log(2.0))
    expected = 1.0 / (1.0 + np.exp(-np.clip(log_odds, -40.0, 40.0)))

    probability, best_index, fitted_amplitude = infer_catalog_probability(
        data, np.zeros_like(data), templates, np.ones_like(data),
    )

    assert type(probability) is float
    assert probability == pytest.approx(expected, rel=1e-14)
    assert best_index == 0
    assert fitted_amplitude == amplitude


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_catalog_probability_reuses_weighted_sums(dtype, monkeypatch):
    from unittest.mock import Mock
    import pcat.roman_lens as lens
    from tdpy.statistics import sum_of_products

    data = np.array([[1., 4.], [3., 6.]], dtype=dtype)
    macro = np.array([[1., 2.], [4., 5.]], dtype=dtype)
    templates = np.array([[[0., 0.], [0., 0.]], [[1., .5], [.25, 2.]]], dtype=dtype)
    variance = np.array([[1., 2.], [3., 4.]], dtype=dtype)
    originals = [value.copy() for value in (data, macro, templates, variance)]
    assert lens.sum_of_products is sum_of_products
    monkeypatch.setattr(lens, 'sum_of_products', lambda first, second, *, axis: np.sum(first * second, axis=axis))
    expected = lens.infer_catalog_probability(data, macro, templates, variance)
    shared = Mock(wraps=sum_of_products)
    monkeypatch.setattr(lens, 'sum_of_products', shared)
    actual = lens.infer_catalog_probability(data, macro, templates, variance)
    assert actual == expected
    assert all(type(result) is type(reference) for result, reference in zip(actual, expected))
    assert shared.call_count == 2
    weighted_templates = templates / variance
    np.testing.assert_array_equal(shared.call_args_list[0].args[0], templates)
    np.testing.assert_array_equal(shared.call_args_list[1].args[0], data - macro)
    for call in shared.call_args_list:
        np.testing.assert_array_equal(call.args[1], weighted_templates)
        assert call.kwargs == {'axis': (1, 2)}
    for value, original in zip((data, macro, templates, variance), originals):
        np.testing.assert_equal(value, original)


def test_zero_information_template_has_finite_catalog_probability():
    data = np.ones((5, 5))
    templates = np.zeros((1, 5, 5))

    probability, best_index, amplitude = infer_catalog_probability(
        data, data, templates, np.ones_like(data)
    )

    assert np.isfinite(probability)
    assert probability < 0.5
    assert best_index == 0
    assert amplitude == 0.0


@pytest.mark.parametrize('seed', [0, 814])
def test_population_reuses_product_reductions_without_changing_results(seed, monkeypatch):
    from unittest.mock import Mock
    import pcat.roman_lens as roman_lens
    from tdpy.statistics import sum_of_products

    config = RomanLensConfig(number_side=9, number_candidates=2, subpixel_sampling=2)
    monkeypatch.setattr(roman_lens, 'sum_of_products',
                        lambda first, second, *, axis: np.sum(first * second, axis=axis))
    expected_records, expected_examples = roman_lens.simulate_population(4, seed=seed, config=config)
    shared = Mock(wraps=sum_of_products)
    monkeypatch.setattr(roman_lens, 'sum_of_products', shared)
    actual_records, actual_examples = roman_lens.simulate_population(4, seed=seed, config=config)
    assert actual_records == expected_records
    assert actual_examples.keys() == expected_examples.keys()
    for name in actual_examples:
        np.testing.assert_array_equal(actual_examples[name], expected_examples[name])
        assert actual_examples[name].dtype == expected_examples[name].dtype
    assert shared.call_count == 8
    assert all(call.kwargs == {'axis': (1, 2)} for call in shared.call_args_list)


@pytest.mark.parametrize('seed', [0, 814])
def test_population_reuses_variance_weighted_residual_sum(seed, monkeypatch):
    from unittest.mock import Mock
    import pcat.roman_lens as roman_lens
    from tdpy.statistics import sum_squared_residuals_over_variance

    assert roman_lens.sum_squared_residuals_over_variance is sum_squared_residuals_over_variance
    config = RomanLensConfig(number_side=9, number_candidates=2, subpixel_sampling=2)
    monkeypatch.setattr(roman_lens, 'sum_squared_residuals_over_variance',
                        lambda residual, variance: np.sum(residual ** 2 / variance))
    expected_records, expected_examples = roman_lens.simulate_population(4, seed=seed, config=config)
    shared = Mock(wraps=sum_squared_residuals_over_variance)
    monkeypatch.setattr(roman_lens, 'sum_squared_residuals_over_variance', shared)
    actual_records, actual_examples = roman_lens.simulate_population(4, seed=seed, config=config)
    assert actual_records == expected_records
    assert actual_examples.keys() == expected_examples.keys()
    for name in actual_examples:
        np.testing.assert_array_equal(actual_examples[name], expected_examples[name])
        assert actual_examples[name].dtype == expected_examples[name].dtype
    assert shared.call_count == 4
    for call in shared.call_args_list:
        assert not call.kwargs
        assert call.args[0].shape == call.args[1].shape == (9, 9)
        assert np.all(call.args[1] > 0)


def test_population_records_generated_scene_diagnostics():
    records, examples = simulate_population(number_lenses=4, seed=814)
    summary = summarize_population(records)

    assert records[0]["injected_signal_to_noise"] > 0.0
    assert records[-1]["injected_signal_to_noise"] == 0.0
    assert 0.6 <= records[0]["macro_einstein_radius_arcsec"] <= 1.2
    assert 0.06 <= records[0]["source_size_arcsec"] <= 0.14
    assert examples["lens_0_data"].shape == (31, 31)
    assert examples["lens_0_macro"].shape == (31, 31)
    assert np.any(examples["lens_0_residual"] != 0.0)
    assert summary["true_positive_rate_lower"] <= summary["true_positive_rate"]
    assert summary["true_positive_rate"] <= summary["true_positive_rate_upper"]
    assert summary["false_positive_rate_lower"] <= summary["false_positive_rate"]
    assert summary["false_positive_rate"] <= summary["false_positive_rate_upper"]


def test_population_threshold_controls_detection_rates():
    records, _ = simulate_population(number_lenses=20, seed=814)
    permissive = summarize_population(records, detection_threshold=0.1)
    conservative = summarize_population(records, detection_threshold=0.9)

    assert permissive["true_positive_rate"] >= conservative["true_positive_rate"]
    assert permissive["false_positive_rate"] >= conservative["false_positive_rate"]


def test_population_rejects_invalid_detection_threshold():
    records, _ = simulate_population(number_lenses=4, seed=814)

    with pytest.raises(ValueError, match="between zero and one"):
        summarize_population(records, detection_threshold=1.1)


@pytest.mark.parametrize('threshold', [
    np.complex128(0.5 + 0.1j), 0.5 + 0.0j, np.array([0.5]), np.array([[0.5]]),
    [0.5], '0.5', None, np.ma.masked, np.ma.array(0.5, mask=True),
    np.nan, np.inf, -np.inf, -0.1, 1.1,
])
@pytest.mark.parametrize('plot', [False, True])
def test_population_rejects_nonreal_or_nonscalar_thresholds_before_rendering(tmp_path, monkeypatch, threshold, plot):
    import warnings
    from unittest.mock import Mock
    from matplotlib import pyplot as plt
    from pcat.plotting import plot_detection_diagnostic

    render = Mock(side_effect=AssertionError('Invalid threshold reached figure creation'))
    monkeypatch.setattr(plt, 'subplots', render)
    records = [dict(has_subhalo=True, posterior_one=0.5, injected_index=0, recovered_index=0,
                    injected_signal_to_noise=5.0),
               dict(has_subhalo=False, posterior_one=0.1, injected_index=-1, recovered_index=0,
                    injected_signal_to_noise=0.0)]
    with warnings.catch_warnings(), np.errstate(all='raise'), pytest.raises(ValueError, match='detection_threshold'):
        warnings.simplefilter('error')
        if plot:
            plot_detection_diagnostic(records, tmp_path / 'bad_scalar_threshold.png', detection_threshold=threshold)
        else:
            summarize_population(records, detection_threshold=threshold)
    render.assert_not_called()
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize('threshold', [0, 1, False, True, np.float32(0.5), np.float64(0.5),
                                     np.array(0.5), np.ma.array(0.5, mask=False)])
def test_population_preserves_real_scalar_thresholds(threshold):
    import warnings

    records = [dict(has_subhalo=True, posterior_one=0.5, injected_index=0, recovered_index=0),
               dict(has_subhalo=False, posterior_one=0.1, injected_index=-1, recovered_index=0)]
    expected = summarize_population(records, detection_threshold=float(threshold))
    originals = [record.copy() for record in records]
    with warnings.catch_warnings(), np.errstate(all='raise'):
        warnings.simplefilter('error')
        assert summarize_population(records, detection_threshold=threshold) == expected
    assert records == originals


def test_population_requires_injected_and_null_cohorts():
    with pytest.raises(ValueError, match="injected and null"):
        simulate_population(number_lenses=1)


@pytest.mark.parametrize('bad_probability', [
    np.nan, np.inf, -np.inf, -0.01, 1.01, np.ma.masked,
    np.ma.array(0.5, mask=True), np.array([0.5]),
    0.5 + 0.0j, np.complex64(0.5 + 0.1j), np.complex128(0.5 + 0.1j),
    np.complex128(0.5 + 0.0j), np.array(0.5 + 0.0j), np.ma.array(0.5 + 0.1j, mask=False),
])
@pytest.mark.parametrize('record_index', [0, 1])
def test_population_summary_rejects_invalid_probabilities(bad_probability, record_index):
    import warnings

    records = [dict(has_subhalo=True, posterior_one=0.9, injected_index=0, recovered_index=0),
               dict(has_subhalo=False, posterior_one=0.1, injected_index=-1, recovered_index=0)]
    records[record_index]['posterior_one'] = bad_probability
    with warnings.catch_warnings(), np.errstate(all='raise'), pytest.raises(ValueError, match='Posterior probabilities'):
        warnings.simplefilter('error')
        summarize_population(records)


@pytest.mark.parametrize('threshold', [0.0, 0.5, 1.0])
@pytest.mark.parametrize('container', ['numeric', 'unmasked', 'string'])
def test_population_summary_preserves_probability_boundaries(threshold, container):
    from pcat.diagnostics import binomial_wilson_interval

    values = [0.0, 0.5, 1.0]
    if container == 'unmasked':
        probabilities = [np.ma.array(value, mask=False) for value in values]
    elif container == 'string':
        probabilities = [str(value) for value in values]
    else:
        probabilities = values
    records = [dict(has_subhalo=truth, posterior_one=value, injected_index=0 if truth else -1, recovered_index=0)
               for truth in (True, False) for value in probabilities]
    originals = [record.copy() for record in records]
    summary = summarize_population(records, detection_threshold=threshold)
    detections = sum(value >= threshold for value in values)
    lower, upper = binomial_wilson_interval(detections, 3)

    assert summary['number_lenses'] == 6
    assert summary['number_injected'] == 3
    assert summary['localization_rate'] == 1.0
    for cohort in ('true_positive', 'false_positive'):
        assert summary[f'{cohort}_rate'] == detections / 3
        assert summary[f'{cohort}_rate_lower'] == lower
        assert summary[f'{cohort}_rate_upper'] == upper
    assert summary['mean_posterior_injected'] == summary['mean_posterior_null'] == 0.5
    assert records == originals


@pytest.mark.parametrize('bad_probability', [np.ma.masked, np.complex128(0.9 + 0.4j), 0.9 + 0.0j])
def test_population_plot_validates_probabilities_before_conversion_or_rendering(tmp_path, monkeypatch, bad_probability):
    import warnings
    from unittest.mock import Mock
    from matplotlib import pyplot as plt
    from pcat.plotting import plot_detection_diagnostic

    render = Mock(side_effect=AssertionError('Invalid probability reached figure creation'))
    monkeypatch.setattr(plt, 'subplots', render)
    records = [dict(has_subhalo=True, posterior_one=bad_probability, injected_index=0, recovered_index=0),
               dict(has_subhalo=False, posterior_one=0.1, injected_index=-1, recovered_index=0)]
    for record, signal_to_noise in zip(records, (5.0, 0.0)):
        record['injected_signal_to_noise'] = signal_to_noise
    with warnings.catch_warnings(), pytest.raises(ValueError, match='Posterior probabilities'):
        warnings.simplefilter('error')
        plot_detection_diagnostic(records, tmp_path / 'invalid_probability.png')
    render.assert_not_called()
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize('bad_truth', [
    'False', 'True', '0', '1', None, np.nan, np.inf, -np.inf,
    -1, 2, 0.5, 1.0 + 0.0j, np.ma.masked,
    np.ma.array(False, mask=True), np.array([True]),
])
@pytest.mark.parametrize('record_index', [0, 1])
def test_population_summary_rejects_invalid_truth_flags(bad_truth, record_index):
    import warnings

    records = [dict(has_subhalo=True, posterior_one=0.9, injected_index=0, recovered_index=0),
               dict(has_subhalo=False, posterior_one=0.1, injected_index=-1, recovered_index=0)]
    records[record_index]['has_subhalo'] = bad_truth
    with warnings.catch_warnings(), np.errstate(all='raise'), pytest.raises(ValueError, match='has_subhalo'):
        warnings.simplefilter('error')
        summarize_population(records)


@pytest.mark.parametrize('truth_flags', [
    (True, False), (np.bool_(True), np.bool_(False)), (1, 0), (1.0, 0.0),
    (np.int64(1), np.uint8(0)), (np.float32(1.0), np.float64(0.0)),
    (np.array(1), np.array(0)),
    (np.ma.array(True, mask=False), np.ma.array(False, mask=False)),
])
def test_population_summary_preserves_binary_truth_flags(truth_flags):
    records = [dict(has_subhalo=True, posterior_one=0.9, injected_index=0, recovered_index=0),
               dict(has_subhalo=False, posterior_one=0.1, injected_index=-1, recovered_index=0)]
    expected = summarize_population(records)
    for record, flag in zip(records, truth_flags):
        record['has_subhalo'] = flag
    originals = [record.copy() for record in records]
    assert summarize_population(records) == expected
    assert records == originals


@pytest.mark.parametrize('bad_truth', ['False', np.nan, np.ma.masked])
def test_population_plot_validates_truth_flags_before_conversion_or_rendering(tmp_path, monkeypatch, bad_truth):
    import warnings
    from unittest.mock import Mock
    from matplotlib import pyplot as plt
    from pcat.plotting import plot_detection_diagnostic

    render = Mock(side_effect=AssertionError('Invalid truth flag reached figure creation'))
    monkeypatch.setattr(plt, 'subplots', render)
    records = [dict(has_subhalo=bad_truth, posterior_one=0.9, injected_index=0, recovered_index=0,
                    injected_signal_to_noise=5.0),
               dict(has_subhalo=False, posterior_one=0.1, injected_index=-1, recovered_index=0,
                    injected_signal_to_noise=0.0)]
    with warnings.catch_warnings(), pytest.raises(ValueError, match='has_subhalo'):
        warnings.simplefilter('error')
        plot_detection_diagnostic(records, tmp_path / 'invalid_truth.png')
    render.assert_not_called()
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize('bad_index', [
    0.1, -0.1, 0.9, np.nan, np.inf, -np.inf, np.ma.masked,
    np.ma.array(0, mask=True), np.array([0]), 1.0 + 0.0j, None,
])
@pytest.mark.parametrize('field', ['injected_index', 'recovered_index'])
@pytest.mark.parametrize('record_index', [0, 1])
def test_population_summary_rejects_invalid_localization_indices(bad_index, field, record_index):
    import warnings

    records = [dict(has_subhalo=True, posterior_one=0.9, injected_index=0, recovered_index=0),
               dict(has_subhalo=False, posterior_one=0.1, injected_index=-1, recovered_index=0)]
    records[record_index][field] = bad_index
    with warnings.catch_warnings(), np.errstate(all='raise'), pytest.raises(ValueError, match=field):
        warnings.simplefilter('error')
        summarize_population(records)


@pytest.mark.parametrize('convert', [int, float, str, np.asarray, np.int64,
                                    lambda value: np.ma.array(value, mask=False)])
def test_population_summary_preserves_exact_localization_indices(convert):
    records = [dict(has_subhalo=True, posterior_one=0.9, injected_index=0, recovered_index=0),
               dict(has_subhalo=True, posterior_one=0.8, injected_index=1, recovered_index=0),
               dict(has_subhalo=False, posterior_one=0.1, injected_index=-1, recovered_index=1)]
    expected = summarize_population(records)
    assert expected['localization_rate'] == 0.5
    for record in records:
        for field in ('injected_index', 'recovered_index'):
            record[field] = convert(record[field])
    originals = [record.copy() for record in records]
    assert summarize_population(records) == expected
    assert records == originals


@pytest.mark.parametrize('convert', [np.uint64, np.float64])
@pytest.mark.parametrize('field', ['injected_index', 'recovered_index'])
def test_population_summary_rejects_out_of_range_localization_indices(convert, field):
    import warnings

    records = [dict(has_subhalo=True, posterior_one=0.9, injected_index=0, recovered_index=0),
               dict(has_subhalo=False, posterior_one=0.1, injected_index=-1, recovered_index=0)]
    records[0][field] = convert(np.iinfo(np.int_).max + 1)
    originals = [record.copy() for record in records]
    with warnings.catch_warnings(), np.errstate(all='raise'), pytest.raises(OverflowError):
        warnings.simplefilter('error')
        summarize_population(records)
    assert records == originals


@pytest.mark.parametrize('field', ['injected_index', 'recovered_index'])
def test_population_plot_validates_localization_indices_before_rendering(tmp_path, monkeypatch, field):
    import warnings
    from unittest.mock import Mock
    from matplotlib import pyplot as plt
    from pcat.plotting import plot_detection_diagnostic

    render = Mock(side_effect=AssertionError('Invalid localization index reached figure creation'))
    monkeypatch.setattr(plt, 'subplots', render)
    records = [dict(has_subhalo=True, posterior_one=0.9, injected_index=0, recovered_index=0,
                    injected_signal_to_noise=5.0),
               dict(has_subhalo=False, posterior_one=0.1, injected_index=-1, recovered_index=0,
                    injected_signal_to_noise=0.0)]
    records[0][field] = 0.1
    with warnings.catch_warnings(), pytest.raises(ValueError, match=field):
        warnings.simplefilter('error')
        plot_detection_diagnostic(records, tmp_path / 'invalid_index.png')
    render.assert_not_called()
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize('threshold', [0.0, 0.1, 0.5, 0.9, 1.0])
@pytest.mark.parametrize('with_examples', [False, True])
@pytest.mark.parametrize('typefileplot', ['png', 'pdf'])
def test_population_plot_uses_shared_detection_threshold(tmp_path, monkeypatch, threshold, with_examples, typefileplot):
    from matplotlib import pyplot as plt
    from pcat import plotting

    records = [dict(has_subhalo=truth, posterior_one=probability, injected_index=0 if truth else -1,
                    recovered_index=0, injected_signal_to_noise=5.0 if truth else 0.0)
               for truth, probability in ((True, 0.2), (True, 0.8), (False, 0.1), (False, 0.6))]
    expected = summarize_population(records, detection_threshold=threshold)
    originals = [record.copy() for record in records]
    examples = None
    if with_examples:
        data = np.array([[2.0, 3.0], [4.0, 5.0]])  # [electron pixel^-1]
        examples = {'lens_0_data': data, 'lens_0_macro': data - 0.5,
                    'lens_0_residual': np.full((2, 2), 0.5)}
    captured = []
    save = plotting.save_figure
    before = set(plt.get_fignums())

    def capture(figure, path, **kwargs):
        axis = next(axis for axis in figure.axes if axis.get_title() == 'Catalog inference')
        assert len(axis.lines) == 1
        assert axis.lines[0].get_label() == 'Detection threshold'
        np.testing.assert_array_equal(axis.lines[0].get_ydata(), [threshold, threshold])
        text = axis.texts[0].get_text().splitlines()
        for line, label, key in zip(text[:2], ('TPR', 'FPR'), ('true_positive', 'false_positive')):
            assert line == (f"{label} {100 * expected[f'{key}_rate']:.0f}% "
                            f"[{100 * expected[f'{key}_rate_lower']:.0f}, {100 * expected[f'{key}_rate_upper']:.0f}]")
        assert text[2] == 'Wilson intervals ($z=1$)'
        captured.append(figure)
        return save(figure, path, **kwargs)

    monkeypatch.setattr(plotting, 'save_figure', capture)
    options = {} if threshold == 0.5 else {'detection_threshold': threshold}
    plotting.plot_detection_diagnostic(records, tmp_path / f'population.{typefileplot}', examples, **options)
    assert len(captured) == 1
    assert records == originals
    assert set(plt.get_fignums()) == before


@pytest.mark.parametrize('threshold', [-0.1, 1.1, np.nan, np.inf, -np.inf])
def test_population_plot_rejects_invalid_detection_threshold_before_rendering(tmp_path, monkeypatch, threshold):
    from unittest.mock import Mock
    from matplotlib import pyplot as plt
    from pcat.plotting import plot_detection_diagnostic

    render = Mock(side_effect=AssertionError('Invalid detection threshold reached figure creation'))
    monkeypatch.setattr(plt, 'subplots', render)
    records = [dict(has_subhalo=True, posterior_one=0.9, injected_index=0, recovered_index=0,
                    injected_signal_to_noise=5.0),
               dict(has_subhalo=False, posterior_one=0.1, injected_index=-1, recovered_index=0,
                    injected_signal_to_noise=0.0)]
    with pytest.raises(ValueError, match='detection_threshold'):
        plot_detection_diagnostic(records, tmp_path / 'bad_threshold.png', detection_threshold=threshold)
    render.assert_not_called()
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize('field', ['data', 'macro', 'residual'])
@pytest.mark.parametrize('shape', [(4, 2), (2, 1), (3, 3), (0, 4), (2, 0), (8,), (2, 4, 3)])
def test_population_plot_rejects_incompatible_representative_grids(tmp_path, monkeypatch, field, shape):
    from unittest.mock import Mock
    from matplotlib import pyplot as plt
    from pcat.plotting import plot_detection_diagnostic

    render = Mock(side_effect=AssertionError('Invalid representative grid reached figure creation'))
    monkeypatch.setattr(plt, 'subplots', render)
    records = [dict(has_subhalo=True, posterior_one=0.9, injected_index=0, recovered_index=0,
                    injected_signal_to_noise=5.0),
               dict(has_subhalo=False, posterior_one=0.1, injected_index=-1, recovered_index=0,
                    injected_signal_to_noise=0.0)]
    examples = {f'lens_0_{key}': np.ones((2, 4)) for key in ('data', 'macro', 'residual')}
    examples[f'lens_0_{field}'] = np.ones(shape)
    with pytest.raises(ValueError, match='nonempty two-dimensional shape'):
        plot_detection_diagnostic(records, tmp_path / 'invalid_representative_grid.png', examples)
    render.assert_not_called()
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize('shape', [(2, 4), (4, 2), (3, 3)])
@pytest.mark.parametrize('typefileplot', ['png', 'pdf'])
def test_population_plot_preserves_representative_pixel_grids(tmp_path, monkeypatch, shape, typefileplot):
    from matplotlib import pyplot as plt
    from pcat import plotting

    records = [dict(has_subhalo=True, posterior_one=0.9, injected_index=0, recovered_index=0,
                    injected_signal_to_noise=5.0),
               dict(has_subhalo=False, posterior_one=0.1, injected_index=-1, recovered_index=0,
                    injected_signal_to_noise=0.0)]
    data = np.arange(1.0, np.prod(shape) + 1.0).reshape(shape)  # [electron pixel^-1]
    examples = {'lens_0_data': data, 'lens_0_macro': data - 0.5,
                'lens_0_residual': np.full(shape, 0.5)}
    originals = {key: value.copy() for key, value in examples.items()}
    captured = []
    save = plotting.save_figure
    before = set(plt.get_fignums())

    def capture(figure, path, **kwargs):
        axes = [axis for axis in figure.axes if axis.images]
        assert len(axes) == 3
        for axis, key in zip(axes, ('lens_0_data', 'lens_0_macro', 'lens_0_residual')):
            np.testing.assert_array_equal(axis.images[0].get_array(), examples[key])
            assert axis.images[0].get_array().shape == shape
            assert axis.get_xlabel() == 'Detector x [pixel]'
            assert axis.get_ylabel() == 'Detector y [pixel]'
        captured.append(figure)
        return save(figure, path, **kwargs)

    monkeypatch.setattr(plotting, 'save_figure', capture)
    plotting.plot_detection_diagnostic(records, tmp_path / f'pixel_grid.{typefileplot}', examples)
    assert len(captured) == 1
    for key, original in originals.items():
        np.testing.assert_array_equal(examples[key], original)
    assert set(plt.get_fignums()) == before


@pytest.mark.parametrize('hidden_value', [1e12, np.nan, np.inf, -np.inf])
@pytest.mark.parametrize('typefileplot', ['png', 'pdf'])
def test_population_plot_scales_only_visible_representative_pixels(tmp_path, monkeypatch, hidden_value, typefileplot):
    import warnings
    from matplotlib import pyplot as plt
    from pcat import plotting

    records = [dict(has_subhalo=True, posterior_one=0.9, injected_index=0, recovered_index=0,
                    injected_signal_to_noise=5.0),
               dict(has_subhalo=False, posterior_one=0.1, injected_index=-1, recovered_index=0,
                    injected_signal_to_noise=0.0)]
    examples = {
        'lens_0_data': np.ma.array([[hidden_value, 2.0], [3.0, 4.0]], mask=[[True, False], [False, False]]),
        'lens_0_macro': np.ma.array([[0.5, 1.0], [hidden_value, 2.0]], mask=[[False, False], [True, False]]),
        'lens_0_residual': np.ma.array([[0.5, hidden_value], [-1.0, 2.0]], mask=[[False, True], [False, False]]),
    }
    originals = {key: value.copy() for key, value in examples.items()}
    minimum = min(np.percentile([2.0, 3.0, 4.0], 1.0), np.percentile([0.5, 1.0, 2.0], 1.0))  # [electron pixel^-1]
    maximum = max(np.percentile([2.0, 3.0, 4.0], 99.5), np.percentile([0.5, 1.0, 2.0], 99.5))  # [electron pixel^-1]
    captured = []
    save = plotting.save_figure
    before = set(plt.get_fignums())

    def capture(figure, path, **kwargs):
        axes = [axis for axis in figure.axes if axis.images]
        assert len(axes) == 3
        for axis, key, limits in zip(axes, examples, ((minimum, maximum), (minimum, maximum), (-2.0, 2.0))):
            image = axis.images[0]
            assert image.get_clim() == limits
            np.testing.assert_array_equal(np.ma.getmaskarray(image.get_array()), examples[key].mask)
            np.testing.assert_array_equal(image.get_array().compressed(), examples[key].compressed())
        captured.append(figure)
        return save(figure, path, **kwargs)

    monkeypatch.setattr(plotting, 'save_figure', capture)
    with warnings.catch_warnings(), np.errstate(all='raise'):
        warnings.simplefilter('error')
        plotting.plot_detection_diagnostic(records, tmp_path / f'masked_pixel_scales.{typefileplot}', examples)
    assert len(captured) == 1
    for key, original in originals.items():
        np.testing.assert_array_equal(examples[key].data, original.data)
        np.testing.assert_array_equal(examples[key].mask, original.mask)
    assert set(plt.get_fignums()) == before


@pytest.mark.parametrize('field', ['data', 'macro', 'residual'])
@pytest.mark.parametrize('bad_image', [np.full((2, 2), np.nan), np.full((2, 2), np.inf),
                                     np.full((2, 2), -np.inf), np.ma.masked_all((2, 2)),
                                     np.ones((2, 2), dtype=complex)])
def test_population_plot_rejects_invalid_visible_representative_pixels(tmp_path, monkeypatch, field, bad_image):
    import warnings
    from unittest.mock import Mock
    from matplotlib import pyplot as plt
    from pcat.plotting import plot_detection_diagnostic

    render = Mock(side_effect=AssertionError('Invalid visible pixels reached figure creation'))
    monkeypatch.setattr(plt, 'subplots', render)
    records = [dict(has_subhalo=True, posterior_one=0.9, injected_index=0, recovered_index=0,
                    injected_signal_to_noise=5.0),
               dict(has_subhalo=False, posterior_one=0.1, injected_index=-1, recovered_index=0,
                    injected_signal_to_noise=0.0)]
    examples = {f'lens_0_{key}': np.ones((2, 2)) for key in ('data', 'macro', 'residual')}
    examples[f'lens_0_{field}'] = bad_image
    with warnings.catch_warnings(), np.errstate(all='raise'), pytest.raises(ValueError, match='finite real unmasked pixels'):
        warnings.simplefilter('error')
        plot_detection_diagnostic(records, tmp_path / 'bad_visible_pixels.png', examples)
    render.assert_not_called()
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize('dtype', [np.int8, np.uint8, np.int64, np.uint64])
@pytest.mark.parametrize('masked_extreme', [False, True])
@pytest.mark.parametrize('typefileplot', ['png', 'pdf'])
def test_population_plot_scales_integer_residuals_without_overflow(tmp_path, monkeypatch, dtype, masked_extreme, typefileplot):
    import warnings
    from matplotlib import pyplot as plt
    from pcat import plotting

    records = [dict(has_subhalo=True, posterior_one=0.9, injected_index=0, recovered_index=0,
                    injected_signal_to_noise=5.0),
               dict(has_subhalo=False, posterior_one=0.1, injected_index=-1, recovered_index=0,
                    injected_signal_to_noise=0.0)]
    limits = np.iinfo(dtype)
    extreme = limits.min if np.dtype(dtype).kind == 'i' else limits.max  # [electron pixel^-1]
    values = np.array([[extreme, 1], [2, 3]], dtype=dtype)  # [electron pixel^-1]
    mask = np.array([[masked_extreme, False], [False, False]])
    residual = np.ma.array(values, mask=mask) if masked_extreme else values
    original = np.ma.asarray(residual).copy()
    magnitude = float(max(abs(int(value)) for value in values[~mask]))  # [electron pixel^-1]
    examples = {'lens_0_data': np.array([[2.0, 3.0], [4.0, 5.0]]),
                'lens_0_macro': np.ones((2, 2)), 'lens_0_residual': residual}
    captured = []
    save = plotting.save_figure
    before = set(plt.get_fignums())

    def capture(figure, path, **kwargs):
        axis = next(axis for axis in figure.axes if axis.get_title() == 'Data - macro model')
        image = axis.images[0]
        assert image.get_clim() == (-magnitude, magnitude)
        assert image.get_array().dtype == values.dtype
        np.testing.assert_array_equal(np.ma.getmaskarray(image.get_array()), mask)
        np.testing.assert_array_equal(image.get_array().compressed(), values[~mask])
        captured.append(figure)
        return save(figure, path, **kwargs)

    monkeypatch.setattr(plotting, 'save_figure', capture)
    with warnings.catch_warnings(), np.errstate(all='raise'):
        warnings.simplefilter('error')
        plotting.plot_detection_diagnostic(records, tmp_path / f'integer_residual_scale.{typefileplot}', examples)
    assert len(captured) == 1
    np.testing.assert_array_equal(np.ma.getdata(residual), original.data)
    np.testing.assert_array_equal(np.ma.getmaskarray(residual), np.ma.getmaskarray(original))
    assert set(plt.get_fignums()) == before


@pytest.mark.parametrize('example_prefix', [None, 'lens_0', 'lens_2'])
@pytest.mark.parametrize('typefileplot', ['png', 'pdf'])
def test_population_plot_selects_representative_example_without_mutation(tmp_path, monkeypatch, example_prefix, typefileplot):
    from matplotlib import pyplot as plt
    from pcat import plotting

    records = [dict(has_subhalo=True, posterior_one=0.9, injected_index=0, recovered_index=0,
                    injected_signal_to_noise=5.0),
               dict(has_subhalo=False, posterior_one=0.1, injected_index=-1, recovered_index=0,
                    injected_signal_to_noise=0.0)]
    examples = {}
    for prefix, offset, difference in (('lens_2', 10.0, 3.0), ('lens_0', 0.0, 0.5)):  # offset, difference [electron pixel^-1]
        data = np.arange(1.0, 9.0).reshape(2, 4) + offset  # [electron pixel^-1]
        examples[f'{prefix}_data'] = data
        examples[f'{prefix}_macro'] = data - difference
        examples[f'{prefix}_residual'] = np.full(data.shape, difference)
    originals = {key: value.copy() for key, value in examples.items()}
    expected_prefix = 'lens_0' if example_prefix is None else example_prefix
    captured = []
    save = plotting.save_figure
    before = set(plt.get_fignums())

    def capture(figure, path, **kwargs):
        axes = [axis for axis in figure.axes if axis.images]
        assert len(axes) == 3
        for axis, suffix in zip(axes, ('data', 'macro', 'residual')):
            np.testing.assert_array_equal(axis.images[0].get_array(), examples[f'{expected_prefix}_{suffix}'])
        captured.append(figure)
        return save(figure, path, **kwargs)

    monkeypatch.setattr(plotting, 'save_figure', capture)
    options = {} if example_prefix is None else {'example_prefix': example_prefix}
    plotting.plot_detection_diagnostic(records, tmp_path / f'selected_example.{typefileplot}', examples, **options)
    assert len(captured) == 1
    for key, original in originals.items():
        np.testing.assert_array_equal(examples[key], original)
    assert set(plt.get_fignums()) == before


@pytest.mark.parametrize('case', ['none', 'empty', 'no_data', 'unknown'])
def test_population_plot_rejects_unavailable_example_selection_before_rendering(tmp_path, monkeypatch, case):
    from unittest.mock import Mock
    from matplotlib import pyplot as plt
    from pcat.plotting import plot_detection_diagnostic

    render = Mock(side_effect=AssertionError('Unavailable example reached figure creation'))
    monkeypatch.setattr(plt, 'subplots', render)
    records = [dict(has_subhalo=True, posterior_one=0.9, injected_index=0, recovered_index=0,
                    injected_signal_to_noise=5.0),
               dict(has_subhalo=False, posterior_one=0.1, injected_index=-1, recovered_index=0,
                    injected_signal_to_noise=0.0)]
    examples = {f'lens_0_{key}': np.ones((2, 2)) for key in ('data', 'macro', 'residual')}
    prefix = 'lens_0'
    if case == 'none':
        examples = None
    elif case == 'empty':
        examples = {}
    elif case == 'no_data':
        examples.pop('lens_0_data')
    else:
        prefix = 'lens_missing'
    with pytest.raises(ValueError, match='example_prefix|Representative examples'):
        plot_detection_diagnostic(records, tmp_path / 'unavailable_example.png', examples, example_prefix=prefix)
    render.assert_not_called()
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize('bad_signal', [np.nan, np.inf, -np.inf, -0.1, np.ma.masked,
                                     np.ma.array(5.0, mask=True), np.array([5.0]),
                                     np.complex128(5.0 + 0.2j), 5.0 + 0.0j])
@pytest.mark.parametrize('record_index', [0, 1])
def test_population_plot_rejects_invalid_signal_to_noise_before_rendering(tmp_path, monkeypatch, bad_signal, record_index):
    import warnings
    from unittest.mock import Mock
    from matplotlib import pyplot as plt
    from pcat.plotting import plot_detection_diagnostic

    render = Mock(side_effect=AssertionError('Invalid signal-to-noise reached figure creation'))
    monkeypatch.setattr(plt, 'subplots', render)
    records = [dict(has_subhalo=True, posterior_one=0.9, injected_index=0, recovered_index=0,
                    injected_signal_to_noise=5.0),
               dict(has_subhalo=False, posterior_one=0.1, injected_index=-1, recovered_index=0,
                    injected_signal_to_noise=0.0)]
    records[record_index]['injected_signal_to_noise'] = bad_signal
    with warnings.catch_warnings(), np.errstate(all='raise'), pytest.raises(ValueError, match='signal-to-noise'):
        warnings.simplefilter('error')
        plot_detection_diagnostic(records, tmp_path / 'bad_signal_to_noise.png')
    render.assert_not_called()
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize('signals', [
    (5, 0), (5.25, 0.0), ('5.25', '0.0'), (np.float32(5.25), np.float32(0.0)),
    (np.array(5.25), np.array(0.0)),
    (np.ma.array(5.25, mask=False), np.ma.array(0.0, mask=False)),
])
@pytest.mark.parametrize('typefileplot', ['png', 'pdf'])
def test_population_plot_preserves_all_finite_signal_to_noise_points(tmp_path, monkeypatch, signals, typefileplot):
    import warnings
    from matplotlib import pyplot as plt
    from pcat import plotting

    records = [dict(has_subhalo=True, posterior_one=0.9, injected_index=0, recovered_index=0,
                    injected_signal_to_noise=signals[0]),
               dict(has_subhalo=False, posterior_one=0.1, injected_index=-1, recovered_index=0,
                    injected_signal_to_noise=signals[1])]
    originals = [record.copy() for record in records]
    captured = []
    save = plotting.save_figure
    before = set(plt.get_fignums())

    def capture(figure, path, **kwargs):
        axis = figure.axes[0]
        assert len(axis.collections) == 2
        for collection, index in zip(axis.collections, (1, 0)):
            offsets = collection.get_offsets()
            assert not np.ma.getmaskarray(offsets).any()
            np.testing.assert_array_equal(offsets, [[float(signals[index]), records[index]['posterior_one']]])
        assert axis.texts[0].get_text().startswith('TPR 100%')
        captured.append(figure)
        return save(figure, path, **kwargs)

    monkeypatch.setattr(plotting, 'save_figure', capture)
    with warnings.catch_warnings(), np.errstate(all='raise'):
        warnings.simplefilter('error')
        plotting.plot_detection_diagnostic(records, tmp_path / f'finite_signal_to_noise.{typefileplot}')
    assert len(captured) == 1
    assert records == originals
    assert set(plt.get_fignums()) == before
