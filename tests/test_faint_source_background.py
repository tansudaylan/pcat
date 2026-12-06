import numpy as np
import pytest

from examples.chandra_point_source_catalog.chandra_point_source_catalog import (
    make_faint_source_background_scene,
    make_single_star_scene,
    run_background_cut_comparison,
    run_single_star_15x15,
)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('grid_size', [1, 4, 50])
def test_background_reference_quantiles_reuse_relative_exponential(dtype, grid_size, monkeypatch):
    from unittest.mock import Mock
    from examples.chandra_point_source_catalog import chandra_point_source_catalog as example
    from tdpy.statistics import exp_relative_to_max

    observed = np.array([[0., 2.], [3., 1.]], dtype=dtype)
    source = np.array([[.2, 1.], [.5, .3]], dtype=dtype)
    grid = np.linspace(.1, 3., grid_size, dtype=dtype)
    originals = [values.copy() for values in (observed, source, grid)]
    expected_counts = source[None, :, :] + grid[:, None, None]
    log_likelihood = np.sum(observed[None, :, :] * np.log(expected_counts) - expected_counts, axis=(1, 2))
    weights = np.exp(log_likelihood - np.max(log_likelihood))
    cumulative = np.cumsum(weights)
    cumulative /= cumulative[-1]
    expected = np.interp((.16, .5, .84), cumulative, grid)
    shared = Mock(wraps=exp_relative_to_max)
    monkeypatch.setattr(example, 'exp_relative_to_max', shared)

    actual = example._background_reference_quantiles(observed, source, grid)

    np.testing.assert_array_equal(actual, expected)
    assert actual.dtype == expected.dtype
    shared.assert_called_once()
    np.testing.assert_array_equal(shared.call_args.args[0], log_likelihood)
    for values, original in zip((observed, source, grid), originals):
        np.testing.assert_array_equal(values, original)


@pytest.mark.parametrize(('function_name', 'sweeps'), [
    ('run_background_cut_comparison', 500),
    ('run_single_star_15x15', 500),
    ('run_legacy_flux_floor_comparison', 12),
    ('run_flux_floor_catalog_comparison', 500),
])
def test_chandra_run_tag_collision_preserves_existing_directory(function_name, sweeps, tmp_path, monkeypatch):
    from unittest.mock import Mock
    import pcat.transdimensional
    from examples.chandra_point_source_catalog import chandra_point_source_catalog as example
    from tdpy.verbosity import print

    output = tmp_path / 'runs'
    existing = output / '20261129_123456_abcdef01'
    existing.mkdir(parents=True)
    sentinel = existing / 'existing.bin'
    print(f'Writing to {sentinel}...')
    sentinel.write_bytes(b'preserve this run')
    tag = Mock(return_value=existing.name)
    monkeypatch.setattr(example, 'utc_random_run_tag', tag)
    monkeypatch.setattr(pcat.transdimensional, 'sample_catalog', Mock(return_value={}))
    with pytest.raises(FileExistsError):
        getattr(example, function_name)(output_root=output, numbswep=sweeps)
    assert sentinel.read_bytes() == b'preserve this run'
    assert list(output.iterdir()) == [existing]
    assert list(existing.iterdir()) == [sentinel]
    tag.assert_called_once_with()


def test_faint_source_background_scene_separates_cut_models_deterministically():
    first = make_faint_source_background_scene(seed=31)
    repeated = make_faint_source_background_scene(seed=31)
    different = make_faint_source_background_scene(seed=32)

    assert first["observed_counts"].shape == (24, 24)
    assert np.array_equal(first["observed_counts"], repeated["observed_counts"])
    assert not np.array_equal(first["observed_counts"], different["observed_counts"])
    assert np.allclose(
        first["source_counts_by_cut"][1.0], first["true_source_counts"]
    )
    omitted_mean = np.mean(
        first["source_counts_by_cut"][1.0]
        - first["source_counts_by_cut"][10.0]
    )
    assert np.isclose(omitted_mean, first["omitted_surface_brightness"])
    assert 0.35 < omitted_mean < 0.5


@pytest.mark.parametrize('floor', [None, 1e-12, 1e-8])
def test_legacy_chandra_flux_floor_reaches_fitting_model(tmp_path, monkeypatch, floor):
    from pcat import demo

    monkeypatch.setenv('PCAT_PATH', str(tmp_path))
    monkeypatch.setitem(demo.mpl.rcParams, 'text.usetex', False)
    original = demo.pcat_main.setp_paragenrscalbase
    observed = {}

    class CapturedBounds(Exception):
        pass

    def capture(state, strgmodl='fitt'):
        result = original(state, strgmodl=strgmodl)
        observed[strgmodl] = (getattr(state, strgmodl).minmpara.flux,
                              getattr(state, strgmodl).minmpara.fluxpop0)
        if strgmodl == 'true' and 'fitt' in observed:
            raise CapturedBounds()
        return result

    monkeypatch.setattr(demo.pcat_main, 'setp_paragenrscalbase', capture)
    options = {} if floor is None else {'fittminmflux': floor}
    with pytest.raises(CapturedBounds):
        demo.run_pipeline_demo(
            tmp_path, typeexpr='chan', typeelem=['lghtpnts'], truenumbelempop0=2,
            fittminmnumbelempop0=1, fittmaxmnumbelempop0=3,
            dicttrue={'typeelemspateval': ['full']}, dictfitt={'typeelemspateval': ['full']},
            numbsidecart=8, makeanim=False, boolmakeplot=False, **options,
        )
    expected = 1e-11 if floor is None else floor
    assert observed['fitt'] == (expected, expected)
    assert observed['true'] == (1e-11, 1e-11)


@pytest.mark.parametrize('floor', [0.0, -1.0, 1e-7, np.inf, np.nan, True, 1j, np.ma.masked])
def test_legacy_chandra_flux_floor_rejects_invalid_values(tmp_path, monkeypatch, floor):
    from unittest.mock import Mock
    from pcat import demo
    from tdpy.numerics import has_masked_or_complex_values

    monkeypatch.setenv('PCAT_PATH', str(tmp_path))
    monkeypatch.setitem(demo.mpl.rcParams, 'text.usetex', False)
    assert demo.pcat_main.has_masked_or_complex_values is has_masked_or_complex_values
    shared = Mock(wraps=has_masked_or_complex_values)
    monkeypatch.setattr(demo.pcat_main, 'has_masked_or_complex_values', shared)
    with pytest.raises(ValueError, match='fittminmflux'):
        demo.run_pipeline_demo(
            tmp_path, typeexpr='chan', typeelem=['lghtpnts'], truenumbelempop0=2,
            fittminmnumbelempop0=1, fittmaxmnumbelempop0=3,
            dicttrue={'typeelemspateval': ['full']}, dictfitt={'typeelemspateval': ['full']},
            fittminmflux=floor, numbsidecart=8, makeanim=False, boolmakeplot=False,
        )
    assert any(call.args[0] is floor for call in shared.call_args_list)


@pytest.mark.parametrize('floor', [1e-12, 1e-8])
def test_legacy_chandra_flux_floor_runs_short_native_sampler(tmp_path, monkeypatch, floor):
    from pcat import main as sampler

    monkeypatch.setenv('PCAT_PATH', str(tmp_path))
    result = sampler.sample(
        pathbase=str(tmp_path), strgcnfg='flux_floor_smoke', typeexpr='chan', typeelem=['lghtpnts'],
        typedata='simu', typepixl='cart', boolbindspat=True, booldiag=False, typeverb=0,
        truenumbelempop0=2, fittminmnumbelempop0=1, fittmaxmnumbelempop0=3,
        dicttrue={'typeelemspateval': ['full']}, dictfitt={'typeelemspateval': ['full']},
        fittminmflux=floor, numbsidecart=8, numbproc=1, numbswep=12, numbsamp=4,
        numbswepplot=4, boolcheckconv=False, boolcondcatl=False, boolmakeplot=False, makeanim=False,
    )
    assert result.fitt.minmpara.flux == floor
    posterior = sampler.readfile(result.pathoutpcnfg + 'gdatfinlpost')
    assert np.isfinite(posterior.listpostlpostotl).all()
    assert len(posterior.listpostdictelem) > 0
    for catalog in posterior.listpostdictelem:
        assert np.all(np.asarray(catalog[0]['flux']) >= floor)


def test_legacy_chandra_flux_floors_share_seeded_scene(tmp_path, monkeypatch):
    from pcat import main as sampler

    monkeypatch.setenv('PCAT_PATH', str(tmp_path))
    posteriors = []
    original_random_state = np.random.get_state()
    try:
        for label, floor in (('low', 1e-12), ('high', 1e-8)):
            np.random.seed(173)
            result = sampler.sample(
                pathbase=str(tmp_path), strgcnfg=f'flux_floor_{label}', typeexpr='chan', typeelem=['lghtpnts'],
                typedata='simu', typepixl='cart', boolbindspat=True, booldiag=False, typeverb=0,
                truenumbelempop0=2, fittminmnumbelempop0=1, fittmaxmnumbelempop0=3,
                dicttrue={'typeelemspateval': ['full']}, dictfitt={'typeelemspateval': ['full']},
                fittminmflux=floor, numbsidecart=8, numbproc=1, numbswep=12, numbsamp=4,
                numbswepplot=4, boolcheckconv=False, boolcondcatl=False, boolmakeplot=False, makeanim=False,
                typeseed=173, typeseedelem=173,
            )
            assert result.fitt.minmpara.flux == floor
            assert result.true.minmpara.flux == 1e-11
            posteriors.append(sampler.readfile(result.pathoutpcnfg + 'gdatfinlpost'))
    finally:
        np.random.set_state(original_random_state)
    np.testing.assert_array_equal(posteriors[0].cntpdata, posteriors[1].cntpdata)
    true_fluxes = np.asarray(posteriors[0].refr.dictelem[0]['flux'])[0]
    np.testing.assert_array_equal(true_fluxes, np.asarray(posteriors[1].refr.dictelem[0]['flux'])[0])
    assert np.min(true_fluxes) < 1e-8 < np.max(true_fluxes)


def test_legacy_flux_floor_comparison_saves_same_scene_and_preserves_state(tmp_path, monkeypatch):
    import hashlib
    import json
    from unittest.mock import Mock
    from examples.chandra_point_source_catalog import chandra_point_source_catalog as example
    from examples.chandra_point_source_catalog.chandra_point_source_catalog import run_legacy_flux_floor_comparison
    from tdpy.paths import utc_random_run_tag

    assert example.utc_random_run_tag is utc_random_run_tag
    tag = Mock(return_value='20261129_123456_abcdef01')
    monkeypatch.setattr(example, 'utc_random_run_tag', tag)
    monkeypatch.setenv('PCAT_PATH', 'original-path')
    original_random_state = np.random.get_state()
    result = run_legacy_flux_floor_comparison(tmp_path, numbswep=12)
    run = result['run_directory']
    assert run.name == '20261129_123456_abcdef01'
    tag.assert_called_once_with()
    summary = json.loads((run / 'summary.json').read_text())
    arrays = np.load(run / 'comparison_arrays.npz', allow_pickle=False)
    assert summary['fitted_minimum_fluxes'] == [1e-12, 1e-8]
    assert min(arrays['true_fluxes']) < 1e-8 < max(arrays['true_fluxes'])
    assert summary['fits']['low']['retained_draws'] > 0 and summary['fits']['high']['retained_draws'] > 0
    assert np.all(arrays['low_source_fluxes'] >= 1e-12)
    assert np.all(arrays['high_source_fluxes'] >= 1e-8)
    assert summary['arrays_sha256'] == hashlib.sha256((run / 'comparison_arrays.npz').read_bytes()).hexdigest()
    assert summary['figure_sha256'] == hashlib.sha256(result['figure'].read_bytes()).hexdigest()
    assert result['figure'].read_bytes().startswith(b'\x89PNG')
    assert __import__('os').environ['PCAT_PATH'] == 'original-path'
    current_random_state = np.random.get_state()
    assert current_random_state[0] == original_random_state[0]
    np.testing.assert_array_equal(current_random_state[1], original_random_state[1])
    assert current_random_state[2:] == original_random_state[2:]


def test_legacy_flux_floor_cli_runs_paired_comparison(tmp_path, monkeypatch):
    import subprocess
    import sys
    from pathlib import Path
    from examples.chandra_point_source_catalog import chandra_point_source_catalog as example

    monkeypatch.setenv('TDPY_VERBOSITY', '0')
    command = [sys.executable, str(Path(example.__file__)), '--legacy-flux-floor', '--numbswep', '12',
               '--output-root', 'runs']
    result = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr
    assert result.stdout == ''
    assert len(list((tmp_path / 'runs').glob('*/summary.json'))) == 1


def test_source_count_information_matches_independent_poisson_calculation(monkeypatch):
    from scipy.special import gammaln, logsumexp, rel_entr
    from scipy.stats import poisson
    from unittest.mock import Mock
    from examples.chandra_point_source_catalog import chandra_point_source_catalog as example
    from tdpy.statistics import positive_rate_poisson_log_kernel, sum_of_products

    shared = Mock(wraps=example.normalize_log_weights)
    assert example.sum_of_products is sum_of_products
    shared_sum = Mock(wraps=sum_of_products)
    assert example.positive_rate_poisson_log_kernel is positive_rate_poisson_log_kernel
    shared_kernel = Mock(wraps=positive_rate_poisson_log_kernel)
    monkeypatch.setattr(example, 'normalize_log_weights', shared)
    monkeypatch.setattr(example, 'sum_of_products', shared_sum)
    monkeypatch.setattr(example, 'positive_rate_poisson_log_kernel', shared_kernel)
    result = example.source_count_information()
    counts = result['counts']
    log_prior = -result['penalties'][:, None] * counts - gammaln(counts + 1)
    log_prior -= logsumexp(log_prior, axis=1, keepdims=True)
    rate = 1.0 + 2.0 * counts
    log_likelihood = 4 * np.log(rate) - rate
    log_posterior = log_prior + log_likelihood
    log_posterior -= logsumexp(log_posterior, axis=1, keepdims=True)
    posterior = np.exp(log_posterior)
    np.testing.assert_array_equal(result['prior'], np.exp(log_prior))
    np.testing.assert_array_equal(result['posterior'], posterior)
    np.testing.assert_array_equal(result['information_nats'], np.sum(posterior * (log_posterior - log_prior), axis=1))
    shared_sum.assert_called_once()
    np.testing.assert_array_equal(shared_sum.call_args.args[0], posterior)
    np.testing.assert_array_equal(shared_sum.call_args.args[1], log_posterior - log_prior)
    assert shared_sum.call_args.kwargs == {'axis': 1}
    shared_kernel.assert_called_once()
    assert shared_kernel.call_args.args[0] == 4
    np.testing.assert_array_equal(shared_kernel.call_args.args[1], rate)
    assert shared.call_count == 2
    assert all(call.kwargs == {'axis': 1} for call in shared.call_args_list)
    for index, penalty in enumerate(result['penalties']):
        prior = poisson.pmf(counts, np.exp(-penalty))
        prior /= prior.sum()
        posterior = prior * poisson.pmf(4, 1 + 2 * counts)
        posterior /= posterior.sum()
        np.testing.assert_allclose(result['prior'][index], prior, rtol=1e-14)
        np.testing.assert_allclose(result['posterior'][index], posterior, rtol=1e-14)
        np.testing.assert_allclose(result['information_nats'][index], rel_entr(posterior, prior).sum(), atol=1e-14)
    assert np.all(result['information_nats'] >= 0)


@pytest.mark.parametrize(('function_name', 'options'), [
    ('compare_source_count_methods', {}),
    ('compare_source_centered_stacking', {}),
    ('compare_source_centered_stacking', {'psf_sigma_pixels': .6}),
    ('compare_source_centered_stacking', {'flux_bounds': (1., 5.)}),
])
def test_source_count_comparisons_reuse_poisson_kernel(function_name, options, monkeypatch):
    from unittest.mock import Mock
    from examples.chandra_point_source_catalog import chandra_point_source_catalog as example
    from tdpy.statistics import positive_rate_poisson_log_kernel

    assert example.positive_rate_poisson_log_kernel is positive_rate_poisson_log_kernel
    function = getattr(example, function_name)
    monkeypatch.setattr(example, 'positive_rate_poisson_log_kernel',
                        lambda observed, rate: observed * np.log(rate) - rate)
    expected = function(seed=173, numbswep=40, **options)
    shared = Mock(wraps=positive_rate_poisson_log_kernel)
    monkeypatch.setattr(example, 'positive_rate_poisson_log_kernel', shared)
    actual = function(seed=173, numbswep=40, **options)
    for key in ('observed', 'cutouts', 'source_counts', 'stacked_posterior', 'pixel_posterior',
                'histogram_posterior', 'exact_catalog_posterior', 'catalog_posterior', 'fixed_count_mean_fields'):
        if key in expected:
            np.testing.assert_array_equal(actual[key], expected[key])
    for key in ('component_counts', 'count_trace', 'base_samples', 'log_posterior'):
        np.testing.assert_array_equal(actual['sampler'][key], expected['sampler'][key])
    for actual_catalog, expected_catalog in zip(actual['sampler']['catalog_samples'],
                                                expected['sampler']['catalog_samples'], strict=True):
        np.testing.assert_array_equal(actual_catalog, expected_catalog)
    assert actual['sampler']['proposal_counts'] == expected['sampler']['proposal_counts']
    assert actual['sampler']['acceptance_counts'] == expected['sampler']['acceptance_counts']
    assert shared.call_count > 0
    assert all(np.all(call.args[1] > 0) for call in shared.call_args_list)


@pytest.mark.parametrize(('function_name', 'maximum_count'), [
    ('compare_source_count_methods', 5), ('compare_source_centered_stacking', 4),
])
def test_source_count_comparisons_reuse_shared_prior(function_name, maximum_count, monkeypatch):
    from unittest.mock import Mock
    from examples.chandra_point_source_catalog import chandra_point_source_catalog as example
    import pcat.transdimensional as transdimensional

    shared = Mock(wraps=transdimensional.poisson_count_log_weights)
    monkeypatch.setattr(transdimensional, 'poisson_count_log_weights', shared)
    result = getattr(example, function_name)(seed=173, numbswep=30)

    assert shared.call_count == 2
    for invocation in shared.call_args_list:
        np.testing.assert_array_equal(invocation.args[0], np.arange(maximum_count + 1))
        assert invocation.args[1] == result['prior_mean']


def test_source_count_assignment_weights_reuse_shared_normalization(monkeypatch):
    from scipy.special import logsumexp
    from unittest.mock import Mock
    from examples.chandra_point_source_catalog import chandra_point_source_catalog as example
    from tdpy.statistics import normalize_log_weights

    assert example.normalize_log_weights is normalize_log_weights
    shared = Mock(wraps=normalize_log_weights)
    monkeypatch.setattr(example, 'normalize_log_weights', shared)
    result = example.compare_source_count_methods(seed=173, numbswep=30)

    assert shared.call_count == len(result['source_counts']) + 3
    for count, invocation in zip(result['source_counts'], shared.call_args_list):
        values = invocation.args[0]
        assert values.shape == (len(result['observed']) ** count,)
        np.testing.assert_array_equal(np.exp(normalize_log_weights(values)), np.exp(values - logsumexp(values)))
        assert invocation.kwargs == {}


def test_source_count_method_comparison_matches_independent_enumeration():
    from itertools import permutations, product
    from scipy.stats import poisson
    from examples.chandra_point_source_catalog.chandra_point_source_catalog import compare_source_count_methods

    result = compare_source_count_methods(seed=173, numbswep=40000)
    observed = result['observed']
    counts = result['source_counts']
    prior = poisson.pmf(counts, result['prior_mean'])
    image_likelihood = []
    fixed_mean_fields = []
    for count in counts:
        likelihoods = []
        fields = []
        for assignment in product(range(len(observed)), repeat=count):
            population = np.bincount(assignment, minlength=len(observed))
            rates = result['background'] + result['source_flux'] * population
            fields.append(rates)
            likelihoods.append(np.prod(poisson.pmf(observed, rates)))
        image_likelihood.append(np.mean(likelihoods))
        fixed_mean_fields.append(np.average(fields, axis=0, weights=likelihoods))
    expected_image = prior * image_likelihood
    expected_image /= expected_image.sum()
    total_rates = len(observed) * result['background'] + result['source_flux'] * counts
    expected_stack = prior * poisson.pmf(observed.sum(), total_rates)
    expected_stack /= expected_stack.sum()
    np.testing.assert_allclose(result['pixel_posterior'], expected_image, rtol=1e-13, atol=1e-15)
    np.testing.assert_allclose(result['stacked_posterior'], expected_stack, rtol=1e-13, atol=1e-15)
    np.testing.assert_array_equal(result['pixel_count_histogram'], np.bincount(observed))
    observed_permutations = set(permutations(observed))
    for count in counts[:3]:
        probabilities = []
        for assignment in product(range(len(observed)), repeat=count):
            population = np.bincount(assignment, minlength=len(observed))
            rates = result['background'] + result['source_flux'] * population
            probabilities.append(sum(np.prod(poisson.pmf(permutation, rates))
                                     for permutation in observed_permutations))
        assert np.exp(result['histogram_log_likelihood'][count]) == pytest.approx(np.mean(probabilities))
    np.testing.assert_allclose(result['histogram_posterior'], expected_image, rtol=1e-13, atol=1e-15)
    np.testing.assert_allclose(result['fixed_count_mean_fields'], fixed_mean_fields, rtol=1e-13, atol=1e-15)
    catalog_fields = [result['background'] + result['source_flux'] * np.bincount(
        np.floor(catalog[:, 0]).astype(int), minlength=len(observed)
    ) for catalog in result['sampler']['catalog_samples']]
    np.testing.assert_allclose(result['catalog_mean_field'], np.mean(catalog_fields, axis=0))
    np.testing.assert_allclose(result['catalog_posterior'], expected_image, atol=0.04, rtol=0.0)
    assert result['sampler']['acceptance_counts']['birth'] > 0
    assert result['sampler']['acceptance_counts']['death'] > 0


@pytest.mark.parametrize('observed', [[0, 0, 1, 1], [1, 1, 1, 1], [0, 1, 2, 3]])
def test_pixel_histogram_likelihood_matches_permutation_enumeration(observed):
    from itertools import permutations, product
    from scipy.stats import poisson
    from examples.chandra_point_source_catalog.chandra_point_source_catalog import _pixel_histogram_log_likelihood

    histogram = np.bincount(observed)
    original = histogram.copy()
    actual = _pixel_histogram_log_likelihood(histogram, 3, 1., 3.)
    observed_permutations = set(permutations(observed))
    expected = []
    for count in range(4):
        probabilities = []
        for assignment in product(range(len(observed)), repeat=count):
            rates = 1. + 3. * np.bincount(assignment, minlength=len(observed))
            probabilities.append(sum(np.prod(poisson.pmf(permutation, rates))
                                     for permutation in observed_permutations))
        expected.append(np.mean(probabilities))

    np.testing.assert_allclose(np.exp(actual), expected, rtol=1e-13, atol=1e-15)
    np.testing.assert_array_equal(histogram, original)


def test_source_count_dimensionality_panel_shows_all_four_models():
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from examples.chandra_point_source_catalog.chandra_point_source_catalog import plot_source_count_dimensionality

    result = {'observed': np.array([3, 0, 4, 1]), 'expected': np.array([4., 1., 4., 1.]),
              'fixed_count_mean_fields': np.arange(24.).reshape(6, 4),
              'catalog_mean_field': np.array([2., 3., 4., 5.])}
    figure = plot_source_count_dimensionality(result)
    FigureCanvasAgg(figure).draw()
    expected_fields = (result['fixed_count_mean_fields'][2], result['catalog_mean_field'],
                       result['fixed_count_mean_fields'][1], result['fixed_count_mean_fields'][3])
    assert [axis.get_title() for axis in figure.axes] == [
        'Fixed 2 sources, exact', 'Variable sources, PCAT',
        'Fixed 1 source, exact', 'Fixed 3 sources, exact',
    ]
    for axis, field in zip(figure.axes, expected_fields):
        np.testing.assert_array_equal([bar.get_height() for bar in axis.patches], field)
        np.testing.assert_array_equal(axis.lines[0].get_ydata(), result['expected'])
        np.testing.assert_array_equal(axis.lines[1].get_ydata(), result['observed'])
    assert [text.get_text() for text in figure.legends[0].get_texts()] == [
        'True expected counts', 'Observed counts', 'Posterior mean',
    ]
    plt.close(figure)


def test_source_count_dimensionality_notebook_runs_in_fresh_kernel(tmp_path):
    import sys
    from pathlib import Path
    from jupyter_client import KernelManager
    from jupyter_client.kernelspec import KernelSpec

    nbformat = pytest.importorskip('nbformat')
    nbclient = pytest.importorskip('nbclient')
    notebook_path = (Path(__file__).resolve().parents[1] / 'examples' / 'chandra_point_source_catalog'
                     / 'chandra_point_source_catalog.ipynb')
    original = notebook_path.read_bytes()
    notebook = nbformat.reads(original.decode('utf-8'), as_version=4)
    nbformat.validate(notebook)
    cells = [cell for cell in notebook.cells if 'compare_source_count_methods' in cell.source]
    assert len(cells) == 1 and not cells[0].outputs
    assert cells[0].metadata['id'] == cells[0].id and cells[0].metadata['language'] == 'python'
    source = ("import matplotlib.pyplot as plt\n"
              "saved_figures = []\n"
              "plt.close = lambda figure: saved_figures.append(figure)\n"
              + cells[0].source.replace('seed=173, numbswep=30000', 'seed=173, numbswep=1000'))
    source += '''
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
count_figure = saved_figures[0]
canvas = FigureCanvasAgg(count_figure)
canvas.draw()
np.testing.assert_array_equal([bar.get_height() for bar in count_figure.axes[1].patches],
                              comparison['pixel_count_histogram'])
np.testing.assert_array_equal(count_figure.axes[1].get_yticks(), np.round(count_figure.axes[1].get_yticks()))
for line, key in zip(count_figure.axes[2].lines,
                     ('stacked_posterior', 'pixel_posterior', 'histogram_posterior', 'catalog_posterior')):
    np.testing.assert_array_equal(line.get_ydata(), comparison[key])
    assert line.get_linestyle() == 'None'
legend = count_figure.legends[0].get_window_extent(canvas.get_renderer())
for axis in count_figure.axes:
    assert not legend.overlaps(axis.get_tightbbox(canvas.get_renderer()))
fields = (comparison['fixed_count_mean_fields'][2], comparison['catalog_mean_field'],
          comparison['fixed_count_mean_fields'][1], comparison['fixed_count_mean_fields'][3])
for axis, field in zip(figure.axes, fields):
    np.testing.assert_array_equal([bar.get_height() for bar in axis.patches], field)
'''
    scratch = nbformat.v4.new_notebook(cells=[nbformat.v4.new_code_cell(source)])
    manager = KernelManager(kernel_name='python3')
    manager._kernel_spec = KernelSpec(argv=[sys.executable, '-m', 'ipykernel_launcher', '-f', '{connection_file}'],
                                      display_name='Test Python', language='python')
    nbclient.NotebookClient(scratch, km=manager, timeout=120,
                            resources={'metadata': {'path': str(tmp_path)}}).execute()
    assert sum('image/png' in output.get('data', {}) for output in scratch.cells[0].outputs) == 2
    assert notebook_path.read_bytes() == original


def test_source_centered_stacking_matches_independent_poisson_calculations():
    from itertools import product
    from scipy.stats import poisson
    from examples.chandra_point_source_catalog.chandra_point_source_catalog import compare_source_centered_stacking

    result = compare_source_centered_stacking(seed=173, numbswep=40000)
    counts = result['source_counts']
    observed = result['cutouts'][:, 1, 1]
    np.testing.assert_array_equal(result['stacked_cutout'], result['cutouts'].sum(axis=0))
    assert result['cutouts'].shape == (2, 3, 3)
    np.testing.assert_array_equal(result['expected'][:, 1, 1], [4., 4.])
    prior = poisson.pmf(counts, result['prior_mean'])
    full_likelihood = []
    for count in counts:
        values = []
        for assignment in product(range(2), repeat=count):
            rates = result['background'] + result['source_flux'] * np.bincount(assignment, minlength=2)
            values.append(np.prod(poisson.pmf(observed, rates)))
        full_likelihood.append(np.mean(values))
    exact = prior * full_likelihood
    exact /= exact.sum()
    stack = prior * poisson.pmf(observed.sum(), 2 * result['background'] + result['source_flux'] * counts)
    stack /= stack.sum()
    np.testing.assert_allclose(result['exact_catalog_posterior'], exact, rtol=1e-13, atol=1e-15)
    np.testing.assert_allclose(result['stacked_posterior'], stack, rtol=1e-13, atol=1e-15)
    np.testing.assert_allclose(result['catalog_posterior'], exact, atol=0.04, rtol=0.)
    assert result['sampler']['acceptance_counts']['birth'] > 0
    assert result['sampler']['acceptance_counts']['death'] > 0


def test_source_centered_stacking_with_psf_wings_matches_independent_poisson_calculations():
    from itertools import product
    from scipy.stats import poisson
    from examples.chandra_point_source_catalog.chandra_point_source_catalog import compare_source_centered_stacking

    result = compare_source_centered_stacking(seed=173, numbswep=40000, psf_sigma_pixels=0.8)
    template = result['psf_template']
    assert 0. < template[0, 0] < template[1, 1] and 0. < template.sum() < 1.
    np.testing.assert_allclose(result['expected'], np.broadcast_to(
        result['background'] + result['source_flux'] * template, (2, 3, 3)))
    np.testing.assert_array_equal(result['stacked_cutout'], result['cutouts'].sum(axis=0))
    counts = result['source_counts']
    prior = poisson.pmf(counts, result['prior_mean'])
    full_likelihood = []
    for count in counts:
        values = []
        for assignment in product(range(2), repeat=count):
            occupancy = np.bincount(assignment, minlength=2)
            rates = result['background'] + result['source_flux'] * occupancy[:, None, None] * template
            values.append(np.prod(poisson.pmf(result['cutouts'], rates)))
        full_likelihood.append(np.mean(values))
    exact = prior * full_likelihood
    exact /= exact.sum()
    stack_rates = 2 * result['background'] + result['source_flux'] * counts[:, None, None] * template
    stack = prior * np.prod(poisson.pmf(result['stacked_cutout'], stack_rates), axis=(1, 2))
    stack /= stack.sum()
    np.testing.assert_allclose(result['exact_catalog_posterior'], exact, rtol=1e-13, atol=1e-15)
    np.testing.assert_allclose(result['stacked_posterior'], stack, rtol=1e-13, atol=1e-15)
    np.testing.assert_allclose(result['catalog_posterior'], exact, atol=0.04, rtol=0.)
    assert result['sampler']['acceptance_counts']['birth'] > 0
    assert result['sampler']['acceptance_counts']['death'] > 0


@pytest.mark.parametrize('sigma', [None, 0.8])
def test_source_centered_stacking_with_variable_flux_matches_independent_integrals(sigma):
    from scipy.integrate import quad
    from scipy.stats import binom, irwinhall, poisson
    from examples.chandra_point_source_catalog.chandra_point_source_catalog import compare_source_centered_stacking

    result = compare_source_centered_stacking(seed=173, numbswep=40000, psf_sigma_pixels=sigma,
                                              flux_bounds=(1., 5.))
    np.testing.assert_array_equal(result['true_source_fluxes'], [2., 4.])
    assert result['flux_bounds'] == (1., 5.) and result['source_flux'] is None
    assert result['catalog_reference_method'] == 'quadrature'
    template = result['psf_template']
    np.testing.assert_allclose(result['expected'], result['background']
                               + result['true_source_fluxes'][:, None, None] * template)
    np.testing.assert_array_equal(result['stacked_cutout'], result['cutouts'].sum(axis=0))

    def integrated_likelihood(count, observed, background):
        def likelihood(total_flux):
            return np.prod(poisson.pmf(observed, background + total_flux * template))

        if count == 0:
            return likelihood(0.)
        return quad(lambda value: irwinhall.pdf(value, count) * likelihood(count + 4. * value),
                    0., count, points=np.arange(1, count), epsabs=1e-30, epsrel=1e-10)[0]

    prior = poisson.pmf(result['source_counts'], result['prior_mean'])
    independent = []
    stacked = []
    for count in result['source_counts']:
        independent.append(sum(
            binom.pmf(first, count, 0.5)
            * integrated_likelihood(first, result['cutouts'][0], result['background'])
            * integrated_likelihood(count - first, result['cutouts'][1], result['background'])
            for first in range(count + 1)
        ))
        stacked.append(integrated_likelihood(count, result['stacked_cutout'], 2 * result['background']))
    independent = prior * independent
    independent /= independent.sum()
    stacked = prior * stacked
    stacked /= stacked.sum()
    np.testing.assert_allclose(result['exact_catalog_posterior'], independent, rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(result['stacked_posterior'], stacked, rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(result['catalog_posterior'], independent, atol=0.04, rtol=0.)
    for catalog in result['sampler']['catalog_samples']:
        assert catalog.shape[1] == 2
        assert np.all((catalog[:, 1] >= 1.) & (catalog[:, 1] <= 5.))
    assert result['sampler']['acceptance_counts']['birth'] > 0
    assert result['sampler']['acceptance_counts']['death'] > 0


def test_source_centered_stacking_reuses_shared_input_validation(monkeypatch):
    from unittest.mock import Mock
    from tdpy.numerics import has_masked_or_complex_values
    from examples.chandra_point_source_catalog import chandra_point_source_catalog as example

    sigma = np.ma.array(0.8, mask=False)
    bounds = np.ma.array([1., 5.], mask=False)
    monkeypatch.setattr(example, 'has_masked_or_complex_values',
                        lambda value: np.ma.is_masked(value) or np.iscomplexobj(value))
    expected = example.compare_source_centered_stacking(seed=173, numbswep=20,
                                                        psf_sigma_pixels=sigma, flux_bounds=bounds)
    shared = Mock(wraps=has_masked_or_complex_values)
    monkeypatch.setattr(example, 'has_masked_or_complex_values', shared)
    actual = example.compare_source_centered_stacking(seed=173, numbswep=20,
                                                      psf_sigma_pixels=sigma, flux_bounds=bounds)
    for key in ('cutouts', 'stacked_cutout', 'expected', 'source_counts', 'true_source_fluxes',
                'psf_template', 'stacked_posterior', 'exact_catalog_posterior', 'catalog_posterior'):
        np.testing.assert_array_equal(actual[key], expected[key])
    np.testing.assert_array_equal(actual['sampler']['component_counts'], expected['sampler']['component_counts'])
    assert len(shared.call_args_list) == 2
    assert shared.call_args_list[0].args[0] is sigma
    assert shared.call_args_list[1].args[0] is bounds


@pytest.mark.parametrize('bounds', [(0., 1.), (2., 1.), (1., np.inf), (1., np.nan),
                                    (True, 2.), (1., 2j), [1.], np.ma.array([1., 2.], mask=[0, 1])])
def test_source_centered_stacking_rejects_invalid_flux_bounds(bounds, monkeypatch):
    from unittest.mock import Mock
    from tdpy.numerics import has_masked_or_complex_values
    from examples.chandra_point_source_catalog import chandra_point_source_catalog as example

    shared = Mock(wraps=has_masked_or_complex_values)
    monkeypatch.setattr(example, 'has_masked_or_complex_values', shared)
    with pytest.raises(ValueError, match='flux_bounds'):
        example.compare_source_centered_stacking(numbswep=5, flux_bounds=bounds)
    shared.assert_called_once_with(bounds)


@pytest.mark.parametrize('sigma', [0., -1., np.nan, np.inf, True, 1j, np.ma.masked, [0.8]])
def test_source_centered_stacking_rejects_invalid_psf(sigma, monkeypatch):
    from unittest.mock import Mock
    from tdpy.numerics import has_masked_or_complex_values
    from examples.chandra_point_source_catalog import chandra_point_source_catalog as example

    shared = Mock(wraps=has_masked_or_complex_values)
    monkeypatch.setattr(example, 'has_masked_or_complex_values', shared)
    with pytest.raises(ValueError, match='psf_sigma_pixels'):
        example.compare_source_centered_stacking(numbswep=5, psf_sigma_pixels=sigma)
    shared.assert_called_once_with(sigma)


@pytest.mark.parametrize('sigma', [None, 0.8])
def test_source_centered_stacking_plot_uses_computed_posteriors(sigma):
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from examples.chandra_point_source_catalog.chandra_point_source_catalog import (
        compare_source_centered_stacking, plot_source_centered_stacking,
    )

    result = compare_source_centered_stacking(seed=173, numbswep=1000, psf_sigma_pixels=sigma)
    figure = plot_source_centered_stacking(result)
    try:
        np.testing.assert_array_equal(figure.axes[0].images[0].get_array(), result['stacked_cutout'])
        assert figure.axes[0].images[0].get_extent() == [-1.5, 1.5, -1.5, 1.5]
        for line, key, offset in zip(figure.axes[1].lines[:3],
                                     ('stacked_posterior', 'exact_catalog_posterior', 'catalog_posterior'),
                                     (-0.2, 0.0, 0.2)):
            np.testing.assert_array_equal(line.get_xdata(), result['source_counts'] + offset)
            np.testing.assert_array_equal(line.get_ydata(), result[key])
            assert line.get_linestyle() == 'None'
        np.testing.assert_array_equal(figure.axes[1].lines[3].get_xdata(), [2, 2])
        assert figure.axes[1].lines[2].get_markerfacecolor() == 'none'
        assert figure.axes[1].lines[0].get_label() == ('Stacked center counts' if sigma is None else 'Stacked pixels')
        canvas = FigureCanvasAgg(figure)
        canvas.draw()
        renderer = canvas.get_renderer()
        for left, right in zip(figure.axes[1].lines[:2], figure.axes[1].lines[1:3]):
            left_x = figure.axes[1].transData.transform((left.get_xdata()[0], 0))[0]
            right_x = figure.axes[1].transData.transform((right.get_xdata()[0], 0))[0]
            minimum = (left.get_markersize() + right.get_markersize()) * figure.dpi / 144.
            assert right_x - left_x > minimum
        legend = figure.legends[0].get_window_extent(renderer)
        assert all(not legend.overlaps(axis.get_tightbbox(renderer)) for axis in figure.axes)
        assert not figure.axes[1].yaxis.label.get_window_extent(renderer).overlaps(
            figure.axes[2].yaxis.label.get_window_extent(renderer))
    finally:
        plt.close(figure)


def test_source_centered_stacking_notebook_cell_runs_in_fresh_kernel(tmp_path):
    import sys
    from pathlib import Path
    from jupyter_client import KernelManager
    from jupyter_client.kernelspec import KernelSpec

    nbformat = pytest.importorskip('nbformat')
    nbclient = pytest.importorskip('nbclient')
    notebook_path = (Path(__file__).resolve().parents[1] / 'examples' / 'chandra_point_source_catalog'
                     / 'chandra_point_source_catalog.ipynb')
    original = notebook_path.read_bytes()
    notebook = nbformat.reads(original.decode('utf-8'), as_version=4)
    nbformat.validate(notebook)
    cells = [cell for cell in notebook.cells if cell.source.startswith('run_source_centered_stacking = False')]
    assert len(cells) == 1
    assert cells[0].metadata['id'] == cells[0].id and cells[0].metadata['language'] == 'python'
    source = cells[0].source.replace('run_source_centered_stacking = False', 'run_source_centered_stacking = True')
    source = source.replace('seed=173, numbswep=30000', 'seed=173, numbswep=1000')
    source += '''
import numpy as np
assert comparison['flux_bounds'] == (1., 5.)
np.testing.assert_array_equal(comparison['true_source_fluxes'], [2., 4.])
assert comparison['catalog_reference_method'] == 'quadrature'
np.testing.assert_array_equal(figure.axes[0].images[0].get_array(), comparison['stacked_cutout'])
for line, key, offset in zip(figure.axes[1].lines[:3], ('stacked_posterior', 'exact_catalog_posterior', 'catalog_posterior'), (-0.2, 0.0, 0.2)):
    np.testing.assert_array_equal(line.get_xdata(), comparison['source_counts'] + offset)
    np.testing.assert_array_equal(line.get_ydata(), comparison[key])
'''
    scratch = nbformat.v4.new_notebook(cells=[nbformat.v4.new_code_cell(source)])
    manager = KernelManager(kernel_name='python3')
    manager._kernel_spec = KernelSpec(argv=[sys.executable, '-m', 'ipykernel_launcher', '-f', '{connection_file}'],
                                      display_name='Test Python', language='python')
    nbclient.NotebookClient(scratch, km=manager, timeout=120,
                            resources={'metadata': {'path': str(tmp_path)}}).execute()
    assert sum('image/png' in output.get('data', {}) for output in scratch.cells[0].outputs) == 1
    assert notebook_path.read_bytes() == original


def test_source_flux_floor_information_matches_direct_joint_kl():
    from scipy.integrate import quad
    from scipy.stats import poisson
    from examples.chandra_point_source_catalog.chandra_point_source_catalog import source_flux_floor_information

    result = source_flux_floor_information()
    for index, floor in enumerate(result['floors']):
        upper = result['maximum_flux']
        null_weight = 0.5 * poisson.pmf(result['observed'], result['background'])

        def density(flux):
            return 0.5 * poisson.pmf(result['observed'], result['background'] + flux) / (upper - floor)

        evidence = null_weight + quad(density, floor, upper)[0]
        null_posterior = null_weight / evidence
        null_kl = null_posterior * np.log(null_posterior / 0.5)
        source_kl = quad(lambda flux: density(flux) / evidence * np.log(
            (density(flux) / evidence) / (0.5 / (upper - floor))
        ), floor, upper)[0]
        np.testing.assert_allclose(result['evidence'][index], evidence, rtol=1e-12)
        np.testing.assert_allclose(result['information_nats'][index], null_kl + source_kl, atol=1e-12)
    assert np.all(result['information_nats'] >= 0)


@pytest.mark.parametrize('index', [0, -1])
def test_source_flux_floor_information_matches_pcat_samples(index):
    from scipy.stats import poisson
    from examples.chandra_point_source_catalog.chandra_point_source_catalog import source_flux_floor_information
    from pcat.transdimensional import sample_catalog

    reference = source_flux_floor_information()
    floor = reference['floors'][index]

    def likelihood(base, catalog):
        flux = catalog[0, 0] if len(catalog) else 0.0
        return poisson.logpmf(reference['observed'], reference['background'] + flux)

    samples = sample_catalog(
        likelihood, [[0.0, 1.0]], [[floor, reference['maximum_flux']]],
        maximum_components=1, count_prior_mean=1.0,
        number_steps=30000, burn_steps=3000, thinning=2, seed=35,
    )
    log_likelihoods = np.array([likelihood(None, catalog) for catalog in samples['catalog_samples']])
    measured = log_likelihoods.mean() - np.log(reference['evidence'][index])
    np.testing.assert_allclose(measured, reference['information_nats'][index], atol=0.06, rtol=0.0)
    assert samples['acceptance_counts']['birth'] > 500
    assert samples['acceptance_counts']['death'] > 500


@pytest.mark.parametrize('infer_normalization', [False, True])
def test_double_power_law_example_reuses_log_density_sum(infer_normalization, monkeypatch):
    from unittest.mock import Mock
    from examples.chandra_point_source_catalog import chandra_point_source_catalog as example
    from tdpy.statistics import sum_log_density

    monkeypatch.setattr(example, 'sum_log_density', lambda density: np.log(density).sum())
    expected = example.run_double_power_law_flux_example(
        seed=17, numbswep=60, infer_normalization=infer_normalization)
    shared = Mock(wraps=sum_log_density)
    monkeypatch.setattr(example, 'sum_log_density', shared)
    actual = example.run_double_power_law_flux_example(
        seed=17, numbswep=60, infer_normalization=infer_normalization)
    assert actual.keys() == expected.keys()
    for key in actual:
        np.testing.assert_equal(actual[key], expected[key])
        if isinstance(actual[key], np.ndarray):
            assert actual[key].dtype == expected[key].dtype
    assert shared.call_count > 0
    assert all(type(call.args[0]) is np.ndarray for call in shared.call_args_list)


def test_double_power_law_example_samples_synthetic_flux_shape():
    from examples.chandra_point_source_catalog.chandra_point_source_catalog import run_double_power_law_flux_example

    result = run_double_power_law_flux_example(seed=17, numbswep=1500)
    repeated = run_double_power_law_flux_example(seed=17, numbswep=1500)
    assert result['fluxes'].shape == (100,)
    assert np.all((result['fluxes'] >= 1.0) & (result['fluxes'] <= 100.0))
    assert np.any(result['fluxes'] < 10.0) and np.any(result['fluxes'] > 10.0)
    assert result['samples'].shape == (1200, 2)
    assert np.isfinite(result['log_posterior']).all()
    assert np.array_equal(result['fluxes'], repeated['fluxes'])
    assert np.array_equal(result['samples'], repeated['samples'])
    assert np.all(result['component_counts'] == 0)


def test_double_power_law_example_matches_grid_posterior():
    from examples.chandra_point_source_catalog.chandra_point_source_catalog import run_double_power_law_flux_example
    from tdpy.numerics import pdfn_dpow

    result = run_double_power_law_flux_example(seed=17, numbswep=25000)
    lower_grid = np.linspace(0.0, 2.0, 101)
    upper_grid = np.linspace(0.5, 4.0, 141)
    log_grid = np.array([
        [np.log(pdfn_dpow(result['fluxes'], 1.0, 100.0, 10.0, lower, upper)).sum()
         for upper in upper_grid] for lower in lower_grid
    ])
    weights = np.exp(log_grid - log_grid.max())
    weights /= weights.sum()
    grid_mean = np.array([(weights.sum(axis=1) * lower_grid).sum(),
                          (weights.sum(axis=0) * upper_grid).sum()])
    np.testing.assert_allclose(result['samples'].mean(axis=0), grid_mean, atol=0.12, rtol=0.0)


def test_double_power_law_example_infers_poisson_normalization():
    from scipy.integrate import quad
    from scipy.stats import poisson
    from tdpy.numerics import pdfn_dpow
    from examples.chandra_point_source_catalog.chandra_point_source_catalog import run_double_power_law_flux_example

    result = run_double_power_law_flux_example(seed=17, numbswep=25000, infer_normalization=True)
    source_count = np.random.default_rng(17).poisson(100.)
    assert len(result['fluxes']) == source_count
    assert result['samples'].shape == (20000, 3)
    assert np.isfinite(result['log_posterior']).all()
    normalization = quad(lambda rate: poisson.pmf(source_count, rate), 50., 150.)[0]
    expected_mean = quad(lambda rate: rate * poisson.pmf(source_count, rate), 50., 150.)[0] / normalization
    assert result['samples'][:, 2].mean() == pytest.approx(expected_mean, abs=2.)
    lower_grid = np.linspace(0.0, 2.0, 101)
    upper_grid = np.linspace(0.5, 4.0, 141)
    log_grid = np.array([
        [np.log(pdfn_dpow(result['fluxes'], 1.0, 100.0, 10.0, lower, upper)).sum()
         for upper in upper_grid] for lower in lower_grid
    ])
    weights = np.exp(log_grid - log_grid.max())
    weights /= weights.sum()
    expected_slopes = [(weights.sum(axis=1) * lower_grid).sum(),
                       (weights.sum(axis=0) * upper_grid).sum()]
    np.testing.assert_allclose(result['samples'][:, :2].mean(axis=0), expected_slopes, atol=0.12, rtol=0.0)


def test_double_power_law_notebook_renders_all_parameters(monkeypatch):
    import json
    from pathlib import Path
    import IPython.display
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    notebook_path = (Path(__file__).resolve().parents[1] / 'examples' / 'chandra_point_source_catalog'
                     / 'chandra_point_source_catalog.ipynb')
    notebook = json.loads(notebook_path.read_text())
    sources = [''.join(cell['source']) for cell in notebook['cells'] if cell['cell_type'] == 'code']
    source = next(source for source in sources if source.startswith('run_double_power_law = False'))
    monkeypatch.setattr(IPython.display, 'display', lambda *args: None)
    namespace = {}
    exec(compile(source.replace('run_double_power_law = False', 'run_double_power_law = True', 1),
                 str(notebook_path), 'exec'), namespace)
    figure = namespace['figure']
    canvas = FigureCanvasAgg(figure)
    canvas.draw()
    assert namespace['population']['samples'].shape == (20000, 3)
    assert [axis.get_xlabel() for axis in figure.axes] == [
        'Lower-flux slope', 'Upper-flux slope', 'Expected source count']
    assert all(sum(patch.get_height() for patch in axis.patches) == 20000 for axis in figure.axes)
    legend = figure.legends[0].get_window_extent(canvas.get_renderer())
    assert all(not legend.overlaps(axis.get_window_extent()) for axis in figure.axes)
    assert 0 <= legend.x0 < legend.x1 <= figure.bbox.width
    assert 0 <= legend.y0 < legend.y1 <= figure.bbox.height


def test_single_star_scene_is_centered_in_a_15_by_15_image():
    first = make_single_star_scene(seed=17)
    repeated = make_single_star_scene(seed=17)

    assert first["image_shape"] == (15, 15)
    assert first["source_position_pixels"] == (7.0, 7.0)
    assert first["source_parameters"].shape == (1, 3)
    assert np.unravel_index(np.argmax(first["source_counts"]), first["image_shape"]) == (7, 7)
    assert first["observed_counts"].shape == (15, 15)
    assert np.array_equal(first["observed_counts"], repeated["observed_counts"])


@pytest.mark.parametrize('mode', ['background', 'fixed_psf', 'floating_psf'])
def test_example_poisson_callbacks_match_direct_pixel_likelihood(mode):
    from types import SimpleNamespace
    from examples.chandra_point_source_catalog.chandra_point_source_catalog import (
        _background_log_likelihood, _single_star_log_likelihood,
    )
    from pcat.image import forward_model_image

    scene = make_single_star_scene(seed=17)
    state = SimpleNamespace(**scene)
    if mode == 'background':
        expected = scene['source_counts'] + 0.7
        actual = _background_log_likelihood(state, None, [0.7])
    else:
        values = [105.0, 0.7]
        template = scene['unit_source_template']
        if mode == 'floating_psf':
            values.append(1.1)
            template = forward_model_image(scene['unit_source_image'], 1.1)['observed_image']
        expected = template * values[0] + values[1]
        actual = _single_star_log_likelihood(state, None, values)
    observed = scene['observed_counts']
    reference = np.sum(observed * np.log(expected) - expected)
    np.testing.assert_allclose(actual, reference, rtol=1e-14, atol=1e-14)


@pytest.mark.parametrize('float_psf', [False, True])
def test_single_star_posterior_mean_field_averages_each_sample(float_psf):
    from examples.chandra_point_source_catalog.chandra_point_source_catalog import _single_star_posterior_mean_field
    from pcat.image import forward_model_image

    scene = make_single_star_scene(seed=17)
    samples = np.array([[80., 0.4, 0.5], [160., 0.9, 1.1]])
    if float_psf:
        expected = np.mean([
            forward_model_image(scene['unit_source_image'], width)['observed_image'] * flux + background
            for flux, background, width in samples
        ], axis=0)
    else:
        samples = samples[:, :2]
        expected = np.mean([scene['unit_source_template'] * flux + background
                            for flux, background in samples], axis=0)
    np.testing.assert_allclose(_single_star_posterior_mean_field(scene, samples), expected,
                               rtol=1e-14, atol=1e-14)


@pytest.mark.parametrize("float_psf", [False, True])
def test_single_star_inference_runs_pcat_and_saves_summary(tmp_path, float_psf, monkeypatch):
    import json
    from unittest.mock import Mock
    from tdpy.statistics import quantile_triplet
    from examples.chandra_point_source_catalog import chandra_point_source_catalog as example
    from tdpy.paths import utc_random_run_tag

    assert example.utc_random_run_tag is utc_random_run_tag
    tag = Mock(return_value='20261129_123456_abcdef01')
    monkeypatch.setattr(example, 'utc_random_run_tag', tag)
    shared = Mock(wraps=quantile_triplet)
    monkeypatch.setattr(example, 'quantile_triplet', shared)
    result = run_single_star_15x15(
        output_root=tmp_path / "runs", example_root=tmp_path / "examples",
        seed=17, numbswep=1000, float_psf=float_psf,
    )
    assert result['run_directory'].name == '20261129_123456_abcdef01'
    tag.assert_called_once_with()
    summary_path = result["run_directory"] / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))

    assert result["figure_path"].is_file()
    assert result["field_comparison_path"].is_file()
    assert (result["run_directory"] / summary["field_comparison_file"]).is_file()
    assert summary["image_shape"] == [15, 15]
    assert summary["source_count"] == 1
    assert summary["source_position_pixels"] == [7.0, 7.0]
    assert summary["retained_draws"] > 0
    assert len(summary["posterior_quantiles"]["source_flux_counts"]) == 3
    assert summary["psf_mode"] == ("sampled" if float_psf else "fixed")
    assert shared.call_count == 1 and shared.call_args.kwargs == {'axis': 0}
    expected = np.quantile(shared.call_args.args[0], (0.16, 0.5, 0.84), axis=0)
    for index, name in enumerate(('source_flux_counts', 'background_counts_per_pixel')):
        np.testing.assert_array_equal(summary['posterior_quantiles'][name], expected[:, index])
    if float_psf:
        assert len(summary["posterior_quantiles"]["psf_sigma_pixels"]) == 3
        np.testing.assert_array_equal(summary['posterior_quantiles']['psf_sigma_pixels'], expected[:, 2])


@pytest.mark.parametrize('verbosity', ['0', '1'])
def test_single_star_narrates_saved_fields(tmp_path, monkeypatch, capsys, verbosity):
    monkeypatch.setenv('TDPY_VERBOSITY', verbosity)
    result = run_single_star_15x15(
        output_root=tmp_path / 'runs', example_root=tmp_path / 'examples', seed=17, numbswep=500,
    )
    output = capsys.readouterr().out
    for name in ('synthetic_scene.npz', 'field_comparison.npz', 'summary.json'):
        message = f"Writing to {result['run_directory'] / name}..."
        assert (message in output) == (verbosity == '1')


def test_fixed_and_floating_psf_fit_the_same_image_with_distinct_parameters(tmp_path):
    from pathlib import Path
    from pcat.image import forward_model_image
    from pcat.main import readfile, retr_pathrun

    results = [run_single_star_15x15(
        output_root=tmp_path / "runs", example_root=tmp_path / "examples",
        seed=17, numbswep=1000, float_psf=float_psf,
    ) for float_psf in (False, True)]
    with np.load(results[0]["run_directory"] / "synthetic_scene.npz") as fixed_scene, \
            np.load(results[1]["run_directory"] / "synthetic_scene.npz") as floating_scene:
        assert set(fixed_scene.files) == set(floating_scene.files)
        for name in fixed_scene.files:
            np.testing.assert_array_equal(fixed_scene[name], floating_scene[name])

    for result, parameter_count in zip(results, (2, 3)):
        run_root = Path(retr_pathrun(str(result["run_directory"]), "single_star_15x15"))
        state = readfile(str(run_root / "data" / "outp" / "single_star_15x15" / "gdatfinlpost"))
        samples = np.asarray(state.listpostparagenrscalbase).reshape(-1, parameter_count)
        with np.load(result['run_directory'] / 'synthetic_scene.npz') as scene, \
                np.load(result['run_directory'] / result['summary']['field_comparison_file']) as fields:
            np.testing.assert_array_equal(
                fields['true_expected_counts'],
                scene['source_counts'] + result['summary']['true_background_counts_per_pixel'],
            )
            models = []
            for sample in samples:
                template = (forward_model_image(scene['unit_source_image'], sample[2])['observed_image']
                            if parameter_count == 3 else scene['unit_source_template'])
                models.append(template * sample[0] + sample[1])
            np.testing.assert_allclose(fields['posterior_mean_counts'], np.mean(models, axis=0),
                                       rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(
            np.quantile(samples[:, 0], [0.16, 0.5, 0.84]),
            result["summary"]["posterior_quantiles"]["source_flux_counts"],
        )
        if parameter_count == 3:
            assert np.ptp(samples[:, 2]) > 0.
            assert np.all((samples[:, 2] >= 0.4) & (samples[:, 2] <= 1.2))
            np.testing.assert_allclose(
                np.quantile(samples[:, 2], [0.16, 0.5, 0.84]),
                result["summary"]["posterior_quantiles"]["psf_sigma_pixels"],
            )


@pytest.mark.parametrize('float_psf', [False, True])
def test_single_star_psf_figure_legend_clears_all_panels(tmp_path, monkeypatch, float_psf):
    import pcat.demo
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    original = pcat.demo.save_example_figure
    checked = []
    comparison_points = []

    def inspect(figure, *args, **kwargs):
        if args[1].startswith('single_star_field_comparison_'):
            comparison_points.append(np.asarray(figure.axes[0].collections[0].get_offsets()))
            return original(figure, *args, **kwargs)
        FigureCanvasAgg(figure)
        figure.canvas.draw()
        renderer = figure.canvas.get_renderer()
        assert len(figure.legends) == 1
        assert len(figure.axes) == (5 if float_psf else 4)
        legend = figure.legends[0].get_window_extent(renderer)
        assert all(not legend.overlaps(axis.get_tightbbox(renderer)) for axis in figure.axes)
        assert legend.x0 >= 0 and legend.y0 >= 0
        assert legend.x1 <= figure.bbox.width and legend.y1 <= figure.bbox.height
        assert figure.legends[0].get_frame().get_alpha() == 1.
        assert figure.axes[1].get_ylabel() == ''
        checked.append(True)
        return original(figure, *args, **kwargs)

    monkeypatch.setattr(pcat.demo, 'save_example_figure', inspect)
    result = run_single_star_15x15(
        output_root=tmp_path / 'runs', example_root=tmp_path / 'examples',
        seed=17, numbswep=500, float_psf=float_psf,
    )
    assert checked == [True] and result['figure_path'].is_file()
    with np.load(result['run_directory'] / result['summary']['field_comparison_file']) as fields:
        np.testing.assert_array_equal(comparison_points[0][:, 0], fields['true_expected_counts'].ravel())
        np.testing.assert_array_equal(comparison_points[0][:, 1], fields['posterior_mean_counts'].ravel())


@pytest.mark.parametrize('verbosity', ['0', '1'])
def test_background_cut_narrates_saved_files(tmp_path, monkeypatch, capsys, verbosity):
    monkeypatch.setenv('TDPY_VERBOSITY', verbosity)
    result = run_background_cut_comparison(
        output_root=tmp_path / 'runs', example_root=tmp_path, seed=173, numbswep=500,
    )
    output = capsys.readouterr().out
    for name in ('synthetic_scene.npz', 'summary.json'):
        message = f"Writing to {result['run_directory'] / name}..."
        assert (message in output) == (verbosity == '1')
        assert (result['run_directory'] / name).is_file()


def test_background_cut_example_runs_pcat_and_matches_grid_reference(tmp_path, monkeypatch):
    from unittest.mock import Mock
    from tdpy.statistics import quantile_triplet
    from examples.chandra_point_source_catalog import chandra_point_source_catalog as example
    from tdpy.paths import utc_random_run_tag

    assert example.utc_random_run_tag is utc_random_run_tag
    tag = Mock(return_value='20261129_123456_abcdef01')
    monkeypatch.setattr(example, 'utc_random_run_tag', tag)
    shared = Mock(wraps=quantile_triplet)
    monkeypatch.setattr(example, 'quantile_triplet', shared)
    result = run_background_cut_comparison(
        output_root=tmp_path / "runs",
        example_root=tmp_path,
        seed=173,
        numbswep=3000,
    )
    assert result['run_directory'].name == '20261129_123456_abcdef01'
    tag.assert_called_once_with()
    fits = result["summary"]["fits"]
    assert shared.call_count == len(fits)
    for call_args, fit in zip(shared.call_args_list, fits.values()):
        assert call_args.kwargs == {}
        np.testing.assert_array_equal(fit['sample_quantiles'],
                                      np.quantile(call_args.args[0], (0.16, 0.5, 0.84)))

    assert result["figure_path"].is_file()
    assert (result["run_directory"] / "summary.json").is_file()
    assert np.allclose(
        fits["1.0"]["sample_quantiles"],
        fits["1.0"]["grid_reference_quantiles"],
        atol=0.08,
    )
    assert np.allclose(
        fits["10.0"]["sample_quantiles"],
        fits["10.0"]["grid_reference_quantiles"],
        atol=0.08,
    )
    assert 0.35 < fits["10.0"]["sample_quantiles"][1] - fits["1.0"]["sample_quantiles"][1] < 0.55


def test_transdimensional_flux_floor_comparison_uses_one_scene_and_bounded_catalogs(tmp_path, monkeypatch, capsys):
    import hashlib
    import json
    from pathlib import Path
    import pcat.image
    import pcat.transdimensional
    from unittest.mock import Mock, call
    import tdpy.serialization as serialization
    from tdpy.statistics import quantile_triplet
    from tdpy.paths import utc_random_run_tag
    from examples.chandra_point_source_catalog import chandra_point_source_catalog as example
    from examples.chandra_point_source_catalog.chandra_point_source_catalog import run_flux_floor_catalog_comparison

    assert example.utc_random_run_tag is utc_random_run_tag
    tag = Mock(return_value='20261129_123456_abcdef01')
    monkeypatch.setattr(example, 'utc_random_run_tag', tag)
    shared = Mock(wraps=serialization.file_sha256)
    monkeypatch.setattr(serialization, 'file_sha256', shared)
    shared_quantiles = Mock(wraps=quantile_triplet)
    monkeypatch.setattr(example, 'quantile_triplet', shared_quantiles)
    monkeypatch.setenv('TDPY_VERBOSITY', '0')
    result = run_flux_floor_catalog_comparison(
        output_root=tmp_path / 'runs', example_root=tmp_path / 'examples', seed=17, numbswep=1000,
    )
    assert result['run_directory'].name == '20261129_123456_abcdef01'
    tag.assert_called_once_with()
    assert result['figure_path'].is_file()
    assert (result['run_directory'] / 'summary.json').is_file()
    summary = result['summary']
    assert json.loads((result['run_directory'] / 'summary.json').read_text()) == summary
    assert summary['true_minimum_flux'] == 20.
    assert summary['fitted_minimum_fluxes'] == [5., 40.]
    for name, path in {'example': example.__file__, 'sampler': pcat.transdimensional.__file__,
                       'image_model': pcat.image.__file__}.items():
        assert summary['source_sha256'][name] == hashlib.sha256(Path(path).read_bytes()).hexdigest()
    source_paths = [Path(example.__file__), Path(pcat.transdimensional.__file__), Path(pcat.image.__file__)]
    assert shared.call_args_list == [call(path) for path in source_paths] * 2
    assert capsys.readouterr().out == ''
    with np.load(result['run_directory'] / 'samples.npz', allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved['observed_counts'], np.random.default_rng(17).poisson(saved['true_counts']))
        np.testing.assert_array_equal(saved['true_sources'][:, 2], [20., 70.])
        for lower, posterior in result['posteriors'].items():
            tag = str(int(float(lower)))
            np.testing.assert_array_equal(saved[f'counts_fmin_{tag}'], posterior['component_counts'])
            np.testing.assert_array_equal(saved[f'background_fmin_{tag}'], posterior['base_samples'][:, 0])
            np.testing.assert_array_equal(saved[f'count_trace_fmin_{tag}'], posterior['count_trace'])
            np.testing.assert_array_equal(saved[f'log_posterior_fmin_{tag}'], posterior['log_posterior'])
            for index, catalog in enumerate(posterior['catalog_samples']):
                np.testing.assert_array_equal(saved[f'catalogs_fmin_{tag}'][index, :len(catalog)], catalog)
                assert np.isnan(saved[f'catalogs_fmin_{tag}'][index, len(catalog):]).all()
    for lower, posterior in result['posteriors'].items():
        assert len(posterior['catalog_samples']) > 0
        np.testing.assert_array_equal(summary['fits'][lower]['background_quantiles'],
                                      np.quantile(posterior['base_samples'][:, 0], [0.16, 0.5, 0.84]))
        assert summary['fits'][lower]['retained_count_changes'] == np.count_nonzero(
            np.diff(posterior['component_counts'])
        )
        for catalog in posterior['catalog_samples']:
            assert catalog.shape[1] == 3
            assert np.all((catalog[:, 2] >= float(lower)) & (catalog[:, 2] <= 100.))
    assert result['posteriors']['5.0']['base_samples'].shape[0] == result['posteriors']['40.0']['base_samples'].shape[0]
    assert shared_quantiles.call_count == len(result['posteriors'])
    for call_args, posterior in zip(shared_quantiles.call_args_list, result['posteriors'].values()):
        np.testing.assert_array_equal(call_args.args[0], posterior['base_samples'][:, 0])


def test_flux_floor_comparison_can_fit_a_background_only_scene(tmp_path):
    from examples.chandra_point_source_catalog.chandra_point_source_catalog import run_flux_floor_catalog_comparison

    result = run_flux_floor_catalog_comparison(
        example_root=tmp_path / 'examples', seed=17, numbswep=5000, null_sources=True,
    )
    assert result['run_directory'].parent == tmp_path / 'examples' / 'data' / 'null_source_catalog'
    assert result['figure_path'].name.startswith('pcat_null_source_catalog_')
    assert result['summary']['true_sources'] == []
    assert result['summary']['true_minimum_flux'] is None
    assert 'unchanged retained count does not demonstrate exploration' in result['summary']['interpretation']
    with np.load(result['run_directory'] / 'samples.npz', allow_pickle=False) as saved:
        assert saved['true_sources'].shape == (0, 3)
        np.testing.assert_array_equal(saved['true_counts'], np.ones((9, 9)))
        np.testing.assert_array_equal(saved['observed_counts'], np.random.default_rng(17).poisson(saved['true_counts']))
    for floor, posterior in result['posteriors'].items():
        assert np.mean(posterior['component_counts'] == 0) > 0
        assert result['summary']['fits'][floor]['count_probabilities'][0] > 0
    assert result['posteriors']['5.0']['acceptance_counts']['birth'] > 0
    assert result['posteriors']['5.0']['acceptance_counts']['death'] > 0


@pytest.mark.parametrize('options', [
    {'numbswep': 499}, {'numbswep': 500.5}, {'numbswep': True},
    {'seed': -1}, {'seed': True}, {'sampler_seed': -1}, {'sampler_seed': True}, {'typefileplot': 'svg'},
    {'null_sources': 1}, {'null_sources': 'yes'},
])
def test_flux_floor_comparison_rejects_invalid_options_before_writing(tmp_path, options):
    from examples.chandra_point_source_catalog.chandra_point_source_catalog import run_flux_floor_catalog_comparison

    with pytest.raises(ValueError):
        run_flux_floor_catalog_comparison(output_root=tmp_path / 'runs', example_root=tmp_path / 'examples', **options)
    assert not list(tmp_path.iterdir())


def test_flux_floor_sampler_seed_keeps_the_simulated_image_fixed(tmp_path):
    from examples.chandra_point_source_catalog.chandra_point_source_catalog import run_flux_floor_catalog_comparison

    results = [run_flux_floor_catalog_comparison(
        output_root=tmp_path / 'runs', example_root=tmp_path / 'examples', seed=17,
        sampler_seed=sampler_seed, numbswep=500,
    ) for sampler_seed in (17, 18)]
    with np.load(results[0]['run_directory'] / 'samples.npz') as first, \
            np.load(results[1]['run_directory'] / 'samples.npz') as second:
        np.testing.assert_array_equal(first['observed_counts'], second['observed_counts'])
        assert not np.array_equal(first['count_trace_fmin_5'], second['count_trace_fmin_5'])
    assert [result['summary']['sampler_seed'] for result in results] == [17, 18]


def test_flux_floor_comparison_refuses_changed_source(tmp_path, monkeypatch):
    from pathlib import Path
    import tdpy.serialization as serialization
    from examples.chandra_point_source_catalog import chandra_point_source_catalog as example

    original = serialization.file_sha256
    example_path = Path(example.__file__)
    reads = []

    def changing_source(path):
        digest = original(path)
        if path == example_path:
            reads.append(True)
            if len(reads) > 1:
                return '0' * 64 if digest != '0' * 64 else '1' * 64
        return digest

    monkeypatch.setattr(serialization, 'file_sha256', changing_source)
    with pytest.raises(RuntimeError, match='source changed'):
        example.run_flux_floor_catalog_comparison(output_root=tmp_path / 'runs',
                                                  example_root=tmp_path / 'examples', numbswep=500)
    assert len(reads) == 2
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize('null_sources', [False, True])
def test_flux_floor_comparison_legend_clears_labels_and_axes(tmp_path, monkeypatch, null_sources):
    import pcat.demo
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from examples.chandra_point_source_catalog.chandra_point_source_catalog import run_flux_floor_catalog_comparison

    original = pcat.demo.save_example_figure
    checked = []

    def inspect(figure, *args, **kwargs):
        FigureCanvasAgg(figure)
        figure.canvas.draw()
        renderer = figure.canvas.get_renderer()
        legend = figure.legends[0]
        bounds = legend.get_window_extent(renderer)
        assert figure.axes[1].get_ylabel() == 'Retained fraction'
        assert [text.get_text() for text in legend.get_texts()] == [
            'Flux floor 5 counts', 'Flux floor 40 counts', 'Injected background']
        assert all(not bounds.overlaps(axis.get_tightbbox(renderer)) for axis in figure.axes)
        assert 0 <= bounds.x0 < bounds.x1 <= figure.bbox.width
        assert 0 <= bounds.y0 < bounds.y1 <= figure.bbox.height
        checked.append(True)
        return original(figure, *args, **kwargs)

    monkeypatch.setattr(pcat.demo, 'save_example_figure', inspect)
    result = run_flux_floor_catalog_comparison(
        output_root=tmp_path / 'runs', example_root=tmp_path / 'examples',
        numbswep=500, null_sources=null_sources,
    )
    assert checked == [True] and result['figure_path'].is_file()


def test_flux_floor_notebook_cell_runs_in_isolated_kernel(tmp_path):
    import sys
    from pathlib import Path
    from jupyter_client import KernelManager
    from jupyter_client.kernelspec import KernelSpec

    nbformat = pytest.importorskip('nbformat')
    nbclient = pytest.importorskip('nbclient')
    notebook_path = (Path(__file__).resolve().parents[1] / 'examples' / 'chandra_point_source_catalog'
                     / 'chandra_point_source_catalog.ipynb')
    before = notebook_path.read_bytes()
    notebook = nbformat.reads(before.decode('utf-8'), as_version=4)
    nbformat.validate(notebook)
    for cell in notebook.cells:
        assert cell.metadata['id'] == cell.id
        assert cell.metadata['language'] == ('markdown' if cell.cell_type == 'markdown' else 'python')
    cells = [cell.source for cell in notebook.cells if 'run_catalog_flux_floor = False' in cell.source]
    assert len(cells) == 1
    source = cells[0].replace('run_catalog_flux_floor = False', 'run_catalog_flux_floor = True')
    source = source.replace('run_null_sources = False', 'run_null_sources = True')
    source = source.replace("run_flux_floor_catalog_comparison'](seed=173, numbswep=6000)",
                            "run_flux_floor_catalog_comparison'](seed=173, numbswep=1000)")
    source = source.replace('seed=173, numbswep=6000, null_sources=True',
                            'seed=173, numbswep=1000, null_sources=True')
    prior_cells = [cell.source for cell in notebook.cells if 'run_prior_comparison = False' in cell.source]
    assert len(prior_cells) == 1
    prior_source = prior_cells[0].replace('run_prior_comparison = False', 'run_prior_comparison = True')
    prior_source += '''
assert set(prior_comparison) == {0.5, 2.0}
for values in prior_comparison.values():
    np.testing.assert_allclose(values['sampled'], values['exact'], atol=0.025, rtol=0.0)
    assert values['result']['acceptance_counts']['birth'] > 500
    assert values['result']['acceptance_counts']['death'] > 500
from matplotlib.backends.backend_agg import FigureCanvasAgg
canvas = FigureCanvasAgg(figure)
canvas.draw()
legend = figure.legends[0].get_window_extent(canvas.get_renderer())
assert all(not legend.overlaps(axis.get_tightbbox(canvas.get_renderer())) for axis in figure.axes)
'''
    information_cells = [cell.source for cell in notebook.cells if 'run_count_information = False' in cell.source]
    assert len(information_cells) == 1
    information_source = information_cells[0].replace('run_count_information = False', 'run_count_information = True')
    information_source += '''
np.testing.assert_array_equal(axis.lines[0].get_xdata(), information['penalties'])
np.testing.assert_array_equal(axis.lines[0].get_ydata(), information['information_nats'])
assert np.all(information['information_nats'] >= 0)
np.testing.assert_array_equal(flux_axis.lines[0].get_xdata(), flux_information['floors'])
np.testing.assert_array_equal(flux_axis.lines[0].get_ydata(), flux_information['information_nats'])
assert np.all(flux_information['information_nats'] >= 0)
'''
    setup = f'''from pathlib import Path
import pcat.demo as demo
original_loader = demo.load_example_namespace
def temporary_loader(name):
    namespace = original_loader(name)
    original_run = namespace['run_flux_floor_catalog_comparison']
    def temporary_run(**kwargs):
        return original_run(output_root=Path({str(tmp_path)!r}) / 'runs',
                            example_root=Path({str(tmp_path)!r}) / 'examples', **kwargs)
    namespace['run_flux_floor_catalog_comparison'] = temporary_run
    return namespace
demo.load_example_namespace = temporary_loader'''
    scratch = nbformat.v4.new_notebook(cells=[nbformat.v4.new_code_cell(setup),
                                              nbformat.v4.new_code_cell(source),
                                              nbformat.v4.new_code_cell(prior_source),
                                              nbformat.v4.new_code_cell(information_source)])
    manager = KernelManager(kernel_name='python3')
    manager._kernel_spec = KernelSpec(argv=[sys.executable, '-m', 'ipykernel_launcher', '-f', '{connection_file}'],
                                      display_name='Test Python', language='python')
    nbclient.NotebookClient(scratch, km=manager, timeout=120,
                            resources={'metadata': {'path': str(tmp_path)}}).execute()
    assert sum('image/png' in output.get('data', {}) for output in scratch.cells[1].outputs) == 2
    assert any('image/png' in output.get('data', {}) for output in scratch.cells[2].outputs)
    assert sum('image/png' in output.get('data', {}) for output in scratch.cells[3].outputs) == 2
    summaries = list((tmp_path / 'runs').glob('*/summary.json'))
    assert len(summaries) == 2
    import json
    assert sorted(len(json.loads(path.read_text())['true_sources']) for path in summaries) == [0, 2]
    assert notebook_path.read_bytes() == before