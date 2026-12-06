import numpy as np
import pytest
from scipy.special import gammaln

from pcat.transdimensional import sample_catalog, sample_catalog_abc


@pytest.mark.parametrize('component_bounds', [[[0., 1.]], [[-2., 3.], [.1, 2.]]])
@pytest.mark.parametrize('seed', [19, 37])
def test_catalog_sampler_reuses_log_density_for_component_volume(component_bounds, seed, monkeypatch):
    from unittest.mock import Mock
    import pcat.transdimensional as sampler
    from tdpy.statistics import sum_log_density

    def likelihood(base, catalog):
        return -.5 * np.sum(base**2) - .1 * np.sum(catalog**2)

    arguments = dict(base_bounds=[[-1., 1.]], component_bounds=component_bounds,
                     maximum_components=2, number_steps=100, burn_steps=20,
                     thinning=2, seed=seed, capture_rng_state=True)
    monkeypatch.setattr(sampler, 'sum_log_density', lambda values: np.log(values).sum())
    expected = sampler.sample_catalog(likelihood, **arguments)
    shared = Mock(wraps=sum_log_density)
    monkeypatch.setattr(sampler, 'sum_log_density', shared)
    actual = sampler.sample_catalog(likelihood, **arguments)

    np.testing.assert_equal(actual, expected)
    shared.assert_called_once()
    np.testing.assert_array_equal(shared.call_args.args[0], np.diff(component_bounds, axis=1)[:, 0])


def test_rejection_abc_recovers_hierarchical_variable_count_posterior():
    def draw_prior(generator):
        rate = generator.choice([0.25, 0.75])
        count = generator.binomial(1, rate)
        return np.array([rate]), np.ones((count, 1))

    def simulate(base, catalog, generator):
        return generator.binomial(1, 0.8 if len(catalog) else 0.1)

    def distance(observed, simulated):
        return abs(observed - simulated)

    result = sample_catalog_abc(1, draw_prior, simulate, distance, tolerance=0.0,
                                number_samples=6000, maximum_proposals=30000, seed=41)
    assert np.mean(result['component_counts']) == pytest.approx(8 / 9, abs=0.02)
    assert np.mean(result['base_samples'][:, 0] == 0.75) == pytest.approx(25 / 36, abs=0.02)
    assert set(result['component_counts']) == {0, 1}
    assert np.all(result['distances'] == 0.0)
    assert result['proposal_count'] > len(result['distances'])


def test_source_count_abc_notebook_matches_independent_probabilities(monkeypatch):
    import json
    from pathlib import Path
    import IPython.display
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from scipy.integrate import quad
    from scipy.stats import poisson

    notebook_path = (Path(__file__).resolve().parents[1] / 'examples' / 'chandra_point_source_catalog'
                     / 'chandra_point_source_catalog.ipynb')
    notebook = json.loads(notebook_path.read_text())
    source = next(''.join(cell['source']) for cell in notebook['cells']
                  if cell['cell_type'] == 'code'
                  and ''.join(cell['source']).startswith('run_abc_source_count = False'))
    monkeypatch.setattr(IPython.display, 'display', lambda *args: None)
    namespace = {}
    exec(compile(source.replace('run_abc_source_count = False', 'run_abc_source_count = True', 1),
                 str(notebook_path), 'exec'), namespace)
    observation = namespace['observed_counts']
    for tolerance, result, reference in zip(namespace['tolerances'], namespace['abc_results'],
                                            namespace['reference_probabilities']):
        counts = np.arange(len(reference))
        weights = []
        for count in counts:
            prior = quad(lambda rate: poisson.pmf(count, rate), 0.2, 3.0)[0] / 2.8
            measured = sum(poisson.pmf(value, 2.0 + 2.0 * count)
                           for value in range(max(0, observation - tolerance), observation + tolerance + 1))
            weights.append(prior * measured)
        expected = np.asarray(weights) / np.sum(weights)
        np.testing.assert_allclose(reference, expected, rtol=1e-10, atol=1e-12)
        observed_frequencies = np.bincount(result['component_counts'], minlength=len(reference))[:len(reference)]
        np.testing.assert_allclose(observed_frequencies / len(result['component_counts']), expected, atol=0.035, rtol=0)
        assert np.all(result['distances'] <= tolerance)
    figure = namespace['figure']
    canvas = FigureCanvasAgg(figure)
    canvas.draw()
    assert len(figure.axes) == 2
    legend = figure.legends[0].get_window_extent(canvas.get_renderer())
    assert all(not legend.overlaps(axis.get_window_extent()) for axis in figure.axes)
    assert 0 <= legend.x0 < legend.x1 <= figure.bbox.width
    assert 0 <= legend.y0 < legend.y1 <= figure.bbox.height


def test_rejection_abc_fails_when_proposal_budget_is_exhausted():
    with pytest.raises(RuntimeError, match='accepted 0 of 2 samples in 3 proposals'):
        sample_catalog_abc(1, lambda rng: (np.array([0.5]), np.empty((0, 1))),
                           lambda base, catalog, rng: 0, lambda observed, simulated: abs(observed - simulated),
                           tolerance=0.0, number_samples=2, maximum_proposals=3, seed=1)


def test_rejection_abc_is_seeded_and_preserves_prior_arrays():
    base = np.array([0.5])
    catalog = np.array([[2.0]])

    def draw_prior(generator):
        return base, catalog

    def simulate(parameters, elements, generator):
        parameters[:] = -1.0
        elements[:] = -1.0
        return generator.uniform()

    arguments = dict(tolerance=0.5, number_samples=20, maximum_proposals=200, seed=9)
    first = sample_catalog_abc(0.0, draw_prior, simulate, lambda observed, simulated: simulated, **arguments)
    second = sample_catalog_abc(0.0, draw_prior, simulate, lambda observed, simulated: simulated, **arguments)
    np.testing.assert_array_equal(first['base_samples'], second['base_samples'])
    np.testing.assert_array_equal(first['distances'], second['distances'])
    assert first['proposal_count'] == second['proposal_count']
    assert all(np.array_equal(sample, catalog) for sample in first['catalog_samples'])
    np.testing.assert_array_equal(base, [0.5])
    np.testing.assert_array_equal(catalog, [[2.0]])


@pytest.mark.parametrize('first,second,expected_dtype', [
    (np.array([2 ** 53 + 1], dtype=np.int64), np.array([0.5]), 'O'),
    (np.array([2 ** 64 - 1], dtype=np.uint64), np.array([-1], dtype=np.int64), 'O'),
    (np.array([2 ** 53], dtype=np.int64), np.array([0.5]), 'f'),
])
def test_rejection_abc_preserves_mixed_numeric_hyperparameters(first, second, expected_dtype):
    originals = [first.copy(), second.copy()]
    draws = iter([first, second])
    result = sample_catalog_abc(
        0, lambda rng: (next(draws), np.empty((0, 1))),
        lambda base, catalog, rng: 0, lambda observed, simulated: 0,
        tolerance=0, number_samples=2, maximum_proposals=2,
    )
    assert result['base_samples'].shape == (2, 1)
    assert result['base_samples'].dtype.kind == expected_dtype
    assert int(result['base_samples'][0, 0]) == int(first[0])
    assert result['base_samples'][1, 0] == second[0]
    np.testing.assert_array_equal(first, originals[0])
    np.testing.assert_array_equal(second, originals[1])


def test_rejection_abc_preserves_large_integer_in_later_hyperparameter():
    draws = iter([np.array([3, 2 ** 53 + 1], dtype=np.int64), np.array([0.5, 1.5])])
    result = sample_catalog_abc(
        0, lambda rng: (next(draws), np.empty((0, 1))),
        lambda base, catalog, rng: 0, lambda observed, simulated: 0,
        tolerance=0, number_samples=2, maximum_proposals=2,
    )
    assert result['base_samples'].shape == (2, 2)
    assert int(result['base_samples'][0, 1]) == 2 ** 53 + 1
    assert result['base_samples'][1, 1] == 1.5


@pytest.mark.parametrize('tolerance', [-1., np.nan, np.inf, 1. + 0.j,
                                       np.ma.array(0.5, mask=True), [0.5], True])
def test_rejection_abc_rejects_invalid_tolerance_before_callbacks(tolerance):
    calls = []
    with pytest.raises(ValueError, match='Tolerance'):
        sample_catalog_abc(0, lambda rng: calls.append(1), lambda *args: 0,
                           lambda *args: 0, tolerance=tolerance, number_samples=1)
    assert not calls


@pytest.mark.parametrize('distance_value', [-1., np.nan, np.inf, 1. + 0.j,
                                            np.ma.array(0.5, mask=True), [0.5], True])
def test_rejection_abc_rejects_invalid_distances(distance_value):
    with pytest.raises(ValueError, match='Distance'):
        sample_catalog_abc(0, lambda rng: (np.array([0.5]), np.empty((0, 1))),
                           lambda *args: 0, lambda *args: distance_value,
                           tolerance=1., number_samples=1, maximum_proposals=1)


@pytest.mark.parametrize('base, catalog', [
    (np.array(0.5), np.empty((0, 1))),
    (np.array([0.5]), np.array([])),
    (np.array([np.nan]), np.empty((0, 1))),
    (np.array([0.5]), np.array([[1. + 0.j]])),
    (np.ma.array([0.5], mask=[True]), np.empty((0, 1))),
    (np.array([0.5]), np.array([[np.complex128(1. + 2.j)]], dtype=object)),
])
def test_rejection_abc_rejects_invalid_prior_draws(base, catalog):
    with pytest.raises(ValueError, match='Prior draws'):
        sample_catalog_abc(0, lambda rng: (base, catalog), lambda *args: 0,
                           lambda *args: 0, tolerance=0., number_samples=1, maximum_proposals=1)


def test_rejection_abc_includes_tolerance_boundary():
    result = sample_catalog_abc(0, lambda rng: (np.array([0.5]), np.empty((0, 1))),
                                lambda *args: 0.5, lambda observed, simulated: simulated,
                                tolerance=0.5, number_samples=1, maximum_proposals=1)
    np.testing.assert_array_equal(result['distances'], [0.5])


def test_rejection_abc_reuses_shared_input_checks(monkeypatch):
    from unittest.mock import Mock
    import pcat.transdimensional as transdimensional

    check = Mock(wraps=transdimensional.has_masked_or_complex_values)
    monkeypatch.setattr(transdimensional, 'has_masked_or_complex_values', check)
    result = sample_catalog_abc(0, lambda rng: (np.array([0.5]), np.empty((0, 1))),
                                lambda *args: 0.5, lambda observed, simulated: simulated,
                                tolerance=0.5, number_samples=1, maximum_proposals=1)
    assert check.call_count == 4
    np.testing.assert_array_equal(result['distances'], [0.5])


def test_rejection_abc_preserves_large_integer_distances():
    distance = np.uint64(2**53 + 1)
    result = sample_catalog_abc(0, lambda rng: (np.array([0.5]), np.empty((0, 1))),
                                lambda *args: 0, lambda *args: distance,
                                tolerance=distance, number_samples=1, maximum_proposals=1)
    assert result['distances'].dtype.kind == 'u'
    assert int(result['distances'][0]) == int(distance)


def test_rejection_abc_preserves_mixed_integer_and_float_distances():
    values = iter([np.uint64(2**53 + 1), np.float64(0.5)])
    result = sample_catalog_abc(0, lambda rng: (np.array([0.5]), np.empty((0, 1))),
                                lambda *args: 0, lambda *args: next(values),
                                tolerance=np.uint64(2**53 + 1), number_samples=2, maximum_proposals=2)
    assert result['distances'].dtype == object
    assert int(result['distances'][0]) == 2**53 + 1
    assert result['distances'][1] == 0.5


@pytest.mark.parametrize('distance, tolerance', [
    (np.uint64(2**53 + 1), np.float64(2**53)),
    (np.float64(2**64), np.uint64(2**64 - 1)),
    (np.uint64(2**53 + 1), np.longdouble(2**53)),
    (np.longdouble(2**64), np.uint64(2**64 - 1)),
])
def test_rejection_abc_compares_large_mixed_numeric_types_exactly(distance, tolerance):
    with pytest.raises(RuntimeError, match='accepted 0 of 1 samples in 1 proposals'):
        sample_catalog_abc(0, lambda rng: (np.array([0.5]), np.empty((0, 1))),
                           lambda *args: 0, lambda *args: distance,
                           tolerance=tolerance, number_samples=1, maximum_proposals=1)


@pytest.mark.parametrize('arguments', [
    {'number_samples': 0}, {'number_samples': True}, {'number_samples': 1.5},
    {'number_samples': 2, 'maximum_proposals': 1}, {'maximum_proposals': 0},
])
def test_rejection_abc_rejects_invalid_sample_budgets(arguments):
    with pytest.raises(ValueError):
        sample_catalog_abc(0, lambda rng: None, lambda *args: 0, lambda *args: 0,
                           tolerance=0., **arguments)


@pytest.mark.parametrize('second_base, second_catalog', [
    (np.array([0.5, 0.6]), np.empty((0, 1))),
    (np.array([0.5]), np.empty((0, 2))),
])
def test_rejection_abc_rejects_changing_parameter_dimensions(second_base, second_catalog):
    draws = iter([(np.array([0.5]), np.empty((0, 1))), (second_base, second_catalog)])
    with pytest.raises(ValueError, match='dimensions fixed'):
        sample_catalog_abc(0, lambda rng: next(draws), lambda *args: 0,
                           lambda *args: 0, tolerance=0., number_samples=2, maximum_proposals=2)


@pytest.mark.parametrize('dtype', [np.int32, np.int64, np.float32, np.float64])
@pytest.mark.parametrize('scalar', [False, True])
def test_poisson_count_log_weights_preserves_arithmetic(dtype, scalar):
    from pcat.transdimensional import poisson_count_log_weights

    counts = np.array([0, 1, 2, 5], dtype=dtype)
    if scalar:
        counts = counts[2]
    original = counts.copy()
    mean = dtype(1.4) if np.issubdtype(dtype, np.floating) else 1.4
    expected = counts * np.log(mean) - gammaln(counts + 1)
    actual = poisson_count_log_weights(counts, mean)
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(counts, original)
    assert type(actual) is type(expected)
    assert np.asarray(actual).dtype == np.asarray(expected).dtype


@pytest.mark.parametrize('initial_catalog', [None, [[1.0, 0.0], [2.0, -1.0]]])
def test_flat_likelihood_recovers_normalized_truncated_poisson_count_prior(initial_catalog):
    mean = 1.4
    result = sample_catalog(lambda base, catalog: 0.0, [[-2.0, 2.0]], [[0.0, 5.0], [-3.0, 3.0]],
                            maximum_components=3, count_prior_mean=mean,
                            number_steps=40000, burn_steps=2000, thinning=2, seed=7,
                            initial_catalog=initial_catalog)
    counts = np.arange(4)
    expected = np.exp(counts * np.log(mean) - gammaln(counts + 1))
    expected /= expected.sum()
    measured = np.bincount(result['component_counts'], minlength=4) / len(result['component_counts'])

    np.testing.assert_allclose(measured, expected, atol=0.025, rtol=0.0)
    assert result['acceptance_counts']['birth'] > 0
    assert result['acceptance_counts']['death'] > 0
    assert all(catalog.shape == (count, 2) for count, catalog in zip(result['component_counts'], result['catalog_samples']))


@pytest.mark.parametrize('prior_mean', [0.5, 2.0])
def test_count_prior_comparison_matches_exact_poisson_posterior(prior_mean):
    observed_counts = 4
    counts = np.arange(5)
    expected_counts = 1.0 + 2.0 * counts
    log_weights = (counts * np.log(prior_mean) - gammaln(counts + 1)
                   + observed_counts * np.log(expected_counts) - expected_counts)
    expected = np.exp(log_weights - np.max(log_weights))
    expected /= expected.sum()

    def likelihood(base, catalog):
        rate = 1.0 + 2.0 * len(catalog)
        return observed_counts * np.log(rate) - rate

    result = sample_catalog(likelihood, [[0.0, 1.0]], [[0.0, 1.0]],
                            maximum_components=4, count_prior_mean=prior_mean,
                            number_steps=30000, burn_steps=3000, thinning=2, seed=35)
    measured = np.bincount(result['component_counts'], minlength=5) / len(result['component_counts'])

    np.testing.assert_allclose(measured, expected, atol=0.025, rtol=0.0)
    assert result['acceptance_counts']['birth'] > 500
    assert result['acceptance_counts']['death'] > 500


def test_catalog_sampler_reproducibility_and_zero_component_limit():
    arguments = dict(maximum_components=0, number_steps=100, burn_steps=20, thinning=4, seed=2)
    first = sample_catalog(lambda base, catalog: -0.5 * base[0]**2, [[-1.0, 1.0]], [[0.0, 1.0]], **arguments)
    second = sample_catalog(lambda base, catalog: -0.5 * base[0]**2, [[-1.0, 1.0]], [[0.0, 1.0]], **arguments)

    np.testing.assert_array_equal(first['base_samples'], second['base_samples'])
    assert np.all(first['component_counts'] == 0)
    assert first['proposal_counts']['birth'] == first['proposal_counts']['death'] == 0


def test_catalog_sampler_starts_from_a_retained_catalog_without_mutating_it():
    original = sample_catalog(lambda base, catalog: 0.0, [[0.0, 1.0]], [[0.0, 1.0]],
                              number_steps=100, burn_steps=10, seed=7)
    index = next(index for index, catalog in enumerate(original['catalog_samples']) if len(catalog))
    base = original['base_samples'][index].copy()
    catalog = original['catalog_samples'][index].copy()
    seen = []

    def likelihood(current_base, current_catalog):
        seen.append((current_base.copy(), current_catalog.copy()))
        return 0.0

    result = sample_catalog(likelihood, [[0.0, 1.0]], [[0.0, 1.0]],
                            initial_base=base, initial_catalog=catalog,
                            number_steps=100, burn_steps=0, seed=8)
    np.testing.assert_array_equal(seen[0][0], base)
    np.testing.assert_array_equal(seen[0][1], catalog)
    np.testing.assert_array_equal(original['base_samples'][index], base)
    np.testing.assert_array_equal(original['catalog_samples'][index], catalog)
    assert len(result['catalog_samples']) > 0


def test_catalog_sampler_empty_initial_catalog_preserves_default_sequence():
    arguments = dict(initial_base=[0.5], number_steps=100, burn_steps=10, seed=7)
    default = sample_catalog(lambda base, catalog: 0.0, [[0.0, 1.0]], [[0.0, 1.0]], **arguments)
    initial = np.empty((0, 1))
    explicit = sample_catalog(lambda base, catalog: 0.0, [[0.0, 1.0]], [[0.0, 1.0]],
                              initial_catalog=initial, **arguments)
    for key in ('base_samples', 'component_counts', 'count_trace', 'log_posterior'):
        np.testing.assert_array_equal(default[key], explicit[key])
    for first, second in zip(default['catalog_samples'], explicit['catalog_samples']):
        np.testing.assert_array_equal(first, second)
    assert initial.shape == (0, 1)


def test_catalog_sampler_requires_finite_likelihood_at_initial_catalog():
    with pytest.raises(ValueError, match='Initial catalog state'):
        sample_catalog(lambda base, catalog: -np.inf, [[0.0, 1.0]], [[0.0, 1.0]],
                       initial_catalog=[[0.5]], number_steps=10, burn_steps=0, seed=8)


@pytest.mark.parametrize('nonempty', [False, True])
def test_continue_catalog_starts_from_last_retained_state_without_mutation(nonempty):
    from pcat import sampling
    from pcat.transdimensional import continue_catalog

    assert sampling.continue_catalog is continue_catalog

    def previous_likelihood(base, catalog):
        return -np.inf if nonempty and not len(catalog) else 0.0

    previous = sample_catalog(previous_likelihood, [[0.0, 1.0]], [[0.0, 1.0]],
                              initial_catalog=[[0.5]] if nonempty else None,
                              number_steps=100, burn_steps=10, seed=7)
    base = previous['base_samples'].copy()
    catalogs = [catalog.copy() for catalog in previous['catalog_samples']]
    assert bool(len(catalogs[-1])) is nonempty
    seen = []

    def likelihood(current_base, current_catalog):
        seen.append((current_base.copy(), current_catalog.copy()))
        return previous_likelihood(current_base, current_catalog)

    segment = continue_catalog(previous, likelihood, [[0.0, 1.0]], [[0.0, 1.0]],
                               seed=8, number_steps=20, thinning=1)
    np.testing.assert_array_equal(seen[0][0], base[-1])
    np.testing.assert_array_equal(seen[0][1], catalogs[-1])
    np.testing.assert_array_equal(previous['base_samples'], base)
    for actual, expected in zip(previous['catalog_samples'], catalogs):
        np.testing.assert_array_equal(actual, expected)
    assert len(segment['catalog_samples']) == 20


def test_continue_catalog_can_append_new_segment_without_mutation():
    from pcat.transdimensional import continue_catalog

    likelihood = lambda base, catalog: -0.5 * (base[0] ** 2 + np.sum(catalog ** 2))
    bounds = [[0.0, 1.0]]
    previous = sample_catalog(likelihood, bounds, bounds, number_steps=30, burn_steps=5,
                              thinning=2, seed=7)
    original_base = previous['base_samples'].copy()
    original_catalogs = [catalog.copy() for catalog in previous['catalog_samples']]
    segment = continue_catalog(previous, likelihood, bounds, bounds, seed=8, number_steps=20, thinning=2)
    combined = continue_catalog(previous, likelihood, bounds, bounds, seed=8, number_steps=20, thinning=2,
                                append=True)
    for key in ('base_samples', 'component_counts', 'count_trace', 'log_posterior'):
        np.testing.assert_array_equal(combined[key], np.concatenate((previous[key], segment[key])))
    for actual, expected in zip(combined['catalog_samples'], previous['catalog_samples'] + segment['catalog_samples']):
        np.testing.assert_array_equal(actual, expected)
    for key in ('proposal_counts', 'acceptance_counts'):
        assert combined[key] == {move: previous[key][move] + segment[key][move] for move in previous[key]}
    assert combined['segment_lengths'] == {'retained': [len(original_base), len(segment['base_samples'])],
                                           'steps': [30, 20]}
    extended = continue_catalog(combined, likelihood, bounds, bounds, seed=9, number_steps=10, thinning=2,
                                append=True)
    assert extended['segment_lengths'] == {'retained': [len(original_base), 10, 5], 'steps': [30, 20, 10]}
    assert not any(np.shares_memory(actual, expected)
                   for actual, expected in zip(combined['catalog_samples'], previous['catalog_samples']))
    combined['base_samples'][0, 0] = -1.
    if len(combined['catalog_samples'][0]):
        combined['catalog_samples'][0][0, 0] = -1.
    np.testing.assert_array_equal(previous['base_samples'], original_base)
    for actual, expected in zip(previous['catalog_samples'], original_catalogs):
        np.testing.assert_array_equal(actual, expected)


def test_continue_catalog_append_marks_thinned_endpoint_boundary():
    from pcat.transdimensional import continue_catalog

    bounds = [[0.0, 1.0]]
    previous = sample_catalog(lambda base, catalog: 0., bounds, bounds,
                              number_steps=23, burn_steps=0, thinning=5, seed=0)
    assert previous['count_trace'][-1] == 0
    assert previous['component_counts'][-1] == 1
    seen = []

    def likelihood(base, catalog):
        seen.append(len(catalog))
        return 0.

    combined = continue_catalog(previous, likelihood, bounds, bounds, seed=8, number_steps=4,
                                thinning=2, append=True)
    assert seen[0] == 1
    assert combined['segment_lengths'] == {'retained': [5, 2], 'steps': [23, 4]}
    np.testing.assert_array_equal(combined['count_trace'][:23], previous['count_trace'])


def test_continue_catalog_validates_segment_metadata_once():
    from pcat.transdimensional import continue_catalog

    class CountReads(dict):
        def __init__(self, value):
            super().__init__(value)
            self.segment_reads = 0

        def get(self, key, default=None):
            if key == 'segment_lengths':
                self.segment_reads += 1
            return super().get(key, default)

    bounds = [[0., 1.]]
    likelihood = lambda base, catalog: 0.
    previous = CountReads(sample_catalog(likelihood, bounds, bounds, number_steps=20, burn_steps=0, seed=7))
    continue_catalog(previous, likelihood, bounds, bounds, seed=8, number_steps=10, append=True)
    assert previous.segment_reads == 1


@pytest.mark.parametrize('proposal_mode', ['ordinary', 'component', 'catalog'])
def test_continue_catalog_restores_rng_at_last_retained_state(proposal_mode):
    import copy
    from pcat.transdimensional import continue_catalog

    bounds = [[0.0, 1.0]]
    likelihood = lambda base, catalog: -0.5 * (base[0] ** 2 + np.sum(catalog ** 2))
    options = {}
    if proposal_mode == 'component':
        options = {'draw_component': lambda base, catalog, rng: rng.uniform(size=1),
                   'log_component_density': lambda base, catalog, component: 0.}
    elif proposal_mode == 'catalog':
        weights = np.array([3/8, 3/8, 3/16, 1/16])
        def draw_catalog(rng):
            count = rng.choice(4, p=weights)
            return rng.uniform(size=1), rng.uniform(size=(count, 1))
        options = {'draw_catalog': draw_catalog,
                   'log_catalog_density': lambda base, catalog: np.log(weights[len(catalog)]),
                   'catalog_move_probability': 0.5}
    full = sample_catalog(likelihood, bounds, bounds, number_steps=40, burn_steps=0, thinning=1, seed=7, **options)
    previous = sample_catalog(likelihood, bounds, bounds, number_steps=20, burn_steps=2, thinning=3,
                              seed=7, capture_rng_state=True, **options)
    prefix = sample_catalog(likelihood, bounds, bounds, number_steps=18, burn_steps=0, thinning=1,
                            seed=7, **options)
    saved_state = copy.deepcopy(previous['endpoint_rng_state'])
    segment = continue_catalog(previous, likelihood, bounds, bounds, seed=None, restore_rng=True,
                               number_steps=22, thinning=1, **options)
    np.testing.assert_array_equal(segment['base_samples'], full['base_samples'][18:])
    np.testing.assert_array_equal(segment['component_counts'], full['component_counts'][18:])
    np.testing.assert_array_equal(segment['count_trace'], full['count_trace'][18:])
    np.testing.assert_array_equal(segment['log_posterior'], full['log_posterior'][18:])
    for key in ('proposal_counts', 'acceptance_counts'):
        assert segment[key] == {move: full[key][move] - prefix[key][move] for move in full[key]}
    for actual, expected in zip(segment['catalog_samples'], full['catalog_samples'][18:]):
        np.testing.assert_array_equal(actual, expected)
    assert previous['endpoint_rng_state'] == saved_state


def test_continue_catalog_restores_rng_across_appended_segments():
    from pcat.transdimensional import continue_catalog

    bounds = [[0., 1.]]
    likelihood = lambda base, catalog: -0.5 * (base[0] ** 2 + np.sum(catalog ** 2))
    full = sample_catalog(likelihood, bounds, bounds, number_steps=20, burn_steps=0, thinning=1, seed=9)
    previous = sample_catalog(likelihood, bounds, bounds, number_steps=5, burn_steps=0, thinning=1,
                              seed=9, capture_rng_state=True)
    first = continue_catalog(previous, likelihood, bounds, bounds, seed=None, restore_rng=True,
                             append=True, number_steps=5, thinning=1)
    second = continue_catalog(first, likelihood, bounds, bounds, seed=None, restore_rng=True,
                              append=True, number_steps=10, thinning=1, capture_rng_state=np.bool_(True))
    np.testing.assert_array_equal(second['base_samples'], full['base_samples'])
    np.testing.assert_array_equal(second['component_counts'], full['component_counts'])
    np.testing.assert_array_equal(second['count_trace'], full['count_trace'])
    np.testing.assert_array_equal(second['log_posterior'], full['log_posterior'])
    assert second['proposal_counts'] == full['proposal_counts']
    assert second['acceptance_counts'] == full['acceptance_counts']
    assert second['segment_lengths'] == {'retained': [5, 5, 10], 'steps': [5, 5, 10]}


@pytest.mark.parametrize('bit_generator', [np.random.MT19937, np.random.PCG64DXSM,
                                           np.random.Philox, np.random.SFC64])
def test_continue_catalog_restores_supported_numpy_bit_generators(bit_generator):
    import copy
    from pcat.transdimensional import continue_catalog

    bounds = [[0., 1.]]
    likelihood = lambda base, catalog: -0.5 * (base[0] ** 2 + np.sum(catalog ** 2))
    full = sample_catalog(likelihood, bounds, bounds, number_steps=20, burn_steps=0, thinning=1,
                          seed=np.random.Generator(bit_generator(7)))
    previous = sample_catalog(likelihood, bounds, bounds, number_steps=8, burn_steps=0, thinning=1,
                              seed=np.random.Generator(bit_generator(7)), capture_rng_state=True)
    saved_state = copy.deepcopy(previous['endpoint_rng_state'])
    segment = continue_catalog(previous, likelihood, bounds, bounds, seed=None, restore_rng=True,
                               number_steps=12, thinning=1)
    np.testing.assert_array_equal(segment['base_samples'], full['base_samples'][8:])
    np.testing.assert_array_equal(segment['component_counts'], full['component_counts'][8:])
    np.testing.assert_array_equal(segment['log_posterior'], full['log_posterior'][8:])
    for actual, expected in zip(segment['catalog_samples'], full['catalog_samples'][8:]):
        np.testing.assert_array_equal(actual, expected)
    np.testing.assert_equal(previous['endpoint_rng_state'], saved_state)


def test_catalog_sampler_captures_rng_only_at_last_retained_draw(monkeypatch):
    from unittest.mock import Mock
    import pcat.transdimensional as sampler

    deepcopy = Mock(wraps=sampler.copy.deepcopy)
    monkeypatch.setattr(sampler.copy, 'deepcopy', deepcopy)
    result = sampler.sample_catalog(lambda base, catalog: 0., [[0., 1.]], [[0., 1.]],
                                    number_steps=20, burn_steps=2, thinning=3,
                                    seed=7, capture_rng_state=True)
    assert len(result['base_samples']) == 6
    deepcopy.assert_called_once()
    assert result['endpoint_rng_state']['bit_generator'] == 'PCG64'


@pytest.mark.parametrize('problem', ['missing', 'invalid', 'seed', 'restore_type', 'capture', 'override'])
def test_continue_catalog_rejects_invalid_rng_restoration_before_likelihood(problem):
    from pcat.transdimensional import continue_catalog

    bounds = [[0., 1.]]
    previous = sample_catalog(lambda base, catalog: 0., bounds, bounds, number_steps=10,
                              burn_steps=0, seed=7, capture_rng_state=True)
    seed = None
    options = {'restore_rng': True}
    if problem == 'missing':
        del previous['endpoint_rng_state']
    elif problem == 'invalid':
        previous['endpoint_rng_state'] = {'bit_generator': 'invalid'}
    elif problem == 'seed':
        seed = 8
    elif problem == 'restore_type':
        options['restore_rng'] = 1
    elif problem == 'capture':
        options['capture_rng_state'] = False
    else:
        options['_initial_rng_state'] = previous['endpoint_rng_state']
    calls = []
    with pytest.raises(ValueError):
        continue_catalog(previous, lambda base, catalog: calls.append(1) or 0., bounds, bounds,
                         seed=seed, number_steps=10, **options)
    assert not calls


@pytest.mark.parametrize('problem', ['missing_trace', 'masked_trace', 'negative_trace', 'trace_above_maximum', 'trace_uint_max', 'missing_stats',
                                     'bad_stats', 'bad_counts', 'masked_catalog', 'bad_lengths', 'bad_append',
                                     'base_outside_bounds', 'component_outside_bounds', 'too_many_components',
                                     'overflow_stats', 'overflow_lengths'])
def test_continue_catalog_append_rejects_bad_history_before_likelihood(problem):
    from pcat.transdimensional import continue_catalog

    bounds = [[0.0, 1.0]]
    previous = sample_catalog(lambda base, catalog: 0., bounds, bounds,
                              number_steps=20, burn_steps=0, seed=7)
    append = True
    if problem == 'missing_trace':
        del previous['count_trace']
    elif problem == 'masked_trace':
        previous['count_trace'] = np.ma.array(previous['count_trace'], mask=True)
    elif problem == 'negative_trace':
        previous['count_trace'][0] = -1
    elif problem == 'trace_above_maximum':
        previous['count_trace'][0] = 4
    elif problem == 'trace_uint_max':
        previous['count_trace'] = previous['count_trace'].astype(np.uint64)
        previous['count_trace'][0] = np.iinfo(np.uint64).max
    elif problem == 'missing_stats':
        del previous['proposal_counts']
    elif problem == 'bad_stats':
        previous['acceptance_counts']['within'] = previous['proposal_counts']['within'] + 1
    elif problem == 'bad_counts':
        previous['component_counts'][0] += 1
    elif problem == 'masked_catalog':
        previous['catalog_samples'][0] = np.ma.array([[0.5]], mask=True)
        previous['component_counts'][0] = 1
    elif problem == 'bad_lengths':
        previous['segment_lengths'] = {'retained': [1], 'steps': [20]}
    elif problem == 'base_outside_bounds':
        previous['base_samples'][0, 0] = 1.1
    elif problem == 'component_outside_bounds':
        previous['catalog_samples'][0] = np.array([[1.1]])
        previous['component_counts'][0] = 1
    elif problem == 'too_many_components':
        previous['catalog_samples'][0] = np.full((4, 1), .5)
        previous['component_counts'][0] = 4
    elif problem == 'overflow_stats':
        previous['proposal_counts'] = {'within': np.uint64(2**64 - 1), 'birth': np.uint64(21), 'death': 0}
        previous['acceptance_counts'] = {'within': 0, 'birth': 0, 'death': 0}
    elif problem == 'overflow_lengths':
        previous['segment_lengths'] = {'retained': [np.uint64(2**64 - 1), np.uint64(len(previous['base_samples']) + 1)],
                                       'steps': [1, 19]}
    else:
        append = 1
    calls = []
    with pytest.raises(ValueError):
        continue_catalog(previous, lambda base, catalog: calls.append(1) or 0., bounds, bounds,
                         seed=8, number_steps=10, append=append)
    assert not calls


@pytest.mark.parametrize('bad_bounds', [
    np.ma.array([[0., 1.]], mask=[[True, False]]),
    np.array([[np.complex128(0. + 2.j), 1.]], dtype=object),
])
def test_continue_catalog_append_rejects_masked_or_complex_bounds(bad_bounds):
    import warnings
    from pcat.transdimensional import continue_catalog

    bounds = [[0.0, 1.0]]
    previous = sample_catalog(lambda base, catalog: 0., bounds, bounds,
                              number_steps=20, burn_steps=0, seed=7)
    calls = []
    with warnings.catch_warnings():
        warnings.simplefilter('error', np.exceptions.ComplexWarning)
        with pytest.raises(ValueError):
            continue_catalog(previous, lambda base, catalog: calls.append(1) or 0., bad_bounds, bounds,
                             seed=8, number_steps=10, append=True)
    assert not calls


@pytest.mark.parametrize('first_has_catalog_move', [False, True])
def test_continue_catalog_append_handles_changed_proposal_types(first_has_catalog_move):
    from pcat.transdimensional import continue_catalog

    bounds = [[0.0, 1.0]]
    likelihood = lambda base, catalog: 0.
    catalog_move = {'draw_catalog': lambda rng: (rng.uniform(size=1), np.empty((0, 1))),
                    'log_catalog_density': lambda base, catalog: 0.}
    previous = sample_catalog(likelihood, bounds, bounds, maximum_components=0, number_steps=20,
                              burn_steps=0, seed=7, **(catalog_move if first_has_catalog_move else {}))
    combined = continue_catalog(previous, likelihood, bounds, bounds, maximum_components=0, number_steps=10,
                                seed=8, append=True, **({} if first_has_catalog_move else catalog_move))
    assert set(combined['proposal_counts']) == {'within', 'birth', 'death', 'catalog'}
    assert sum(combined['proposal_counts'].values()) == 30
    assert sum(combined['acceptance_counts'].values()) <= 30


def test_continue_catalog_rejects_changed_posterior_before_proposals():
    from pcat.transdimensional import continue_catalog

    previous = sample_catalog(lambda base, catalog: 0.0, [[0.0, 1.0]], [[0.0, 1.0]],
                              number_steps=20, burn_steps=0, seed=7)
    calls = []
    with pytest.raises(ValueError, match='saved log posterior'):
        continue_catalog(previous, lambda base, catalog: calls.append(1) or 1.0,
                         [[0.0, 1.0]], [[0.0, 1.0]], seed=8, number_steps=20)
    assert len(calls) == 1


def test_continue_catalog_rejects_changed_count_prior_before_proposals():
    from pcat.transdimensional import continue_catalog

    previous = sample_catalog(lambda base, catalog: 0.0, [[0.0, 1.0]], [[0.0, 1.0]],
                              number_steps=20, burn_steps=0, seed=7)
    calls = []
    with pytest.raises(ValueError, match='saved log posterior'):
        continue_catalog(previous, lambda base, catalog: calls.append(1) or 0.0,
                         [[0.0, 1.0]], [[0.0, 1.0]], seed=8, number_steps=20,
                         count_prior_mean=2.0)
    assert len(calls) == 1


@pytest.mark.parametrize('problem', ['missing', 'empty', 'masked', 'counts', 'nonfinite', 'override'])
def test_continue_catalog_rejects_invalid_history_before_likelihood(problem):
    from pcat.transdimensional import continue_catalog

    previous = sample_catalog(lambda base, catalog: 0.0, [[0.0, 1.0]], [[0.0, 1.0]],
                              number_steps=20, burn_steps=0, seed=7)
    options = {}
    if problem == 'missing':
        del previous['catalog_samples']
    elif problem == 'empty':
        previous['base_samples'] = np.empty((0, 1))
    elif problem == 'masked':
        previous['base_samples'] = np.ma.array(previous['base_samples'], mask=True)
    elif problem == 'counts':
        previous['component_counts'][-1] += 1
    elif problem == 'nonfinite':
        previous['log_posterior'][-1] = np.nan
    else:
        options['burn_steps'] = 1
    calls = []
    with pytest.raises(ValueError):
        continue_catalog(previous, lambda base, catalog: calls.append(1) or 0.0,
                         [[0.0, 1.0]], [[0.0, 1.0]], seed=8, number_steps=20, **options)
    assert not calls


@pytest.mark.parametrize('seed', [None, True, -1, 1.5])
def test_continue_catalog_requires_integer_seed(seed):
    from pcat.transdimensional import continue_catalog

    previous = sample_catalog(lambda base, catalog: 0.0, [[0.0, 1.0]], [[0.0, 1.0]],
                              number_steps=10, burn_steps=0, seed=7)
    with pytest.raises(ValueError, match='seed'):
        continue_catalog(previous, lambda base, catalog: 0.0, [[0.0, 1.0]], [[0.0, 1.0]],
                         seed=seed, number_steps=10)


@pytest.mark.parametrize('catalog', [
    [0.5], [[-0.1]], [[1.1]], [[np.nan]], [[np.inf]], [[1.0 + 0.0j]],
    np.ma.array([[0.5]], mask=[[True]]), [[0.2], [0.3]],
])
def test_catalog_sampler_rejects_invalid_initial_catalog_before_likelihood(catalog):
    calls = []
    with pytest.raises(ValueError):
        sample_catalog(lambda base, elements: calls.append(1) or 0.0, [[0.0, 1.0]], [[0.0, 1.0]],
                       maximum_components=1, initial_catalog=catalog,
                       number_steps=10, burn_steps=0, seed=8)
    assert not calls


@pytest.mark.parametrize('value', [complex(1.0, 0), np.complex128(1.0), np.complex128(1.0 + 2.0j),
                                   np.ma.array(1.0, mask=True),
                                   np.array(np.complex128(1.0 + 2.0j), dtype=object),
                                   np.array(complex(1.0, 2.0), dtype=object)])
def test_catalog_sampler_rejects_masked_or_complex_likelihood(value):
    with pytest.raises(ValueError, match='unmasked real'):
        sample_catalog(lambda base, catalog: value, [[0.0, 1.0]], [[0.0, 1.0]],
                       number_steps=10, burn_steps=2, seed=3)


@pytest.mark.parametrize('value', [np.complex128(1.0 + 2.0j), np.ma.array(1.0, mask=True),
                                   np.array(np.complex128(1.0 + 2.0j), dtype=object)])
def test_catalog_sampler_rejects_invalid_proposed_likelihood(value):
    calls = []

    def likelihood(base, catalog):
        calls.append(1)
        return 0.0 if len(calls) == 1 else value

    with pytest.raises(ValueError, match='unmasked real'):
        sample_catalog(likelihood, [[0.0, 1.0]], [[0.0, 1.0]], number_steps=10, burn_steps=2, seed=3)
    assert len(calls) == 2


@pytest.mark.parametrize('value', [1.0, np.float64(1.0), np.array(1.0), np.ma.array(1.0, mask=False),
                                   np.array(np.float64(1.0), dtype=object)])
def test_catalog_sampler_preserves_real_likelihood_values(value):
    arguments = dict(number_steps=100, burn_steps=20, seed=3)
    reference = sample_catalog(lambda base, catalog: 1.0, [[0.0, 1.0]], [[0.0, 1.0]], **arguments)
    actual = sample_catalog(lambda base, catalog: value, [[0.0, 1.0]], [[0.0, 1.0]], **arguments)
    np.testing.assert_array_equal(actual['base_samples'], reference['base_samples'])
    np.testing.assert_array_equal(actual['component_counts'], reference['component_counts'])
    np.testing.assert_array_equal(actual['log_posterior'], reference['log_posterior'])


def test_catalog_sampler_allows_negative_infinity_for_proposals():
    result = sample_catalog(lambda base, catalog: 0.0 if len(catalog) == 0 else -np.inf,
                            [[0.0, 1.0]], [[0.0, 1.0]], number_steps=100, burn_steps=20, seed=3)
    assert result['proposal_counts']['birth'] > 0
    assert result['acceptance_counts']['birth'] == 0
    assert np.all(result['component_counts'] == 0)


def test_catalog_sampler_rejects_invalid_parameter_bounds():
    with pytest.raises(ValueError, match='bounds'):
        sample_catalog(lambda base, catalog: 0.0, [[1.0, 0.0]], [[0.0, 1.0]])


@pytest.mark.parametrize('name', ['count_prior_mean', 'proposal_fraction', 'catalog_move_probability'])
@pytest.mark.parametrize('value', [complex(0.5, 0), np.complex128(0.5), np.complex128(0.5 + 0.1j),
                                   np.ma.array(0.5, mask=True)])
def test_catalog_sampler_rejects_masked_or_complex_settings_before_likelihood(name, value):
    calls = []
    with pytest.raises(ValueError, match='unmasked real'):
        sample_catalog(lambda base, catalog: calls.append(1) or 0.0, [[0.0, 1.0]], [[0.0, 1.0]],
                       number_steps=10, burn_steps=2, seed=3, **{name: value})
    assert not calls


@pytest.mark.parametrize('name', ['count_prior_mean', 'proposal_fraction', 'catalog_move_probability'])
@pytest.mark.parametrize('value', [0.5, np.float64(0.5), np.array(0.5), np.ma.array(0.5, mask=False)])
def test_catalog_sampler_preserves_real_scalar_settings(name, value):
    arguments = dict(number_steps=100, burn_steps=20, seed=3)
    reference = sample_catalog(lambda base, catalog: 0.0, [[0.0, 1.0]], [[0.0, 1.0]],
                               **arguments, **{name: 0.5})
    actual = sample_catalog(lambda base, catalog: 0.0, [[0.0, 1.0]], [[0.0, 1.0]],
                            **arguments, **{name: value})
    np.testing.assert_array_equal(actual['base_samples'], reference['base_samples'])
    np.testing.assert_array_equal(actual['component_counts'], reference['component_counts'])
    np.testing.assert_array_equal(actual['log_posterior'], reference['log_posterior'])


@pytest.mark.parametrize('name', ['base_bounds', 'component_bounds', 'initial_base'])
@pytest.mark.parametrize('kind', ['masked', 'complex'])
def test_catalog_sampler_rejects_masked_or_complex_prior_inputs(name, kind):
    values = np.array([0.5]) if name == 'initial_base' else np.array([[0.0, 1.0]])
    if kind == 'masked':
        invalid = np.ma.array(values, mask=np.ones(values.shape, dtype=bool))
    else:
        invalid = values.astype(complex) + 1j
    arguments = {
        'base_bounds': [[0.0, 1.0]],
        'component_bounds': [[0.0, 1.0]],
        'initial_base': [0.5],
    }
    arguments[name] = invalid
    calls = []

    with pytest.raises(ValueError, match='unmasked real'):
        sample_catalog(lambda base, catalog: calls.append(1) or 0.0, **arguments,
                       number_steps=10, burn_steps=2, seed=3)

    assert not calls
    np.testing.assert_array_equal(np.ma.getdata(invalid), values if kind == 'masked' else values + 1j)
    if kind == 'masked':
        assert np.ma.getmaskarray(invalid).all()


@pytest.mark.parametrize('name', ['base_bounds', 'component_bounds', 'initial_base'])
@pytest.mark.parametrize('imaginary', [0.0, 0.1])
def test_catalog_sampler_rejects_object_wrapped_complex_priors(name, imaginary):
    values = ([np.complex128(0.5 + imaginary * 1j)] if name == 'initial_base'
              else [[np.complex128(imaginary * 1j), np.float64(1.0)]])
    invalid = np.array(values, dtype=object)
    original = invalid.copy()
    arguments = {'base_bounds': [[0.0, 1.0]], 'component_bounds': [[0.0, 1.0]], 'initial_base': [0.5]}
    arguments[name] = invalid
    calls = []
    with pytest.raises(ValueError, match='unmasked real'):
        sample_catalog(lambda base, catalog: calls.append(1) or 0.0, **arguments,
                       number_steps=10, burn_steps=2, seed=3)
    assert not calls
    np.testing.assert_array_equal(invalid, original)


@pytest.mark.parametrize('name', ['base_bounds', 'component_bounds', 'initial_base'])
def test_catalog_sampler_rejects_object_wrapped_masked_priors(name):
    arguments = {'base_bounds': [[0.0, 1.0]], 'component_bounds': [[0.0, 1.0]], 'initial_base': [0.5]}
    invalid = np.array(arguments[name], dtype=object)
    invalid.flat[0] = np.ma.masked
    arguments[name] = invalid
    calls = []
    with pytest.raises(ValueError, match='unmasked real'):
        sample_catalog(lambda base, catalog: calls.append(1) or 0.0, **arguments,
                       number_steps=10, burn_steps=2, seed=3)
    assert not calls
    assert invalid.flat[0] is np.ma.masked


@pytest.mark.parametrize('name', ['base_bounds', 'component_bounds', 'initial_base'])
def test_catalog_sampler_preserves_object_wrapped_real_priors(name):
    arguments = {'base_bounds': [[0.0, 1.0]], 'component_bounds': [[0.0, 1.0]], 'initial_base': [0.5]}
    settings = dict(number_steps=100, burn_steps=20, seed=3)
    reference = sample_catalog(lambda base, catalog: 0.0, **arguments, **settings)
    arguments[name] = np.array(arguments[name], dtype=object)
    actual = sample_catalog(lambda base, catalog: 0.0, **arguments, **settings)
    np.testing.assert_array_equal(actual['base_samples'], reference['base_samples'])
    np.testing.assert_array_equal(actual['component_counts'], reference['component_counts'])
    np.testing.assert_array_equal(actual['log_posterior'], reference['log_posterior'])


def test_catalog_sampler_preserves_fully_unmasked_prior_inputs():
    arguments = dict(number_steps=100, burn_steps=20, thinning=2, seed=3,
                     initial_base=np.array([0.5]))
    bounds = np.array([[0.0, 1.0]])
    reference = sample_catalog(lambda base, catalog: 0.0, bounds, bounds, **arguments)
    arguments['initial_base'] = np.ma.array(arguments['initial_base'], mask=False)
    unmasked_bounds = np.ma.array(bounds, mask=False)
    actual = sample_catalog(lambda base, catalog: 0.0, unmasked_bounds, unmasked_bounds, **arguments)

    np.testing.assert_array_equal(actual['base_samples'], reference['base_samples'])
    np.testing.assert_array_equal(actual['component_counts'], reference['component_counts'])
    for actual_catalog, reference_catalog in zip(actual['catalog_samples'], reference['catalog_samples']):
        np.testing.assert_array_equal(actual_catalog, reference_catalog)
    np.testing.assert_array_equal(unmasked_bounds.data, bounds)
    assert not np.ma.getmaskarray(unmasked_bounds).any()


def test_nonuniform_catalog_dependent_selection_preserves_count_prior():
    def draw(base, catalog, generator):
        return generator.beta(len(catalog) + 1, 1, size=1)

    def density(base, catalog, component):
        return np.log(len(catalog) + 1) + len(catalog) * np.log(component[0])

    result = sample_catalog(
        lambda base, catalog: 0.0, [[0.0, 1.0]], [[0.0, 1.0]],
        draw_component=draw, log_component_density=density,
        maximum_components=2, number_steps=16000, burn_steps=2000, thinning=2, seed=13,
    )
    measured = np.bincount(result['component_counts'], minlength=3) / len(result['component_counts'])
    np.testing.assert_allclose(measured, [0.4, 0.4, 0.2], atol=0.035, rtol=0.0)


def test_catalog_selection_functions_are_paired_and_inputs_are_protected():
    with pytest.raises(ValueError, match='both'):
        sample_catalog(lambda base, catalog: 0.0, [[0.0, 1.0]], [[0.0, 1.0]], draw_component=lambda: None)

    def draw(base, catalog, generator):
        base[:] = -100.0
        catalog[:] = -100.0
        return np.array([0.5])

    result = sample_catalog(
        lambda base, catalog: 0.0, [[0.0, 1.0]], [[0.0, 1.0]],
        draw_component=draw, log_component_density=lambda base, catalog, component: 0.0,
        number_steps=100, burn_steps=20, seed=5,
    )
    assert np.all((result['base_samples'] >= 0.0) & (result['base_samples'] <= 1.0))
    assert all(np.all((catalog >= 0.0) & (catalog <= 1.0)) for catalog in result['catalog_samples'])


def test_complete_catalog_selection_corrects_count_and_parameter_probabilities():
    def draw(generator):
        count = int(generator.integers(3))
        return generator.random(1), generator.beta(2.0, 1.0, size=(count, 1))

    def density(base, catalog):
        return -np.log(3.0) + np.sum(np.log(2.0 * catalog[:, 0]))

    result = sample_catalog(
        lambda base, catalog: 0.0, [[0.0, 1.0]], [[0.0, 1.0]],
        maximum_components=2, number_steps=16000, burn_steps=2000, thinning=2,
        draw_catalog=draw, log_catalog_density=density, catalog_move_probability=1.0, seed=41,
    )
    measured = np.bincount(result['component_counts'], minlength=3) / len(result['component_counts'])
    np.testing.assert_allclose(measured, [0.4, 0.4, 0.2], atol=0.03, rtol=0.0)
    components = np.concatenate([catalog[:, 0] for catalog in result['catalog_samples'] if len(catalog)])
    assert components.mean() == pytest.approx(0.5, abs=0.03)
    assert result['acceptance_counts']['catalog'] > 0


def test_complete_catalog_selection_requires_both_functions():
    with pytest.raises(ValueError, match='both'):
        sample_catalog(lambda base, catalog: 0.0, [[0.0, 1.0]], [[0.0, 1.0]], draw_catalog=lambda generator: None)


def test_complete_catalog_density_is_cached_until_the_state_changes():
    calls = []

    def density(base, catalog):
        calls.append(base.copy())
        return 0.0

    sample_catalog(
        lambda base, catalog: 0.0 if base[0] < 0.1 else -np.inf,
        [[0.0, 1.0]], [[0.0, 1.0]], maximum_components=0,
        draw_catalog=lambda generator: (generator.random(1), np.empty((0, 1))),
        log_catalog_density=density, catalog_move_probability=1.0,
        initial_base=[0.05], number_steps=100, burn_steps=20, seed=61,
    )
    assert len(calls) == 101