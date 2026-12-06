import importlib.util
from pathlib import Path

import numpy as np
import pytest


MODULE_PATH = (
    Path(__file__).resolve().parents[1]
    / "examples"
    / "neural_proposal_efficiency"
    / "neural_posterior_diffusion.py"
)
SPEC = importlib.util.spec_from_file_location("neural_posterior_diffusion", MODULE_PATH)
BENCHMARK = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(BENCHMARK)

IMAGE_SPEC = importlib.util.spec_from_file_location(
    "point_source_detection", MODULE_PATH.with_name("point_source_detection.py")
)
IMAGE_BENCHMARK = importlib.util.module_from_spec(IMAGE_SPEC)
IMAGE_SPEC.loader.exec_module(IMAGE_BENCHMARK)


def test_point_source_numpy_gaussian_integral_preserves_training_and_reference(monkeypatch):
    from unittest.mock import Mock
    from tdpy.statistics import standard_gaussian_integral

    pytest.importorskip('torch')
    conditions = np.array([[0., 1.], [1., 0.], [2., 1.], [3., 0.]], dtype=np.float32)
    targets = np.array([[.1, .2], [.4, .3], [.6, .7], [.9, .8]], dtype=np.float32)
    observed = np.full((9, 9), 100.)
    signals = np.zeros(81)
    monkeypatch.setattr(IMAGE_BENCHMARK, 'standard_gaussian_integral', lambda *, use_numpy: np.sqrt(2.0 * np.pi))
    expected_fit = IMAGE_BENCHMARK.PixelSourceSelection.fit(conditions, targets, 2, 1, 17)
    expected_likelihood = IMAGE_BENCHMARK.marginalized_background_log_likelihood(observed, signals)
    expected_probabilities = IMAGE_BENCHMARK.reference_count_probabilities(observed, grid_size=3)
    shared = Mock(wraps=standard_gaussian_integral)
    monkeypatch.setattr(IMAGE_BENCHMARK, 'standard_gaussian_integral', shared)
    actual_fit = IMAGE_BENCHMARK.PixelSourceSelection.fit(conditions, targets, 2, 1, 17)
    actual_likelihood = IMAGE_BENCHMARK.marginalized_background_log_likelihood(observed, signals)
    actual_probabilities = IMAGE_BENCHMARK.reference_count_probabilities(observed, grid_size=3)
    for actual_layer, expected_layer in zip(actual_fit.layers, expected_fit.layers, strict=True):
        for actual, expected in zip(actual_layer, expected_layer, strict=True):
            np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(actual_likelihood, expected_likelihood)
    np.testing.assert_array_equal(actual_probabilities, expected_probabilities)
    assert shared.call_count > 2
    assert all(call.kwargs == {'use_numpy': True} and not call.args for call in shared.call_args_list)


def test_exposure_comparison_preserves_joint_likelihood_ratios(monkeypatch):
    monkeypatch.syspath_prepend(str(MODULE_PATH.parent))
    import exposure_count_comparison as comparison

    templates = IMAGE_BENCHMARK.point_source_templates()
    exposures = np.stack([IMAGE_BENCHMARK.simulate_image(seed, [[0.25, 100.]])[0] for seed in range(4)])
    first, second = np.array([[0.25, 80.]]), np.array([[0.75, 120.]])
    direct = sum(IMAGE_BENCHMARK.catalog_image_log_likelihood(image, 100., first, templates)
                 - IMAGE_BENCHMARK.catalog_image_log_likelihood(image, 100., second, templates)
                 for image in exposures)
    averaged = (comparison.exposure_log_likelihood(exposures, 100., first, templates)
                - comparison.exposure_log_likelihood(exposures, 100., second, templates))
    assert averaged == pytest.approx(direct, abs=1e-10)


def test_exposure_comparison_runs_paired_catalog_chains(monkeypatch):
    monkeypatch.syspath_prepend(str(MODULE_PATH.parent))
    import exposure_count_comparison as comparison

    results = comparison.run_exposure_comparison((1, 2), number_steps=40, seed=3)
    assert [row['exposures'] for row in results] == [1, 2]
    for row in results:
        assert row['probabilities'].shape == (4, 2)
        assert np.all((row['probabilities'] >= 0) & (row['probabilities'] <= 1))
        recovered = row['probabilities'] > 0.5
        correct = np.count_nonzero(recovered & row['truth'].astype(bool))
        assert row['recall'] == correct / 4
        assert row['precision'] == correct / np.count_nonzero(recovered) if recovered.any() else np.isnan(row['precision'])
        assert row['count_rhat'].shape == (4,)
        assert row['elapsed_seconds'] >= 0
        assert row['true_residuals'].shape == row['posterior_residuals'].shape == (4, 9, 9)
        expected = np.mean([IMAGE_BENCHMARK.simulate_image(seed, [])[0]
                            for seed in range(3, 3 + row['exposures'])], axis=0) - 100.
        np.testing.assert_allclose(row['true_residuals'][0], expected)


def test_exposure_posterior_mean_image_uses_all_draws(monkeypatch):
    monkeypatch.syspath_prepend(str(MODULE_PATH.parent))
    import exposure_count_comparison as comparison

    templates = IMAGE_BENCHMARK.point_source_templates()
    chains = [
        {'base_samples': [[98.], [100.]], 'catalog_samples': [np.empty((0, 2)), [[0.25, 30.]]]},
        {'base_samples': [[102.]], 'catalog_samples': [[[0.75, 60.]]]},
    ]
    expected = 100. + 10. * templates[:, 0] + 20. * templates[:, 1]
    np.testing.assert_allclose(comparison.posterior_mean_image(chains, templates, (9, 9)), expected.reshape(9, 9))


@pytest.mark.parametrize('changed_index', [None, 0, 1])
def test_point_source_provenance_uses_shared_hashes_and_rejects_changes(tmp_path, changed_index):
    import ast
    import hashlib
    from unittest.mock import Mock
    from tdpy.serialization import file_sha256
    from tdpy.verbosity import print

    source = Path(IMAGE_BENCHMARK.__file__)
    print(f'Reading from {source}...')
    tree = ast.parse(source.read_text(), filename=str(source))
    function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'run')
    assignment = next(node for node in function.body if isinstance(node, ast.Assign)
                      and any(isinstance(target, ast.Name) and target.id == 'source_hashes'
                              for target in node.targets))
    guard = next(node for node in function.body if isinstance(node, ast.For)
                 and isinstance(node.iter, ast.Name) and node.iter.id == 'source_files')
    source_files = (tmp_path / 'benchmark.py', tmp_path / 'sampler.py')
    for index, file_path in enumerate(source_files):
        print(f'Writing to {file_path}...')
        file_path.write_bytes(f'source {index}'.encode())
    assert IMAGE_BENCHMARK.file_sha256 is file_sha256
    shared = Mock(wraps=file_sha256)
    namespace = {'source_files': source_files, 'file_sha256': shared}
    exec(compile(ast.Module(body=[assignment], type_ignores=[]), str(source), 'exec'), namespace)
    for file_path in source_files:
        print(f'Reading from {file_path}...')
        assert namespace['source_hashes'][file_path.name] == hashlib.sha256(file_path.read_bytes()).hexdigest()
    if changed_index is not None:
        print(f'Writing to {source_files[changed_index]}...')
        source_files[changed_index].write_bytes(b'changed')
        with pytest.raises(RuntimeError, match='source changed'):
            exec(compile(ast.Module(body=[guard], type_ignores=[]), str(source), 'exec'), namespace)
    else:
        exec(compile(ast.Module(body=[guard], type_ignores=[]), str(source), 'exec'), namespace)
    assert shared.call_count == 2 + (1 if changed_index == 0 else 2)


@pytest.mark.parametrize('count', [0, 1, 2])
def test_fixed_catalog_likelihood_matches_point_source_renderer(count):
    catalog = np.array([[0.25, 180.], [0.75, 120.]])[:count]
    observed, _ = IMAGE_BENCHMARK.simulate_image(17, [[0.25, 180.]])
    templates = IMAGE_BENCHMARK.point_source_templates()
    values = np.concatenate(([100.], catalog.ravel()))
    expected_image = 100. + IMAGE_BENCHMARK.source_image(catalog, templates)
    expected = -0.5 * np.sum(((observed.ravel() - expected_image) / IMAGE_BENCHMARK.PIXEL_NOISE)**2)
    actual = IMAGE_BENCHMARK.fixed_catalog_log_likelihood(values, {'observed': observed, 'templates': templates})
    assert actual == pytest.approx(expected)


def test_dimension_comparison_reuses_image_likelihood_without_changing_samples(monkeypatch):
    from unittest.mock import Mock
    from tdpy.statistics import sum_squared_normalized_residuals

    observed, _ = IMAGE_BENCHMARK.simulate_image(17, [[0.25, 180.]])
    original = observed.copy()
    assert IMAGE_BENCHMARK.sum_squared_normalized_residuals is sum_squared_normalized_residuals
    monkeypatch.setattr(IMAGE_BENCHMARK, 'sum_squared_normalized_residuals',
                        lambda residual, uncertainty: np.sum((residual / uncertainty)**2))
    expected = IMAGE_BENCHMARK.compare_catalog_dimensions(observed, number_steps=24, burn_steps=8, seed=3)
    squares = Mock(wraps=sum_squared_normalized_residuals)
    likelihood = Mock(wraps=IMAGE_BENCHMARK.catalog_image_log_likelihood)
    monkeypatch.setattr(IMAGE_BENCHMARK, 'sum_squared_normalized_residuals', squares)
    monkeypatch.setattr(IMAGE_BENCHMARK, 'catalog_image_log_likelihood', likelihood)
    actual = IMAGE_BENCHMARK.compare_catalog_dimensions(observed, number_steps=24, burn_steps=8, seed=3)
    assert actual.keys() == expected.keys()
    for key in actual:
        assert actual[key].keys() == expected[key].keys()
        for field in actual[key]:
            np.testing.assert_array_equal(actual[key][field], expected[key][field])
    assert likelihood.call_count > 0 and squares.call_count == likelihood.call_count
    assert all(call.args[1] == IMAGE_BENCHMARK.PIXEL_NOISE for call in squares.call_args_list)
    np.testing.assert_array_equal(observed, original)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('batched', [False, True])
def test_marginalized_image_likelihood_reuses_normalized_residuals(dtype, batched, monkeypatch):
    from unittest.mock import Mock
    from tdpy.statistics import sum_squared_normalized_residuals

    observed = np.linspace(95., 105., 81, dtype=dtype).reshape(9, 9)
    signals = np.linspace(0., 4., 81, dtype=dtype)
    if batched:
        signals = np.stack((signals, signals * 0.5, signals * 2.))
    original = observed.copy(), signals.copy()
    assert IMAGE_BENCHMARK.sum_squared_normalized_residuals is sum_squared_normalized_residuals
    monkeypatch.setattr(IMAGE_BENCHMARK, 'sum_squared_normalized_residuals',
                        lambda residual, uncertainty, *, axis: np.sum((residual / uncertainty)**2, axis=axis))
    expected = IMAGE_BENCHMARK.marginalized_background_log_likelihood(observed, signals)
    shared = Mock(wraps=sum_squared_normalized_residuals)
    monkeypatch.setattr(IMAGE_BENCHMARK, 'sum_squared_normalized_residuals', shared)
    actual = IMAGE_BENCHMARK.marginalized_background_log_likelihood(observed, signals)
    np.testing.assert_array_equal(actual, expected)
    shared.assert_called_once()
    assert shared.call_args.args[1] == IMAGE_BENCHMARK.PIXEL_NOISE
    assert shared.call_args.kwargs == {'axis': -1}
    np.testing.assert_array_equal(observed, original[0])
    np.testing.assert_array_equal(signals, original[1])


def test_dimension_comparison_runs_native_pcat_samplers():
    import matplotlib.pyplot as plt

    observed, injected_mean = IMAGE_BENCHMARK.simulate_image(17, [[0.25, 180.]])
    before = observed.copy()
    state_before = np.random.get_state()
    results = IMAGE_BENCHMARK.compare_catalog_dimensions(observed, number_steps=24, burn_steps=8, seed=3)
    assert set(results) == {'fixed_0', 'fixed_1', 'fixed_2', 'variable'}
    for result in results.values():
        assert result['mean_model'].shape == observed.shape
        assert np.isfinite(result['mean_model']).all()
        assert result['draw_count'] > 0
        assert np.isfinite(result['log_probability']).all()
    assert np.isin(results['variable']['component_counts'], [0, 1, 2]).all()
    np.testing.assert_array_equal(observed, before)
    state_after = np.random.get_state()
    assert state_after[0] == state_before[0]
    np.testing.assert_array_equal(state_after[1], state_before[1])
    assert state_after[2:] == state_before[2:]
    figure = IMAGE_BENCHMARK.plot_catalog_dimension_comparison(observed, injected_mean, results)
    try:
        from matplotlib.backends.backend_agg import FigureCanvasAgg

        canvas = FigureCanvasAgg(figure)
        canvas.draw()
        renderer = canvas.get_renderer()
        for axis in figure.axes:
            bounds = axis.get_tightbbox(renderer)
            assert bounds.x0 >= -1. and bounds.y0 >= -1.
            assert bounds.x1 <= figure.bbox.x1 + 1. and bounds.y1 <= figure.bbox.y1 + 1.
        assert not figure.axes[-2].get_tightbbox(renderer).overlaps(figure.axes[-1].get_tightbbox(renderer))
        axes = figure.axes[:10]
        np.testing.assert_array_equal(axes[0].images[0].get_array(), observed)
        np.testing.assert_array_equal(axes[5].images[0].get_array(), injected_mean)
        for column, key in enumerate(('fixed_0', 'fixed_1', 'fixed_2', 'variable'), start=1):
            np.testing.assert_array_equal(axes[column].images[0].get_array(), results[key]['mean_model'])
            np.testing.assert_allclose(axes[column + 5].images[0].get_array(),
                                       observed - results[key]['mean_model'])
    finally:
        plt.close(figure)


def test_dimension_comparison_replays_same_seed():
    observed, _ = IMAGE_BENCHMARK.simulate_image(17, [[0.25, 180.]])
    first = IMAGE_BENCHMARK.compare_catalog_dimensions(observed, number_steps=32, burn_steps=8, seed=7)
    second = IMAGE_BENCHMARK.compare_catalog_dimensions(observed, number_steps=32, burn_steps=8, seed=7)
    for key in first:
        np.testing.assert_array_equal(first[key]['mean_model'], second[key]['mean_model'])
        np.testing.assert_array_equal(first[key]['log_probability'], second[key]['log_probability'])
    np.testing.assert_array_equal(first['variable']['component_counts'], second['variable']['component_counts'])


def test_dimension_comparison_default_budget_runs():
    observed, _ = IMAGE_BENCHMARK.simulate_image(17, [[0.25, 180.]])
    results = IMAGE_BENCHMARK.compare_catalog_dimensions(observed)
    assert all(result['draw_count'] > 0 for result in results.values())
    assert all(np.isfinite(result['mean_model']).all() for result in results.values())
    assert np.isin(results['variable']['component_counts'], [0, 1, 2]).all()


@pytest.mark.parametrize('kind', ['masked', 'complex'])
def test_dimension_comparison_reuses_input_predicate_before_sampling(monkeypatch, kind):
    from unittest.mock import Mock
    from tdpy.numerics import has_masked_or_complex_values

    image = np.ones(IMAGE_BENCHMARK.IMAGE_SHAPE)
    bad = np.ma.array(image, mask=True) if kind == 'masked' else image.astype(complex)
    assert IMAGE_BENCHMARK.has_masked_or_complex_values is has_masked_or_complex_values
    shared = Mock(wraps=has_masked_or_complex_values)
    monkeypatch.setattr(IMAGE_BENCHMARK, 'has_masked_or_complex_values', shared)
    monkeypatch.setattr(IMAGE_BENCHMARK, 'point_source_templates',
                        lambda: pytest.fail('Invalid image reached sampling setup'))
    with pytest.raises(ValueError, match='unmasked real'):
        IMAGE_BENCHMARK.compare_catalog_dimensions(bad, number_steps=24, burn_steps=8)
    assert shared.call_count == 1 and shared.call_args.args[0] is bad


@pytest.mark.parametrize('invalid_index', [None, 0, 1, 2, 3, 4, 5])
@pytest.mark.parametrize('kind', ['masked', 'complex'])
def test_dimension_plot_reuses_input_predicate_in_order(monkeypatch, invalid_index, kind):
    import matplotlib.pyplot as plt
    from unittest.mock import Mock
    from tdpy.numerics import has_masked_or_complex_values

    images = [np.full(IMAGE_BENCHMARK.IMAGE_SHAPE, float(index)) for index in range(6)]
    if invalid_index is not None:
        image = images[invalid_index]
        images[invalid_index] = np.ma.array(image, mask=True) if kind == 'masked' else image.astype(complex)
    keys = ('fixed_0', 'fixed_1', 'fixed_2', 'variable')
    results = {key: {'mean_model': image} for key, image in zip(keys, images[2:])}
    shared = Mock(wraps=has_masked_or_complex_values)
    monkeypatch.setattr(IMAGE_BENCHMARK, 'has_masked_or_complex_values', shared)
    if invalid_index is None:
        figure = IMAGE_BENCHMARK.plot_catalog_dimension_comparison(images[0], images[1], results)
        plt.close(figure)
    else:
        monkeypatch.setattr(plt, 'figure', lambda *args, **kwargs: pytest.fail('Invalid image reached plotting'))
        with pytest.raises(ValueError, match='unmasked real'):
            IMAGE_BENCHMARK.plot_catalog_dimension_comparison(images[0], images[1], results)
    count = 6 if invalid_index is None else invalid_index + 1
    assert shared.call_count == count
    for call, image in zip(shared.call_args_list, images[:count]):
        assert call.args[0] is image


@pytest.mark.parametrize('field', ['observed', 'injected', 'model'])
@pytest.mark.parametrize('kind', ['masked', 'complex'])
def test_dimension_comparison_plot_rejects_nonreal_images(field, kind):
    image = np.ones(IMAGE_BENCHMARK.IMAGE_SHAPE)
    bad = np.ma.array(image, mask=True) if kind == 'masked' else image.astype(complex)
    results = {key: {'mean_model': bad if field == 'model' else image}
               for key in ('fixed_0', 'fixed_1', 'fixed_2', 'variable')}
    with pytest.raises(ValueError, match='unmasked real'):
        IMAGE_BENCHMARK.plot_catalog_dimension_comparison(
            bad if field == 'observed' else image,
            bad if field == 'injected' else image, results,
        )


@pytest.mark.parametrize('lower,upper', [(0.0, 1.0), (0.02, 0.97)])
def test_truncated_normal_quantile_preserves_clipped_inverse_cdf(lower, upper):
    from scipy.special import ndtri
    from pcat.proposals import truncated_normal_quantile

    uniform = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
    probability = np.clip(lower + uniform * (upper - lower),
                          np.nextafter(0.0, 1.0), np.nextafter(1.0, 0.0))
    expected = 0.4 + 0.2 * ndtri(probability)
    np.testing.assert_array_equal(truncated_normal_quantile(uniform, 0.4, 0.2, lower, upper), expected)
    assert truncated_normal_quantile(0.5, 0.4, 0.2, lower, upper) == expected[2]


@pytest.mark.parametrize('kind', ['mixture', 'pixel'])
@pytest.mark.parametrize('seed', [3, 123])
def test_source_selection_preserves_seeded_draws(kind, seed, monkeypatch):
    from scipy.special import ndtr, ndtri
    from unittest.mock import Mock

    weights = np.array([0.4, 0.6])
    centers = np.array([0.2, 0.8])
    scales = np.array([0.1, 0.2])
    lower = ndtr(-centers / scales)
    upper = ndtr((1.0 - centers) / scales)
    probabilities = np.array([[0.8, 0.2], [0.1, 0.9]])
    if kind == 'mixture':
        selection = object.__new__(IMAGE_BENCHMARK.PointSourceSelection)
        selection.components = 2
        selection.uniform_fraction = 0.1
        means = np.column_stack((centers, centers))
        widths = np.column_stack((scales, scales))
        lower2, upper2 = np.column_stack((lower, lower)), np.column_stack((upper, upper))
        selection.parameters = lambda features: (weights, means, widths, lower2, upper2, probabilities)
    else:
        selection = object.__new__(IMAGE_BENCHMARK.PixelSourceSelection)
        selection.parameters = lambda features: (weights, centers, scales, lower, upper)
    selection.position_count = 2
    random = np.random.default_rng(seed)
    uniform_branch = random.random() < 0.1
    if uniform_branch:
        expected = random.random(2)
    elif kind == 'mixture':
        component = min(int(np.searchsorted(np.cumsum(weights), random.random())), 1)
        pixel = min(np.searchsorted(np.cumsum(probabilities[component]), random.random()), 1)
        coordinate = (pixel + random.random()) / 2
        probability = lower[component] + random.random() * (upper[component] - lower[component])
        probability = np.clip(probability, np.nextafter(0.0, 1.0), np.nextafter(1.0, 0.0))
        expected = np.array([coordinate, centers[component] + scales[component] * ndtri(probability)])
    else:
        pixel = min(int(np.searchsorted(np.cumsum(weights), random.random())), 1)
        probability = np.clip(lower[pixel] + random.random() * (upper[pixel] - lower[pixel]),
                              np.nextafter(0.0, 1.0), np.nextafter(1.0, 0.0))
        expected = np.array([(pixel + random.random()) / 2, centers[pixel] + scales[pixel] * ndtri(probability)])
    expected_next = random.random()
    quantile = Mock(wraps=IMAGE_BENCHMARK.truncated_normal_quantile)
    monkeypatch.setattr(IMAGE_BENCHMARK, 'truncated_normal_quantile', quantile)
    selection_index = Mock(wraps=IMAGE_BENCHMARK.bounded_cdf_index)
    monkeypatch.setattr(IMAGE_BENCHMARK, 'bounded_cdf_index', selection_index)
    actual_random = np.random.default_rng(seed)

    actual = selection.sample(np.array([0.0]), actual_random)

    np.testing.assert_array_equal(actual, expected)
    assert actual_random.random() == expected_next
    assert quantile.call_count == (0 if uniform_branch else 1)
    assert selection_index.call_count == (0 if uniform_branch else 2 if kind == 'mixture' else 1)


@pytest.mark.parametrize('seed', [3, 123])
def test_catalog_background_preserves_seeded_draw(seed, monkeypatch):
    from scipy.special import ndtr, ndtri
    from unittest.mock import Mock

    model = object.__new__(IMAGE_BENCHMARK.NeuralCatalogSelection)
    observed = np.full(IMAGE_BENCHMARK.IMAGE_SHAPE, 100.0)
    templates = IMAGE_BENCHMARK.point_source_templates()
    random = np.random.default_rng(seed)
    count = min(int(np.searchsorted(np.cumsum([0.4, 0.4, 0.2]), random.random())), 2)
    catalog = np.empty((0, 2))
    for _ in range(count):
        catalog = np.vstack((catalog, random.random(2) * [1.0, IMAGE_BENCHMARK.MAXIMUM_FLUX]))
    mean = observed.mean()
    for coordinate, source_flux in catalog:
        pixel = min(int(coordinate * templates.shape[1]), templates.shape[1] - 1)
        mean -= source_flux * templates.mean(axis=0)[pixel]
    scale = IMAGE_BENCHMARK.PIXEL_NOISE / np.sqrt(observed.size)
    lower = ndtr((IMAGE_BENCHMARK.BACKGROUND_BOUNDS[0] - mean) / scale)
    upper = ndtr((IMAGE_BENCHMARK.BACKGROUND_BOUNDS[1] - mean) / scale)
    probability = np.clip(lower + random.random() * (upper - lower),
                          np.nextafter(0.0, 1.0), np.nextafter(1.0, 0.0))
    expected_background = mean + scale * ndtri(probability)
    expected_next = random.random()
    quantile = Mock(wraps=IMAGE_BENCHMARK.truncated_normal_quantile)
    monkeypatch.setattr(IMAGE_BENCHMARK, 'truncated_normal_quantile', quantile)
    selection_index = Mock(wraps=IMAGE_BENCHMARK.bounded_cdf_index)
    monkeypatch.setattr(IMAGE_BENCHMARK, 'bounded_cdf_index', selection_index)
    draw, _ = model.bind(observed, learned=False)
    actual_random = np.random.default_rng(seed)

    actual_background, actual_catalog = draw(actual_random)

    np.testing.assert_array_equal(actual_background, [expected_background])
    np.testing.assert_array_equal(actual_catalog, catalog)
    assert actual_random.random() == expected_next
    quantile.assert_called_once()
    selection_index.assert_called_once()


@pytest.mark.parametrize('kind', ['mixture', 'pixel'])
def test_source_selection_network_parameters_and_cache_preserve_outputs(kind, monkeypatch):
    from collections import OrderedDict
    from scipy.special import expit, logsumexp, ndtr
    from unittest.mock import Mock

    cls = IMAGE_BENCHMARK.PointSourceSelection if kind == 'mixture' else IMAGE_BENCHMARK.PixelSourceSelection
    selection = object.__new__(cls)
    selection.mean = np.array([0.1, -0.2])
    selection.scale = np.array([2.0, 0.5])
    selection.position_count = 2
    selection.cache = OrderedDict()
    selection.components = 2
    selection.minimum_scale = 0.01
    random = np.random.default_rng(42)
    output_size = 10 if kind == 'mixture' else 6
    selection.layers = [(random.normal(size=(3, 2)), random.normal(size=3)),
                        (random.normal(size=(output_size, 3)), random.normal(size=output_size))]
    features = np.array([0.3, 0.4])
    output = (features - selection.mean) / selection.scale
    output = selection.layers[0][0] @ output + selection.layers[0][1]
    output = output * expit(output)
    output = selection.layers[1][0] @ output + selection.layers[1][1]
    if kind == 'mixture':
        weights = np.exp(output[:2] - logsumexp(output[:2]))
        means = expit(output[2:6].reshape(2, 2))
        scales = 0.01 + 0.49 * expit(output[6:10].reshape(2, 2))
        lower = ndtr(-means / scales)
        upper = ndtr((1.0 - means) / scales)
        cumulative = ndtr((np.linspace(0.0, 1.0, 3)[None, :] - means[:, 0, None]) / scales[:, 0, None])
        expected = (weights, means, scales, lower, upper,
                    np.diff(cumulative, axis=1) / (upper[:, 0] - lower[:, 0])[:, None])
    else:
        logits, center, spread = np.split(output, 3)
        weights = np.exp(logits - logsumexp(logits))
        center = expit(center)
        spread = 0.005 + 0.495 * expit(spread)
        expected = (weights, center, spread, ndtr(-center / spread), ndtr((1.0 - center) / spread))
    evaluator = Mock(wraps=IMAGE_BENCHMARK.numpy_silu_network)
    normalizer = Mock(wraps=IMAGE_BENCHMARK.normalized_log_weights)
    monkeypatch.setattr(IMAGE_BENCHMARK, 'numpy_silu_network', evaluator)
    monkeypatch.setattr(IMAGE_BENCHMARK, 'normalized_log_weights', normalizer)

    actual = selection.parameters(features)
    assert selection.parameters(features.copy()) is actual
    evaluator.assert_called_once()
    normalizer.assert_called_once()
    for value, reference in zip(actual, expected):
        np.testing.assert_array_equal(value, reference)
    for index in range(129):
        selection.parameters(np.array([index + 1.0, 0.0]))
    assert len(selection.cache) == 128
    assert features.tobytes() not in selection.cache


@pytest.mark.parametrize('kind', ['mixture', 'pixel'])
@pytest.mark.parametrize('flux', [0.0, 0.2, 0.8, 1.0])
def test_source_selection_preserves_cached_flux_density(kind, flux, monkeypatch):
    from scipy.special import ndtr
    from unittest.mock import Mock

    weights = np.array([0.4, 0.6])
    centers = np.array([0.2, 0.8])
    scales = np.array([0.1, 0.2])
    lower = ndtr(-centers / scales)
    upper = ndtr((1.0 - centers) / scales)
    unit = np.array([0.25, flux])
    if kind == 'mixture':
        selection = object.__new__(IMAGE_BENCHMARK.PointSourceSelection)
        selection.position_count = 2
        selection.uniform_fraction = 0.05
        means = np.column_stack((centers, centers))
        widths = np.column_stack((scales, scales))
        lower2 = np.column_stack((lower, lower))
        upper2 = np.column_stack((upper, upper))
        cumulative = ndtr((np.linspace(0.0, 1.0, 3)[None, :] - centers[:, None]) / scales[:, None])
        pixel_probabilities = np.diff(cumulative, axis=1) / (upper - lower)[:, None]
        selection.parameters = lambda features: (weights, means, widths, lower2, upper2, pixel_probabilities)
        density = np.exp(-0.5 * ((flux - centers) / scales)**2)
        density /= np.sqrt(2.0 * np.pi) * scales * (upper - lower)
        expected = np.log(0.95 * 2 * np.dot(weights * pixel_probabilities[:, 0], density) + 0.05)
    else:
        selection = object.__new__(IMAGE_BENCHMARK.PixelSourceSelection)
        selection.position_count = 2
        selection.parameters = lambda features: (weights, centers, scales, lower, upper)
        density = np.exp(-0.5 * ((flux - centers[0]) / scales[0])**2)
        density /= np.sqrt(2.0 * np.pi) * scales[0] * (upper[0] - lower[0])
        expected = np.log(0.9 * 2 * weights[0] * density + 0.1)
    shared = Mock(wraps=IMAGE_BENCHMARK.truncated_unit_normal_density)
    monkeypatch.setattr(IMAGE_BENCHMARK, 'truncated_unit_normal_density', shared)

    actual = selection.log_prob(np.array([0.0]), unit)

    assert actual == expected
    shared.assert_called_once()
    assert 'normalization_mass' in shared.call_args.kwargs


def test_point_source_templates_preserve_finite_image_footprint():
    templates = IMAGE_BENCHMARK.point_source_templates()
    assert templates.shape == (81, 2)
    assert np.all((templates.sum(axis=0) > 0.99) & (templates.sum(axis=0) < 1.0))
    for index, (column, row) in enumerate(IMAGE_BENCHMARK.SOURCE_PIXELS):
        larger = np.zeros((25, 25))
        larger[row + 8, column + 8] = 1.0
        rendered = IMAGE_BENCHMARK.forward_model_image(larger, IMAGE_BENCHMARK.PSF_SIGMA)
        np.testing.assert_allclose(
            templates[:, index].reshape(9, 9), rendered["observed_image"][8:17, 8:17], atol=1e-12
        )
    assert np.argmax(templates[:, 0]) != np.argmax(templates[:, 1])


def test_point_source_reference_is_normalized_and_grid_converged():
    observed, expected = IMAGE_BENCHMARK.simulate_image(17, [[0.25, 180.0], [0.75, 120.0]])
    original = observed.copy()
    coarse = IMAGE_BENCHMARK.reference_count_probabilities(observed, grid_size=51)
    fine = IMAGE_BENCHMARK.reference_count_probabilities(observed, grid_size=101)
    assert observed.shape == expected.shape == (9, 9)
    assert np.isfinite(fine).all()
    assert fine.sum() == pytest.approx(1.0)
    np.testing.assert_allclose(coarse, fine, atol=2e-3)
    np.testing.assert_array_equal(observed, original)


def test_blind_pixel_grid_reference_and_source_selection():
    pytest.importorskip("torch")
    pixels = tuple((column, row) for row in range(3, 6) for column in range(3, 6))
    observed, expected = IMAGE_BENCHMARK.simulate_image(71, [[0.35, 180.0]], source_pixels=pixels)
    reference = IMAGE_BENCHMARK.reference_count_probabilities(observed, grid_size=31, source_pixels=pixels)
    assert reference.sum() == pytest.approx(1.0)
    assert IMAGE_BENCHMARK.point_source_templates(pixels).shape == (81, 9)
    model = IMAGE_BENCHMARK.NeuralCatalogSelection.fit(96, 2, 72, source_pixels=pixels)
    draw, density = model.bind(observed)
    random = np.random.default_rng(73)
    for _ in range(20):
        base, catalog = draw(random)
        assert np.isfinite(density(base, catalog))
        assert np.all((catalog[:, 0] >= 0.0) & (catalog[:, 0] <= 1.0))
    nodes, weights = np.polynomial.legendre.leggauss(80)
    feature = np.r_[IMAGE_BENCHMARK.image_features(observed, IMAGE_BENCHMARK.point_source_templates(pixels)), 0.5]
    total = sum(np.dot(weights / (2.0 * len(pixels)), [
        np.exp(model.sources.log_prob(feature, [(pixel + 0.5) / len(pixels), (node + 1.0) / 2.0]))
        for node in nodes]) for pixel in range(len(pixels)))
    assert total == pytest.approx(1.0, abs=1e-6)


def test_point_source_training_and_sampler_use_image_pixels(monkeypatch):
    from unittest.mock import Mock

    pytest.importorskip("torch")
    conditions, objects = IMAGE_BENCHMARK.training_pairs(48, 7)
    assert conditions.shape == (48, 2)
    assert objects.shape == (48, 2)
    network = IMAGE_BENCHMARK.NeuralElementProposal.fit(
        conditions, objects, hidden_sizes=(8,), number_components=2,
        epochs=2, batch_size=24, seed=8,
    )
    observed, _ = IMAGE_BENCHMARK.simulate_image(9, [])
    original = observed.copy()
    likelihood = IMAGE_BENCHMARK.catalog_image_log_likelihood
    def original_likelihood(data, background, catalog, templates):
        residual = data.ravel() - background - IMAGE_BENCHMARK.source_image(catalog, templates)
        return -0.5 * float(np.sum((residual / IMAGE_BENCHMARK.PIXEL_NOISE)**2))

    monkeypatch.setattr(IMAGE_BENCHMARK, 'catalog_image_log_likelihood', original_likelihood)
    expected, expected_arrays = IMAGE_BENCHMARK.compare_image(observed, network, number_steps=80, chains=1, seed=10)
    shared = Mock(wraps=likelihood)
    monkeypatch.setattr(IMAGE_BENCHMARK, 'catalog_image_log_likelihood', shared)
    result, arrays = IMAGE_BENCHMARK.compare_image(observed, network, number_steps=80, chains=1, seed=10)
    assert len(result["reference_count_probability"]) == 3
    assert {run["method"] for run in result["runs"]} == {"prior", "neural"}
    assert arrays["neural_chain0_count"].size == 30
    assert result['reference_count_probability'] == expected['reference_count_probability']
    assert arrays.keys() == expected_arrays.keys()
    for name in arrays:
        np.testing.assert_array_equal(arrays[name], expected_arrays[name])
    assert shared.call_count > 0
    np.testing.assert_array_equal(observed, original)


def test_point_source_selection_integrates_candidate_coordinate_without_changing_pixel_flux_density():
    pytest.importorskip("torch")
    conditions, objects = IMAGE_BENCHMARK.training_pairs(96, 27)
    network = IMAGE_BENCHMARK.NeuralElementProposal.fit(
        conditions, objects, hidden_sizes=(8,), number_components=2,
        epochs=2, batch_size=32, seed=28,
    )
    selection = IMAGE_BENCHMARK.PointSourceSelection(network)
    nodes, weights = np.polynomial.legendre.leggauss(80)
    condition = conditions[0]
    for pixel in range(2):
        coordinates = pixel / 2.0 + (nodes + 1.0) / 4.0
        for flux in (0.1, 0.4, 0.8):
            unit = np.column_stack((coordinates, np.full(coordinates.size, flux)))
            native_integral = np.dot(weights / 4.0, np.exp(network.log_prob_batch(condition, unit)))
            density = np.exp(selection.log_prob(condition, [(pixel + 0.5) / 2.0, flux]))
            assert density / 2.0 == pytest.approx(native_integral, rel=2e-5, abs=1e-7)
    flux = (nodes + 1.0) / 2.0
    total = sum(np.dot(weights / 4.0, [np.exp(selection.log_prob(condition, [coordinate, value])) for value in flux])
                for coordinate in (0.25, 0.75))
    assert total == pytest.approx(1.0, abs=1e-6)
    random = np.random.default_rng(29)
    samples = np.asarray([selection.sample(condition, random) for _ in range(6000)])
    expected_pixel = np.dot(weights / 4.0, [np.exp(selection.log_prob(condition, [0.25, value])) for value in flux])
    assert np.mean(samples[:, 0] < 0.5) == pytest.approx(expected_pixel, abs=0.025)
    assert np.all((samples >= 0.0) & (samples <= 1.0))


def test_complete_neural_catalog_draws_and_finite_densities(monkeypatch):
    pytest.importorskip("torch")
    from unittest.mock import Mock

    model = IMAGE_BENCHMARK.NeuralCatalogSelection.fit(96, 2, 51)
    observed, _ = IMAGE_BENCHMARK.simulate_image(52, [[0.25, 180.0]])
    evaluator = Mock(wraps=IMAGE_BENCHMARK.numpy_silu_network)
    monkeypatch.setattr(IMAGE_BENCHMARK, 'numpy_silu_network', evaluator)
    draw, density = model.bind(observed)
    evaluator.assert_called_once()
    random = np.random.default_rng(53)
    for _ in range(30):
        base, catalog = draw(random)
        assert 90.0 <= base[0] <= 110.0
        assert catalog.shape[1] == 2 and len(catalog) <= 2
        assert np.isfinite(density(base, catalog))
    assert IMAGE_BENCHMARK.finite_rhat([np.zeros(20), np.zeros(20)]) is None


def test_prior_catalog_suggestions_have_known_density_without_trained_weights():
    from scipy.stats import truncnorm

    model = IMAGE_BENCHMARK.NeuralCatalogSelection()
    observed, _ = IMAGE_BENCHMARK.simulate_image(52, [[0.25, 180.0]])
    draw, density = model.bind(observed, learned=False)
    templates = IMAGE_BENCHMARK.point_source_templates()
    random = np.random.default_rng(59)
    counts = []
    for _ in range(1200):
        base, catalog = draw(random)
        counts.append(len(catalog))
        assert 90.0 <= base[0] <= 110.0
        assert np.all((catalog[:, 0] >= 0.0) & (catalog[:, 0] <= 1.0))
        assert np.all((catalog[:, 1] >= 0.0) & (catalog[:, 1] <= 500.0))
        mean = np.mean(observed.ravel() - IMAGE_BENCHMARK.source_image(catalog, templates))
        scale = 10.0 / 9.0
        expected = np.log([0.4, 0.4, 0.2][len(catalog)]) - len(catalog) * np.log(500.0)
        expected += truncnorm.logpdf(base[0], (90.0 - mean) / scale, (110.0 - mean) / scale,
                                     loc=mean, scale=scale)
        assert density(base, catalog) == pytest.approx(expected, abs=1e-10)
    np.testing.assert_allclose(np.bincount(counts, minlength=3) / len(counts), [0.4, 0.4, 0.2], atol=0.04)


def test_image_efficiency_summary_reports_paired_ratios_and_training_cost():
    cases = []
    for count in range(3):
        rows = []
        for method, multiplier in (("prior", 1.0), ("catalog", 2.0)):
            rows.append({
                "method": method, "combined_count_probability": [0.4, 0.4, 0.2],
                "count_ess": 100.0 * multiplier, "sampling_seconds": 10.0,
                "count_ess_per_second": 10.0 * multiplier,
                "log_posterior_ess_per_second": 20.0 * multiplier,
                "total_variation_from_reference": 0.01, "count_rhat": 1.0, "log_posterior_rhat": 1.0,
            })
        cases.append({"injected_source_count": count, "runs": rows})
    summary = IMAGE_BENCHMARK.summarize_efficiency(cases, {"catalog": 30.0}, 67)["catalog"]
    assert summary["median_count_ess_per_second_ratio"] == 2.0
    assert summary["median_count_ess_per_second_ratio_95pct_image_bootstrap_interval"] == [2.0, 2.0]
    assert summary["median_training_inclusive_count_ess_per_second_ratio"] == 1.0
    assert summary["median_training_inclusive_log_posterior_ess_per_second_ratio"] == 1.0
    assert summary["median_total_variation_difference_from_prior"] == 0.0
    cases[0]["runs"][0]["count_ess_per_second"] = 0.0
    summary = IMAGE_BENCHMARK.summarize_efficiency(cases, {"catalog": 30.0}, 67)["catalog"]
    assert summary["median_count_ess_per_second_ratio"] is None
    assert not summary["all_count_statistics_defined"]


@pytest.mark.parametrize("typefileplot", ["png", "pdf"])
def test_point_source_count_plot_pads_endpoint_markers(monkeypatch, tmp_path, typefileplot):
    import tdpy.plotting
    cases = [{"injected_source_count": index, "reference_count_probability": [1.0, 0.0, 0.0],
              "runs": [{"method": method, "combined_count_probability": [1.0, 0.0, 0.0]}
                       for method in ("prior", "neural")]} for index in range(3)]
    arrays = {f"case{index}_observed": np.full((9, 9), 100.0 + index) for index in range(3)}

    def check_figure(figure, output, output_type, **kwargs):
        assert output_type == typefileplot
        for axis in figure.axes[3:6]:
            assert axis.get_xlim()[0] < -0.1 and axis.get_xlim()[1] > 2.1
            assert axis.get_ylim()[0] < -0.04 and axis.get_ylim()[1] > 1.04
            for line in axis.lines:
                np.testing.assert_array_equal(line.get_xdata(), [0, 1, 2])
                np.testing.assert_array_equal(line.get_ydata(), [1.0, 0.0, 0.0])
        assert kwargs["font_size"] == 12

    monkeypatch.setattr(tdpy.plotting, "save_figure", check_figure)
    IMAGE_BENCHMARK.plot_results(
        {"cases": cases}, arrays, tmp_path / f"counts.{typefileplot}", typefileplot
    )


def test_replicated_count_plot_shows_catalog_proposal_and_scales_tv(monkeypatch, tmp_path):
    import tdpy.plotting

    methods = ("prior", "neural", "catalog")
    cases, arrays = [], {}
    for count in range(3):
        for scene in range(4):
            index = 4 * count + scene
            cases.append({
                "injected_source_count": count,
                "runs": [{
                    "method": method,
                    "total_variation_from_reference": 0.001 * (count + scene + offset),
                } for offset, method in enumerate(methods, start=1)],
            })
            arrays[f"case{index}_observed"] = np.full((9, 9), 100.0 + index)

    def check_figure(figure, output, output_type, **kwargs):
        from matplotlib.backends.backend_agg import FigureCanvasAgg

        assert figure.get_size_inches()[0] >= 6.0
        for axis in figure.axes[3:6]:
            assert len(axis.collections) == 3
            assert axis.get_ylim()[0] == 0.0
            assert axis.get_ylim()[1] < 0.1
            assert axis.get_xticks().size == 0
        FigureCanvasAgg(figure)
        figure.canvas.draw()
        renderer = figure.canvas.get_renderer()
        label_boxes = [axis.xaxis.label.get_window_extent(renderer) for axis in figure.axes[3:6]]
        legend_box = figure.legends[0].get_window_extent(renderer)
        assert all(not first.overlaps(second)
                   for index, first in enumerate(label_boxes)
                   for second in label_boxes[index + 1:])
        assert all(not legend_box.overlaps(label_box) for label_box in label_boxes)
        legend_labels = [text.get_text() for text in figure.legends[0].get_texts()]
        assert legend_labels == ["Standard PCAT", "Single source", "Whole catalog", "Median"]
        assert all(text.get_fontsize() == 12 for text in figure.legends[0].get_texts())
        assert output_type == "pdf"
        assert kwargs["font_size"] == 12

    monkeypatch.setattr(tdpy.plotting, "save_figure", check_figure)
    IMAGE_BENCHMARK.plot_replicated_results(
        {"cases": cases}, arrays, tmp_path / "complete_catalog.pdf", "pdf"
    )


def test_exact_grid_posterior_reuses_normalized_residuals(monkeypatch):
    from unittest.mock import Mock
    from tdpy.statistics import sum_squared_normalized_residuals

    design = BENCHMARK._design_matrix()
    observations = BENCHMARK.BACKGROUND + 0.4 * BENCHMARK.BOUND * design[:, 0]
    original = observations.copy(), design.copy()
    assert BENCHMARK.sum_squared_normalized_residuals is sum_squared_normalized_residuals
    monkeypatch.setattr(BENCHMARK, 'sum_squared_normalized_residuals',
                        lambda residual, uncertainty, *, axis: np.sum((residual / uncertainty)**2, axis=axis))
    expected = BENCHMARK._exact_posterior(observations, design)
    shared = Mock(wraps=sum_squared_normalized_residuals)
    monkeypatch.setattr(BENCHMARK, 'sum_squared_normalized_residuals', shared)
    actual = BENCHMARK._exact_posterior(observations, design)
    for array, expected_array in zip(actual, expected):
        np.testing.assert_array_equal(array, expected_array)
    shared.assert_called_once()
    assert shared.call_args.args[1] == BENCHMARK.NOISE
    assert shared.call_args.kwargs == {'axis': 1}
    np.testing.assert_array_equal(observations, original[0])
    np.testing.assert_array_equal(design, original[1])


def test_exact_grid_posterior_is_normalized_and_centered_for_zero_data():
    design = BENCHMARK._design_matrix()
    observations = BENCHMARK.BACKGROUND + BENCHMARK.BOUND * design.sum(axis=1)
    axis, probability = BENCHMARK._exact_posterior(observations, design)

    assert axis.shape == (BENCHMARK.GRID_SIZE,)
    assert probability.shape == (BENCHMARK.GRID_SIZE, BENCHMARK.GRID_SIZE)
    assert np.isfinite(probability).all()
    assert probability.sum() == pytest.approx(1.0)
    assert np.sum(probability * np.meshgrid(axis, axis, indexing="ij")[0]) == pytest.approx(
        0.0, abs=1e-10
    )


def test_diffusion_sampler_returns_reproducible_in_bounds_draws():
    pytest.importorskip("torch")
    design = BENCHMARK._design_matrix()
    conditions, coefficients = BENCHMARK._simulate_pairs(design, 96, 17)
    model = BENCHMARK.ConditionalDiffusionPosterior.fit(
        conditions, coefficients, steps=8, epochs=2, batch_size=32, seed=19
    )

    first = model.sample(conditions[0], 24, 23)
    second = model.sample(conditions[0], 24, 23)

    assert first.shape == (24, 2)
    assert np.isfinite(first).all()
    assert np.all(first >= -BENCHMARK.BOUND)
    assert np.all(first <= BENCHMARK.BOUND)
    np.testing.assert_array_equal(first, second)


def test_grid_reference_draws_remain_within_prior_support():
    axis = np.linspace(-BENCHMARK.BOUND, BENCHMARK.BOUND, BENCHMARK.GRID_SIZE)
    probability = np.zeros((axis.size, axis.size))
    probability[0, -1] = 0.5
    probability[-1, 0] = 0.5

    samples = BENCHMARK._sample_exact(axis, probability, 2000, seed=31)

    assert np.all(samples >= -BENCHMARK.BOUND)
    assert np.all(samples <= BENCHMARK.BOUND)


def test_total_variation_is_bounded_for_finite_samples():
    axis = np.linspace(-1.0, 1.0, 21)
    probability = np.ones((axis.size, axis.size)) / axis.size**2
    samples = np.column_stack((np.zeros(100), np.zeros(100)))

    distance = BENCHMARK._total_variation(samples, axis, probability)

    assert 0.0 <= distance <= 1.0


def test_coverage_and_scene_bootstrap_intervals_are_valid_and_seeded():
    interval = BENCHMARK._wilson_interval(18, 20)
    first = BENCHMARK._bootstrap_median_interval([0.04, 0.06, 0.08], seed=29)
    second = BENCHMARK._bootstrap_median_interval([0.04, 0.06, 0.08], seed=29)

    assert len(interval) == len(first) == 2
    assert interval[0] < 0.9 < interval[1]
    assert first[0] <= 0.06 <= first[1]
    assert first == second


@pytest.mark.parametrize('trials', [1, 20, 100])
@pytest.mark.parametrize('success_case', ['zero', 'half', 'full'])
@pytest.mark.parametrize('z_score', [0.0, 1.0, 1.96])
def test_benchmark_wilson_interval_preserves_convention(trials, success_case, z_score):
    successes = {'zero': 0, 'half': trials // 2, 'full': trials}[success_case]
    fraction = successes / trials
    denominator = 1.0 + z_score**2 / trials
    center = (fraction + z_score**2 / (2.0 * trials)) / denominator
    radius = z_score * np.sqrt(fraction * (1.0 - fraction) / trials
                               + z_score**2 / (4.0 * trials**2)) / denominator
    actual = BENCHMARK._wilson_interval(successes, trials, z=z_score)
    assert isinstance(actual, list) and all(isinstance(value, float) for value in actual)
    np.testing.assert_allclose(actual, [center - radius, center + radius], rtol=1e-14, atol=1e-15)
    if successes == 0:
        assert actual[0] == 0.0
    if successes == trials:
        assert actual[1] == 1.0