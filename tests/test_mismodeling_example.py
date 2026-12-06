import importlib.util
from pathlib import Path

import numpy as np
import pytest

SCRIPT = (Path(__file__).resolve().parents[1] / "examples" / "mismodeling_flare_catalog"
          / "mismodeling_flare_catalog.py")
SPECIFICATION = importlib.util.spec_from_file_location("mismodeling_flare_catalog", SCRIPT)
example = importlib.util.module_from_spec(SPECIFICATION)
SPECIFICATION.loader.exec_module(example)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('container', ['scalar', 'array', 'masked'])
@pytest.mark.parametrize('width', [-1., 0., 0.2, 2.])
def test_gaussian_density_reuses_peak_with_original_normalization(dtype, container, width, monkeypatch):
    from unittest.mock import Mock
    from tdpy.numerics import gaussian_peak_profile
    from tdpy.statistics import standard_gaussian_integral

    values = np.array([-1., 0.25, 2.], dtype=dtype)
    if container == 'scalar':
        values = values[1]
    elif container == 'masked':
        values = np.ma.array(values, mask=[False, True, False])
    original = values.copy()
    mean = dtype(0.25)
    adjusted_width = max(float(width), 1e-12)
    standardized = (values - mean) / adjusted_width
    expected = np.exp(-0.5 * standardized**2) / (adjusted_width * np.sqrt(2.0 * np.pi))
    assert example.gaussian_peak_profile is gaussian_peak_profile
    shared = Mock(wraps=gaussian_peak_profile)
    normalization = Mock(wraps=standard_gaussian_integral)
    monkeypatch.setattr(example, 'gaussian_peak_profile', shared)
    monkeypatch.setattr(example, 'standard_gaussian_integral', normalization)

    actual = example.gaussian_density(values, mean, width)

    np.testing.assert_equal(actual, expected)
    assert type(actual) is type(expected)
    assert np.asarray(actual).dtype == np.asarray(expected).dtype
    np.testing.assert_equal(values, original)
    shared.assert_called_once_with(values, mean, adjusted_width)
    normalization.assert_called_once_with(use_numpy=True)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('light_curve', ['A', 'B'])
def test_flare_comparison_plots_reuse_count_residual(dtype, light_curve, tmp_path, monkeypatch):
    import matplotlib.pyplot as plt
    from unittest.mock import Mock
    from tdpy.statistics import count_residual

    counts = np.array([0., 2., 4., 10.], dtype=dtype)
    models = [np.array([.2, 1., 3., 8.], dtype=dtype), np.array([.5, 3., 2., 9.], dtype=dtype)]
    originals = [counts.copy(), *(model.copy() for model in models)]
    light_curves = {'time': example.TIME_OFFSET + np.arange(4.) / 24.,
                    'counts': {light_curve: counts}, 'baselines': {'modulated': np.ones(4)}}
    fits = [row for row in example.FITS if row[1] == light_curve]
    summary = {row[0]: {'model': model, 'mean_number': 1., 'chi2_per_bin': 1.}
               for row, model in zip(fits, models)}
    figures = []
    monkeypatch.setattr(example, 'save', lambda figure, *args: figures.append(figure) or tmp_path / 'unused.png')
    assert example.count_residual is count_residual
    shared = Mock(wraps=count_residual)
    monkeypatch.setattr(example, 'count_residual', shared)
    try:
        example.plot_light_curve_fits(light_curves, summary, light_curve, 'png')
        assert shared.call_count == 2 and len(figures) == 1
        for index, model in enumerate(models):
            expected = (counts - model) / np.sqrt(np.maximum(model, 1.0))
            np.testing.assert_array_equal(figures[0].axes[index + 1].lines[0].get_ydata(), expected)
            np.testing.assert_array_equal(shared.call_args_list[index].args[0], counts)
            np.testing.assert_array_equal(shared.call_args_list[index].args[1], model)
        for actual, original in zip([counts, *models], originals):
            np.testing.assert_equal(actual, original)
    finally:
        for figure in figures:
            plt.close(figure)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('seed', [3, 42])
def test_residual_summary_reuses_shared_reductions(dtype, seed, monkeypatch):
    from unittest.mock import Mock
    from tdpy.statistics import count_residual, sum_of_squares, sum_squared_residuals_over_variance

    counts = np.array([0., 3., 12., 25.], dtype=dtype)
    models = np.array([[0., 2., 10., 21.], [1., 3., 12., 24.], [2., 4., 13., 26.]], dtype=dtype)
    originals = counts.copy(), models.copy()
    assert example.sum_of_squares is sum_of_squares
    assert example.sum_squared_residuals_over_variance is sum_squared_residuals_over_variance
    assert example.count_residual is count_residual
    monkeypatch.setattr(example, 'sum_of_squares', lambda values: np.sum(values**2))
    monkeypatch.setattr(example, 'sum_squared_residuals_over_variance',
                        lambda residual, variance, *, axis: np.sum(residual**2 / variance, axis=axis))
    monkeypatch.setattr(example, 'count_residual', lambda observed, expected, *, variance:
                        (observed - expected) / np.sqrt(variance))
    reference_rng = np.random.default_rng(seed)
    expected = example.calculate_residual_diagnostics(counts, models, reference_rng, 20)
    expected_next = reference_rng.random()
    shared_total = Mock(wraps=sum_of_squares)
    shared_predictive = Mock(wraps=sum_squared_residuals_over_variance)
    shared_residual = Mock(wraps=count_residual)
    monkeypatch.setattr(example, 'sum_of_squares', shared_total)
    monkeypatch.setattr(example, 'sum_squared_residuals_over_variance', shared_predictive)
    monkeypatch.setattr(example, 'count_residual', shared_residual)
    actual_rng = np.random.default_rng(seed)

    actual = example.calculate_residual_diagnostics(counts, models, actual_rng, 20)

    assert actual.keys() == expected.keys()
    for key in actual:
        np.testing.assert_array_equal(actual[key], expected[key])
        assert type(actual[key]) is type(expected[key])
    assert actual_rng.random() == expected_next
    shared_total.assert_called_once()
    shared_predictive.assert_called_once()
    shared_residual.assert_called_once()
    np.testing.assert_array_equal(shared_residual.call_args.args[0], counts)
    np.testing.assert_array_equal(shared_residual.call_args.args[1], np.median(models, axis=0))
    np.testing.assert_array_equal(shared_residual.call_args.kwargs['variance'], np.maximum(np.median(models, axis=0), 1.0))
    assert shared_predictive.call_args.kwargs == {'axis': 1}
    np.testing.assert_array_equal(counts, originals[0])
    np.testing.assert_array_equal(models, originals[1])


@pytest.mark.parametrize('seed', [3, 42])
def test_flare_mismodeling_reuses_minutes_per_day(seed, monkeypatch):
    from unittest.mock import Mock
    from tdpy.numerics import arithmetic_midpoint
    import tdpy.time_units as time_units

    shared = Mock(wraps=time_units.minutes_per_day)
    monkeypatch.setattr(time_units, 'minutes_per_day', shared)
    specification = importlib.util.spec_from_file_location('mismodeling_minutes_test', SCRIPT)
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    shared.assert_called_once_with()
    assert module.MINUTES_PER_DAY == 1440.0
    assert type(module.MINUTES_PER_DAY) is float
    assert module.CADENCE == 2.0 / 1440.0
    for name, values in [('scalrise', [5.0, 4.0, 7.0, 6.0]),
                         ('scalfall', [40.0, 25.0, 55.0, 30.0])]:
        np.testing.assert_array_equal(module.INJECTED[name], np.array(values) / 1440.0)
    for name, bounds in [('scalrise', (2.0, 15.0)), ('scalfall', (6.0, 90.0)),
                         ('fwhm', (2.0, 120.0))]:
        assert module.LIMITS[name] == tuple(value / 1440.0 for value in bounds)
    midpoint = Mock(wraps=arithmetic_midpoint)
    monkeypatch.setattr(module, 'arithmetic_midpoint', midpoint)
    actual = module.simulate_light_curves(seed)
    midpoint.assert_called_once()
    np.testing.assert_array_equal(midpoint.call_args.args[0], actual['edges'][1:])
    np.testing.assert_array_equal(midpoint.call_args.args[1], actual['edges'][:-1])
    monkeypatch.setattr(module, 'arithmetic_midpoint', lambda lower, upper: 0.5 * (lower + upper))
    monkeypatch.setattr(module, 'CADENCE', 2.0 / 1440.0)
    monkeypatch.setitem(module.INJECTED, 'scalrise', np.array([5.0, 4.0, 7.0, 6.0]) / 1440.0)
    monkeypatch.setitem(module.INJECTED, 'scalfall', np.array([40.0, 25.0, 55.0, 30.0]) / 1440.0)
    reference = module.simulate_light_curves(seed)
    for key in ('edges', 'time'):
        np.testing.assert_array_equal(actual[key], reference[key])
    for key in ('baselines', 'counts'):
        for name in actual[key]:
            np.testing.assert_array_equal(actual[key][name], reference[key][name])


@pytest.mark.parametrize('seed', [3, 42])
def test_synthetic_modulation_reuses_shared_angle_and_preserves_draws(seed, monkeypatch):
    from unittest.mock import Mock
    from tdpy.exoplanet import unwrapped_orbital_angle

    assert example.unwrapped_orbital_angle is unwrapped_orbital_angle
    monkeypatch.setattr(example, 'unwrapped_orbital_angle', lambda time, period: 2.0 * np.pi * time / period)
    expected = example.simulate_light_curves(seed)
    shared = Mock(wraps=unwrapped_orbital_angle)
    monkeypatch.setattr(example, 'unwrapped_orbital_angle', shared)
    actual = example.simulate_light_curves(seed)
    for key in ('edges', 'time'):
        np.testing.assert_array_equal(actual[key], expected[key])
    for key in ('baselines', 'counts'):
        for name in actual[key]:
            np.testing.assert_array_equal(actual[key][name], expected[key][name])
    shared.assert_called_once()
    np.testing.assert_array_equal(shared.call_args.args[0], actual['time'] - example.TIME_OFFSET)
    assert shared.call_args.args[1] == example.MODULATION_PERIOD


def test_each_light_curve_has_a_correct_and_a_misspecified_fit():
    light_curves = example.simulate_light_curves()
    assert light_curves["counts"]["A"].shape == light_curves["counts"]["B"].shape == light_curves["time"].shape
    # light curve B differs from A only through the rotational modulation of the quiescent level
    modulation = light_curves["baselines"]["modulated"] / light_curves["baselines"]["constant"] - 1.0
    np.testing.assert_allclose(np.abs(modulation).max(), example.MODULATION_AMPLITUDE, rtol=1e-3)
    for light_curve in ("A", "B"):
        fits = [row for row in example.FITS if row[1] == light_curve]
        assert len(fits) == 2
        assert sum("misspecified" in row[4] for row in fits) == 1
        assert {(row[2], row[3]) for row in fits} != {fits[0][2:4]}
    # run names differ from the folder name, so cache cleanup cannot delete the example folder
    assert all(row[0] != SCRIPT.parent.name for row in example.FITS)


@pytest.mark.parametrize("baseline_kind", ["constant", "modulated"])
def test_example_reuses_shared_fits_writer_and_preserves_baseline_template(tmp_path, monkeypatch, baseline_kind):
    from unittest.mock import Mock
    from astropy.io import fits
    from pcat import sampling
    from pcat.demo import write_time_series_fits
    from tdpy.angles import arcseconds_to_radians

    assert example.write_time_series_fits is write_time_series_fits
    writer = Mock(wraps=write_time_series_fits)
    angle = Mock(wraps=arcseconds_to_radians)
    monkeypatch.setattr(example, "write_time_series_fits", writer)
    monkeypatch.setattr(example, "arcseconds_to_radians", angle)
    monkeypatch.setattr(example, "EXAMPLE_PATH", tmp_path)
    captured = {}
    def sample(**configuration):
        captured.update(configuration)
    monkeypatch.setattr(sampling, "sample", sample)
    posterior = object()
    monkeypatch.setattr(example, "readfile", lambda path: posterior)
    light_curves = example.simulate_light_curves()
    result = example.run_fit(light_curves, "writer_test", "B", "flarfred", baseline_kind, numbswep=300)
    assert result is posterior
    writer.assert_called_once()
    angle.assert_called_once_with(100.0)
    assert captured['maxmgangdata'] == 100.0 / (3600.0 * 180.0 / np.pi)
    input_path = Path(example.retr_pathrun(tmp_path, "writer_test")) / "data" / "inpt"
    observed = fits.getdata(input_path / "sbrt.fits")
    exposure = fits.getdata(input_path / "expo.fits")
    np.testing.assert_array_equal(observed[:, 0, 0, 0], light_curves["counts"]["B"])
    np.testing.assert_allclose(exposure[:, 0, 0] * np.diff(light_curves["edges"]), 1.0)
    np.testing.assert_array_equal(
        captured["dictfitt"]["sbrtbacknorm"][0][:, 0, 0], light_curves["baselines"][baseline_kind],
    )


@pytest.mark.parametrize("legacy", [False, True])
def test_existing_mismodeling_run_is_preserved_before_writing_inputs(tmp_path, monkeypatch, legacy):
    monkeypatch.setattr(example, "EXAMPLE_PATH", tmp_path)
    run_name = "preserved_run"
    root = Path(example.retr_pathrun(tmp_path, run_name))
    cached = tmp_path / "data" / "outp" / run_name if legacy else root / "data" / "outp"
    cached.mkdir(parents=True)
    marker = cached / "preserve.txt"
    marker.write_text("existing scientific output")
    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        example.run_fit(example.simulate_light_curves(), run_name, "A", "flargauss", "constant", 300)
    assert marker.read_text() == "existing scientific output"
    assert not (root / "data" / "inpt").exists()


def test_misspecified_profile_fit_samples_gaussian_flares(tmp_path, monkeypatch):
    monkeypatch.setattr(example, "EXAMPLE_PATH", tmp_path)
    monkeypatch.setattr(example, "NUMBER_CHAINS", 1)
    light_curves = example.simulate_light_curves()
    posterior = example.run_fit(light_curves, "profile_wrong_test", "A", "flargauss", "constant", numbswep=300)
    catalog = posterior.listpostdictelem[-1][0]
    assert "fwhm" in catalog and "scalrise" not in catalog
    number = np.asarray(posterior.listpostnumbelem).ravel()
    assert np.all((number >= 0) & (number <= example.MAXIMUM_NUMBER))
    model = np.asarray(posterior.listpostcntpmodl)[:, :, 0, 0]
    assert model.shape[1] == light_curves["time"].size and np.isfinite(model).all()


def test_residual_and_predictive_chi_squared_shape_diagnostics(tmp_path, monkeypatch):
    rng = np.random.default_rng(41)
    model = np.full(500, 1000.0)
    counts = rng.poisson(model)
    posterior_models = np.tile(model, (16, 1))
    diagnostics = example.calculate_residual_diagnostics(
        counts, posterior_models, np.random.default_rng(52), number_replicates=300
    )

    assert abs(diagnostics["residual"].mean()) < 0.2
    assert abs(diagnostics["residual"].std(ddof=1) - 1.0) < 0.1
    assert diagnostics["chi2_predictive"].shape == (300,)
    assert abs(diagnostics["chi2_predictive"].mean() - counts.size) < 20.0
    assert 0.0 <= diagnostics["chi2_upper_tail_fraction"] <= 1.0

    monkeypatch.setattr(example, "VISUAL_PATH", tmp_path)
    summary = {row[0]: diagnostics for row in example.FITS}
    figure_path = example.plot_residual_chi2_shapes(summary, "png")
    assert figure_path.is_file()
    assert figure_path.stat().st_size > 10_000


@pytest.mark.parametrize("counts,models", [
    ([-1.0, 1.0], [[1.0, 1.0]]),
    ([], [[]]),
    (np.ma.array([1.0, 2.0], mask=[True, False]), [[1.0, 2.0]]),
    ([1.0, 2.0], np.ma.array([[1.0, 2.0]], mask=[[False, True]])),
])
def test_residual_shapes_reject_invalid_or_missing_observations(counts, models):
    with pytest.raises(ValueError):
        example.calculate_residual_diagnostics(counts, models, np.random.default_rng(1), 10)


@pytest.mark.parametrize('field', ['counts', 'models'])
@pytest.mark.parametrize('imaginary', [0., 1.])
def test_residual_shapes_reject_complex_before_using_rng(field, imaginary):
    counts = np.array([1., 2.])
    models = np.array([[1., 2.]])
    if field == 'counts':
        counts = counts.astype(complex) + imaginary * 1j
    else:
        models = models.astype(complex) + imaginary * 1j
    original_counts = counts.copy()
    original_models = models.copy()
    rng = np.random.default_rng(42)
    with pytest.raises(ValueError, match='unmasked real'):
        example.calculate_residual_diagnostics(counts, models, rng, 10)
    assert rng.random() == np.random.default_rng(42).random()
    np.testing.assert_array_equal(counts, original_counts)
    np.testing.assert_array_equal(models, original_models)


@pytest.mark.parametrize('kind', ['masked', 'complex'])
def test_summary_rejects_invalid_posterior_models_before_coercion(kind):
    from types import SimpleNamespace

    models = np.full((2, 3, 1, 1), 5.0)
    if kind == 'masked':
        models = np.ma.array(models, mask=False)
        models.mask[0, 0, 0, 0] = True
    else:
        models = models.astype(complex) + 1j
    run_name, light_curve, *_ = example.FITS[0]
    posterior = SimpleNamespace(listpostcntpmodl=models, listpostnumbelem=[0, 1])
    with pytest.raises(ValueError, match='unmasked real'):
        example.summarize({'counts': {light_curve: np.array([4., 5., 6.])}}, {run_name: posterior})


def test_summary_preserves_fully_unmasked_posterior_results():
    from types import SimpleNamespace

    models = np.array([[[[4.]], [[5.]], [[6.]]], [[[5.]], [[6.]], [[7.]]]])
    masked_models = np.ma.array(models, mask=False)
    light_curves = {'counts': {'A': np.array([4., 5., 6.]), 'B': np.array([5., 6., 7.])}}
    reference = {row[0]: SimpleNamespace(listpostcntpmodl=models, listpostnumbelem=[0, 1])
                 for row in example.FITS}
    unmasked = {row[0]: SimpleNamespace(listpostcntpmodl=masked_models, listpostnumbelem=[0, 1])
                for row in example.FITS}
    expected = example.summarize(light_curves, reference)
    actual = example.summarize(light_curves, unmasked)
    for run_name in expected:
        for key in expected[run_name]:
            np.testing.assert_array_equal(actual[run_name][key], expected[run_name][key])
    assert not np.ma.is_masked(masked_models)
    np.testing.assert_array_equal(masked_models, models)


@pytest.mark.parametrize(('time_tag', 'error_type'), [
    ('bad', ValueError), ('20260230_120000', ValueError), ('20261125_12345', ValueError), (42, TypeError),
])
def test_invalid_timestamp_uses_shared_validation_before_sampling(tmp_path, monkeypatch, time_tag, error_type):
    from unittest.mock import Mock
    from tdpy.paths import utc_roundtrip_second_timestamp

    assert example.utc_roundtrip_second_timestamp is utc_roundtrip_second_timestamp
    shared = Mock(wraps=utc_roundtrip_second_timestamp)
    sampler = Mock(side_effect=AssertionError('Invalid timestamp reached simulation'))
    monkeypatch.setattr(example, 'utc_roundtrip_second_timestamp', shared)
    monkeypatch.setattr(example, 'simulate_light_curves', sampler)
    monkeypatch.setattr(example, 'VISUAL_PATH', tmp_path)
    with pytest.raises(error_type):
        example.run_example(300, time_tag=time_tag, number_chains=1)
    shared.assert_called_once_with(time_tag)
    sampler.assert_not_called()
    assert not list(tmp_path.iterdir())


def test_timestamped_output_set_is_checked_before_sampling(tmp_path, monkeypatch):
    monkeypatch.setattr(example, "VISUAL_PATH", tmp_path)
    marker = tmp_path / "mismodeling_summary_20261025_120000.json"
    marker.write_text("existing results")
    monkeypatch.setattr(example, "simulate_light_curves", lambda: pytest.fail("must reject before simulation"))
    with pytest.raises(FileExistsError):
        example.run_example(300, time_tag="20261025_120000", number_chains=1)
    assert marker.read_text() == "existing results"
