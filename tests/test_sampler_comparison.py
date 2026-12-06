import runpy
from pathlib import Path

import numpy as np
import pytest


SCRIPT = (Path(__file__).resolve().parents[1] / "examples" / "sampler_comparison_emcee_dynesty"
          / "sampler_comparison_emcee_dynesty.py")


def test_dynesty_planet_probabilities_reuse_numpy_log_normalization(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock
    from tdpy.statistics import normalize_log_weights

    example = runpy.run_path(str(SCRIPT))
    namespace = example['run_dynesty_planets'].__globals__

    class Likelihood:
        def __init__(self, time, velocity, uncertainty, reference, count):
            self.count = 0
            self.number = count

        def __call__(self, values):
            self.count += 1
            return -2.0

        def prior_transform(self, values):
            return values

    class Sampler:
        def __init__(self, likelihood, transform, dimension, **kwargs):
            self.results = SimpleNamespace(
                logz=np.array([-2.0 + dimension / 10]), logzerr=np.array([dimension / 100]),
                samples_equal=lambda: np.arange(20., dtype=float).reshape(2, 10),
            )

        def run_nested(self, **kwargs):
            pass

    monkeypatch.setitem(namespace, 'PlanetLikelihood', Likelihood)
    monkeypatch.setitem(namespace, 'dynesty', SimpleNamespace(NestedSampler=Sampler))
    arguments = (np.array([0., 1.]), np.array([0., 0.]), np.array([1., 1.]), 0., 20)

    def original(values, *, axis=None, use_logaddexp=False):
        normalizer = np.logaddexp.reduce(values) if axis is None else np.logaddexp.reduce(values, axis=axis)[:, None]
        return values - normalizer

    monkeypatch.setitem(namespace, 'normalize_log_weights', original)
    monkeypatch.setitem(namespace, 'time', SimpleNamespace(perf_counter=Mock(side_effect=range(8))))
    expected = example['run_dynesty_planets'](*arguments, seed=7)
    shared = Mock(wraps=normalize_log_weights)
    monkeypatch.setitem(namespace, 'normalize_log_weights', shared)
    monkeypatch.setitem(namespace, 'time', SimpleNamespace(perf_counter=Mock(side_effect=range(8))))
    actual = example['run_dynesty_planets'](*arguments, seed=7)

    np.testing.assert_equal(actual, expected)
    assert shared.call_count == 2
    assert shared.call_args_list[0].kwargs == {'use_logaddexp': True}
    assert shared.call_args_list[1].kwargs == {'axis': 1, 'use_logaddexp': True}


def test_simulated_planets_reuse_shared_catalog_velocity(monkeypatch):
    from unittest.mock import Mock
    from pcat.radial_velocity import retr_rvelplan
    from tdpy.exoplanet import keplerian_radial_velocity

    example = runpy.run_path(str(SCRIPT))
    namespace = example['simulate_planets'].__globals__
    assert namespace['retr_rvelplan'] is retr_rvelplan
    shared = Mock(wraps=retr_rvelplan)
    monkeypatch.setitem(namespace, 'retr_rvelplan', shared)
    rng = np.random.default_rng(11)
    expected_time = np.sort(rng.uniform(0., 800., 60)) + 8000.
    expected_reference = 0.5 * (expected_time[0] + expected_time[-1])
    planets = example['PLANETS']
    expected_velocity = np.sum(keplerian_radial_velocity(
        expected_time[:, None], *planets.T[[0, 1, 2, 3, 4]], expected_reference), 1)
    expected_velocity += 4.0 + rng.normal(0., np.hypot(example['NOISE_PLAN'], example['JITTER_PLAN']),
                                          expected_time.size)
    time, velocity, uncertainty, reference = example['simulate_planets']()
    np.testing.assert_array_equal(time, expected_time)
    np.testing.assert_array_equal(velocity, expected_velocity)
    np.testing.assert_array_equal(uncertainty, np.full(expected_time.size, example['NOISE_PLAN']))
    assert reference == expected_reference
    shared.assert_called_once()
    assert shared.call_args.args[1] is planets


@pytest.mark.parametrize('count', [0, 1, 2])
def test_planet_likelihood_reuses_catalog_velocity_without_changing_results(count, monkeypatch):
    from unittest.mock import Mock
    from pcat.radial_velocity import retr_llik_rvelmarg, retr_rvelplan
    from tdpy.exoplanet import keplerian_radial_velocity

    example = runpy.run_path(str(SCRIPT))
    namespace = example['PlanetLikelihood'].__call__.__globals__
    shared = Mock(wraps=retr_rvelplan)
    monkeypatch.setitem(namespace, 'retr_rvelplan', shared)
    time = np.linspace(20., 80., 41)
    velocity = np.sin(time)
    uncertainty = np.full(time.shape, 1.5)
    planets = np.array([[9.1, 6., .1, 1., .5], [61., 3., 0., 0., 2.]])[:count]
    snapshots = [value.copy() for value in (time, velocity, uncertainty, planets)]
    likelihood = example['PlanetLikelihood'](time, velocity, uncertainty, 25.3, count)
    expected_model = (np.sum(keplerian_radial_velocity(time[:, None], *planets.T, 25.3), 1)
                      if count else np.zeros(time.size))
    expected = retr_llik_rvelmarg(velocity - expected_model, uncertainty, likelihood.matrdesi, likelihood.listjitt)
    assert likelihood(planets.ravel()) == expected
    assert likelihood.count == 1 and shared.call_count == (1 if count else 0)
    for value, snapshot in zip((time, velocity, uncertainty, planets), snapshots):
        np.testing.assert_array_equal(value, snapshot)


def test_sinusoidal_comparison_preserves_seeded_data_and_likelihood(monkeypatch):
    from unittest.mock import Mock
    from tdpy.exoplanet import unwrapped_orbital_angle
    from tdpy.statistics import sum_squared_normalized_residuals

    example = runpy.run_path(str(SCRIPT))
    namespace = example['simulate_data'].__globals__
    assert namespace['unwrapped_orbital_angle'] is unwrapped_orbital_angle
    shared = Mock(wraps=unwrapped_orbital_angle)
    monkeypatch.setitem(namespace, 'unwrapped_orbital_angle', shared)
    assert namespace['sum_squared_normalized_residuals'] is sum_squared_normalized_residuals
    residual_sum = Mock(wraps=sum_squared_normalized_residuals)
    monkeypatch.setitem(namespace, 'sum_squared_normalized_residuals', residual_sum)
    seed = 7
    rng = np.random.default_rng(seed)
    expected_time = np.sort(rng.uniform(0.0, 30.0, 40))  # [day]
    truth = example['TRUTH']
    expected_velocity = (truth[0] * np.sin(2.0 * np.pi * expected_time / truth[1] + truth[2])
                         + rng.normal(0.0, example['NOISE'], expected_time.size))
    time, velocity = example['simulate_data'](seed)
    np.testing.assert_array_equal(time, expected_time)
    np.testing.assert_array_equal(velocity, expected_velocity)
    values = np.array([4.2, 4.5, 0.6])
    model = values[0] * np.sin(2.0 * np.pi * time / values[1] + values[2])
    expected = -0.5 * np.sum(((velocity - model) / example['NOISE']) ** 2)
    likelihood = example['Likelihood'](time, velocity)
    assert likelihood(values) == expected
    assert likelihood.count == 1
    assert shared.call_count == 2
    np.testing.assert_array_equal(residual_sum.call_args.args[0], velocity - model)
    assert residual_sum.call_args.args[1] == example['NOISE']
    residual_sum.assert_called_once()


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('empty', [False, True])
def test_sinusoidal_likelihood_preserves_dtype_and_original_arithmetic(dtype, empty):
    example = runpy.run_path(str(SCRIPT))
    time = np.array([] if empty else [0.1, 0.3, 0.9], dtype=dtype)  # [day]
    velocity = np.array([] if empty else [-2., 0.5, 1.], dtype=dtype)  # [m/s]
    original_time, original_velocity = time.copy(), velocity.copy()
    values = np.array([4.2, 4.5, 0.6], dtype=dtype)
    model = values[0] * np.sin(2.0 * np.pi * time / values[1] + values[2])
    expected = -0.5 * np.sum(((velocity - model) / example['NOISE']) ** 2)
    likelihood = example['Likelihood'](time, velocity)
    actual = likelihood(values)
    np.testing.assert_array_equal(actual, expected)
    assert type(actual) is type(expected) and np.asarray(actual).dtype == np.asarray(expected).dtype
    assert likelihood.count == 1
    np.testing.assert_array_equal(time, original_time)
    np.testing.assert_array_equal(velocity, original_velocity)


def test_sinusoidal_comparison_uses_tdpy():
    import subprocess
    import sys

    code = '''
import runpy, sys
import numpy as np
import tdpy.exoplanet
assert callable(tdpy.exoplanet.unwrapped_orbital_angle)
print(f'Reading from {sys.argv[1]}...')
example = runpy.run_path(sys.argv[1])
time, velocity = example['simulate_data'](7)
likelihood = example['Likelihood'](time, velocity)
assert np.isfinite(likelihood(example['TRUTH']))
values = np.array([-.1, 0., .1], dtype=np.float32)
np.testing.assert_array_equal(example['unwrapped_orbital_angle'](values, 3.), 2.0 * np.pi * values / 3.)
'''
    result = subprocess.run([sys.executable, '-c', code, str(SCRIPT)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize('provided_tag', [None, '20261125_123457'])
@pytest.mark.parametrize('existing', [False, True])
def test_comparison_cli_reuses_default_tag_and_preserves_outputs(tmp_path, monkeypatch, provided_tag, existing):
    import sys
    from unittest.mock import Mock
    from tdpy.paths import utc_second_timestamp, validate_roundtrip_second_timestamp
    from tdpy.verbosity import print

    example = runpy.run_path(str(SCRIPT))
    namespace = example['main'].__globals__
    assert namespace['utc_second_timestamp'] is utc_second_timestamp
    shared = Mock(return_value='20261125_123456')
    monkeypatch.setitem(namespace, 'utc_second_timestamp', shared)
    validator = Mock(wraps=validate_roundtrip_second_timestamp)
    monkeypatch.setitem(namespace, 'validate_roundtrip_second_timestamp', validator)
    monkeypatch.setitem(namespace, 'EXAMPLE_PATH', tmp_path)
    comparison = Mock()
    monkeypatch.setitem(namespace, 'compare_fixed_dimension', comparison)
    monkeypatch.setitem(namespace, 'configure_example_style', Mock())
    arguments = [str(SCRIPT), '--part', 'fixed']
    if provided_tag is not None:
        arguments.extend(['--time-tag', provided_tag])
    monkeypatch.setattr(sys, 'argv', arguments)
    tag = provided_tag or '20261125_123456'
    marker = tmp_path / 'data' / f'sampler_comparison_fixed_{tag}.json'
    if existing:
        marker.parent.mkdir()
        print(f'Writing to {marker}...')
        marker.write_bytes(b'prior output')
        with pytest.raises(FileExistsError):
            example['main']()
        comparison.assert_not_called()
        print(f'Reading from {marker}...')
        assert marker.read_bytes() == b'prior output'
    else:
        example['main']()
        comparison.assert_called_once()
        assert comparison.call_args.args[0].time_tag == tag
        assert namespace['RUN_NAME'] == f'{tmp_path.name}_{tag}'
    shared.assert_called_once_with()
    validator.assert_called_once_with(tag, error_message='time-tag must use YYYYMMDD_HHMMSS')


@pytest.mark.parametrize('tag', ['', 'bad', '20260230_120000', '20261125_12345'])
def test_comparison_cli_preserves_invalid_explicit_tag_errors(monkeypatch, tag):
    import sys
    from datetime import datetime
    from unittest.mock import Mock
    from tdpy.paths import validate_roundtrip_second_timestamp

    example = runpy.run_path(str(SCRIPT))
    shared = Mock(return_value='20261125_123456')
    monkeypatch.setitem(example['main'].__globals__, 'utc_second_timestamp', shared)
    validator = Mock(wraps=validate_roundtrip_second_timestamp)
    monkeypatch.setitem(example['main'].__globals__, 'validate_roundtrip_second_timestamp', validator)
    monkeypatch.setattr(sys, 'argv', [str(SCRIPT), '--time-tag', tag])
    with pytest.raises(ValueError) as original:
        if datetime.strptime(tag, '%Y%m%d_%H%M%S').strftime('%Y%m%d_%H%M%S') != tag:
            raise ValueError('time-tag must use YYYYMMDD_HHMMSS')
    with pytest.raises(ValueError) as actual:
        example['main']()
    assert str(actual.value) == str(original.value)
    validator.assert_called_once_with(tag, error_message='time-tag must use YYYYMMDD_HHMMSS')
    shared.assert_called_once_with()


@pytest.mark.parametrize("variable", [False, True])
def test_sampler_comparison_preserves_existing_pcat_results(tmp_path, variable):
    example = runpy.run_path(str(SCRIPT))
    namespace = example["run_pcat"].__globals__
    namespace["EXAMPLE_PATH"] = tmp_path
    namespace["RUN_NAME"] = "comparison_test"
    name = "comparison_test_variable_planet_count" if variable else "comparison_test"
    from pcat.main import retr_pathrun

    root = Path(retr_pathrun(tmp_path, name))
    cache = root / "data/outp"
    cache.mkdir(parents=True)
    marker = cache / "keep.txt"
    marker.write_text("previous comparison")
    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        if variable:
            example["run_pcat_planets"](np.arange(4.0), np.ones(4), np.ones(4), 100)
        else:
            example["run_pcat"](lambda values: 0.0, 100)
    assert marker.read_text() == "previous comparison"


def test_emcee_comparison_seed_controls_transitions_without_global_rng_changes():
    example = runpy.run_path(str(SCRIPT))
    time_obs, velocity = example["simulate_data"]()
    original_state = np.random.get_state()
    draws = []
    try:
        for ambient_seed in (11, 777):
            np.random.seed(ambient_seed)
            ambient_state = np.random.get_state()
            likelihood = example["Likelihood"](time_obs, velocity)
            samples, _, _ = example["run_emcee"](likelihood, 40, seed=3)
            draws.append(samples)
            for expected, actual in zip(ambient_state, np.random.get_state()):
                np.testing.assert_equal(actual, expected)
    finally:
        np.random.set_state(original_state)
    np.testing.assert_array_equal(draws[0], draws[1])


@pytest.mark.parametrize('weight_values', [[0.5, 0.5], [0.2, 0.7]])
def test_dynesty_comparison_forwards_the_budget(tmp_path, monkeypatch, weight_values):
    from unittest.mock import Mock
    from tdpy.statistics import effective_weight_sample_size

    example = runpy.run_path(str(SCRIPT))
    namespace = example['run_dynesty'].__globals__
    assert namespace['effective_weight_sample_size'] is effective_weight_sample_size
    shared = Mock(wraps=effective_weight_sample_size)
    monkeypatch.setitem(namespace, 'effective_weight_sample_size', shared)
    captured = {}

    class Results:
        samples = np.array([[1.0, 2.0, 3.0], [2.0, 3.0, 4.0]])
        logwt = np.log(weight_values)
        logz = np.array([0.0])
        logzerr = np.array([0.1])

        def samples_equal(self):
            return self.samples

    class Sampler:
        results = Results()

        def __init__(self, *arguments, **options):
            captured.update(options)

        def run_nested(self, **options):
            captured.update(options)

    monkeypatch.setattr(example["dynesty"], "NestedSampler", Sampler)
    result = example["run_dynesty"](lambda values: 0.0, nlive=40, maxcall=200)
    assert captured["nlive"] == 40 and captured["maxcall"] == 200
    weights = np.exp(Results.logwt - Results.logz[-1])
    assert result[0].shape == (2, 3)
    assert result[2] == float(np.sum(weights)**2 / np.sum(weights**2))
    shared.assert_called_once()
    np.testing.assert_array_equal(shared.call_args.args[0], weights)


def test_comparison_metrics_store_actual_arrays_and_preserve_output(tmp_path):
    import json
    from types import SimpleNamespace

    example = runpy.run_path(str(SCRIPT))
    namespace = example["write_comparison_metrics"].__globals__
    namespace["EXAMPLE_PATH"] = tmp_path
    namespace["DISPLAY_TAG"] = "20261025_120000"
    values = {"PCAT": {"samples": np.array([[1.0, 2.0, 3.0]]), "calls": np.int64(7),
                       "ess": np.nan, "ess_per_second": np.nan, "ess_per_call": np.nan}}
    example["write_comparison_metrics"]("fixed", values, SimpleNamespace(part="fixed", maxcall=None))
    path = tmp_path / "data/sampler_comparison_fixed_20261025_120000.json"
    record = json.loads(path.read_text())
    assert record["results"]["PCAT"]["samples"] == [[1.0, 2.0, 3.0]]
    assert record["results"]["PCAT"]["calls"] == 7
    assert all(record["results"]["PCAT"][name] is None for name in ("ess", "ess_per_second", "ess_per_call"))
    before = path.read_bytes()
    with pytest.raises(FileExistsError):
        example["write_comparison_metrics"]("fixed", values, SimpleNamespace(part="fixed", maxcall=None))
    assert path.read_bytes() == before


def test_unresolved_autocorrelation_is_not_reported_as_a_valid_ess(monkeypatch):
    example = runpy.run_path(str(SCRIPT))
    monkeypatch.setattr(example["emcee"].autocorr, "integrated_time", lambda *arguments, **options: np.array([-1.0, 2.0]))
    assert np.isnan(example["effective_sample_size"](np.ones((20, 1, 2))))


def test_short_chain_ess_respects_emcee_autocorrelation_criterion():
    example = runpy.run_path(str(SCRIPT))
    chain = np.arange(100.0)[:, None, None]
    with pytest.raises(example["emcee"].autocorr.AutocorrError):
        example["emcee"].autocorr.integrated_time(chain, quiet=False)
    assert np.isnan(example["effective_sample_size"](chain))


def test_long_chain_ess_matches_the_emcee_estimator():
    example = runpy.run_path(str(SCRIPT))
    chain = np.random.default_rng(42).normal(size=(5000, 4, 3))
    tau = example["emcee"].autocorr.integrated_time(chain, quiet=False)
    expected = float(np.min(chain.shape[0] * chain.shape[1] / tau))
    assert example["effective_sample_size"](chain) == pytest.approx(expected)


def test_planet_period_plot_handles_a_short_run_without_two_planet_draws(tmp_path):
    example = runpy.run_path(str(SCRIPT))
    example["plot_planet_periods"].__globals__["EXAMPLE_PATH"] = tmp_path
    example["plot_planet_periods"].__globals__["DISPLAY_TAG"] = "20261025_120000"
    example["plot_planet_periods"]({"peri": np.empty((0, 2))},
                                  {"peri": np.array([[9.0, 60.0], [9.2, 62.0]])}, "png")
    assert (tmp_path / "visuals/pcat_sampler_comparison_two_planet_periods_20261025_120000.png").is_file()