import numpy as np
import pytest
from scipy.integrate import trapezoid

from pcat.radial_velocity import (
    retr_dictpropelem,
    retr_drawpropelem,
    retr_llik_rvelmarg,
    retr_lpdfpropelem,
    retr_matrdesi,
    retr_pdfngausunit,
)
from tdpy import gdatstrt


def test_rv_proposal_reuses_cumulative_fraction(monkeypatch):
    from unittest.mock import Mock
    import pcat.radial_velocity as radial_velocity
    from tdpy.grids import unit_interval_midpoints
    from tdpy.statistics import cumulative_sum_fraction

    monkeypatch.setattr(radial_velocity, 'retr_perdcirc', Mock(return_value=(
        np.array([0., 2., 3., 1., 4.]), np.array([1., 2., 3., 4., 5.]),
        np.array([0., 1., 2., 3., 4.]),
    )))
    arguments = (np.array([1., 2.]), np.array([3., 4.]), np.array([.5, .5]),
                 np.ones((2, 1)), 1., .3, 10., 2., 100.)
    originals = [value.copy() for value in arguments if isinstance(value, np.ndarray)]
    monkeypatch.setattr(radial_velocity, 'cumulative_sum_fraction', lambda values: np.cumsum(values) / np.sum(values))
    assert radial_velocity.unit_interval_midpoints is unit_interval_midpoints
    monkeypatch.setattr(radial_velocity, 'unit_interval_midpoints', lambda count: (np.arange(count) + 0.5) / count)
    expected = radial_velocity.retr_dictpropelem(*arguments, numbperi=5)
    shared = Mock(wraps=cumulative_sum_fraction)
    grid = Mock(wraps=unit_interval_midpoints)
    monkeypatch.setattr(radial_velocity, 'cumulative_sum_fraction', shared)
    monkeypatch.setattr(radial_velocity, 'unit_interval_midpoints', grid)
    actual = radial_velocity.retr_dictpropelem(*arguments, numbperi=5)
    assert actual.keys() == expected.keys()
    for key in actual:
        if callable(actual[key]):
            assert actual[key] is expected[key]
        else:
            np.testing.assert_equal(actual[key], expected[key])
    shared.assert_called_once()
    grid.assert_called_once_with(5)
    np.testing.assert_equal(shared.call_args.args[0], actual['pdfnperipropelem'])
    for value, original in zip((value for value in arguments if isinstance(value, np.ndarray)), originals):
        np.testing.assert_equal(value, original)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('trend', [False, True])
def test_design_matrix_uses_julian_year_for_trend(dtype, trend, monkeypatch):
    from unittest.mock import Mock
    import pcat.radial_velocity as radial_velocity
    from tdpy.astro import days_per_julian_year

    time = np.array([3., 365.25, 800.], dtype=dtype)  # [day]
    instruments = np.array([0, 1, 0])
    original = time.copy()
    expected = (instruments[:, None] == np.arange(2)[None, :]).astype(float)
    if trend:
        expected = np.column_stack((expected, (time - 4.5) / 365.25))
    assert radial_velocity.days_per_julian_year is days_per_julian_year
    shared = Mock(wraps=days_per_julian_year)
    monkeypatch.setattr(radial_velocity, 'days_per_julian_year', shared)
    actual = retr_matrdesi(time, instruments, trend, 4.5)
    np.testing.assert_array_equal(actual, expected)
    assert actual.dtype == expected.dtype
    np.testing.assert_array_equal(time, original)
    assert shared.call_count == int(trend)


def test_design_matrix_uses_tdpy():
    import subprocess
    import sys

    code = '''
import numpy as np
import tdpy.astro
import tdpy.util
assert callable(tdpy.astro.days_per_julian_year)
from pcat.radial_velocity import retr_matrdesi
time = np.array([2., 365.25, 800.], dtype=np.float32)
instruments = np.array([0, 1, 0])
expected = np.column_stack(((instruments[:, None] == np.arange(2)).astype(float), (time - 4.5) / 365.25))
np.testing.assert_array_equal(retr_matrdesi(time, instruments, True, 4.5), expected)
'''
    result = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('broadcast', [False, True])
def test_inverse_variance_with_jitter_preserves_original_arithmetic(dtype, broadcast):
    from pcat.radial_velocity import inverse_variance_with_jitter

    uncertainty = np.array([0., .1, 1., np.nan, np.inf], dtype=dtype)
    jitter = np.array([0., 2.], dtype=dtype)[:, None] if broadcast else dtype(2.)
    original = uncertainty.copy()
    with np.errstate(divide='ignore', invalid='ignore'):
        expected = 1. / (uncertainty**2 + jitter**2)
        actual = inverse_variance_with_jitter(uncertainty, jitter)
    np.testing.assert_array_equal(actual, expected)
    assert actual.dtype == expected.dtype
    np.testing.assert_array_equal(uncertainty, original)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('count', [0, 1, 3])
def test_planet_catalog_velocity_preserves_original_sum(dtype, count, monkeypatch):
    from unittest.mock import Mock
    import pcat.radial_velocity as radial_velocity
    from tdpy.exoplanet import keplerian_radial_velocity

    time = np.array([3., 5., 8., 13.], dtype=dtype)
    planets = np.array([[3., 2., .1, .2, .3], [7., 1., .3, .4, .5],
                        [11., 4., 0., .6, .7]], dtype=dtype)[:count]
    original_time, original_planets = time.copy(), planets.copy()
    expected = np.sum(keplerian_radial_velocity(time[:, None], planets[:, 0], planets[:, 1],
                                               planets[:, 2], planets[:, 3], planets[:, 4], 4.5), axis=1)
    assert radial_velocity.keplerian_radial_velocity is keplerian_radial_velocity
    shared = Mock(wraps=keplerian_radial_velocity)
    monkeypatch.setattr(radial_velocity, 'keplerian_radial_velocity', shared)
    actual = radial_velocity.retr_rvelplan(time, planets, 4.5)
    np.testing.assert_array_equal(actual, expected)
    assert actual.dtype == expected.dtype
    shared.assert_called_once()
    for index in range(5):
        np.testing.assert_array_equal(shared.call_args.args[index + 1], planets[:, index])
    np.testing.assert_array_equal(time, original_time)
    np.testing.assert_array_equal(planets, original_planets)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_rv_likelihood_and_periodogram_reuse_inverse_variance(dtype, monkeypatch):
    from unittest.mock import Mock
    import pcat.radial_velocity as radial_velocity

    time = np.linspace(20., 80., 41, dtype=dtype)
    velocities = np.sin(time) + .2 * np.cos(2. * time)
    uncertainty = np.full(time.shape, .5, dtype=dtype)
    design = np.ones((time.size, 1), dtype=dtype)
    periods = np.array([3.2, 7.3, 19.1], dtype=dtype)
    jitter = np.array([.1, 2., 4.], dtype=dtype)
    helper = radial_velocity.inverse_variance_with_jitter
    monkeypatch.setattr(radial_velocity, 'inverse_variance_with_jitter',
                        lambda standard_deviation, extra: 1. / (standard_deviation**2 + extra**2))
    expected_likelihood = radial_velocity.retr_llik_rvelmarg(velocities, uncertainty, design, jitter)
    expected_periodogram = radial_velocity.retr_perdcirc(time, velocities, uncertainty, design, periods, 25.3)
    shared = Mock(wraps=helper)
    monkeypatch.setattr(radial_velocity, 'inverse_variance_with_jitter', shared)
    actual_likelihood = radial_velocity.retr_llik_rvelmarg(velocities, uncertainty, design, jitter)
    actual_periodogram = radial_velocity.retr_perdcirc(time, velocities, uncertainty, design, periods, 25.3)
    np.testing.assert_array_equal(actual_likelihood, expected_likelihood)
    for actual, expected in zip(actual_periodogram, expected_periodogram):
        np.testing.assert_array_equal(actual, expected)
        assert actual.dtype == expected.dtype
    assert shared.call_count == 2
    np.testing.assert_array_equal(shared.call_args_list[0].args[0], uncertainty[None, :])
    np.testing.assert_array_equal(shared.call_args_list[0].args[1], jitter[:, None])
    np.testing.assert_array_equal(shared.call_args_list[1].args[0], uncertainty)
    assert shared.call_args_list[1].args[1] == 2.


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('include_trend', [False, True])
def test_circular_periodogram_reuses_ordered_products(dtype, include_trend, monkeypatch):
    from unittest.mock import Mock
    import pcat.radial_velocity as radial_velocity
    from tdpy.statistics import sum_of_products

    time = np.linspace(20., 80., 41, dtype=dtype)
    velocity = np.sin(time) + .2 * np.cos(2. * time)
    uncertainty = np.full(time.shape, .5, dtype=dtype)
    design = np.ones((time.size, 1), dtype=dtype)
    if include_trend:
        design = np.column_stack((design, time - time.mean()))
    periods = np.array([3.2, 7.3, 19.1], dtype=dtype)
    snapshots = [value.copy() for value in (time, velocity, uncertainty, design, periods)]
    weight = 1. / (uncertainty**2 + 2.**2)
    fisher = design.T @ (weight[:, None] * design)
    coefficients = np.linalg.solve(fisher, design.T @ (weight * velocity))
    residual = velocity - design @ coefficients
    projection = design @ np.linalg.solve(fisher, (weight[:, None] * design).T)
    angle = radial_velocity.unwrapped_orbital_angle(time[None, :] - 25.3, periods[:, None])
    cosine, sine = np.cos(angle), np.sin(angle)
    cosine -= cosine @ projection.T
    sine -= sine @ projection.T
    scc = np.sum(weight * cosine * cosine, 1)
    sss = np.sum(weight * sine * sine, 1)
    scs = np.sum(weight * cosine * sine, 1)
    scr = np.sum(weight * cosine * residual, 1)
    ssr = np.sum(weight * sine * residual, 1)
    determinant = scc * sss - scs**2
    cosine_amplitude = (sss * scr - scs * ssr) / determinant
    sine_amplitude = (scc * ssr - scs * scr) / determinant
    expected = (cosine_amplitude * scr + sine_amplitude * ssr,
                np.hypot(cosine_amplitude, sine_amplitude),
                np.arctan2(-sine_amplitude, cosine_amplitude))
    assert radial_velocity.sum_of_products is sum_of_products
    shared = Mock(wraps=sum_of_products)
    monkeypatch.setattr(radial_velocity, 'sum_of_products', shared)
    actual = radial_velocity.retr_perdcirc(time, velocity, uncertainty, design, periods, 25.3)
    for observed, reference in zip(actual, expected):
        np.testing.assert_array_equal(observed, reference)
        assert observed.dtype == reference.dtype
    assert shared.call_count == 5
    for call, first, second in zip(shared.call_args_list,
                                   (weight * cosine, weight * sine, weight * cosine,
                                    weight * cosine, weight * sine),
                                   (cosine, sine, sine, residual, residual)):
        np.testing.assert_array_equal(call.args[0], first)
        np.testing.assert_array_equal(call.args[1], second)
        assert call.kwargs == {'axis': 1}
    for value, snapshot in zip((time, velocity, uncertainty, design, periods), snapshots):
        np.testing.assert_array_equal(value, snapshot)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_circular_periodogram_reuses_unwrapped_angle(dtype, monkeypatch):
    from unittest.mock import Mock
    import pcat.radial_velocity as radial_velocity
    from tdpy.exoplanet import unwrapped_orbital_angle

    time = np.linspace(20., 80., 41, dtype=dtype)  # [day]
    peri = np.array([3.2, 7.3, 19.1], dtype=dtype)  # [day]
    rvel = np.sin(time) + 0.2 * np.cos(2. * time)  # [m / s]
    stdv = np.full(time.shape, 0.5, dtype=dtype)  # [m / s]
    design = np.ones((time.size, 1), dtype=dtype)
    args = (time, rvel, stdv, design, peri, 25.3)
    assert radial_velocity.unwrapped_orbital_angle is unwrapped_orbital_angle
    monkeypatch.setattr(radial_velocity, 'unwrapped_orbital_angle', lambda value, period: 2. * np.pi * value / period)
    expected = radial_velocity.retr_perdcirc(*args)
    shared = Mock(wraps=unwrapped_orbital_angle)
    monkeypatch.setattr(radial_velocity, 'unwrapped_orbital_angle', shared)
    actual = radial_velocity.retr_perdcirc(*args)
    for observed, reference in zip(actual, expected):
        np.testing.assert_array_equal(observed, reference)
        assert observed.dtype == reference.dtype
    np.testing.assert_array_equal(shared.call_args.args[0], time[None, :] - 25.3)
    np.testing.assert_array_equal(shared.call_args.args[1], peri[:, None])
    shared.assert_called_once()


def test_circular_periodogram_uses_tdpy():
    import subprocess
    import sys

    code = '''
import numpy as np
import tdpy.exoplanet
import tdpy.util
assert callable(tdpy.exoplanet.unwrapped_orbital_angle)
from pcat.radial_velocity import unwrapped_orbital_angle
time = np.array([-1., 0., 1.], dtype=np.float32)
expected = 2. * np.pi * time / 1.7
actual = unwrapped_orbital_angle(time, 1.7)
np.testing.assert_array_equal(actual, expected)
assert actual.dtype == expected.dtype
'''
    result = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('scalar', [False, True])
def test_shared_gaussian_profile_preserves_truncated_and_wrapped_densities(dtype, scalar, monkeypatch):
    from unittest.mock import Mock
    from scipy.stats import norm
    import pcat.proposals as proposals
    import pcat.radial_velocity as radial_velocity
    from tdpy.numerics import gaussian_peak_profile
    from tdpy.statistics import standard_gaussian_integral

    assert proposals.gaussian_peak_profile is gaussian_peak_profile
    assert radial_velocity.gaussian_peak_profile is gaussian_peak_profile
    assert proposals.standard_gaussian_integral is radial_velocity.standard_gaussian_integral is standard_gaussian_integral

    unit = np.array([0.0, 0.2, 0.9, 1.0], dtype=dtype)
    if scalar:
        unit = unit[1]
    mean, stdv = dtype(0.3), dtype(0.2)
    original = np.exp(-0.5 * ((unit - mean) / stdv) ** 2)
    mass = norm.cdf((1.0 - mean) / stdv) - norm.cdf(-mean / stdv)
    expected_truncated = original / (np.sqrt(2.0 * np.pi) * stdv * mass)
    expected_wrapped = sum(np.exp(-0.5 * ((unit + shift - mean) / stdv)**2)
                           for shift in (-1., 0., 1.)) / (np.sqrt(2. * np.pi) * stdv)
    shared = Mock(wraps=proposals.gaussian_peak_profile)
    normalization = Mock(wraps=standard_gaussian_integral)
    monkeypatch.setattr(proposals, 'gaussian_peak_profile', shared)
    monkeypatch.setattr(radial_velocity, 'gaussian_peak_profile', shared)
    monkeypatch.setattr(proposals, 'standard_gaussian_integral', normalization)
    monkeypatch.setattr(radial_velocity, 'standard_gaussian_integral', normalization)

    truncated = proposals.truncated_unit_normal_density(unit, mean, stdv)
    wrapped = radial_velocity.retr_pdfngausunit(unit, mean, stdv, True)

    np.testing.assert_array_equal(truncated, expected_truncated)
    np.testing.assert_array_equal(wrapped, expected_wrapped)
    assert type(truncated) is type(expected_truncated)
    assert type(wrapped) is type(expected_wrapped)
    assert shared.call_count == 4
    assert normalization.call_count == 2
    assert all(call.kwargs == {'use_numpy': True} and not call.args for call in normalization.call_args_list)


def test_gaussian_proposals_use_tdpy():
    import subprocess
    import sys

    code = '''
import numpy as np
import tdpy.numerics
assert callable(tdpy.numerics.gaussian_peak_profile)
from pcat.proposals import gaussian_peak_profile
from pcat.radial_velocity import retr_pdfngausunit
unit = np.array([0., .2, .9], dtype=np.float32)
expected = np.exp(-.5 * ((unit - .3) / .2)**2)
np.testing.assert_array_equal(gaussian_peak_profile(unit, .3, .2), expected)
wrapped = sum(np.exp(-.5 * ((unit + shift - .3) / .2)**2) for shift in (-1., 0., 1.)) / (np.sqrt(2. * np.pi) * .2)
np.testing.assert_array_equal(retr_pdfngausunit(unit, .3, .2, True), wrapped)
'''
    result = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize('stdv', [0.0, -0.2, np.inf, np.nan])
def test_shared_gaussian_profile_preserves_nonfinite_and_nonpositive_scales(stdv):
    from pcat.proposals import gaussian_peak_profile

    unit = np.array([0.0, 0.3, 0.9, np.nan], dtype=np.float32)
    with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
        expected = np.exp(-0.5 * ((unit - 0.3) / stdv) ** 2)
        actual = gaussian_peak_profile(unit, 0.3, stdv)
    np.testing.assert_array_equal(actual, expected)
    assert actual.dtype == expected.dtype


@pytest.mark.parametrize('mean', [0.02, 0.5, 0.97])
@pytest.mark.parametrize('stdv', [0.05, 0.4])
def test_shared_unit_normal_preserves_both_normalization_orders(mean, stdv):
    from scipy.stats import norm
    from pcat.proposals import truncated_unit_normal_density

    unit = np.linspace(0.0, 1.0, 21)
    numerator = np.exp(-0.5 * ((unit - mean) / stdv) ** 2)
    scale = np.sqrt(2.0 * np.pi) * stdv
    mass = norm.cdf((1.0 - mean) / stdv) - norm.cdf(-mean / stdv)
    np.testing.assert_array_equal(truncated_unit_normal_density(unit, mean, stdv),
                                  numerator / (scale * mass))
    np.testing.assert_array_equal(truncated_unit_normal_density(unit, mean, stdv, sequential_normalization=True),
                                  numerator / scale / mass)


def test_shared_unit_normal_draw_preserves_random_stream():
    from scipy.stats import truncnorm
    from pcat.proposals import draw_truncated_unit_normal

    state = np.random.get_state()
    try:
        np.random.seed(123)
        expected = truncnorm.rvs(-0.3 / 0.1, (1.0 - 0.3) / 0.1, loc=0.3, scale=0.1)
        expected_next = np.random.random()
        np.random.seed(123)
        actual = draw_truncated_unit_normal(0.3, 0.1)
        assert actual == expected
        assert np.random.random() == expected_next
    finally:
        np.random.set_state(state)


def test_shared_unit_normal_density_uses_cached_normalization(monkeypatch):
    import pcat.proposals as proposals

    unit = np.array([0.2, 0.8])
    means = np.array([0.3, 0.7])
    scales = np.array([0.1, 0.2])
    mass = np.array([0.75, 0.85])
    expected = np.exp(-0.5 * ((unit - means) / scales) ** 2) / (np.sqrt(2.0 * np.pi) * scales * mass)
    monkeypatch.setattr(proposals.norm, 'cdf', lambda *args, **kwargs: pytest.fail('recomputed cached mass'))
    actual = proposals.truncated_unit_normal_density(unit, means, scales, normalization_mass=mass)
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize('gaussian_fraction', [0., 1.])
def test_rv_proposal_reuses_bounded_cdf_with_seeded_draws(gaussian_fraction, monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock
    import pcat.radial_velocity as radial_velocity
    from pcat.proposals import bounded_cdf_index

    cumulative = np.array([0.2, 0.7, 1.0])
    original = cumulative.copy()
    config = SimpleNamespace(cdfnperipropelem=cumulative, numbperipropelem=3,
                             fracgauspropelem=gaussian_fraction,
                             unitrvsapropelem=np.array([.2, .5, .8]), stdvunitrvsapropelem=.1,
                             unitphaspropelem=np.array([.1, .4, .7]), stdvunitphaspropelem=.1)
    state = np.random.get_state()
    try:
        monkeypatch.setattr(radial_velocity, 'bounded_cdf_index',
                            lambda cdf, uniform, maximum, *, as_int: min(np.searchsorted(cdf, uniform), maximum))
        np.random.seed(123)
        expected = np.array([radial_velocity.retr_drawpropelem(config) for _ in range(20)])
        expected_next = np.random.random()
        shared = Mock(wraps=bounded_cdf_index)
        monkeypatch.setattr(radial_velocity, 'bounded_cdf_index', shared)
        np.random.seed(123)
        actual = np.array([radial_velocity.retr_drawpropelem(config) for _ in range(20)])
        np.testing.assert_array_equal(actual, expected)
        assert np.random.random() == expected_next
        assert shared.call_count == 20
        assert all(call.kwargs == {'as_int': False} for call in shared.call_args_list)
        np.testing.assert_array_equal(cumulative, original)
    finally:
        np.random.set_state(state)


def test_template_proposal_preserves_seeded_draw_sequence():
    from scipy.stats import truncnorm
    from pcat.time_series import retr_drawpropelemtmpl
    from types import SimpleNamespace

    config = SimpleNamespace(cdfnposipropelem=np.array([1.0]), numbposipropelem=1,
                             numbparapropelem=2, indxposipropelem=0, indxfluxpropelem=1,
                             fracgauspropelem=1.0, unitfluxpropelem=np.array([0.3]),
                             stdvunitfluxpropelem=0.1)
    state = np.random.get_state()
    try:
        np.random.seed(123)
        np.random.rand()
        expected = np.random.rand(2)
        expected[0] = np.random.rand()
        np.random.rand()
        expected[1] = truncnorm.rvs(-0.3 / 0.1, (1.0 - 0.3) / 0.1, loc=0.3, scale=0.1)
        expected_next = np.random.random()
        np.random.seed(123)
        np.testing.assert_array_equal(retr_drawpropelemtmpl(config), expected)
        assert np.random.random() == expected_next
    finally:
        np.random.set_state(state)


def test_template_proposal_preserves_original_log_density():
    from scipy.stats import norm
    from pcat.time_series import retr_lpdfpropelemtmpl
    from types import SimpleNamespace

    config = SimpleNamespace(indxposipropelem=0, indxfluxpropelem=1, numbposipropelem=2,
                             pdfnposipropelem=np.array([1.0, 2.0]), fracgauspropelem=0.7,
                             unitfluxpropelem=np.array([0.3, 0.7]), stdvunitfluxpropelem=0.1)
    unit = np.array([0.25, 0.4])
    mass = norm.cdf((1.0 - 0.3) / 0.1) - norm.cdf(-0.3 / 0.1)
    gaussian = np.exp(-0.5 * ((unit[1] - 0.3) / 0.1) ** 2) / (np.sqrt(2.0 * np.pi) * 0.1 * mass)
    expected = np.log(1.0 / 1.5) + np.log(0.3 + 0.7 * gaussian)
    assert retr_lpdfpropelemtmpl(config, unit) == pytest.approx(expected, rel=1e-14)


def test_radial_velocity_bin_edges_reuse_upstream_midpoints(monkeypatch):
    from importlib import import_module
    from unittest.mock import Mock
    from tdpy.numerics import midpoint_bin_edges

    radial_velocity = import_module("pcat.radial_velocity")
    shared_edges = Mock(wraps=midpoint_bin_edges)
    monkeypatch.setattr(radial_velocity, "midpoint_bin_edges", shared_edges)
    time = np.array([1.0, 2.0, 6.0])  # [day]
    edges = radial_velocity.retr_binstime(time=time)
    np.testing.assert_array_equal(edges, [0.5, 1.5, 4.0, 8.0])
    shared_edges.assert_called_once()
    np.testing.assert_array_equal(shared_edges.call_args.args[0], time)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('jitter_values', [[0.1], [0.1, 1., 4.]])
def test_marginal_likelihood_reuses_weighted_squares(dtype, jitter_values, monkeypatch):
    from importlib import import_module
    from unittest.mock import Mock
    from tdpy.statistics import sum_log_density, weighted_squared_sum

    radial_velocity = import_module('pcat.radial_velocity')
    residual = np.array([1., -2., 3., -0.5], dtype=dtype)  # [m/s]
    uncertainty = np.array([0.3, 0.5, 0.8, 0.4], dtype=dtype)  # [m/s]
    jitter = np.array(jitter_values, dtype=dtype)  # [m/s]
    design = np.ones((4, 1), dtype=dtype)
    original = [array.copy() for array in (residual, uncertainty, jitter, design)]
    assert radial_velocity.weighted_squared_sum is weighted_squared_sum
    monkeypatch.setattr(radial_velocity, 'weighted_squared_sum',
                        lambda values, weights, *, axis: np.sum(weights * values**2, axis=axis))
    monkeypatch.setattr(radial_velocity, 'sum_log_density',
                        lambda values, *, axis: np.sum(np.log(values), axis=axis))
    expected = radial_velocity.retr_llik_rvelmarg(residual, uncertainty, design, jitter)
    shared = Mock(wraps=weighted_squared_sum)
    shared_log = Mock(wraps=sum_log_density)
    monkeypatch.setattr(radial_velocity, 'weighted_squared_sum', shared)
    monkeypatch.setattr(radial_velocity, 'sum_log_density', shared_log)
    actual = radial_velocity.retr_llik_rvelmarg(residual, uncertainty, design, jitter)
    np.testing.assert_equal(actual, expected)
    assert type(actual) is type(expected)
    shared.assert_called_once()
    np.testing.assert_array_equal(shared.call_args.args[0], residual[None, :])
    np.testing.assert_array_equal(shared.call_args.args[1], 1. / (uncertainty[None, :]**2 + jitter[:, None]**2))
    assert shared.call_args.kwargs == {'axis': 1}
    shared_log.assert_called_once()
    np.testing.assert_array_equal(shared_log.call_args.args[0], shared.call_args.args[1])
    assert shared_log.call_args.kwargs == {'axis': 1}
    for array, expected_array in zip((residual, uncertainty, jitter, design), original):
        np.testing.assert_array_equal(array, expected_array)


def test_marginal_likelihood_matches_numerical_integration_over_the_offset():
    rng = np.random.default_rng(0)
    resi = rng.normal(3., 2., 15)  # [m/s]
    stdv = rng.uniform(1., 3., 15)  # [m/s]
    matrdesi = retr_matrdesi(np.arange(15.), np.zeros(15, int), False, 0.)
    llik = retr_llik_rvelmarg(resi, stdv, matrdesi, np.array([1e-8]))
    offs = np.linspace(-20., 30., 20001)  # [m/s]
    lliknumb = np.sum(-0.5 * (resi[None, :] - offs[:, None])**2 / stdv**2 - 0.5 * np.log(2. * np.pi * stdv**2), 1)
    assert llik == pytest.approx(np.log(trapezoid(np.exp(lliknumb), offs)), abs=1e-6)


def test_jitter_marginalization_averages_likelihoods_not_log_likelihoods():
    from scipy.special import logsumexp

    residual = np.array([1.0, 2.0, -1.0, 3.0])  # [m/s]
    uncertainty = np.array([0.3, 0.5, 0.8, 0.4])  # [m/s]
    jitter = np.array([0.1, 1.0, 4.0])  # [m/s]
    design = np.ones((4, 1))
    per_jitter = np.array([
        retr_llik_rvelmarg(residual, uncertainty, design, np.array([value]))
        for value in jitter
    ])
    expected = logsumexp(per_jitter) - np.log(jitter.size)
    actual = retr_llik_rvelmarg(residual, uncertainty, design, jitter)
    assert actual == pytest.approx(expected, rel=1e-14)
    assert not np.isclose(actual, np.mean(per_jitter))


def test_data_informed_element_proposal_is_a_normalized_density_on_the_unit_cube():
    rng = np.random.default_rng(1)
    time = np.sort(rng.uniform(0., 500., 60))  # [day]
    rvel = 5. * np.cos(2. * np.pi * time / 17.) + rng.normal(0., 1., time.size)  # [m/s]
    stdv = np.ones(time.size)  # [m/s]
    matrdesi = retr_matrdesi(time, np.zeros(time.size, int), False, 250.)
    gdat = gdatstrt()
    for name, valu in retr_dictpropelem(time, rvel, stdv, matrdesi, 250., 0.3, 300., 1.2, 1000., numbperi=4000).items():
        setattr(gdat, name, valu)
    unitgrid = (np.arange(20000) + 0.5) / 20000
    # the period marginal, and the truncated and wrapped conditionals, each integrate to one
    assert np.mean(gdat.pdfnperipropelem) == pytest.approx(1., rel=1e-12)
    for mean in [0.02, 0.5, 0.97]:
        for boolwrap in [False, True]:
            assert np.mean(retr_pdfngausunit(unitgrid, mean, 0.05, boolwrap)) == pytest.approx(1., rel=1e-4)
    # at fixed period, integrating the joint density over semi-amplitude and phase leaves the period density
    unit = np.full((unitgrid.size, 5), 0.3)
    indxperi = int(np.argmax(gdat.pdfnperipropelem))
    unit[:, 1] = (indxperi + 0.5) / gdat.numbperipropelem
    unit[:, 0] = unitgrid
    densrvsa = np.exp([retr_lpdfpropelem(gdat, u) for u in unit])
    frac = gdat.fracgauspropelem
    densrvsacond = 1. - frac + frac * retr_pdfngausunit(unitgrid, gdat.unitrvsapropelem[indxperi], gdat.stdvunitrvsapropelem, False)
    # the joint density factorizes into the period density, the semi-amplitude conditional, and a common phase factor
    factothr = densrvsa / densrvsacond
    assert np.ptp(factothr) == pytest.approx(0., abs=1e-9 * np.amax(factothr))
    assert np.mean(densrvsacond) == pytest.approx(1., rel=1e-4)
    np.random.seed(2)
    draws = np.array([retr_drawpropelem(gdat) for _ in range(2000)])
    assert np.all((draws >= 0.) & (draws <= 1.))
    peri = 1.2 * (1000. / 1.2)**draws[:, 1]  # [day]
    # the injected period dominates the periodogram, so most proposed periods land near it
    assert np.mean(np.abs(np.log(peri / 17.)) < 0.02) > 0.5


@pytest.mark.parametrize('empty', [False, True])
def test_rv_configuration_reuses_adjacent_increase_mask(tmp_path, monkeypatch, empty):
    from importlib import import_module
    from unittest.mock import Mock
    from tdpy.time_series import adjacent_increase_mask

    radial_velocity = import_module('pcat.radial_velocity')
    time = np.array([] if empty else [0., 1e-6, 1.00001e-6, .2, .2, .5])  # [day]
    velocity = np.arange(len(time), dtype=float)  # [m/s]
    uncertainty = np.ones(len(time))  # [m/s]
    instruments = np.zeros(len(time), dtype=int)
    original = [array.copy() for array in (time, velocity, uncertainty, instruments)]
    assert radial_velocity.adjacent_increase_mask is adjacent_increase_mask
    monkeypatch.setattr(radial_velocity, 'adjacent_increase_mask',
                        lambda values, step, *, first_if_empty: np.concatenate(([True], np.diff(values) > step)))
    arguments = (time, velocity, uncertainty, instruments)
    if empty:
        with pytest.raises(IndexError) as expected_error:
            radial_velocity.retr_dictpcatrvel(*arguments, str(tmp_path / 'before'), 'test', boolmakepropelem=False)
    else:
        expected = radial_velocity.retr_dictpcatrvel(*arguments, str(tmp_path / 'before'), 'test', boolmakepropelem=False)
    shared = Mock(wraps=adjacent_increase_mask)
    monkeypatch.setattr(radial_velocity, 'adjacent_increase_mask', shared)

    if empty:
        with pytest.raises(IndexError) as actual_error:
            radial_velocity.retr_dictpcatrvel(*arguments, str(tmp_path / 'after'), 'test', boolmakepropelem=False)
        assert str(actual_error.value) == str(expected_error.value)
    else:
        actual = radial_velocity.retr_dictpcatrvel(*arguments, str(tmp_path / 'after'), 'test', boolmakepropelem=False)
        for key in ('timervel', 'rvelobsv', 'stdvrvelobsv', 'binsenerfull', 'matrdesirvel'):
            np.testing.assert_array_equal(actual[key], expected[key])
        np.testing.assert_array_equal(actual['timervel'], [0., .2, .5])
    shared.assert_called_once()
    assert shared.call_args.args[1] == 1e-6
    assert shared.call_args.kwargs == {'first_if_empty': True}
    for value, reference in zip(arguments, original):
        np.testing.assert_array_equal(value, reference)


def test_rv_configuration_can_skip_data_informed_proposal_setup(tmp_path, monkeypatch):
    from importlib import import_module

    radial_velocity = import_module("pcat.radial_velocity")

    def unexpected_proposal(*args, **kwargs):
        raise AssertionError("prior-only configuration should skip matched-filter setup")

    monkeypatch.setattr(radial_velocity, "retr_dictpropelem", unexpected_proposal)
    time = np.array([1.0, 2.0, 4.0, 7.0])  # [day]
    velocity = np.array([1.0, -2.0, 0.5, 2.0])  # [m/s]
    uncertainty = np.ones(time.size)  # [m/s]

    configuration = radial_velocity.retr_dictpcatrvel(
        time,
        velocity,
        uncertainty,
        np.zeros(time.size, dtype=int),
        str(tmp_path),
        "prior_only",
        maxmnumbplan=3,
        boolmakepropelem=False,
    )

    assert "retr_drawpropelem" not in configuration
    assert "retr_lpdfpropelem" not in configuration


def retr_llik_flat(gdat, strgmodl, cntpmodl):
    return 0.


def retr_drawpropelem_countconditioned(gdat, context):
    unit = np.random.rand(5)
    unit[0] = np.random.beta(context.element_counts[0] + 1, 1)
    return unit


def retr_lpdfpropelem_countconditioned(gdat, unit, context):
    count = context.element_counts[0]
    return np.log(count + 1) + count * np.log(unit[0])


def test_number_of_planets_follows_its_uniform_prior_when_the_likelihood_is_flat(tmp_path):
    from pcat import sampling
    from pcat.main import readfile
    from pcat.radial_velocity import retr_dictpcatrvel

    rng = np.random.default_rng(4)
    time = np.sort(rng.uniform(0., 300., 30))  # [day]
    rvel = rng.normal(0., 2., time.size)  # [m/s]
    dictpcat = retr_dictpcatrvel(time, rvel, np.full(time.size, 2.), np.zeros(time.size, int), str(tmp_path), 'flat',
                                 maxmnumbplan=3, retr_llik=retr_llik_flat, factpriodoff=0., probjump=0.2,
                                 numbswep=30000, numbsamp=3000, boolmakeplot=False, boolmakeplotinit=False,
                                 boolcheckconv=False, typeverb=0, inittype='rand', typeseed=1)
    dictpcat.pop('retr_drawpropelem')
    dictpcat.pop('retr_lpdfpropelem')
    dictpcat['retr_drawpropelem_state'] = retr_drawpropelem_countconditioned
    dictpcat['retr_lpdfpropelem_state'] = retr_lpdfpropelem_countconditioned
    sampling.sample(**dictpcat)
    posterior = readfile(str(tmp_path / 'pcat_runs' / 'flat' / 'data' / 'outp' / 'flat' / 'gdatfinlpost'))
    frac = np.bincount(np.asarray(posterior.listpostnumbelem).astype(int).ravel(), minlength=4) / 3000.
    assert frac == pytest.approx(np.full(4, 0.25), abs=0.06)
