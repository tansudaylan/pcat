import numpy as np
import pytest
from types import SimpleNamespace

from pcat.main import retr_spec as pcat_retr_spec
from pcat.spectral import (
    apply_gaussian_resolving_power,
    apply_line_spread_function,
    evaluate_line_profile,
    gaussian_lsf_kernel,
    spectral_profile_parameters,
)
from tdpy.spectral import (
    evaluate_continuum_spectrum,
    evaluate_line_profile as evaluate_line_profile_shared,
)
from pcat.time_series import (
    evaluate_flare_profile,
    evaluate_rotating_spot_profile,
    flare_profile_parameters,
    rotating_spot_parameters,
)
from pcat.demo import write_time_series_fits


def test_pcat_reexports_shared_tdpy_line_profile():
    assert evaluate_line_profile is evaluate_line_profile_shared


@pytest.mark.parametrize('residual', [[1., 2., 3., 4.], [0., 0., 0., 0.]])
def test_template_proposal_reuses_cumulative_fraction(residual, monkeypatch):
    from unittest.mock import Mock
    import pcat.time_series as time_series
    from tdpy.statistics import cumulative_sum_fraction

    residual = np.asarray(residual)
    variance = np.array([1., 2., 3., 4.])
    templates = np.array([[1., 0., 0., 0.], [0., 1., 1., 0.], [0., 0., 0., 1.]])
    originals = [value.copy() for value in (residual, variance, templates)]
    arguments = (residual, variance, templates, .1, 10., 0, 1, 3)
    monkeypatch.setattr(time_series, 'cumulative_sum_fraction', lambda values: np.cumsum(values) / np.sum(values))
    expected = time_series.retr_dictpropelemtmpl(*arguments)
    shared = Mock(wraps=cumulative_sum_fraction)
    monkeypatch.setattr(time_series, 'cumulative_sum_fraction', shared)
    actual = time_series.retr_dictpropelemtmpl(*arguments)
    assert actual.keys() == expected.keys()
    for key in actual:
        if callable(actual[key]):
            assert actual[key] is expected[key]
        else:
            np.testing.assert_equal(actual[key], expected[key])
    shared.assert_called_once()
    np.testing.assert_equal(shared.call_args.args[0], actual['pdfnposipropelem'])
    for value, original in zip((residual, variance, templates), originals):
        np.testing.assert_equal(value, original)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('variance_floor', [1.0, 0.25])
@pytest.mark.parametrize('baseline_array', [False, True])
def test_count_template_proposal_preserves_original_inputs(dtype, variance_floor, baseline_array, monkeypatch):
    from unittest.mock import Mock
    import pcat.time_series as time_series

    assert 'template_birth_proposal_from_counts' in time_series.__all__
    counts = np.array([0., .5, 2., 4.], dtype=dtype)
    baseline = np.array([1., 1., 1., 1.], dtype=dtype) if baseline_array else dtype(1.)
    templates = np.array([[1., 0., 0., 0.], [0., 1., 1., 0.], [0., 0., 0., 1.]], dtype=dtype)
    originals = [counts.copy(), baseline.copy(), templates.copy()]
    options = dict(index_position=1, index_flux=0, number_parameters=3,
                   fraction_uniform=.2, fraction_gaussian=.3, stdv_log_flux=.4, exponent=1.5)
    original_function = time_series.retr_dictpropelemtmpl
    expected = original_function(counts - baseline, np.maximum(counts, variance_floor), templates, .1, 10., **options)
    shared = Mock(wraps=original_function)
    monkeypatch.setattr(time_series, 'retr_dictpropelemtmpl', shared)
    actual = time_series.template_birth_proposal_from_counts(
        counts, baseline, templates, .1, 10., variance_floor=variance_floor, **options)
    assert actual.keys() == expected.keys()
    for key in actual:
        if callable(actual[key]):
            assert actual[key] is expected[key]
        else:
            np.testing.assert_equal(actual[key], expected[key])
    shared.assert_called_once()
    np.testing.assert_array_equal(shared.call_args.args[0], counts - baseline)
    np.testing.assert_array_equal(shared.call_args.args[1], np.maximum(counts, variance_floor))
    assert shared.call_args.kwargs == options
    for value, original in zip((counts, baseline, templates), originals):
        np.testing.assert_equal(value, original)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('values', [[1., 1.5, 2.5, 4.], [0., 0., 0.], [1., np.nan, 3.]])
def test_main_spacing_assignments_preserve_original_arithmetic(dtype, values):
    import ast
    from pathlib import Path
    from unittest.mock import Mock
    import pcat.main as main
    from tdpy.statistics import median_spacing

    source = Path(main.__file__)
    print(f'Reading from {source}...')
    tree = ast.parse(source.read_text())
    assignments = {
        ast.unparse(node.targets[0]): node for node in ast.walk(tree)
        if isinstance(node, ast.Assign) and len(node.targets) == 1
        and 'median_spacing(' in ast.unparse(node.value)
    }
    assert set(assignments) == {'widthenerbin', 'gdat.anglassc'}
    samples = np.array(values, dtype=dtype)
    original = samples.copy()
    state = SimpleNamespace(blimpara=SimpleNamespace(enerfull=samples), bctrpara=SimpleNamespace(ener=samples))
    shared = Mock(wraps=median_spacing)
    namespace = {'gdat': state, 'np': np, 'median_spacing': shared}
    with np.errstate(divide='ignore', invalid='ignore'):
        expected_width = np.median(np.diff(samples))
        expected_angle = 2. * np.median(np.diff(samples)) / np.median(samples)
        for assignment in assignments.values():
            exec(compile(ast.Module(body=[assignment], type_ignores=[]), str(source), 'exec'), namespace)
    for actual, expected in ((namespace['widthenerbin'], expected_width), (state.anglassc, expected_angle)):
        np.testing.assert_equal(actual, expected)
        assert type(actual) is type(expected)
    assert shared.call_count == 2
    for call in shared.call_args_list:
        assert call.args[0] is samples
    np.testing.assert_equal(samples, original)
    assert main.median_spacing is median_spacing


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_resolving_power_reuses_median_spacing(dtype, monkeypatch):
    from unittest.mock import Mock
    import pcat.spectral as spectral
    from tdpy.statistics import median_spacing

    axis = np.linspace(1., 2., 101, dtype=dtype)
    spectrum = np.column_stack((np.exp(-((axis - dtype(1.5)) / dtype(.05))**2),))
    original_axis, original_spectrum = axis.copy(), spectrum.copy()
    monkeypatch.setattr(spectral, 'median_spacing',
                        lambda values, *, return_differences: (np.diff(values), np.median(np.diff(values))))
    expected = spectral.apply_gaussian_resolving_power(axis, spectrum, [1.5], 500.)
    shared = Mock(wraps=median_spacing)
    monkeypatch.setattr(spectral, 'median_spacing', shared)
    actual = spectral.apply_gaussian_resolving_power(axis, spectrum, [1.5], 500.)
    np.testing.assert_array_equal(actual, expected)
    assert actual.dtype == expected.dtype
    shared.assert_called_once()
    assert shared.call_args.kwargs == {'return_differences': True}
    np.testing.assert_array_equal(shared.call_args.args[0], axis)
    np.testing.assert_array_equal(axis, original_axis)
    np.testing.assert_array_equal(spectrum, original_spectrum)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('axis_values', [
    [1., 1.5, 2.], [1., 1.5, 2.1], [2., 1.5, 1.], [1., 1., 1.], [1., np.nan, 2.],
])
def test_resolving_power_reuses_one_difference_array(dtype, axis_values, monkeypatch):
    from unittest.mock import Mock
    import pcat.spectral as spectral
    from tdpy.statistics import median_spacing

    axis = np.array(axis_values, dtype=dtype)
    spectrum = np.ones((axis.size, 1), dtype=dtype)
    original_axis, original_spectrum = axis.copy(), spectrum.copy()
    monkeypatch.setattr(spectral, 'median_spacing',
                        lambda values, *, return_differences: (np.diff(values), np.median(np.diff(values))))
    try:
        expected = spectral.apply_gaussian_resolving_power(axis, spectrum, [1.5], 500.)
        expected_error = None
    except ValueError as error:
        expected, expected_error = None, str(error)
    monkeypatch.setattr(spectral, 'median_spacing', median_spacing)
    difference = Mock(wraps=np.diff)
    monkeypatch.setattr(spectral.np, 'diff', difference)
    if expected_error is None:
        actual = spectral.apply_gaussian_resolving_power(axis, spectrum, [1.5], 500.)
    else:
        with pytest.raises(ValueError) as caught:
            spectral.apply_gaussian_resolving_power(axis, spectrum, [1.5], 500.)
        assert str(caught.value) == expected_error
    assert difference.call_count == 1
    if expected_error is None:
        np.testing.assert_array_equal(actual, expected)
        assert actual.dtype == expected.dtype
    np.testing.assert_equal(axis, original_axis)
    np.testing.assert_equal(spectrum, original_spectrum)


@pytest.mark.parametrize(
    ("profile", "parameters"),
    (
        ("powr", {}),
        ("curv", {"curv": np.array([0.1, 0.2])}),
        ("expc", {"expc": np.array([0.8, 1.2])}),
    ),
)
def test_pcat_continuum_models_use_tdpy_spectrum_kernel(profile, parameters):
    energy = np.linspace(0.1, 1.0, 21)
    flux = np.array([2.0, 3.0])
    spectral_index = np.array([1.0, 2.0])
    state = SimpleNamespace(
        numbener=energy.size,
        bctrpara=SimpleNamespace(ener=energy, enerplot=energy),
        enerpivt=0.5,
        factlogtenerpivt=np.log(energy / 0.5),
    )
    actual = pcat_retr_spec(
        state, flux, spectype=profile, sind=spectral_index, **parameters
    )
    expected = evaluate_continuum_spectrum(
        energy,
        flux,
        profile,
        0.5,
        spectral_index,
        curvature=parameters.get("curv"),
        cutoff_energy=parameters.get("expc"),
        log_energy_ratio=state.factlogtenerpivt,
    )

    np.testing.assert_allclose(actual, expected, rtol=1e-14, atol=0.0)


@pytest.mark.parametrize(
    ("profile", "parameters", "tolerance"),
    [
        ("gaus", {"gaussian_width": [1.0]}, 1e-6),
        ("lore", {"lorentz_width": [1.0]}, 2e-2),
        ("voig", {"gaussian_width": [1.0], "lorentz_width": [0.5]}, 2e-2),
        ("pvoi", {"gaussian_width": [1.0], "lorentz_width": [1.0], "mixing_fraction": [0.3]}, 2e-2),
        ("sinc", {"gaussian_width": [1.0]}, 3e-3),
        ("skew", {"gaussian_width": [1.0], "skewness": [4.0]}, 1e-6),
        ("toph", {"gaussian_width": [1.0]}, 2e-3),
    ],
)
def test_line_profiles_preserve_integrated_flux(profile, parameters, tolerance):
    axis = np.linspace(-50.0, 50.0, 100_001)
    values = evaluate_line_profile(axis, profile, [2.0], [0.0], **parameters)[:, 0]
    assert np.trapezoid(values, axis) == pytest.approx(2.0, rel=tolerance)


def test_skew_gaussian_is_asymmetric():
    axis = np.linspace(-8.0, 8.0, 10_001)
    values = evaluate_line_profile(axis, "skew", [1.0], [0.0], gaussian_width=[1.0], skewness=[5.0])[:, 0]
    assert np.trapezoid(values[axis > 0.0], axis[axis > 0.0]) > 10.0 * np.trapezoid(values[axis < 0.0], axis[axis < 0.0])


@pytest.mark.parametrize('sigma', [0.2, 1.0, 3.25])
def test_lsf_uses_shared_gaussian_profile(sigma, monkeypatch):
    from unittest.mock import Mock
    import pcat.spectral as spectral
    from tdpy.numerics import gaussian_peak_profile

    radius = max(1, int(np.ceil(4.0 * sigma)))
    offsets = np.arange(-radius, radius + 1, dtype=float)
    expected = np.exp(-0.5 * (offsets / sigma)**2)
    expected /= np.sum(expected)
    assert spectral.gaussian_peak_profile is gaussian_peak_profile
    shared = Mock(wraps=gaussian_peak_profile)
    monkeypatch.setattr(spectral, 'gaussian_peak_profile', shared)
    np.testing.assert_array_equal(gaussian_lsf_kernel(sigma), expected)
    shared.assert_called_once()
    np.testing.assert_array_equal(shared.call_args.args[0], offsets)
    assert shared.call_args.args[1:] == (0.0, sigma)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('dimensions', [1, 2])
def test_lsf_normalization_reuses_shared_sum(dtype, dimensions, monkeypatch):
    from unittest.mock import Mock
    import pcat.spectral as spectral
    from tdpy.statistics import normalize_by_sum

    spectrum = np.array([1., 2., 4., 3., 1.], dtype=dtype)
    if dimensions == 2:
        spectrum = np.column_stack((spectrum, spectrum * 2))
    kernel = np.array([1., 4., 1.], dtype=dtype)
    originals = spectrum.copy(), kernel.copy()
    monkeypatch.setattr(spectral, 'normalize_by_sum', lambda values: values / np.sum(values))
    expected_kernel = spectral.gaussian_lsf_kernel(1.2)
    expected_spectrum = spectral.apply_line_spread_function(spectrum, kernel)
    shared = Mock(wraps=normalize_by_sum)
    monkeypatch.setattr(spectral, 'normalize_by_sum', shared)
    actual_kernel = spectral.gaussian_lsf_kernel(1.2)
    actual_spectrum = spectral.apply_line_spread_function(spectrum, kernel)

    np.testing.assert_array_equal(actual_kernel, expected_kernel)
    np.testing.assert_array_equal(actual_spectrum, expected_spectrum)
    assert actual_kernel.dtype == expected_kernel.dtype
    assert actual_spectrum.dtype == expected_spectrum.dtype
    assert shared.call_count == 2
    np.testing.assert_array_equal(shared.call_args_list[1].args[0], kernel.astype(float))
    np.testing.assert_array_equal(spectrum, originals[0])
    np.testing.assert_array_equal(kernel, originals[1])
    shared.reset_mock()
    for invalid in ([], [0.], [-1., 2., 1.], [1., np.nan, 1.]):
        with pytest.raises(ValueError):
            spectral.apply_line_spread_function(spectrum, invalid)
    shared.assert_not_called()


@pytest.mark.parametrize('profile', ['flare', 'spot'])
def test_gaussian_transients_use_shared_profile_exactly(profile, monkeypatch):
    from unittest.mock import Mock
    import pcat.time_series as time_series
    from tdpy.numerics import gaussian_peak_profile, gaussian_sigma_from_fwhm

    time = np.array([-3.1, -0.5, 0., 0.3, 5.2])  # [day]
    peaks = np.array([-.2, .4])  # [day]
    widths = np.array([.3, .8])  # [day]
    amplitudes = np.array([3., 5.])
    sigma = gaussian_sigma_from_fwhm(widths)
    offsets = time[:, None] - peaks
    if profile == 'spot':
        offsets = np.remainder(offsets + 2.5, 5.) - 2.5
    expected = amplitudes * np.exp(-0.5 * (offsets / sigma)**2)
    if profile == 'spot':
        expected = -expected
    assert time_series.gaussian_peak_profile is gaussian_peak_profile
    shared = Mock(wraps=gaussian_peak_profile)
    monkeypatch.setattr(time_series, 'gaussian_peak_profile', shared)
    if profile == 'flare':
        actual = evaluate_flare_profile(time, 'flargauss', amplitudes, peaks, fwhm=widths)
    else:
        actual = evaluate_rotating_spot_profile(time, amplitudes, peaks, widths, period_days=5.)
    np.testing.assert_array_equal(actual, expected)
    shared.assert_called_once()
    np.testing.assert_array_equal(shared.call_args.args[0], offsets)
    assert shared.call_args.args[1] == 0.0
    np.testing.assert_array_equal(shared.call_args.args[2], sigma if profile == 'flare' else sigma[None, :])


@pytest.mark.parametrize('period_days', [5.0, np.array([4.0, 5.0])])
@pytest.mark.parametrize('reference_time', [0.0, 1000.0])
def test_spot_profile_reuses_centered_phase_without_changing_values(period_days, reference_time, monkeypatch):
    from unittest.mock import Mock
    import pcat.time_series as time_series
    from tdpy.exoplanet import centered_time_phase
    from tdpy.numerics import gaussian_sigma_from_fwhm

    assert time_series.centered_time_phase is centered_time_phase
    shared = Mock(wraps=centered_time_phase)
    monkeypatch.setattr(time_series, 'centered_time_phase', shared)
    time = np.array([-2.0, 0.0, 0.3, 1.2, 2.5, 5.0, 1000000.0])  # [day]
    depths = np.array([3.0, 5.0])
    epochs = np.array([0.3, 1.2])  # [day]
    widths = np.array([0.3, 0.8])  # [day]
    original = [array.copy() for array in (time, depths, epochs, widths)]
    offset = np.remainder(time[:, None] - reference_time - epochs[None, :] + 0.5 * period_days,
                          period_days) - 0.5 * period_days
    sigma = gaussian_sigma_from_fwhm(widths)
    expected = -depths[None, :] * np.exp(-0.5 * (offset / sigma[None, :])**2)

    actual = time_series.evaluate_rotating_spot_profile(time, depths, epochs, widths, period_days, reference_time)

    np.testing.assert_array_equal(actual, expected)
    shared.assert_called_once()
    np.testing.assert_array_equal(shared.call_args.args[0], time[:, None] - reference_time)
    np.testing.assert_array_equal(shared.call_args.args[1], period_days)
    np.testing.assert_array_equal(shared.call_args.args[2], epochs[None, :])
    assert shared.call_args.kwargs == {}
    for array, initial in zip((time, depths, epochs, widths), original):
        np.testing.assert_array_equal(array, initial)


def test_shared_profiles_use_tdpy():
    import subprocess
    import sys

    code = '''
import numpy as np
import tdpy.numerics
import tdpy.util
assert callable(tdpy.numerics.gaussian_peak_profile)
from pcat.spectral import gaussian_lsf_kernel
from pcat.time_series import evaluate_flare_profile, evaluate_rotating_spot_profile
offset = np.arange(-4, 5, dtype=float)
kernel = np.exp(-0.5 * (offset / 1.)**2)
np.testing.assert_array_equal(gaussian_lsf_kernel(1.), kernel / np.sum(kernel))
time = np.array([-.2, 0., .2])
sigma = .4 / (2. * np.sqrt(2. * np.log(2.)))
expected = np.exp(-0.5 * (time / sigma)**2)
np.testing.assert_array_equal(evaluate_flare_profile(time, 'flargauss', [1.], [0.], fwhm=[.4])[:, 0], expected)
phase = np.remainder(time + 2.5, 5.) - 2.5
np.testing.assert_array_equal(evaluate_rotating_spot_profile(time, [1.], [0.], [.4], 5.)[:, 0],
                              -np.exp(-0.5 * (phase / sigma)**2))
'''
    result = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_fixed_and_resolving_power_lsf_preserve_sampled_flux():
    axis = np.linspace(1.0, 2.0, 2001)
    spectrum = evaluate_line_profile(axis, "gaus", [2.0], [1.5], gaussian_width=[0.01])
    fixed = apply_line_spread_function(spectrum, gaussian_lsf_kernel(3.0))
    resolving = apply_gaussian_resolving_power(axis, spectrum, [1.5], 500.0)
    sigma = 1.5 / (2.0 * np.sqrt(2.0 * np.log(2.0)) * 500.0 * np.median(np.diff(axis)))
    expected = apply_line_spread_function(spectrum, gaussian_lsf_kernel(sigma))
    np.testing.assert_allclose(resolving, expected, rtol=1e-13, atol=1e-15)
    assert np.sum(fixed) == pytest.approx(np.sum(spectrum))
    assert np.sum(resolving) == pytest.approx(np.sum(spectrum))
    assert np.max(resolving) < np.max(spectrum)


def test_tabulated_lsf_longer_than_spectrum_keeps_shape_and_flux():
    spectrum = np.array([0.0, 1.0, 0.0])
    convolved = apply_line_spread_function(spectrum, np.ones(9))
    assert convolved.shape == spectrum.shape
    assert np.sum(convolved) == pytest.approx(1.0)


@pytest.mark.parametrize(
    ("profile", "parameters"),
    [
        ("flargauss", {"fwhm": [0.4]}),
        ("flarexpd", {"decay_time": [0.8]}),
        ("flarfred", {"rise_time": [0.2], "decay_time": [0.8]}),
        ("flardav", {"fwhm": [0.4]}),
    ],
)
def test_flare_profiles_are_nonnegative_and_peak_normalized(profile, parameters):
    time = np.linspace(-2.0, 4.0, 6001)
    values = evaluate_flare_profile(time, profile, [3.0], [0.0], **parameters)[:, 0]
    assert np.all(values >= 0.0)
    assert values[np.argmin(np.abs(time))] == pytest.approx(3.0, rel=0.02)


@pytest.mark.parametrize("profile", ["flare", "spot"])
def test_gaussian_transients_preserve_original_widths(profile):
    time = np.array([-0.4, -0.2, 0.0, 0.2, 0.4])  # [day]
    widths = np.array([0.4, 0.8])  # [day]
    amplitudes = np.array([3.0, 5.0])  # [count]
    sigma = widths / (2.0 * np.sqrt(2.0 * np.log(2.0)))  # [day]
    expected = amplitudes * np.exp(-0.5 * (time[:, None] / sigma)**2)
    if profile == "flare":
        actual = evaluate_flare_profile(time, "flargauss", amplitudes, [0.0, 0.0], fwhm=widths)
    else:
        actual = evaluate_rotating_spot_profile(time, amplitudes, [0.0, 0.0], widths, period_days=5.0)
        expected = -expected
    np.testing.assert_allclose(actual, expected, rtol=1e-13)


def test_fred_has_independent_rise_and_decay_times():
    values = evaluate_flare_profile(
        [-1.0, 0.0, 1.0], "flarfred", [1.0], [0.0], rise_time=[0.2], decay_time=[2.0]
    )[:, 0]
    assert values[0] < values[2] < values[1]


def test_rotating_spot_profile_repeats_and_only_dims_the_star():
    time_days = np.array([1.25, 4.45, 7.65, 2.85])  # [day]
    values = evaluate_rotating_spot_profile(
        time_days,
        [120.0],
        [0.25],
        [0.16],
        period_days=3.2,  # [day]
        reference_time_days=1.0,  # [day]
    )[:, 0]

    np.testing.assert_allclose(values[:3], -120.0)
    assert values[3] > -1e-8
    assert np.all(values <= 0.0)
    assert rotating_spot_parameters("spotrot") == ("flux", "elin", "fwhm")


def test_rotating_spot_profile_rejects_width_longer_than_period():
    with pytest.raises(ValueError, match="shorter than the rotation period"):
        evaluate_rotating_spot_profile(
            [0.0], [10.0], [0.0], [2.0], period_days=1.0  # [day]
        )


def test_rotating_spot_profile_supports_zero_spot_state():
    values = evaluate_rotating_spot_profile(
        [0.0, 1.0], [], [], [], period_days=2.0  # [day]
    )

    assert values.shape == (2, 0)


def test_rotating_spot_profile_supports_individual_periods():
    time_days = np.linspace(0.0, 12.0, 241)
    periods = [2.0, 2.5]
    actual = evaluate_rotating_spot_profile(time_days, [4.0, 6.0], [0.2, 0.4], [0.1, 0.2], periods)
    expected = np.column_stack([
        evaluate_rotating_spot_profile(time_days, [depth], [epoch], [width], period)[:, 0]
        for depth, epoch, width, period in zip([4.0, 6.0], [0.2, 0.4], [0.1, 0.2], periods)
    ])
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize('periods', [[2.0], [2.0, 3.0, 4.0], [2.0, 0.0], [[2.0, 3.0]]])
def test_rotating_spot_profile_rejects_invalid_individual_periods(periods):
    with pytest.raises(ValueError):
        evaluate_rotating_spot_profile([0.0, 1.0], [4.0, 6.0], [0.2, 0.4], [0.1, 0.2], periods)


def test_native_parameter_sets_are_profile_specific():
    assert spectral_profile_parameters("pvoi") == ("flux", "elin", "sigm", "gamm", "frac")
    assert spectral_profile_parameters("skew") == ("flux", "elin", "sigm", "skew")
    assert flare_profile_parameters("flarfred") == ("flux", "elin", "scalrise", "scalfall")


@pytest.mark.parametrize("baseline_counts", [5.0, [5.0, 7.0], np.array([[[5.0]], [[7.0]]])])
def test_time_series_fits_use_each_bin_width_and_return_baseline(tmp_path, baseline_counts):
    from astropy.io import fits

    edges = np.array([1.0, 1.1, 1.4])
    counts = np.array([12.0, 24.0])
    baseline = write_time_series_fits(tmp_path, edges, counts, baseline_counts)

    np.testing.assert_array_equal(fits.getdata(tmp_path / "sbrt.fits").ravel(), counts)
    np.testing.assert_allclose(fits.getdata(tmp_path / "expo.fits").ravel(), [10.0, 1.0 / 0.3])
    expected = [5.0, 5.0] if np.ndim(baseline_counts) == 0 else np.asarray(baseline_counts).ravel()
    np.testing.assert_array_equal(baseline[:, 0, 0], expected)
    assert baseline.shape == (2, 1, 1)
    if isinstance(baseline_counts, np.ndarray):
        assert not np.shares_memory(baseline, baseline_counts)


def test_time_series_fits_delegate_overwrite_and_narration(tmp_path, monkeypatch, capsys):
    from astropy.io import fits
    from unittest.mock import Mock
    import tdpy.serialization

    monkeypatch.setenv('TDPY_VERBOSITY', '1')
    writer = Mock(wraps=tdpy.serialization.write_fits)
    monkeypatch.setattr(tdpy.serialization, 'write_fits', writer)
    directory = tmp_path / 'nested'
    edges = np.array([1.0, 1.1, 1.4])
    for counts in (np.array([12.0, 24.0]), np.array([30.0, 40.0])):
        baseline = write_time_series_fits(directory, edges, counts, 5.0)

        assert capsys.readouterr().out == ''.join(
            f'Writing to {directory / name}...\n' for name in ('sbrt.fits', 'expo.fits')
        )
        print(f'Reading from {directory / "sbrt.fits"}...')
        brightness = fits.getdata(directory / 'sbrt.fits')
        print(f'Reading from {directory / "expo.fits"}...')
        exposure = fits.getdata(directory / 'expo.fits')
        assert brightness.shape == (2, 1, 1, 1)
        assert exposure.shape == (2, 1, 1)
        np.testing.assert_array_equal(brightness[:, 0, 0, 0], counts)
        np.testing.assert_allclose(exposure[:, 0, 0], 1.0 / np.diff(edges))
        np.testing.assert_array_equal(baseline[:, 0, 0], [5.0, 5.0])
        capsys.readouterr()

    assert writer.call_count == 4
    assert all(call.kwargs == {'overwrite': True} for call in writer.call_args_list)


@pytest.mark.parametrize('edges', [[1., 1.2, 1.4], [1., 1.2, 1.2], [1., 1.4, 1.2], [1., np.nan, 1.4]])
def test_time_series_fits_reuse_nonpositive_step_check(tmp_path, edges, monkeypatch):
    from unittest.mock import Mock
    import pcat.demo as demo
    from tdpy.statistics import has_nonpositive_adjacent_difference

    values = np.asarray(edges)
    original = values.copy()
    assert demo.has_nonpositive_adjacent_difference is has_nonpositive_adjacent_difference
    monkeypatch.setattr(demo, 'has_nonpositive_adjacent_difference',
                        lambda samples: np.any(np.diff(samples) <= 0.0))
    try:
        expected = demo.write_time_series_fits(tmp_path / 'old', values, [3., 4.], 2.)
        expected_error = None
    except ValueError as error:
        expected_error = str(error)
    shared = Mock(wraps=has_nonpositive_adjacent_difference)
    monkeypatch.setattr(demo, 'has_nonpositive_adjacent_difference', shared)
    if expected_error is None:
        actual = demo.write_time_series_fits(tmp_path / 'new', values, [3., 4.], 2.)
        np.testing.assert_array_equal(actual, expected)
        for name in ('sbrt.fits', 'expo.fits'):
            old_path, new_path = tmp_path / 'old' / name, tmp_path / 'new' / name
            print(f'Reading from {old_path}...')
            original_bytes = old_path.read_bytes()
            print(f'Reading from {new_path}...')
            assert new_path.read_bytes() == original_bytes
    else:
        with pytest.raises(ValueError) as actual_error:
            demo.write_time_series_fits(tmp_path / 'new', values, [3., 4.], 2.)
        assert str(actual_error.value) == expected_error
        assert not (tmp_path / 'new').exists()
    assert shared.call_count == (0 if np.isnan(values).any() else 1)
    np.testing.assert_equal(values, original)


def test_time_series_fits_reject_nonincreasing_bin_edges(tmp_path):
    with pytest.raises(ValueError, match="strictly increasing"):
        write_time_series_fits(tmp_path, [1.0, 1.2, 1.2], [3.0, 4.0], 2.0)


@pytest.mark.parametrize("field", ["edges", "counts", "baseline"])
@pytest.mark.parametrize("kind", ["masked", "complex"])
def test_time_series_fits_reject_masked_and_complex_inputs_before_writing(tmp_path, field, kind):
    inputs = {"edges": [1.0, 1.2, 1.4], "counts": [3.0, 4.0], "baseline": [2.0, 2.0]}
    values = np.asarray(inputs[field])
    inputs[field] = (np.ma.array(values, mask=[True] + [False] * (len(values) - 1))
                     if kind == "masked" else values.astype(complex) + 1j)
    directory = tmp_path / "output"
    with pytest.raises(ValueError, match="unmasked and real"):
        write_time_series_fits(directory, inputs["edges"], inputs["counts"], inputs["baseline"])
    assert not directory.exists()


def test_time_series_fits_accept_unmasked_arrays(tmp_path):
    from astropy.io import fits

    edges = np.ma.array([1.0, 1.2, 1.4], mask=False)
    counts = np.ma.array([3.0, 4.0], mask=False)
    baseline = np.ma.array([2.0, 5.0], mask=False)
    actual = write_time_series_fits(tmp_path, edges, counts, baseline)
    np.testing.assert_array_equal(fits.getdata(tmp_path / "sbrt.fits").ravel(), counts)
    np.testing.assert_allclose(fits.getdata(tmp_path / "expo.fits").ravel(), 1.0 / np.diff(edges))
    np.testing.assert_array_equal(actual[:, 0, 0], baseline)
    assert not np.ma.is_masked(edges) and not np.ma.is_masked(counts) and not np.ma.is_masked(baseline)


@pytest.mark.parametrize("baseline", [[1.0, 2.0, 3.0], np.nan, [1.0, np.inf]])
def test_time_series_fits_validate_baseline_before_writing(tmp_path, baseline):
    with pytest.raises(ValueError, match="baseline counts"):
        write_time_series_fits(tmp_path, [1.0, 1.2, 1.4], [3.0, 4.0], baseline)
    assert not any(tmp_path.iterdir())