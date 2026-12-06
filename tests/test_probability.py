from types import SimpleNamespace

import numpy as np
import pytest

import pcat.main as pcat_main
from pcat.main import (
    _retr_count_map_summary, _set_posterior_median_count_maps, pdfn_gaus, proc_cntpdata,
    retr_gradmaps, retr_llik_bind, retr_llik_eval, retr_lpostotl, retr_lprielem,
)
from pcat.likelihood import poisson_log_likelihood


@pytest.mark.parametrize('kind', ['seco', 'pair'])
@pytest.mark.parametrize('element_type', ['lghtline', 'point'])
def test_merge_probabilities_reuse_log_normalization(monkeypatch, kind, element_type):
    from scipy.special import logsumexp
    from unittest.mock import Mock

    parameters = [np.array([0., 0.1, 0.8]), np.array([0., 0.4, -0.2]), np.array([1., 1.2, 2.])]
    indices = [{'xpos': 0, 'ypos': 1, 'elin': 2}]
    state = SimpleNamespace(radispmr=0.5, booldiag=True)
    selected = SimpleNamespace(indxelemfullmodi=[0, 2])
    expected_weights, expected_pairs = [], []
    for reference in selected.indxelemfullmodi[:1 if kind == 'seco' else 2]:
        if element_type == 'lghtline':
            distances = ((parameters[2] - parameters[2][reference]) / state.radispmr)**2
        else:
            distances = ((parameters[0] - parameters[0][reference])**2
                         + (parameters[1] - parameters[1][reference])**2) / state.radispmr**2
        log_weights = np.delete(-0.5 * distances, reference)
        log_weights -= logsumexp(log_weights)
        expected_weights.append(np.exp(log_weights))
        if kind == 'pair':
            other = selected.indxelemfullmodi[1 - len(expected_pairs)]
            expected_pairs.append(log_weights[other - (other > reference)])
    expected = expected_weights[0] if kind == 'seco' else np.exp(expected_pairs[0]) + np.exp(expected_pairs[1])
    shared = Mock(wraps=pcat_main.normalize_log_weights)
    monkeypatch.setattr(pcat_main, 'normalize_log_weights', shared)

    actual = pcat_main.retr_probmerg(state, selected, parameters, indices, 0, kind, [element_type])

    np.testing.assert_array_equal(actual, expected)
    assert shared.call_count == (1 if kind == 'seco' else 2)


def _count_processing_state(varidata, *, variance_supplied):
    return SimpleNamespace(
        typedata='simu',
        liketype='gaus',
        cntpdata=np.array([[[5.0], [9.0]]]),
        varidata=varidata,
        boolvaridatauser=variance_supplied,
        typeverb=0,
        numbener=1,
        numbpixl=2,
        numbdqlt=1,
        indxdqlt=np.array([0]),
        indxener=np.array([0]),
        blimpara=SimpleNamespace(cntpdata=np.array([0.0, 5.0, 10.0])),
        liststrgmodl=[],
        typepixl='heal',
    )


def _patch_count_processing(monkeypatch):
    monkeypatch.setattr(pcat_main, 'retr_spatmean', lambda *args, **kwargs: (0.0, 0.0))
    monkeypatch.setattr(pcat_main, 'setp_varb', lambda *args, **kwargs: None)


def test_proc_cntpdata_preserves_user_variance_for_native_gaussian_likelihood(monkeypatch):
    _patch_count_processing(monkeypatch)
    variance = np.array([[[4.0], [16.0]]])
    gdat = _count_processing_state(variance.copy(), variance_supplied=True)

    proc_cntpdata(gdat)
    actual = retr_llik_bind(gdat, 'fitt', np.array([[[3.0], [5.0]]]))

    np.testing.assert_array_equal(gdat.varidata, variance)
    np.testing.assert_allclose(actual, np.array([[[-0.5], [-0.5]]]))


def test_proc_cntpdata_keeps_default_variance_when_not_supplied(monkeypatch):
    _patch_count_processing(monkeypatch)
    gdat = _count_processing_state(np.ones((1, 2, 1)), variance_supplied=False)

    proc_cntpdata(gdat)

    np.testing.assert_array_equal(gdat.varidata, np.array([[[5.0], [9.0]]]))


@pytest.mark.parametrize('distribution', ['post', 'prio'])
def test_posterior_count_maps_use_pixelwise_median_model_and_residual(distribution):
    data = np.array([[[10.0], [20.0]]])
    models = np.array([
        [[[0.0], [2.0]]],
        [[[1.0], [3.0]]],
        [[[9.0], [15.0]]],
    ])
    state = SimpleNamespace(cntpdata=data)
    setattr(state, 'list' + distribution + 'cntpmodl', models)

    _set_posterior_median_count_maps(state, distribution)

    np.testing.assert_array_equal(getattr(state, 'medi' + distribution + 'cntpmodl'), np.array([[[1.0], [3.0]]]))
    np.testing.assert_array_equal(getattr(state, 'medi' + distribution + 'cntpresi'), np.array([[[9.0], [17.0]]]))
    assert _retr_count_map_summary('pdfn', 'cntpmodl', 'pmea') == 'medi'
    assert _retr_count_map_summary('pdfn', 'cntpresi', 'pmea') == 'medi'
    assert _retr_count_map_summary('this', 'cntpresi', 'pmea') == 'pmea'


@pytest.mark.parametrize('shape', [(1, 7, 1), (2, 6, 3)])
@pytest.mark.parametrize('distribution', ['post', 'prio'])
def test_count_map_summaries_include_every_saved_channel(shape, distribution):
    data = np.arange(np.prod(shape), dtype=float).reshape(shape)
    models = np.stack([data + offset for offset in (0., 2., 19.)])
    state = SimpleNamespace(cntpdata=data)
    setattr(state, 'list' + distribution + 'cntpmodl', models)
    setattr(state, 'list' + distribution + 'cntpresi', data - models)
    channels = pcat_main._retr_posterior_summary_channels(state, SimpleNamespace(), distribution)

    assert channels == ['cntpmodl', 'cntpresi']
    _set_posterior_median_count_maps(state, distribution)
    np.testing.assert_array_equal(getattr(state, 'medi' + distribution + 'cntpmodl'), data + 2.)
    np.testing.assert_array_equal(getattr(state, 'medi' + distribution + 'cntpresi'), np.full(shape, -2.))


@pytest.mark.parametrize("variance", [
    np.array([[[4.0]]]),
    np.array([[[0.0], [16.0]]]),
    np.array([[[np.nan], [16.0]]]),
    np.array([[[4.0 + 1.0j], [16.0 + 0.0j]]]),
    np.ma.array([[[4.0], [16.0]]], mask=[[[True], [False]]]),
])
def test_proc_cntpdata_rejects_invalid_user_variance(monkeypatch, variance):
    _patch_count_processing(monkeypatch)
    gdat = _count_processing_state(variance, variance_supplied=True)

    with pytest.raises(ValueError, match='varidata'):
        proc_cntpdata(gdat)


def test_pdfn_gaus_is_finite_at_mean():
    np.testing.assert_allclose(pdfn_gaus(0., 0., 1.), 1. / np.sqrt(2. * np.pi))


@pytest.mark.parametrize('kind', ['self', 'logt', 'powr', 'dpow', 'powrfix'])
@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('values', [[.25, .75], [0., 1.], []])
def test_prior_log_density_reuses_shared_reduction(kind, dtype, values, monkeypatch):
    from unittest.mock import Mock
    from tdpy.statistics import sum_log_density

    model = SimpleNamespace(
        minmpara=SimpleNamespace(amplitude=1.), maxmpara=SimpleNamespace(amplitude=10.),
        indxpara=SimpleNamespace(slopprioamplitudepop0=0, amplitudedistbrek=[1],
                                 sloplowrprioamplitude=[2], slopupprprioamplitude=[3]),
    )
    state = SimpleNamespace(fitt=model, truefluxdistslop=-2.)
    features = np.array([1.5, 2.], dtype=dtype)
    original = features.copy()
    density = np.array(values, dtype=dtype)
    parameters = np.array([1.5, 2., .5, 1.5])
    pdf_name = {'self': 'pdfn_self', 'logt': 'pdfn_logt', 'powr': 'pdfn_powr',
                'dpow': 'pdfn_dpow', 'powrfix': 'pdfn_powr'}[kind]
    pdf = Mock(return_value=density)
    shared = Mock(wraps=sum_log_density)
    monkeypatch.setattr(pcat_main, pdf_name, pdf)
    monkeypatch.setattr(pcat_main, 'sum_log_density', shared)
    with np.errstate(divide='ignore', invalid='ignore'):
        expected = np.sum(np.log(density))
        if kind in ('self', 'logt'):
            actual = getattr(pcat_main, f'retr_lpri{kind}dist')(state, 'fitt', features, 'amplitude')
        elif kind in ('powr', 'dpow'):
            actual = getattr(pcat_main, f'retr_lpri{kind}dist')(
                state, 'fitt', features, 'amplitude', parameters, 0)
        else:
            actual = retr_lprielem(state, 'fitt', 0, 0, 'amplitude', kind,
                                   parameters, [{'amplitude': features}], [features.size])
    np.testing.assert_equal(actual, expected)
    assert type(actual) is type(expected)
    shared.assert_called_once_with(density)
    assert pdf.call_count == 1 and pdf.call_args.args[0] is features
    expected_arguments = {
        'self': (1., 10.), 'logt': (1., 10.), 'powr': (1., 10., 1.5),
        'dpow': (1., 10., 2., .5, 1.5), 'powrfix': (1., 10., 2.),
    }
    assert pdf.call_args.args[1:] == expected_arguments[kind]
    assert not pdf.call_args.kwargs
    np.testing.assert_array_equal(features, original)


def test_retr_lprielem_supports_log_uniform_prior():
    model = SimpleNamespace(
        minmpara=SimpleNamespace(amplitude=1.),
        maxmpara=SimpleNamespace(amplitude=100.),
    )
    gdat = SimpleNamespace(fitt=model)
    features = np.array([1., 10.])

    result = retr_lprielem(
        gdat,
        'fitt',
        0,
        0,
        'amplitude',
        'logt',
        np.array([]),
        [{'amplitude': features}],
        [features.size],
    )

    expected = np.sum(np.log(1. / np.log(100.) / features))
    np.testing.assert_allclose(result, expected)


@pytest.mark.parametrize('population,features', [
    (0, np.array([0.0, 0.5])),
    (1, np.array([1.5, 2.5])),
    (0, np.array([1000.0])),
    (0, np.array([])),
])
@pytest.mark.parametrize('model_name', ['fitt', 'true'])
def test_retr_lprielem_gaussian_uses_selected_model_and_stable_log_density(population, features, model_name):
    from scipy.stats import norm

    model = SimpleNamespace(indxpara=SimpleNamespace(
        amplitudedistmean=[0, 2], amplitudediststdv=[1, 3],
    ))
    state = SimpleNamespace(**{model_name: model})
    parameters = np.array([0.0, 1.0, 2.0, 0.5])
    catalogs = [{'amplitude': features}, {'amplitude': features}]
    original = features.copy()

    with np.errstate(all='raise'):
        actual = retr_lprielem(state, model_name, population, 0, 'amplitude', 'gaus',
                               parameters, catalogs, [features.size, features.size])

    expected = norm.logpdf(features, parameters[2 * population], parameters[2 * population + 1]).sum()
    assert actual == pytest.approx(expected, rel=1e-14)
    assert np.isfinite(actual)
    np.testing.assert_array_equal(features, original)


@pytest.mark.parametrize('model_name', ['fitt', 'true'])
@pytest.mark.parametrize('population', [0, 1])
@pytest.mark.parametrize('empty', [False, True])
def test_retr_lprielem_broken_power_law_uses_selected_model(model_name, population, empty):
    from scipy.integrate import quad

    model = SimpleNamespace(
        minmpara=SimpleNamespace(amplitude=1.0), maxmpara=SimpleNamespace(amplitude=10.0),
        indxpara=SimpleNamespace(amplitudedistbrek=[0, 3], sloplowrprioamplitude=[1, 4],
                                 slopupprprioamplitude=[2, 5]),
    )
    state = SimpleNamespace(**{model_name: model})
    parameters = np.array([2.0, 1.0, 2.0, 3.0, 0.5, 1.5])
    features = np.array([] if empty else [1.5, 2.0, 4.0])
    catalogs = [{'amplitude': features}, {'amplitude': features}]
    break_value, slope_lower, slope_upper = parameters[3 * population:3 * population + 3]
    lower_factor = break_value ** (slope_lower - slope_upper)
    normalization = (quad(lambda value: lower_factor * value ** (-slope_lower), 1.0, break_value)[0]
                     + quad(lambda value: value ** (-slope_upper), break_value, 10.0)[0])
    density = np.where(features <= break_value, lower_factor * features ** (-slope_lower),
                       features ** (-slope_upper)) / normalization

    actual = retr_lprielem(state, model_name, population, 0, 'amplitude', 'dpowslopbrek',
                           parameters, catalogs, [features.size, features.size])

    assert actual == pytest.approx(np.log(density).sum(), rel=1e-13, abs=1e-14)


def test_retr_llik_eval_invokes_custom_likelihood():
    calls = []

    def custom_likelihood(gdat, strgmodl, cntpmodl):
        calls.append((gdat, strgmodl, cntpmodl))
        return np.full_like(cntpmodl, -7.)

    gdat = SimpleNamespace(retr_llik=custom_likelihood)
    model_counts = np.array([1., 2.])

    result = retr_llik_eval(gdat, 'fitt', model_counts)

    np.testing.assert_array_equal(result, [-7., -7.])
    assert calls == [(gdat, 'fitt', model_counts)]


def test_gaussian_chi_squared_uses_shared_residual_reduction(monkeypatch):
    from unittest.mock import Mock
    import pcat.likelihood as likelihood
    from tdpy.statistics import sum_squared_normalized_residuals

    assert likelihood.sum_squared_normalized_residuals is sum_squared_normalized_residuals
    shared = Mock(wraps=sum_squared_normalized_residuals)
    monkeypatch.setattr(likelihood, 'sum_squared_normalized_residuals', shared)
    observed = np.array([[1., 2.], [3., 4.]], dtype=np.float32)
    expected = np.array([0.5, 1.5], dtype=np.float32)
    error = np.array([0.1, 0.3], dtype=np.float32)
    actual = likelihood.gaussian_chi_squared(observed, expected, error, axis=1)
    np.testing.assert_array_equal(actual, np.sum(((observed - expected) / error)**2, axis=1))
    np.testing.assert_array_equal(shared.call_args.args[0], observed - expected)
    assert shared.call_args.args[1] is error
    assert shared.call_args.kwargs == {'axis': 1}


@pytest.mark.parametrize('dtype', [np.float32, np.float64, np.int32])
@pytest.mark.parametrize('kind', ['scalar', 'array', 'masked', 'empty'])
def test_shared_gaussian_log_likelihood_preserves_original_arithmetic(dtype, kind):
    from pcat.likelihood import gaussian_chi_squared, gaussian_log_likelihood

    observed = np.array([1, 3, 5], dtype=dtype)
    expected = np.array([2, 1, 4], dtype=dtype)
    uncertainty = np.array([1, 2, 3], dtype=dtype)
    if kind == 'scalar':
        observed, expected, uncertainty = observed[0], expected[0], uncertainty[0]
    elif kind == 'masked':
        observed = np.ma.array(observed, mask=[False, True, False])
    elif kind == 'empty':
        observed, expected, uncertainty = observed[:0], expected[:0], uncertainty[:0]
    chi_squared = np.sum(((observed - expected) / uncertainty) ** 2)
    reference = -0.5 * chi_squared

    actual_chi_squared = gaussian_chi_squared(observed, expected, uncertainty)
    actual = gaussian_log_likelihood(observed, expected, uncertainty)

    np.testing.assert_equal(actual_chi_squared, chi_squared)
    assert type(actual_chi_squared) is type(chi_squared)
    np.testing.assert_equal(actual, reference)
    assert type(actual) is type(reference)
    assert np.asarray(actual).dtype == np.asarray(reference).dtype


@pytest.mark.parametrize('dtype', [np.float32, np.float64, np.int32])
@pytest.mark.parametrize('masked', [False, True])
@pytest.mark.parametrize('axis', [0, 1, -1, (0, 1), ()])
def test_shared_gaussian_log_likelihood_preserves_axis_reduction(dtype, masked, axis):
    from pcat.likelihood import gaussian_chi_squared, gaussian_log_likelihood

    observed = np.arange(6, dtype=dtype).reshape(2, 3)
    expected = np.array([1, 2, 3], dtype=dtype)
    uncertainty = np.array([1, 2, 3], dtype=dtype)
    if masked:
        observed = np.ma.array(observed, mask=[[False, True, False], [False, False, False]])
    original = observed.copy()
    chi_squared = np.sum(((observed - expected) / uncertainty)**2, axis=axis)
    reference = -0.5 * chi_squared

    actual_chi_squared = gaussian_chi_squared(observed, expected, uncertainty, axis=axis)
    actual = gaussian_log_likelihood(observed, expected, uncertainty, axis=axis)

    np.testing.assert_equal(actual_chi_squared, chi_squared)
    assert type(actual_chi_squared) is type(chi_squared)
    np.testing.assert_equal(actual, reference)
    assert type(actual) is type(reference)
    assert np.asarray(actual).dtype == np.asarray(reference).dtype
    np.testing.assert_array_equal(np.ma.getmaskarray(actual), np.ma.getmaskarray(reference))
    np.testing.assert_array_equal(observed, original)


def test_shared_gaussian_chi_squared_retains_subnormal_result():
    from pcat.likelihood import gaussian_chi_squared, gaussian_log_likelihood

    smallest = np.nextafter(0.0, 1.0)
    observed = np.sqrt(smallest)
    with np.errstate(under='ignore'):
        expected = np.sum(((observed - 0.0) / 1.0)**2)
        actual = gaussian_chi_squared(observed, 0.0, 1.0)
        log_likelihood = gaussian_log_likelihood(observed, 0.0, 1.0)
    assert actual == expected == smallest
    assert log_likelihood == 0.0


def test_poisson_likelihood_preserves_zero_model_rates():
    gdat = SimpleNamespace(liketype='pois', cntpdata=np.array([0.0, 1.0]))

    result = retr_llik_bind(gdat, 'fitt', np.array([0.0, 0.0]))

    assert result[0] == 0.0
    assert np.isneginf(result[1])


@pytest.mark.parametrize("include_constant", [False, True])
def test_shared_poisson_likelihood_preserves_normalization_and_zero_rates(include_constant):
    from scipy.special import gammaln
    from scipy.stats import poisson

    counts = np.array([0.0, 1.0, 4.0, 8.0])
    rates = np.array([0.0, 0.0, 2.5, 9.0])
    expected = poisson.logpmf(counts, rates)
    if not include_constant:
        expected += gammaln(counts + 1.0)
    actual = poisson_log_likelihood(counts, rates, include_constant=include_constant)
    np.testing.assert_allclose(actual, expected, rtol=1e-14)
    assert actual[0] == 0.0 and np.isneginf(actual[1])


@pytest.mark.parametrize('bad_value', [
    np.ma.array([1.0], mask=[True]),
    np.array([np.ma.masked], dtype=object),
    np.array([1.0 + 0.0j]),
    np.array([1.0 + 2.0j]),
    np.array([1.0 + 2.0j], dtype=object),
])
@pytest.mark.parametrize('field', ['observed', 'expected'])
def test_shared_poisson_likelihood_rejects_masked_or_complex_inputs(bad_value, field):
    observed = bad_value if field == 'observed' else [1.0]
    expected = bad_value if field == 'expected' else [1.0]
    with pytest.raises(ValueError, match='unmasked real'):
        poisson_log_likelihood(observed, expected)


def test_shared_poisson_likelihood_accepts_unmasked_arrays():
    observed = np.ma.array([0.0, 1.0, 4.0], mask=False)
    expected = np.ma.array([0.0, 2.0, 5.0], mask=False)
    actual = poisson_log_likelihood(observed, expected, include_constant=True)
    reference = poisson_log_likelihood(observed.data, expected.data, include_constant=True)
    np.testing.assert_array_equal(actual, reference)
    assert not np.ma.is_masked(observed) and not np.ma.is_masked(expected)


def test_poisson_count_prior_wrapper_preserves_broadcasting():
    from scipy.stats import poisson
    from pcat.main import retr_lprbpois

    counts = np.array([0.0, 1.0, 8.0])[:, None]
    rates = np.array([0.0, 0.5, 9.0])
    np.testing.assert_allclose(retr_lprbpois(counts, rates), poisson.logpmf(counts, rates), rtol=1e-14)
    assert retr_lprbpois(0, 0.0) == 0.0
    assert np.isneginf(retr_lprbpois(1, 0.0))


@pytest.mark.parametrize('bad_value', [
    np.ma.array([1.0], mask=[True]),
    np.array([np.ma.masked], dtype=object),
    np.array([1.0 + 0.0j]),
    np.array([1.0 + 2.0j], dtype=object),
])
@pytest.mark.parametrize('field', ['observed', 'expected'])
def test_poisson_count_prior_wrapper_rejects_masked_or_complex_inputs(bad_value, field):
    from pcat.main import retr_lprbpois

    observed = bad_value if field == 'observed' else [1.0, 2.0]
    expected = bad_value if field == 'expected' else [1.0, 2.0]
    with pytest.raises(ValueError, match='unmasked real'):
        retr_lprbpois(observed, expected)


def test_poisson_likelihood_rejects_invalid_model_counts():
    gdat = SimpleNamespace(liketype='pois', cntpdata=np.array([0.0, 1.0]))

    with pytest.raises(ValueError, match='nonnegative'):
        retr_llik_bind(gdat, 'fitt', np.array([0.0, -1.0]))


def test_relevance_gradient_rejects_nonfinite_input_maps():
    gdat = SimpleNamespace(numbsidecart=3, numbpixlcart=9, sizepixl=1.0)
    maps = np.ones(9)
    maps[4] = np.nan

    with pytest.raises(ValueError, match='non-finite pixels'):
        retr_gradmaps(gdat, maps)


def test_retr_lpostotl_uses_requested_target():
    assert retr_lpostotl(-2., -5., 'prio') == -2.
    assert retr_lpostotl(-2., -5., 'post') == -7.
