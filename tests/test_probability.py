from types import SimpleNamespace

import numpy as np
import pytest

import pcat.main as pcat_main
from pcat.main import (
    _retr_count_map_summary, _set_posterior_median_count_maps, pdfn_gaus, proc_cntpdata,
    retr_gradmaps, retr_llik_bind, retr_llik_eval, retr_lpostotl, retr_lprielem,
)
from pcat.likelihood import poisson_log_likelihood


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


def test_poisson_count_prior_wrapper_preserves_broadcasting():
    from scipy.stats import poisson
    from pcat.main import retr_lprbpois

    counts = np.array([0.0, 1.0, 8.0])[:, None]
    rates = np.array([0.0, 0.5, 9.0])
    np.testing.assert_allclose(retr_lprbpois(counts, rates), poisson.logpmf(counts, rates), rtol=1e-14)
    assert retr_lprbpois(0, 0.0) == 0.0
    assert np.isneginf(retr_lprbpois(1, 0.0))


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
