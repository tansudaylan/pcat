import pickle

import numpy as np
import pytest

import pcat.fixed as fixed
from pcat.fixed import retr_lpos, sample_posterior
from pcat.plotting import plot_autocorrelation, plot_gelman_rubin


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('scales', [('gaus', 'self', 'gaus'), ('self', 'self', 'self')])
@pytest.mark.parametrize('custom_prior', [False, True])
def test_legacy_prior_correction_reuses_shared_residual_sum(dtype, scales, custom_prior, monkeypatch):
    from unittest.mock import Mock
    from tdpy.statistics import sum_squared_normalized_residuals

    assert fixed.sum_squared_normalized_residuals is sum_squared_normalized_residuals
    shared = Mock(wraps=sum_squared_normalized_residuals)
    monkeypatch.setattr(fixed, 'sum_squared_normalized_residuals', shared)
    values = np.array([0.75, -0.5, 1.25], dtype=dtype)
    means = np.array([0.5, 0.25, -0.75], dtype=dtype)
    stdvs = np.array([0.25, 1.5, 2.0], dtype=dtype)
    originals = [array.copy() for array in (values, means, stdvs)]
    gaussian = np.asarray(scales) == 'gaus'
    likelihood = lambda parameters, state: -3.0
    prior = (lambda parameters, state: -2.0) if custom_prior else None
    expected = -3.0
    if custom_prior:
        expected += -2.0
        expected += 0.5 * np.sum(((values[gaussian] - means[gaussian]) / stdvs[gaussian]) ** 2)

    actual = fixed._legacy_likelihood_value(None, likelihood, prior, scales, means, stdvs, values)

    np.testing.assert_equal(actual, expected)
    assert type(actual) is type(expected)
    for array, original in zip((values, means, stdvs), originals):
        np.testing.assert_array_equal(array, original)
    if custom_prior:
        shared.assert_called_once()
        np.testing.assert_array_equal(shared.call_args.args[0], values[gaussian] - means[gaussian])
        np.testing.assert_array_equal(shared.call_args.args[1], stdvs[gaussian])
    else:
        shared.assert_not_called()


@pytest.mark.parametrize('readonly', [False, True])
def test_legacy_prior_correction_preserves_likelihood_array(readonly):
    values = np.array([0.5])
    likelihood_values = np.array([-3.0, -4.0])
    original = likelihood_values.copy()
    if readonly:
        likelihood_values.setflags(write=False)

    result = fixed._legacy_likelihood_value(
        None, lambda parameters, state: likelihood_values, lambda parameters, state: -2.0,
        ('gaus',), np.array([0.]), np.array([1.]), values,
    )

    np.testing.assert_allclose(np.sum(result), np.sum(original) - 2.0 + 0.125)
    np.testing.assert_array_equal(likelihood_values, original)


def test_retr_lpos_penalizes_both_gaussian_tails():
    def retr_llik(para, gdat):
        return 0.

    args = [None, np.arange(1), ['gaus'], np.array([-10.]), np.array([10.]),
            np.array([0.]), np.array([1.]), retr_llik, None]
    values = [retr_lpos(np.array([value]), *args) for value in (-1., 0., 1.)]

    assert np.allclose(values, [-0.5, 0., -0.5])



def test_pcat_evidence_preserves_constant_likelihood(tmp_path):
    def retr_llik(para, gdat):
        return np.log(3.)

    chain, logprob, evidence = fixed.sample_fixed_chains(
        None, retr_llik, None, ['x'], ['self'], np.array([0.]), np.array([1.]),
        None, None, np.array([[0.5]]), 1, 8, 2, str(tmp_path), -1,
        estimate_log_evidence=True, evidence_samples=300, seed=7,
    )
    assert chain.shape == (1, 8, 1)
    assert logprob.shape == (1, 8)
    assert abs(evidence['log_evidence'] - np.log(3.)) < 4 * evidence['relative_error']
    assert evidence['relative_error'] < 0.1



def test_sample_posterior_clips_retained_post_burn_in_samples_to_available_data(monkeypatch):
    def fake_pcat_chains(*args):
        initial, numbwalk, numbsampwalk = args[9:12]
        assert np.all(np.isfinite(initial))
        chain = np.arange(numbwalk)[:, None, None] + np.arange(numbsampwalk)[None, :, None]
        return chain.astype(float), np.zeros((numbwalk, numbsampwalk))

    monkeypatch.setattr(fixed, 'sample_fixed_chains', fake_pcat_chains)

    def retr_llik(para, gdat):
        return 0.

    result = sample_posterior(
        None, 5, retr_llik, ['x'], [['X', '']], ['self'], np.array([0.]), np.array([1.]),
        numbsampburnwalk=3, numbsamppostwalk=20, booltqdm=False, typeverb=0,
    )

    assert result['x'].size == 20 * (5 - 3)
    assert result['x'][0] == 3.
    assert result['x'][-1] == 23.



def test_sample_posterior_aligns_derived_results_and_summarizes_each_parameter(monkeypatch, tmp_path):
    from pathlib import Path
    from unittest.mock import Mock
    from tdpy.serialization import write_pickle
    from tdpy.statistics import percentile_triplet

    assert fixed.percentile_triplet is percentile_triplet
    shared = Mock(wraps=percentile_triplet)
    monkeypatch.setattr(fixed, 'percentile_triplet', shared)
    assert fixed.write_pickle is write_pickle
    shared_pickle = Mock(wraps=write_pickle)
    monkeypatch.setattr(fixed, 'write_pickle', shared_pickle)

    def fake_pcat_chains(*args):
        initial, numbwalk, numbsampwalk = args[9:12]
        initial = np.asarray(initial)
        assert np.all(np.isfinite(initial))
        numbpara = initial.shape[1]
        if numbpara == 2:
            assert np.any(initial[:, 0] < 0.)
        chain = np.empty((numbwalk, numbsampwalk, numbpara))
        chain[:, :, 0] = np.arange(numbwalk)[:, None]
        if numbpara == 2:
            chain[:, :, 1] = 100. + np.arange(numbsampwalk)[None, :]
        return chain, np.zeros((numbwalk, numbsampwalk))

    monkeypatch.setattr(fixed, 'sample_fixed_chains', fake_pcat_chains)
    plot_calls = []

    def check_plot_call(*args, **kwargs):
        plot_calls.append(kwargs)

    monkeypatch.setattr(fixed.plt, 'savefig', lambda path: None)

    def retr_llik(para, gdat):
        return 0.

    def retr_dictderi(para, gdat):
        return {'sum': para.sum(), 'pair': para.copy()}

    output_path = tmp_path / 'output with spaces'
    pathbase = str(output_path) + '/'
    result = sample_posterior(
        None, 3, retr_llik, ['gaussian', 'uniform'], [['Gaussian', ''], ['Uniform', '']],
        ['gaus', 'self'], np.array([-10., 0.]), np.array([10., 200.]), pathbase=pathbase,
        numbsamppostwalk=3, meangauspara=np.array([0., 0.]), stdvgauspara=np.array([1., 1.]),
        retr_dictderi=retr_dictderi, dictlablscalparaderi={'sum': ['Sum', '']}, boolplot=True,
        booltqdm=False, typeverb=0, plot_posterior=check_plot_call,
    )

    assert result['sum'].shape == (60,)
    assert result['pair'].shape == (60, 2)
    assert np.allclose(result['sum'], result['pair'].sum(axis=1))

    assert any(call.get('listnamepara') == ['sum'] for call in plot_calls)

    pathdata = output_path / 'mcmc' / 'data'
    summary = np.loadtxt(pathdata / 'postpara.csv', delimiter=',')
    samples = np.column_stack((result['gaussian'], result['uniform'], result['sum']))
    np.testing.assert_array_equal(summary[:, 0], np.median(samples, axis=0))
    np.testing.assert_array_equal(summary[:, 1], np.percentile(samples, 84., axis=0) - summary[:, 0])
    np.testing.assert_array_equal(summary[:, 2], summary[:, 0] - np.percentile(samples, 16., axis=0))
    shared.assert_called_once()
    np.testing.assert_array_equal(shared.call_args.args[0], samples)
    assert shared.call_args.kwargs == {'axis': 0}

    with (pathdata / 'postderi.pickle').open('rb') as fileobj:
        saved = pickle.load(fileobj)
    assert saved['sum'].shape == (60,)
    assert saved['pair'].shape == (60, 2)
    shared_pickle.assert_called_once()
    assert Path(shared_pickle.call_args.args[0]) == pathdata / 'postderi.pickle'
    assert shared_pickle.call_args.kwargs == {'protocol': pickle.HIGHEST_PROTOCOL}
    assert (pathdata / 'postderi.pickle').read_bytes() == pickle.dumps(
        shared_pickle.call_args.args[1], protocol=pickle.HIGHEST_PROTOCOL)

    result_memory = sample_posterior(
        None, 3, retr_llik, ['uniform'], [['Uniform', '']], ['self'], np.array([0.]),
        np.array([1.]), numbsamppostwalk=3, booltqdm=False, typeverb=0,
    )
    assert result_memory['uniform'].shape == (60,)


def test_plot_autocorrelation_writes_one_figure(tmp_path):
    path = plot_autocorrelation(str(tmp_path) + '/', np.array([1., 0.5, 0.]), 2., strgextn='para',
                                typefileplot='png', typeplotback='dark')
    assert path == str(tmp_path / 'atcrpara.png')
    assert (tmp_path / 'atcrpara.png').is_file()


def test_plot_gelman_rubin_writes_one_figure(tmp_path):
    path = plot_gelman_rubin(str(tmp_path) + '/', np.array([1.01, 1.05, 1.1]), typefileplot='png')
    assert path == str(tmp_path / 'gmrb.png')
    assert (tmp_path / 'gmrb.png').is_file()
