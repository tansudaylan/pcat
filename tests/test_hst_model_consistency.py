from types import SimpleNamespace

import numpy as np
import pytest

from pcat.main import _retr_sbrt_from_cntp, retr_cntp


def hst_mock_state():
    observed_counts = np.full((1, 2, 1), 100.0)  # [counts]
    return SimpleNamespace(
        typeexpr="HST_WFC3_IR",
        typedata="simu",
        expo=np.ones((1, 2, 1)),
        apix=1.0,
        enerdiff=False,
        cntpdata=observed_counts,
        typeverb=-1,
    )


@pytest.mark.parametrize('state_name', ['this', 'next'])
def test_proc_samp_uses_forward_model_counts_for_hst_states(monkeypatch, state_name):
    from pcat import main

    class ModelEvaluated(Exception):
        pass

    gdat = hst_mock_state()
    gdat.typepixl = 'cart'
    gdat.booldiag = True
    gdat.boolbindspat = False
    gdat.boolmodipsfn = False
    gdat.fitt = SimpleNamespace(numbpopl=0, indxpopl=np.array([], dtype=int))
    fitted = SimpleNamespace(paragenrscalfull=np.array([]), cntpresi=np.full((1, 2, 1), 90.))
    monkeypatch.setattr(main, 'retr_gdatobjt', lambda *args, **kwargs: SimpleNamespace(this=fitted, next=fitted))
    monkeypatch.setattr(main, 'eval_modl', lambda *args, **kwargs: {'modl': np.ones((1, 2, 1))})
    monkeypatch.setattr(main, 'initchro', lambda *args: None)

    def stop_after_model(*arguments):
        if arguments[-1] == 'modl':
            raise ModelEvaluated()

    monkeypatch.setattr(main, 'stopchro', stop_after_model)
    with pytest.raises(ModelEvaluated):
        main.proc_samp(gdat, None, state_name, 'fitt', boolinit=True)
    np.testing.assert_array_equal(fitted.cntpmodl, np.ones((1, 2, 1)))


def test_hst_count_conversion_roundtrips_brightness():
    gdat = hst_mock_state()
    brightness = np.ones((1, 2, 1))
    model_counts = retr_cntp(gdat, brightness)
    np.testing.assert_array_equal(model_counts, brightness)
    np.testing.assert_array_equal(_retr_sbrt_from_cntp(gdat, model_counts), brightness)


def test_hst_count_conversion_does_not_use_observed_total():
    gdat = hst_mock_state()
    brightness = np.ones((1, 2, 1))
    expected = retr_cntp(gdat, brightness)
    gdat.cntpdata *= 10.
    np.testing.assert_array_equal(retr_cntp(gdat, brightness), expected)


@pytest.mark.parametrize('content', [b'', b'FITS synthetic data', b'x' * (1024 * 1024 + 17)])
def test_hst_file_hash_reuses_shared_helper(content, tmp_path, monkeypatch, capsys):
    import builtins
    import hashlib
    from pathlib import Path
    import runpy
    from unittest.mock import Mock
    from tdpy.serialization import file_sha256

    script = Path(__file__).parents[1] / 'examples' / 'run_hst_lens_demo.py'
    example = runpy.run_path(str(script))
    function = example['sha256_file']
    shared = Mock(wraps=file_sha256)
    monkeypatch.setitem(function.__globals__, 'file_sha256', shared)
    file_path = tmp_path / 'synthetic input.fits'
    file_path.write_bytes(content)
    original = file_path.read_bytes()
    assert function(file_path=file_path) == hashlib.sha256(content).hexdigest()
    shared.assert_called_once_with(file_path, narrator=builtins.print)
    assert file_path.read_bytes() == original
    assert capsys.readouterr().out == f'Reading from {file_path}...\n'


def test_hst_file_hash_preserves_missing_file_error(tmp_path):
    from pathlib import Path
    import runpy

    script = Path(__file__).parents[1] / 'examples' / 'run_hst_lens_demo.py'
    function = runpy.run_path(str(script))['sha256_file']
    with pytest.raises(FileNotFoundError):
        function(file_path=tmp_path / 'missing.fits')


def test_hst_gaussian_likelihood_reuses_shared_log_density():
    from pathlib import Path
    import runpy
    from tdpy.numerics import logpdf_gaus

    script = Path(__file__).parents[1] / "examples" / "run_hst_lens_demo.py"
    example = runpy.run_path(str(script))
    observed = np.array([0.0, 2.0, 100.0])
    model = np.array([-2.0, 1.0, 0.0])
    variance = np.array([4.0, 0.25, np.nan])
    state = SimpleNamespace(cntpdata=observed, hst_variance=variance)
    valid = np.isfinite(variance) & (variance > 0.0)
    expected = np.sum(logpdf_gaus(observed[valid], model[valid], np.sqrt(variance[valid])))

    result = example["hst_gaussian_log_likelihood"](state, "fitt", model)

    np.testing.assert_array_equal(result, [expected])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_hst_likelihood_reuses_finite_pair_mask(dtype, monkeypatch):
    from pathlib import Path
    import runpy
    from unittest.mock import Mock
    from tdpy.statistics import finite_pair_mask, finite_positive_mask

    script = Path(__file__).parents[1] / 'examples' / 'run_hst_lens_demo.py'
    function = runpy.run_path(str(script))['hst_gaussian_log_likelihood']
    namespace = function.__globals__
    observed = np.array([1., 2., np.nan, 4., 5., 6., 7., 8.], dtype=dtype)
    model = np.array([0., np.nan, 0., 0., 0., 0., 0., 0.], dtype=dtype)
    variance = np.array([1., 1., 1., np.nan, 0., -1., np.inf, 2.], dtype=dtype)
    originals = observed.copy(), model.copy(), variance.copy()
    state = SimpleNamespace(cntpdata=observed, hst_variance=variance)
    monkeypatch.setitem(namespace, 'finite_pair_mask',
                        lambda first, second: np.isfinite(first) & np.isfinite(second))
    monkeypatch.setitem(namespace, 'finite_positive_mask', lambda values: np.isfinite(values) & (values > 0.))
    expected = function(state, 'fitt', model)
    shared = Mock(wraps=finite_pair_mask)
    positive = Mock(wraps=finite_positive_mask)
    monkeypatch.setitem(namespace, 'finite_pair_mask', shared)
    monkeypatch.setitem(namespace, 'finite_positive_mask', positive)
    actual = function(state, 'fitt', model)

    np.testing.assert_array_equal(actual, expected)
    assert actual.dtype == expected.dtype
    shared.assert_called_once()
    positive.assert_called_once()
    np.testing.assert_array_equal(positive.call_args.args[0], variance.astype(float))
    np.testing.assert_array_equal(shared.call_args.args[0], observed.astype(float))
    np.testing.assert_array_equal(shared.call_args.args[1], model.astype(float))
    for values, original in zip((observed, model, variance), originals):
        np.testing.assert_equal(values, original)
    with pytest.raises(ValueError, match='no valid likelihood pixels'):
        function(SimpleNamespace(cntpdata=observed, hst_variance=np.zeros_like(variance)), 'fitt', model)


@pytest.mark.parametrize('typeverb', [0, 1])
@pytest.mark.parametrize('exposure', [420., 4.2e8])
def test_native_hst_fixed_catalog_with_explicit_exposure(tmp_path, typeverb, exposure):
    from pathlib import Path
    import runpy
    from pcat.main import readfile
    from pcat.sampling import sample

    script = (Path(__file__).parents[1] / 'examples' / 'daylan+2018_strong_lens_subhalos'
              / 'daylan+2018_strong_lens_subhalos.py')
    example = runpy.run_path(str(script))
    configuration = example['build_configuration'](smoke=True)
    configuration.update(
        fittminmnumbelempop0=4, fittmaxmnumbelempop0=4, numbelempop0=4,
        strgexpo=exposure, pathbase=str(tmp_path), numbswep=12, numbburn=4, numbsamp=8,
        numbproc=1, typeverb=typeverb, boolcondcatl=False, boolmakeplot=False, boolmakeplotinit=False,
        boolmakeplotfram=False, boolmakeplotfinlpost=False, makeanim=False,
    )
    run = sample(**configuration)
    posterior = readfile(run.pathoutpcnfg + 'gdatfinlpost')
    if exposure == 420.:
        assert not np.any(posterior.cntpdata)
    else:
        assert np.any(posterior.cntpdata > 0)
    assert np.isfinite(posterior.listpostlpostotl).all()
    np.testing.assert_array_equal(np.asarray(posterior.listpostnumbelem)[:, 0], 4)