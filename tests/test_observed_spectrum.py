import astropy.io.fits
import h5py
import numpy as np
import pytest

from pcat import sampling
import pcat.main as pcat_main


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('components', [[], [[0.4, 9900., 50.]], [[0.4, 9900., 50.], [-0.2, 9950., -30.]]])
def test_fire_spectrum_reuses_gaussian_peak_without_changing_model(dtype, components, monkeypatch):
    import importlib.util
    from pathlib import Path
    from unittest.mock import Mock
    from tdpy.numerics import gaussian_peak_profile

    source = Path(__file__).parents[1] / 'examples/fire_quasar_spectrum/fire_quasar_spectrum.py'
    spec = importlib.util.spec_from_file_location('fire_quasar_spectrum', source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    wavelength = np.linspace(9600., 10200., 31, dtype=dtype)
    catalog = np.asarray(components, dtype=dtype).reshape(-1, 3)
    original_wavelength, original_catalog = wavelength.copy(), catalog.copy()
    expected = np.full_like(wavelength, 0.5, dtype=float)
    for amplitude, center, width in catalog:
        expected += amplitude * np.exp(-0.5 * ((wavelength - center) / width)**2)
    assert module.gaussian_peak_profile is gaussian_peak_profile
    shared = Mock(wraps=gaussian_peak_profile)
    monkeypatch.setattr(module, 'gaussian_peak_profile', shared)

    actual = module.spectrum_model(wavelength, 0.5, catalog)

    np.testing.assert_array_equal(actual, expected)
    assert actual.dtype == expected.dtype
    assert shared.call_count == len(catalog)
    for call, (_, center, width) in zip(shared.call_args_list, catalog):
        assert call.args[0] is wavelength and call.args[1] == center and call.args[2] == width
    np.testing.assert_array_equal(wavelength, original_wavelength)
    np.testing.assert_array_equal(catalog, original_catalog)


def test_fire_quasar_reader_uses_published_mask_and_inverse_variance(tmp_path):
    import importlib.util
    from pathlib import Path

    source = Path(__file__).parents[1] / 'examples/fire_quasar_spectrum/fire_quasar_spectrum.py'
    spec = importlib.util.spec_from_file_location('fire_quasar_spectrum', source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    columns = [
        astropy.io.fits.Column(name='wave', format='D', array=[10000., 0., 10002.]),
        astropy.io.fits.Column(name='flux', format='D', array=[2., 0., -1.]),
        astropy.io.fits.Column(name='ivar', format='D', array=[4., 0., 16.]),
        astropy.io.fits.Column(name='mask', format='L', array=[True, False, True]),
    ]
    filename = tmp_path / 'spectrum.fits'
    astropy.io.fits.HDUList([astropy.io.fits.PrimaryHDU(), astropy.io.fits.BinTableHDU.from_columns(columns)]).writeto(filename)
    wavelength, flux, error = module.read_spectrum(filename)
    np.testing.assert_array_equal(wavelength, [10000., 10002.])
    np.testing.assert_array_equal(flux, [2., -1.])
    np.testing.assert_array_equal(error, [.5, .25])


def test_fire_quasar_fit_uses_selected_pixels_and_samples_catalogs(monkeypatch):
    import importlib.util
    from pathlib import Path

    source = Path(__file__).parents[1] / 'examples/fire_quasar_spectrum/fire_quasar_spectrum.py'
    spec = importlib.util.spec_from_file_location('fire_quasar_spectrum', source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    wavelength = np.linspace(9500., 10300., 401)
    flux = module.spectrum_model(wavelength, 0.5, [[0.4, 9900., 50.]])
    error = np.full_like(flux, 0.1)
    original = [values.copy() for values in (wavelength, flux, error)]
    shared = module.gaussian_peak_profile
    monkeypatch.setattr(module, 'gaussian_peak_profile',
                        lambda values, center, width: np.exp(-0.5 * ((values - center) / width)**2))
    expected_result = module.fit_spectrum(wavelength, flux, error, number_steps=200, seed=5)
    monkeypatch.setattr(module, 'gaussian_peak_profile', shared)
    selected, selected_flux, selected_error, posterior = module.fit_spectrum(
        wavelength, flux, error, number_steps=200, seed=5,
    )
    for actual, expected_values in zip((selected, selected_flux, selected_error), expected_result[:3]):
        np.testing.assert_array_equal(actual, expected_values)
    for key in ('base_samples', 'component_counts', 'count_trace', 'log_posterior'):
        np.testing.assert_array_equal(posterior[key], expected_result[3][key])
    for actual, expected_catalog in zip(posterior['catalog_samples'], expected_result[3]['catalog_samples']):
        np.testing.assert_array_equal(actual, expected_catalog)
    for key in ('proposal_counts', 'acceptance_counts'):
        assert posterior[key] == expected_result[3][key]
    for values, original_values in zip((wavelength, flux, error), original):
        np.testing.assert_array_equal(values, original_values)
    expected = ((wavelength >= 9600.) & (wavelength <= 10200.))
    np.testing.assert_array_equal(selected, wavelength[expected][::10])
    np.testing.assert_array_equal(selected_flux, flux[expected][::10])
    np.testing.assert_array_equal(selected_error, error[expected][::10])
    assert len(posterior['catalog_samples']) == 10
    assert np.isfinite(posterior['log_posterior']).all()
    assert np.all((posterior['component_counts'] >= 0) & (posterior['component_counts'] <= 3))


def test_fire_notebook_plots_each_retained_chain(monkeypatch):
    import importlib.util
    import json
    from pathlib import Path
    from matplotlib import pyplot as plt

    example = Path(__file__).parents[1] / 'examples/fire_quasar_spectrum'
    spec = importlib.util.spec_from_file_location('fire_quasar_spectrum', example / 'fire_quasar_spectrum.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    wavelength = np.linspace(9500., 10300., 401)
    flux = module.spectrum_model(wavelength, 0.5, [[0.4, 9900., 50.]])
    error = np.full_like(flux, 0.1)
    selected_wave, selected_flux, selected_error, posterior = module.fit_spectrum(
        wavelength, flux, error, number_steps=200, seed=5,
    )
    _, _, _, second_posterior = module.fit_spectrum(wavelength, flux, error, number_steps=200, seed=6)
    count_chains = np.column_stack((posterior['component_counts'], second_posterior['component_counts']))
    notebook = json.loads((example / 'fire_quasar_spectrum.ipynb').read_text(encoding='utf-8'))
    lines = ''.join(notebook['cells'][-1]['source']).splitlines()
    assert lines[0] == '%matplotlib inline'
    monkeypatch.setattr(plt, 'show', lambda: None)
    namespace = dict(np=np, plt=plt, selected_wave=selected_wave, selected_flux=selected_flux,
                     selected_error=selected_error, posterior=posterior, count_chains=count_chains,
                     spectrum_model=module.spectrum_model)
    exec('\n'.join(lines[1:]), namespace)
    try:
        axes = namespace['axes']
        for chain_index in range(2):
            np.testing.assert_array_equal(axes[chain_index + 1].lines[0].get_ydata(), count_chains[:, chain_index])
        assert 'Highest retained posterior, chain 1' in axes[0].get_legend_handles_labels()[1]
    finally:
        plt.close(namespace['fig'])


@pytest.mark.parametrize('profile', ['voig', 'flarfred'])
def test_synthetic_line_model_preserves_configuration(synthetic_line_model, profile):
    edges = np.linspace(1., 2., 17)
    limits = {'flux': (10., 100.), 'width': (0.1, 0.2)}
    config = synthetic_line_model(edges, profile=profile, limits=limits)
    assert config['binsenerfull'] is edges and config['limtparaelem'] is limits
    assert {key: value for key, value in config.items() if key not in ('binsenerfull', 'limtparaelem', 'dictfitt')} == {
        'typeexpr': 'fire', 'typedata': 'inpt', 'strgexprsbrt': 'sbrt.fits', 'typeexpo': 'file',
        'strgexpo': 'expo.fits', 'spectype': [profile], 'spatdisttype': ['line'],
        'typeelem': ['lghtlinevoig'], 'maxmgangdata': 1e-4, 'anlytype': 'spec', 'fittminmnumbelempop0': 0,
    }
    fitted = config['dictfitt']
    assert fitted['typeelem'] == ['lghtlinevoig'] and fitted['spectype'] == [profile]
    assert fitted['listnamediff'] == ['back0000']
    np.testing.assert_array_equal(fitted['sbrtbacknorm'][0], np.full((16, 1, 1), 1000.))
    other = synthetic_line_model(edges)
    assert other['limtparaelem'] == {'flux': (1e3, 1e6), 'sigm': (20., 200.), 'gamm': (1., 50.)}
    assert other['dictfitt'] is not fitted and other['dictfitt']['sbrtbacknorm'][0] is not fitted['sbrtbacknorm'][0]


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_synthetic_spectrum_fixture_preserves_supplied_arrays(tmp_path, synthetic_spectrum, dtype):
    edges = np.array([1., 1.2, 1.5, 2.], dtype=dtype)
    counts = np.array([1000., 1800., 1200.], dtype=dtype)
    original_edges, original_counts = edges.copy(), counts.copy()
    actual_edges, actual_counts = synthetic_spectrum('supplied', edges=edges, counts=counts)
    assert actual_edges is edges and actual_counts is counts
    for name, expected in (('sbrt.fits', counts[:, None, None, None].astype(float)),
                           ('expo.fits', (1. / np.diff(edges))[:, None, None])):
        path = tmp_path / 'supplied' / 'data' / 'inpt' / name
        print(f'Reading from {path}...')
        np.testing.assert_array_equal(astropy.io.fits.getdata(path), expected)
    np.testing.assert_array_equal(edges, original_edges)
    np.testing.assert_array_equal(counts, original_counts)


@pytest.mark.parametrize('overwrite', [False, True])
def test_synthetic_spectrum_fixture_preserves_supplied_exposure(tmp_path, synthetic_spectrum, monkeypatch, overwrite):
    from unittest.mock import Mock

    edges = 1. + np.arange(81) * 0.1
    counts = np.arange(80, dtype=float)
    exposure = np.full(80, 10.)
    assert np.any(exposure != 1. / np.diff(edges))
    originals = [values.copy() for values in (edges, counts, exposure)]
    writer = Mock(wraps=astropy.io.fits.writeto)
    monkeypatch.setattr(astropy.io.fits, 'writeto', writer)
    actual_edges, actual_counts = synthetic_spectrum('exposure', edges=edges, counts=counts,
                                                      exposure=exposure, overwrite=overwrite)
    assert actual_edges is edges and actual_counts is counts
    assert writer.call_count == 2
    assert all(call.kwargs == ({'overwrite': True} if overwrite else {}) for call in writer.call_args_list)
    for name, expected in (('sbrt.fits', counts[:, None, None, None]),
                           ('expo.fits', exposure[:, None, None])):
        path = tmp_path / 'exposure' / 'data' / 'inpt' / name
        print(f'Reading from {path}...')
        np.testing.assert_array_equal(astropy.io.fits.getdata(path), expected)
    for values, original in zip((edges, counts, exposure), originals):
        np.testing.assert_array_equal(values, original)


@pytest.mark.parametrize('edge_count', [17, 41])
def test_synthetic_spectrum_fixture_preserves_inputs(tmp_path, synthetic_spectrum, edge_count):
    edges, counts = synthetic_spectrum('fixture', edge_count=edge_count)
    expected_edges = np.linspace(1.8e5, 1.82e5, edge_count)
    centers = 0.5 * (expected_edges[1:] + expected_edges[:-1])
    expected_counts = np.round(1000. + 800. * np.exp(-0.5 * ((centers - 1.81e5) / 60.)**2))
    neural_counts = np.rint(1000. + 800. * np.exp(-0.5 * ((centers - 1.81e5) / 60.)**2))
    np.testing.assert_array_equal(edges, expected_edges)
    np.testing.assert_array_equal(counts, expected_counts)
    np.testing.assert_array_equal(counts, neural_counts)
    for name, expected in (('sbrt.fits', expected_counts[:, None, None, None].astype(float)),
                           ('expo.fits', (1. / np.diff(expected_edges))[:, None, None])):
        path = tmp_path / 'fixture' / 'data' / 'inpt' / name
        print(f'Reading from {path}...')
        np.testing.assert_array_equal(astropy.io.fits.getdata(path), expected)


def test_observed_spectrum_uses_input_counts_bins_and_continuum_template(tmp_path, synthetic_spectrum, synthetic_line_model):
    edges, counts = synthetic_spectrum('observed_spectrum')

    sampling.sample(
        **synthetic_line_model(edges), fittmaxmnumbelempop0=3,
        inittype='rand', numbswep=400, numbsamp=40, boolmakeplot=False, boolmakeplotinit=False,
        booldiag=False, typeverb=0, pathbase=str(tmp_path / 'observed_spectrum'), strgcnfg='observed_spectrum',
    )

    path_outp = tmp_path / 'observed_spectrum' / 'data' / 'outp' / 'observed_spectrum'
    with h5py.File(path_outp / 'gdatinit.h5', 'r') as file:
        np.testing.assert_allclose(file['cntpdata'][()].ravel(), counts)
    with h5py.File(path_outp / 'gdatfinlpost.h5', 'r') as file:
        background = file['listpostcntpback0000'][()]
        llik = file['listpostlliktotl'][()]
    # the continuum template enters the model with its input normalization
    np.testing.assert_allclose(background[-1].ravel(), 1000., rtol=1e-6)
    assert np.all(np.isfinite(llik))


def test_proposal_candidate_animation_receives_spectral_model(tmp_path, monkeypatch, synthetic_spectrum, synthetic_line_model):
    edges, _ = synthetic_spectrum('proposal_spectrum', edge_count=17)
    candidate_models = []
    render_candidate = pcat_main._write_proposal_candidate_frame

    def capture_candidate(gdat, gdatmodi, accepted, path):
        candidate = getattr(gdatmodi.next, 'cntpmodl', None)
        if candidate is not None:
            candidate_models.append(np.asarray(candidate).copy())
        return render_candidate(gdat, gdatmodi, accepted, path)

    monkeypatch.setattr(pcat_main, '_write_proposal_candidate_frame', capture_candidate)
    sampling.sample(
        **synthetic_line_model(edges), fittmaxmnumbelempop0=2,
        inittype='rand', typeseed=3, numbproc=1, numbswep=16, numbburn=4, numbsamp=4,
        numbswepplot=16, boolmakeanimprop=True, boolmakeplot=False, boolmakeplotinit=False,
        booldiag=False, typeverb=0, pathbase=str(tmp_path / 'proposal_spectrum'),
        strgcnfg='proposal_spectrum',
    )

    assert candidate_models
    assert all(model.shape == (edges.size - 1, 1, 1) for model in candidate_models)
    candidate_frames = list(
        (tmp_path / 'proposal_spectrum' / 'visuals' / 'post' / 'fram').glob(
            'proposal_candidates_swep*.png'
        )
    )
    assert len(candidate_frames) == 16
