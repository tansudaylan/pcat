import runpy
from pathlib import Path

import numpy as np
import pytest


SCRIPT = (Path(__file__).resolve().parents[1] / "examples" / "jwst_miri_ngc7027_line_catalog"
          / "jwst_miri_ngc7027_line_catalog.py")


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_line_catalog_uses_shared_four_digit_light_speed(monkeypatch, dtype):
    from types import SimpleNamespace
    from unittest.mock import Mock
    import matplotlib.pyplot as plt
    from tdpy.physical_constants import four_digit_light_speed_m_s

    example = runpy.run_path(str(SCRIPT))
    namespace = example['plot_line_catalog'].__globals__
    assert namespace['four_digit_light_speed_m_s'] is four_digit_light_speed_m_s
    shared = Mock(wraps=four_digit_light_speed_m_s)
    monkeypatch.setitem(namespace, 'four_digit_light_speed_m_s', shared)
    monkeypatch.setitem(namespace, 'save_spectral_figure', lambda figure, *args: figure)
    line_flux = np.array([1., 3., 10.], dtype=dtype)
    posterior = SimpleNamespace(listpostdictelem=[[{'elin': np.array([2e5, 1.9e5, 1.8e5]),
                                                    'flux': line_flux}]])
    figure = example['plot_line_catalog'](np.array([5., 6.]), np.array([1., 2.]),
                                          posterior, 'png', 'black')
    try:
        actual = np.asarray(figure.axes[1].collections[0].get_offsets()[:, 1])
        np.testing.assert_array_equal(actual, line_flux * 1e-26 * 2.998e8)
        shared.assert_called_once_with()
    finally:
        plt.close(figure)


@pytest.mark.parametrize('arguments', [['--help'], ['--time-tag', '20261125_123457', '--help']])
def test_spectral_cli_uses_shared_default_timestamp(monkeypatch, arguments):
    import sys
    from unittest.mock import Mock
    from tdpy.paths import utc_second_timestamp

    example = runpy.run_path(str(SCRIPT))
    namespace = example['main'].__globals__
    assert namespace['utc_second_timestamp'] is utc_second_timestamp
    shared = Mock(return_value='20261125_123456')
    monkeypatch.setitem(namespace, 'utc_second_timestamp', shared)
    monkeypatch.setattr(sys, 'argv', [str(SCRIPT), *arguments])
    with pytest.raises(SystemExit) as result:
        example['main']()
    assert result.value.code == 0
    shared.assert_called_once_with()


@pytest.mark.parametrize('tag', ['', 'bad', '20260230_120000', '20261125_12345'])
def test_spectral_cli_preserves_invalid_explicit_tag_errors(monkeypatch, tag):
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


def test_module_description_matches_the_continuum_template():
    import ast

    description = ast.get_docstring(ast.parse(SCRIPT.read_text(encoding='utf-8')))
    assert 'continuum template estimated from the spectrum' in description
    assert 'amplitude is a free parameter' not in description


def test_jwst_sampler_reuses_arcseconds_conversion(tmp_path, monkeypatch):
    from unittest.mock import Mock
    from pcat import sampling
    from tdpy.angles import arcseconds_to_radians

    example = runpy.run_path(str(SCRIPT))
    namespace = example['run_pcat'].__globals__
    shared = Mock(wraps=arcseconds_to_radians)
    sampler = Mock(return_value='result')
    monkeypatch.setitem(namespace, 'EXAMPLE_PATH', tmp_path)
    monkeypatch.setitem(namespace, 'arcseconds_to_radians', shared)
    monkeypatch.setattr(sampling, 'sample', sampler)
    result = example['run_pcat'](np.array([1., 2.]), np.ones((1, 1, 1)), 100)
    assert result == 'result'
    assert sampler.call_args.kwargs['maxmgangdata'] == 100.0 / (3600.0 * 180.0 / np.pi)
    assert sampler.call_args.kwargs['numbframanim'] == 24
    shared.assert_called_once_with(100.0)


def test_current_jwst_example_samples_cached_observation_offline(tmp_path):
    import hashlib
    from astropy.io import fits
    from PIL import Image
    from pcat.demo import load_example_namespace
    from pcat.main import readfile
    from pcat.plotting import animation_states

    example = load_example_namespace('jwst_miri_ngc7027_line_catalog/jwst_miri_ngc7027_line_catalog.py')
    source = example['PATH_INPT'] / example['NAME_X1D']
    if not source.is_file():
        pytest.skip('cached public JWST spectrum is unavailable')
    original_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    header = fits.getheader(source)
    assert (header['TELESCOP'], header['INSTRUME'], header['PROGRAM'], header['TARGNAME']) == (
        'JWST', 'MIRI', '01523', 'NGC 7027')
    wavelength, flux, error = example['read_spectrum']()
    continuum = example['estimate_continuum'](flux, error)
    example['EXAMPLE_PATH'] = tmp_path
    example['RUN_NAME'] = 'jwst_observation_smoke'
    example['PATH_INPT'] = Path(example['retr_pathrun'](tmp_path, example['RUN_NAME'])) / 'data' / 'inpt'
    edges, template = example['write_pcat_inputs'](wavelength, flux, error, continuum)
    state = example['run_pcat'](edges, template, 100, number_chains=1)
    plot_dir = Path(example['retr_pathrun'](tmp_path, example['RUN_NAME'])) / 'visuals' / 'post' / 'finl' / 'varbscal'
    trace_dir = plot_dir / 'trac'
    hist_dir = plot_dir / 'hist'
    trace_files = {file.name.replace('_post_trac_', '_post_hist_')
                   for file in trace_dir.glob('*_post_trac_jwst_observation_smoke.png')}
    hist_files = {file.name for file in hist_dir.glob('*_post_hist_jwst_observation_smoke.png')}
    assert trace_files and trace_files == hist_files
    posterior = readfile(state.pathoutpcnfg + 'gdatfinlpost')
    assert len(wavelength) == 294
    assert np.asarray(posterior.cntpdata).shape == (294, 1, 1)
    assert len(posterior.listpostdictelem) > 0
    assert np.isfinite(np.asarray(posterior.listpostlpostotl)).all()
    snapshots = animation_states(posterior)
    assert len(snapshots) == 24
    assert snapshots[0]['cntrswep'] == 0
    assert sum(snapshot['boolburn'] for snapshot in snapshots) == 8
    assert all(not snapshot['boolburn'] for snapshot in snapshots[8:])
    frames = example['render_spectrum_fit_frames'](wavelength, flux, error, continuum, posterior)
    assert len(frames) == len(snapshots)
    assert [int(frame.stem.rsplit('swep', 1)[-1]) for frame in frames] == [
        snapshot['cntrswep'] for snapshot in snapshots
    ]
    sizes = []
    for frame in frames:
        with Image.open(frame) as image:
            sizes.append(image.size)
    assert len(set(sizes)) == 1
    assert hashlib.sha256(source.read_bytes()).hexdigest() == original_hash


@pytest.mark.parametrize('field', ['wavelength', 'flux', 'error', 'continuum'])
@pytest.mark.parametrize('kind', ['masked', 'complex'])
def test_jwst_input_writer_rejects_masked_or_complex_before_writing(tmp_path, field, kind):
    from pcat.demo import load_example_namespace

    example = load_example_namespace('jwst_miri_ngc7027_line_catalog/jwst_miri_ngc7027_line_catalog.py')
    example['PATH_INPT'] = tmp_path / 'inputs'
    inputs = {'wavelength': np.array([5.3, 5.4, 5.5]), 'flux': np.array([2., 3., 4.]),
              'error': np.array([.1, .2, .3]), 'continuum': np.array([1., 2., 3.])}
    values = inputs[field]
    inputs[field] = (np.ma.array(values, mask=[True, False, False])
                     if kind == 'masked' else values.astype(complex))
    with pytest.raises(ValueError, match='unmasked and real'):
        example['write_pcat_inputs'](*(inputs[name] for name in ('wavelength', 'flux', 'error', 'continuum')))
    assert not example['PATH_INPT'].exists()


@pytest.mark.parametrize(('workflow', 'invalid_index'),
                         [('writer', index) for index in range(4)]
                         + [('animation', index) for index in range(5)])
@pytest.mark.parametrize('kind', ['masked', 'complex'])
def test_spectral_workflows_share_validation_in_order(tmp_path, monkeypatch, workflow, invalid_index, kind):
    from types import SimpleNamespace
    from unittest.mock import Mock
    from pcat.demo import load_example_namespace
    from tdpy.numerics import has_masked_or_complex_values

    example = load_example_namespace('jwst_miri_ngc7027_line_catalog/jwst_miri_ngc7027_line_catalog.py')
    inputs = [np.array([5.3, 5.4, 5.5]), np.array([2., 3., 4.]),
              np.array([.1, .2, .3]), np.array([1., 2., 3.])]
    if workflow == 'animation':
        inputs.append(np.ones((2, 3, 1, 1)))
    original = inputs[invalid_index]
    inputs[invalid_index] = (np.ma.array(original, mask=np.ones(original.shape, dtype=bool))
                             if kind == 'masked' else original.astype(complex))
    shared = Mock(wraps=has_masked_or_complex_values)
    monkeypatch.setitem(example, 'has_masked_or_complex_values', shared)
    example['PATH_INPT'] = tmp_path / 'inputs'
    example['EXAMPLE_PATH'] = tmp_path
    message = ('PCAT spectral inputs must be unmasked and real' if workflow == 'writer'
               else 'Spectral animation requires unmasked real inputs')
    with pytest.raises(ValueError, match=message):
        if workflow == 'writer':
            example['write_pcat_inputs'](*inputs)
        else:
            example['render_spectrum_fit_frames'](*inputs[:4], SimpleNamespace(listpostcntpmodl=inputs[4]))
    checked = [call.args[0] for call in shared.call_args_list]
    assert len(checked) == invalid_index + 1
    assert all(actual is expected for actual, expected in zip(checked, inputs))
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(('workflow', 'message'), [
    ('writer', 'PCAT spectral inputs must be numeric'),
    ('animation', 'Spectral animation requires numeric inputs'),
])
def test_spectral_workflows_preserve_numeric_conversion_errors(tmp_path, workflow, message):
    from types import SimpleNamespace
    from pcat.demo import load_example_namespace

    example = load_example_namespace('jwst_miri_ngc7027_line_catalog/jwst_miri_ngc7027_line_catalog.py')
    example['PATH_INPT'] = tmp_path / 'inputs'
    example['EXAMPLE_PATH'] = tmp_path
    inputs = ([5.3, 5.4, 5.5], [2., 'bad', 4.], [.1, .2, .3], [1., 2., 3.])
    with pytest.raises(ValueError, match=message) as exception:
        if workflow == 'writer':
            example['write_pcat_inputs'](*inputs)
        else:
            example['render_spectrum_fit_frames'](*inputs, SimpleNamespace(listpostcntpmodl=np.ones((2, 3, 1, 1))))
    assert isinstance(exception.value.__cause__, ValueError)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize('wavelength', [[5.3, 5.3, 5.5], [5.4, 5.3, 5.5],
                                       [0., 5.3, 5.5], [5.3, np.nan, 5.5], [.1, 1., 2.]])
def test_jwst_input_writer_rejects_invalid_wavelengths_before_writing(tmp_path, wavelength):
    from pcat.demo import load_example_namespace

    example = load_example_namespace('jwst_miri_ngc7027_line_catalog/jwst_miri_ngc7027_line_catalog.py')
    example['PATH_INPT'] = tmp_path / 'inputs'
    with pytest.raises(ValueError, match='wavelength'):
        example['write_pcat_inputs'](wavelength, [2., 3., 4.], [.1, .2, .3], [1., 2., 3.])
    assert not example['PATH_INPT'].exists()


def test_jwst_input_writer_rejects_misaligned_arrays_before_writing(tmp_path):
    from pcat.demo import load_example_namespace

    example = load_example_namespace('jwst_miri_ngc7027_line_catalog/jwst_miri_ngc7027_line_catalog.py')
    example['PATH_INPT'] = tmp_path / 'inputs'
    with pytest.raises(ValueError, match='aligned'):
        example['write_pcat_inputs']([5.3, 5.4, 5.5], [2., 3.], [.1, .2, .3], [1., 2., 3.])
    assert not example['PATH_INPT'].exists()


def test_jwst_input_writer_preserves_fully_unmasked_values(tmp_path):
    from astropy.io import fits
    from pcat.demo import load_example_namespace

    example = load_example_namespace('jwst_miri_ngc7027_line_catalog/jwst_miri_ngc7027_line_catalog.py')
    inputs = [np.array(values) for values in ([5.3, 5.4, 5.5], [2., 3., 4.],
                                              [.1, .2, .3], [1., 2., 3.])]
    unmasked = [np.ma.array(values, mask=False) for values in inputs]
    example['PATH_INPT'] = tmp_path / 'ordinary'
    expected = example['write_pcat_inputs'](*inputs)
    example['PATH_INPT'] = tmp_path / 'unmasked'
    actual = example['write_pcat_inputs'](*unmasked)
    for value, reference in zip(actual, expected):
        np.testing.assert_array_equal(value, reference)
    for name in ('sbrt.fits', 'expo.fits'):
        np.testing.assert_array_equal(fits.getdata(tmp_path / 'ordinary' / name),
                                      fits.getdata(tmp_path / 'unmasked' / name))
    for value, reference in zip(unmasked, inputs):
        assert not np.ma.is_masked(value)
        np.testing.assert_array_equal(value, reference)


def test_jwst_uncertainty_paths_reuse_pairwise_quadrature(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock
    import astropy.io.fits
    import matplotlib.pyplot as plt
    from matplotlib.figure import Figure
    from tdpy.numerics import arithmetic_midpoint, quadrature_pair
    from tdpy.statistics import has_nonpositive_adjacent_difference

    example = runpy.run_path(str(SCRIPT))
    namespace = example['estimate_continuum'].__globals__
    assert namespace['quadrature_pair'] is quadrature_pair
    assert namespace['arithmetic_midpoint'] is arithmetic_midpoint
    assert namespace['has_nonpositive_adjacent_difference'] is has_nonpositive_adjacent_difference
    shared = Mock(wraps=quadrature_pair)
    midpoint = Mock(wraps=arithmetic_midpoint)
    order_check = Mock(wraps=has_nonpositive_adjacent_difference)
    monkeypatch.setitem(namespace, 'quadrature_pair', shared)
    monkeypatch.setitem(namespace, 'arithmetic_midpoint', midpoint)
    monkeypatch.setitem(namespace, 'has_nonpositive_adjacent_difference', order_check)
    monkeypatch.setitem(namespace, 'EXAMPLE_PATH', tmp_path)
    monkeypatch.setitem(namespace, 'PATH_INPT', tmp_path / 'inputs')
    monkeypatch.setitem(namespace, 'save_spectral_figure',
                        lambda figure, *args: plt.close(figure))
    monkeypatch.setattr(Figure, 'savefig', lambda *args, **kwargs: None)
    wavelength = np.linspace(5.31, 5.52, 9)  # [micrometer]
    flux = np.linspace(2., 4., 9)  # [Jy]
    error = np.linspace(0.1, 0.3, 9)  # [Jy]
    continuum = np.linspace(2., 3., 9)  # [Jy]
    example['estimate_continuum'](flux, error, halfwidth=1, numbiter=2)
    assert shared.call_count == 2
    edges, template = example['write_pcat_inputs'](wavelength, flux, error, continuum)
    order_check.assert_called_once()
    np.testing.assert_array_equal(order_check.call_args.args[0], wavelength)
    assert shared.call_count == 3
    midpoint.assert_called_once()
    np.testing.assert_array_equal(midpoint.call_args.args[0], wavelength[1:])
    np.testing.assert_array_equal(midpoint.call_args.args[1], wavelength[:-1])
    assert midpoint.call_args.kwargs == {}
    old_edges = np.concatenate(([1.5 * wavelength[0] - 0.5 * wavelength[1]],
                                0.5 * (wavelength[1:] + wavelength[:-1]),
                                [1.5 * wavelength[-1] - 0.5 * wavelength[-2]]))
    np.testing.assert_array_equal(edges, 1e6 / old_edges[::-1])
    sigma = np.sqrt(error[::-1]**2 + (example['FRACTIONAL_ERROR_FLOOR'] * continuum[::-1])**2)
    counts_per_jansky = continuum[::-1] / sigma**2
    expected_exposure = counts_per_jansky / np.diff(edges)
    np.testing.assert_array_equal(astropy.io.fits.getdata(tmp_path / 'inputs/expo.fits')[:, 0, 0], expected_exposure)
    np.testing.assert_array_equal(template[:, 0, 0], continuum[::-1])
    posterior = SimpleNamespace(listpostcntpmodl=np.ones((2, len(wavelength), 1, 1)))
    example['render_spectrum_fit_frames'](wavelength, flux, error, continuum, posterior)
    assert order_check.call_count == 2
    np.testing.assert_array_equal(order_check.call_args.args[0], wavelength)
    assert shared.call_count == 4
    example['plot_spectrum_fit'](wavelength, flux, error, continuum, posterior, 'png', 'black')
    assert shared.call_count == 5
    for call in shared.call_args_list[-2:]:
        np.testing.assert_array_equal(call.args[0], error)
        np.testing.assert_array_equal(call.args[1], example['FRACTIONAL_ERROR_FLOOR'] * continuum)


def test_spectrum_fit_plot_reuses_percentile_triplet(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock
    import matplotlib.pyplot as plt
    from tdpy.statistics import percentile_triplet

    example = runpy.run_path(str(SCRIPT))
    namespace = example['plot_spectrum_fit'].__globals__
    assert namespace['percentile_triplet'] is percentile_triplet
    shared = Mock(wraps=percentile_triplet)
    monkeypatch.setitem(namespace, 'percentile_triplet', shared)
    figures = []
    monkeypatch.setitem(namespace, 'save_spectral_figure', lambda figure, *args: figures.append(figure))
    wavelength = np.array([5.31, 5.41, 5.51])  # [micrometer]
    flux = np.array([2., 3., 4.])  # [Jy]
    error = np.array([0.1, 0.2, 0.3])  # [Jy]
    continuum = np.array([1., 2., 3.])  # [Jy]
    counts = np.array([[10., 20., 30.], [15., 25., 35.], [20., 30., 40.]])  # [count]
    posterior = SimpleNamespace(listpostcntpmodl=counts[:, :, None, None])
    try:
        example['plot_spectrum_fit'](wavelength, flux, error, continuum, posterior, 'png', 'black')
        sigma = np.sqrt(error**2 + (example['FRACTIONAL_ERROR_FLOOR'] * continuum)**2)
        models = counts[:, ::-1] / (continuum / sigma**2)[None, :]
        shared.assert_called_once()
        np.testing.assert_array_equal(shared.call_args.args[0], models)
        assert shared.call_args.kwargs == {'axis': 0}
        median = np.percentile(models, [16., 50., 84.], axis=0)[1]
        np.testing.assert_array_equal(figures[0].axes[0].lines[2].get_ydata(), median)
        np.testing.assert_array_equal(figures[0].axes[1].lines[0].get_ydata(), (flux - median) / sigma)
    finally:
        for figure in figures:
            plt.close(figure)


@pytest.mark.parametrize("legacy", [False, True])
def test_jwst_sampling_preserves_existing_native_and_legacy_outputs(tmp_path, legacy):
    example = runpy.run_path(str(SCRIPT))
    run = example["run_pcat"]
    run.__globals__["EXAMPLE_PATH"] = tmp_path
    run.__globals__["RUN_NAME"] = "jwst_test"
    root = Path(example["retr_pathrun"](tmp_path, "jwst_test"))
    cache = tmp_path / "data/outp/jwst_test" if legacy else root / "data/outp"
    cache.mkdir(parents=True)
    marker = cache / "preserve.txt"
    marker.write_text("existing posterior")
    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        run(np.array([1.0, 2.0]), np.ones((1, 1, 1)), 300)
    assert marker.read_text() == "existing posterior"


def test_jwst_main_rejects_existing_run_before_loading_or_writing_inputs(tmp_path, monkeypatch):
    import sys

    example = runpy.run_path(str(SCRIPT))
    namespace = example["main"].__globals__
    namespace["EXAMPLE_PATH"] = tmp_path
    namespace["read_spectrum"] = lambda: pytest.fail("must refuse before accessing input data")
    root = Path(example["retr_pathrun"](tmp_path, "existing"))
    (root / "data/outp").mkdir(parents=True)
    monkeypatch.setattr(sys, "argv", [str(SCRIPT), "--run-name", "existing"])
    with pytest.raises(FileExistsError):
        namespace["main"]()


def test_jwst_plot_refuses_to_overwrite_existing_file(tmp_path):
    from matplotlib.figure import Figure

    example = runpy.run_path(str(SCRIPT))
    example["save_spectral_figure"].__globals__["EXAMPLE_PATH"] = tmp_path
    figure = Figure()
    path = example["save_spectral_figure"](figure, "jwst_test", "png", "20261025_120000")
    before = path.read_bytes()
    with pytest.raises(FileExistsError):
        example["save_spectral_figure"](figure, "jwst_test", "png", "20261025_120000")
    assert path.read_bytes() == before


def test_jwst_replot_never_rewrites_sampling_inputs(tmp_path, monkeypatch):
    import hashlib
    import json
    import sys
    from types import SimpleNamespace
    from unittest.mock import Mock
    from tdpy.paths import validate_roundtrip_second_timestamp
    from tdpy.serialization import file_sha256
    from tdpy.verbosity import print

    example = runpy.run_path(str(SCRIPT))
    namespace = example["main"].__globals__
    validator = Mock(wraps=validate_roundtrip_second_timestamp)
    monkeypatch.setitem(namespace, 'validate_roundtrip_second_timestamp', validator)
    namespace["EXAMPLE_PATH"] = tmp_path
    namespace["PATH_INPT"] = tmp_path / "data/inpt"
    namespace["PATH_INPT"].mkdir(parents=True)
    source = namespace["PATH_INPT"] / namespace["NAME_X1D"]
    source.write_bytes(b"unchanged cached spectrum")
    namespace["read_spectrum"] = lambda: (np.array([5.3, 5.4]), np.ones(2), np.ones(2))
    namespace["estimate_continuum"] = lambda *arguments: np.ones(2)
    namespace["write_pcat_inputs"] = lambda *arguments: pytest.fail("replot must not write sampling inputs")
    namespace["run_pcat"] = lambda *arguments, **options: pytest.fail("replot must not sample")
    namespace["load_example_posterior"] = lambda *arguments: SimpleNamespace(
        listpostdictelem=[{}], numbswep=1200, numbproc=2,
    )
    namespace["configure_example_style"] = lambda *arguments: "black"
    (tmp_path / "visuals").mkdir()
    histogram = tmp_path / "visuals/histogram.png"
    spectral = tmp_path / "visuals/spectral.png"
    for frame in (histogram, spectral):
        print(f"Writing to {frame}...")
        frame.write_bytes(frame.name.encode())
    namespace["render_line_histogram_frames"] = lambda *arguments: [histogram]
    namespace["render_spectrum_fit_frames"] = lambda *arguments: [spectral]
    assert namespace["file_sha256"] is file_sha256
    shared = Mock(wraps=file_sha256)
    namespace["file_sha256"] = shared
    for name in ("plot_spectrum_fit", "plot_line_catalog", "plot_line_count"):
        namespace[name] = lambda *arguments: tmp_path / "visuals/figure.png"
    monkeypatch.setattr(sys, "argv", [str(SCRIPT), "--skip-sampling", "--time-tag", "20261025_120000"])
    namespace["main"]()
    validator.assert_called_once_with('20261025_120000', error_message='time-tag must use YYYYMMDD_HHMMSS')
    assert source.read_bytes() == b"unchanged cached spectrum"
    assert not (namespace["PATH_INPT"] / "sbrt.fits").exists()
    metadata = json.loads((tmp_path / "data/jwst_miri_ngc7027_run_20261025_120000.json").read_text())
    assert metadata["sweeps_per_chain"] == 1200 and metadata["chains"] == 2
    for key, file_path in (("source_sha256", SCRIPT), ("input_sha256", source)):
        print(f"Reading from {file_path}...")
        assert metadata[key] == hashlib.sha256(file_path.read_bytes()).hexdigest()
    for key, frame in (("histogram_frame_sha256", histogram), ("spectral_frame_sha256", spectral)):
        print(f"Reading from {frame}...")
        assert metadata[key] == {frame.name: hashlib.sha256(frame.read_bytes()).hexdigest()}
    assert shared.call_count == 4


@pytest.mark.parametrize("container", [np.asarray, list, np.ma.asarray,
                                       lambda values: np.asarray(values, dtype=str)])
def test_spectral_frames_show_real_bins_and_exact_model_draws_with_fixed_limits(tmp_path, monkeypatch, container):
    from types import SimpleNamespace
    from unittest.mock import Mock
    from matplotlib.figure import Figure
    from pcat.demo import load_example_namespace
    from tdpy.paths import utc_microsecond_timestamp

    example = load_example_namespace("jwst_miri_ngc7027_line_catalog/jwst_miri_ngc7027_line_catalog.py")
    example["EXAMPLE_PATH"] = tmp_path
    assert example["utc_microsecond_timestamp"] is utc_microsecond_timestamp
    shared_time = Mock(return_value="20261124_120102_000003")
    example["utc_microsecond_timestamp"] = shared_time
    wavelength = np.array([5.31, 5.40, 5.52])
    flux = np.array([2.0, -8.0, 3.0])
    error = np.array([0.1, 0.2, 0.1])
    continuum = np.full(3, 2.0)
    sigma = np.sqrt(error**2 + (example["FRACTIONAL_ERROR_FLOOR"] * continuum)**2)
    models = np.array([[0.0, 7.0, 2.0], [3.0, 9.0, 4.0]])
    posterior = SimpleNamespace(listpostcntpmodl=(models * (continuum / sigma**2))[..., None, None][:, ::-1])
    model_snapshot = posterior.listpostcntpmodl.copy()
    inputs = [container(values) for values in (wavelength, flux, error, continuum)]
    snapshots = [np.asanyarray(values).copy() for values in inputs]
    figures = []
    original_save = Figure.savefig

    def capture(figure, *arguments, **options):
        figures.append(figure)
        return original_save(figure, *arguments, **options)

    monkeypatch.setattr(Figure, "savefig", capture)
    paths = example["render_spectrum_fit_frames"](*inputs, posterior)
    assert len(paths) == len(figures) == 2
    shared_time.assert_called_once_with()
    assert all("20261124_120102_000003" in path.name for path in paths)
    assert all(path.parent == tmp_path / "visuals" and path.is_file() for path in paths)
    for index, figure in enumerate(figures):
        np.testing.assert_array_equal(figure.axes[0].lines[0].get_ydata(), flux)
        np.testing.assert_allclose(figure.axes[0].lines[1].get_ydata(), models[index])
        np.testing.assert_allclose(figure.axes[1].lines[0].get_ydata(), (flux - models[index]) / sigma)
        assert figure.axes[0].lines[0].get_linestyle() == "None"
        assert figure.axes[0].lines[1].get_color() == "#176B87"
    assert figures[0].axes[0].get_ylim() == figures[1].axes[0].get_ylim()
    assert figures[0].axes[1].get_ylim() == figures[1].axes[1].get_ylim()
    for values, snapshot in zip(inputs, snapshots):
        np.testing.assert_array_equal(values, snapshot)
    np.testing.assert_array_equal(posterior.listpostcntpmodl, model_snapshot)


@pytest.mark.parametrize('bad_kind', ['masked', 'complex'])
def test_spectral_frames_reject_invalid_recorded_models_before_output(tmp_path, bad_kind):
    from types import SimpleNamespace
    from pcat.demo import load_example_namespace

    example = load_example_namespace('jwst_miri_ngc7027_line_catalog/jwst_miri_ngc7027_line_catalog.py')
    example['EXAMPLE_PATH'] = tmp_path
    invalid = (np.ma.array(np.ones((3, 1, 1)), mask=[[[True]], [[False]], [[False]]])
               if bad_kind == 'masked' else np.ones((3, 1, 1), dtype=complex))
    snapshots = [
        {'cntrswep': 0, 'boolburn': True, 'cntpmodl': invalid},
        {'cntrswep': 1, 'boolburn': False, 'cntpmodl': np.ones((3, 1, 1))},
    ]
    with pytest.raises(ValueError, match='Spectral'):
        example['render_spectrum_fit_frames'](
            np.array([5.31, 5.40, 5.52]), np.ones(3), np.full(3, .1), np.ones(3),
            SimpleNamespace(listanimstate=snapshots),
        )
    assert not list(tmp_path.iterdir())


def test_spectral_frames_use_recorded_prior_burn_in_and_posterior(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from matplotlib.figure import Figure
    from pcat.demo import load_example_namespace

    example = load_example_namespace("jwst_miri_ngc7027_line_catalog/jwst_miri_ngc7027_line_catalog.py")
    example["EXAMPLE_PATH"] = tmp_path
    wavelength = np.array([5.31, 5.40, 5.52])
    flux = np.array([2., 3., 4.])
    error = np.full(3, 0.1)
    continuum = np.full(3, 2.)
    sigma = np.sqrt(error**2 + (example["FRACTIONAL_ERROR_FLOOR"] * continuum)**2)
    counts_per_jansky = continuum / sigma**2
    expected_models = [np.full(3, value) for value in (8., 6., 4., 2.)]
    snapshots = [
        {"cntrswep": sweep, "boolburn": burn,
         "cntpmodl": (model * counts_per_jansky)[::-1, None, None]}
        for sweep, burn, model in zip((0, 5, 10, 19), (True, True, False, False), expected_models)
    ]
    posterior = SimpleNamespace(listanimstate=snapshots, listpostcntpmodl=np.full((2, 3, 1, 1), 999.))
    figures = []
    savefig = Figure.savefig

    def capture(figure, *arguments, **options):
        figures.append(figure)
        return savefig(figure, *arguments, **options)

    monkeypatch.setattr(Figure, "savefig", capture)
    paths = example["render_spectrum_fit_frames"](wavelength, flux, error, continuum, posterior)
    assert len(paths) == len(figures) == 4
    assert [path.stem.rsplit("swep", 1)[-1] for path in paths] == ["000000000", "000000005", "000000010", "000000019"]
    for figure, model in zip(figures, expected_models):
        np.testing.assert_allclose(figure.axes[0].lines[1].get_ydata(), model)
        assert figure.axes[0].lines[1].get_color() == "#176B87"
        assert figure.axes[0].get_ylim() == figures[0].axes[0].get_ylim()
        assert figure.axes[1].get_ylim() == figures[0].axes[1].get_ylim()
    titles = [figure.axes[0].get_title() for figure in figures]
    assert "Initial random draw from the prior" in titles[0]
    assert "Burn-in, sweep 5" in titles[1]
    assert all("Posterior sample" in title for title in titles[2:])


@pytest.mark.parametrize("field,value", [
    ("wavelength", [5.4, 5.3, 5.5]),
    ("wavelength", [5.3, 5.3, 5.5]),
    ("wavelength", [0.0, 5.3, 5.5]),
    ("wavelength", [5.3, np.nan, 5.5]),
    ("flux", [2.0, np.inf, 3.0]),
    ("flux", [2.0, 3.0]),
    ("flux", [[2.0, 3.0, 4.0]]),
    ("flux", [2.0, "bad", 3.0]),
    ("flux", [2.0, 3.0j, 4.0]),
    ("error", [0.1, 0.0, 0.1]),
    ("error", [0.1, -0.2, 0.1]),
    ("continuum", [2.0, 0.0, 2.0]),
    ("continuum", [2.0, -1.0, 2.0]),
    ("flux", np.ma.array([2.0, 8.0, 3.0], mask=[False, True, False])),
    ("models", np.ma.array(np.ones((2, 3, 1, 1)), mask=True)),
    ("models", np.ones((2, 3, 1, 1), dtype=complex)),
    ("models", np.ones((2, 3))),
    ("models", np.ones((2, 4, 1, 1))),
    ("models", np.ones((1, 3, 1, 1))),
    ("models", np.full((2, 3, 1, 1), np.nan)),
    ("models", -np.ones((2, 3, 1, 1))),
])
def test_spectral_animation_rejects_invalid_inputs_before_creating_outputs(tmp_path, field, value):
    from types import SimpleNamespace
    from pcat.demo import load_example_namespace

    example = load_example_namespace("jwst_miri_ngc7027_line_catalog/jwst_miri_ngc7027_line_catalog.py")
    example["EXAMPLE_PATH"] = tmp_path
    inputs = dict(wavelength=np.array([5.31, 5.40, 5.52]), flux=np.array([2.0, 8.0, 3.0]),
                  error=np.full(3, 0.1), continuum=np.full(3, 2.0), models=np.ones((2, 3, 1, 1)))
    inputs[field] = value
    posterior = SimpleNamespace(listpostcntpmodl=inputs.pop("models"))
    with pytest.raises(ValueError, match="Spectral"):
        example["render_spectrum_fit_frames"](**inputs, posterior=posterior)
    assert not list(tmp_path.iterdir())