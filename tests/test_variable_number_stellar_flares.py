import h5py
import importlib.util
import numpy as np
import pytest
from pathlib import Path
import sys
from types import ModuleType

from pcat import sampling
from pcat.time_series import FLARE_PROFILE_PARAMETERS


def _load_flare_example(monkeypatch):
    script = Path(__file__).resolve().parents[1] / "examples" / "variable_number_stellar_flares" / "variable_number_stellar_flares.py"
    specification = importlib.util.spec_from_file_location("pcat_flare_profile_example", script)
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


def test_flare_sampler_reuses_arcseconds_conversion(monkeypatch):
    from unittest.mock import Mock
    from tdpy.angles import arcseconds_to_radians

    example = _load_flare_example(monkeypatch)
    shared = Mock(wraps=arcseconds_to_radians)
    sampler = Mock(return_value='result')
    monkeypatch.setattr(example, 'arcseconds_to_radians', shared)
    monkeypatch.setattr(example, '_fresh_run_root', lambda name: None)
    monkeypatch.setattr(sampling, 'sample', sampler)
    result = example.run_pcat(np.array([1., 2.]), np.array([1.]), 20, {})
    assert result == 'result'
    assert sampler.call_args.kwargs['maxmgangdata'] == 100.0 / (3600.0 * 180.0 / np.pi)
    shared.assert_called_once_with(100.0)


@pytest.mark.parametrize('foreground', ['black', 'white'])
def test_flare_fit_plot_reuses_percentile_triplet(monkeypatch, foreground):
    from types import SimpleNamespace
    from unittest.mock import Mock
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from tdpy.statistics import percentile_triplet

    example = _load_flare_example(monkeypatch)
    assert example.percentile_triplet is percentile_triplet
    shared = Mock(wraps=percentile_triplet)
    monkeypatch.setattr(example, 'percentile_triplet', shared)
    figures = []
    monkeypatch.setattr(example, 'save_flare_figure', lambda figure, *args: figures.append(figure))
    times = example.TIME_OFFSET_DAYS + np.array([0.1, 0.2, 0.3])  # [day]
    counts = np.array([100., 120., 140.])  # [count]
    models = np.array([[90., 110., 130.], [95., 115., 135.], [105., 125., 145.]])  # [count]
    posterior = SimpleNamespace(listpostcntpmodl=models[:, :, None, None])
    try:
        example.plot_light_curve_fit(times, counts, {'timeflar': [example.TIME_OFFSET_DAYS + 0.15]}, posterior, 'png', foreground)
        shared.assert_called_once()
        np.testing.assert_array_equal(shared.call_args.args[0], models)
        assert shared.call_args.kwargs == {'axis': 0}
        median = np.percentile(models, [16., 50., 84.], axis=0)[1]
        model = next(line for line in figures[0].axes[0].lines if line.get_label() == 'PCAT posterior median model')
        np.testing.assert_array_equal(model.get_ydata(), median)
        np.testing.assert_array_equal(figures[0].axes[1].lines[0].get_ydata(),
                                      (counts - median) / np.sqrt(np.clip(counts, 1., None)))
        for line in (figures[0].axes[0].lines[0], figures[0].axes[1].lines[0]):
            assert line.get_linestyle() == 'None'
            assert line.get_marker() == '.'
            assert line.get_color() == foreground
            np.testing.assert_array_equal(line.get_xdata(), (times - example.TIME_OFFSET_DAYS) * 24.)
        np.testing.assert_array_equal(figures[0].axes[0].lines[0].get_ydata(), counts)
        canvas = FigureCanvasAgg(figures[0])
        canvas.draw()
        legend = figures[0].legends[0]
        assert [text.get_text() for text in legend.get_texts()] == [
            'Simulated counts', 'Injected flare time', '68% posterior interval',
            'PCAT posterior median model', 'Quiescent baseline',
        ]
        assert legend.get_frame().get_alpha() == 1
        assert legend.get_frame().get_boxstyle().__class__.__name__ == 'Round'
        legend_box = legend.get_window_extent()
        assert figures[0].bbox.contains(legend_box.x0, legend_box.y0)
        assert figures[0].bbox.contains(legend_box.x1, legend_box.y1)
        assert not legend_box.overlaps(figures[0].axes[0].get_tightbbox(canvas.get_renderer()))
    finally:
        for figure in figures:
            plt.close(figure)


@pytest.mark.parametrize("seed", [0, 42])
def test_flare_example_reuses_minutes_per_day(monkeypatch, seed):
    from unittest.mock import Mock
    from tdpy.numerics import arithmetic_midpoint
    import tdpy.time_units as time_units

    shared = Mock(wraps=time_units.minutes_per_day)
    monkeypatch.setattr(time_units, "minutes_per_day", shared)
    example = _load_flare_example(monkeypatch)
    shared.assert_called_once_with()
    assert example.MINUTES_PER_DAY == 1440.0
    assert type(example.MINUTES_PER_DAY) is float
    assert example.LIMITS["scalrise"] == (3.0 / 1440.0, 10.0 / 1440.0)
    assert example.LIMITS["scalfall"] == (9.0 / 1440.0, 80.0 / 1440.0)
    assert example.FLARE_WIDTH_BOUNDS["flargauss"]["fwhm"] == (4.0 / 1440.0, 180.0 / 1440.0)
    assert example.FLARE_WIDTH_BOUNDS["flarexpd"]["scalfall"] == (5.0 / 1440.0, 240.0 / 1440.0)
    assert example.FLARE_WIDTH_BOUNDS["flardav"]["fwhm"] == (5.0 / 1440.0, 180.0 / 1440.0)
    actual_rng = np.random.default_rng(seed)
    actual = example.simulate_flare_catalog(actual_rng)
    reference_rng = np.random.default_rng(seed)
    monkeypatch.setattr(example, "MINUTES_PER_DAY", 24.0 * 60.0)
    reference = example.simulate_flare_catalog(reference_rng)
    for key in actual:
        np.testing.assert_array_equal(actual[key], reference[key])
        assert actual[key].dtype == reference[key].dtype
    assert actual_rng.random() == reference_rng.random()
    shared_days = Mock(wraps=time_units.days_to_minutes)
    monkeypatch.setattr(example, "days_to_minutes", shared_days)
    midpoint = Mock(wraps=arithmetic_midpoint)
    monkeypatch.setattr(example, "arithmetic_midpoint", midpoint)
    actual_rng = np.random.default_rng(seed)
    actual_curve = example.simulate_light_curve(actual, actual_rng)
    shared_days.assert_called_once_with(example.DURATION_DAYS, floating_factors=True)
    midpoint.assert_called_once()
    np.testing.assert_array_equal(midpoint.call_args.args[0], actual_curve[0][1:])
    np.testing.assert_array_equal(midpoint.call_args.args[1], actual_curve[0][:-1])
    monkeypatch.setattr(example, "days_to_minutes", lambda days, *, floating_factors: days * 24.0 * 60.0)
    monkeypatch.setattr(example, "arithmetic_midpoint", lambda lower, upper: 0.5 * (lower + upper))
    reference_rng = np.random.default_rng(seed)
    reference_curve = example.simulate_light_curve(reference, reference_rng)
    for value, expected in zip(actual_curve, reference_curve):
        np.testing.assert_array_equal(value, expected)
        assert value.dtype == expected.dtype
    assert actual_rng.random() == reference_rng.random()


@pytest.mark.parametrize("native_layout", [False, True])
def test_flare_example_preserves_existing_run(tmp_path, monkeypatch, native_layout):
    example = _load_flare_example(monkeypatch)
    monkeypatch.setattr(example, "EXAMPLE_PATH", tmp_path)
    cache = (tmp_path / "pcat_runs" / "saved" / "data" / "outp" / "saved"
             if native_layout else tmp_path / "data" / "outp" / "saved")
    cache.mkdir(parents=True)
    marker = cache / "posterior.txt"
    marker.write_text("earlier posterior", encoding="utf-8")
    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        example.run_pcat(np.array([1.0, 2.0]), np.ones(1), 100, {}, run_name="saved")
    assert marker.read_text(encoding="utf-8") == "earlier posterior"


def test_flare_example_forwards_named_run_and_chain_count(tmp_path, monkeypatch):
    example = _load_flare_example(monkeypatch)
    monkeypatch.setattr(example, "EXAMPLE_PATH", tmp_path)
    captured = {}
    monkeypatch.setattr(sampling, "sample", lambda **configuration: captured.update(configuration))
    example.run_pcat(np.array([1.0, 2.0]), np.ones(1), 100, {}, run_name="fresh", number_chains=1)
    assert captured["strgcnfg"] == "fresh"
    assert captured["numbproc"] == 1
    assert captured["probtran"] == 0.5
    assert captured["probspmr"] == captured["probjump"] == 0.3


@pytest.mark.parametrize("chains", [0, -1, 1.5])
def test_flare_example_rejects_invalid_chain_counts(tmp_path, monkeypatch, chains):
    example = _load_flare_example(monkeypatch)
    monkeypatch.setattr(example, "EXAMPLE_PATH", tmp_path)
    with pytest.raises(ValueError, match="positive integer"):
        example.run_pcat(np.array([1.0, 2.0]), np.ones(1), 100, {}, number_chains=chains)


@pytest.mark.parametrize("replay", [False, True])
def test_flare_cli_uses_native_inputs_and_replay_keeps_inputs_untouched(tmp_path, monkeypatch, replay):
    import hashlib
    import json
    from PIL import Image
    from unittest.mock import Mock
    from tdpy.paths import utc_second_timestamp
    from tdpy.serialization import file_sha256

    example = _load_flare_example(monkeypatch)
    assert example.utc_second_timestamp is utc_second_timestamp
    shared = Mock(return_value='20261125_123456')
    monkeypatch.setattr(example, 'utc_second_timestamp', shared)
    assert example.file_sha256 is file_sha256
    shared_hash = Mock(wraps=file_sha256)
    monkeypatch.setattr(example, 'file_sha256', shared_hash)
    arguments = ["flare_example", "--numbswep", "100", "--chains", "1",
                 "--run-name", "chosen", "--output-root", str(tmp_path)]
    if replay:
        arguments.append("--skip-sampling")
    monkeypatch.setattr(sys, "argv", arguments)
    calls = []
    native_inputs = tmp_path / "pcat_runs" / "chosen" / "data" / "inpt"

    def sample(edges, template, sweeps, proposal, profile, **options):
        assert (native_inputs / "sbrt.fits").is_file()
        assert (native_inputs / "expo.fits").is_file()
        assert options == {"run_name": "chosen", "number_chains": 1}
        calls.append("sample")

    def load_posterior(path, **options):
        assert path.endswith("/data/outp/chosen/gdatfinlpost")
        assert options["output_root"] == tmp_path
        calls.append("posterior")
        return object()

    monkeypatch.setattr(example, "run_pcat", sample)
    monkeypatch.setattr(example, "load_example_posterior", load_posterior)
    monkeypatch.setattr(example, "build_birth_proposal", lambda *args: {})
    monkeypatch.setattr(example, "configure_example_style", lambda *args: "black")
    visual_root = tmp_path / "visuals"
    visual_root.mkdir()

    def write_plot(name):
        path = visual_root / f"{name}.png"
        Image.new("RGB", (3, 3), "white").save(path)
        return path

    frame_paths = [write_plot("frame0"), write_plot("frame1")]
    def render_frames(*args, **kwargs):
        assert kwargs == {"require_nonzero_catalog": True}
        return frame_paths

    monkeypatch.setattr(example, "render_flare_posterior_frames", render_frames)
    for name in ("plot_light_curve_fit", "plot_flare_catalog_samples", "plot_flare_count_posterior"):
        monkeypatch.setattr(example, name, lambda *args, name=name: write_plot(name))
    example.main()
    shared.assert_called_once_with()
    assert calls == (["posterior"] if replay else ["sample", "posterior"])
    assert native_inputs.exists() is not replay
    manifests = list((tmp_path / 'data').glob("flare_collage_run_*.json"))
    assert len(manifests) == 1
    record = json.loads(manifests[0].read_text())
    assert record["native_frame_paths"] == [path.name for path in frame_paths]
    assert record["native_frame_sha256"] == {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in frame_paths
    }
    from tdpy.verbosity import print
    source = Path(example.__file__)
    print(f"Reading from {source}...")
    assert record["source_sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
    assert [call.args[0] for call in shared_hash.call_args_list] == [source, *frame_paths]


def test_flare_manifest_uses_shared_streaming_file_hashes(tmp_path, monkeypatch):
    import ast
    import hashlib
    from types import SimpleNamespace
    from unittest.mock import Mock
    from tdpy.serialization import file_sha256
    from tdpy.verbosity import print

    example = _load_flare_example(monkeypatch)
    assert example.file_sha256 is file_sha256
    source = Path(example.__file__)
    print(f'Reading from {source}...')
    tree = ast.parse(source.read_text(), filename=str(source))
    assignment = next(node for node in ast.walk(tree) if isinstance(node, ast.Assign)
                      and any(isinstance(target, ast.Name) and target.id == 'record' for target in node.targets))
    inputs = [tmp_path / 'source.py', tmp_path / 'first.png', tmp_path / 'second.png']
    payloads = [b'synthetic source', b'first frame', b'x' * (1024 * 1024 + 1)]
    for path, content in zip(inputs, payloads):
        print(f'Writing to {path}...')
        path.write_bytes(content)
    shared = Mock(wraps=file_sha256)
    namespace = {'__file__': str(inputs[0]), 'Path': Path, 'file_sha256': shared, 'frames': inputs[1:],
                 'run_name': 'run', 'arguments': SimpleNamespace(time_tag='tag'), 'np': np,
                 'obsvcnts': np.array([1., 2.]), 'figures': []}

    exec(compile(ast.Module(body=[assignment], type_ignores=[]), str(source), 'exec'), namespace)

    record = namespace['record']
    assert record['source_sha256'] == hashlib.sha256(payloads[0]).hexdigest()
    assert record['native_frame_paths'] == [path.name for path in inputs[1:]]
    assert record['native_frame_sha256'] == {path.name: hashlib.sha256(content).hexdigest()
                                              for path, content in zip(inputs[1:], payloads[1:])}
    assert [call.args[0] for call in shared.call_args_list] == inputs
    for path, content in zip(inputs, payloads):
        print(f'Reading from {path}...')
        assert path.read_bytes() == content


def test_flare_cli_keeps_separate_output_and_run_timestamps(tmp_path, monkeypatch):
    from unittest.mock import Mock
    from tdpy.paths import validate_roundtrip_second_timestamp

    example = _load_flare_example(monkeypatch)
    shared = Mock(side_effect=['20261125_123456', '20261125_123457'])
    monkeypatch.setattr(example, 'utc_second_timestamp', shared)
    validator = Mock(wraps=validate_roundtrip_second_timestamp)
    monkeypatch.setattr(example, 'validate_roundtrip_second_timestamp', validator)
    stop = Mock(side_effect=RuntimeError('stop before sampling'))
    monkeypatch.setattr(example, '_fresh_run_root', stop)
    monkeypatch.setattr(sys, 'argv', ['flare_example', '--output-root', str(tmp_path)])
    with pytest.raises(RuntimeError, match='stop before sampling'):
        example.main()
    assert shared.call_count == 2
    validator.assert_called_once_with('20261125_123456', error_message='time-tag must use YYYYMMDD_HHMMSS')
    stop.assert_called_once_with(f'{example.RUN_NAME}_20261125_123457')


@pytest.mark.parametrize('tag', ['', 'bad', '20260230_120000', '20261125_12345'])
def test_flare_cli_preserves_invalid_explicit_tag_errors(monkeypatch, tag):
    from datetime import datetime
    from unittest.mock import Mock
    from tdpy.paths import validate_roundtrip_second_timestamp

    example = _load_flare_example(monkeypatch)
    shared = Mock(return_value='20261125_123456')
    monkeypatch.setattr(example, 'utc_second_timestamp', shared)
    validator = Mock(wraps=validate_roundtrip_second_timestamp)
    monkeypatch.setattr(example, 'validate_roundtrip_second_timestamp', validator)
    monkeypatch.setattr(sys, 'argv', ['flare_example', '--time-tag', tag])
    with pytest.raises(ValueError) as original:
        if datetime.strptime(tag, '%Y%m%d_%H%M%S').strftime('%Y%m%d_%H%M%S') != tag:
            raise ValueError('time-tag must use YYYYMMDD_HHMMSS')
    with pytest.raises(ValueError) as actual:
        example.main()
    assert str(actual.value) == str(original.value)
    validator.assert_called_once_with(tag, error_message='time-tag must use YYYYMMDD_HHMMSS')
    shared.assert_called_once_with()


def test_flare_animation_keeps_changing_text_and_frame_geometry_fixed(tmp_path, monkeypatch):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from PIL import Image
    from unittest.mock import Mock
    from tdpy.paths import utc_microsecond_timestamp

    example = _load_flare_example(monkeypatch)
    assert example.utc_microsecond_timestamp is utc_microsecond_timestamp
    shared = Mock(return_value='20261125_123456_123456')
    monkeypatch.setattr(example, 'utc_microsecond_timestamp', shared)
    monkeypatch.setattr(example, "EXAMPLE_PATH", tmp_path)
    observed = np.array([1000.0, 1020.0, 1010.0])
    meantime = example.TIME_OFFSET_DAYS + np.array([0.1, 0.2, 0.3])
    posterior = ModuleType("flare_animation_fixture")
    posterior.listanimstate = [
        {"cntrswep": sweep, "boolburn": burn, "numbelem": [count],
         "cntpmodl": model[:, None, None]}
        for sweep, burn, count, model in (
            (0, True, 0, np.array([500.0, 1000.0, 1500.0])),
            (9, True, 9, np.array([1000.0, 1010.0, 1000.0])),
            (10000, False, 100, np.array([1000.0, 1020.0, 1010.0])),
        )
    ]
    measurements = []
    limits = []
    original_savefig = Figure.savefig

    def capture_frame(figure, output, **kwargs):
        canvas = FigureCanvasAgg(figure)
        canvas.draw()
        axis = figure.axes[0]
        limits.append((axis.get_xlim(), axis.get_ylim()))
        for snapshot in posterior.listanimstate:
            model = snapshot["cntpmodl"][:, 0, 0]
            assert axis.get_ylim()[0] <= model.min()
            assert axis.get_ylim()[1] >= model.max()
        assert axis.get_ylim()[0] <= observed.min()
        assert axis.get_ylim()[1] >= observed.max()
        title = axis._left_title
        assert title.get_ha() == "left"
        assert title.get_fontfamily() == ["monospace"]
        np.testing.assert_array_equal(axis.lines[0].get_ydata(), observed)
        np.testing.assert_array_equal(
            axis.lines[1].get_ydata(),
            posterior.listanimstate[len(measurements)]["cntpmodl"][:, 0, 0],
        )
        measurements.append((*title.get_window_extent(canvas.get_renderer()).bounds,
                             len(title.get_text()),
                             len(axis.get_legend().get_texts()[1].get_text())))
        original_savefig(figure, output, **kwargs)

    monkeypatch.setattr(Figure, "savefig", capture_frame)
    paths = example.render_flare_posterior_frames(meantime, observed, posterior)
    shared.assert_called_once_with()
    assert all('20261125_123456_123456' in path.name for path in paths)
    assert len(paths) == len(measurements) == 3
    np.testing.assert_allclose(measurements, [measurements[0]] * 3)
    assert limits == [limits[0]] * 3
    dimensions = []
    for output in paths:
        with Image.open(output) as image:
            dimensions.append(image.size)
    assert len(set(dimensions)) == 1


@pytest.mark.parametrize('profile,limits', [
    ('voig', {'flux': (1e1, 1e4), 'sigm': (5e-3, 5e-2), 'gamm': (1e-3, 2e-2)}),
    ('flarfred', {'flux': (1e1, 1e4), 'scalrise': (5e-3, 5e-2), 'scalfall': (5e-3, 8e-2)}),
])
def test_variable_number_stellar_flares_uses_input_counts_bins_and_baseline_template(tmp_path, profile, limits, synthetic_line_model, synthetic_spectrum):
    # a flat quiescent baseline of 1000 counts per bin with one injected burst, on time bins [day]
    edges = 1.0 + np.linspace(0.0, 1.0, 41)
    centers = 0.5 * (edges[1:] + edges[:-1])
    if profile == 'flarfred':
        from pcat.time_series import evaluate_flare_profile
        flare = evaluate_flare_profile(centers, 'flarfred', [800.], [1.5], rise_time=[.02], decay_time=[.04])[:, 0]
    else:
        flare = 800. * np.exp(-0.5 * ((centers - 1.5) / 0.02)**2)
    counts = np.round(1000. + flare)
    synthetic_spectrum('variable_number_stellar_flares', edges=edges, counts=counts)

    sampling.sample(
        **synthetic_line_model(edges, profile=profile, limits=limits), fittmaxmnumbelempop0=3,
        inittype='rand', numbswep=400, numbsamp=40, boolmakeplot=False, boolmakeplotinit=False,
        booldiag=False, typeverb=0, pathbase=str(tmp_path / 'variable_number_stellar_flares'),
        strgcnfg='variable_number_stellar_flares',
    )

    path_outp = tmp_path / 'variable_number_stellar_flares' / 'data' / 'outp' / 'variable_number_stellar_flares'
    with h5py.File(path_outp / 'gdatinit.h5', 'r') as file:
        np.testing.assert_allclose(file['cntpdata'][()].ravel(), counts)
    with h5py.File(path_outp / 'gdatfinlpost.h5', 'r') as file:
        background = file['listpostcntpback0000'][()]
        llik = file['listpostlliktotl'][()]
    # the baseline template enters the model with its input normalization
    np.testing.assert_allclose(background[-1].ravel(), 1000., rtol=1e-6)
    assert np.all(np.isfinite(llik))


@pytest.mark.parametrize('profile', ['flargauss', 'flarexpd', 'flarfred', 'flardav'])
def test_flare_birth_proposal_reuses_unit_midpoints(profile, monkeypatch):
    from unittest.mock import Mock
    from tdpy.grids import unit_interval_midpoints

    example = _load_flare_example(monkeypatch)
    edges = 1.0 + np.linspace(0.0, 0.2, 41)  # [day]
    observed = np.full(edges.size - 1, example.BASELINE_COUNT_RATE)
    observed[15:20] += [10., 80., 200., 80., 10.]
    original_edges, original_observed = edges.copy(), observed.copy()
    assert example.unit_interval_midpoints is unit_interval_midpoints
    monkeypatch.setattr(example, 'unit_interval_midpoints', lambda count: (np.arange(count) + 0.5) / count)
    expected = example.build_birth_proposal(edges, observed, profile)
    shared = Mock(wraps=unit_interval_midpoints)
    monkeypatch.setattr(example, 'unit_interval_midpoints', shared)
    actual = example.build_birth_proposal(edges, observed, profile)
    assert actual.keys() == expected.keys()
    for key in actual:
        if callable(actual[key]):
            assert actual[key] is expected[key]
        else:
            np.testing.assert_equal(actual[key], expected[key])
    np.testing.assert_array_equal(edges, original_edges)
    np.testing.assert_array_equal(observed, original_observed)
    shared.assert_called_once_with(1000)


def test_flare_example_builds_profile_specific_priors_proposals_and_templates(monkeypatch, tmp_path):
    from unittest.mock import Mock
    from tdpy.numerics import arithmetic_midpoint

    example = _load_flare_example(monkeypatch)
    midpoint = Mock(wraps=arithmetic_midpoint)
    monkeypatch.setattr(example, "arithmetic_midpoint", midpoint)
    configurations = []
    monkeypatch.setattr(sampling, "sample", lambda **configuration: configurations.append(configuration))
    monkeypatch.setattr(example, "EXAMPLE_PATH", tmp_path)
    monkeypatch.setattr(example, "RUN_NAME", "flare_profile_options")
    edges = 1.0 + np.linspace(0.0, 0.2, 41)
    observed = np.full(edges.size - 1, example.BASELINE_COUNT_RATE)
    observed[15:20] += np.array([10.0, 80.0, 200.0, 80.0, 10.0])

    for profile, parameters in FLARE_PROFILE_PARAMETERS.items():
        limits, scales = example.flare_profile_configuration(profile)
        proposal = example.build_birth_proposal(edges, observed, profile)
        assert set(limits) == {"flux", *parameters[2:]}
        assert len(scales) == len(parameters)
        assert proposal["numbparapropelem"] == len(parameters)
        assert np.all(np.isfinite(proposal["pdfnposipropelem"]))

        example.run_pcat(edges, np.ones(edges.size - 1), 100, proposal, profile)
        configuration = configurations[-1]
        assert configuration["spectype"] == [profile]
        assert configuration["dictfitt"]["spectype"] == [profile]
        assert configuration["limtparaelem"] == limits
        assert configuration["stdvpropelemfire"] == scales
    assert midpoint.call_count == len(FLARE_PROFILE_PARAMETERS)
    for call in midpoint.call_args_list:
        np.testing.assert_array_equal(call.args[0], edges[1:])
        np.testing.assert_array_equal(call.args[1], edges[:-1])
