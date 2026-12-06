import numpy as np
from types import SimpleNamespace

import pytest
from scipy.integrate import trapezoid

from pcat.main import PointSpreadFunction, retr_indxswepanim
from pcat.plotting import animation_phase_label, animation_phase_labels, animation_states
from pcat.roman_lens import RomanLensConfig, render_lens


def test_animation_schedule_spends_one_third_in_burn_in_from_the_initial_state():
    sweeps = retr_indxswepanim(3000, 1000, 24)
    assert sweeps[0] == 0 and sweeps[-1] == 2999
    assert np.sum(sweeps < 1000) == 8 and np.sum(sweeps >= 1000) == 16
    assert retr_indxswepanim(3000, 1000, None).size == 0
    with pytest.raises(ValueError):
        retr_indxswepanim(3000, 1000, 1)


def test_generic_run_records_snapshots_from_a_prior_draw(tmp_path):
    from pcat.fixed import sample_fixed_chains

    chain, _, state = sample_fixed_chains(
        None, lambda values, data: -0.5 * np.sum((np.asarray(values) / 0.1) ** 2), None,
        ("x", "y"), ("self", "self"), (-5.0, -5.0), (5.0, 5.0), None, None, None,
        2, 300, 150, pathbase=str(tmp_path), typeverb=-1, numbframanim=9, return_state=True,
    )
    snapshots = animation_states(state)
    assert [snapshot["cntrswep"] for snapshot in snapshots][0] == 0
    assert sum(snapshot["boolburn"] for snapshot in snapshots) == 3
    # the run starts from a prior draw, far from the narrow posterior in most draws, and ends near it
    assert np.max(np.abs(snapshots[-1]["paragenrscalfull"][:2])) < 0.5
    assert animation_phase_label(snapshots[0]) == "Initial random draw from the prior"
    assert animation_phase_label(snapshots[-1]).startswith("Posterior sample")


def test_animation_phase_labels_reserve_width_for_every_frame():
    snapshots = [
        {"cntrswep": 0, "boolburn": True},
        {"cntrswep": 950, "boolburn": True},
        {"cntrswep": 1000, "boolburn": False},
    ]

    labels = animation_phase_labels(snapshots)

    assert len({len(label) for label in labels}) == 1
    assert labels[0].rstrip() == "Initial random draw from the prior"
    assert labels[1].rstrip() == "Burn-in, sweep 950"
    assert labels[2].rstrip() == "Posterior sample, sweep 1,000"


def test_animation_phase_titles_keep_the_same_rendered_geometry():
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure()
    canvas = FigureCanvasAgg(figure)
    axis = figure.subplots()
    bounds = []
    for phase_label in animation_phase_labels((
        {"cntrswep": 0, "boolburn": True},
        {"cntrswep": 9, "boolburn": True},
        {"cntrswep": 10000, "boolburn": False},
    )):
        title = axis.set_title(phase_label, loc="left", fontfamily="monospace")
        canvas.draw()
        assert title.get_ha() == "left"
        assert title.get_fontfamily() == ["monospace"]
        bounds.append(title.get_window_extent(canvas.get_renderer()).bounds)
    np.testing.assert_allclose(bounds, [bounds[0]] * 3)


@pytest.mark.parametrize("example_name", [
    "unbinned_gaussian_mixture", "transit_timing_variations",
    "roman_strong_lens_perturber_catalog", "variable_number_exoplanets_radial_velocity",
    "variable_number_stellar_spots",
])
def test_example_frame_titles_have_fixed_geometry(example_name, tmp_path, monkeypatch):
    import importlib.util
    from pathlib import Path
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from PIL import Image

    source = Path(__file__).resolve().parents[1] / "examples" / example_name / f"{example_name}.py"
    specification = importlib.util.spec_from_file_location("animation_title_" + example_name, source)
    example = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(example)
    snapshots = [
        {"cntrswep": sweep, "boolburn": burn, "numbelem": [count],
         "paragenrscalfull": np.array([0.1, 0.2, 0.3, 0.4]),
         "cntpmodl": np.full((4, 1, 1), 1000.0),
         "dictelem": [{name: np.ones(count) for name in ("elin", "flux", "ecce", "argp", "phas")}]}
        for sweep, burn, count in ((0, True, 1), (9, True, 9), (10000, False, 100))
    ]
    posterior = SimpleNamespace(listanimstate=snapshots)
    bounds = []
    original_savefig = Figure.savefig

    def capture_frame(figure, output, **kwargs):
        canvas = FigureCanvasAgg(figure)
        canvas.draw()
        title = figure.axes[0]._left_title
        assert title.get_text()
        assert title.get_ha() == "left"
        assert title.get_fontfamily() == ["monospace"]
        bounds.append(title.get_window_extent(canvas.get_renderer()).bounds)
        original_savefig(figure, output, **kwargs)

    monkeypatch.setattr(Figure, "savefig", capture_frame)
    if example_name == "unbinned_gaussian_mixture":
        paths = example.render_posterior_frames(np.array([[0.0, 0.0], [1.0, 1.0]]), snapshots, tmp_path)
    elif example_name == "transit_timing_variations":
        monkeypatch.setattr(example, "ROOT", tmp_path)
        paths = example.render_ttv_posterior_frames(example.simulate_transits(), snapshots, "title_test")
    elif example_name == "roman_strong_lens_perturber_catalog":
        monkeypatch.setattr(example, "__file__", str(tmp_path / "example.py"))
        (tmp_path / "visuals").mkdir()
        monkeypatch.setattr(example, "run_lens_image_pipeline", lambda *args, **kwargs: SimpleNamespace(posterior=posterior))
        monkeypatch.setattr(example, "render_lens_counts", lambda config, *args: np.full((config.number_side, config.number_side), 1000.0))
        paths = example.render_posterior_lens_frames(smoke=True)
    elif example_name == "variable_number_exoplanets_radial_velocity":
        monkeypatch.setattr(example, "EXAMPLE_PATH", tmp_path)
        monkeypatch.setattr(example, "retr_rvelplan", lambda time, *args: np.ones_like(time))
        paths = example.render_rv_posterior_frames(
            example.TIME_START + np.arange(4.0), np.arange(4.0), np.ones(4),
            np.zeros(4, dtype=int), example.TIME_START, posterior,
        )
    else:
        monkeypatch.setattr(example, "EXAMPLE_PATH", tmp_path)
        paths = example.render_spot_posterior_frames(
            example.TIME_OFFSET_DAYS + np.arange(4.0), np.arange(1000.0, 1004.0), posterior,
        )
    assert len(paths) == len(bounds) == 3
    np.testing.assert_allclose(bounds, [bounds[0]] * 3)
    dimensions = []
    for output in paths:
        with Image.open(output) as image:
            dimensions.append(image.size)
    assert len(set(dimensions)) == 1


def test_animation_states_require_snapshots():
    with pytest.raises(ValueError, match="numbframanim"):
        animation_states(SimpleNamespace())


def test_roman_lens_frames_preserve_history_and_manifest_selects_run(tmp_path, monkeypatch):
    import importlib.util
    import json
    from pathlib import Path
    from pcat.plotting import POSTERIOR_ANIMATION_PANELS, _animation_frame_paths
    from tdpy.serialization import file_sha256

    source = Path(__file__).resolve().parents[1] / 'examples/roman_strong_lens_perturber_catalog/roman_strong_lens_perturber_catalog.py'
    specification = importlib.util.spec_from_file_location('roman_frame_preservation', source)
    example = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(example)
    root = tmp_path / 'roman_strong_lens_perturber_catalog'
    (root / 'visuals').mkdir(parents=True)
    legacy = root / 'visuals/roman_wfi_lensed_posterior_swep000000000.png'
    legacy.write_bytes(b'historical frame')
    old_run = root / 'pcat_runs/roman_wfi_lens_posterior'
    old_run.mkdir(parents=True)
    (old_run / 'state').write_bytes(b'historical state')
    monkeypatch.setattr(example, '__file__', str(root / 'example.py'))
    monkeypatch.setattr(example, 'utc_microsecond_timestamp', lambda: '20261129_123456_123456')
    snapshots = [{'cntrswep': sweep, 'boolburn': sweep == 0,
                  'paragenrscalfull': np.array([1.0 + sweep, 0.0, 0.0])}
                 for sweep in (0, 1)]
    calls = []

    def fake_pipeline(*args, **kwargs):
        calls.append(args[6])
        return SimpleNamespace(posterior=SimpleNamespace(listanimstate=snapshots))

    monkeypatch.setattr(example, 'run_lens_image_pipeline', fake_pipeline)
    monkeypatch.setattr(example, 'render_lens_counts',
                        lambda config, parameters, *args: np.full((config.number_side, config.number_side), 1000.0 + 100 * parameters[0]))
    frames = example.render_posterior_lens_frames(smoke=True)
    manifest = root / 'data/pcat_roman_wfi_lens_frames_20261129_123456_123456.json'
    record = json.loads(manifest.read_text())
    assert calls == [root / 'data/pcat_roman_wfi_lens_run_20261129_123456_123456']
    assert record['native_frame_paths'] == [frame.name for frame in frames]
    assert all(record['native_frame_sha256'][frame.name] == file_sha256(frame) for frame in frames)
    assert _animation_frame_paths(POSTERIOR_ANIMATION_PANELS[5], tmp_path) == frames
    assert legacy.read_bytes() == b'historical frame'
    assert (old_run / 'state').read_bytes() == b'historical state'
    with pytest.raises(FileExistsError):
        example.render_posterior_lens_frames(smoke=True)
    frames[0].write_bytes(b'tampered')
    with pytest.raises(RuntimeError, match='differs from its recorded provenance'):
        _animation_frame_paths(POSTERIOR_ANIMATION_PANELS[5], tmp_path)


def test_roman_lens_frames_preserve_competing_writer(tmp_path, monkeypatch):
    import importlib.util
    from pathlib import Path
    from matplotlib.figure import Figure

    source = Path(__file__).resolve().parents[1] / 'examples/roman_strong_lens_perturber_catalog/roman_strong_lens_perturber_catalog.py'
    specification = importlib.util.spec_from_file_location('roman_frame_collision', source)
    example = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(example)
    monkeypatch.setattr(example, '__file__', str(tmp_path / 'example.py'))
    monkeypatch.setattr(example, 'utc_microsecond_timestamp', lambda: '20261129_123456_123456')
    snapshot = {'cntrswep': 0, 'boolburn': True, 'paragenrscalfull': np.array([1.0, 0.0, 0.0])}
    monkeypatch.setattr(example, 'run_lens_image_pipeline',
                        lambda *args, **kwargs: SimpleNamespace(posterior=SimpleNamespace(listanimstate=[snapshot, {**snapshot, 'cntrswep': 1}])))
    monkeypatch.setattr(example, 'render_lens_counts',
                        lambda config, *args: np.full((config.number_side, config.number_side), 1000.0))
    output = tmp_path / 'visuals/pcat_roman_wfi_lensed_posterior_20261129_123456_123456_swep000000000.png'

    def competing_save(figure, temporary_path, **kwargs):
        temporary_path.write_bytes(b'partial render')
        output.write_bytes(b'other writer')

    monkeypatch.setattr(Figure, 'savefig', competing_save)
    with pytest.raises(FileExistsError):
        example.render_posterior_lens_frames(smoke=True)
    assert output.read_bytes() == b'other writer'
    assert list(output.parent.iterdir()) == [output]
    assert not list((tmp_path / 'data').glob('*frames*.json'))


def test_unbinned_animation_preserves_previous_frames(tmp_path, monkeypatch):
    from pcat.demo import load_example_namespace

    example = load_example_namespace('unbinned_gaussian_mixture/unbinned_gaussian_mixture.py')
    legacy = tmp_path / 'gmix_events_swep000000000.png'
    legacy.write_bytes(b'legacy frame')
    old_prefixed = tmp_path / 'pcat_gmix_events_swep000000000.png'
    old_prefixed.write_bytes(b'previous frame')
    tags = iter(('20261128_120000_000001', '20261128_120000_000002', '20261128_120000_000002'))
    example['utc_microsecond_timestamp'] = lambda: next(tags)
    snapshots = [{'cntrswep': 0, 'boolburn': True,
                  'paragenrscalfull': np.array([-.5, -.5, .5, .5])}]
    events = np.array([[0., 0.], [1., 1.]])

    first = example['render_posterior_frames'](events, snapshots, tmp_path)
    first_bytes = first[0].read_bytes()
    second = example['render_posterior_frames'](events, snapshots, tmp_path)
    with pytest.raises(FileExistsError, match='Refusing to overwrite'):
        example['render_posterior_frames'](events, snapshots, tmp_path)

    assert first != second and first[0].read_bytes() == first_bytes
    assert first_bytes.startswith(b'\x89PNG') and second[0].read_bytes().startswith(b'\x89PNG')
    assert legacy.read_bytes() == b'legacy frame'
    assert old_prefixed.read_bytes() == b'previous frame'


def test_unbinned_animation_fixed_limits_contain_events_and_components(tmp_path, monkeypatch):
    from matplotlib.figure import Figure
    from pcat.demo import load_example_namespace

    example = load_example_namespace('unbinned_gaussian_mixture/unbinned_gaussian_mixture.py')
    events = np.array([[-2.4, 0.], [1., 1.]])
    snapshots = [
        {'cntrswep': index, 'boolburn': index == 0, 'paragenrscalfull': np.array(centers)}
        for index, centers in enumerate(([1.6, 0., 0., -1.6], [0., 0., .5, .5]))
    ]
    limits = []
    savefig = Figure.savefig

    def capture_figure(figure, output, **kwargs):
        axis = figure.axes[0]
        limits.append((axis.get_xlim(), axis.get_ylim()))
        assert axis.get_xlim()[0] < events[:, 0].min()
        assert axis.get_xlim()[1] > events[:, 0].max()
        assert axis.get_ylim()[0] < events[:, 1].min()
        assert axis.get_ylim()[1] > events[:, 1].max()
        for patch in axis.patches:
            assert axis.get_xlim()[0] < patch.center[0] - patch.radius
            assert axis.get_xlim()[1] > patch.center[0] + patch.radius
            assert axis.get_ylim()[0] < patch.center[1] - patch.radius
            assert axis.get_ylim()[1] > patch.center[1] + patch.radius
        savefig(figure, output, **kwargs)

    monkeypatch.setattr(Figure, 'savefig', capture_figure)
    paths = example['render_posterior_frames'](events, snapshots, tmp_path)
    assert len(paths) == len(limits) == 2
    assert limits[0] == limits[1]


def test_spot_animation_fixed_limits_include_burn_in_models(tmp_path, monkeypatch):
    from matplotlib.figure import Figure
    from pcat.demo import load_example_namespace

    example = load_example_namespace('variable_number_stellar_spots/variable_number_stellar_spots.py')
    example['EXAMPLE_PATH'] = tmp_path
    time = example['TIME_OFFSET_DAYS'] + np.arange(4.)
    observed = np.array([1000., 1002., 1004., 1006.])
    models = [np.array([500., 1000., 1500., 1000.]), observed + 1.]
    snapshots = [
        {'cntrswep': index, 'boolburn': index == 0, 'numbelem': [1],
         'cntpmodl': model[:, None, None]}
        for index, model in enumerate(models)
    ]
    limits = []
    original_savefig = Figure.savefig

    def capture_frame(figure, output, **kwargs):
        model_axis, residual_axis = figure.axes
        limits.append((model_axis.get_ylim(), residual_axis.get_ylim()))
        assert model_axis.get_ylim()[0] <= np.min(observed)
        assert model_axis.get_ylim()[1] >= np.max(observed)
        for model in models:
            assert model_axis.get_ylim()[0] <= np.min(model)
            assert model_axis.get_ylim()[1] >= np.max(model)
            assert residual_axis.get_ylim()[0] <= np.min(observed - model)
            assert residual_axis.get_ylim()[1] >= np.max(observed - model)
        return original_savefig(figure, output, **kwargs)

    monkeypatch.setattr(Figure, 'savefig', capture_frame)
    frames = example['render_spot_posterior_frames'](time, observed, SimpleNamespace(listanimstate=snapshots))

    assert len(frames) == len(limits) == 2
    assert limits[0] == limits[1]


def test_rv_animation_limits_contain_models_and_measurement_errors(tmp_path, monkeypatch):
    from matplotlib.figure import Figure
    from pcat.demo import load_example_namespace

    example = load_example_namespace(
        'variable_number_exoplanets_radial_velocity/variable_number_exoplanets_radial_velocity.py'
    )
    example['EXAMPLE_PATH'] = tmp_path
    example['retr_rvelplan'] = lambda times, catalog, reference: np.full_like(times, catalog[0, 1])
    snapshots = [
        {'cntrswep': index, 'boolburn': index == 0, 'numbelem': [1],
         'dictelem': [{'elin': np.array([3.]), 'flux': np.array([amplitude]),
                       'ecce': np.zeros(1), 'argp': np.zeros(1), 'phas': np.zeros(1)}]}
        for index, amplitude in enumerate((50., 1.))
    ]
    limits = []
    savefig = Figure.savefig

    def capture_figure(figure, output, **kwargs):
        axis = figure.axes[0]
        limits.append(axis.get_ylim())
        assert np.min(axis.lines[1].get_ydata()) >= limits[-1][0]
        assert np.max(axis.lines[1].get_ydata()) <= limits[-1][1]
        for segment in axis.collections[0].get_segments():
            assert np.min(segment[:, 1]) >= limits[-1][0]
            assert np.max(segment[:, 1]) <= limits[-1][1]
        savefig(figure, output, **kwargs)

    monkeypatch.setattr(Figure, 'savefig', capture_figure)
    time = example['TIME_START'] + np.arange(4.)
    radial_velocity = np.full(4, example['OFFSET_INSTRUMENTS'][0])
    paths = example['render_rv_posterior_frames'](
        time, radial_velocity, np.ones(4), np.zeros(4, dtype=int), time[0],
        SimpleNamespace(listanimstate=snapshots),
    )

    assert len(paths) == len(snapshots)
    assert limits[0] == limits[1]


@pytest.mark.parametrize("profile, parameters", [
    ("singgaus", [0.01]),
    ("singking", [0.01, 2.5]),
    ("doubking", [0.01, 2.5, 0.03, 2.2, 0.8]),
])
def test_point_spread_functions_integrate_to_one(profile, parameters, monkeypatch):
    monkeypatch.delattr(np, 'trapz', raising=False)
    state = SimpleNamespace(numbener=1, numbdqlt=1, typeexpr="chan", indxenerincl=None, indxdqltincl=None)
    angle = np.linspace(0.0, 2.0, 200001)  # [rad]
    density = PointSpreadFunction(state, parameters, profile)(angle)[0, :, 0]  # [sr^-1]
    assert trapezoid(2 * np.pi * angle * density, angle) == pytest.approx(1.0, rel=2e-3)


def test_lens_image_has_no_central_image_and_conserves_counts():
    config = RomanLensConfig()
    image = render_lens(config, 0.9, 0.0, 0.0, 0.09, 0.8, 0.35)
    center = config.number_side // 2
    # a singular isothermal sphere has no central image of a source behind it
    assert image[center, center] < 1e-3 * image.max()
    assert image.sum() == pytest.approx(config.source_counts, rel=1e-6)
