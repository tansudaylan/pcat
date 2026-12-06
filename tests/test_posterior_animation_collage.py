from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import pytest

from pcat.demo import load_example_namespace
from pcat.plotting import (
    DEFAULT_POSTERIOR_COLLAGE,
    EXAMPLES_ROOT,
    POSTERIOR_ANIMATION_PANELS,
    _animation_frame_paths,
    _quantize_shared_palette,
    histogram_frame_limits,
    make_image_sequence_animation,
    make_posterior_animation_collage,
    _pad_animation_text,
)


def _write_frame(path: Path, color: str, marker: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.new("RGB", (80, 80), color)
    ImageDraw.Draw(image).ellipse((marker, marker, marker + 20, marker + 20), fill="white")
    image.save(path)


def test_make_collage_combines_posterior_sequences(tmp_path, monkeypatch):
    labels = []
    original_text = ImageDraw.ImageDraw.text

    def capture_text(draw, position, text, *arguments, **options):
        labels.append(text)
        return original_text(draw, position, text, *arguments, **options)

    monkeypatch.setattr(ImageDraw.ImageDraw, "text", capture_text)
    examples_root = tmp_path / "examples"
    for panel_index, panel in enumerate(POSTERIOR_ANIMATION_PANELS):
        if panel.static_image is not None:
            _write_frame(
                examples_root.parent / panel.static_image,
                "#A51C30",
                panel_index * 5,
            )
            continue
        assert panel.pattern is not None
        relative_pattern = Path(panel.pattern)
        frame_root = examples_root / relative_pattern.parent
        stem = relative_pattern.name.replace("*.png", "")
        _write_frame(frame_root / f"{stem}000.png", "#254f5b", panel_index * 5)
        _write_frame(frame_root / f"{stem}001.png", "#b44b35", panel_index * 5 + 10)

    output_path = tmp_path / "collage.gif"
    make_posterior_animation_collage(
        output_path=output_path,
        examples_root=examples_root,
        frame_count=4,
        duration_ms=100,
        panel_size=120,
    )

    with Image.open(output_path) as animation:
        assert animation.n_frames == 4
        assert animation.size == (440, 632)
        assert animation.info["duration"] == 100
        first_frame = animation.convert("RGB")
        assert first_frame.getpixel((160, 268)) == (165, 28, 48)
        assert first_frame.getpixel((20, 86)) != first_frame.getpixel((22, 88))
    assert "PCAT inference examples" in labels
    assert not any("burn-in" in label or "posterior samples" in label for label in labels)


def test_batch_runner_publishes_real_collage_without_replacing_historical_file(tmp_path, monkeypatch):
    import pcat.plotting as plotting
    from examples import run_all_examples as runner

    _write_frame(tmp_path / 'frames' / 'frame000.png', '#254f5b', 5)
    _write_frame(tmp_path / 'frames' / 'frame001.png', '#b44b35', 15)
    historical = tmp_path / 'pcat_posterior_samples.gif'
    historical.write_bytes(b'historical')
    tag = '20261129_120000_abc12345'
    original = plotting.make_posterior_animation_collage

    def render_collage(output_path, examples_root):
        return original(output_path=output_path, examples_root=examples_root,
                        panels=(plotting.PosteriorAnimationPanel('Synthetic', 'frames/*.png'),),
                        frame_count=2, duration_ms=100, panel_size=120)

    monkeypatch.setattr(runner, 'ROOT', tmp_path)
    monkeypatch.setattr(runner, 'utc_random_run_tag', lambda: tag)
    monkeypatch.setattr(runner, 'PIPELINE_EXAMPLES', ())
    monkeypatch.setattr(runner, 'COLLAGE_EXAMPLES', ())
    monkeypatch.setattr(runner, 'UTILITY_EXAMPLES', ())
    monkeypatch.setattr(plotting, 'make_posterior_animation_collage', render_collage)
    runner.main()
    output = tmp_path / f'pcat_posterior_samples_{tag}.gif'
    with Image.open(output) as animation:
        assert animation.n_frames == 2
        assert animation.info['duration'] == 100
    assert historical.read_bytes() == b'historical'
    assert not list(tmp_path.glob('pcat-collage-*'))


def test_collage_rejects_frozen_source_sequence(tmp_path):
    panel = POSTERIOR_ANIMATION_PANELS[0]
    frame_root = tmp_path / Path(panel.pattern).parent
    stem = Path(panel.pattern).name.replace("*.png", "")
    _write_frame(frame_root / f"{stem}000.png", "#254f5b", 5)
    _write_frame(frame_root / f"{stem}001.png", "#254f5b", 5)

    with pytest.raises(RuntimeError, match="no visual evolution"):
        _animation_frame_paths(panel, tmp_path)


def test_miri_collage_uses_only_hash_verified_recorded_native_frames(tmp_path, monkeypatch):
    import hashlib
    import json
    from unittest.mock import Mock, call
    import pcat.plotting as plotting
    from tdpy.serialization import file_sha256

    panel = POSTERIOR_ANIMATION_PANELS[2]
    directory = tmp_path / "jwst_miri_ngc7027_line_catalog/visuals"
    first = directory / "jwst_spectrum_fit_native_swep000.png"
    second = directory / "jwst_spectrum_fit_native_swep001.png"
    stray = directory / "jwst_spectrum_fit_test_swep002.png"
    for path, color in ((first, "#254f5b"), (second, "#b44b35"), (stray, "black")):
        _write_frame(path, color, 5)
    record = {"spectral_frame_paths": [first.name, second.name],
              "spectral_frame_sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                                         for path in (first, second)}}
    manifest_directory = tmp_path / "jwst_miri_ngc7027_line_catalog/data"
    manifest_directory.mkdir(parents=True)
    (manifest_directory / "jwst_miri_ngc7027_run_20261025_120000.json").write_text(json.dumps(record))
    assert plotting.file_sha256 is file_sha256
    shared = Mock(wraps=file_sha256)
    monkeypatch.setattr(plotting, "file_sha256", shared)
    assert _animation_frame_paths(panel, tmp_path) == [first, second]
    assert shared.call_args_list == [call(first), call(second)]
    second.write_bytes(first.read_bytes())
    with pytest.raises(RuntimeError, match="recorded provenance"):
        _animation_frame_paths(panel, tmp_path)
    assert shared.call_args_list == [call(first), call(second), call(first), call(second)]


@pytest.mark.parametrize('panel_index', [0, 1, 2, 3, 6, 7, 8])
def test_collage_rejects_hash_valid_frames_from_wrong_product(tmp_path, panel_index):
    import hashlib
    import json

    panel = POSTERIOR_ANIMATION_PANELS[panel_index]
    directory = tmp_path / Path(panel.pattern).parent
    paths = [directory / f"unrelated_product_swep{index:03d}.png" for index in range(2)]
    for index, path in enumerate(paths):
        _write_frame(path, "#254f5b", 5 + index)
    record = {f"{panel.manifest_key}_frame_paths": [path.name for path in paths],
              f"{panel.manifest_key}_frame_sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                                                     for path in paths}}
    manifest = Path(panel.manifest_pattern).name.replace('*', '20261025_120000')
    manifest_directory = tmp_path / Path(panel.manifest_pattern).parent
    manifest_directory.mkdir(parents=True)
    (manifest_directory / manifest).write_text(json.dumps(record))
    with pytest.raises(RuntimeError, match="frame pattern"):
        _animation_frame_paths(panel, tmp_path)


def test_collage_rejects_duplicate_recorded_frame_paths(tmp_path):
    import hashlib
    import json

    panel = POSTERIOR_ANIMATION_PANELS[2]
    directory = tmp_path / Path(panel.pattern).parent
    first = directory / 'jwst_spectrum_fit_native_swep000.png'
    second = directory / 'jwst_spectrum_fit_native_swep001.png'
    _write_frame(first, '#254f5b', 5)
    _write_frame(second, '#b44b35', 10)
    record = {'spectral_frame_paths': [first.name, second.name, first.name],
              'spectral_frame_sha256': {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                                        for path in (first, second)}}
    manifest_directory = tmp_path / Path(panel.manifest_pattern).parent
    manifest_directory.mkdir(parents=True)
    (manifest_directory / 'jwst_miri_ngc7027_run_20261025_120000.json').write_text(json.dumps(record))
    with pytest.raises(RuntimeError, match='duplicate'):
        _animation_frame_paths(panel, tmp_path)


def test_rv_collage_preserves_old_frames_and_selects_latest_run(tmp_path, monkeypatch):
    from matplotlib.figure import Figure
    from types import SimpleNamespace
    from pcat.demo import load_example_namespace

    example = load_example_namespace(
        'variable_number_exoplanets_radial_velocity/variable_number_exoplanets_radial_velocity.py'
    )
    example_root = tmp_path / 'variable_number_exoplanets_radial_velocity'
    example['EXAMPLE_PATH'] = example_root
    example['retr_rvelplan'] = lambda times, catalog, reference: np.full_like(times, catalog[0, 1])
    tags = iter(('20261126_120000_000001', '20261126_120000_000002'))
    example['utc_microsecond_timestamp'] = lambda: next(tags)
    snapshots = [
        {'cntrswep': index, 'boolburn': index == 0, 'numbelem': [1],
         'dictelem': [{'elin': np.array([3.]), 'flux': np.array([amplitude]),
                       'ecce': np.zeros(1), 'argp': np.zeros(1), 'phas': np.zeros(1)}]}
        for index, amplitude in enumerate((2., 3.))
    ]
    visual_root = example_root / 'visuals'
    legacy = visual_root / 'rv_posterior_swep000000000.png'
    _write_frame(legacy, 'black', 2)
    original = legacy.read_bytes()

    def save_frame(figure, output, **kwargs):
        color = '#254f5b' if 'swep000000000' in output.name else '#b44b35'
        image = Image.new('RGB', (80, 80), color)
        ImageDraw.Draw(image).ellipse((5, 5, 25, 25), fill='white')
        image.save(output, format='PNG')

    monkeypatch.setattr(Figure, 'savefig', save_frame)
    times = example['TIME_START'] + np.arange(4.)
    arguments = (times, np.full(4, example['OFFSET_INSTRUMENTS'][0]), np.ones(4),
                 np.zeros(4, dtype=int), times[0], SimpleNamespace(listanimstate=snapshots))
    first = example['render_rv_posterior_frames'](*arguments)
    first_bytes = [path.read_bytes() for path in first]
    second = example['render_rv_posterior_frames'](*arguments)

    assert legacy.read_bytes() == original
    assert [path.read_bytes() for path in first] == first_bytes
    assert set(first).isdisjoint(second)
    assert (example_root / 'data' / 'pcat_rv_posterior_frames_20261126_120000_000001.json').is_file()
    assert (example_root / 'data' / 'pcat_rv_posterior_frames_20261126_120000_000002.json').is_file()
    assert _animation_frame_paths(POSTERIOR_ANIMATION_PANELS[7], tmp_path) == second
    second_bytes = [path.read_bytes() for path in second]
    example['utc_microsecond_timestamp'] = lambda: '20261126_120000_000002'
    with pytest.raises(FileExistsError, match='overwrite'):
        example['render_rv_posterior_frames'](*arguments)
    assert [path.read_bytes() for path in second] == second_bytes
    second[1].write_bytes(second_bytes[0])
    with pytest.raises(RuntimeError, match='recorded provenance'):
        _animation_frame_paths(POSTERIOR_ANIMATION_PANELS[7], tmp_path)
    occupied = visual_root / 'pcat_rv_posterior_20261126_120000_000003_swep000000000.png'
    _write_frame(occupied, 'red', 8)
    occupied_bytes = occupied.read_bytes()
    example['utc_microsecond_timestamp'] = lambda: '20261126_120000_000003'
    with pytest.raises(FileExistsError, match='overwrite'):
        example['render_rv_posterior_frames'](*arguments)
    assert occupied.read_bytes() == occupied_bytes

    concurrent = visual_root / 'pcat_rv_posterior_20261126_120000_000004_swep000000001.png'
    example['utc_microsecond_timestamp'] = lambda: '20261126_120000_000004'

    def save_with_concurrent_frame(figure, output, **kwargs):
        save_frame(figure, output, **kwargs)
        concurrent.write_bytes(b'concurrent')

    monkeypatch.setattr(Figure, 'savefig', save_with_concurrent_frame)
    with pytest.raises(FileExistsError):
        example['render_rv_posterior_frames'](*arguments)
    assert concurrent.read_bytes() == b'concurrent'
    assert not (example_root / 'data' / 'pcat_rv_posterior_frames_20261126_120000_000004.json').exists()


def test_rv_animation_rejects_single_frame_before_writing(tmp_path):
    from types import SimpleNamespace
    from pcat.demo import load_example_namespace

    example = load_example_namespace(
        'variable_number_exoplanets_radial_velocity/variable_number_exoplanets_radial_velocity.py'
    )
    example['EXAMPLE_PATH'] = tmp_path
    snapshot = {'cntrswep': 0, 'boolburn': True, 'numbelem': [1]}
    time = example['TIME_START'] + np.arange(4.)
    with pytest.raises(ValueError, match='numbframanim'):
        example['render_rv_posterior_frames'](
            time, np.zeros(4), np.ones(4), np.zeros(4, dtype=int), time[0],
            SimpleNamespace(listanimstate=[snapshot]),
        )
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize('prefix', ['', 'pcat_', 'unrelated_'])
def test_rv_collage_accepts_only_legacy_or_pcat_frame_names(tmp_path, prefix):
    import hashlib
    import json

    panel = POSTERIOR_ANIMATION_PANELS[7]
    directory = tmp_path / Path(panel.pattern).parent
    paths = [directory / f'{prefix}rv_posterior_20261126_swep{index:09d}.png' for index in range(2)]
    for index, path in enumerate(paths):
        _write_frame(path, '#254f5b', 5 + index)
    record = {'native_frame_paths': [path.name for path in paths],
              'native_frame_sha256': {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}}
    manifest = tmp_path / Path(panel.manifest_pattern.replace('*', '20261126'))
    manifest.parent.mkdir(parents=True)
    manifest.write_text(json.dumps(record))

    if prefix == 'unrelated_':
        with pytest.raises(RuntimeError, match='frame pattern'):
            _animation_frame_paths(panel, tmp_path)
    else:
        assert _animation_frame_paths(panel, tmp_path) == paths


def test_collage_places_spectral_fit_logo_and_variable_starspots_in_requested_panels():
    panels = POSTERIOR_ANIMATION_PANELS

    assert len(panels) == 9
    assert "Unbinned Gaussian mixture" in panels[0].label
    assert sum('unbinned_gaussian_mixture/' in (panel.pattern or '') for panel in panels) == 1
    assert "Daylan+2017 NG cap mock" in panels[1].label
    assert "Fermi-LAT point sources" in panels[1].label
    assert "JWST/MIRI NGC 7027" in panels[2].label
    assert panels[2].pattern == "jwst_miri_ngc7027_line_catalog/visuals/jwst_spectrum_fit_*_swep*.png"
    assert "variable-count rotating starspots" in panels[3].label
    assert panels[3].manifest_pattern == "variable_number_stellar_spots/data/stellar_spot_frames_*.json"
    assert panels[4].static_image == "docs/_static/pcat_logo.png"
    assert panels[4].pattern is None
    assert "Simulated Roman/WFI detector image" in panels[5].label
    assert "strong-lens arc and compact counterimage" in panels[5].label
    assert "PCAT flare catalog" in panels[6].label
    assert "variable-number exoplanets" in panels[7].label
    assert "transit-time series" in panels[8].label
    assert panels[8].pattern == "transit_timing_variations/visuals/ttv_posterior_*_swep*.png"
    assert all("deflection" not in panel.label.lower() for panel in panels)


def test_spot_collage_uses_run_manifest_and_retained_frames(tmp_path):
    from types import SimpleNamespace

    example = load_example_namespace('variable_number_stellar_spots/variable_number_stellar_spots.py')
    example['EXAMPLE_PATH'] = tmp_path / 'variable_number_stellar_spots'
    time = np.arange(4, dtype=float) + 1.
    observed = np.array([20000., 19800., 19900., 20050.])
    snapshots = [
        {'cntrswep': index, 'boolburn': index == 0, 'numbelem': [1],
         'cntpmodl': (observed + index * 10.)[:, None, None]}
        for index in range(2)
    ]

    frames = example['render_spot_posterior_frames'](time, observed, SimpleNamespace(listanimstate=snapshots))

    assert _animation_frame_paths(POSTERIOR_ANIMATION_PANELS[3], tmp_path) == frames
    _write_frame(frames[0].parent / 'stellar_spot_photometry_other_swep000000003.png', 'green', 5)
    assert _animation_frame_paths(POSTERIOR_ANIMATION_PANELS[3], tmp_path) == frames
    frames[1].write_bytes(frames[0].read_bytes())
    with pytest.raises(RuntimeError, match='recorded provenance'):
        _animation_frame_paths(POSTERIOR_ANIMATION_PANELS[3], tmp_path)


def test_spot_collage_accepts_legacy_untagged_frames(tmp_path):
    directory = tmp_path / 'variable_number_stellar_spots' / 'visuals'
    frames = [directory / f'stellar_spot_photometry_swep{index:09d}.png' for index in (1, 2)]
    _write_frame(frames[0], 'red', 5)
    _write_frame(frames[1], 'blue', 10)

    assert _animation_frame_paths(POSTERIOR_ANIMATION_PANELS[3], tmp_path) == frames


def test_miri_posterior_line_histogram_uses_blue_model(tmp_path, monkeypatch):
    from matplotlib import pyplot as plt
    from types import SimpleNamespace
    from unittest.mock import Mock
    from tdpy.paths import utc_microsecond_timestamp

    example = load_example_namespace(
        "jwst_miri_ngc7027_line_catalog/jwst_miri_ngc7027_line_catalog.py"
    )
    example["EXAMPLE_PATH"] = tmp_path
    assert example["utc_microsecond_timestamp"] is utc_microsecond_timestamp
    shared_time = Mock(side_effect=["20261124_120102_000003", "20261124_120102_000004"])
    example["utc_microsecond_timestamp"] = shared_time
    colors = []
    axes = []
    original_bar = plt.Axes.bar
    original_subplots = plt.subplots

    def capture_bar(axis, *args, **kwargs):
        colors.append(kwargs.get("color"))
        return original_bar(axis, *args, **kwargs)

    def capture_subplots(*args, **kwargs):
        figure, axis = original_subplots(*args, **kwargs)
        axes.append(axis)
        return figure, axis

    monkeypatch.setattr(plt.Axes, "bar", capture_bar)
    monkeypatch.setattr(plt, "subplots", capture_subplots)
    wavenumber = 1e6 / np.array([5.34, 5.5112])
    posterior = SimpleNamespace(listpostdictelem=[
        [{"elin": wavenumber}],
        [{"elin": np.array([wavenumber[0], wavenumber[0], wavenumber[1]])}],
    ])

    paths = example["render_line_histogram_frames"](posterior)

    assert len(paths) == 2
    shared_time.assert_called_once_with()
    assert all("20261124_120102_000003" in path.name for path in paths)
    assert colors == ["#176B87", "#176B87"]
    assert all(path.is_file() for path in paths)
    assert [axis.get_ylim() for axis in axes] == [pytest.approx((0.0, 2.3))] * 2

    second_paths = example["render_line_histogram_frames"](posterior)

    assert len(second_paths) == 2
    assert shared_time.call_count == 2
    assert all("20261124_120102_000004" in path.name for path in second_paths)
    assert set(paths).isdisjoint(second_paths)
    assert all(path.is_file() for path in paths + second_paths)
    assert [axis.get_ylim() for axis in axes[2:]] == [pytest.approx((0.0, 2.3))] * 2


@pytest.mark.parametrize('middle_wavelengths, expected_heights, expected_upper', [
    ([5.34, 5.34], [0, 2, 0], 2.3),
    ([1.0], [0, 0, 0], 1.15),
])
def test_miri_line_histogram_retains_empty_catalog_frames(
        tmp_path, monkeypatch, middle_wavelengths, expected_heights, expected_upper):
    from matplotlib import pyplot as plt
    from types import SimpleNamespace

    example = load_example_namespace(
        "jwst_miri_ngc7027_line_catalog/jwst_miri_ngc7027_line_catalog.py"
    )
    example["EXAMPLE_PATH"] = tmp_path
    axes = []
    original_subplots = plt.subplots

    def capture_subplots(*args, **kwargs):
        figure, axis = original_subplots(*args, **kwargs)
        axes.append(axis)
        return figure, axis

    monkeypatch.setattr(plt, "subplots", capture_subplots)
    posterior = SimpleNamespace(listpostdictelem=[
        [{"elin": np.array([])}],
        [{"elin": 1e6 / np.array(middle_wavelengths)}],
        [{"elin": np.array([])}],
    ])

    paths = example["render_line_histogram_frames"](posterior)

    assert len(paths) == len(axes) == 3
    assert [int(max(patch.get_height() for patch in axis.patches)) for axis in axes] == expected_heights
    assert [axis.get_ylim() for axis in axes] == [pytest.approx((0.0, expected_upper))] * 3
    assert all(path.is_file() for path in paths)


def test_flare_posterior_frames_keep_one_data_based_y_scale(tmp_path, monkeypatch):
    from matplotlib import pyplot as plt
    from types import SimpleNamespace

    example = load_example_namespace(
        "variable_number_stellar_flares/variable_number_stellar_flares.py"
    )
    example["EXAMPLE_PATH"] = tmp_path
    axes = []
    original_subplots = plt.subplots

    def capture_subplots(*args, **kwargs):
        figure, axis = original_subplots(*args, **kwargs)
        axes.append(axis)
        return figure, axis

    monkeypatch.setattr(plt, "subplots", capture_subplots)
    snapshots = [
        {
            "cntrswep": sweep,
            "boolburn": sweep == 0,
            "numbelem": np.array([0 if sweep == 0 else 1]),
            "cntpmodl": np.full((4, 1, 1), level),
        }
        for sweep, level in ((0, 80.0), (10, 180.0))
    ]
    paths = example["render_flare_posterior_frames"](
        np.linspace(1.0, 2.0, 4),
        np.array([90.0, 110.0, 100.0, 120.0]),
        SimpleNamespace(listanimstate=snapshots),
    )

    assert len(paths) == len(axes) == 2
    assert [axis.lines[1].get_label() for axis in axes] == ['PCAT model, 0 flares', 'PCAT model, 1 flares']
    for axis in axes:
        assert axis.get_ylim() == pytest.approx((75.0, 205.0))
        np.testing.assert_array_equal(axis.lines[0].get_ydata(), [90., 110., 100., 120.])


def test_flare_collage_frames_require_nonempty_catalogs(tmp_path, monkeypatch):
    from matplotlib import pyplot as plt
    from types import SimpleNamespace

    example = load_example_namespace(
        "variable_number_stellar_flares/variable_number_stellar_flares.py"
    )
    example["EXAMPLE_PATH"] = tmp_path
    axes = []
    original_subplots = plt.subplots

    def capture_subplots(*args, **kwargs):
        figure, axis = original_subplots(*args, **kwargs)
        axes.append(axis)
        return figure, axis

    monkeypatch.setattr(plt, "subplots", capture_subplots)
    snapshots = [{"cntrswep": sweep, "boolburn": sweep == 0, "numbelem": np.array([count]),
                  "cntpmodl": np.full((4, 1, 1), level)}
                 for sweep, count, level in ((0, 0, 80.), (10, 1, 140.), (20, 2, 180.))]
    paths = example["render_flare_posterior_frames"](
        np.linspace(1., 2., 4), np.array([90., 110., 100., 120.]),
        SimpleNamespace(listanimstate=snapshots), require_nonzero_catalog=True,
    )
    assert len(paths) == len(axes) == 2
    assert [axis.lines[1].get_label() for axis in axes] == ['PCAT model, 1 flares', 'PCAT model, 2 flares']
    assert axes[0].get_ylim() == pytest.approx(axes[1].get_ylim())
    assert all(path.is_file() for path in paths)


def test_flare_collage_rejects_insufficient_nonempty_snapshots(tmp_path):
    from types import SimpleNamespace

    example = load_example_namespace(
        "variable_number_stellar_flares/variable_number_stellar_flares.py"
    )
    example["EXAMPLE_PATH"] = tmp_path
    snapshots = [{"cntrswep": 0, "numbelem": np.array([0])},
                 {"cntrswep": 1, "numbelem": np.array([1])}]
    with pytest.raises(ValueError, match="At least two nonempty"):
        example["render_flare_posterior_frames"](
            np.arange(2.), np.ones(2), SimpleNamespace(listanimstate=snapshots),
            require_nonzero_catalog=True,
        )
    assert not (tmp_path / "visuals").exists()


def test_animation_frames_use_one_shared_palette():
    frames = [
        Image.new("RGB", (32, 32), color)
        for color in ("#A51C30", "#007360", "#202020")
    ]
    quantized = _quantize_shared_palette(frames)

    assert all(frame.mode == "P" for frame in quantized)
    assert all(frame.getpalette() == quantized[0].getpalette() for frame in quantized[1:])


def test_shared_palette_preserves_thin_blue_models_and_exact_white_background():
    frame = Image.new("RGB", (400, 400), "white")
    ImageDraw.Draw(frame).line((200, 5, 200, 395), fill="#176B87", width=1)
    quantized = _quantize_shared_palette([frame, frame.copy()])
    for image in quantized:
        decoded = image.convert("RGB")
        assert decoded.getpixel((200, 200)) == (23, 107, 135)
        assert decoded.getpixel((0, 0)) == (255, 255, 255)


def test_changing_animation_text_is_padded_to_a_fixed_width():
    labels = ["burn-in", "posterior samples"]
    width = max(map(len, labels))
    padded = [_pad_animation_text(label, width) for label in labels]

    assert len(padded[0]) == len(padded[1]) == width
    assert [label.rstrip() for label in padded] == labels


def test_animation_states_can_omit_empty_catalogs():
    from types import SimpleNamespace
    from pcat.plotting import animation_states

    state = SimpleNamespace(listanimstate=[
        {"cntrswep": 4, "numbelem": np.array([0])},
        {"cntrswep": 0, "numbelem": np.array([0])},
        {"cntrswep": 8, "numbelem": np.array([2])},
        {"cntrswep": 12, "numbelem": np.array([1])},
    ])

    snapshots = animation_states(state, require_nonzero_catalog=True)

    assert [snapshot["cntrswep"] for snapshot in snapshots] == [8, 12]


def test_histogram_frame_limits_cover_full_fitted_catalog():
    lower, upper = histogram_frame_limits(reference_count=40, maximum_model_count=600)
    assert lower > 0
    assert upper > 600
    assert histogram_frame_limits(reference_count=2, maximum_model_count=3)[1] < 4


@pytest.mark.parametrize('dtype', [np.float32, np.float64, np.int32])
@pytest.mark.parametrize('kind', ['ordinary', 'empty', 'nonfinite'])
def test_unbinned_mixture_reuses_gaussian_terms(dtype, kind):
    from unittest.mock import Mock
    from scipy.special import logsumexp
    from pcat.likelihood import gaussian_log_likelihood

    example = load_example_namespace("unbinned_gaussian_mixture/unbinned_gaussian_mixture.py")
    assert example['gaussian_log_likelihood'] is gaussian_log_likelihood
    shared = Mock(wraps=gaussian_log_likelihood)
    example['gaussian_log_likelihood'] = shared
    events = np.array([[-1, 0], [0, 1], [1, 2]], dtype=dtype)
    if kind == 'empty':
        events = events[:0]
    elif kind == 'nonfinite':
        events = events.astype(float)
        events[0, 0] = np.nan
    original_events = events.copy()
    centers = np.array([[-1, 0], [1, 1]], dtype=dtype)
    distances = np.sum(((events[:, None, :] - centers[None, :, :]) / example['WIDTH'])**2, axis=2)
    expected = float(np.sum(logsumexp(-0.5 * distances, axis=1) - np.log(4 * np.pi * example['WIDTH']**2)))

    actual = example['event_log_likelihood'](centers.ravel(), events)

    np.testing.assert_equal(actual, expected)
    assert type(actual) is float
    shared.assert_called_once()
    np.testing.assert_array_equal(shared.call_args.args[0], events[:, None, :])
    np.testing.assert_array_equal(shared.call_args.args[1], centers[None, :, :])
    assert shared.call_args.args[2] == example['WIDTH'] and shared.call_args.kwargs == {'axis': 2}
    np.testing.assert_array_equal(events, original_events)


def test_unbinned_mixture_scores_individual_events_without_bins():
    example = load_example_namespace("unbinned_gaussian_mixture/unbinned_gaussian_mixture.py")
    events = example["simulate_events"]()
    likelihood = example["event_log_likelihood"]
    assert events.shape == (140, 2)
    assert likelihood([-0.9, -0.35, 0.8, 0.65], events) > likelihood([1.4, 1.4, 1.5, 1.5], events)


def test_unbinned_collage_accepts_legacy_frames_without_manifest(tmp_path):
    panel = POSTERIOR_ANIMATION_PANELS[0]
    directory = tmp_path / 'unbinned_gaussian_mixture' / 'visuals'
    frames = [directory / f'gmix_events_swep{index:09d}.png' for index in range(2)]
    for index, frame in enumerate(frames):
        _write_frame(frame, '#254f5b', 5 + 10 * index)

    assert _animation_frame_paths(panel, tmp_path) == frames


def test_unbinned_example_records_and_selects_its_own_frames(tmp_path):
    example = load_example_namespace('unbinned_gaussian_mixture/unbinned_gaussian_mixture.py')
    examples_root = tmp_path / 'examples'
    root = examples_root / 'unbinned_gaussian_mixture'
    tag = '20261128_120000_000001'
    snapshots = [
        {'cntrswep': index, 'boolburn': index == 0,
         'paragenrscalfull': np.array([-.5 + index, -.5, .5, .5])}
        for index in range(2)
    ]
    chain = np.array([[1., 2., 3., 4.]])
    example['ROOT'] = root
    example['utc_microsecond_timestamp'] = lambda: tag
    example['sample_fixed_chains'] = lambda *args, **kwargs: (chain, None, object())
    example['animation_states'] = lambda state: snapshots
    historical = root / 'data' / f'unbinned_gmm_posterior_{tag}.npz'
    historical.parent.mkdir(parents=True)
    historical.write_bytes(b'historical')

    events, actual_chain, frames = example['run_example'](smoke=True)

    np.testing.assert_array_equal(actual_chain, chain)
    with np.load(root / 'data' / f'pcat_unbinned_gmm_posterior_{tag}.npz') as saved:
        np.testing.assert_array_equal(saved['events'], events)
        np.testing.assert_array_equal(saved['chain'], chain)
    assert historical.read_bytes() == b'historical'
    assert (root / 'data' / f'pcat_unbinned_gmm_frames_{tag}.json').is_file()
    assert _animation_frame_paths(POSTERIOR_ANIMATION_PANELS[0], examples_root) == frames
    with pytest.raises(FileExistsError, match='Refusing to overwrite'):
        example['run_example'](smoke=True)
    frames[1].write_bytes(frames[0].read_bytes())
    with pytest.raises(RuntimeError, match='recorded provenance'):
        _animation_frame_paths(POSTERIOR_ANIMATION_PANELS[0], examples_root)


@pytest.mark.parametrize('new_tag, old_tag, newest', [
    ('20261128_120000_000001', '20261129_120000_000001', 'old'),
    ('20261129_120000_000001', '20261128_120000_000001', 'new'),
])
def test_unbinned_collage_orders_prefixed_and_historical_manifests(tmp_path, new_tag, old_tag, newest):
    import json
    from tdpy.serialization import file_sha256

    root = tmp_path / 'unbinned_gaussian_mixture'
    paths_by_run = {}
    for label, tag, prefix in [('old', old_tag, ''), ('new', new_tag, 'pcat_')]:
        frames = [root / 'visuals' / f'{prefix}gmix_events_{tag}_swep{index:09d}.png'
                  for index in range(2)]
        for index, frame in enumerate(frames):
            _write_frame(frame, '#254f5b', 5 + 10 * index)
        record = {'native_frame_paths': [frame.name for frame in frames],
                  'native_frame_sha256': {frame.name: file_sha256(frame) for frame in frames}}
        manifest = root / 'data' / f'{prefix}unbinned_gmm_frames_{tag}.json'
        manifest.parent.mkdir(parents=True, exist_ok=True)
        manifest.write_text(json.dumps(record), encoding='utf-8')
        paths_by_run[label] = frames
    assert _animation_frame_paths(POSTERIOR_ANIMATION_PANELS[0], tmp_path) == paths_by_run[newest]


def test_unbinned_posterior_preserves_concurrent_destination(tmp_path):
    example = load_example_namespace('unbinned_gaussian_mixture/unbinned_gaussian_mixture.py')
    tag = '20261129_120000_000001'
    output = tmp_path / 'data' / f'pcat_unbinned_gmm_posterior_{tag}.npz'
    example['ROOT'] = tmp_path
    example['utc_microsecond_timestamp'] = lambda: tag

    def create_concurrent_output(*args, **kwargs):
        output.parent.mkdir(parents=True)
        output.write_bytes(b'concurrent')
        return np.ones((1, 4)), None, object()

    example['sample_fixed_chains'] = create_concurrent_output
    with pytest.raises(FileExistsError):
        example['run_example'](smoke=True)
    assert output.read_bytes() == b'concurrent'
    assert not (tmp_path / 'visuals').exists()


def test_unbinned_collage_rejects_ambiguous_manifests(tmp_path):
    root = tmp_path / 'unbinned_gaussian_mixture' / 'data'
    root.mkdir(parents=True)
    tag = '20261129_120000_000001'
    for prefix in ('', 'pcat_'):
        (root / f'{prefix}unbinned_gmm_frames_{tag}.json').write_text('{}', encoding='utf-8')
    with pytest.raises(RuntimeError, match='Ambiguous prefixed and historical frame manifests'):
        _animation_frame_paths(POSTERIOR_ANIMATION_PANELS[0], tmp_path)


def test_unbinned_example_native_sampler_produces_selectable_frames(tmp_path, monkeypatch):
    import importlib

    source = Path(__file__).resolve().parents[1] / 'examples' / 'unbinned_gaussian_mixture'
    monkeypatch.syspath_prepend(str(source))
    example = importlib.import_module('unbinned_gaussian_mixture')
    examples_root = tmp_path / 'examples'
    monkeypatch.setattr(example, 'ROOT', examples_root / 'unbinned_gaussian_mixture')
    sampler = example.sample_fixed_chains

    def sample_three_frames(*args, **kwargs):
        kwargs['numbframanim'] = 3
        return sampler(*args, **kwargs)

    monkeypatch.setattr(example, 'sample_fixed_chains', sample_three_frames)
    events, chain, frames = example.run_example(smoke=True)

    assert events.shape == (140, 2)
    assert np.isfinite(chain).all()
    assert len(frames) == 3
    assert _animation_frame_paths(POSTERIOR_ANIMATION_PANELS[0], examples_root) == frames


def test_ttv_example_uses_shared_tag_for_posterior_and_frames(tmp_path):
    from unittest.mock import Mock
    from tdpy.paths import utc_microsecond_timestamp
    from tdpy.verbosity import print

    example = load_example_namespace("transit_timing_variations/transit_timing_variations.py")
    assert example["utc_microsecond_timestamp"] is utc_microsecond_timestamp
    tag = "20261124_120102_000003"
    shared_time = Mock(return_value=tag)
    data = (np.array([0, 1]), np.array([0.2, 3.2]), np.array([0.01, 0.01]))
    chain = np.array([[0.2, 3.0, 0.0, 0.0]])
    state = object()
    examples_root = tmp_path / "examples"
    example_root = examples_root / "transit_timing_variations"
    frames_directory = example_root / "visuals"
    frames = [frames_directory / f"ttv_posterior_{tag}_swep{index:09d}.png" for index in (1, 2)]
    _write_frame(frames[0], "red", 5)
    _write_frame(frames[1], "blue", 10)
    legacy_animation = frames_directory / f"ttv_posterior_{tag}.gif"
    legacy_animation.write_bytes(b'older animation')
    example["ROOT"] = example_root
    example["utc_microsecond_timestamp"] = shared_time
    example["simulate_transits"] = lambda: data
    example["sample_fixed_chains"] = lambda *args, **kwargs: (chain, None, state)
    example["animation_states"] = lambda value: [value]
    render = Mock(return_value=frames)
    example["render_ttv_posterior_frames"] = render
    assert example["run_example"](smoke=True) == (data, chain, frames)
    shared_time.assert_called_once_with()
    render.assert_called_once_with(data, [state], tag)
    output = example_root / "data" / f"ttv_posterior_{tag}.npz"
    print(f"Reading from {output}...")
    with np.load(output) as saved:
        np.testing.assert_array_equal(saved["chain"], chain)
        np.testing.assert_array_equal(saved["observed_times"], data[1])
    assert (example_root / "visuals" / f"pcat_ttv_posterior_{tag}.gif").is_file()
    assert legacy_animation.read_bytes() == b'older animation'
    assert _animation_frame_paths(POSTERIOR_ANIMATION_PANELS[8], examples_root) == frames
    _write_frame(frames_directory / "ttv_posterior_other_swep000000003.png", "green", 15)
    assert _animation_frame_paths(POSTERIOR_ANIMATION_PANELS[8], examples_root) == frames
    frames[1].write_bytes(frames[0].read_bytes())
    with pytest.raises(RuntimeError, match="recorded provenance"):
        _animation_frame_paths(POSTERIOR_ANIMATION_PANELS[8], examples_root)
    manifest = example_root / "data" / f"ttv_posterior_frames_{tag}.json"
    manifest_bytes = manifest.read_bytes()
    example["simulate_transits"] = Mock(side_effect=AssertionError("must not start"))
    with pytest.raises(FileExistsError, match="manifest"):
        example["run_example"](smoke=True)
    assert manifest.read_bytes() == manifest_bytes
    example["simulate_transits"].assert_not_called()


def test_ttv_notebook_runs_and_displays_its_own_frame(tmp_path):
    import sys
    import nbformat
    from nbclient import NotebookClient
    from jupyter_client import KernelManager
    from jupyter_client.kernelspec import KernelSpec

    path = EXAMPLES_ROOT / 'transit_timing_variations/transit_timing_variations.ipynb'
    original = path.read_bytes()
    notebook = nbformat.reads(original.decode('utf-8'), as_version=4)
    notebook.cells.insert(0, nbformat.v4.new_code_cell(
        'import sys\n'
        'from pathlib import Path\n'
        'from pcat.plotting import EXAMPLES_ROOT\n'
        "sys.path.insert(0, str(EXAMPLES_ROOT / 'transit_timing_variations'))\n"
        'import transit_timing_variations\n'
        f'transit_timing_variations.ROOT = Path({str(tmp_path)!r})\n'
    ))
    notebook.cells.append(nbformat.v4.new_code_cell(
        'assert frame == frames[-1] and frame.is_file()\n'
        'np.testing.assert_array_equal(posterior, chain.reshape(-1, 4))\n'
        'assert np.isfinite(posterior).all()\n'
        'expected_counts, expected_edges = np.histogram(posterior[:, 2] * minutes_per_day(), bins=30)\n'
        'np.testing.assert_array_equal([patch.get_height() for patch in amplitude_axis.patches], expected_counts)\n'
        'np.testing.assert_allclose([patch.get_x() for patch in amplitude_axis.patches], expected_edges[:-1])\n'
        'for index, samples in enumerate(chain):\n'
        '    np.testing.assert_array_equal(trace_axis.lines[index].get_ydata(), samples[:, 2] * minutes_per_day())\n'
        'np.testing.assert_array_equal(trace_axis.lines[-1].get_ydata(), [4., 4.])\n'
    ))
    manager = KernelManager(kernel_name='python3')
    manager._kernel_spec = KernelSpec(argv=[sys.executable, '-m', 'ipykernel_launcher', '-f', '{connection_file}'],
                                      display_name='Test Python', language='python')
    NotebookClient(notebook, km=manager, timeout=300,
                   resources={'metadata': {'path': str(tmp_path)}}).execute()
    outputs = notebook.cells[2].outputs
    assert sum('image/png' in output.get('data', {}) for output in outputs) == 2
    assert path.read_bytes() == original


@pytest.mark.parametrize('dtype', [np.float32, np.float64, np.int32])
def test_ttv_frames_reuse_linear_ephemeris_without_changing_plot(tmp_path, monkeypatch, dtype):
    from unittest.mock import Mock
    from matplotlib.figure import Figure
    import ephesos.models as models

    example = load_example_namespace("transit_timing_variations/transit_timing_variations.py")
    example['ROOT'] = tmp_path
    epochs = np.array([0, 1, 2, 3], dtype=dtype)
    linear = example['TRUE_EPOCH'] + example['TRUE_PERIOD'] * epochs
    observed = linear + np.array([0.001, -0.002, 0.003, -0.001])
    errors = np.full(epochs.size, 0.001)
    parameters = np.array([0.2, 3.0, 0.002, 0.3])
    snapshots = [{'cntrswep': 0, 'boolburn': True, 'paragenrscalfull': parameters}]
    expected_data = (observed - linear) * example['MINUTES_PER_DAY']
    expected_model = (example['predict_transit_times'](parameters, epochs) - linear) * example['MINUTES_PER_DAY']
    shared = Mock(wraps=models.evaluate_linear_transit_times)
    monkeypatch.setattr(models, 'evaluate_linear_transit_times', shared)
    saved = []

    def capture_figure(figure, output, **kwargs):
        axis = figure.axes[0]
        np.testing.assert_array_equal(axis.lines[0].get_ydata(), expected_data)
        np.testing.assert_array_equal(axis.lines[1].get_ydata(), expected_model)
        saved.append(output)

    monkeypatch.setattr(Figure, 'savefig', capture_figure)
    paths = example['render_ttv_posterior_frames']((epochs, observed, errors), snapshots, 'test')

    assert shared.call_count == 2
    renderer_call, model_call = shared.call_args_list
    assert renderer_call.args[0] is epochs
    assert renderer_call.args[1:] == (example['TRUE_EPOCH'], example['TRUE_PERIOD'])
    assert renderer_call.kwargs == {'preserve_input': True}
    assert model_call.kwargs == {}
    assert paths == saved and len(paths) == 1


def test_ttv_example_scores_simulated_transit_times():
    pytest.importorskip("ephesos.models")
    example = load_example_namespace("transit_timing_variations/transit_timing_variations.py")
    data = example["simulate_transits"]()
    likelihood = example["timing_likelihood"]
    parameters = (0.2, 3.0, 4.0 / 1440.0, 0.3)
    assert data[0].size == 24
    assert likelihood(parameters, data) > likelihood((0.2, 3.0, 0.0, 0.3), data)


def test_ttv_animation_limits_contain_all_models_and_measurement_errors(tmp_path, monkeypatch):
    pytest.importorskip('ephesos.models')
    from matplotlib.figure import Figure

    example = load_example_namespace('transit_timing_variations/transit_timing_variations.py')
    example['ROOT'] = tmp_path
    epochs = np.arange(4)
    observed = example['TRUE_EPOCH'] + example['TRUE_PERIOD'] * epochs
    errors = np.full(epochs.size, 0.001)
    snapshots = [
        {'cntrswep': index, 'boolburn': index == 0,
         'paragenrscalfull': np.array([0.2, 3.0, amplitude, 0.3])}
        for index, amplitude in enumerate((0.02, 0.001))
    ]
    limits = []

    def capture_figure(figure, output, **kwargs):
        axis = figure.axes[0]
        limits.append(axis.get_ylim())
        assert np.min(axis.lines[1].get_ydata()) >= limits[-1][0]
        assert np.max(axis.lines[1].get_ydata()) <= limits[-1][1]
        for segment in axis.collections[0].get_segments():
            assert np.min(segment[:, 1]) >= limits[-1][0]
            assert np.max(segment[:, 1]) <= limits[-1][1]

    monkeypatch.setattr(Figure, 'savefig', capture_figure)
    paths = example['render_ttv_posterior_frames']((epochs, observed, errors), snapshots, 'test')

    assert len(paths) == len(snapshots)
    assert limits[0] == limits[1]


def test_ttv_animation_keeps_static_plot_geometry(tmp_path, monkeypatch):
    pytest.importorskip('ephesos.models')
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    example = load_example_namespace('transit_timing_variations/transit_timing_variations.py')
    example['ROOT'] = tmp_path
    epochs, observed, errors = example['simulate_transits']()
    snapshots = [
        {'cntrswep': sweep, 'boolburn': burn,
         'paragenrscalfull': np.array([0.2, 3.0, amplitude, 0.3])}
        for sweep, burn, amplitude in ((0, True, 0.001), (17, True, 0.002), (299, False, 0.003))
    ]
    geometry = []
    original_savefig = Figure.savefig

    def capture_figure(figure, output, **kwargs):
        FigureCanvasAgg(figure)
        figure.canvas.draw()
        renderer = figure.canvas.get_renderer()
        axis = figure.axes[0]
        geometry.append((axis.get_window_extent(renderer).bounds,
                         axis.xaxis.label.get_window_extent(renderer).bounds,
                         axis.yaxis.label.get_window_extent(renderer).bounds,
                         axis._left_title.get_window_extent(renderer).bounds,
                         axis.get_legend().get_window_extent(renderer).bounds,
                         figure.get_tightbbox(renderer).bounds,
                         axis.transData.transform(np.column_stack((epochs, np.zeros(len(epochs)))))))
        return original_savefig(figure, output, **kwargs)

    monkeypatch.setattr(Figure, 'savefig', capture_figure)
    paths = example['render_ttv_posterior_frames']((epochs, observed, errors), snapshots, 'geometry')

    assert len(paths) == len(geometry) == 3
    for frame_geometry in geometry[1:]:
        for actual, expected in zip(frame_geometry, geometry[0]):
            np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-8)
    with Image.open(paths[0]) as first:
        expected_size = first.size
    for path in paths[1:]:
        with Image.open(path) as frame:
            assert frame.size == expected_size


def test_make_image_sequence_animation_includes_every_cutout(tmp_path):
    images = [
        np.full((12, 10), value, dtype=float)
        for value in (1.0, 2.0, 3.0)
    ]
    output_path = tmp_path / "rubin_cutouts.gif"

    make_image_sequence_animation(
        images,
        ["lens A i-band", "lens B r-band", "lens C z-band"],
        output_path,
        duration_ms=120,
        image_size=64,
    )

    with Image.open(output_path) as animation:
        assert animation.n_frames == len(images)
        assert animation.info["duration"] == 120


def test_make_image_sequence_animation_uses_one_shared_intensity_stretch(tmp_path):
    low_range = np.tile(np.linspace(0.0, 100.0, 100), (100, 1))
    high_range = np.tile(np.linspace(0.0, 1000.0, 100), (100, 1))
    low_range[50, 50] = 50.0
    high_range[50, 50] = 50.0
    output_path = tmp_path / "shared_stretch.gif"

    make_image_sequence_animation(
        [low_range, high_range],
        ["low range", "high range"],
        output_path,
        image_size=100,
        title="",
    )

    with Image.open(output_path) as animation:
        animation.seek(0)
        first_pixel = animation.convert("RGB").getpixel((50, 108))
        animation.seek(1)
        second_pixel = animation.convert("RGB").getpixel((50, 108))
    assert first_pixel == second_pixel


def test_readme_embeds_multiframe_collage():
    import re

    readme_path = EXAMPLES_ROOT.parent / "README.md"
    readme = readme_path.read_text()
    assert DEFAULT_POSTERIOR_COLLAGE.is_file()
    match = re.search(r'!\[Eight changing PCAT inference views and the centered PCAT logo\]\(([^)]+)\)', readme)
    assert match is not None
    collage = EXAMPLES_ROOT.parent / match.group(1)
    assert collage.is_file()
    with Image.open(collage) as animation:
        assert animation.n_frames >= 24
        assert animation.info["duration"] <= 80
        assert animation.width >= 2200
        assert animation.height >= 2400
        frame_signatures = [[] for _ in POSTERIOR_ANIMATION_PANELS]
        panel_size = 720
        margin = 20
        title_height = 66
        label_height = 42
        palettes = []
        for frame_index in range(animation.n_frames):
            animation.seek(frame_index)
            palettes.append(tuple(animation.getpalette() or ()))
            frame = animation.convert("RGB")
            for panel_index, panel in enumerate(POSTERIOR_ANIMATION_PANELS):
                row, column = divmod(panel_index, 3)
                x = margin + column * (panel_size + margin)
                y = title_height + margin + row * (panel_size + label_height + margin)
                crop = frame.crop((x, y, x + panel_size, y + panel_size))
                frame_signatures[panel_index].append(crop.resize((32, 32)).tobytes())
        for panel, signatures in zip(POSTERIOR_ANIMATION_PANELS, frame_signatures):
            if panel.static_image is not None:
                assert len(set(signatures)) == 1, panel.label
                assert signatures[0] != Image.new("RGB", (32, 32), "white").tobytes(), panel.label
            else:
                assert len(set(signatures)) > 1, panel.label
        assert palettes[0]
        assert all(not palette or palette == palettes[0] for palette in palettes)
