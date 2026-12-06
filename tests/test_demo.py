import importlib.util
import os
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from pcat import demo


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(('relative_path', 'target'), [
    ('mejiro_roman_strong_lens/mejiro_roman_strong_lens.py', 'run_tag'),
    ('mejiro_time_delay_cosmography/mejiro_time_delay_cosmography.py', 'run_tag'),
    ('catalog_association_completeness_purity/catalog_association_completeness_purity.py', 'tag'),
])
def test_examples_reuse_utc_random_run_tag(relative_path, target):
    import ast
    from unittest.mock import Mock
    from tdpy.paths import utc_random_run_tag
    from tdpy.verbosity import print

    source = REPOSITORY_ROOT / 'examples' / relative_path
    print(f'Reading from {source}...')
    tree = ast.parse(source.read_text(), filename=str(source))
    imports = [node for node in tree.body if isinstance(node, ast.ImportFrom)
               and node.module == 'tdpy.paths' and any(alias.name == 'utc_random_run_tag' for alias in node.names)]
    assignment, = [node for node in ast.walk(tree) if isinstance(node, ast.Assign)
                   and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
                   and node.targets[0].id == target and isinstance(node.value, ast.Call)
                   and isinstance(node.value.func, ast.Name) and node.value.func.id == 'utc_random_run_tag']
    namespace = {}
    exec(compile(ast.Module(body=imports, type_ignores=[]), str(source), 'exec'), namespace)
    assert namespace['utc_random_run_tag'] is utc_random_run_tag
    shared = Mock(return_value='20261125_123456_abcdef01')
    namespace['utc_random_run_tag'] = shared
    exec(compile(ast.Module(body=[assignment], type_ignores=[]), str(source), 'exec'), namespace)
    assert namespace[target] == '20261125_123456_abcdef01'
    shared.assert_called_once()


@pytest.mark.parametrize('folder', ['example', 'example-\u00e9'])
def test_example_namespace_reuses_path_hash(tmp_path, monkeypatch, capsys, folder):
    import hashlib
    import sys
    from itertools import count
    from unittest.mock import Mock
    from tdpy.serialization import sha256_bytes

    relative = f'{folder}/example.py'
    script = tmp_path / 'examples' / relative
    script.parent.mkdir(parents=True)
    print(f'Writing to {script}...')
    script.write_text('from dataclasses import dataclass\n@dataclass\nclass Marker:\n    value: int\n', encoding='utf-8')
    print(f'Reading from {script}...')
    original = script.read_bytes()
    monkeypatch.setattr(demo, '__file__', str(tmp_path / 'pcat' / 'demo.py'))
    prefix = f"pcat_example_{hashlib.sha256(relative.encode()).hexdigest()[:16]}_"
    names = [prefix + str(index) for index in (17, 18)]
    previous = {name: sys.modules.get(name) for name in names}
    try:
        capsys.readouterr()
        monkeypatch.setattr(demo, '_EXAMPLE_LOAD_IDS', count(17))
        monkeypatch.setattr(demo, 'sha256_bytes', lambda content: hashlib.sha256(content).hexdigest())
        expected = [demo.load_example_namespace(relative) for _ in names]
        old_messages = capsys.readouterr().out
        monkeypatch.setattr(demo, '_EXAMPLE_LOAD_IDS', count(17))
        shared = Mock(wraps=sha256_bytes)
        monkeypatch.setattr(demo, 'sha256_bytes', shared)
        actual = [demo.load_example_namespace(relative) for _ in names]
        new_messages = capsys.readouterr().out
        assert old_messages == new_messages
        assert [namespace['__name__'] for namespace in actual] == names
        assert [namespace['__name__'] for namespace in expected] == names
        for namespace, name in zip(actual, names):
            assert namespace['Marker'].__module__ == name
            assert namespace['Marker'](42).value == 42
            assert sys.modules[name].__dict__ is namespace
        assert shared.call_count == 2
        assert all(call.args == (relative.encode(),) for call in shared.call_args_list)
        print(f'Reading from {script}...')
        assert script.read_bytes() == original
    finally:
        for name, module in previous.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module


def load_example_module(name, path):
    specification = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


@pytest.mark.parametrize("native_layout", [False, True])
def test_example_posterior_loader_uses_native_run_when_present(tmp_path, monkeypatch, native_layout):
    root = tmp_path / "example"
    native_root = root / "pcat_runs" / "selected"
    if native_layout:
        native_root.mkdir(parents=True)
    captured = []
    expected = object()
    monkeypatch.setattr(demo.pcat_main, "readfile", lambda path: captured.append(path) or expected)
    result = demo.load_example_posterior(
        "example/data/outp/selected/gdatfinlpost", output_root=root,
    )
    base = native_root if native_layout else root
    assert captured == [str(base / "data" / "outp" / "selected" / "gdatfinlpost")]
    assert result is expected


@pytest.mark.parametrize('seed', [0, 42])
def test_radial_velocity_simulation_reuses_midpoint_without_changing_draws(seed):
    from unittest.mock import Mock
    from pcat.radial_velocity import retr_rvelplan
    from tdpy.numerics import arithmetic_midpoint

    namespace = demo.load_example_namespace(
        'variable_number_exoplanets_radial_velocity/variable_number_exoplanets_radial_velocity.py'
    )
    assert namespace['arithmetic_midpoint'] is arithmetic_midpoint
    assert namespace['retr_rvelplan'] is retr_rvelplan
    namespace['retr_rvelplan'] = lambda time, planets, reference: np.sum(
        namespace['keplerian_radial_velocity'](time[:, None], planets[:, 0], planets[:, 1], planets[:, 2],
                                               planets[:, 3], planets[:, 4], reference), axis=1)
    namespace['arithmetic_midpoint'] = lambda first, second: 0.5 * (first + second)
    original_rng = np.random.default_rng(seed)
    reference = namespace['simulate_data'](original_rng)
    original_next = original_rng.random()
    midpoint = Mock(wraps=arithmetic_midpoint)
    namespace['arithmetic_midpoint'] = midpoint
    shared_velocity = Mock(wraps=retr_rvelplan)
    namespace['retr_rvelplan'] = shared_velocity
    shared_rng = np.random.default_rng(seed)

    actual = namespace['simulate_data'](shared_rng)

    for value, expected in zip(actual, reference):
        np.testing.assert_array_equal(value, expected)
        assert type(value) is type(expected)
    assert shared_rng.random() == original_next
    midpoint.assert_called_once_with(actual[0][0], actual[0][-1])
    shared_velocity.assert_called_once()
    np.testing.assert_array_equal(shared_velocity.call_args.args[0], actual[0])
    assert shared_velocity.call_args.args[1] is namespace['PLANETS']
    assert shared_velocity.call_args.args[2] == actual[-1]


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('case', ['balanced', 'missing', 'nonfinite'])
def test_radial_velocity_example_reuses_jitter_weights(dtype, case, monkeypatch):
    from unittest.mock import Mock
    import pcat.radial_velocity as radial_velocity
    from tdpy.statistics import weighted_mean

    namespace = demo.load_example_namespace(
        'variable_number_exoplanets_radial_velocity/variable_number_exoplanets_radial_velocity.py'
    )
    time = np.array([1., 2., 3., 4.], dtype=dtype)  # [day]
    residual = np.array([-3., 4., 1., 8.], dtype=dtype)  # [m / s]
    uncertainty = np.array([.5, 1., 1.5, 2.], dtype=dtype)  # [m / s]
    instruments = np.array([0, 0, 1, 1])
    if case == 'missing':
        instruments[:] = 0
    elif case == 'nonfinite':
        residual[0] = np.nan
    weights = 1. / (uncertainty**2 + namespace['JITTER']**2)
    with np.errstate(invalid='ignore'):
        expected = np.array([np.sum(weights[instruments == index] * residual[instruments == index])
                             / np.sum(weights[instruments == index]) for index in range(2)])
    shared = Mock(wraps=radial_velocity.inverse_variance_with_jitter)
    monkeypatch.setattr(radial_velocity, 'inverse_variance_with_jitter', shared)
    mean = Mock(wraps=weighted_mean)
    namespace['weighted_mean'] = mean
    with np.errstate(invalid='ignore'):
        actual = namespace['retr_nuisances'](time, residual, uncertainty, instruments)
    np.testing.assert_array_equal(actual, expected)
    assert actual.dtype == expected.dtype
    np.testing.assert_array_equal(shared.call_args.args[0], uncertainty)
    assert shared.call_args.args[1] == namespace['JITTER']
    shared.assert_called_once()
    assert mean.call_count == 2
    for index, call in enumerate(mean.call_args_list):
        np.testing.assert_array_equal(call.args[0], residual[instruments == index])
        np.testing.assert_array_equal(call.args[1], weights[instruments == index])
        assert call.kwargs == {'weight_first': True}


def test_transit_timing_example_reuses_minutes_per_day(monkeypatch):
    from unittest.mock import Mock
    import tdpy.time_units as time_units

    shared = Mock(wraps=time_units.minutes_per_day)
    monkeypatch.setattr(time_units, 'minutes_per_day', shared)
    namespace = demo.load_example_namespace('transit_timing_variations/transit_timing_variations.py')
    shared.assert_called_once_with()
    assert namespace['MINUTES_PER_DAY'] == 1440.0
    assert type(namespace['MINUTES_PER_DAY']) is float
    actual = namespace['simulate_transits']()
    namespace['MINUTES_PER_DAY'] = 1440.0
    expected = namespace['simulate_transits']()
    for value, reference in zip(actual, expected):
        np.testing.assert_array_equal(value, reference)
        assert value.dtype == reference.dtype


def test_radial_velocity_count_plot_reuses_normalization():
    from types import SimpleNamespace
    from unittest.mock import Mock
    import matplotlib.pyplot as plt
    from tdpy.statistics import normalize_by_sum

    namespace = demo.load_example_namespace(
        'variable_number_exoplanets_radial_velocity/variable_number_exoplanets_radial_velocity.py'
    )
    counts = np.array([0, 2, 2, 4, 4, 4])
    original = counts.copy()
    values, frequencies = np.unique(counts, return_counts=True)
    saved = []
    shared = Mock(wraps=normalize_by_sum)
    namespace['normalize_by_sum'] = shared
    namespace['save'] = lambda figure, *args: saved.append(figure)
    namespace['plot_count_posterior'](SimpleNamespace(listpostnumbelem=counts), 'png', 'black')
    figure = saved.pop()
    try:
        bars = figure.axes[0].patches
        np.testing.assert_array_equal([bar.get_x() + bar.get_width() / 2 for bar in bars], values)
        np.testing.assert_array_equal([bar.get_height() for bar in bars], frequencies / frequencies.sum())
        np.testing.assert_array_equal(counts, original)
        shared.assert_called_once()
        np.testing.assert_array_equal(shared.call_args.args[0], frequencies)
        assert not shared.call_args.kwargs
    finally:
        plt.close(figure)


def test_radial_velocity_phase_plot_reuses_nearest_without_changing_curves():
    from types import SimpleNamespace
    from unittest.mock import Mock
    import matplotlib.pyplot as plt
    from tdpy.numerics import find_nearest_index
    from tdpy.statistics import percentile_triplet

    namespace = demo.load_example_namespace(
        'variable_number_exoplanets_radial_velocity/variable_number_exoplanets_radial_velocity.py'
    )
    assert namespace['find_nearest_index'] is find_nearest_index
    assert namespace['percentile_triplet'] is percentile_triplet
    catalog = np.array([[2., 3., 0., 0., 0.], [4., 5., 0., 0., 0.]])
    alternate = np.array([[2., 4., 0., 0., 0.], [2., 8., 0., 0., 0.], [4.1, 6., 0., 0., 0.]])
    namespace['retr_listplanpost'] = lambda posterior: [catalog, alternate, np.empty((0, 5))]
    namespace['retr_nuisances'] = lambda *args: np.array([0., 0.])

    def radial_velocity(time, planets, reference):
        result = np.zeros_like(time, dtype=float)
        for period, amplitude, _, _, phase in planets:
            result += amplitude * np.sin(2 * np.pi * (time - reference) / period + phase)
        return result

    namespace['retr_rvelplan'] = radial_velocity
    saved = []
    namespace['save'] = lambda figure, *args: saved.append(figure)
    posterior = SimpleNamespace(listpostlpostotl=[0.0], listpostdictelem=[[{
        name: catalog[:, index] for index, name in enumerate(('elin', 'flux', 'ecce', 'argp', 'phas'))
    }]])
    time = np.linspace(0., 10., 21)
    arguments = (time, np.sin(time), np.ones(time.size), np.arange(time.size) % 2, 0., posterior, 'png', 'black')
    namespace['find_nearest_index'] = lambda values, target: np.argmin(np.abs(values))
    namespace['percentile_triplet'] = lambda values, *, axis: np.percentile(values, [16., 50., 84.], axis=axis)
    namespace['plot_phase_folded'](*arguments)
    original = saved.pop()
    shared = Mock(wraps=find_nearest_index)
    quantiles = Mock(wraps=percentile_triplet)
    namespace['find_nearest_index'] = shared
    namespace['percentile_triplet'] = quantiles
    try:
        namespace['plot_phase_folded'](*arguments)
        actual = saved.pop()
        assert len(actual.axes) == len(original.axes) == 2
        for axis, reference_axis in zip(actual.axes, original.axes):
            assert axis.get_title() == reference_axis.get_title()
            assert len(axis.lines) == len(reference_axis.lines)
            assert len(axis.collections) == len(reference_axis.collections)
            for line, reference_line in zip(axis.lines, reference_axis.lines):
                np.testing.assert_array_equal(line.get_xdata(), reference_line.get_xdata())
                np.testing.assert_array_equal(line.get_ydata(), reference_line.get_ydata())
            for collection, reference_collection in zip(axis.collections, reference_axis.collections):
                assert len(collection.get_paths()) == len(reference_collection.get_paths())
                for path, reference_path in zip(collection.get_paths(), reference_collection.get_paths()):
                    np.testing.assert_array_equal(path.vertices, reference_path.vertices)
        assert shared.call_count == 4
        assert all(call.args[1] == 0.0 and not call.kwargs for call in shared.call_args_list)
        assert [find_nearest_index(*call.args) for call in shared.call_args_list] == [0, 0, 1, 2]
        assert quantiles.call_count == 2
        assert all(call.args[0].shape == (2, 400) and call.kwargs == {'axis': 0}
               for call in quantiles.call_args_list)
    finally:
        plt.close(original)
        if 'actual' in locals():
            plt.close(actual)


def test_example_namespace_output_root_is_the_writer_global(tmp_path):
    from types import SimpleNamespace

    namespace = demo.load_example_namespace(
        "jwst_miri_ngc7027_line_catalog/jwst_miri_ngc7027_line_catalog.py"
    )
    assert namespace is namespace["render_line_histogram_frames"].__globals__
    namespace["EXAMPLE_PATH"] = tmp_path
    wavenumber = 1e6 / np.array([5.34, 5.5112])
    posterior = SimpleNamespace(listpostdictelem=[
        [{"elin": wavenumber}], [{"elin": wavenumber[:1]}],
    ])
    paths = namespace["render_line_histogram_frames"](posterior)
    assert len(paths) == 2
    assert all(path.parent == tmp_path / "visuals" for path in paths)
    assert all(path.is_file() for path in paths)


def test_separate_example_loads_keep_independent_output_roots(tmp_path):
    import pickle

    relative = "jwst_miri_ngc7027_line_catalog/jwst_miri_ngc7027_line_catalog.py"
    first = demo.load_example_namespace(relative)
    second = demo.load_example_namespace(relative)
    first["EXAMPLE_PATH"] = tmp_path / "first"
    second["EXAMPLE_PATH"] = tmp_path / "second"
    assert first["render_line_histogram_frames"].__globals__["EXAMPLE_PATH"] == tmp_path / "first"
    assert second["render_line_histogram_frames"].__globals__["EXAMPLE_PATH"] == tmp_path / "second"
    assert pickle.loads(pickle.dumps(first["estimate_continuum"])) is first["estimate_continuum"]
    assert pickle.loads(pickle.dumps(second["estimate_continuum"])) is second["estimate_continuum"]


def test_example_posterior_loader_does_not_hide_incomplete_native_run(tmp_path, monkeypatch):
    root = tmp_path / "example"
    (root / "pcat_runs" / "selected").mkdir(parents=True)
    old = root / "data" / "outp" / "selected"
    old.mkdir(parents=True)
    (old / "gdatfinlpost.p").write_bytes(b"older posterior")

    def readfile(path):
        assert "pcat_runs" in Path(path).parts
        raise FileNotFoundError(path)

    monkeypatch.setattr(demo.pcat_main, "readfile", readfile)
    with pytest.raises(FileNotFoundError):
        demo.load_example_posterior("example/data/outp/selected/gdatfinlpost", output_root=root)


def test_proposal_profiling_preserves_existing_runs_and_forwards_new_name(tmp_path, monkeypatch):
    from pcat import sampling

    script = REPOSITORY_ROOT / "examples" / "proposal_profiling" / "proposal_profiling.py"
    example = load_example_module("profiling_preservation", script)
    monkeypatch.setattr(example, "EXAMPLE_PATH", tmp_path)
    cache = tmp_path / "data" / "outp" / "previous"
    cache.mkdir(parents=True)
    marker = cache / "posterior.txt"
    marker.write_text("earlier posterior", encoding="utf-8")
    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        example.run_sampler(100, "previous")
    assert marker.read_text(encoding="utf-8") == "earlier posterior"
    native = tmp_path / "pcat_runs" / "native_previous" / "data" / "outp" / "native_previous"
    native.mkdir(parents=True)
    native_marker = native / "posterior.txt"
    native_marker.write_text("native posterior", encoding="utf-8")
    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        example.run_sampler(100, "native_previous")
    assert native_marker.read_text(encoding="utf-8") == "native posterior"
    captured = {}
    monkeypatch.setattr(sampling, "sample", lambda **configuration: captured.update(configuration))
    assert example.run_sampler(100, "new_run") >= 0.0
    assert captured["strgcnfg"] == "new_run"
    assert captured["pathbase"] == str(tmp_path)
    assert captured["probtran"] == 0.7
    assert captured["probspmr"] == 0.3
    assert captured["probjump"] == 0.1


@pytest.mark.parametrize("name", ["", ".", "..", "nested/run"])
def test_proposal_profiling_requires_a_single_run_name(tmp_path, monkeypatch, name):
    script = REPOSITORY_ROOT / "examples" / "proposal_profiling" / "proposal_profiling.py"
    example = load_example_module("profiling_run_names", script)
    monkeypatch.setattr(example, "EXAMPLE_PATH", tmp_path)
    with pytest.raises(ValueError, match="single directory name"):
        example.run_sampler(100, name)


@pytest.mark.parametrize("native_layout", [False, True])
@pytest.mark.parametrize("encoding", ["bool", "numeric"])
def test_proposal_profiling_reads_the_requested_chain_and_timing_units(tmp_path, monkeypatch, native_layout, encoding):
    import h5py

    script = REPOSITORY_ROOT / "examples" / "proposal_profiling" / "proposal_profiling.py"
    example = load_example_module("profiling_replay", script)
    monkeypatch.setattr(example, "EXAMPLE_PATH", tmp_path)
    root = tmp_path / "pcat_runs" / "selected" if native_layout else tmp_path
    cache = root / "data" / "outp" / "selected"
    cache.mkdir(parents=True)
    with h5py.File(cache / "gdatmodi0000post.h5", "w") as output:
        output["listpostindxproptype"] = [0, 1, 2] if encoding == "bool" else [0.0, 1.0, 2.0]
        output["listpostboolpropaccp"] = [True, False, True] if encoding == "bool" else [1, 0, 1]
        output["listpostboolpropfilt"] = [True, True, True] if encoding == "bool" else [1.0, 1.0, 1.0]
        output["listpostchrototl"] = [0.001, 0.002, 0.003]  # [s]
        output["listpostchroprop"] = [0.0001, 0.0002, 0.0003]  # [s]
    if native_layout:
        legacy_cache = tmp_path / "data" / "outp" / "selected"
        legacy_cache.mkdir(parents=True)
        with h5py.File(legacy_cache / "gdatmodi0000post.h5", "w") as output:
            output["listpostindxproptype"] = [0, 1, 2]
            output["listpostboolpropaccp"] = [False, False, False]
            output["listpostboolpropfilt"] = [True, True, True]
            output["listpostchrototl"] = [0.010, 0.020, 0.030]  # [s]
    chain = example.read_chain("selected")
    np.testing.assert_array_equal(chain["type"], [0, 1, 2])
    np.testing.assert_array_equal(chain["accp"], [True, False, True])
    np.testing.assert_array_equal(chain["filt"], [True, True, True])
    np.testing.assert_allclose(chain["time"], [1.0, 2.0, 3.0])  # [ms]
    np.testing.assert_allclose(chain["phase"]["prop"], [0.1, 0.2, 0.3])  # [ms]


@pytest.mark.parametrize("name", ["", ".", "..", "nested/run", "../other"])
def test_proposal_profiling_reader_requires_a_single_run_name(tmp_path, monkeypatch, name):
    script = REPOSITORY_ROOT / "examples" / "proposal_profiling" / "proposal_profiling.py"
    example = load_example_module("profiling_reader_run_names", script)
    monkeypatch.setattr(example, "EXAMPLE_PATH", tmp_path)
    with pytest.raises(ValueError, match="Invalid run tag"):
        example.read_chain(name)


@pytest.mark.parametrize("native_kind", ["directory", "broken_symlink"])
def test_proposal_profiling_does_not_fall_back_from_incomplete_native_run(tmp_path, monkeypatch, native_kind):
    import h5py

    script = REPOSITORY_ROOT / "examples" / "proposal_profiling" / "proposal_profiling.py"
    example = load_example_module("profiling_incomplete_native_run", script)
    monkeypatch.setattr(example, "EXAMPLE_PATH", tmp_path)
    native_root = tmp_path / "pcat_runs" / "selected"
    native_root.parent.mkdir(parents=True)
    if native_kind == "directory":
        native_root.mkdir()
    else:
        native_root.symlink_to("missing_run", target_is_directory=True)
    legacy_cache = tmp_path / "data" / "outp" / "selected"
    legacy_cache.mkdir(parents=True)
    path = legacy_cache / "gdatmodi0000post.h5"
    with h5py.File(path, "w") as output:
        output["listpostindxproptype"] = [0, 1, 2]
        output["listpostboolpropaccp"] = [True, False, True]
        output["listpostboolpropfilt"] = [True, True, True]
        output["listpostchrototl"] = [0.001, 0.002, 0.003]  # [s]
    original = path.read_bytes()
    with pytest.raises(FileNotFoundError):
        example.read_chain("selected")
    assert path.read_bytes() == original


def test_shared_posterior_loader_does_not_fall_back_from_broken_native_symlink(tmp_path, monkeypatch):
    from pcat.demo import load_example_posterior
    import pcat.main

    native_root = tmp_path / "pcat_runs" / "selected"
    native_root.parent.mkdir()
    native_root.symlink_to("missing_run", target_is_directory=True)
    legacy_path = tmp_path / "data" / "outp" / "selected" / "gdatfinlpost"
    legacy_path.parent.mkdir(parents=True)
    print(f"Writing to {legacy_path}...")
    legacy_path.write_bytes(b"legacy artifact")

    def read_existing(path):
        if not Path(path).is_file():
            raise FileNotFoundError(path)
        return path

    monkeypatch.setattr(pcat.main, "readfile", read_existing)
    with pytest.raises(FileNotFoundError):
        load_example_posterior("example/data/outp/selected/gdatfinlpost", output_root=tmp_path)
    print(f"Reading from {legacy_path}...")
    assert legacy_path.read_bytes() == b"legacy artifact"


@pytest.mark.parametrize("dataset,values", [
    ("listpostindxproptype", [0.0, 0.5, 2.0]),
    ("listpostindxproptype", [0, 6, 2]),
    ("listpostboolpropaccp", [0, 2, 1]),
    ("listpostboolpropaccp", [0.0, np.nan, 1.0]),
    ("listpostboolpropfilt", np.array([b"0", b"False", b"1"])),
    ("listpostboolpropfilt", [True, False]),
    ("listpostchrototl", [0.001, np.nan, 0.003]),  # [s]
    ("listpostchrototl", [0.001, -0.002, 0.003]),  # [s]
])
def test_proposal_profiling_rejects_invalid_saved_chain_metadata(tmp_path, monkeypatch, dataset, values):
    import h5py

    script = REPOSITORY_ROOT / "examples" / "proposal_profiling" / "proposal_profiling.py"
    example = load_example_module("profiling_invalid_metadata", script)
    monkeypatch.setattr(example, "EXAMPLE_PATH", tmp_path)
    cache = tmp_path / "data" / "outp" / "selected"
    cache.mkdir(parents=True)
    path = cache / "gdatmodi0000post.h5"
    with h5py.File(path, "w") as output:
        output["listpostindxproptype"] = [0, 1, 2]
        output["listpostboolpropaccp"] = [True, False, True]
        output["listpostboolpropfilt"] = [True, True, True]
        output["listpostchrototl"] = [0.001, 0.002, 0.003]  # [s]
        del output[dataset]
        output[dataset] = values
    original = path.read_bytes()
    with pytest.raises(ValueError, match="proposal|flag|length|shape|time"):
        example.read_chain("selected")
    assert path.read_bytes() == original


@pytest.mark.parametrize("times, expected_cost", [
    ([1.0, 3.0, 2.0, 2.0], [0.5, 0.5]),
    ([1e308, 1e308, 5e307, 5e307], [2.0 / 3.0, 1.0 / 3.0]),
])
def test_proposal_profiling_plot_shows_per_type_acceptance_ratio(tmp_path, monkeypatch, times, expected_cost):
    import matplotlib.pyplot as plt

    script = REPOSITORY_ROOT / "examples" / "proposal_profiling" / "proposal_profiling.py"
    example = load_example_module("profiling_acceptance", script)
    monkeypatch.setattr(example, "EXAMPLE_PATH", tmp_path)
    captured = {}

    def capture_figure(figure, example_root, name, typefileplot):
        captured.update(figure=figure, name=name)

    monkeypatch.setattr(example, "save_example_figure", capture_figure)
    chain = {
        "type": np.array([0, 0, 1, 1]),
        "accp": np.array([True, False, True, True]),
        "filt": np.array([True, True, False, True]),
        "time": np.array(times),  # [ms]
    }

    with np.errstate(over="raise", invalid="raise"):
        example.plot_acceptance_and_cost(chain, "png")

    axis = captured["figure"].axes[0]
    assert captured["name"] == "proposal_acceptance_and_cost"
    assert axis.containers[1].get_label() == "Acceptance ratio"
    np.testing.assert_allclose(
        [bar.get_height() for bar in axis.containers[1]], [0.5, 1.0]
    )
    np.testing.assert_allclose([bar.get_height() for bar in axis.containers[2]], expected_cost)
    plt.close(captured["figure"])


@pytest.mark.parametrize('provided_name', [None, '', 'selected'])
@pytest.mark.parametrize('skip_sampling', [False, True])
def test_proposal_profiling_cli_reuses_default_utc_tag(tmp_path, monkeypatch, provided_name, skip_sampling):
    from unittest.mock import Mock
    from tdpy.paths import utc_second_timestamp

    script = REPOSITORY_ROOT / 'examples' / 'proposal_profiling' / 'proposal_profiling.py'
    example = load_example_module('profiling_default_tag', script)
    assert example.utc_second_timestamp is utc_second_timestamp
    timestamp = Mock(return_value='20261125_123456')
    monkeypatch.setattr(example, 'utc_second_timestamp', timestamp)
    arguments = [str(script), '--numbswep', '100', '--output-root', str(tmp_path)]
    if provided_name is not None:
        arguments.extend(['--run-name', provided_name])
    if skip_sampling:
        arguments.append('--skip-sampling')
    monkeypatch.setattr('sys.argv', arguments)
    sampler = Mock(return_value=0.1)
    monkeypatch.setattr(example, 'run_sampler', sampler)
    chain = {'type': np.array([0]), 'accp': np.array([True]), 'filt': np.array([True]),
             'time': np.array([1.0]), 'phase': {}}  # [ms]
    reader = Mock(return_value=chain)
    monkeypatch.setattr(example, 'read_chain', reader)
    monkeypatch.setattr(example, 'configure_example_style', lambda theme: None)
    for name in ('plot_time_per_proposal', 'plot_acceptance_and_cost', 'plot_time_breakdown_by_phase'):
        monkeypatch.setattr(example, name, lambda *args: None)

    example.main()

    expected_name = provided_name or (example.RUN_NAME if skip_sampling else f'{example.RUN_NAME}_20261125_123456')
    reader.assert_called_once_with(expected_name)
    if skip_sampling:
        sampler.assert_not_called()
    else:
        sampler.assert_called_once_with(100, expected_name)
    if not provided_name and not skip_sampling:
        timestamp.assert_called_once_with()
    else:
        timestamp.assert_not_called()
    assert not list(tmp_path.iterdir())


def test_proposal_profiling_cli_uses_selected_output_and_run(tmp_path, monkeypatch):
    for _ in range(2):
        script = REPOSITORY_ROOT / "examples" / "proposal_profiling" / "proposal_profiling.py"
        example = load_example_module("profiling_cli", script)
        monkeypatch.setattr("sys.argv", [str(script), "--numbswep", "100", "--run-name", "fresh",
                                        "--output-root", str(tmp_path)])
        calls = []
        monkeypatch.setattr(example, "run_sampler", lambda sweeps, name: calls.append((sweeps, name)) or 0.1)
        chain = {"type": np.array([0]), "accp": np.array([True]), "filt": np.array([True]),
                 "time": np.array([1.0]), "phase": {}}  # [ms]
        monkeypatch.setattr(example, "read_chain", lambda name: calls.append(name) or chain)
        monkeypatch.setattr(example, "configure_example_style", lambda theme: None)
        for name in ("plot_time_per_proposal", "plot_acceptance_and_cost", "plot_time_breakdown_by_phase"):
            monkeypatch.setattr(example, name, lambda *args: None)
        example.main()
        assert calls == [(100, "fresh"), "fresh"]
        assert example.EXAMPLE_PATH == tmp_path.resolve()


def test_run_pipeline_demo_applies_defaults_and_overrides(tmp_path, monkeypatch):
    captured = {}
    monkeypatch.setitem(demo.mpl.rcParams, "text.usetex", True)
    monkeypatch.setattr(
        demo.pcat_main, "sample", lambda **configuration: captured.update(configuration)
    )
    output_root = tmp_path / "pcat-output"

    demo.run_pipeline_demo(output_root, typeexpr="gmix", numbswep=3)

    assert demo.mpl.rcParams["text.usetex"] is False
    assert output_root.is_dir()
    assert os.environ["PCAT_PATH"] == str(output_root)
    assert captured["typeexpr"] == "gmix"
    assert captured["typedata"] == "simu"
    assert captured["boolmakeplot"] is True
    assert captured["boolmakeplotinit"] is True
    assert captured["boolmakeplotfram"] is True
    assert captured["boolmakeplotfinlpost"] is True
    assert captured["makeanim"] is True
    assert captured["numbswepplot"] == 10
    assert captured["probtran"] == pytest.approx(0.7)
    assert captured["probspmr"] == pytest.approx(0.4)
    assert captured["typefileplot"] == "png"
    assert captured["numbswep"] == 3
    assert captured["pathbase"] == str(output_root)


def test_shared_example_plot_helpers_apply_theme_and_save(tmp_path):
    import matplotlib.pyplot as plt

    with demo.mpl.rc_context():
        assert demo.configure_example_style("dark") == "white"
        assert demo.mpl.rcParams["figure.facecolor"] == "black"
        assert demo.configure_example_style("white") == "black"
        assert demo.mpl.rcParams["axes.grid"] is False

        figure, _ = plt.subplots()
        path = demo.save_example_figure(figure, tmp_path, "shared_helper", "png")

        assert path == tmp_path / "visuals" / "pcat_shared_helper.png"
        assert path.is_file()
        assert not plt.fignum_exists(figure.number)


@pytest.mark.parametrize('number_side', [1, 3, 8])
@pytest.mark.parametrize('band_count', [1, 2, 3])
def test_publication_diffuse_template_preserves_original_profile(number_side, band_count, monkeypatch):
    from unittest.mock import Mock
    from pcat import publication_examples
    from tdpy.numerics import gaussian_peak_profile

    assert publication_examples.gaussian_peak_profile is gaussian_peak_profile
    shared = Mock(wraps=gaussian_peak_profile)
    monkeypatch.setattr(publication_examples, 'gaussian_peak_profile', shared)
    coordinate = np.linspace(-1.0, 1.0, number_side)
    xpos, ypos = np.meshgrid(coordinate, coordinate, indexing='ij')
    structure = 1.0 + 0.35 * np.sin(2.0 * np.pi * xpos) * np.cos(np.pi * ypos)
    structure += 0.2 * np.exp(-0.5 * ((ypos - 0.3 * xpos) / 0.18) ** 2)
    structure /= structure.mean()
    colors = np.array([1.0, 0.8, 0.6])[:band_count, None, None]
    template = (colors * structure[None, :, :]).reshape(band_count, number_side**2, 1)
    expected = np.broadcast_to(template, (band_count, number_side**2, 2)).copy()

    actual = publication_examples._diffuse_template(number_side, band_count)

    np.testing.assert_array_equal(actual, expected)
    assert actual.dtype == expected.dtype
    assert actual.flags.writeable
    shared.assert_called_once()


def test_publication_diffuse_template_uses_shared_tdpy_in_subprocess():
    import subprocess
    import sys

    code = '''
import numpy as np
import tdpy.numerics
assert callable(tdpy.numerics.gaussian_peak_profile)
from pcat.publication_examples import _diffuse_template
coordinate = np.linspace(-1., 1., 3)
xpos, ypos = np.meshgrid(coordinate, coordinate, indexing='ij')
structure = 1. + .35 * np.sin(2. * np.pi * xpos) * np.cos(np.pi * ypos)
structure += .2 * np.exp(-.5 * ((ypos - .3 * xpos) / .18)**2)
structure /= structure.mean()
expected = np.broadcast_to(structure.reshape(1, 9, 1), (1, 9, 2))
np.testing.assert_array_equal(_diffuse_template(3, 1), expected)
'''
    result = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_publication_examples_use_proposal_rich_animated_runs(tmp_path, monkeypatch):
    from pcat import publication_examples

    calls = []
    monkeypatch.setattr(
        demo.pcat_main,
        "sample",
        lambda **configuration: calls.append(configuration),
    )

    publication_examples.run_optical_catalog_example(tmp_path / "optical", "optical", 10)
    publication_examples.run_spire_component_example(tmp_path / "spire", "spire", 10, 0.5)

    for configuration in calls:
        assert configuration["probtran"] == pytest.approx(0.7)
        assert configuration["probspmr"] == pytest.approx(0.4)
        assert configuration["makeanim"] is True
        assert configuration["numbswepplot"] > 1


def test_daylan_2017_mock_configuration_matches_paper_axes_and_population():
    script = (
        REPOSITORY_ROOT / "examples" / "daylan+2017_fermi_point_sources"
        / "daylan+2017_fermi_point_sources.py"
    )
    module = load_example_module("pcat_daylan_2017_configuration", script)
    configuration = module.build_configuration(quick=True)

    assert configuration["truenumbelempop0"] == 300
    assert configuration["truefluxdistslop"] == pytest.approx(-1.8)
    assert configuration["indxenerincl"].tolist() == [0, 1, 2]
    assert configuration["indxdqltfull"].tolist() == [0, 1]
    assert configuration["maxmgangdata"] == pytest.approx(np.deg2rad(20.0))
    assert configuration["typeexpr"] == "ferm"
    assert configuration["typedata"] == "simu"
    assert configuration["numbswep"] == 10_000


def test_notebook_example_launcher_restores_arguments(monkeypatch):
    captured = {}
    original_arguments = list(os.sys.argv)

    def fake_run_path(path, run_name):
        captured.update(path=path, run_name=run_name, arguments=list(os.sys.argv))

    monkeypatch.setattr(demo.runpy, "run_path", fake_run_path)
    demo.run_example_script("chandra_point_source_catalog/chandra_point_source_catalog.py", "--smoke")

    assert Path(captured["path"]).is_file()
    assert captured["run_name"] == "__main__"
    assert captured["arguments"] == [captured["path"], "--smoke"]
    assert os.sys.argv == original_arguments


@pytest.mark.parametrize(("arguments", "smoke"), [([], False), (["--smoke"], True)])
def test_example_cli_uses_shared_smoke_option(monkeypatch, arguments, smoke):
    captured = []
    monkeypatch.setattr(demo.sys, "argv", ["example", *arguments])

    demo.run_example_cli(lambda **options: captured.append(options), description="Example")

    assert captured == [{"smoke": smoke}]


def test_add_smoke_argument_composes_with_custom_options():
    import argparse

    parser = demo.add_smoke_argument(
        argparse.ArgumentParser(), help="Run a small pipeline check."
    )
    parser.add_argument("--steps", type=int, default=10)
    arguments = parser.parse_args(["--smoke", "--steps", "3"])

    assert arguments.smoke is True
    assert arguments.steps == 3
    assert "Run a small pipeline check." in parser.format_help()


@pytest.mark.parametrize('candidate_name', ['proposal_candidates.gif', 'pcat_proposal_candidates.gif'])
@pytest.mark.parametrize('prefixed', [False, True])
def test_notebook_visuals_display_saved_figures(tmp_path, monkeypatch, candidate_name, prefixed):
    import IPython.display

    figure_path = tmp_path / "examples" / "mock" / "visuals" / "image.png"
    figure_path.parent.mkdir(parents=True)
    print(f"Writing to {figure_path}...")
    Image.new("RGB", (8, 8), "red").save(figure_path)
    animation_path = (
        tmp_path / "examples" / "mock" / "pcat_runs" / "mock" / "visuals"
        / "post" / "anim" / ("pcat_proposal_activity.gif" if prefixed else "proposal_activity.gif")
    )
    animation_path.parent.mkdir(parents=True)
    frames = [Image.new("RGB", (8, 8), color) for color in ("red", "blue")]
    frames[0].save(animation_path, save_all=True, append_images=frames[1:])
    if prefixed:
        frames[0].save(animation_path.with_name('proposal_activity.gif'),
                       save_all=True, append_images=frames[1:])
    sequence_path = animation_path.with_name('pcat_proposal_sequence.gif' if prefixed else 'proposal_sequence.gif')
    frames[0].save(sequence_path, save_all=True, append_images=frames[1:])
    if prefixed:
        frames[0].save(animation_path.with_name('proposal_sequence.gif'),
                       save_all=True, append_images=frames[1:])
    candidate_path = animation_path.with_name(candidate_name)
    frames[0].save(candidate_path, save_all=True, append_images=frames[1:])
    if candidate_name.startswith('pcat_'):
        frames[0].save(animation_path.with_name('proposal_candidates.gif'),
                       save_all=True, append_images=frames[1:])
    shown = []
    monkeypatch.setattr(demo, "__file__", str(tmp_path / "pcat" / "demo.py"))
    monkeypatch.setattr(IPython.display, "display", shown.append)

    demo.display_example_visuals("mock", "visuals/*.png")

    assert len(shown) == 4
    assert shown[0].filename == str(figure_path)
    assert shown[1].filename == str(animation_path)
    assert shown[2].filename == str(sequence_path)
    assert shown[3].filename == str(candidate_path)
    with pytest.raises(FileNotFoundError, match="missing"):
        demo.display_example_visuals("mock", "visuals/missing*.png")


def test_notebook_posterior_maps_use_state_and_write_to_example_visuals(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock

    import IPython.display
    from tdpy.statistics import count_residual

    monkeypatch.setattr(demo, "__file__", str(tmp_path / "pcat" / "demo.py"))
    figures = []
    monkeypatch.setattr(IPython.display, "display", figures.append)
    assert demo.count_residual is count_residual
    shared = Mock(wraps=count_residual)
    monkeypatch.setattr(demo, 'count_residual', shared)
    counts = np.arange(32., dtype=float).reshape(2, 16, 1)
    models = np.stack([counts / 2., counts / 2. + .3, counts / 2. + .6])
    posterior = SimpleNamespace(
        cntpdata=counts,
        listpostcntpmodl=models,
        shapcart=(4, 4),
    )

    paths = demo.display_posterior_maps(posterior, "mock", "mock_posterior", channels=(0, 1))

    assert [path.name for path in paths] == [
        "mock_posterior_channel00.png",
        "mock_posterior_channel01.png",
    ]
    assert all(path.parent == tmp_path / "examples" / "mock" / "visuals" for path in paths)
    assert all(path.is_file() for path in paths)
    assert shared.call_count == len(figures) == 2
    for channel, figure in enumerate(figures):
        data_map = np.sum(counts[channel], axis=-1).reshape(4, 4)
        model_map = np.median(np.sum(models[:, channel], axis=-1), axis=0).reshape(4, 4)
        expected = (data_map - model_map) / np.sqrt(np.maximum(model_map, 1.0))
        np.testing.assert_array_equal(figure.axes[2].images[0].get_array(), expected)
        np.testing.assert_array_equal(shared.call_args_list[channel].args[0], data_map)
        np.testing.assert_array_equal(shared.call_args_list[channel].args[1], model_map)


def test_notebook_posterior_diagnostics_plot_loaded_catalog_samples(tmp_path, monkeypatch):
    from types import SimpleNamespace

    import IPython.display

    monkeypatch.setattr(demo, "__file__", str(tmp_path / "pcat" / "demo.py"))
    monkeypatch.setattr(IPython.display, "display", lambda figure: None)
    posterior = SimpleNamespace(
        listpostnumbelem=np.array([[1], [2], [1]]),
        listpostlliktotl=np.array([[-12.0], [-9.0], [-10.0]]),
        listpostdictelem=[
            [{"flux": np.array([2.0])}],
            [{"flux": np.array([1.0, 3.0])}],
            [{"flux": np.array([2.5])}],
        ],
    )

    path = demo.display_posterior_diagnostics(posterior, "mock", "mock")

    assert path == tmp_path / "examples" / "mock" / "visuals" / "mock_posterior_diagnostics.png"
    assert path.is_file()


@pytest.mark.parametrize(
    ("example_name", "run_name", "expected"),
    [
        (
            "chandra_point_source_catalog",
            "chandra_point_source_catalog",
            {
                "typeexpr": "chan",
                "typeelem": ["lghtpnts"],
                "probspmr": 0.4,
                "numbswep": 250,
                "numbsamp": 50,
                "numbswepplot": 25,
            },
        ),
        (
            "gaussian_mixture_catalog",
            "gaussian_mixture_catalog",
            {
                "typeexpr": "gmix",
                "typeelem": ["clusvari"],
                "numbspatdims": 2,
                "boolcondcatl": True,
                "strgcnfg": "gaussian_mixture_catalog_comparison",
            },
        ),
        (
            "simulated_hst_strong_lens",
            "simulated_hst_strong_lens",
            {
                "typeexpr": "HST_WFC3_IR",
                "typeelem": ["lens"],
                "numbswep": 100,
                "numbsamp": 20,
                "numbswepplot": 10,
                "probtran": 0.7,
                "probspmr": 0.4,
            },
        ),
    ],
)
def test_demo_entrypoint_preserves_scientific_configuration(
    example_name, run_name, expected, monkeypatch
):
    script_path = REPOSITORY_ROOT / "examples" / example_name / f"{example_name}.py"
    module = load_example_module(f"pcat_{example_name}_demo", script_path)
    captured = {}
    monkeypatch.setattr(
        demo,
        "run_pipeline_demo",
        lambda output_root, **configuration: captured.update(
            output_root=output_root, **configuration
        ),
    )
    comparisons = []
    if example_name == "gaussian_mixture_catalog":
        monkeypatch.setattr(
            module,
            "make_catalog_comparison",
            lambda output_root, comparison_run_name: comparisons.append(
                (output_root, comparison_run_name)
            ),
        )

    monkeypatch.setattr("sys.argv", [str(script_path)])
    module.main()

    expected_output_root = (
        script_path.parent
        if example_name == "simulated_hst_strong_lens"
        else script_path.parents[1] / run_name
    )
    assert captured["output_root"] == expected_output_root
    for key, value in expected.items():
        assert captured[key] == value
    if example_name == "gaussian_mixture_catalog":
        assert captured["dicttrue"]["typeelem"] == ["clusvari"]
        assert captured["dictfitt"]["typeelem"] == ["clusvari"]
        assert captured["strgexpo"] == pytest.approx(50.0)
        assert captured["typeseedelem"] == 2_293
        assert captured["probspmr"] == pytest.approx(0.4)
        assert captured["numbswep"] == 1_000
        assert captured["numbsamp"] == 100
        assert captured["numbswepplot"] == 100
        assert comparisons == [
            (expected_output_root, "gaussian_mixture_catalog_comparison")
        ]


@pytest.mark.parametrize("empty_best", [False, True])
def test_gaussian_mixture_comparison_displays_completed_empty_catalogs(tmp_path, monkeypatch, empty_best):
    from types import SimpleNamespace
    import matplotlib.pyplot as plt

    script_path = REPOSITORY_ROOT / "examples" / "gaussian_mixture_catalog" / "gaussian_mixture_catalog.py"
    module = load_example_module("pcat_gaussian_empty_comparison", script_path)
    best = {"xpos": np.array([] if empty_best else [0.1]),
            "ypos": np.array([] if empty_best else [0.2])}
    state = SimpleNamespace(
        listpostlpostotl=np.array([-1.0]), listpostdictelem=[[best]],
        dictglob={"poststkscond": []}, prvl=np.array([]), numbstkscond=0,
    )
    figures = []
    original_close = plt.close

    def capture_close(figure=None):
        if hasattr(figure, "axes"):
            figures.append(figure)
        original_close(figure)

    monkeypatch.setattr(plt, "close", capture_close)
    result = module.plot_most_likely_vs_condensed(state, tmp_path / "empty_comparison.png")
    assert result["best_positions"].shape == (0 if empty_best else 1, 2)
    assert result["condensed_positions"].shape == (0, 2)
    assert result["association_frequencies"].shape == (0,)
    assert result["output_path"].is_file()
    assert len(figures[-1].axes) == 2
    for axis, count in zip(figures[-1].axes, (0 if empty_best else 1, 0)):
        assert len(axis.collections[0].get_offsets()) == count
        if count == 0:
            assert any(text.get_text() == "No catalog elements" for text in axis.texts)


@pytest.mark.parametrize("location", ["best", "condensed"])
@pytest.mark.parametrize("coordinate", ["xpos", "ypos"])
@pytest.mark.parametrize("kind", ["masked", "complex", "nonfinite"])
def test_gaussian_mixture_comparison_rejects_unavailable_positions_before_figure(tmp_path, monkeypatch, location, coordinate, kind):
    from types import SimpleNamespace
    import matplotlib.pyplot as plt

    script_path = REPOSITORY_ROOT / "examples" / "gaussian_mixture_catalog" / "gaussian_mixture_catalog.py"
    module = load_example_module("pcat_gaussian_invalid_position", script_path)
    best = {"xpos": np.array([0.1]), "ypos": np.array([0.2])}
    condensed = {"xpos": np.array([0.1, 0.1, 0.1]), "ypos": np.array([0.2, 0.2, 0.2])}
    target = best if location == "best" else condensed
    values = target[coordinate]
    if kind == "masked":
        target[coordinate] = np.ma.array(values, mask=True)
    elif kind == "complex":
        target[coordinate] = values.astype(complex) + 0.1j
    else:
        target[coordinate] = np.full(values.shape, np.nan)
    state = SimpleNamespace(
        listpostlpostotl=np.array([-1.0]), listpostdictelem=[[best]],
        dictglob={"poststkscond": [condensed]}, prvl=np.array([0.8]),
    )

    def unexpected_figure(*args, **kwargs):
        pytest.fail("Invalid positions reached figure creation")

    monkeypatch.setattr(plt, "subplots", unexpected_figure)
    output_path = tmp_path / "invalid_comparison.png"
    with pytest.raises(ValueError, match="position|coordinate"):
        module.plot_most_likely_vs_condensed(state, output_path)
    assert not output_path.exists()


@pytest.mark.parametrize("invalid_index", [None, 0, 1, 2, 3, 4])
@pytest.mark.parametrize("kind", ["masked", "complex"])
def test_gaussian_mixture_comparison_uses_shared_input_predicate(tmp_path, monkeypatch, invalid_index, kind):
    from types import SimpleNamespace
    import tdpy.numerics

    script_path = REPOSITORY_ROOT / "examples" / "gaussian_mixture_catalog" / "gaussian_mixture_catalog.py"
    module = load_example_module("pcat_gaussian_shared_predicate", script_path)
    values = [np.array([0.1]), np.array([0.2]), np.array([0.3]), np.array([0.4]), np.array([0.8])]
    if invalid_index is not None:
        value = values[invalid_index]
        values[invalid_index] = np.ma.array(value, mask=True) if kind == "masked" else value.astype(complex)
    state = SimpleNamespace(
        listpostlpostotl=np.array([-1.0]),
        listpostdictelem=[[{"xpos": values[0], "ypos": values[1]}]],
        dictglob={"poststkscond": [{"xpos": values[2], "ypos": values[3]}]},
        prvl=values[4],
    )
    original = tdpy.numerics.has_masked_or_complex_values
    calls = []

    def record(value):
        calls.append(value)
        return original(value)

    monkeypatch.setattr(tdpy.numerics, "has_masked_or_complex_values", record)
    if invalid_index is None:
        module.plot_most_likely_vs_condensed(state, tmp_path / "comparison.png")
    else:
        with pytest.raises(ValueError, match="coordinate|frequencies"):
            module.plot_most_likely_vs_condensed(state, tmp_path / "comparison.png")
    assert len(calls) == (5 if invalid_index is None else invalid_index + 1)
    for index, value in enumerate(calls):
        expected = values[index][0] if index in (2, 3) else values[index]
        np.testing.assert_equal(value, expected)


def test_gaussian_mixture_comparison_uses_available_medians_with_missing_uncertainty_bounds(tmp_path):
    from types import SimpleNamespace

    script_path = REPOSITORY_ROOT / "examples" / "gaussian_mixture_catalog" / "gaussian_mixture_catalog.py"
    module = load_example_module("pcat_gaussian_available_position_medians", script_path)
    coordinates = np.ma.array([0.1, 0.0, 0.0], mask=[False, True, True])
    original_data = coordinates.data.copy()
    original_mask = coordinates.mask.copy()
    state = SimpleNamespace(
        listpostlpostotl=np.array([-1.0]),
        listpostdictelem=[[{"xpos": np.array([0.1]), "ypos": np.array([0.2])}]],
        dictglob={"poststkscond": [{"xpos": coordinates, "ypos": np.array([0.2, np.nan, np.nan])}]},
        prvl=np.array([0.8]),
    )
    result = module.plot_most_likely_vs_condensed(state, tmp_path / "comparison.png")
    np.testing.assert_array_equal(result["condensed_positions"], [[0.1, 0.2]])
    np.testing.assert_array_equal(coordinates.data, original_data)
    np.testing.assert_array_equal(coordinates.mask, original_mask)


@pytest.mark.parametrize("probabilities, expected_index", [
    (np.ma.array([-3.0, 99.0, -1.0], mask=[False, True, False]), 2),
    (np.ma.array([-3.0, -1.0, -2.0], mask=False), 1),
    (np.array([-3.0, np.nan, -1.0]), 2),
    (np.array([-3.0, np.inf, -1.0]), 2),
])
def test_gaussian_mixture_comparison_excludes_masked_log_probabilities(tmp_path, probabilities, expected_index):
    from types import SimpleNamespace

    script_path = REPOSITORY_ROOT / "examples" / "gaussian_mixture_catalog" / "gaussian_mixture_catalog.py"
    module = load_example_module("pcat_gaussian_masked_log_probability", script_path)
    original_data = np.ma.getdata(probabilities).copy()
    original_mask = np.ma.getmaskarray(probabilities).copy()
    state = SimpleNamespace(
        listpostlpostotl=probabilities,
        listpostdictelem=[
            [{"xpos": np.array([0.0]), "ypos": np.array([0.0])}],
            [{"xpos": np.array([9.0]), "ypos": np.array([9.0])}],
            [{"xpos": np.array([0.1]), "ypos": np.array([0.2])}],
        ],
        dictglob={"poststkscond": [{"xpos": np.array([0.1, 0.1, 0.1]), "ypos": np.array([0.2, 0.2, 0.2])}]},
        prvl=np.array([0.8]),
    )
    result = module.plot_most_likely_vs_condensed(state, tmp_path / "comparison.png")
    assert result["best_sample_index"] == expected_index
    best = state.listpostdictelem[expected_index][0]
    np.testing.assert_array_equal(result["best_positions"], np.column_stack((best["xpos"], best["ypos"])))
    np.testing.assert_array_equal(np.ma.getdata(probabilities), original_data)
    np.testing.assert_array_equal(np.ma.getmaskarray(probabilities), original_mask)


@pytest.mark.parametrize("probabilities", [
    np.ma.array([-1.0], mask=[True]), np.array([np.nan]), np.array([-1.0 + 0.1j]),
])
def test_gaussian_mixture_comparison_rejects_unusable_log_probabilities(tmp_path, probabilities):
    from types import SimpleNamespace

    script_path = REPOSITORY_ROOT / "examples" / "gaussian_mixture_catalog" / "gaussian_mixture_catalog.py"
    module = load_example_module("pcat_gaussian_unusable_log_probability", script_path)
    state = SimpleNamespace(
        listpostlpostotl=probabilities,
        listpostdictelem=[[{"xpos": np.array([0.1]), "ypos": np.array([0.2])}]],
        dictglob={"poststkscond": [{"xpos": np.array([0.1, 0.1, 0.1]), "ypos": np.array([0.2, 0.2, 0.2])}]},
        prvl=np.array([0.8]),
    )
    output_path = tmp_path / "invalid_comparison.png"
    with pytest.raises(ValueError, match="finite|real"):
        module.plot_most_likely_vs_condensed(state, output_path)
    assert not output_path.exists()


@pytest.mark.parametrize("frequencies", [
    np.array([-0.1]), np.array([1.1]), np.array([np.nan]), np.array([np.inf]),
    np.ma.array([0.8], mask=[True]), np.array([0.8], dtype=complex),
])
@pytest.mark.parametrize("existing_output", [False, True])
def test_gaussian_mixture_comparison_rejects_invalid_association_fraction(tmp_path, frequencies, existing_output):
    from types import SimpleNamespace

    script_path = REPOSITORY_ROOT / "examples" / "gaussian_mixture_catalog" / "gaussian_mixture_catalog.py"
    module = load_example_module("pcat_gaussian_invalid_frequency", script_path)
    state = SimpleNamespace(
        listpostlpostotl=np.array([-1.0]),
        listpostdictelem=[[{"xpos": np.array([0.1]), "ypos": np.array([0.2])}]],
        dictglob={"poststkscond": [{"xpos": np.array([0.1, 0.1, 0.1]), "ypos": np.array([0.2, 0.2, 0.2])}]},
        prvl=frequencies,
    )
    output_path = tmp_path / "invalid_comparison.png"
    original = b"existing comparison artifact"
    if existing_output:
        print(f"Writing to {output_path}...")
        output_path.write_bytes(original)
    with pytest.raises(ValueError, match="frequenc|fraction|zero|one"):
        module.plot_most_likely_vs_condensed(state, output_path)
    if existing_output:
        print(f"Reading from {output_path}...")
        assert output_path.read_bytes() == original
    else:
        assert not output_path.exists()


@pytest.mark.parametrize("frequencies", [[0.8, 0.55], [0.0, 1.0]])
def test_gaussian_mixture_catalog_comparison_uses_best_sample_and_condensed_positions(tmp_path, frequencies):
    from types import SimpleNamespace

    script_path = (
        REPOSITORY_ROOT
        / "examples"
        / "gaussian_mixture_catalog"
        / "gaussian_mixture_catalog.py"
    )
    module = load_example_module("pcat_gaussian_catalog_comparison", script_path)
    state = SimpleNamespace(
        listpostlpostotl=np.array([[-3.0], [-1.0], [-2.0]]),
        listpostdictelem=[
            [{"xpos": np.array([0.0]), "ypos": np.array([0.0])}],
            [{"xpos": np.array([0.2, 0.4]), "ypos": np.array([0.1, 0.3])}],
            [{"xpos": np.array([0.1]), "ypos": np.array([0.2])}],
        ],
        dictglob={"poststkscond": [
            {"xpos": np.array([0.25, 0.2, 0.3]), "ypos": np.array([0.2, 0.1, 0.3])},
            {"xpos": np.array([0.45, 0.4, 0.5]), "ypos": np.array([0.35, 0.3, 0.4])},
        ]},
        prvl=np.array(frequencies),
    )

    result = module.plot_most_likely_vs_condensed(
        state, tmp_path / "most_likely_vs_condensed_catalog.png",
    )

    assert result["best_sample_index"] == 1
    assert result["best_sample_metric"] == "posterior"
    np.testing.assert_array_equal(result["best_positions"], [[0.2, 0.1], [0.4, 0.3]])
    np.testing.assert_array_equal(result["condensed_positions"], [[0.25, 0.2], [0.45, 0.35]])
    np.testing.assert_array_equal(result["association_frequencies"], frequencies)
    assert result["output_path"].is_file()
    with Image.open(result["output_path"]) as image:
        assert image.width > 400 and image.height > 300


def test_gaussian_mixture_comparison_selects_likelihood_not_posterior(tmp_path):
    from types import SimpleNamespace

    script_path = REPOSITORY_ROOT / "examples/gaussian_mixture_catalog/gaussian_mixture_catalog.py"
    module = load_example_module("pcat_gaussian_likelihood_comparison", script_path)
    state = SimpleNamespace(
        listpostlliktotl=np.array([-3.0, -1.0]),
        listpostlpostotl=np.array([-1.0, -3.0]),
        listpostdictelem=[
            [{"xpos": np.array([0.0]), "ypos": np.array([0.0])}],
            [{"xpos": np.array([0.2]), "ypos": np.array([0.3])}],
        ],
        dictglob={"poststkscond": [{"xpos": [0.2], "ypos": [0.3]}]},
        prvl=np.array([0.8]),
    )
    result = module.plot_most_likely_vs_condensed(state, tmp_path / "comparison.png")
    assert result["best_sample_index"] == 1
    assert result["best_sample_metric"] == "likelihood"
    np.testing.assert_array_equal(result["best_positions"], [[0.2, 0.3]])


@pytest.mark.parametrize("scores", [
    np.ma.array([-1.0], mask=[True]), np.array([np.nan]),
    np.array([-1.0 + 0.1j]), np.array([-1.0, -2.0]),
])
def test_gaussian_mixture_comparison_rejects_bad_likelihoods(tmp_path, scores):
    from types import SimpleNamespace

    script_path = REPOSITORY_ROOT / "examples/gaussian_mixture_catalog/gaussian_mixture_catalog.py"
    module = load_example_module("pcat_gaussian_invalid_likelihood", script_path)
    state = SimpleNamespace(
        listpostlliktotl=scores, listpostlpostotl=np.array([-1.0]),
        listpostdictelem=[[{"xpos": np.array([0.1]), "ypos": np.array([0.2])}]],
        dictglob={"poststkscond": [{"xpos": [0.1], "ypos": [0.2]}]},
        prvl=np.array([0.8]),
    )
    output_path = tmp_path / "invalid.png"
    with pytest.raises(ValueError, match="finite|real|match"):
        module.plot_most_likely_vs_condensed(state, output_path)
    assert not output_path.exists()


def test_gaussian_mixture_comparison_reuses_completed_empty_summary(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import pcat.main

    script_path = REPOSITORY_ROOT / "examples" / "gaussian_mixture_catalog" / "gaussian_mixture_catalog.py"
    module = load_example_module("pcat_gaussian_completed_empty_summary", script_path)
    state = SimpleNamespace(
        listpostlpostotl=np.array([-1.0]),
        listpostdictelem=[[{"xpos": np.array([]), "ypos": np.array([])}]],
        dictglob={"poststkscond": []}, prvl=np.array([]), numbstkscond=0,
    )
    monkeypatch.setattr(pcat.main, "readfile", lambda _: state)

    def unexpected_condensation(*args, **kwargs):
        pytest.fail("Completed empty summary was recomputed")

    monkeypatch.setattr(pcat.main, "retr_condcatl", unexpected_condensation)
    result = module.make_catalog_comparison(tmp_path, "completed_empty_run")
    assert result["condensed_positions"].shape == (0, 2)
    assert result["output_path"].is_file()


@pytest.mark.parametrize("summary_initialized", [False, True])
def test_gaussian_mixture_comparison_condenses_legacy_saved_state(tmp_path, monkeypatch, summary_initialized):
    from types import SimpleNamespace
    import pcat.main

    script_path = (
        REPOSITORY_ROOT
        / "examples"
        / "gaussian_mixture_catalog"
        / "gaussian_mixture_catalog.py"
    )
    module = load_example_module("pcat_gaussian_catalog_saved_comparison", script_path)
    state = SimpleNamespace(
        listpostlpostotl=np.array([[-2.0]]),
        listpostdictelem=[[{"xpos": np.array([0.1]), "ypos": np.array([0.2])}]],
        dictglob={"poststkscond": []} if summary_initialized else {},
    )
    condensation_calls = []

    def condense(posterior):
        condensation_calls.append(posterior)
        posterior.dictglob["poststkscond"] = [{
            "xpos": np.array([0.1, 0.1, 0.1]),
            "ypos": np.array([0.2, 0.2, 0.2]),
        }]
        posterior.prvl = np.array([1.0])

    monkeypatch.setattr(pcat.main, "readfile", lambda _: state)
    monkeypatch.setattr(pcat.main, "retr_condcatl", condense)

    result = module.make_catalog_comparison(tmp_path, "legacy_run")

    assert condensation_calls == [state]
    assert result["best_sample_index"] == 0
    assert result["output_path"].is_file()


def test_voigt_smoke_configuration_enables_animation(monkeypatch, tmp_path):
    script_path = (
        REPOSITORY_ROOT
        / "examples"
        / "voigt_spectral_line_catalog"
        / "voigt_spectral_line_catalog.py"
    )
    module = load_example_module("pcat_voigt_example", script_path)
    monkeypatch.setattr(module, "__file__", str(tmp_path / "voigt_spectral_line_catalog.py"))
    captured = {}
    monkeypatch.setattr(
        module.sampling,
        "sample",
        lambda **configuration: captured.update(configuration),
    )

    module.run_voigt_profile_detection(smoke=True)

    assert captured["numbswep"] == 120_000
    assert captured["numbburn"] == 60_000
    assert captured["numbsamp"] == 4_000
    assert captured["boolcheckconv"] is False
    assert captured["numbframanim"] == 24
    assert captured["numbswepplot"] == 10_000
    assert captured["makeanim"] is True
    assert captured["truenumbelempop0"] == 2
    assert captured["dictfitt"]["typeelem"] == ["lghtlinevoig"]


def test_daylan2017_frames_sum_real_counts_and_preserve_earlier_files(tmp_path, monkeypatch):
    import hashlib
    from types import SimpleNamespace
    from unittest.mock import Mock
    from pcat import plotting
    from tdpy.paths import utc_microsecond_timestamp
    from tdpy.serialization import sha256_bytes

    path = REPOSITORY_ROOT / "examples/daylan+2017_fermi_point_sources/daylan+2017_fermi_point_sources.py"
    module = load_example_module("pcat_fermi_frame_check", path)
    example_root = tmp_path / 'daylan+2017_fermi_point_sources'
    module.OUTPUT_ROOT = example_root
    assert module.utc_microsecond_timestamp is utc_microsecond_timestamp
    assert module.sha256_bytes is sha256_bytes
    shared_hash = Mock(wraps=sha256_bytes)
    monkeypatch.setattr(module, "sha256_bytes", shared_hash)
    shared_time = Mock(return_value="20261124_120102_000003")
    monkeypatch.setattr(module, "utc_microsecond_timestamp", shared_time)
    directory = example_root / "visuals"
    directory.mkdir(parents=True)
    old = directory / "pcat_fermi_ngpc_sources_swep000000001.png"
    old.write_bytes(b"preserved older frame")
    counts = np.arange(24, dtype=float).reshape(3, 4, 2) + 20
    original = counts.copy()
    sources = {"flux": np.array([1.0, 2.0]), "xpos": np.array([0.01, -0.02]),
               "ypos": np.array([0.02, 0.01])}
    snapshots = [{"cntrswep": 1, "dictelem": [sources]},
                 {"cntrswep": 2, "dictelem": [{**sources, "xpos": sources["xpos"] + 0.05}]}]
    monkeypatch.setattr(plotting, "animation_states", lambda *args, **kwargs: snapshots)
    monkeypatch.setattr(plotting, "animation_phase_label", lambda snapshot, **kwargs: "Posterior sample")
    import matplotlib.pyplot as plt
    save = plt.Figure.savefig
    scales = []

    def check_and_save(figure, destination, **kwargs):
        image = figure.axes[0].images[0]
        np.testing.assert_array_equal(image.get_array(), np.arcsinh(counts.sum(axis=(0, 2)).reshape(2, 2)).T)
        scales.append(image.get_clim())
        return save(figure, destination, **kwargs)

    monkeypatch.setattr(plt.Figure, "savefig", check_and_save)
    paths = module.render_source_frames(SimpleNamespace(cntpdata=counts), provenance={"kind": "test fixture"})
    shared_hash.assert_called_once_with(counts.tobytes())
    assert len(paths) == 2 and all(path.is_file() for path in paths)
    shared_time.assert_called_once_with()
    assert all("20261124_120102_000003" in path.name for path in paths)
    manifest_path = example_root / "data" / "pcat_fermi_ngpc_frames_20261124_120102_000003.json"
    assert manifest_path.is_file()
    assert scales[0] == scales[1]
    assert scales[0] == (np.arcsinh(counts.sum(axis=(0, 2)).min()), np.arcsinh(counts.sum(axis=(0, 2)).max()))
    assert old.read_bytes() == b"preserved older frame"
    np.testing.assert_array_equal(counts, original)
    import json
    manifest = json.loads(manifest_path.read_text())
    assert manifest["native_frame_paths"] == [path.name for path in paths]
    assert manifest["native_frame_sha256"] == {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}
    from tdpy.serialization import file_sha256
    from tdpy.verbosity import print
    assert module.file_sha256 is file_sha256
    print(f"Reading from {path}...")
    assert manifest["source_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert manifest["count_cube_shape"] == [3, 4, 2]
    assert manifest["count_cube_sha256"] == hashlib.sha256(counts.tobytes()).hexdigest()
    assert manifest["projected_count_max"] == counts.sum(axis=(0, 2)).max()
    assert manifest["native_run_provenance"] == {"kind": "test fixture"}
    panel = plotting.PosteriorAnimationPanel(
        "Fermi fixture", "visuals/pcat_fermi_ngpc_sources_*_swep*.png",
        manifest_pattern="data/fermi_ngpc_frames_*.json", manifest_key="native")
    assert plotting._animation_frame_paths(panel, example_root) == paths
    assert plotting._animation_frame_paths(plotting.POSTERIOR_ANIMATION_PANELS[1], tmp_path) == paths
    with pytest.raises(FileExistsError, match='Refusing to overwrite'):
        module.render_source_frames(SimpleNamespace(cntpdata=counts))
    next_tag = '20261124_120102_000004'
    shared_time.return_value = next_tag
    occupied = directory / paths[0].name.replace('20261124_120102_000003', next_tag)
    occupied.symlink_to(tmp_path / 'missing-target')
    with pytest.raises(FileExistsError):
        module.render_source_frames(SimpleNamespace(cntpdata=counts))
    assert occupied.is_symlink() and not (tmp_path / 'missing-target').exists()
    paths[1].write_bytes(paths[0].read_bytes())
    with pytest.raises(RuntimeError, match='recorded provenance'):
        plotting._animation_frame_paths(plotting.POSTERIOR_ANIMATION_PANELS[1], tmp_path)


def test_daylan2017_reproduction_uses_new_run_names_without_deleting_cache(tmp_path, monkeypatch):
    from pcat import sampling
    from tdpy.paths import utc_microsecond_timestamp
    path = REPOSITORY_ROOT / "examples/daylan+2017_fermi_point_sources/daylan+2017_fermi_point_sources.py"
    module = load_example_module("pcat_fermi_fresh_runs", path)
    module.OUTPUT_ROOT = tmp_path
    assert module.utc_microsecond_timestamp is utc_microsecond_timestamp
    old = tmp_path / "earlier_posterior"
    old.write_bytes(b"preserved scientific result")
    calls = []
    monkeypatch.setattr(sampling, "sample", lambda **kwargs: calls.append(kwargs) or kwargs)
    module.run_reproduction(smoke=True)
    module.run_reproduction(smoke=True)
    assert calls[0]["strgcnfg"] != calls[1]["strgcnfg"]
    assert all(call["strgcnfg"].startswith(module.RUN_NAME + "_") for call in calls)
    assert all(utc_microsecond_timestamp(call["strgcnfg"][len(module.RUN_NAME) + 1:])
               == call["strgcnfg"][len(module.RUN_NAME) + 1:] for call in calls)
    assert old.read_bytes() == b"preserved scientific result"


def test_daylan2017_configuration_preserves_published_mock_assumptions():
    script_path = (
        REPOSITORY_ROOT / "examples" / "daylan+2017_fermi_point_sources"
        / "daylan+2017_fermi_point_sources.py"
    )
    module = load_example_module("pcat_daylan2017_reproduction", script_path)

    full = module.build_configuration()
    smoke = module.build_configuration(smoke=True, typefileplot="pdf")
    quick = module.build_configuration(quick=True)

    assert full["typeexpr"] == "ferm"
    assert full["truenumbelempop0"] == 300
    assert full["truemaxmnumbelempop0"] == 300
    assert full["numbelempop0reg0"] == 300
    assert full["truefluxdistslop"] == pytest.approx(-1.8)
    assert full["typeelem"] == ["lghtpnts"]
    assert full["typepixl"] == "cart"
    assert full["boolforccart"] is True
    assert np.rad2deg(full["maxmgangdata"]) == pytest.approx(20.0)
    assert len(full["indxenerincl"]) == 3
    assert len(full["indxdqltincl"]) == 2
    assert full["fermscalfact"].shape == (3, 2)
    assert full["dicttrue"]["psfpexpr"].shape == (30,)
    assert full["dicttrue"]["listnamediff"] == ["back0000", "back0001"]
    assert full["numbsidecart"] == 100
    assert full["numbswep"] == 1_000_000
    assert full["numbsamp"] == 10_000
    assert full["pathbase"] == str(
        REPOSITORY_ROOT / "examples" / "daylan+2017_fermi_point_sources"
    )
    assert full["boolcondcatl"] is True
    assert smoke["truenumbelempop0"] == 40
    assert smoke["numbelempop0reg0"] == 40
    assert smoke["numbsidecart"] == 48
    assert smoke["numbswep"] == 10_000
    assert smoke["numbsamp"] == 1_000
    assert smoke["numbswepplot"] == 1_000
    assert smoke["probtran"] == pytest.approx(0.7)
    assert smoke["probspmr"] == pytest.approx(0.4)
    assert smoke["boolcondcatl"] is True
    assert smoke["makeanim"] is True
    assert smoke["typefileplot"] == "pdf"
    assert quick["truenumbelempop0"] == 300
    assert quick["numbelempop0reg0"] == 300
    assert quick["numbsidecart"] == 48
    assert quick["numbswep"] == 10_000
    assert quick["numbsamp"] == 1_000
    assert quick["truefluxdistslop"] == pytest.approx(-1.8)
    assert len(quick["indxenerincl"]) == 3
    assert len(quick["indxdqltincl"]) == 2

    diffuse_template = smoke["dicttrue"]["sbrtbacknorm"][1]
    assert diffuse_template.shape == (3, 48**2, 2)
    assert np.mean(diffuse_template, axis=1) == pytest.approx(np.ones((3, 2)))
    assert np.std(diffuse_template[1, :, 0]) > 0.15


@pytest.mark.parametrize('exponent', [-1.8, -1.0, -1.00000000000001, None])
def test_daylan2017_native_mock_uses_configured_flux_distribution(tmp_path, exponent):
    from pcat.main import readfile, retr_lprielem
    from pcat.sampling import sample

    script = REPOSITORY_ROOT / 'examples/daylan+2017_fermi_point_sources/daylan+2017_fermi_point_sources.py'
    module = load_example_module('pcat_fermi_flux_distribution', script)
    configuration = module.build_configuration(smoke=True)
    template = module.build_ngpc_diffuse_template(8)
    model = dict(configuration['dicttrue'], sbrtbacknorm=[np.ones_like(template), template],
                 typemodlpsfn='singgaus', psfpexpr=np.full(6, 0.13))
    configuration.update(
        numbsidecart=8, truenumbelempop0=4, truemaxmnumbelempop0=4, numbelempop0reg0=4,
        fittminmnumbelempop0=0, fittmaxmnumbelempop0=6, dicttrue=model, dictfitt=model,
        fermscalfact=np.ones((3, 2)), numbswep=12, numbburn=4, numbsamp=8, numbproc=1,
        boolcondcatl=False, boolmakeplot=False, boolmakeplotinit=False,
        boolmakeplotfram=False, boolmakeplotfinlpost=False, makeanim=False,
        pathbase=str(tmp_path), strgcnfg='fermi_flux_distribution_test',
    )
    if exponent is None:
        configuration.pop('truefluxdistslop')
    else:
        configuration['truefluxdistslop'] = exponent
    run = sample(**configuration)
    posterior = readfile(run.pathoutpcnfg + 'gdatfinlpost')
    indices = posterior.true.this.indxparagenrelemfull[0]['flux']
    quantiles = posterior.true.this.paragenrunitfull[indices]
    lower, upper = posterior.true.minmpara.flux, posterior.true.maxmpara.flux
    if exponent is None or exponent == -1.0:
        expected = lower * (upper / lower)**quantiles
    else:
        power = exponent + 1.0
        expected = lower * np.exp(np.log1p(quantiles * np.expm1(power * np.log(upper / lower))) / power)
    np.testing.assert_allclose(posterior.true.this.dictelem[0]['flux'], expected, rtol=1e-13, atol=0)
    assert posterior.fitt.scalpara.genrelem[0][posterior.fitt.namepara.genrelem[0].index('flux')] == 'logt'
    scaling = posterior.true.scalpara.genrelem[0][posterior.true.namepara.genrelem[0].index('flux')]
    assert scaling == ('logt' if exponent is None else 'powrfix')
    if exponent is not None:
        flux = posterior.true.this.dictelem[0]['flux']
        integral = (np.log(upper / lower) if exponent == -1.0
                else lower**power * np.expm1(power * np.log(upper / lower)) / power)
        expected_log_prior = np.sum(exponent * np.log(flux) - np.log(integral))
        actual = retr_lprielem(posterior, 'true', 0, 0, 'flux', 'powrfix',
                               posterior.true.this.paragenrscalfull, posterior.true.this.dictelem,
                               posterior.true.this.numbelem)
        np.testing.assert_allclose(actual, expected_log_prior, rtol=1e-14)


@pytest.mark.parametrize('exponent', [True, 1j, np.nan, np.inf, np.ma.masked, [1.0, 2.0], '1.8'])
def test_daylan2017_native_mock_rejects_invalid_flux_exponents(tmp_path, monkeypatch, exponent):
    from unittest.mock import Mock
    import pcat.main as pcat_main
    from pcat.sampling import sample
    from tdpy.numerics import has_masked_or_complex_values

    script = REPOSITORY_ROOT / 'examples/daylan+2017_fermi_point_sources/daylan+2017_fermi_point_sources.py'
    module = load_example_module('pcat_fermi_invalid_flux_distribution', script)
    configuration = module.build_configuration(smoke=True)
    configuration.update(truefluxdistslop=exponent, pathbase=str(tmp_path), numbproc=1,
                         boolmakeplot=False, boolmakeplotinit=False,
                         boolmakeplotfram=False, boolmakeplotfinlpost=False, makeanim=False)
    assert pcat_main.has_masked_or_complex_values is has_masked_or_complex_values
    shared = Mock(wraps=has_masked_or_complex_values)
    monkeypatch.setattr(pcat_main, 'has_masked_or_complex_values', shared)
    with pytest.raises(ValueError, match='truefluxdistslop must be a finite real scalar'):
        sample(**configuration)
    assert any(call.args[0] is exponent for call in shared.call_args_list)


@pytest.mark.parametrize('exponent', [-1000.0, 1000.0, 1e300])
def test_daylan2017_native_mock_rejects_unrepresentable_flux_exponents(tmp_path, exponent):
    from pcat.sampling import sample

    script = REPOSITORY_ROOT / 'examples/daylan+2017_fermi_point_sources/daylan+2017_fermi_point_sources.py'
    module = load_example_module('pcat_fermi_extreme_flux_distribution', script)
    configuration = module.build_configuration(smoke=True)
    configuration.update(truefluxdistslop=exponent, pathbase=str(tmp_path), numbproc=1,
                         boolmakeplot=False, boolmakeplotinit=False,
                         boolmakeplotfram=False, boolmakeplotfinlpost=False, makeanim=False)
    with pytest.raises(ValueError, match='truefluxdistslop.*numerical range'):
        sample(**configuration)


def test_daylan2017_notebook_uses_native_posterior_without_overwriting_figures(tmp_path, monkeypatch):
    import nbformat
    from pcat.sampling import sample

    script = REPOSITORY_ROOT / 'examples/daylan+2017_fermi_point_sources/daylan+2017_fermi_point_sources.py'
    notebook = script.with_suffix('.ipynb')
    module = load_example_module('pcat_fermi_notebook_run', script)
    configuration = module.build_configuration(smoke=True)
    template = module.build_ngpc_diffuse_template(8)
    model = dict(configuration['dicttrue'], sbrtbacknorm=[np.ones_like(template), template],
                 typemodlpsfn='singgaus', psfpexpr=np.full(6, 0.13))
    configuration.update(
        numbsidecart=8, truenumbelempop0=4, truemaxmnumbelempop0=4, numbelempop0reg0=4,
        fittminmnumbelempop0=1, fittmaxmnumbelempop0=6, dicttrue=model, dictfitt=model,
        fermscalfact=np.ones((3, 2)), numbswep=12, numbburn=4, numbsamp=8, numbproc=1,
        boolcondcatl=False, boolmakeplot=False, boolmakeplotinit=False,
        boolmakeplotfram=False, boolmakeplotfinlpost=False, makeanim=False,
        pathbase=str(tmp_path), strgcnfg='fermi_notebook_test',
    )
    example_root = tmp_path / 'examples/daylan+2017_fermi_point_sources'
    old_figure = example_root / 'visuals/fermi_mock_figure5_style.png'
    old_figure.parent.mkdir(parents=True)
    old_figure.write_bytes(b'preserved historical figure')
    namespace = vars(module).copy()
    namespace['OUTPUT_ROOT'] = example_root
    namespace['run_reproduction'] = lambda quick: sample(**configuration)
    monkeypatch.setattr(demo, 'load_example_namespace', lambda relative_path: namespace)
    monkeypatch.setattr(demo, '__file__', str(tmp_path / 'pcat/demo.py'))
    monkeypatch.setattr('IPython.display.display', lambda figure: None)

    execution = {}
    for cell in nbformat.read(notebook, as_version=4).cells:
        if cell.cell_type == 'code':
            exec(compile(cell.source, str(notebook), 'exec'), execution)

    assert old_figure.read_bytes() == b'preserved historical figure'
    output = example_root / 'visuals'
    assert {path.name for path in output.glob('*.png')} == {
        'fermi_mock_figure5_style.png',
        'fermi_mock_fermi_notebook_test_posterior_diagnostics.png',
        'fermi_mock_figure5_style_fermi_notebook_test.png',
        'fermi_mock_figure7_style_fermi_notebook_test.png',
        'fermi_mock_figure11_style_fermi_notebook_test.png',
        'fermi_mock_log_likelihood_fermi_notebook_test.png',
    }
    assert len(execution['posterior'].listpostdictelem) == 8
    diagnostic_path = output / 'fermi_mock_fermi_notebook_test_posterior_diagnostics.png'
    original = diagnostic_path.read_bytes()
    diagnostic_cell = nbformat.read(notebook, as_version=4).cells[3]
    with pytest.raises(FileExistsError):
        exec(compile(diagnostic_cell.source, str(notebook), 'exec'), execution)
    assert diagnostic_path.read_bytes() == original
    diagnostic_path.unlink()
    diagnostic_path.symlink_to(output / 'missing_target.png')
    with pytest.raises(FileExistsError):
        exec(compile(diagnostic_cell.source, str(notebook), 'exec'), execution)
    assert diagnostic_path.is_symlink()
    figure = execution['plt'].figure()
    with pytest.raises(FileExistsError):
        execution['save_and_show'](figure, 'fermi_mock_figure5_style.png')
    execution['plt'].close(figure)


@pytest.mark.parametrize(('time_tag', 'error_type'), [
    ('bad', ValueError), ('20260230_120000', ValueError), ('20261125_12345', ValueError), (42, TypeError),
])
def test_proposal_example_rejects_bad_timestamp_before_run(tmp_path, monkeypatch, time_tag, error_type):
    from unittest.mock import Mock
    from pcat import main
    from tdpy.paths import utc_roundtrip_second_timestamp

    script = REPOSITORY_ROOT / 'examples/proposal_state_animation/proposal_state_animation.py'
    module = load_example_module('pcat_proposal_timestamp_example', script)
    assert module.utc_roundtrip_second_timestamp is utc_roundtrip_second_timestamp
    shared = Mock(wraps=utc_roundtrip_second_timestamp)
    path_builder = Mock(side_effect=AssertionError('Invalid timestamp reached run creation'))
    monkeypatch.setattr(module, 'utc_roundtrip_second_timestamp', shared)
    monkeypatch.setattr(main, 'retr_pathrun', path_builder)
    monkeypatch.setattr(module, 'EXAMPLE_PATH', tmp_path)
    with pytest.raises(error_type):
        module.run_example(120, time_tag=time_tag)
    shared.assert_called_once_with(time_tag)
    path_builder.assert_not_called()
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize('relative', [
    'mismodeling_flare_catalog/mismodeling_flare_catalog.py',
    'neural_proposal_efficiency/neural_posterior_diffusion.py',
    'sampler_comparison_emcee_dynesty/sampler_comparison_emcee_dynesty.py',
])
def test_example_source_provenance_uses_shared_hash(relative):
    import ast
    import hashlib
    from unittest.mock import Mock
    from tdpy.serialization import file_sha256
    from tdpy.verbosity import print

    source = REPOSITORY_ROOT / 'examples' / relative
    print(f'Reading from {source}...')
    tree = ast.parse(source.read_text(), filename=str(source))
    expression = next(value for node in ast.walk(tree) if isinstance(node, ast.Dict)
                      for key, value in zip(node.keys, node.values)
                      if isinstance(key, ast.Constant) and key.value == 'source_sha256')
    module = load_example_module('pcat_example_hash_check', source)
    assert module.file_sha256 is file_sha256
    shared = Mock(wraps=file_sha256)
    actual = eval(compile(ast.Expression(body=expression), str(source), 'eval'),
                  {'__file__': str(source), 'Path': Path, 'file_sha256': shared})
    print(f'Reading from {source}...')
    assert actual == hashlib.sha256(source.read_bytes()).hexdigest()
    shared.assert_called_once_with(source)


def test_proposal_provenance_uses_shared_hashes_without_changing_record():
    import ast
    import hashlib
    from unittest.mock import Mock
    from pcat.main import readfile
    from tdpy.serialization import file_sha256
    from tdpy.verbosity import print

    source = REPOSITORY_ROOT / 'examples/proposal_state_animation/proposal_state_animation.py'
    print(f'Reading from {source}...')
    tree = ast.parse(source.read_text(), filename=str(source))
    assignment = next(node for node in ast.walk(tree) if isinstance(node, ast.Assign)
                      and any(isinstance(target, ast.Name) and target.id == 'record' for target in node.targets))
    module = load_example_module('pcat_proposal_hash_example', source)
    assert module.file_sha256 is file_sha256
    shared = Mock(wraps=file_sha256)
    namespace = {'__file__': str(source), 'Path': Path, 'readfile': readfile, 'file_sha256': shared,
                 'run_name': 'example', 'time_tag': '20261125_123456', 'number_sweeps': 120,
                 'proposal_counts': {'birth': 1}, 'accepted': np.array([True, False])}
    exec(compile(ast.Module(body=[assignment], type_ignores=[]), str(source), 'exec'), namespace)
    record = namespace['record']
    sampler_source = Path(readfile.__code__.co_filename)
    for field, file_path in [('source_sha256', source), ('sampler_source_sha256', sampler_source)]:
        print(f'Reading from {file_path}...')
        assert record[field] == hashlib.sha256(file_path.read_bytes()).hexdigest()
    assert record['accepted_proposals'] == record['rejected_proposals'] == 1
    assert shared.call_count == 2


def test_proposal_example_preserves_existing_run_before_sampling(tmp_path, monkeypatch):
    from pcat.main import retr_pathrun

    script = REPOSITORY_ROOT / "examples/proposal_state_animation/proposal_state_animation.py"
    module = load_example_module("pcat_preserved_proposal_example", script)
    monkeypatch.setattr(module, "EXAMPLE_PATH", tmp_path)
    tag = "20261025_120000"
    root = Path(retr_pathrun(tmp_path, f"{module.RUN_NAME}_{tag}"))
    cache = root / "data/outp"
    cache.mkdir(parents=True)
    marker = cache / "keep.txt"
    marker.write_text("existing chain")
    with pytest.raises(FileExistsError):
        module.run_example(120, time_tag=tag)
    assert marker.read_text() == "existing chain"


@pytest.mark.parametrize('existing', ['file', 'dangling_symlink'])
def test_proposal_example_refuses_existing_summary_before_sampling(tmp_path, monkeypatch, existing):
    from unittest.mock import Mock

    script = REPOSITORY_ROOT / "examples/proposal_state_animation/proposal_state_animation.py"
    module = load_example_module("pcat_proposal_existing_summary", script)
    monkeypatch.setattr(module, "EXAMPLE_PATH", tmp_path)
    summary = tmp_path / 'data' / 'pcat_proposal_summary_20261129_123456.json'
    summary.parent.mkdir()
    if existing == 'file':
        summary.write_text('existing summary')
    else:
        summary.symlink_to(tmp_path / 'missing.json')
    sample = Mock()
    monkeypatch.setattr(module.sampling, 'sample', sample)

    with pytest.raises(FileExistsError, match='proposal summary'):
        module.run_example(24, time_tag='20261129_123456')
    sample.assert_not_called()
    if existing == 'file':
        assert summary.read_text() == 'existing summary'
    else:
        assert summary.is_symlink()


def test_proposal_example_copies_prefixed_animations(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace
    import pcat.main as pcat_main

    script = REPOSITORY_ROOT / "examples/proposal_state_animation/proposal_state_animation.py"
    module = load_example_module("pcat_proposal_prefixed_example", script)
    monkeypatch.setattr(module, "EXAMPLE_PATH", tmp_path)
    (tmp_path / "data").mkdir()
    (tmp_path / "visuals").mkdir()
    legacy_summary = tmp_path / 'data' / 'proposal_summary_20261129_123456.json'
    legacy_summary.write_text('older summary')
    monkeypatch.setattr(module, "load_example_namespace", lambda name: {
        "build_configurations": lambda: ({}, {"nomi": {}}, None),
    })

    def fake_sample(**configuration):
        root = Path(pcat_main.retr_pathrun(tmp_path, configuration['strgcnfg']))
        animation_root = root / 'visuals' / 'post' / 'anim'
        animation_root.mkdir(parents=True)
        for name in ('pcat_proposal_sequence.gif', 'pcat_proposal_candidates.gif'):
            Image.new('RGB', (2, 2), 'red').save(animation_root / name)

    monkeypatch.setattr(module.sampling, 'sample', fake_sample)
    monkeypatch.setattr(pcat_main, 'readfile', lambda path: SimpleNamespace(
        listpostboolpropaccp=np.array([True, False]),
    ))
    monkeypatch.setattr(module, 'summarize_jacobian_acceptance', lambda worker: {})
    monkeypatch.setattr(module, 'summarize_proposal_types', lambda worker: {'Birth': 1})
    monkeypatch.setattr(module, 'plot_jacobian_acceptance', lambda summary, path: path)
    monkeypatch.setattr(module, 'make_parameterization_jump_animation', lambda path: (
        path, {'attempts': [{'accepted_with_jacobian': True, 'accepted_without_jacobian': False}],
               'log_amplitude': 1.0},
    ))

    result = module.run_example(24, time_tag='20261129_123456')

    for key, name in (('posterior_animation', 'pcat_proposal_sequence_20261129_123456.gif'),
                      ('proposal_animation', 'pcat_proposal_candidates_20261129_123456.gif')):
        assert result[key] == tmp_path / 'visuals' / name
        assert result[key].is_file()
    record = json.loads((tmp_path / 'data' / 'pcat_proposal_summary_20261129_123456.json').read_text())
    assert record['time_tag'] == '20261129_123456'
    assert record['accepted_proposals'] == record['rejected_proposals'] == 1
    assert legacy_summary.read_text() == 'older summary'


def test_split_merge_jacobian_changes_counterfactual_acceptance_probability():
    from types import SimpleNamespace

    script = (
        REPOSITORY_ROOT / "examples" / "proposal_state_animation"
        / "proposal_state_animation.py"
    )
    module = load_example_module("pcat_jacobian_proposal_example", script)
    worker = SimpleNamespace(
        listpostindxproptype=np.array([3, 4, 3, 4]),
        listpostaccpprob=np.array([0.2, 0.2, 0.9, 1.0]),
        listpostaccplprb=np.log(np.array([0.2, 0.2, 0.9, 1.0])),
        listpostljcb=np.array([np.log(2.0), -np.log(2.0), 0.0, 0.0]),
        listpostboolpropaccp=np.array([False, False, True, True]),
        listpostboolpropfilt=np.ones(4),
    )

    summary = module.summarize_jacobian_acceptance(worker)

    assert summary["split"]["actual"].tolist() == pytest.approx([0.2, 0.9])
    assert summary["split"]["without_jacobian"].tolist() == pytest.approx([0.1, 0.9])
    assert summary["merge"]["actual"].tolist() == pytest.approx([0.2, 1.0])
    assert summary["merge"]["without_jacobian"].tolist() == pytest.approx([0.4, 1.0])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_jacobian_summary_uses_shared_finite_mask(dtype, monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock
    from tdpy.statistics import finite_pair_mask

    script = REPOSITORY_ROOT / 'examples/proposal_state_animation/proposal_state_animation.py'
    module = load_example_module('pcat_jacobian_finite_example', script)
    worker = SimpleNamespace(
        listpostindxproptype=np.array([3, 4, 3, 4, 3, 4, 3, 4]),
        listpostaccplprb=np.array([-.5, -.8, np.nan, -.1, -.2, np.inf, -.3, -.4], dtype=dtype),
        listpostljcb=np.array([.2, -.1, 0., np.inf, np.nan, 0., .1, -.2], dtype=dtype),
        listpostboolpropaccp=np.array([False, True, True, True, True, True, True, False]),
        listpostboolpropfilt=np.array([True, True, True, True, True, True, False, False]),
    )
    original = {name: values.copy() for name, values in vars(worker).items()}
    assert module.finite_pair_mask is finite_pair_mask
    shared = Mock(wraps=finite_pair_mask)
    monkeypatch.setattr(module, 'finite_pair_mask', shared)

    summary = module.summarize_jacobian_acceptance(worker)

    for move, name in ((3, 'split'), (4, 'merge')):
        selected = ((worker.listpostindxproptype == move) & worker.listpostboolpropfilt
                    & np.isfinite(worker.listpostaccplprb) & np.isfinite(worker.listpostljcb))
        log_acceptance = worker.listpostaccplprb[selected]
        jacobian = worker.listpostljcb[selected]
        expected = {
            'actual': np.exp(np.minimum(log_acceptance, 0.0)),
            'without_jacobian': np.exp(np.minimum(log_acceptance - jacobian, 0.0)),
            'log_acceptance': log_acceptance,
            'log_acceptance_without_jacobian': log_acceptance - jacobian,
            'jacobian': jacobian,
            'accepted': worker.listpostboolpropaccp[selected],
        }
        for field, values in expected.items():
            np.testing.assert_array_equal(summary[name][field], values)
            assert summary[name][field].dtype == values.dtype
    assert shared.call_count == 2
    for name, values in original.items():
        np.testing.assert_array_equal(getattr(worker, name), values)


def test_same_dimension_parameterization_jumps_show_jacobian_acceptance_effect(tmp_path, monkeypatch):
    from unittest.mock import Mock

    script = (
        REPOSITORY_ROOT / "examples" / "proposal_state_animation"
        / "proposal_state_animation.py"
    )
    module = load_example_module("pcat_parameterization_jacobian_example", script)
    summary = module.simulate_parameterization_jumps(number_jumps=32, amplitude=2.0, seed=9)

    assert all(
        attempt["log_target_ratio"] + attempt["log_jacobian"] == pytest.approx(0.0)
        for attempt in summary["attempts"]
    )
    assert all(attempt["probability_with_jacobian"] == pytest.approx(1.0)
               for attempt in summary["attempts"])
    reverse_no_jacobian = [
        attempt["probability_without_jacobian"]
        for attempt in summary["attempts"]
        if attempt["from_without_jacobian"] == 1
    ]
    assert reverse_no_jacobian
    assert all(value == pytest.approx(0.5) for value in reverse_no_jacobian)
    assert summary["states_with_jacobian"].tolist() == [index % 2 for index in range(33)]
    assert len(set(summary["states_without_jacobian"])) == 2
    assert np.mean(summary["states_without_jacobian"]) > 0.5

    draw_original = module.ImageDraw.Draw
    drawings = []

    def capture_drawing(image):
        drawing = Mock(wraps=draw_original(image))
        drawings.append(drawing)
        return drawing

    monkeypatch.setattr(module.ImageDraw, 'Draw', capture_drawing)
    legacy_animation = tmp_path / "parameterization_jacobian.gif"
    legacy_animation.write_bytes(b'older animation')
    animation_path, animation_summary = module.make_parameterization_jump_animation(
        legacy_animation, number_jumps=8, seed=9
    )
    assert animation_path == tmp_path / "pcat_parameterization_jacobian.gif"
    assert legacy_animation.read_bytes() == b'older animation'
    expected_axes = [(270, 425, 1170, 425), (270, 460, 1170, 460),
                     (270, 517, 1170, 517), (270, 552, 1170, 552)]
    assert len(drawings) == 9
    for frame_index, drawing in enumerate(drawings):
        amplitude_axes = {
            call.kwargs.get('fill'): call.args[0]
            for call in drawing.line.call_args_list
            if call.kwargs.get('fill') in ('#A51C30', '#087F72')
        }
        assert amplitude_axes == {
            '#A51C30': (145, 225, 535, 225),
            '#087F72': (745, 225, 1135, 225),
        }
        ticks = [call.args[0] for call in drawing.line.call_args_list
                 if call.kwargs.get('fill') == '#1E2A2A']
        assert ticks == [(x, 214, x, 237) for x in (145, 535, 745, 1135)]
        linear_x = round(145 + 390 * (animation_summary['amplitude'] - 1.0) / (np.e - 1.0))
        log_x = round(745 + 390 * animation_summary['log_amplitude'])
        for color, xpos in (('#A51C30', linear_x), ('#087F72', log_x)):
            markers = [call.args[0] for call in drawing.ellipse.call_args_list
                       if call.kwargs.get('fill') == color]
            assert markers == [(xpos - 11, 214, xpos + 11, 236)]
        axes = [call.args[0] for call in drawing.line.call_args_list
                if call.kwargs.get('fill') == '#D8DFDE']
        assert axes == expected_axes
        for color, states, baseline in (
                ('#0072B2', animation_summary['states_with_jacobian'], 425),
                ('#D17A00', animation_summary['states_without_jacobian'], 517)):
            markers = [call.args[0] for call in drawing.ellipse.call_args_list
                       if call.kwargs.get('fill') == color]
            expected_markers = []
            for index, state in enumerate(states[:frame_index + 1]):
                xpos = round(270 + 900 * index / 8)
                ypos = baseline + 35 * state
                expected_markers.append((xpos - 4, ypos - 4, xpos + 4, ypos + 4))
            assert markers == expected_markers
    with Image.open(animation_path) as animation:
        assert animation.n_frames == 9
        assert animation.size == (1280, 720)


def test_proposal_state_animation_counts_every_categorical_move():
    from types import SimpleNamespace

    script = (
        REPOSITORY_ROOT / "examples" / "proposal_state_animation"
        / "proposal_state_animation.py"
    )
    module = load_example_module("pcat_proposal_coverage_example", script)
    worker = SimpleNamespace(
        listpostindxproptype=np.array([0, 1, 2, 3, 4, 5, 0, 3]),
    )

    counts = module.summarize_proposal_types(worker)

    assert counts == {
        "Within-model proposal": 2,
        "Birth proposal": 1,
        "Death proposal": 1,
        "Split proposal": 2,
        "Merge proposal": 1,
        "Jump proposal": 1,
    }


def test_log_acceptance_trace_is_not_summarized_as_a_posterior_parameter():
    from types import SimpleNamespace

    from pcat.main import _retr_posterior_summary_channels

    channels = _retr_posterior_summary_channels(
        SimpleNamespace(),
        SimpleNamespace(liststrgchan=["accplprb", "accpprob", "lliktotl"]),
        "post",
    )

    assert channels == ["accpprob", "lliktotl"]


def test_daylan2018_smoke_configuration_generates_proposal_animation(tmp_path, monkeypatch):
    script_path = (
        REPOSITORY_ROOT / "examples" / "daylan+2018_strong_lens_subhalos"
        / "daylan+2018_strong_lens_subhalos.py"
    )
    module = load_example_module("pcat_daylan2018_reproduction", script_path)

    assert module.build_configuration()["makeanim"] is True
    smoke_configuration = module.build_configuration(smoke=True)
    assert smoke_configuration["makeanim"] is True
    assert smoke_configuration["numbswep"] == 200
    assert smoke_configuration["numbswepplot"] == 10
    assert module.build_configuration()["boolmakeplotfinlpost"] is True
    assert module.build_configuration(smoke=True)["boolmakeplotfinlpost"] is True
    cached_output = tmp_path / "daylan2018_catalog"
    cached_output.mkdir()
    (cached_output / "stale.txt").touch()
    captured = {}
    monkeypatch.setattr(module, "OUTPUT_ROOT", tmp_path)
    monkeypatch.setattr(
        demo,
        "run_pipeline_demo",
        lambda output_root, **configuration: captured.update(
            output_root=output_root, **configuration
        ),
    )

    module.run_reproduction(smoke=True, fresh=True)

    assert not (cached_output / "stale.txt").exists()
    assert captured["output_root"] == cached_output
    assert captured["makeanim"] is True


def test_example_output_verification_requires_multiframe_animation(tmp_path):
    script_path = REPOSITORY_ROOT / "examples" / "run_all_examples.py"
    module = load_example_module("pcat_example_runner", script_path)
    visual_root = tmp_path / "visuals"
    for relative_path in ["init", "post/fram", "post/finl", "post/anim"]:
        (visual_root / relative_path).mkdir(parents=True)
    Image.new("RGB", (2, 2), "black").save(visual_root / "init" / "initial.png")
    Image.new("RGB", (2, 2), "red").save(visual_root / "post" / "fram" / "frame0.png")
    Image.new("RGB", (2, 2), "blue").save(visual_root / "post" / "fram" / "frame1.png")
    frames = [Image.new("RGB", (2, 2), color) for color in ["red", "blue"]]
    frames[0].save(
        visual_root / "post" / "anim" / "posterior.gif",
        save_all=True,
        append_images=frames[1:],
    )
    frames[0].save(
        visual_root / "post" / "anim" / "pcat_proposal_activity.gif",
        save_all=True,
        append_images=frames[1:],
    )
    Image.new("RGB", (2, 2), "black").save(visual_root / "post" / "finl" / "final.png")

    module.verify_pipeline_outputs(tmp_path, "demo")
