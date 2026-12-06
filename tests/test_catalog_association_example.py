import importlib.util
import json
from pathlib import Path

import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import numpy as np
import pergamon
import pytest


EXAMPLE_SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "examples"
    / "catalog_association_completeness_purity"
    / "catalog_association_completeness_purity.py"
)
SPECIFICATION = importlib.util.spec_from_file_location(
    "pcat_catalog_association_completeness_purity_example", EXAMPLE_SCRIPT
)
example = importlib.util.module_from_spec(SPECIFICATION)
SPECIFICATION.loader.exec_module(example)


def test_catalog_association_completeness_purity_example_writes_nonblank_figure(tmp_path, capsys, monkeypatch):
    from unittest.mock import Mock

    monkeypatch.setenv("TDPY_VERBOSITY", "1")
    monkeypatch.setitem(plt.rcParams, "text.usetex", False)
    output_path = tmp_path / "pcat_catalog_association_completeness_purity.png"
    radii = np.linspace(0.02, 0.40, 20)  # [arcsec]
    reference_index = int(np.argmin(np.abs(radii - 0.20)))
    expected_metrics = example.association_rates(*example.simulate_catalogs(), radii)
    nearest = Mock(wraps=example.find_nearest_index)
    monkeypatch.setattr(example, 'find_nearest_index', nearest)
    metric_sample_sizes = []
    original_estimator = pergamon.estimate_detection_performance

    def record_metric_sample_sizes(true_labels, recovered_labels):
        metric_sample_sizes.append(len(true_labels))
        return original_estimator(true_labels, recovered_labels)

    monkeypatch.setattr(pergamon, "estimate_detection_performance", record_metric_sample_sizes)

    summary = example.run_example(output_path)
    nearest.assert_called_once()
    np.testing.assert_array_equal(nearest.call_args.args[0], radii)
    assert nearest.call_args.args[1] == 0.20  # [arcsec]
    assert summary['reference_radius_arcsec'] == radii[reference_index]
    for key, values in zip(('completeness', 'purity', 'false_discovery_rate'), expected_metrics):
        assert summary[key] == values[reference_index]

    print(f"Reading from {output_path}...")
    image = mpimg.imread(output_path)
    assert image.shape[0] > 100
    assert image.shape[1] > 100
    assert image[..., :3].min() < 0.8
    assert summary["number_sources"] == 80
    assert summary["number_sources"] + 24 in metric_sample_sizes
    assert summary["number_targets"] in metric_sample_sizes
    assert 0.7 < summary["completeness"] < 0.9
    assert 0.8 < summary["purity"] <= 1.0
    assert summary["false_discovery_rate"] == 1.0 - summary["purity"]
    output = capsys.readouterr().out
    assert f"Reading from {output_path}..." in output
    assert f"Writing to {output_path}..." in output


def test_density_cli_uses_shared_run_tag_for_output(tmp_path, monkeypatch):
    import sys
    from unittest.mock import Mock
    from tdpy.paths import utc_random_run_tag

    assert example.utc_random_run_tag is utc_random_run_tag
    shared = Mock(return_value='20261125_123456_abcdef01')
    comparison = Mock(return_value={'count': 1})
    monkeypatch.setattr(example, 'utc_random_run_tag', shared)
    monkeypatch.setattr(example, 'run_density_comparison', comparison)
    monkeypatch.setattr(example, '__file__', str(tmp_path / 'example.py'))
    monkeypatch.setattr(sys, 'argv', ['example.py', '--density'])
    assert example.main() == 0
    comparison.assert_called_once_with(tmp_path / 'visuals/catalog_association_density_20261125_123456_abcdef01.png')
    shared.assert_called_once_with()
    assert not list(tmp_path.iterdir())


def test_catalog_association_metrics_leave_empty_match_fractions_undefined():
    catalogs = example.simulate_catalogs()

    completeness, purity, false_discovery_rate = example.association_rates(
        *catalogs, np.array([0.0])
    )

    assert completeness[0] == 0.0
    assert np.isnan(purity[0])
    assert np.isnan(false_discovery_rate[0])


def test_catalog_association_plot_uses_all_radius_dependent_rates(tmp_path, monkeypatch):
    from matplotlib.figure import Figure

    catalogs, identities = example._simulate_catalogs_with_identity(80, 814)
    radii = np.linspace(0.02, 0.40, 20)
    expected = (*example.association_rates(*catalogs, radii),
                *example.identity_association_rates(*catalogs[:4], identities, radii))
    original_save = Figure.savefig
    observed = []

    def capture(figure, *args, **kwargs):
        observed.extend((line.get_label(), line.get_xdata().copy(), line.get_ydata().copy())
                        for line in figure.axes[0].lines)
        return original_save(figure, *args, **kwargs)

    monkeypatch.setattr(Figure, 'savefig', capture)
    example.run_example(tmp_path / 'association.png')
    assert [entry[0] for entry in observed] == [
        'Nearby-source completeness', 'Genuine-target purity', 'Contaminant-target FDR',
        'Correct-link completeness', 'Correct-link purity', 'Incorrect-link FDR',
    ]
    for (_, coordinates, values), expected_values in zip(observed, expected):
        np.testing.assert_array_equal(coordinates, radii)
        np.testing.assert_array_equal(values, expected_values)


def test_identity_association_counts_crossed_matches_as_incorrect():
    coordinates = np.array([[0., 0.], [0.1, 0.]])
    magnitudes = np.array([20., 20.])
    source_identity = np.array([1, 0])
    completeness, purity, false_discovery_rate = example.identity_association_rates(
        coordinates, magnitudes, coordinates, magnitudes, source_identity, [0.2],
    )
    np.testing.assert_array_equal(completeness, [0.])
    np.testing.assert_array_equal(purity, [0.])
    np.testing.assert_array_equal(false_discovery_rate, [1.])


def test_detection_precision_recall_counts_unmatched_detections():
    sources = np.array([[0., 0.], [1., 0.], [2., 0.]])
    detections = np.array([[0., 0.], [1., 0.], [9., 0.], [10., 0.]])
    identities = np.array([0, 2, -1, -1])
    precision, recall = example.detection_precision_recall(
        sources, [20., 20., 20.], detections, [20., 20., 20., 20.], identities, 0.1,
    )
    assert precision == pytest.approx(1. / 4.)
    assert recall == pytest.approx(1. / 3.)
    np.testing.assert_array_equal(identities, [0, 2, -1, -1])


def test_detection_precision_recall_empty_catalogs():
    empty = np.empty((0, 2))
    point = np.array([[0., 0.]])
    precision, recall = example.detection_precision_recall(point, [20.], empty, [], np.array([], dtype=int), 0.1)
    assert np.isnan(precision) and recall == 0.
    precision, recall = example.detection_precision_recall(empty, [], point, [20.], [-1], 0.1)
    assert precision == 0. and np.isnan(recall)


def test_density_comparison_uses_independent_seeded_catalogs(tmp_path):
    output = tmp_path / 'density.png'
    result = example.run_density_comparison(output, source_counts=(4, 8), replicates=3, seed=17)
    repeated = example.run_density_comparison(tmp_path / 'repeat.png', source_counts=(4, 8), replicates=3, seed=17)
    np.testing.assert_array_equal(result['density'], [0.25, 0.5])
    for name in ('precision', 'recall'):
        assert result[name].shape == (2, 3)
        assert np.all((result[name] >= 0.) & (result[name] <= 1.))
        np.testing.assert_array_equal(result[name], repeated[name])
    seeds = np.random.SeedSequence(17).spawn(6)
    for index, count in enumerate((4, 8)):
        for replicate in range(3):
            catalogs, identities = example._simulate_catalogs_with_identity(count, seeds[index * 3 + replicate])
            expected = example.detection_precision_recall(*catalogs[:4], identities, 0.2)
            np.testing.assert_allclose([result['precision'][index, replicate], result['recall'][index, replicate]], expected)
    with np.load(output.with_suffix('.npz'), allow_pickle=False) as arrays:
        for name, value in result.items():
            np.testing.assert_array_equal(arrays[name], value)
    metadata = json.loads(output.with_suffix('.json').read_text(encoding='utf-8'))
    assert metadata['seed_entropy'] == 17 and metadata['replicates'] == 3
    assert metadata['contaminants_per_realization'] == 24
    assert metadata['interpretation'] == 'Synthetic catalog association, not PCAT inference.'
    saved_figure = output.with_name(f"pcat_{output.name}")
    assert saved_figure.is_file() and mpimg.imread(saved_figure)[..., :3].min() < 0.8
    with pytest.raises(FileExistsError):
        example.run_density_comparison(output, source_counts=(4,), replicates=1)


@pytest.mark.parametrize('suffix', ['.npz', '.json'])
def test_density_comparison_preserves_existing_sidecars(tmp_path, suffix):
    output = tmp_path / 'density.png'
    existing = output.with_suffix(suffix)
    existing.write_bytes(b'preserve')
    with pytest.raises(FileExistsError):
        example.run_density_comparison(output, source_counts=(4,), replicates=1)
    assert existing.read_bytes() == b'preserve'
    assert not output.exists()


@pytest.mark.parametrize('dangling', [False, True])
def test_density_comparison_preserves_prefixed_figure(tmp_path, dangling):
    output = tmp_path / 'density.png'
    existing = tmp_path / 'pcat_density.png'
    if dangling:
        existing.symlink_to(tmp_path / 'missing.png')
    else:
        existing.write_bytes(b'preserve')

    with pytest.raises(FileExistsError, match='pcat_density.png'):
        example.run_density_comparison(output, source_counts=(4,), replicates=1)

    if dangling:
        assert existing.is_symlink() and not existing.exists()
    else:
        assert existing.read_bytes() == b'preserve'
    assert not output.with_suffix('.npz').exists()
    assert not output.with_suffix('.json').exists()


def test_density_comparison_records_random_seed_and_output_paths(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv('TDPY_VERBOSITY', '1')
    output = tmp_path / 'random.png'
    result = example.run_density_comparison(output, source_counts=(4, 8), replicates=2, seed=None)
    saved_figure = output.with_name(f"pcat_{output.name}")
    assert capsys.readouterr().out.splitlines() == [
        f'Writing to {saved_figure}...', f'Writing to {output.with_suffix(".npz")}...',
        f'Writing to {output.with_suffix(".json")}...',
    ]
    metadata = json.loads(output.with_suffix('.json').read_text(encoding='utf-8'))
    replay = example.run_density_comparison(tmp_path / 'replay.png', source_counts=(4, 8), replicates=2,
                                            seed=metadata['seed_entropy'])
    for name in ('source_counts', 'density', 'precision', 'recall'):
        np.testing.assert_array_equal(result[name], replay[name])
    assert metadata['numpy_version'] == np.__version__


@pytest.mark.parametrize('counts', [[], [0], [1.5], [True], np.ma.array([1], mask=True), [1 + 0j]])
def test_density_comparison_rejects_invalid_counts_without_writing(tmp_path, counts):
    output = tmp_path / 'density.png'
    with pytest.raises(ValueError, match='source_counts'):
        example.run_density_comparison(output, source_counts=counts)
    assert not output.exists()


def test_density_comparison_panels_are_distinct_and_in_bounds(tmp_path, monkeypatch):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    original = Figure.savefig
    checked = []

    def save(figure, *args, **kwargs):
        FigureCanvasAgg(figure)
        figure.canvas.draw()
        renderer = figure.canvas.get_renderer()
        assert len(figure.axes) == 2
        assert figure.axes[0].get_shared_y_axes().joined(*figure.axes)
        assert not figure.axes[0].get_window_extent(renderer).overlaps(figure.axes[1].get_window_extent(renderer))
        for axis in figure.axes:
            bounds = axis.get_tightbbox(renderer)
            assert figure.bbox.contains(*bounds.get_points()[0])
            assert figure.bbox.contains(*bounds.get_points()[1])
        checked.append(True)
        return original(figure, *args, **kwargs)

    monkeypatch.setattr(Figure, 'savefig', save)
    example.run_density_comparison(tmp_path / 'density.png', source_counts=(4, 8), replicates=2)
    assert checked == [True]


def test_density_cli_uses_timestamped_output(monkeypatch):
    import sys

    outputs = []
    monkeypatch.setattr(sys, 'argv', ['example', '--density', '--typefileplot', 'pdf'])
    monkeypatch.setattr(example, 'run_density_comparison', lambda output: outputs.append(output))
    assert example.main() == 0
    assert len(outputs) == 1 and outputs[0].name.startswith('catalog_association_density_')
    assert outputs[0].suffix == '.pdf'


def test_identity_association_uses_pergamon_for_mixed_links(monkeypatch):
    coordinates = np.array([[0., 0.], [1., 0.], [2., 0.]])
    magnitudes = np.array([20., 20., 20.])
    identities = np.array([0, 2, -1])
    original = identities.copy()
    calls = []
    estimator = pergamon.estimate_detection_performance

    def record(truth, recovered):
        calls.append((truth.copy(), recovered.copy()))
        return estimator(truth, recovered)

    monkeypatch.setattr(pergamon, 'estimate_detection_performance', record)
    completeness, purity, false_discovery_rate = example.identity_association_rates(
        coordinates, magnitudes, coordinates, magnitudes, identities, [0.1],
    )
    np.testing.assert_allclose(completeness, [1. / 3.])
    np.testing.assert_allclose(purity, [1. / 3.])
    np.testing.assert_allclose(false_discovery_rate, [2. / 3.])
    np.testing.assert_array_equal(calls[0][0], [1, 1, 1, 0, 0])
    np.testing.assert_array_equal(calls[0][1], [1, 0, 0, 1, 1])
    np.testing.assert_array_equal(identities, original)


def test_identity_association_handles_empty_catalogs():
    empty = np.empty((0, 2))
    point = np.array([[0., 0.]])
    no_targets = example.identity_association_rates(point, [20.], empty, [], np.array([], dtype=int), [0.1])
    assert no_targets[0][0] == 0.
    assert np.isnan(no_targets[1][0]) and np.isnan(no_targets[2][0])
    no_sources = example.identity_association_rates(empty, [], point, [20.], np.array([-1]), [0.1])
    assert all(np.isnan(values[0]) for values in no_sources)


@pytest.mark.parametrize('identities', [
    [-2], [1], [0.], [True], [], np.ma.array([0], mask=[True]), [0 + 0j],
])
@pytest.mark.parametrize(('scorer', 'radius'), [
    (example.identity_association_rates, [0.1]),
    (example.detection_precision_recall, 0.1),
])
def test_identity_association_rejects_invalid_truth_indices(identities, scorer, radius):
    with pytest.raises(ValueError, match='target_source_indices'):
        scorer([[0., 0.]], [20.], [[0., 0.]], [20.], identities, radius)


@pytest.mark.parametrize('radii', [[0.], [-1.], [np.nan], [True], [], np.ma.array([1.], mask=[True])])
def test_identity_association_rejects_invalid_radii(radii):
    with pytest.raises(ValueError, match='radii'):
        example.identity_association_rates([[0., 0.]], [20.], [[0., 0.]], [20.], [0], radii)


def test_simulated_identity_matches_recovered_sources():
    catalogs, identities = example._simulate_catalogs_with_identity(80, 814)
    random = np.random.default_rng(814)
    random.uniform(-2.0, 2.0, size=(80, 2))
    random.uniform(19.0, 24.0, size=80)
    recovered = random.random(80) < 0.8
    np.testing.assert_array_equal(identities[catalogs[4]], np.flatnonzero(recovered))
    np.testing.assert_array_equal(identities[~catalogs[4]], np.full(24, -1))
    for actual, expected in zip(catalogs, example.simulate_catalogs(80, 814)):
        np.testing.assert_array_equal(actual, expected)


def test_association_legend_distinguishes_metrics_without_overlapping_axes(tmp_path, monkeypatch):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    original = Figure.savefig
    checked = []

    def save(figure, *args, **kwargs):
        FigureCanvasAgg(figure)
        figure.canvas.draw()
        renderer = figure.canvas.get_renderer()
        legend = figure.legends[0]
        labels = [text.get_text() for text in legend.get_texts()]
        assert len(labels) == 6
        assert 'Nearby-source completeness' in labels and 'Correct-link completeness' in labels
        assert not legend.get_window_extent(renderer).overlaps(figure.axes[0].get_window_extent(renderer))
        assert figure.bbox.contains(*legend.get_window_extent(renderer).get_points()[0])
        assert figure.bbox.contains(*legend.get_window_extent(renderer).get_points()[1])
        checked.append(True)
        return original(figure, *args, **kwargs)

    monkeypatch.setattr(Figure, 'savefig', save)
    summary = example.run_example(tmp_path / 'association.png')
    assert checked == [True]
    assert 0. <= summary['correct_link_completeness'] <= 1.
    assert summary['correct_link_purity'] + summary['incorrect_link_fdr'] == pytest.approx(1.)


@pytest.mark.parametrize('radii', [
    [-0.1], [np.nan], [np.inf], [True], ['0.1'], [[0.1]], [],
    np.ma.array([0.1], mask=[True]), [0.1 + 0j],
])
def test_catalog_association_rejects_invalid_radii(radii):
    catalogs = example.simulate_catalogs()
    with pytest.raises(ValueError, match='radii'):
        example.association_rates(*catalogs, radii)


@pytest.mark.parametrize('flags', [
    [2], [np.nan], ['True'], [], np.ma.array([True], mask=[True]), [1 + 0j],
])
def test_catalog_association_rejects_invalid_truth_flags(flags):
    with pytest.raises(ValueError, match='target_is_genuine'):
        example.association_rates(
            np.array([[0., 0.]]), np.array([20.]), np.array([[0., 0.]]),
            np.array([20.]), flags, np.array([0.1]),
        )


@pytest.mark.parametrize('flags', [[True, False], [1, 0], np.ma.array([1., 0.], mask=False)])
def test_catalog_association_accepts_boolean_like_truth_flags(flags):
    completeness, purity, false_discovery_rate = example.association_rates(
        np.array([[0., 0.]]), np.array([20.]),
        np.array([[0., 0.], [2., 0.]]), np.array([20., 20.]), flags, [0., 0.1],
    )
    np.testing.assert_array_equal(completeness, [1., 1.])
    np.testing.assert_array_equal(purity, [1., 1.])
    np.testing.assert_array_equal(false_discovery_rate, [0., 0.])


@pytest.mark.parametrize(('genuine', 'expected_completeness', 'expected_fdr'), [
    (True, 1.0, 0.0),
    (False, 0.0, 1.0),
])
def test_catalog_association_metrics_handle_single_truth_class(genuine, expected_completeness, expected_fdr):
    completeness, purity, false_discovery_rate = example.association_rates(
        np.array([[0.0, 0.0]]), np.array([20.0]),
        np.array([[0.0, 0.0]]), np.array([20.0]),
        np.array([genuine]), np.array([0.1]),
    )

    assert completeness[0] == expected_completeness
    assert false_discovery_rate[0] == expected_fdr
    assert purity[0] == 1.0 - expected_fdr


def test_catalog_association_metrics_leave_completeness_undefined_without_sources():
    completeness, purity, false_discovery_rate = example.association_rates(
        np.empty((0, 2)), np.empty(0), np.array([[0.0, 0.0]]), np.array([20.0]),
        np.array([False]), np.array([0.1]),
    )

    assert np.isnan(completeness[0])
    assert np.isnan(purity[0])
    assert np.isnan(false_discovery_rate[0])


def test_catalog_association_metrics_handle_empty_target_catalog():
    completeness, purity, false_discovery_rate = example.association_rates(
        np.array([[0.0, 0.0]]), np.array([20.0]), np.empty((0, 2)), np.empty(0),
        np.empty(0, dtype=bool), np.array([0.1]),
    )

    assert completeness[0] == 0.0
    assert np.isnan(purity[0])
    assert np.isnan(false_discovery_rate[0])