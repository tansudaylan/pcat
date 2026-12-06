import inspect
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import tdpy
from PIL import Image

from pcat import plotting
from pcat.plotting import (
    has_one_dimensional_prediction, plot_acceptance_decomposition, plot_catalog_trace,
    plot_compute_budget, plot_condensed_catalog_trace, plot_posterior_predictive,
    plot_proposal_covariance, plot_proposal_ledger, plot_sampler_overview,
)

REPOSITORY = Path(__file__).resolve().parents[1]
DOCS = REPOSITORY / "docs"


def synthetic_state(chain_count=2, sweep_count=600, sample_count=50, seed=3):
    """Return a two-chain state with the arrays PCAT stores for a 1D catalog run."""
    rng = np.random.default_rng(seed)
    proposal_count = chain_count * sweep_count
    move = rng.choice(5, size=proposal_count, p=(0.5, 0.15, 0.15, 0.1, 0.1))
    accepted = rng.random(proposal_count) < np.where(move == 0, 0.4, 0.05)
    axis = np.linspace(1.0, 2.0, 40)  # [day]
    catalogs, counts, models = [], [], []
    for _ in range(chain_count * sample_count):
        number = rng.integers(1, 4)
        position = rng.uniform(1.1, 1.9, number)  # [day]
        flux = rng.uniform(5.0, 50.0, number)  # [counts per bin]
        catalogs.append([{"elin": position, "flux": flux}])
        counts.append([number])
        models.append(100.0 + np.sum(flux[:, None] * np.exp(-0.5 * ((axis - position[:, None]) / 0.05) ** 2), 0))
    state = SimpleNamespace(
        nameproptype=np.array(["with", "brth", "deth", "splt", "merg"]),
        listpostindxproptype=move[:, None], listpostboolpropaccp=accepted[:, None],
        listpostboolpropfilt=(rng.random(proposal_count) > 0.05)[:, None],
        listpostaccplprb=rng.normal(-5.0, 20.0, (proposal_count, 1)),
        listpostltrp=np.where(move >= 3, 1.0, 0.0)[:, None],
        listpostljcb=np.where(move == 3, 2.0, np.where(move == 4, -2.0, 0.0))[:, None],
        listpostfacttmpr=np.minimum(1.0, np.repeat(np.arange(sweep_count), chain_count) / 200.0)[:, None],
        listnamechro=["totl", "prop", "llik", "plot"],
        listpostchrototl=rng.uniform(1e-3, 2e-3, (proposal_count, 1)),  # [s]
        listpostchroprop=rng.uniform(1e-4, 2e-4, (proposal_count, 1)),  # [s]
        listpostchrollik=rng.uniform(1e-5, 2e-5, (proposal_count, 1)),  # [s]
        listpostchroplot=np.full((proposal_count, 1), 1.0),  # [s], once per sweep
        numbproc=chain_count, numbswep=sweep_count, numbburn=sweep_count // 3, numbsamp=sample_count,
        listpostdictelem=catalogs, listpostnumbelem=np.array(counts),
        cntpdata=rng.poisson(models[0])[:, None, None].astype(float),
        listpostcntpmodl=np.array(models)[:, :, None, None],
        bctrpara=SimpleNamespace(ener=axis),
        dictglob={"liststkscond": [
            {"population": 0, "sample_index": [0, 2], "xpos": [1.2, 1.4], "flux": [8.0, 12.0]},
            {"population": 0, "sample_index": [1, 2], "xpos": [1.6, 1.7], "flux": [20.0, 30.0]},
        ]},
    )
    return state


def test_sampler_overview_writes_every_applicable_view(tmp_path):
    paths = plot_sampler_overview(synthetic_state(), tmp_path)
    assert set(paths) == {"proposal_ledger", "sampler_trajectory", "acceptance_decomposition",
                          "compute_budget", "catalog_trace", "condensed_catalog_trace",
                          "posterior_predictive"}
    for path in paths.values():
        print(f"Reading from {path}...")
        with Image.open(path) as image:
            assert image.width > 400 and image.height > 300


@pytest.mark.parametrize('view', ['proposal_ledger', 'catalog_trace'])
def test_sampler_view_uses_shared_bin_midpoints(tmp_path, monkeypatch, view):
    from unittest.mock import Mock
    from tdpy.numerics import arithmetic_midpoint

    state = synthetic_state()
    assert plotting.arithmetic_midpoint is arithmetic_midpoint
    midpoint = Mock(wraps=arithmetic_midpoint)
    monkeypatch.setattr(plotting, 'arithmetic_midpoint', midpoint)
    coordinates = []
    original_plot = plotting.plt.Axes.plot
    original_barh = plotting.plt.Axes.barh

    def capture_plot(axis, x_values, *args, **kwargs):
        coordinates.append(np.asarray(x_values).copy())
        return original_plot(axis, x_values, *args, **kwargs)

    def capture_barh(axis, y_values, *args, **kwargs):
        coordinates.append(np.asarray(y_values).copy())
        return original_barh(axis, y_values, *args, **kwargs)

    monkeypatch.setattr(plotting.plt.Axes, 'plot', capture_plot)
    monkeypatch.setattr(plotting.plt.Axes, 'barh', capture_barh)
    if view == 'proposal_ledger':
        output = plot_proposal_ledger(state, tmp_path / 'ledger', number_windows=20)
        edges = np.linspace(0, state.numbswep, 21)
    else:
        output = plot_catalog_trace(state, tmp_path / 'catalog')
        pooled = np.concatenate([catalog[0]['elin'] for catalog in state.listpostdictelem])
        edges = np.histogram_bin_edges(pooled, bins=60)
    midpoint.assert_called_once()
    np.testing.assert_array_equal(midpoint.call_args.args[0], edges[1:])
    np.testing.assert_array_equal(midpoint.call_args.args[1], edges[:-1])
    expected = 0.5 * (edges[1:] + edges[:-1])
    assert any(np.array_equal(values, expected) for values in coordinates)
    assert output.is_file()


def test_sampler_overview_skips_views_a_state_cannot_support(tmp_path):
    state = SimpleNamespace(listpostparagenrscalbase=np.ones((4, 1)))
    assert plot_sampler_overview(state, tmp_path) == {}
    assert not has_one_dimensional_prediction(state)


def test_proposal_ledger_acceptance_matches_recorded_outcomes(tmp_path, monkeypatch):
    state = synthetic_state()
    figures = []
    original_save = plotting._save_view

    def capture(figure, output_path, typefileplot):
        figures.append(figure)
        return original_save(figure, output_path, typefileplot)

    monkeypatch.setattr(plotting, '_save_view', capture)
    output = plot_proposal_ledger(state, tmp_path / 'acceptance', number_windows=20)
    axis = figures[0].axes[0]
    edges = np.linspace(0., state.numbswep, 21)
    sweeps = np.repeat(np.arange(state.numbswep), state.numbproc)
    move_types = state.listpostindxproptype[:, 0]
    accepted = state.listpostboolpropaccp[:, 0]
    for move_type, line in enumerate(axis.lines[:len(state.nameproptype)]):
        expected = []
        for lower, upper in zip(edges[:-1], edges[1:]):
            selected = (sweeps >= lower) & (sweeps < upper) & (move_types == move_type)
            expected.append(max(float(accepted[selected].mean()), 1.e-4) if selected.sum() >= 5 else np.nan)
        np.testing.assert_allclose(line.get_ydata(), expected, equal_nan=True)
    assert axis.patches[0].get_x() == 0.
    assert axis.patches[0].get_width() == state.numbburn
    assert output.is_file()


def test_views_reject_unusable_inputs(tmp_path):
    state = synthetic_state()
    with pytest.raises(ValueError, match="png"):
        plot_proposal_ledger(state, tmp_path / "ledger", typefileplot="jpg")
    with pytest.raises(ValueError, match="chain"):
        plot_catalog_trace(state, tmp_path / "trace", chain=5)
    with pytest.raises(ValueError, match="element parameter"):
        plot_catalog_trace(state, tmp_path / "trace", position="xpos")
    state.listpostindxproptype = np.full_like(state.listpostindxproptype, 9)
    with pytest.raises(ValueError, match="move names"):
        plot_proposal_ledger(state, tmp_path / "ledger")


def test_condensed_catalog_trace_uses_condensation_sample_indices_and_flux(tmp_path, monkeypatch):
    state = synthetic_state()
    state.indxswepsave = np.arange(100, 250, 3)
    captured = []
    original = plotting.plt.Axes.scatter
    original_save = plotting._save_view

    def check_label(figure, *args, **kwargs):
        assert figure.axes[1].get_xlabel() == "MCMC sweep"
        return original_save(figure, *args, **kwargs)

    monkeypatch.setattr(plotting, "_save_view", check_label)

    def record(axis, x_values, y_values, **options):
        captured.append((np.asarray(x_values), np.asarray(y_values), options.get("label")))
        return original(axis, x_values, y_values, **options)

    monkeypatch.setattr(plotting.plt.Axes, "scatter", record)
    path = plot_condensed_catalog_trace(state, tmp_path / "condensed", population=0)

    assert len(captured) == 4
    by_label = {}
    for sweeps, values, label in captured:
        by_label.setdefault(label, []).append((sweeps, values))
    assert set(by_label) == {"Chain 1", "Chain 2"}
    for sweeps, values in by_label["Chain 1"]:
        np.testing.assert_array_equal(sweeps, [100, 103, 103])
    for sweeps, values in by_label["Chain 2"]:
        np.testing.assert_array_equal(sweeps, [100])
    np.testing.assert_array_equal(by_label["Chain 1"][0][1], [1.2, 1.4, 1.7])
    np.testing.assert_array_equal(by_label["Chain 1"][1][1], [8.0, 12.0, 30.0])
    np.testing.assert_array_equal(by_label["Chain 2"][0][1], [1.6])
    np.testing.assert_array_equal(by_label["Chain 2"][1][1], [20.0])
    assert path.is_file()


@pytest.mark.parametrize("typefileplot", ["png", "pdf"])
def test_condensed_catalog_trace_uses_real_condensation_without_sweep_metadata(tmp_path, monkeypatch, typefileplot):
    from pcat.main import retr_condcatl

    original_save = plotting._save_view

    def check_label(figure, *args, **kwargs):
        assert figure.axes[1].get_xlabel() == "Retained sample index"
        return original_save(figure, *args, **kwargs)

    monkeypatch.setattr(plotting, "_save_view", check_label)
    catalogs = [[{"center": np.array([center]), "flux": np.array([flux])}]
                for center, flux in [(1.0, 10.0), (1.01, 20.0), (1.02, 12.0), (1.03, 22.0)]]
    state = SimpleNamespace(
        fitt=SimpleNamespace(indxpopl=np.arange(1), numbparagenrelem=2,
                             namepara=SimpleNamespace(genrelem=[["center", "flux"]])),
        indxsamptotl=np.arange(4), numbsamptotl=4, typeverb=0, numbproc=2,
        listpostindxelemfull=[[np.array([0])] for _ in catalogs],
        listpostdictelem=catalogs, dictglob={}, blimpara=SimpleNamespace(),
    )
    retr_condcatl(state, coordinate_names=("center",), distance_maximum=0.1)
    captured = []
    original = plotting.plt.Axes.scatter

    def record(axis, x_values, y_values, **options):
        captured.append((np.asarray(x_values), np.asarray(y_values), options.get("label")))
        return original(axis, x_values, y_values, **options)

    monkeypatch.setattr(plotting.plt.Axes, "scatter", record)
    output = plot_condensed_catalog_trace(state, tmp_path / "trace", position="center",
                                          typefileplot=typefileplot)
    by_label = {}
    for samples, values, label in captured:
        by_label.setdefault(label, []).append((samples, values))
    for label, expected_positions, expected_fluxes in (
            ("Chain 1", [1.0, 1.02], [10.0, 12.0]),
            ("Chain 2", [1.01, 1.03], [20.0, 22.0])):
        points = by_label[label]
        for samples, values in points:
            order = np.argsort(samples)
            np.testing.assert_array_equal(samples[order], [0, 1])
        np.testing.assert_allclose(points[0][1][np.argsort(points[0][0])], expected_positions)
        np.testing.assert_allclose(points[1][1][np.argsort(points[1][0])], expected_fluxes)
    assert output.suffix == f".{typefileplot}" and output.is_file()


def test_condensed_catalog_trace_rejects_missing_saved_sweep_indices(tmp_path):
    state = synthetic_state()
    state.indxswepsave = np.array([100])
    with pytest.raises(ValueError, match="Saved sweep indices"):
        plot_condensed_catalog_trace(state, tmp_path / "trace")
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize('saved_sweeps', [
    np.ma.array([100, 103], mask=[False, True]), np.array([100 + 0j, 103 + 0j]),
])
def test_condensed_catalog_trace_rejects_masked_or_complex_sweeps(tmp_path, saved_sweeps):
    state = synthetic_state()
    state.indxswepsave = saved_sweeps
    with pytest.raises(ValueError, match='Saved sweep indices'):
        plot_condensed_catalog_trace(state, tmp_path / 'trace')
    assert not list(tmp_path.iterdir())


def test_condensed_catalog_trace_skips_empty_source(tmp_path):
    state = synthetic_state()
    state.dictglob["liststkscond"].insert(0, {"population": 0})
    assert plot_condensed_catalog_trace(state, tmp_path / "trace").is_file()


@pytest.mark.parametrize("indices", [[0, 0.5], [-1, 2], [0, np.nan], np.ma.array([0, 1], mask=[0, 1]),
                                     np.array([0 + 0j, 1 + 0j])])
def test_condensed_catalog_trace_rejects_invalid_sample_indices(tmp_path, indices):
    state = synthetic_state()
    state.dictglob["liststkscond"][0]["sample_index"] = indices
    with pytest.raises(ValueError, match="sample indices"):
        plot_condensed_catalog_trace(state, tmp_path / "trace")
    assert not list(tmp_path.iterdir())


def test_compute_budget_omits_stages_timed_once_per_sweep(tmp_path, monkeypatch):
    shown = []
    original = plotting.plt.Axes.set_xticks

    def record(axis, ticks, labels=None, **options):
        if labels is not None:
            shown.extend(labels)
        return original(axis, ticks, labels, **options)

    monkeypatch.setattr(plotting.plt.Axes, "set_xticks", record)
    plot_compute_budget(synthetic_state(), tmp_path / "budget")
    assert "Proposal" in shown and "Likelihood" in shown and "Plotting" not in shown


def test_proposal_covariance_plot_uses_diagonal_hessian_scales(tmp_path, monkeypatch):
    captured = {}
    original = plotting.plt.Axes.imshow

    def record(axis, values, *arguments, **options):
        captured["covariance"] = np.asarray(values)
        return original(axis, values, *arguments, **options)

    monkeypatch.setattr(plotting.plt.Axes, "imshow", record)
    path = plot_proposal_covariance([0.1, 0.2], tmp_path / "covariance",
                                    parameter_labels=("x", "y"))

    np.testing.assert_allclose(captured["covariance"], [[0.01, 0.0], [0.0, 0.04]])
    assert path.is_file()


@pytest.mark.parametrize("scales", [[], [0.1, np.nan], [0.1, np.inf], [0.1, 0.0], [[0.1]]])
def test_proposal_covariance_rejects_invalid_scales_before_writing(tmp_path, scales):
    with pytest.raises(ValueError, match="Proposal scales"):
        plot_proposal_covariance(scales, tmp_path / "invalid")
    assert not list(tmp_path.iterdir())


def test_posterior_predictive_tail_probability_is_calibrated_for_the_true_model(tmp_path, monkeypatch):
    rng = np.random.default_rng(1)
    mean = np.full(400, 200.0)  # [counts per bin]
    state = SimpleNamespace(cntpdata=rng.poisson(mean)[:, None, None].astype(float),
                            listpostcntpmodl=np.repeat(mean[None, :, None, None], 300, axis=0))
    captured = {}
    original = plotting.plt.Axes.plot

    def record(axis, *arguments, **options):
        if options.get("color") == "#A50026":
            captured["tail"] = np.asarray(arguments[1])
        return original(axis, *arguments, **options)

    monkeypatch.setattr(plotting.plt.Axes, "plot", record)
    plot_posterior_predictive(state, tmp_path / "predictive")
    assert 0.4 < np.mean(captured["tail"]) < 0.6
    assert np.mean((captured["tail"] < 0.025) | (captured["tail"] > 0.975)) < 0.1


def test_acceptance_decomposition_requires_evaluated_proposals(tmp_path):
    state = synthetic_state()
    state.listpostboolpropfilt = np.zeros_like(state.listpostboolpropfilt)
    with pytest.raises(ValueError, match="five evaluated"):
        plot_acceptance_decomposition(state, tmp_path / "terms")


@pytest.mark.parametrize("coordinate", ["missing_coordinate", "spec"])
def test_invalid_condensation_feature_is_rejected_before_sampling(tmp_path, monkeypatch, coordinate):
    from pcat import main as pcat_main
    from pcat.sampling import sample

    def unexpected_sampling(*args, **kwargs):
        pytest.fail("Sampling started with an unavailable condensation coordinate")

    monkeypatch.setattr(pcat_main, "worksamp", unexpected_sampling)
    with pytest.raises(ValueError, match=coordinate):
        sample(
            typeexpr="fire", spectype=["voig"], strgexpo=1.0e5, spatdisttype=["line"],
            typeelem=["lghtlinevoig"], maxmgangdata=100.0 / (3600.0 * 180.0 / np.pi), numbsidecart=1,
            anlytype="spec", probtran=0.7, probspmr=0.6, typeseed=0, typeseedelem=17, inittype="refr",
            truenumbelempop0=2, fittminmnumbelempop0=1, fittmaxmnumbelempop0=3,
            dicttrue={"typeelem": ["lghtlinevoig"], "spectype": ["voig"]},
            dictfitt={"typeelem": ["lghtlinevoig"], "spectype": ["voig"]},
            condcatl_coordinate_names=(coordinate,), condcatl_distance_maximum=0.1,
            numbswep=30, numbburn=10, numbsamp=10, boolmakeplot=False, boolmakeplotinit=False,
            makeanim=False, booldiag=False, typeverb=0, pathbase=str(tmp_path), strgcnfg="invalid_condcatl",
        )


def test_empty_posterior_has_empty_condensed_catalog(tmp_path):
    from pcat.main import readfile, retr_pathrun
    from pcat.sampling import sample

    sample(
        typeexpr="fire", spectype=["voig"], strgexpo=1.0e5, spatdisttype=["line"],
        typeelem=["lghtlinevoig"], maxmgangdata=100.0 / (3600.0 * 180.0 / np.pi), numbsidecart=1,
        binsenerfull=np.linspace(1.8e5, 1.82e5, 17),
        anlytype="spec", probtran=0.0, typeseed=0, inittype="refr",
        truenumbelempop0=0, fittminmnumbelempop0=0, fittmaxmnumbelempop0=3,
        dicttrue={"typeelem": ["lghtlinevoig"], "spectype": ["voig"],
                  "sbrtbacknorm": [np.full((16, 1, 1), 1000.)], "listnamediff": ["back0000"]},
        dictfitt={"typeelem": ["lghtlinevoig"], "spectype": ["voig"],
                  "sbrtbacknorm": [np.full((16, 1, 1), 1000.)], "listnamediff": ["back0000"]},
        condcatl_coordinate_names=("elin",), condcatl_distance_maximum=0.1,
        numbswep=30, numbburn=10, numbsamp=10, boolmakeplot=False, boolmakeplotinit=False,
        makeanim=False, booldiag=False, typeverb=0, pathbase=str(tmp_path), strgcnfg="empty_condcatl",
    )
    state = readfile(str(Path(retr_pathrun(str(tmp_path), "empty_condcatl")) / "data" / "outp"
                         / "empty_condcatl" / "gdatfinlpost"))
    assert all(len(draw[0]) == 0 for draw in state.listpostindxelemfull)
    assert state.dictglob["poststkscond"] == []
    assert state.dictglob["liststkscond"] == []
    assert state.numbstkscond == 0
    assert state.prvl.size == 0
    assert state.condcatl_error is None
    np.testing.assert_array_equal(state.histprvl, np.zeros(10, dtype=int))


def test_condensation_failure_is_recorded_in_saved_state(tmp_path, monkeypatch):
    from pcat import main as pcat_main
    from pcat.main import readfile, retr_pathrun
    from pcat.sampling import sample

    def fail_condensation(*args, **kwargs):
        raise ValueError('invalid condensation coordinates')

    monkeypatch.setattr(pcat_main, 'retr_condcatl', fail_condensation)
    sample(
        typeexpr='fire', spectype=['voig'], strgexpo=1.0e5, spatdisttype=['line'],
        typeelem=['lghtlinevoig'], maxmgangdata=100.0 / (3600.0 * 180.0 / np.pi), numbsidecart=1,
        binsenerfull=np.linspace(1.8e5, 1.82e5, 17),
        anlytype='spec', probtran=0.0, typeseed=0, inittype='refr',
        truenumbelempop0=0, fittminmnumbelempop0=0, fittmaxmnumbelempop0=3,
        dicttrue={'typeelem': ['lghtlinevoig'], 'spectype': ['voig'],
                  'sbrtbacknorm': [np.full((16, 1, 1), 1000.)], 'listnamediff': ['back0000']},
        dictfitt={'typeelem': ['lghtlinevoig'], 'spectype': ['voig'],
                  'sbrtbacknorm': [np.full((16, 1, 1), 1000.)], 'listnamediff': ['back0000']},
        condcatl_coordinate_names=('elin',), condcatl_distance_maximum=0.1,
        numbswep=30, numbburn=10, numbsamp=10, boolmakeplot=False, boolmakeplotinit=False,
        makeanim=False, booldiag=False, typeverb=0, pathbase=str(tmp_path), strgcnfg='failed_condcatl',
    )
    state = readfile(str(Path(retr_pathrun(str(tmp_path), 'failed_condcatl')) / 'data' / 'outp'
                         / 'failed_condcatl' / 'gdatfinlpost'))
    assert state.condcatl_error == 'ValueError: invalid condensation coordinates'
    assert len(state.listpostindxelemfull) > 0


@pytest.mark.parametrize('seed', [0, 1, 2])
def test_background_only_spectrum_allows_variable_line_count(tmp_path, seed):
    from pcat.demo import load_example_namespace

    example = load_example_namespace('voigt_spectral_line_catalog/voigt_spectral_line_catalog.py')
    output = tmp_path / 'null_spectrum'
    random_state = np.random.get_state()
    state = example['run_background_only_spectrum'](output, seed=seed)
    restored_state = np.random.get_state()
    assert random_state[0] == restored_state[0] and random_state[2:] == restored_state[2:]
    np.testing.assert_array_equal(random_state[1], restored_state[1])
    counts = np.asarray([len(draw[0]) for draw in state.listpostindxelemfull])
    np.testing.assert_array_equal(state.true.this.numbelem, [0])
    np.testing.assert_array_equal(state.true.this.cntpmodl, state.true.this.cntpback0000)
    assert np.asarray(state.cntpdata).shape == (16, 1, 1)
    np.testing.assert_array_equal(np.asarray(state.listpostnumbelem).ravel(), counts)
    assert np.any(counts == 0)
    assert np.any(counts > 0)
    assert np.any(np.diff(counts) > 0)
    assert np.any(np.diff(counts) < 0)
    proposal_types = np.asarray(state.listpostindxproptype).ravel()
    accepted = np.asarray(state.listpostboolpropaccp).ravel().astype(bool)
    evaluated = np.asarray(state.listpostboolpropfilt).ravel().astype(bool)
    for name in ('brth', 'deth'):
        code = np.flatnonzero(state.nameproptype == name).item()
        assert np.any((proposal_types == code) & accepted & evaluated)
    with pytest.raises(FileExistsError):
        example['run_background_only_spectrum'](output, seed=seed)


def test_split_and_merge_keep_unit_and_physical_parameters_consistent(tmp_path, monkeypatch):
    from pcat import associate_posterior_reference_catalogs, associate_reference_catalogs
    from pcat import main as pcat_main
    from pcat.main import readfile, retr_condcatl, retr_pathrun
    from pcat.sampling import sample

    sample(
        typeexpr="fire", spectype=["voig"], strgexpo=1.0e5, spatdisttype=["line"],
        typeelem=["lghtlinevoig"], maxmgangdata=100.0 / (3600.0 * 180.0 / np.pi), numbsidecart=1,
        anlytype="spec", probtran=0.7, probspmr=0.6, typeseed=0, typeseedelem=17, inittype="refr",
        truenumbelempop0=2, fittminmnumbelempop0=1, fittmaxmnumbelempop0=3,
        dicttrue={"typeelem": ["lghtlinevoig"], "spectype": ["voig"]},
        dictfitt={"typeelem": ["lghtlinevoig"], "spectype": ["voig"]},
        condcatl_coordinate_names=("elin",), condcatl_distance_maximum=0.1,
        numbswep=1500, numbburn=500, numbsamp=200, boolmakeplot=False, boolmakeplotinit=False,
        makeanim=False, booldiag=False, typeverb=0, pathbase=str(tmp_path), strgcnfg="spmr_unit",
    )
    state = readfile(str(Path(retr_pathrun(str(tmp_path), "spmr_unit")) / "data" / "outp"
                         / "spmr_unit" / "gdatfinlpost"))
    history = np.asarray(state.listpostlogprob).reshape(-1, state.numbproc, 3)
    assert history.shape == (state.numbswep, state.numbproc, 3)
    np.testing.assert_allclose(history[..., 2], history[..., 0] + history[..., 1])
    proposed = np.asarray(state.listpostdeltllikprop).reshape(-1, state.numbproc)
    accepted_steps = np.asarray(state.listpostboolpropaccp).reshape(-1, state.numbproc).astype(bool)
    evaluated_steps = np.asarray(state.listpostboolpropfilt).reshape(-1, state.numbproc).astype(bool)
    assert proposed.shape == (state.numbswep, state.numbproc)
    assert np.isnan(proposed[~evaluated_steps]).all()
    assert np.any(evaluated_steps[1:] & accepted_steps[1:])
    assert np.any(evaluated_steps[1:] & ~accepted_steps[1:])
    retained_changes = np.diff(history[..., 0], axis=0)
    rounding_tolerance = 8 * np.finfo(float).eps * max(1.0, np.max(np.abs(history[..., 0])))
    np.testing.assert_allclose(retained_changes[accepted_steps[1:]], proposed[1:][accepted_steps[1:]],
                               atol=rounding_tolerance)
    np.testing.assert_allclose(retained_changes[~accepted_steps[1:]], 0.0, atol=rounding_tolerance)
    saved_history = history[state.indxswepsave].reshape(-1, 3)
    for column, name in enumerate(('lliktotl', 'lpritotl', 'lpostotl')):
        np.testing.assert_allclose(saved_history[:, column], np.asarray(getattr(state, 'listpost' + name)).ravel())
    state.pathpostfinl = str(tmp_path / "probability_trace")
    with monkeypatch.context() as context:
        save_figure = pcat_main.tdpy.save_figure

        def verify_and_save(figure, path, **options):
            assert len(figure.axes) == 3
            for column, axis in enumerate(figure.axes):
                np.testing.assert_array_equal(axis.lines[0].get_xdata(), np.arange(state.numbswep))
                np.testing.assert_allclose(axis.lines[0].get_ydata(), history[:, 0, column])
                assert axis.lines[-1].get_linestyle() == "--"
                np.testing.assert_array_equal(axis.lines[-1].get_xdata(), [state.numbburn, state.numbburn])
            return save_figure(figure, path, **options)

        context.setattr(pcat_main.tdpy, "save_figure", verify_and_save)
        output = pcat_main._plot_mcmc_log_probabilities(state, "post")
    assert Path(output).is_file()
    with monkeypatch.context() as context:
        save_figure = pcat_main.tdpy.save_figure

        def verify_changes_and_save(figure, path, **options):
            np.testing.assert_allclose(figure.axes[0].lines[0].get_ydata(), np.diff(history[:, 0, 0]))
            assert sum(patch.get_height() for patch in figure.axes[1].patches) == state.numbswep - 1
            return save_figure(figure, path, **options)

        context.setattr(pcat_main.tdpy, "save_figure", verify_changes_and_save)
        changes_output = pcat_main._plot_mcmc_likelihood_changes(state, "post")
    assert Path(changes_output).is_file()
    with monkeypatch.context() as context:
        save_figure = pcat_main.tdpy.save_figure

        def verify_proposals_and_save(figure, path, **options):
            from matplotlib.backends.backend_agg import FigureCanvasAgg

            total = sum(len(collection.get_offsets()) for collection in figure.axes[0].collections)
            assert total == np.count_nonzero(evaluated_steps & np.isfinite(proposed))
            FigureCanvasAgg(figure)
            figure.canvas.draw()
            renderer = figure.canvas.get_renderer()
            legend = figure.legends[0].get_window_extent(renderer)
            assert all(not legend.overlaps(axis.get_window_extent(renderer)) for axis in figure.axes)
            return save_figure(figure, path, **options)

        context.setattr(pcat_main.tdpy, "save_figure", verify_proposals_and_save)
        proposal_output = pcat_main._plot_mcmc_proposal_likelihood_changes(state, "post")
    assert Path(proposal_output).is_file()
    with monkeypatch.context() as context:
        save_figure = pcat_main.tdpy.save_figure

        def verify_element_changes_and_save(figure, path, **options):
            expected = np.concatenate([catalog[0]['deltllik'] for catalog in state.listpostdictelem])
            expected_times = np.concatenate([
                np.full(len(catalog[0]['deltllik']), state.indxswepsave[index])
                for index, catalog in enumerate(state.listpostdictelem)
            ])
            np.testing.assert_array_equal(figure.axes[0].lines[0].get_xdata(), expected_times)
            np.testing.assert_allclose(figure.axes[0].lines[0].get_ydata(), expected)
            assert sum(patch.get_height() for patch in figure.axes[1].patches) == expected.size
            return save_figure(figure, path, **options)

        context.setattr(pcat_main.tdpy, "save_figure", verify_element_changes_and_save)
        element_output = pcat_main._plot_element_likelihood_differences(state, "post")
    assert Path(element_output).is_file()
    moves = np.asarray(state.listpostindxproptype).ravel()
    accepted = np.asarray(state.listpostboolpropaccp).ravel().astype(bool)
    evaluated = np.asarray(state.listpostboolpropfilt).ravel().astype(bool)
    assert np.any(accepted & np.isin(moves, (3, 4)))
    assert np.all(np.isfinite(np.asarray(state.listpostltrp).ravel()[evaluated & np.isin(moves, (3, 4))]))
    assert accepted[moves == 4].mean() < 0.9
    names = state.fitt.namepara.genrelem[0]
    base = int(state.fitt.numbparagenrbase)
    units = np.asarray(state.listpostparagenrunitfull)
    for sample_index, catalog in enumerate(state.listpostdictelem):
        for offset, name in enumerate(names):
            slots = base + offset + len(names) * np.arange((units.shape[1] - base) // len(names))
            rebuilt = tdpy.icdf_logt(units[sample_index, slots], getattr(state.fitt.minmpara, name),
                                     getattr(state.fitt.maxmpara, name))
            for value in np.asarray(catalog[0][name]):
                assert np.min(np.abs(rebuilt - value) / abs(value)) < 1e-6
    assert state.dictglob["liststkscond"]
    automatic = [{name: np.asarray(value).copy() for name, value in item.items()}
                 for item in state.dictglob["poststkscond"]]
    retr_condcatl(state, coordinate_names=("elin",), distance_maximum=0.1)
    assert len(automatic) == len(state.dictglob["poststkscond"])
    for expected, actual in zip(automatic, state.dictglob["poststkscond"]):
        for name in expected:
            np.testing.assert_array_equal(expected[name], actual[name])
    assert state.dictglob["liststkscond"]
    output = plot_condensed_catalog_trace(state, tmp_path / "sampled_condensed_trace", position="elin")
    assert output.is_file()
    references = [(np.asarray(catalog[0]["elin"])[:, None].copy(), np.asarray(catalog[0]["flux"]).copy())
                  for catalog in state.listpostdictelem[:2]]
    associations = associate_posterior_reference_catalogs(
        state, references, 0.1, 100., coordinate_names=("elin",),
    )
    assert len(associations) == 2
    assert all(result["completeness"].shape == (state.numbsamp, state.numbproc)
               for result in associations)
    first = state.listpostdictelem[0][0]
    expected = associate_reference_catalogs(np.asarray(first["elin"])[:, None], first["flux"],
                                             references, 0.1, 100.)
    for result, match in zip(associations, expected):
        np.testing.assert_array_equal(result["matches"][0][0]["model_indices"], match["model_indices"])
        assert result["completeness"][0, 0] == match["completeness"]


def public_plotting_routines():
    names = [name for name, value in inspect.getmembers(plotting, inspect.isfunction)
             if value.__module__ == plotting.__name__ and re.match(r"(plot|make)_", name)]
    return names + ["plot_population_grid"]


def test_every_public_plotting_routine_is_documented_with_an_example_output():
    api = (DOCS / "api.rst").read_text()
    gallery = (DOCS / "gallery.rst").read_text()
    for name in public_plotting_routines():
        assert re.search(rf"py:function:: pcat\.(plotting\.)?{name}\(", api), name
        assert re.search(rf":func:`pcat\.(plotting\.)?{name}`", gallery), name
    for image in re.findall(r"^\.\. image:: (\S+)", gallery, flags=re.MULTILINE):
        assert (DOCS / image).resolve().is_file(), image


def test_gallery_is_part_of_the_documentation_tree():
    assert re.search(r"^\s+gallery$", (DOCS / "index.rst").read_text(), flags=re.MULTILINE)
