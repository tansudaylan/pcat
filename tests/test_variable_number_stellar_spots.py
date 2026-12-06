import h5py
import numpy as np
import pytest

from pcat import sampling
from pcat.main import readfile
from pcat.time_series import evaluate_rotating_spot_profile


def test_spot_example_isolates_runs_and_preserves_old_outputs(tmp_path, monkeypatch):
    from unittest.mock import Mock
    from pcat.demo import load_example_namespace
    import pcat.main

    example = load_example_namespace('variable_number_stellar_spots/variable_number_stellar_spots.py')
    example_root = tmp_path / 'variable_number_stellar_spots'
    legacy_input = example_root / 'data' / 'inpt' / 'sbrt.fits'
    legacy_output = example_root / 'data' / 'outp' / 'variable_number_stellar_spots' / 'saved'
    legacy_input.parent.mkdir(parents=True)
    legacy_output.parent.mkdir(parents=True)
    legacy_input.write_bytes(b'old input')
    legacy_output.write_bytes(b'old output')
    example['EXAMPLE_PATH'] = example_root
    example['utc_microsecond_timestamp'] = Mock(side_effect=['20261128_100000_000001', '20261128_100000_000002'])
    sample = Mock()
    monkeypatch.setattr(example['sampling'], 'sample', sample)
    read = Mock(return_value=object())
    monkeypatch.setattr(pcat.main, 'readfile', read)
    example['render_spot_posterior_frames'] = Mock(return_value=[])

    first = example['run_example'](number_sweeps=20)
    second = example['run_example'](number_sweeps=20)

    assert first['run_path'] != second['run_path']
    for result, call in zip((first, second), sample.call_args_list):
        assert call.kwargs['pathbase'] == str(result['run_path'])
        assert (result['run_path'] / 'data' / 'inpt' / 'sbrt.fits').is_file()
    assert [call.args[0] for call in read.call_args_list] == [
        str(result['run_path'] / 'data' / 'outp' / 'variable_number_stellar_spots' / 'gdatfinlpost')
        for result in (first, second)
    ]
    assert legacy_input.read_bytes() == b'old input'
    assert legacy_output.read_bytes() == b'old output'


def test_spot_runner_refuses_existing_sampler_output(tmp_path, monkeypatch):
    from pcat.demo import load_example_namespace

    example = load_example_namespace('variable_number_stellar_spots/variable_number_stellar_spots.py')
    run_path = tmp_path / 'variable_number_stellar_spots'
    output = run_path / 'data' / 'outp' / 'variable_number_stellar_spots'
    output.mkdir(parents=True)
    marker = output / 'saved'
    marker.write_bytes(b'old output')
    monkeypatch.setattr(example['sampling'], 'sample', lambda **kwargs: pytest.fail('must not sample'))

    with pytest.raises(FileExistsError):
        example['run_pcat'](np.array([1., 2.]), np.ones((1, 1, 1)), 20, {}, run_path=run_path)
    assert marker.read_bytes() == b'old output'


def test_spot_runner_resolves_parent_run_directory(tmp_path, monkeypatch):
    from pathlib import Path
    from unittest.mock import Mock
    from pcat.demo import load_example_namespace
    from pcat.main import retr_pathrun
    import pcat.main

    example = load_example_namespace('variable_number_stellar_spots/variable_number_stellar_spots.py')
    sample = Mock()
    reader = Mock(return_value=object())
    monkeypatch.setattr(example['sampling'], 'sample', sample)
    monkeypatch.setattr(pcat.main, 'readfile', reader)
    resolved = retr_pathrun(tmp_path, 'variable_number_stellar_spots')

    example['run_pcat'](np.array([1., 2.]), np.ones((1, 1, 1)), 20, {}, run_path=tmp_path)
    example['read_posterior'](tmp_path)

    assert sample.call_args.kwargs['pathbase'] == resolved
    assert reader.call_args.args[0] == str(Path(resolved) / 'data' / 'outp' / 'variable_number_stellar_spots' / 'gdatfinlpost')


def test_spot_example_runs_sampler_in_fresh_root(tmp_path, monkeypatch):
    from pcat.demo import load_example_namespace
    from pcat.plotting import POSTERIOR_ANIMATION_PANELS, _animation_frame_paths

    example = load_example_namespace('variable_number_stellar_spots/variable_number_stellar_spots.py')
    example['EXAMPLE_PATH'] = tmp_path / 'variable_number_stellar_spots'
    example['NUMBER_CHAINS'] = 1
    original_sample = example['sampling'].sample

    def sample_without_plots(**kwargs):
        kwargs.update(boolmakeplot=False, boolmakeplotfram=False, makeanim=False)
        return original_sample(**kwargs)

    monkeypatch.setattr(example['sampling'], 'sample', sample_without_plots)

    result = example['run_example'](number_sweeps=400)

    run_path = result['run_path']
    assert (run_path / 'data' / 'inpt' / 'sbrt.fits').is_file()
    assert (run_path / 'data' / 'outp' / 'variable_number_stellar_spots' / 'gdatfinlpost.p').is_file()
    assert np.asarray(result['posterior'].listpostnumbelem).size > 0
    assert len(result['frames']) >= 2
    assert _animation_frame_paths(POSTERIOR_ANIMATION_PANELS[3], tmp_path) == result['frames']


def test_spot_notebook_displays_its_own_posterior(tmp_path):
    import sys
    import nbformat
    from nbclient import NotebookClient
    from jupyter_client import KernelManager
    from jupyter_client.kernelspec import KernelSpec
    from pcat.plotting import EXAMPLES_ROOT

    path = EXAMPLES_ROOT / 'variable_number_stellar_spots/variable_number_stellar_spots.ipynb'
    original = path.read_bytes()
    notebook = nbformat.reads(original.decode('utf-8'), as_version=4)
    assert 'result = run_example' in notebook.cells[1].source
    notebook.cells.insert(0, nbformat.v4.new_code_cell(
        'import sys\n'
        'from pathlib import Path\n'
        'from pcat.plotting import EXAMPLES_ROOT\n'
        "sys.path.insert(0, str(EXAMPLES_ROOT / 'variable_number_stellar_spots'))\n"
        'import variable_number_stellar_spots as example\n'
        f'example.EXAMPLE_PATH = Path({str(tmp_path)!r}) / example.RUN_NAME\n'
        'example.NUMBER_CHAINS = 1\n'
        'original_sample = example.sampling.sample\n'
        'def sample_without_plots(**kwargs):\n'
        '    kwargs.update(boolmakeplot=False, boolmakeplotfram=False, makeanim=False)\n'
        '    return original_sample(**kwargs)\n'
        'example.sampling.sample = sample_without_plots\n'
        'original_run = example.run_example\n'
        'def short_run(number_sweeps=100000, seed=12):\n'
        '    assert number_sweeps == 4000\n'
        '    return original_run(number_sweeps=400, seed=seed)\n'
        'example.run_example = short_run\n'
    ))
    notebook.cells.append(nbformat.v4.new_code_cell(
        'assert frame == result["frames"][-1] and frame.is_file()\n'
        'np.testing.assert_array_equal(counts, np.asarray(result["posterior"].listpostnumbelem).ravel())\n'
        'expected, edges = np.histogram(counts, bins=np.arange(-0.5, 6.5))\n'
        'np.testing.assert_array_equal([patch.get_height() for patch in count_axis.patches], expected)\n'
    ))
    manager = KernelManager(kernel_name='python3')
    manager._kernel_spec = KernelSpec(argv=[sys.executable, '-m', 'ipykernel_launcher', '-f', '{connection_file}'],
                                      display_name='Test Python', language='python')
    NotebookClient(notebook, km=manager, timeout=300,
                   resources={'metadata': {'path': str(tmp_path)}}).execute()
    outputs = [output for cell in notebook.cells for output in cell.get('outputs', [])]
    assert sum('image/png' in output.get('data', {}) for output in outputs) >= 2
    assert path.read_bytes() == original


@pytest.mark.parametrize('seed', [12, 42])
def test_spot_example_uses_shared_midpoints_without_changing_simulation(seed, monkeypatch):
    import importlib.util
    from pathlib import Path
    from unittest.mock import Mock
    from tdpy.numerics import arithmetic_midpoint

    source = Path(__file__).parents[1] / 'examples/variable_number_stellar_spots/variable_number_stellar_spots.py'
    specification = importlib.util.spec_from_file_location('pcat_spot_midpoint_example', source)
    example = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(example)
    assert example.arithmetic_midpoint is arithmetic_midpoint
    monkeypatch.setattr(example, 'arithmetic_midpoint', lambda upper, lower: 0.5 * (upper + lower))
    expected = example.simulate_light_curve(seed=seed)
    midpoint = Mock(wraps=arithmetic_midpoint)
    monkeypatch.setattr(example, 'arithmetic_midpoint', midpoint)
    actual = example.simulate_light_curve(seed=seed)
    for result, reference in zip(actual, expected):
        np.testing.assert_array_equal(result, reference)
        assert result.dtype == reference.dtype
    midpoint.assert_called_once()
    np.testing.assert_array_equal(midpoint.call_args.args[0], actual[0][1:])
    np.testing.assert_array_equal(midpoint.call_args.args[1], actual[0][:-1])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_spot_birth_proposal_reuses_count_adapter(dtype, monkeypatch):
    import importlib.util
    from pathlib import Path
    from unittest.mock import Mock
    from pcat.time_series import retr_dictpropelemtmpl, template_birth_proposal_from_counts
    from tdpy.grids import unit_interval_midpoints

    source = Path(__file__).parents[1] / 'examples/variable_number_stellar_spots/variable_number_stellar_spots.py'
    specification = importlib.util.spec_from_file_location('pcat_spot_proposal_example', source)
    example = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(example)
    assert example.template_birth_proposal_from_counts is template_birth_proposal_from_counts
    assert example.unit_interval_midpoints is unit_interval_midpoints
    time = np.linspace(1., 3., 40, dtype=dtype)  # [day]
    counts = np.linspace(0., 10., 40, dtype=dtype)
    originals = time.copy(), counts.copy()
    monkeypatch.setattr(example, 'template_birth_proposal_from_counts',
                        lambda observed, baseline, *args, **kwargs:
                        retr_dictpropelemtmpl(observed - baseline, np.maximum(observed, 1.0), *args, **kwargs))
    monkeypatch.setattr(example, 'unit_interval_midpoints', lambda count: (np.arange(count) + 0.5) / count)
    expected = example.build_birth_proposal(time, counts)
    shared = Mock(wraps=template_birth_proposal_from_counts)
    grid = Mock(wraps=unit_interval_midpoints)
    monkeypatch.setattr(example, 'template_birth_proposal_from_counts', shared)
    monkeypatch.setattr(example, 'unit_interval_midpoints', grid)
    actual = example.build_birth_proposal(time, counts)
    assert actual.keys() == expected.keys()
    for key in actual:
        if callable(actual[key]):
            assert actual[key] is expected[key]
        else:
            np.testing.assert_equal(actual[key], expected[key])
    shared.assert_called_once()
    grid.assert_called_once_with(400)
    np.testing.assert_array_equal(shared.call_args.args[0], counts)
    assert shared.call_args.args[1] == example.BASELINE_COUNTS
    np.testing.assert_equal(time, originals[0])
    np.testing.assert_equal(counts, originals[1])


@pytest.mark.parametrize('masked', [False, True])
def test_differential_rotation_reuses_gaussian_likelihood(masked, monkeypatch):
    import importlib.util
    from pathlib import Path
    from unittest.mock import Mock
    from pcat.likelihood import gaussian_log_likelihood

    source = Path(__file__).parents[1] / 'examples/differential_rotation/differential_rotation.py'
    specification = importlib.util.spec_from_file_location('pcat_differential_rotation_likelihood', source)
    example = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(example)
    assert example.gaussian_log_likelihood is gaussian_log_likelihood
    shared = Mock(wraps=gaussian_log_likelihood)
    monkeypatch.setattr(example, 'gaussian_log_likelihood', shared)
    time, flux, error = example.simulate_observations(seed=73)
    if masked:
        flux = np.ma.array(flux, mask=np.arange(flux.size) == 1)
    model = example.spot_flux(example.TRUTH, time)
    expected = -0.5 * np.sum(((flux - model) / error)**2)

    actual = example.log_likelihood(example.TRUTH, (time, flux, error))

    np.testing.assert_equal(actual, expected)
    assert type(actual) is type(expected)
    shared.assert_called_once()
    for argument, reference in zip(shared.call_args.args, (flux, model, error)):
        np.testing.assert_array_equal(argument, reference)
        np.testing.assert_array_equal(np.ma.getmaskarray(argument), np.ma.getmaskarray(reference))


def test_differential_rotation_synthetic_likelihood_and_pcat(tmp_path):
    import runpy
    from pathlib import Path

    example = runpy.run_path(str(Path(__file__).parents[1] / 'examples/differential_rotation/differential_rotation.py'))
    time_days, flux, error = example['simulate_observations']()
    assert np.array_equal(flux, example['simulate_observations']()[1])
    assert example['log_likelihood'](example['TRUTH'], (time_days, flux, error)) > example['log_likelihood'](
        [2.3, 0.0], (time_days, flux, error))
    chains, log_probability = example['fit_rotation']((time_days, flux, error), sample_count=20, burn_count=10)
    assert chains.shape == (2, 20, 2)
    assert log_probability.shape == (2, 20)
    assert np.isfinite(chains).all() and np.isfinite(log_probability).all()


def test_pcat_samples_a_variable_number_of_stellar_spots(tmp_path, synthetic_spectrum):
    period_days = 2.0  # [day]
    reference_time_days = 1.0  # [day]
    cadence_days = 0.1  # [day]
    edges = reference_time_days + np.arange(81) * cadence_days
    time_days = 0.5 * (edges[1:] + edges[:-1])
    spot_model = evaluate_rotating_spot_profile(
        time_days,
        [240.0, 190.0],
        [0.35, 1.25],
        [0.15, 0.2],
        period_days,
        reference_time_days,
    ).sum(axis=1)
    expected_counts = 1400.0 + spot_model
    observed_counts = np.random.default_rng(8).poisson(expected_counts).astype(float)
    exposure = np.full(time_days.size, 1.0 / cadence_days)
    synthetic_spectrum("variable_number_stellar_spots", edges=edges, counts=observed_counts,
                       exposure=exposure, overwrite=True)

    sampling.sample(
        typeexpr="fire",
        typedata="inpt",
        strgexprsbrt="sbrt.fits",
        strgexpo="expo.fits",
        typeexpo="file",
        binsenerfull=edges,
        spectype=["spotrot"],
        spatdisttype=["line"],
        typeelem=["lghtlinevoig"],
        dictfitt={
            "typeelem": ["lghtlinevoig"],
            "spectype": ["spotrot"],
            "sbrtbacknorm": [np.full((time_days.size, 1, 1), 1400.0)],
            "listnamediff": ["back0000"],
        },
        spot_period_days=period_days,
        spot_reference_time_days=reference_time_days,
        limtparaelem={
            "flux": (80.0, 400.0),
            "elin": (0.05, period_days - 0.05),
            "fwhm": (0.08, 0.4),
        },
        stdvpropelemfire=[0.04, 0.04, 0.04],
        maxmgangdata=1e-4,
        anlytype="spec",
        fittminmnumbelempop0=0,
        fittmaxmnumbelempop0=3,
        inittype="rand",
        typeseed=5,
        probtran=0.8,
        probspmr=0.4,
        numbswep=600,
        numbburn=150,
        numbsamp=450,
        boolmakeplot=False,
        boolmakeplotinit=False,
        boolmakeplotfram=False,
        booldiag=False,
        typeverb=0,
        pathbase=str(tmp_path / "variable_number_stellar_spots"),
        strgcnfg="variable_number_stellar_spots",
    )

    output_path = (
        tmp_path / "variable_number_stellar_spots" / "data" / "outp"
        / "variable_number_stellar_spots" / "gdatfinlpost.h5"
    )
    with h5py.File(output_path, "r") as saved:
        counts = np.asarray(saved["listpostnumbelem"][()]).reshape(-1)
        likelihood = np.asarray(saved["listpostlliktotl"][()])
    assert np.all((counts >= 0) & (counts <= 3))
    assert np.isfinite(likelihood).all()
    # the catalog size changes through accepted birth, death, split, or merge moves
    posterior = readfile(str(output_path.with_suffix("")))
    proposal_types = np.asarray(posterior.listpostindxproptype).ravel().astype(int)
    accepted = np.asarray(posterior.listpostboolpropaccp).ravel().astype(bool)
    assert np.any(accepted & np.isin(proposal_types, (1, 2, 3, 4)))