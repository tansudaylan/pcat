import importlib.util
from pathlib import Path

import numpy as np
import pytest


EXAMPLE_SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "examples"
    / "voigt_spectral_line_catalog"
    / "voigt_spectral_line_catalog.py"
)
SPECIFICATION = importlib.util.spec_from_file_location(
    "pcat_voigt_spectral_line_catalog", EXAMPLE_SCRIPT
)
example = importlib.util.module_from_spec(SPECIFICATION)
SPECIFICATION.loader.exec_module(example)


def test_voigt_configuration_reuses_arcseconds_conversion(monkeypatch):
    from unittest.mock import Mock
    from tdpy.angles import arcseconds_to_radians

    shared = Mock(wraps=arcseconds_to_radians)
    monkeypatch.setattr(example, 'arcseconds_to_radians', shared)
    common, _, _ = example.build_configurations()
    assert common['maxmgangdata'] == 100.0 / (3600.0 * 180.0 / np.pi)
    assert type(common['maxmgangdata']) is float
    shared.assert_called_once_with(100.0)


def test_voigt_repeated_runs_preserve_existing_state_and_frames(tmp_path, monkeypatch):
    old_run = tmp_path / 'pcat_runs' / 'voigt_nomi'
    old_state = old_run / 'data' / 'outp' / 'voigt_nomi' / 'chain.dat'
    old_frame = old_run / 'visuals' / 'post' / 'fram' / 'frame_swep000000001.png'
    for saved in (old_state, old_frame):
        saved.parent.mkdir(parents=True, exist_ok=True)
        saved.write_bytes(b'preserve this output')
    runs = []

    def fake_sample(**configuration):
        runs.append(configuration['strgcnfg'])
        return configuration['strgcnfg']

    monkeypatch.setattr(example, '__file__', str(tmp_path / 'voigt_spectral_line_catalog.py'))
    monkeypatch.setattr(example.sampling, 'sample', fake_sample)
    first = example.run_voigt_profile_detection()
    second = example.run_voigt_profile_detection()
    assert first != second
    assert all(name.startswith('voigt_nomi_') for name in runs)
    assert all((tmp_path / 'pcat_runs' / name).is_dir() for name in runs)
    assert old_state.read_bytes() == old_frame.read_bytes() == b'preserve this output'


def test_voigt_rejects_existing_run_and_invalid_names(tmp_path, monkeypatch):
    monkeypatch.setattr(example, '__file__', str(tmp_path / 'voigt_spectral_line_catalog.py'))
    monkeypatch.setattr(example.sampling, 'sample', lambda **configuration: pytest.fail('must not sample'))
    existing = tmp_path / 'pcat_runs' / 'existing'
    existing.mkdir(parents=True)
    marker = existing / 'marker'
    marker.write_bytes(b'original')
    with pytest.raises(FileExistsError):
        example.run_voigt_profile_detection(run_name='existing')
    for invalid in ('', '.', '..', '../other', '/tmp/other'):
        with pytest.raises(ValueError, match='directory name'):
            example.run_voigt_profile_detection(run_name=invalid)
    assert marker.read_bytes() == b'original'


def test_all_examples_passes_distinct_voigt_run_names(tmp_path, monkeypatch):
    import pcat.plotting

    script = EXAMPLE_SCRIPT.parent.parent / 'run_all_examples.py'
    specification = importlib.util.spec_from_file_location('pcat_run_all_for_voigt_test', script)
    runner = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(runner)
    voigt_script = tmp_path / 'voigt_spectral_line_catalog' / 'voigt_spectral_line_catalog.py'
    old_root = voigt_script.parent / 'pcat_runs' / 'voigt_nomi'
    marker = old_root / 'visuals' / 'post' / 'fram' / 'previous.png'
    marker.parent.mkdir(parents=True)
    marker.write_bytes(b'previous frame')
    checked = []

    def run_script(actual_script, arguments):
        assert actual_script == voigt_script
        name = arguments[arguments.index('--run-name') + 1]
        example.run_voigt_profile_detection(smoke=True, run_name=name)

    def verify(output_root, run_name, **kwargs):
        assert output_root == old_root.parent / run_name
        assert output_root.is_dir()
        checked.append(run_name)

    monkeypatch.setattr(example, '__file__', str(voigt_script))
    monkeypatch.setattr(example.sampling, 'sample', lambda **configuration: None)
    monkeypatch.setattr(runner, 'ROOT', tmp_path)
    monkeypatch.setattr(runner, 'PIPELINE_EXAMPLES', [(voigt_script, ('--smoke',), old_root, 'voigt_nomi', False, True)])
    monkeypatch.setattr(runner, 'COLLAGE_EXAMPLES', ())
    monkeypatch.setattr(runner, 'UTILITY_EXAMPLES', ())
    monkeypatch.setattr(runner, 'run_script', run_script)
    monkeypatch.setattr(runner, 'verify_pipeline_outputs', verify)
    monkeypatch.setattr(pcat.plotting, 'make_posterior_animation_collage',
                        lambda output_path, **kwargs: output_path.write_bytes(b'collage'))
    runner.main()
    runner.main()
    assert len(checked) == 2 and checked[0] != checked[1]
    assert marker.read_bytes() == b'previous frame'


def test_voigt_reserved_directory_runs_real_sampler(tmp_path, monkeypatch):
    sample = example.sampling.sample

    def short_sample(**configuration):
        configuration.update(numbswep=40, numbburn=10, numbsamp=10, numbproc=1,
                             boolcheckconv=False, boolmakeplot=False, boolmakeplotinit=False,
                             boolmakeplotfram=False, boolmakeplotfinlpost=False, makeanim=False,
                             booldiag=False, typeverb=0)
        return sample(**configuration)

    monkeypatch.setattr(example, '__file__', str(tmp_path / 'voigt_spectral_line_catalog.py'))
    monkeypatch.setattr(example.sampling, 'sample', short_sample)
    example.run_voigt_profile_detection(run_name='native_smoke')
    run_root = tmp_path / 'pcat_runs' / 'native_smoke'
    assert (run_root / 'data' / 'outp' / 'native_smoke' / 'gdatfinlpost.p').is_file()


def test_voigt_profile_configuration_calls_pcat_pipeline(tmp_path, monkeypatch):
    calls = []

    def fake_sample(**configuration):
        calls.append(configuration)
        return {"configuration": configuration["strgcnfg"]}

    monkeypatch.setattr(example.sampling, "sample", fake_sample)
    monkeypatch.setattr(example, "__file__", str(tmp_path / "voigt_spectral_line_catalog.py"))

    result = example.run_voigt_profile_detection("nomi")

    configuration = calls[0]
    assert result == {"configuration": configuration["strgcnfg"]}
    assert configuration["strgcnfg"].startswith("voigt_nomi_")
    assert configuration["spectype"] == ["voig"]
    assert configuration["typeelem"] == ["lghtlinevoig"]
    assert configuration["strgexpo"] == pytest.approx(1.0e4)
    assert configuration["truenumbelempop0"] == 2
    assert configuration["typeseed"] == 0
    assert configuration["typeseedelem"] == 17
    assert configuration["inittype"] == "rand"
    assert configuration["numbframanim"] == 24
    assert configuration["dicttrue"]["typeelem"] == ["lghtlinevoig"]
    assert configuration["dictfitt"]["spectype"] == ["voig"]


@pytest.mark.parametrize("verbosity", ["0", "1"])
def test_run_directory_narration_follows_tdpy_verbosity(verbosity, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(example, "__file__", str(tmp_path / "voigt_spectral_line_catalog.py"))
    monkeypatch.setenv("TDPY_VERBOSITY", verbosity)
    monkeypatch.setattr(example.sampling, "sample", lambda **configuration: None)

    example.run_voigt_profile_detection(run_name='test_run')

    expected_output = [f"Writing to {tmp_path / 'pcat_runs' / 'test_run'}..."] if verbosity == "1" else []
    assert capsys.readouterr().out.splitlines() == expected_output


def test_spectral_example_exposes_each_profile_specific_parameter_set():
    from pcat.spectral import spectral_profile_parameters

    for profile in example.SPECTRAL_EXAMPLE_PROFILES:
        common, _, _ = example.build_configurations(spectral_profile=profile)
        assert common["spectype"] == [profile]
        assert common["dictfitt"]["spectype"] == [profile]
        assert len(common["stdvpropelemfire"]) == len(spectral_profile_parameters(profile))
        assert common["limtparaelem"]["flux"] == (0.2, 10.0)
    assert example.build_configurations(spectral_profile="pvoi")[0]["limtparaelem"]["frac"] == (0.0, 1.0)
    assert example.build_configurations(spectral_profile="skew")[0]["limtparaelem"]["skew"] == (-10.0, 10.0)


def test_spectral_example_exposes_each_supported_instrument_lsf():
    gaussian = example.build_configurations(lsftype="gaus", lsfresolvingpower=4500.0)[0]
    tabulated = example.build_configurations(lsftype="tabu", lsfkernel_sigma=1.5)[0]

    assert gaussian["lsftype"] == "gaus"
    assert gaussian["lsfresolvingpower"] == pytest.approx(4500.0)
    assert tabulated["lsftype"] == "tabu"
    assert tabulated["lsfkernel"].sum() == pytest.approx(1.0)


def test_energy_dispersion_profile_requires_an_instrument_response():
    with pytest.raises(ValueError, match="requires an instrument response"):
        example.build_configurations(spectral_profile="edis")

    response = lambda centers: np.full_like(centers, 0.01)
    common, _, _ = example.build_configurations(spectral_profile="edis", edisintp=response)
    assert common["edisintp"] is response


def test_background_only_spectrum_repeats_seeded_data_and_proposals(tmp_path):
    first = example.run_background_only_spectrum(tmp_path / 'first', seed=0)
    second = example.run_background_only_spectrum(tmp_path / 'second', seed=0)
    different = example.run_background_only_spectrum(tmp_path / 'different', seed=1)
    for name in ('cntpdata', 'listpostnumbelem', 'listpostindxproptype',
                 'listpostboolpropaccp', 'listpostboolpropfilt'):
        np.testing.assert_array_equal(getattr(first, name), getattr(second, name))
    assert not np.array_equal(first.cntpdata, different.cntpdata)


@pytest.mark.parametrize('seed', [-1, 2**32, True, 0.5])
def test_background_only_spectrum_rejects_bad_seed_before_writing(tmp_path, seed):
    output = tmp_path / 'run'
    with pytest.raises(ValueError, match='seed'):
        example.run_background_only_spectrum(output, seed=seed)
    assert not output.exists()


def test_background_only_spectrum_restores_rng_when_sampler_fails(tmp_path, monkeypatch):
    original = np.random.get_state()

    def fail(**configuration):
        np.random.random()
        raise RuntimeError('sampler failed')

    monkeypatch.setattr(example.sampling, 'sample', fail)
    with pytest.raises(RuntimeError, match='sampler failed'):
        example.run_background_only_spectrum(tmp_path / 'run', seed=0)
    restored = np.random.get_state()
    assert restored[0] == original[0] and restored[2:] == original[2:]
    np.testing.assert_array_equal(restored[1], original[1])


def test_background_only_notebook_cell_runs_in_isolated_kernel(tmp_path):
    import sys
    from jupyter_client import KernelManager
    from jupyter_client.kernelspec import KernelSpec

    nbformat = pytest.importorskip('nbformat')
    nbclient = pytest.importorskip('nbclient')
    notebook_path = EXAMPLE_SCRIPT.with_suffix('.ipynb')
    before = notebook_path.read_bytes()
    notebook = nbformat.reads(before.decode('utf-8'), as_version=4)
    nbformat.validate(notebook)
    assert len({cell.id for cell in notebook.cells}) == len(notebook.cells)
    for cell in notebook.cells:
        assert cell.metadata['id'] == cell.id
        assert cell.metadata['language'] == ('markdown' if cell.cell_type == 'markdown' else 'python')
    cells = [cell.source for cell in notebook.cells if 'run_null_spectrum = False' in cell.source]
    assert len(cells) == 1
    source = cells[0].replace('run_null_spectrum = False', 'run_null_spectrum = True')
    source += '''
probabilities = catalog_count_probabilities(counts, minlength=4)
assert len(counts) == 400 and probabilities[0] > 0
assert abs(sum(probabilities) - 1.) < 1.e-12
assert output.is_dir()
'''
    setup = f'''import pcat.demo as demo
original_loader = demo.load_example_namespace
def temporary_loader(name):
    namespace = original_loader(name)
    namespace['__file__'] = {str(tmp_path / 'example.py')!r}
    return namespace
demo.load_example_namespace = temporary_loader'''
    scratch = nbformat.v4.new_notebook(cells=[nbformat.v4.new_code_cell(setup),
                                              nbformat.v4.new_code_cell(source)])
    manager = KernelManager(kernel_name='python3')
    manager._kernel_spec = KernelSpec(argv=[sys.executable, '-m', 'ipykernel_launcher', '-f', '{connection_file}'],
                                      display_name='Test Python', language='python')
    nbclient.NotebookClient(scratch, km=manager, timeout=120,
                            resources={'metadata': {'path': str(tmp_path)}}).execute()
    assert any('line_count_probabilities' in str(output.get('data', {})) for output in scratch.cells[1].outputs)
    assert notebook_path.read_bytes() == before
