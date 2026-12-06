import importlib.util

import numpy as np
import pytest

from pcat.mejiro_lens import (  # noqa: E402
    LABELS, PARAMETERS, add_one_subhalo, mejiro_lens_log_likelihood, render_mejiro_counts,
    run_mejiro_lens_inference, simulate_mejiro_exposure,
)
from pcat import mejiro_lens as mejiro_lens_module  # noqa: E402
from pcat.plotting import plot_lens_parameter_recovery  # noqa: E402


def _example_scalar_log_likelihood(state, model, values):
    return -0.5 * values[0] ** 2


def test_one_subhalo_output_names_preserve_historical_run(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from examples.mejiro_roman_strong_lens import mejiro_roman_strong_lens as example

    tag = '20261129_120000_abc12345'
    monkeypatch.setattr(example, 'utc_random_run_tag', lambda: tag)
    historical = tmp_path / 'previous' / 'summary.json'
    historical.parent.mkdir()
    historical.write_text('historical', encoding='utf-8')
    specification = {'observed_counts': np.ones((2, 2)), 'pixel_scale': 1.,
                     'true_parameters': np.ones(2), 'band': 'F129', 'backend': 'synthetic',
                     'lens_redshift_list': [0.5], 'kwargs_lens': [{'Rs': 1., 'r_trunc': 2.}]}
    posterior = SimpleNamespace(listpostparagenrscalbase=np.array([[1., 1.], [2., 2.]]))
    monkeypatch.setattr(example, 'simulate_mejiro_exposure', lambda **kwargs: specification)
    monkeypatch.setattr(example, 'run_mejiro_lens_inference', lambda *args, **kwargs: posterior)
    monkeypatch.setattr(example, 'render_mejiro_counts', lambda *args: np.ones((2, 2)))
    monkeypatch.setattr(example, 'labels_for_specification', lambda *args: ['one', 'two'])

    def fake_plot(output, *args, **kwargs):
        output.parent.mkdir(parents=True, exist_ok=True)
        output = output.with_suffix('.png')
        output.write_bytes(b'figure')
        return output

    monkeypatch.setattr(example, 'plot_lens_image_fit', fake_plot)
    monkeypatch.setattr(example, 'plot_lens_parameter_recovery', fake_plot)
    summary = example.run_one_subhalo_example(smoke=True, output_root=tmp_path)
    assert summary['summary_path'].name == f'pcat_mejiro_one_subhalo_summary_{tag}.json'
    assert summary['summary_path'].is_file()
    assert all(path.name.startswith('pcat_') and tag in path.name for path in summary['figure_paths'])
    assert historical.read_text(encoding='utf-8') == 'historical'
    with pytest.raises(FileExistsError):
        example.run_one_subhalo_example(smoke=True, output_root=tmp_path)
    assert historical.read_text(encoding='utf-8') == 'historical'

    concurrent_tag = '20261129_120001_abc12345'
    monkeypatch.setattr(example, 'utc_random_run_tag', lambda: concurrent_tag)
    concurrent = tmp_path / f'mejiro_one_subhalo_{concurrent_tag}' / f'pcat_mejiro_one_subhalo_summary_{concurrent_tag}.json'

    def create_concurrent_summary(*args, **kwargs):
        concurrent.write_text('concurrent', encoding='utf-8')
        return posterior

    monkeypatch.setattr(example, 'run_mejiro_lens_inference', create_concurrent_summary)
    with pytest.raises(FileExistsError):
        example.run_one_subhalo_example(smoke=True, output_root=tmp_path)
    assert concurrent.read_text(encoding='utf-8') == 'concurrent'


def test_example_static_figures_use_distinct_prefixed_paths(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from examples.mejiro_roman_strong_lens import mejiro_roman_strong_lens as example

    tags = iter(('20261129_120000_abc12345', '20261129_120001_abc12345'))
    monkeypatch.setattr(example, 'VISUAL_PATH', tmp_path)
    monkeypatch.setattr(example, 'utc_random_run_tag', lambda: next(tags))
    specification = {'psf_fwhm': 1., 'observed_counts': np.ones((2, 2)),
                     'pixel_scale': 1., 'true_parameters': np.ones(len(example.LABELS))}
    draws = np.arange(8 * len(example.LABELS), dtype=float).reshape(8, -1) + 1.
    posterior = SimpleNamespace(listpostparagenrscalbase=draws, listpostboolpropaccp=[True],
                                listpostlliktotl=[-1.])
    monkeypatch.setattr(example, 'simulate_mejiro_exposure', lambda: specification)
    monkeypatch.setattr(example, 'sample', lambda *args: posterior)
    monkeypatch.setattr(example, 'render_mejiro_counts', lambda *args: np.ones((2, 2)))
    monkeypatch.setattr(example, 'gelman_rubin', lambda *args: 1.)

    def fake_plot(output, *args, **kwargs):
        output = output.with_suffix('.png')
        output.write_bytes(b'figure')
        return output

    monkeypatch.setattr(example, 'plot_lens_image_fit', fake_plot)
    monkeypatch.setattr(example, 'plot_lens_parameter_recovery', fake_plot)
    monkeypatch.setattr(example, 'write_replicated_image_animation', lambda *args: tmp_path / 'animation.gif')
    historical = tmp_path / 'mejiro_roman_lens_posterior.png'
    historical.write_bytes(b'historical')
    first = example.run_example()
    second = example.run_example()
    for result in (first, second):
        for index in (0, 1, 3):
            assert result['figure_paths'][index].name.startswith('pcat_')
            assert result['figure_paths'][index].is_file()
    assert first['figure_paths'][0] != second['figure_paths'][0]
    assert historical.read_bytes() == b'historical'


def test_example_psf_plot_refuses_existing_destination(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from examples.mejiro_roman_strong_lens import mejiro_roman_strong_lens as example

    monkeypatch.setattr(example, 'VISUAL_PATH', tmp_path)
    tag = '20261129_120000_abc12345'
    truth = np.ones(len(example.LABELS))
    draws = np.arange(8 * len(truth), dtype=float).reshape(8, -1) + 1.
    posterior = SimpleNamespace(listpostparagenrscalbase=draws)
    specification = {'true_parameters': truth, 'psf_fwhm': 1.}
    output = example.plot_psf_mismodeling(specification, posterior, posterior, 'png', run_tag=tag)
    original = output.read_bytes()
    with pytest.raises(FileExistsError):
        example.plot_psf_mismodeling(specification, posterior, posterior, 'png', run_tag=tag)
    assert output.read_bytes() == original
    assert list(tmp_path.iterdir()) == [output]


@pytest.mark.parametrize('occupied', ['state', 'visuals', 'utility', 'collage', 'dangling', 'fresh_root'])
def test_batch_runner_refuses_existing_fixed_outputs_before_running(tmp_path, monkeypatch, occupied):
    import pcat.plotting
    from examples import run_all_examples as runner

    script = tmp_path / 'pipeline' / 'pipeline.py'
    output_root = tmp_path / 'pipeline' / 'run'
    utility = tmp_path / 'utility' / 'visuals' / 'output.png'
    tag = '20261129_120000_abc12345'
    paths = {
        'state': output_root / 'data' / 'outp' / 'run',
        'visuals': output_root / 'visuals',
        'utility': utility,
        'collage': tmp_path / f'pcat_posterior_samples_{tag}.gif',
        'dangling': utility,
        'fresh_root': output_root,
    }
    existing = paths[occupied]
    existing.parent.mkdir(parents=True, exist_ok=True)
    if occupied == 'dangling':
        existing.symlink_to(tmp_path / 'missing-target')
    elif occupied == 'fresh_root':
        existing.mkdir()
        (existing / 'previous.txt').write_bytes(b'prior output')
    else:
        existing.write_bytes(b'prior output')
    calls = []
    monkeypatch.setattr(runner, 'ROOT', tmp_path)
    monkeypatch.setattr(runner, 'utc_random_run_tag', lambda: tag)
    arguments = ('--fresh',) if occupied == 'fresh_root' else ()
    monkeypatch.setattr(runner, 'PIPELINE_EXAMPLES', ((script, arguments, output_root, 'run', False, False),))
    monkeypatch.setattr(runner, 'COLLAGE_EXAMPLES', ())
    monkeypatch.setattr(runner, 'UTILITY_EXAMPLES', ((tmp_path / 'utility.py', utility),))
    monkeypatch.setattr(runner, 'run_script', lambda *args: calls.append(args))
    monkeypatch.setattr(pcat.plotting, 'make_posterior_animation_collage', lambda **kwargs: calls.append(kwargs))
    with pytest.raises(FileExistsError, match='Refusing to overwrite'):
        runner.main()
    assert not calls
    if occupied == 'dangling':
        assert existing.is_symlink()
    elif occupied == 'fresh_root':
        assert (existing / 'previous.txt').read_bytes() == b'prior output'
    else:
        assert existing.read_bytes() == b'prior output'


def test_batch_runner_runs_when_fixed_outputs_are_absent(tmp_path, monkeypatch):
    import pcat.plotting
    from examples import run_all_examples as runner

    script = tmp_path / 'pipeline' / 'pipeline.py'
    utility_script = tmp_path / 'utility.py'
    output_root = tmp_path / 'pipeline' / 'run'
    utility = tmp_path / 'utility' / 'visuals' / 'output.png'
    tag = '20261129_120000_abc12345'
    historical = tmp_path / 'pcat_posterior_samples.gif'
    historical.write_bytes(b'historical')
    calls = []

    def run_script(actual_script, arguments=()):
        calls.append(actual_script)
        if actual_script == utility_script:
            utility.parent.mkdir(parents=True)
            utility.write_bytes(b'utility')

    def make_collage(output_path, **kwargs):
        output_path.write_bytes(b'collage')

    monkeypatch.setattr(runner, 'ROOT', tmp_path)
    monkeypatch.setattr(runner, 'utc_random_run_tag', lambda: tag)
    monkeypatch.setattr(runner, 'PIPELINE_EXAMPLES', ((script, (), output_root, 'run', False, False),))
    monkeypatch.setattr(runner, 'COLLAGE_EXAMPLES', ())
    monkeypatch.setattr(runner, 'UTILITY_EXAMPLES', ((utility_script, utility),))
    monkeypatch.setattr(runner, 'run_script', run_script)
    monkeypatch.setattr(runner, 'verify_pipeline_outputs', lambda *args, **kwargs: None)
    monkeypatch.setattr(pcat.plotting, 'make_posterior_animation_collage', make_collage)
    runner.main()
    assert calls == [script, utility_script]
    assert utility.read_bytes() == b'utility'
    assert (tmp_path / f'pcat_posterior_samples_{tag}.gif').read_bytes() == b'collage'
    assert historical.read_bytes() == b'historical'
    with pytest.raises(FileExistsError):
        runner.main()
    assert calls == [script, utility_script]


def test_batch_collage_preserves_concurrent_destination(tmp_path, monkeypatch):
    import pcat.plotting
    from examples import run_all_examples as runner

    tag = '20261129_120000_abc12345'
    output = tmp_path / f'pcat_posterior_samples_{tag}.gif'
    historical = tmp_path / 'pcat_posterior_samples.gif'
    historical.write_bytes(b'historical')

    def make_collage(output_path, **kwargs):
        output_path.write_bytes(b'new collage')
        output.write_bytes(b'concurrent')

    monkeypatch.setattr(runner, 'ROOT', tmp_path)
    monkeypatch.setattr(runner, 'utc_random_run_tag', lambda: tag)
    monkeypatch.setattr(runner, 'PIPELINE_EXAMPLES', ())
    monkeypatch.setattr(runner, 'COLLAGE_EXAMPLES', ())
    monkeypatch.setattr(runner, 'UTILITY_EXAMPLES', ())
    monkeypatch.setattr(pcat.plotting, 'make_posterior_animation_collage', make_collage)
    with pytest.raises(FileExistsError):
        runner.main()
    assert output.read_bytes() == b'concurrent'
    assert historical.read_bytes() == b'historical'
    assert set(tmp_path.iterdir()) == {output, historical}


def test_batch_runner_preserves_prior_mejiro_output(tmp_path, monkeypatch):
    import pcat.plotting
    from examples import run_all_examples as runner

    script = tmp_path / 'mejiro_roman_strong_lens' / 'mejiro_roman_strong_lens.py'
    visuals = script.parent / 'visuals'
    visuals.mkdir(parents=True)
    old_output = visuals / 'pcat_mejiro_roman_lens_image_fit.png'
    old_output.write_bytes(b'historical')
    generated = []

    def run_script(actual_script):
        assert actual_script == script
        tag = f'20261129_12000{len(generated)}_abc12345'
        directory = visuals / f'mejiro_roman_lens_{tag}'
        directory.mkdir()
        output = directory / f'pcat_mejiro_roman_lens_image_fit_{tag}.png'
        output.write_bytes(b'new')
        generated.append(output)

    monkeypatch.setattr(runner, 'ROOT', tmp_path)
    monkeypatch.setattr(runner, 'PIPELINE_EXAMPLES', ())
    monkeypatch.setattr(runner, 'COLLAGE_EXAMPLES', ())
    monkeypatch.setattr(runner, 'UTILITY_EXAMPLES', ((script, old_output),))
    monkeypatch.setattr(runner, 'run_script', run_script)
    monkeypatch.setattr(pcat.plotting, 'make_posterior_animation_collage',
                        lambda output_path, **kwargs: output_path.write_bytes(b'collage'))
    runner.main()
    runner.main()
    assert len(generated) == 2 and all(output.read_bytes() == b'new' for output in generated)
    assert old_output.read_bytes() == b'historical'


def test_example_sample_preserves_existing_runs(tmp_path, monkeypatch):
    from examples.mejiro_roman_strong_lens import mejiro_roman_strong_lens as example

    tag = '20261129_120000_abc12345'
    monkeypatch.setattr(example, 'EXAMPLE_PATH', tmp_path)
    monkeypatch.setattr(example, 'utc_random_run_tag', lambda: tag)
    historical = tmp_path / 'pcat_runs' / 'mejiro_samplegg_f129' / 'data' / 'outp' / 'mejiro_samplegg_f129'
    historical.mkdir(parents=True)
    sentinel = historical / 'state.pkl'
    sentinel.write_bytes(b'historical state')
    calls = []

    def fake_inference(specification, output_root, run_name, **configuration):
        calls.append((specification, output_root, run_name, configuration))
        return 'posterior'

    monkeypatch.setattr(example, 'run_mejiro_lens_inference', fake_inference)
    assert example.sample({'data': 1}, 'mejiro_samplegg_f129', smoke=True) == 'posterior'
    run_name = f'mejiro_samplegg_f129_{tag}'
    assert calls[0][1:3] == (tmp_path, run_name)
    assert (tmp_path / 'pcat_runs' / run_name).is_dir()
    assert sentinel.read_bytes() == b'historical state'
    with pytest.raises(FileExistsError):
        example.sample({'data': 1}, 'mejiro_samplegg_f129', smoke=True)
    assert len(calls) == 1
    assert sentinel.read_bytes() == b'historical state'


def test_example_sample_accepts_reserved_run_with_native_sampler(tmp_path, monkeypatch):
    from examples.mejiro_roman_strong_lens import mejiro_roman_strong_lens as example
    from pcat.main import sample as sample_pcat

    monkeypatch.setattr(example, 'EXAMPLE_PATH', tmp_path)
    monkeypatch.setattr(example, 'utc_random_run_tag', lambda: '20261129_120000_abc12345')

    def synthetic_inference(specification, output_root, run_name, **configuration):
        return sample_pcat(
            typeexpr='gener', retr_llik=_example_scalar_log_likelihood, parameter_names=('x',),
            prior_types=('self',), prior_minima=(-2.,), prior_maxima=(2.,), initial_values=(0.,),
            pathbase=str(output_root), strgcnfg=run_name, numbproc=1, numbswep=8,
            numbburn=2, numbsamp=6, typeseed=7, boolmakeplot=False, boolmakeplotinit=False,
            boolmakeplotfram=False, boolmakeplotfinlpost=False, makeanim=False, typeverb=0,
        )

    monkeypatch.setattr(example, 'run_mejiro_lens_inference', synthetic_inference)
    posterior = example.sample({}, 'mejiro_samplegg_f129', smoke=True)
    assert len(posterior.listpostparagenrscalbase) == 6
    assert (tmp_path / 'pcat_runs' / 'mejiro_samplegg_f129_20261129_120000_abc12345' / 'data').is_dir()


def test_replicated_animation_uses_prefixed_tag_and_preserves_old_file(tmp_path, monkeypatch):
    from examples.mejiro_roman_strong_lens import mejiro_roman_strong_lens as example
    from PIL import Image

    tag = '20261129_120000_abc12345'
    monkeypatch.setattr(example, 'VISUAL_PATH', tmp_path)
    monkeypatch.setattr(example, 'utc_random_run_tag', lambda: tag)
    snapshots = [{'paragenrscalfull': np.ones(len(example.LABELS))},
                 {'paragenrscalfull': np.full(len(example.LABELS), 2.)}]
    monkeypatch.setattr(example, 'animation_states', lambda posterior: snapshots)
    monkeypatch.setattr(example, 'animation_phase_labels', lambda states: ['Initial', 'Posterior'])
    monkeypatch.setattr(example, 'render_mejiro_counts', lambda specification, parameters: np.full((4, 4), parameters[0]))
    historical = tmp_path / 'mejiro_roman_lens_replicated.gif'
    historical.write_bytes(b'historical')

    result = example.write_replicated_image_animation(object(), {'sky_counts': 1.})

    assert result == tmp_path / f'pcat_mejiro_roman_lens_replicated_{tag}.gif'
    assert historical.read_bytes() == b'historical'
    with Image.open(result) as animation:
        assert animation.n_frames == 2
    saved = result.read_bytes()
    with pytest.raises(FileExistsError, match='Refusing to overwrite'):
        example.write_replicated_image_animation(object(), {'sky_counts': 1.})
    assert result.read_bytes() == saved
    assert historical.read_bytes() == b'historical'


def test_replicated_animation_does_not_replace_concurrent_output(tmp_path, monkeypatch):
    from examples.mejiro_roman_strong_lens import mejiro_roman_strong_lens as example

    tag = '20261129_120000_abc12345'
    monkeypatch.setattr(example, 'VISUAL_PATH', tmp_path)
    monkeypatch.setattr(example, 'utc_random_run_tag', lambda: tag)
    snapshots = [{'paragenrscalfull': np.ones(len(example.LABELS))},
                 {'paragenrscalfull': np.full(len(example.LABELS), 2.)}]
    monkeypatch.setattr(example, 'animation_states', lambda posterior: snapshots)
    monkeypatch.setattr(example, 'animation_phase_labels', lambda states: ['Initial', 'Posterior'])
    monkeypatch.setattr(example, 'render_mejiro_counts', lambda specification, parameters: np.full((4, 4), parameters[0]))
    output = tmp_path / f'pcat_mejiro_roman_lens_replicated_{tag}.gif'
    original_writer = example.make_image_sequence_animation

    def create_concurrent_output(*args, **kwargs):
        generated = original_writer(*args, **kwargs)
        output.write_bytes(b'concurrent output')
        return generated

    monkeypatch.setattr(example, 'make_image_sequence_animation', create_concurrent_output)
    with pytest.raises(FileExistsError):
        example.write_replicated_image_animation(object(), {'sky_counts': 1.})
    assert output.read_bytes() == b'concurrent output'
    assert list(tmp_path.iterdir()) == [output]


@pytest.fixture(scope="module")
def specification():
    pytest.importorskip("mejiro")
    pytest.importorskip("roman_technical_information")
    return simulate_mejiro_exposure()


def test_add_one_subhalo_appends_a_same_plane_tnfw_without_mutating_input():
    specification = {
        "z_lens": 0.3,
        "z_source": 1.5,
        "lens_model_list": ["SIE", "SHEAR"],
        "lens_redshift_list": [0.3, 0.3],
        "kwargs_lens": [
            {"theta_E": 0.7, "e1": 0.08, "e2": -0.04, "center_x": 0.0, "center_y": 0.0},
            {"gamma1": 0.02, "gamma2": 0.01},
        ],
        "kwargs_source": [{"center_x": 0.04, "center_y": 0.02}],
        "kwargs_lens_light": [],
    }
    original = {key: value.copy() if isinstance(value, list) else value for key, value in specification.items()}

    result = add_one_subhalo(specification)

    assert result["lens_model_list"] == ["SIE", "SHEAR", "TNFW"]
    assert result["lens_redshift_list"] == [0.3, 0.3, 0.3]
    assert result["kwargs_lens"][-1] == {
        "Rs": 0.12, "alpha_Rs": 0.04, "r_trunc": 0.5, "center_x": 0.6, "center_y": -0.2,
    }
    assert result["true_parameters"].shape == (len(PARAMETERS) + 3,)
    assert len(specification["lens_model_list"]) == len(original["lens_model_list"])
    assert specification["kwargs_lens"] == original["kwargs_lens"]
    with pytest.raises(ValueError, match="already includes"):
        add_one_subhalo(result)


@pytest.mark.parametrize("halo_redshift", [0.3, 0.7])
def test_native_mejiro_bridge_preserves_single_and_multiple_lens_planes(monkeypatch, tmp_path, halo_redshift):
    import builtins
    from copy import deepcopy
    from astropy.cosmology import Planck18
    from chalcedon import ImageModel, LensModel, LightModel, PixelGrid, PSF
    from chalcedon.imaging import make_grid_with_coordtransform

    geometry = make_grid_with_coordtransform(31, 0.08)
    pixel = {"nx": 31, "ny": 31, "ra_at_xy_0": geometry[2],
             "dec_at_xy_0": geometry[3], "transform_pix2angle": geometry[6]}
    specification = {
        "backend": "chalcedon", "z_lens": 0.3, "z_source": 1.5,
        "lens_redshift_list": [0.3, 0.3, halo_redshift], "psf_fwhm": 0.08,
        "kwargs_pixel": pixel, "kwargs_numerics": {"supersampling_factor": 2},
        "lens_model_list": ["SIE", "SHEAR", "TNFW"],
        "source_light_model_list": ["GAUSSIAN"], "lens_light_model_list": [],
        "kwargs_lens": [
            {"theta_E": 0.7, "e1": 0.08, "e2": -0.04, "center_x": 0, "center_y": 0},
            {"gamma1": 0.02, "gamma2": 0.01},
            {"Rs": 0.12, "alpha_Rs": 0.04, "r_trunc": 0.5,
             "center_x": 0.6, "center_y": -0.2},
        ],
        "kwargs_source": [{"amp": 1.0, "sigma": 0.06, "center_x": 0.04, "center_y": 0.02}],
        "kwargs_lens_light": [], "exposure_time": 146.0, "sky_counts": 3.0,
        "cosmology_yaml": Planck18.to_format("yaml"),
    }
    original = deepcopy(specification)
    parameters = np.array([specification[group][index][key]
                           for _, group, index, key, *_ in PARAMETERS])
    lens = LensModel(specification["lens_model_list"], multi_plane=halo_redshift != 0.3,
                     z_lens=0.3, z_source=1.5,
                     lens_redshift_list=specification["lens_redshift_list"], cosmo=Planck18)
    renderer = ImageModel(PixelGrid(**pixel), PSF("GAUSSIAN", fwhm=0.08), lens,
                          LightModel(["GAUSSIAN"]), LightModel([]),
                          kwargs_numerics=specification["kwargs_numerics"])
    expected = renderer.image(specification["kwargs_lens"], specification["kwargs_source"], []) * 146 + 3
    original_import = builtins.__import__

    def forbid_lenstronomy(name, *args, **kwargs):
        if name == "lenstronomy" or name.startswith("lenstronomy."):
            pytest.fail("Native Mejiro specifications must stay independent of Lenstronomy")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", forbid_lenstronomy)
    actual = render_mejiro_counts(specification, parameters)
    np.testing.assert_allclose(actual, expected, rtol=1e-13, atol=1e-13)
    assert np.isfinite(actual).all() and np.all(actual >= 3)
    for group in ("kwargs_lens", "kwargs_source", "kwargs_lens_light"):
        assert specification[group] == original[group]
    if halo_redshift != 0.3:
        from astropy.cosmology import Cosmology

        renderer_before = mejiro_lens_module._image_model(specification)
        with monkeypatch.context() as cached:
            cached.setattr(Cosmology, "from_format", lambda *args, **kwargs: pytest.fail(
                "Cached likelihood evaluations must reuse the restored cosmology"))
            np.testing.assert_allclose(render_mejiro_counts(specification, parameters), expected)
        specification["cosmology_yaml"] = Planck18.clone(Om0=0.4, name="comparison").to_format("yaml")
        assert mejiro_lens_module._image_model(specification) is not renderer_before
        specification.pop("cosmology_yaml")
        with pytest.raises(ValueError, match="cosmology_yaml"):
            render_mejiro_counts(specification, parameters)
        sampling_specification = deepcopy(original)
        sampling_specification["observed_counts"] = np.random.default_rng(2026).poisson(expected)
        sampling_specification["true_parameters"] = parameters
        posterior = run_mejiro_lens_inference(
            sampling_specification, tmp_path, "native_multiplane", numbswep=60,
            numbburn=20, numbsamp=20, numbproc=1, numbframanim=4)
        draws = np.asarray(posterior.listpostparagenrscalbase)
        assert draws.shape == (20, len(PARAMETERS))
        assert np.isfinite(draws).all()
        assert np.isfinite(posterior.listpostlliktotl).all()
        assert posterior.mejiro_specification["cosmology_yaml"] == original["cosmology_yaml"]


def test_pcat_model_reproduces_mejiro_image(specification):
    # the PCAT likelihood must evaluate exactly the image that mejiro rendered
    model = render_mejiro_counts(specification, specification["true_parameters"])
    np.testing.assert_allclose(model, specification["expected_counts"], rtol=1e-10)
    assert model.shape == specification["observed_counts"].shape
    assert specification["sky_counts"] > 0.0
    assert len(specification["true_parameters"]) == len(PARAMETERS) == len(LABELS)


def test_mejiro_one_subhalo_exposure_is_rendered_and_sampled(tmp_path):
    pytest.importorskip("mejiro")
    pytest.importorskip("roman_technical_information")
    specification = simulate_mejiro_exposure(one_subhalo=True)
    expected = render_mejiro_counts(specification, specification["true_parameters"])

    assert specification["lens_model_list"][-1] == "TNFW"
    assert specification["lens_redshift_list"][-1] == specification["z_lens"]
    assert len(specification["true_parameters"]) == len(PARAMETERS) + 3
    np.testing.assert_allclose(expected, specification["expected_counts"], rtol=1e-12, atol=1e-12)
    assert np.ptp(expected - specification["sky_counts"]) > 0.0
    assert not np.allclose(
        specification["mejiro_counts"] + specification["sky_counts"], expected,
    )

    specification["observed_counts"] = np.random.default_rng(2028).poisson(expected).astype(float)
    posterior = run_mejiro_lens_inference(
        specification, tmp_path, "mejiro_one_subhalo", numbswep=60,
        numbburn=20, numbsamp=20, numbproc=1, numbframanim=4,
    )
    draws = np.asarray(posterior.listpostparagenrscalbase)
    assert draws.shape == (20, len(PARAMETERS) + 3)
    assert np.isfinite(draws).all()


def test_one_subhalo_example_writes_recovery_figures(tmp_path):
    pytest.importorskip("mejiro")
    pytest.importorskip("roman_technical_information")
    from examples.mejiro_roman_strong_lens.mejiro_roman_strong_lens import run_one_subhalo_example

    summary = run_one_subhalo_example(smoke=True, output_root=tmp_path)

    assert summary["lens_profile"] == "TNFW"
    assert len(summary["true_parameters"]) == len(PARAMETERS) + 3
    assert summary["subhalo_parameters"]["prior_ranges"] == {
        "subhalo_alpha_Rs": [0.002, 0.10],
        "subhalo_x": [-0.8, 0.8],
        "subhalo_y": [-0.8, 0.8],
    }
    assert summary["retained_draws"] == 100
    assert len(summary["figure_paths"]) == 2
    assert all(path.is_file() for path in summary["figure_paths"])
    assert summary["summary_path"].is_file()
    assert summary["summary_path"].name.startswith('pcat_mejiro_one_subhalo_summary_')
    assert all(path.name.startswith('pcat_') for path in summary["figure_paths"])


def test_likelihood_prefers_injected_lens(specification):
    class State:
        mejiro_specification = specification

    truth = specification["true_parameters"]
    shifted = truth.copy()
    shifted[0] += 0.05  # [arcsec], Einstein radius
    assert mejiro_lens_log_likelihood(State, "fitt", truth) > mejiro_lens_log_likelihood(State, "fitt", shifted)


def test_likelihood_keeps_zero_expected_counts_exact(monkeypatch):
    class State:
        mejiro_specification = {"observed_counts": np.array([0.0, 1.0])}

    monkeypatch.setattr(
        mejiro_lens_module,
        "render_mejiro_counts",
        lambda specification, parameters: np.array([0.0, 0.0]),
    )

    result = mejiro_lens_log_likelihood(State, "fitt", np.array([]))

    assert result == -np.inf


def test_likelihood_rejects_negative_expected_counts(monkeypatch):
    class State:
        mejiro_specification = {"observed_counts": np.array([1.0])}

    monkeypatch.setattr(
        mejiro_lens_module,
        "render_mejiro_counts",
        lambda specification, parameters: np.array([-1.0]),
    )

    with pytest.raises(ValueError, match="nonnegative"):
        mejiro_lens_log_likelihood(State, "fitt", np.array([]))


def test_pcat_samples_mejiro_exposure(specification, tmp_path):
    posterior = run_mejiro_lens_inference(
        specification, tmp_path, "mejiro_test", numbswep=300, numbburn=100, numbsamp=100, numbproc=1,
        numbframanim=4,
    )
    draws = np.asarray(posterior.listpostparagenrscalbase)
    assert draws.shape == (100, len(PARAMETERS))
    minima = np.array([row[4] for row in PARAMETERS])
    maxima = np.array([row[5] for row in PARAMETERS])
    assert np.all((draws >= minima) & (draws <= maxima))
    assert np.isfinite(np.asarray(posterior.listpostlliktotl)).all()
    assert len(posterior.listanimstate) == 4
    path = plot_lens_parameter_recovery(tmp_path / "recovery", draws, specification["true_parameters"],
                                        labels=LABELS)
    assert path.is_file()


def test_example_configuration_uses_mejiro_pipeline(monkeypatch, tmp_path):
    pytest.importorskip("mejiro")
    pytest.importorskip("roman_technical_information")
    script = __import__("pathlib").Path(__file__).resolve().parents[1] / "examples" / \
        "mejiro_roman_strong_lens" / "mejiro_roman_strong_lens.py"
    module_specification = importlib.util.spec_from_file_location("mejiro_example", script)
    example = importlib.util.module_from_spec(module_specification)
    module_specification.loader.exec_module(example)
    captured = {}

    def fake_inference(specification, output_root, run_name, **configuration):
        captured.update(configuration, run_name=run_name)
        raise RuntimeError("stop after configuration")

    monkeypatch.setattr(example, "run_mejiro_lens_inference", fake_inference)
    monkeypatch.setattr(example, "EXAMPLE_PATH", tmp_path)
    monkeypatch.setattr(example, "VISUAL_PATH", tmp_path / "visuals")
    with pytest.raises(RuntimeError, match="stop after configuration"):
        example.run_example()
    assert captured["numbproc"] == example.NUMBER_CHAINS == 4
    assert captured["numbswep"] == 60000 and captured["numbburn"] == 40000
    assert captured["numbframanim"] == 24
    assert captured["run_name"] != script.parent.name
