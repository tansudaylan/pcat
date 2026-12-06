import pickle
from types import SimpleNamespace

import h5py
import numpy as np
import pytest
from scipy.integrate import trapezoid

from pcat import ProposalContext
from pcat.main import _retr_logproposal_penalty, _retr_proposal_context
from pcat.neural_proposals import NeuralElementProposal


def _state_condition_for_test(gdat, context):
    return np.array([gdat.neural_proposal_features[0], context.element_counts[0]])


def _fit_proposal():
    pytest.importorskip("torch")
    random = np.random.default_rng(12)
    conditions = random.normal(size=(256, 2))
    component = random.integers(0, 2, size=conditions.shape[0])
    means = np.where(component[:, None] == 0, [0.25, 0.75], [0.75, 0.25])
    elements = np.clip(means + random.normal(scale=0.04, size=means.shape), 0., 1.)
    return NeuralElementProposal.fit(
        conditions,
        elements,
        number_components=4,
        hidden_sizes=(16,),
        epochs=20,
        batch_size=64,
        uniform_fraction=0.05,
        seed=3,
    )


def test_neural_proposal_import_does_not_require_torch():
    import pcat.neural_proposals as neural_proposals

    assert NeuralElementProposal.__name__ == "NeuralElementProposal"
    assert 'numpy_silu_network' in neural_proposals.__all__


@pytest.mark.parametrize(('arguments', 'expected_id', 'smoke'), [
    ([], 'point_sources_20261101_013000', False),
    (['--run-id', 'explicit'], 'explicit', False),
    (['--smoke'], 'point_sources_20261101_013000', True),
])
def test_point_source_cli_reuses_chicago_timestamp(arguments, expected_id, smoke, monkeypatch):
    from datetime import datetime
    from unittest.mock import Mock
    from zoneinfo import ZoneInfo
    import sys
    import tdpy.paths as paths
    from examples.neural_proposal_efficiency import point_source_detection as example

    clock = Mock(wraps=datetime)
    clock.now.return_value = datetime(2026, 11, 1, 1, 30, 0, tzinfo=ZoneInfo('America/Chicago'), fold=1)
    monkeypatch.setattr(paths, 'datetime', clock)
    assert example.local_second_timestamp is paths.local_second_timestamp
    timestamp = Mock(wraps=paths.local_second_timestamp)
    monkeypatch.setattr(example, 'local_second_timestamp', timestamp)
    run = Mock()
    monkeypatch.setattr(example, 'run', run)
    monkeypatch.setattr(sys, 'argv', ['point_source_detection.py', *arguments])
    example.main()
    selected = run.call_args.args[0]
    assert selected.run_id == expected_id
    assert selected.smoke is smoke
    assert (selected.training_samples, selected.epochs, selected.steps) == ((48, 2, 80) if smoke else (3000, 40, 20000))
    timestamp.assert_called_once_with(zone=ZoneInfo('America/Chicago'))
    clock.now.assert_called_once_with(ZoneInfo('America/Chicago'))
    run.assert_called_once()


@pytest.mark.parametrize('axis', [None, 0, 1, -1])
@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_log_weight_normalization_preserves_axis_and_arithmetic(axis, dtype):
    from scipy.special import logsumexp
    from pcat.proposals import normalize_log_weights
    from tdpy.statistics import normalize_log_weights as shared_normalize_log_weights

    assert normalize_log_weights is shared_normalize_log_weights
    values = np.array([[0., -1000., 4.], [2., 3., -2.]], dtype=dtype)
    original = values.copy()
    expected = values - logsumexp(values, axis=axis, keepdims=axis is not None)
    actual = normalize_log_weights(values, axis=axis)
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(values, original)
    assert actual.dtype == values.dtype


@pytest.mark.parametrize('values', [
    np.array([0., 1., -2.]), np.array([-1000., 1000.]), np.array([], dtype=float),
    np.array([[0., -1.], [2., 3.]], dtype=np.float32), np.array([0., np.nan]),
    np.array([-np.inf, -np.inf]), np.array([np.inf, 0.]),
])
def test_normalized_log_weights_preserves_original_arithmetic(values):
    from scipy.special import logsumexp
    from pcat.neural_proposals import normalized_log_weights

    original = values.copy()
    with np.errstate(invalid='ignore'):
        expected = np.exp(values - logsumexp(values))
        actual = normalized_log_weights(values)
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(values, original)
    assert actual.dtype == expected.dtype


@pytest.mark.parametrize('layer_count', [1, 2, 3])
def test_numpy_silu_network_preserves_affine_and_activation_order(layer_count):
    from scipy.special import expit
    from pcat.neural_proposals import numpy_silu_network

    random = np.random.default_rng(42)
    features = np.array([0.3, -0.5])
    mean = np.array([0.1, 0.2])
    scale = np.array([0.5, 2.0])
    sizes = [2] + [3] * (layer_count - 1) + [2]
    layers = [(random.normal(size=(output_size, input_size)), random.normal(size=output_size))
              for input_size, output_size in zip(sizes[:-1], sizes[1:])]
    expected = (features - mean) / scale
    for index, (weight, bias) in enumerate(layers):
        expected = weight @ expected + bias
        if index < len(layers) - 1:
            expected = expected * expit(expected)
    original = features.copy()

    actual = numpy_silu_network(features, mean, scale, layers)

    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(features, original)


@pytest.mark.parametrize('dimension', [1, 3])
def test_neural_truncated_draw_preserves_seeded_vector_and_random_stream(dimension):
    torch = pytest.importorskip('torch')
    from scipy.special import expit, logsumexp
    from scipy.stats import truncnorm

    with torch.random.fork_rng():
        torch.manual_seed(7)
        network = torch.nn.Linear(2, 2 * (1 + 2 * dimension))
    proposal = NeuralElementProposal(network, np.zeros(2), np.ones(2), dimension, 2, (), 0.0, 0.01)
    condition = np.array([0.2, -0.1])
    with torch.no_grad():
        output = proposal.network(proposal._condition_tensor(condition))[0].numpy()
    weights = np.exp(output[:2] - logsumexp(output[:2]))
    means = expit(output[2:2 + 2 * dimension]).reshape(2, dimension)
    scales = (0.01 + 0.49 * expit(output[2 + 2 * dimension:])).reshape(2, dimension)
    state = np.random.get_state()
    try:
        np.random.seed(123)
        np.random.random()
        component = np.random.choice(2, p=weights)
        expected = truncnorm.rvs(-means[component] / scales[component],
                                 (1.0 - means[component]) / scales[component],
                                 loc=means[component], scale=scales[component])
        expected_next = np.random.random()
        np.random.seed(123)
        actual = proposal.sample(condition)
        np.testing.assert_array_equal(actual, expected)
        assert actual.shape == np.shape(expected)
        assert np.random.random() == expected_next
    finally:
        np.random.set_state(state)


def test_neural_proposal_callbacks_are_worker_serializable():
    cloudpickle = pytest.importorskip("cloudpickle")
    proposal = _fit_proposal()
    callbacks = cloudpickle.loads(cloudpickle.dumps(proposal.callbacks()))
    state = SimpleNamespace(neural_proposal_features=np.array([0.2, -0.1]))
    unit = callbacks["retr_drawpropelem"](state)

    assert np.isfinite(callbacks["retr_lpdfpropelem"](state, unit))


def test_proposal_context_copies_and_freezes_catalog_coordinates():
    source = np.array([[0.2, 0.4]])
    context = ProposalContext(0, (source, np.empty((0, 3))))
    source[0, 0] = 0.9

    np.testing.assert_array_equal(context.unit_elements, [[0.2, 0.4]])
    assert context.element_counts == (1, 0)
    with pytest.raises(ValueError):
        context.unit_elements[0, 0] = 0.5


def test_death_reverse_context_excludes_removed_element():
    model = SimpleNamespace(
        numbpopl=1,
        numbparagenrbase=0,
        numbparagenrelemcuml=[0],
        numbparagenrelemsing=[2],
        indxparagenrelemsing=[np.array([0, 1])],
    )
    unit_parameters = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6])

    context = _retr_proposal_context(
        model, unit_parameters, [[0, 1, 2]], 0, removed_element=1
    )

    np.testing.assert_array_equal(context.unit_elements, [[0.1, 0.2], [0.5, 0.6]])


@pytest.mark.parametrize(
    ("log_density_forward", "log_density_reverse", "expected"),
    [(-1.7, 0., -1.7), (0., -1.7, 1.7), (-2., -3., 1.)],
)
def test_proposal_penalty_is_forward_minus_reverse(
    log_density_forward, log_density_reverse, expected
):
    assert _retr_logproposal_penalty(
        log_density_forward, log_density_reverse
    ) == pytest.approx(expected)


def test_neural_state_callbacks_use_proposal_context():
    proposal = _fit_proposal()
    callbacks = proposal.state_callbacks(_state_condition_for_test)
    state = SimpleNamespace(neural_proposal_features=np.array([0.2]))
    context = ProposalContext(0, (np.array([[0.1, 0.3]]),))
    unit = callbacks["retr_drawpropelem_state"](state, context)
    callbacks = pickle.loads(pickle.dumps(callbacks))

    assert unit.shape == (2,)
    assert np.all((unit >= 0.) & (unit <= 1.))
    assert np.isfinite(callbacks["retr_lpdfpropelem_state"](state, unit, context))


def test_neural_density_is_normalized_and_callback_density_matches_draw(tmp_path):
    proposal = _fit_proposal()
    coordinate = np.linspace(0., 1., 241)
    grid_first, grid_second = np.meshgrid(coordinate, coordinate, indexing="ij")
    grid = np.column_stack((grid_first.ravel(), grid_second.ravel()))
    log_density = proposal.log_prob_batch(np.array([0.1, -0.2]), grid)
    density = np.exp(log_density).reshape(grid_first.shape)
    integral = trapezoid(trapezoid(density, coordinate, axis=1), coordinate)
    assert integral == pytest.approx(1., abs=0.025)

    state = SimpleNamespace(neural_proposal_features=np.array([0.1, -0.2]))
    callbacks = proposal.callbacks()
    unit = callbacks["retr_drawpropelem"](state)
    assert unit.shape == (2,)
    assert np.all((unit >= 0.) & (unit <= 1.))
    assert callbacks["retr_lpdfpropelem"](state, unit) == pytest.approx(
        proposal.log_prob(state.neural_proposal_features, unit)
    )
    assert proposal.log_prob(state.neural_proposal_features, [1.1, 0.5]) == -np.inf

    path = tmp_path / "proposal.pt"
    proposal.save(path)
    restored = NeuralElementProposal.load(path)
    assert restored.log_prob(state.neural_proposal_features, unit) == pytest.approx(
        proposal.log_prob(state.neural_proposal_features, unit)
    )


@pytest.mark.parametrize('shared_condition', [False, True])
@pytest.mark.parametrize('invalid_rows', [False, True])
def test_neural_batch_scores_shared_conditions_once_and_preserves_densities(shared_condition, invalid_rows):
    from unittest.mock import patch

    proposal = _fit_proposal()
    elements = np.random.default_rng(47).uniform(size=(12, 2))
    if invalid_rows:
        elements[2, 0] = 1.1
        elements[7, 1] = np.nan
    condition = np.array([0.1, -0.2])
    conditions = np.tile(condition, (len(elements), 1))
    if not shared_condition:
        conditions[:, 0] += np.linspace(-0.2, 0.2, len(elements))
    supplied = condition if shared_condition else conditions
    original_elements = elements.copy()
    original_conditions = supplied.copy()
    expected = np.array([
        proposal.log_prob(row_condition, element)
        for row_condition, element in zip(conditions, elements)
    ])

    with patch.object(proposal.network, 'forward', wraps=proposal.network.forward) as forward:
        actual = proposal.log_prob_batch(supplied, elements)

    valid_count = int(np.isfinite(expected).sum())
    forward.assert_called_once()
    assert forward.call_args.args[0].shape[0] == (1 if shared_condition else valid_count)
    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6)
    np.testing.assert_array_equal(elements, original_elements)
    np.testing.assert_array_equal(supplied, original_conditions)


@pytest.mark.parametrize('verbosity', [None, '0', '1'])
def test_neural_checkpoint_narration_obeys_verbosity_without_changing_density(tmp_path, monkeypatch, capsys, verbosity):
    proposal = _fit_proposal()
    condition = np.array([0.1, -0.2])
    elements = np.array([[0.2, 0.7], [0.8, 0.3]])
    expected = proposal.log_prob_batch(condition, elements)
    if verbosity is None:
        monkeypatch.delenv('TDPY_VERBOSITY', raising=False)
    else:
        monkeypatch.setenv('TDPY_VERBOSITY', verbosity)
    path = tmp_path / 'proposal.pt'
    capsys.readouterr()

    proposal.save(path)
    restored = NeuralElementProposal.load(path)

    output = capsys.readouterr().out
    if verbosity == '1':
        assert output == f'Writing to {path}...\nReading from {path}...\n'
    else:
        assert output == ''
    np.testing.assert_array_equal(restored.log_prob_batch(condition, elements), expected)


def test_neural_proposal_callbacks_drive_pcat_catalog_moves(tmp_path, synthetic_spectrum, synthetic_line_model):
    pytest.importorskip("torch")
    from pcat import sampling

    random = np.random.default_rng(6)
    proposal = NeuralElementProposal.fit(
        random.normal(size=(64, 1)),
        random.uniform(size=(64, 4)),
        number_components=2,
        hidden_sizes=(8,),
        epochs=4,
        batch_size=32,
        seed=4,
    )
    edges, _ = synthetic_spectrum("neural_catalog")

    result = sampling.sample(
        **synthetic_line_model(edges),
        fittmaxmnumbelempop0=3,
        inittype="rand",
        typeseed=2,
        numbproc=1,
        probtran=1.,
        probspmr=0.,
        probjump=0.,
        neural_proposal_features=np.array([0.25]),
        numbswep=400,
        numbburn=100,
        numbsamp=300,
        boolcheckconv=False,
        boolmakeplot=False,
        boolmakeplotinit=False,
        booldiag=False,
        typeverb=0,
        pathbase=str(tmp_path / "neural_catalog"),
        strgcnfg="neural_catalog",
        **proposal.callbacks(),
    )

    path_output = tmp_path / "neural_catalog" / "data" / "outp" / "neural_catalog"
    with h5py.File(path_output / "gdatmodi0000post.h5", "r") as output:
        proposal_types = np.asarray(output["listpostindxproptype"][()]).reshape(-1)
        assert np.any(proposal_types == 1)
        assert np.any(proposal_types == 2)
        assert np.isfinite(output["listpostaccplprb"][()]).any()


def test_point_source_validation_catalogs_are_reproducible():
    from examples.neural_proposal_efficiency.point_source_detection import validation_catalogs

    original = validation_catalogs(1, 73)
    assert [count for count, _ in original] == [0, 1, 2]
    np.testing.assert_array_equal(original[1][1], [[0.25, 180.0]])
    np.testing.assert_array_equal(original[2][1], [[0.25, 180.0], [0.75, 120.0]])

    repeated = validation_catalogs(3, 73)
    repeated_again = validation_catalogs(3, 73)
    assert [count for count, _ in repeated] == [0, 0, 0, 1, 1, 1, 2, 2, 2]
    for (count, catalog), (_, repeated_catalog) in zip(repeated, repeated_again):
        assert catalog.shape == (count, 2)
        np.testing.assert_array_equal(catalog, repeated_catalog)
        assert np.all((catalog[:, 0] >= 0.0) & (catalog[:, 0] < 1.0))
        assert np.all((catalog[:, 1] >= 0.0) & (catalog[:, 1] < 500.0))


def test_point_source_validation_summary_uses_paired_tv_differences():
    from examples.neural_proposal_efficiency.point_source_detection import summarize_validation_cases

    cases = [
        {"injected_source_count": 0, "runs": [
            {"method": "prior", "total_variation_from_reference": 0.4},
            {"method": "neural", "total_variation_from_reference": 0.1},
        ]},
        {"injected_source_count": 0, "runs": [
            {"method": "prior", "total_variation_from_reference": 0.2},
            {"method": "neural", "total_variation_from_reference": 0.3},
        ]},
    ]

    summary = summarize_validation_cases(cases, seed=9)
    result = summary["by_injected_source_count"]["0"]
    assert summary["validation_images"] == 2
    assert result["prior_median_total_variation"] == pytest.approx(0.3)
    assert result["neural_median_total_variation"] == pytest.approx(0.2)
    assert result["neural_minus_prior_median_total_variation"] == pytest.approx(-0.1)
    assert result["neural_lower_error_images"] == 1


def test_point_source_validation_plot_saves_repeated_images(tmp_path):
    from examples.neural_proposal_efficiency.point_source_detection import plot_efficiency, plot_results

    cases, arrays = [], {}
    for count in range(3):
        for repeat in range(2):
            arrays[f"case{len(cases)}_observed"] = np.full((9, 9), 100.0 + count)
            cases.append({"injected_source_count": count, "runs": [
                {"method": "prior", "total_variation_from_reference": 0.1 + 0.01 * repeat},
                {"method": "neural", "total_variation_from_reference": 0.08 + 0.01 * repeat},
            ]})
    output = tmp_path / "validation.png"
    saved_output = tmp_path / "pcat_validation.png"

    plot_results({"cases": cases}, arrays, output)

    assert saved_output.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    for case in cases:
        case["runs"].append({"method": "catalog", "total_variation_from_reference": 0.02})
        case["runs"].append({"method": "catalog_prior", "total_variation_from_reference": 0.09})
        for index, run in enumerate(case["runs"]):
            run["combined_count_probability"] = [0.4, 0.4, 0.2]
            run["log_posterior_ess_per_second"] = 10.0 + index
    efficiency_output = tmp_path / "efficiency.png"
    saved_efficiency_output = tmp_path / "pcat_efficiency.png"
    plot_efficiency({"cases": cases}, efficiency_output)
    assert saved_efficiency_output.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")

def test_state_conditioned_neural_callbacks_drive_pcat_birth_death(tmp_path, synthetic_spectrum, synthetic_line_model):
    pytest.importorskip("torch")
    from pcat import sampling

    random = np.random.default_rng(16)
    proposal = NeuralElementProposal.fit(
        random.normal(size=(64, 2)),
        random.uniform(size=(64, 4)),
        number_components=2,
        hidden_sizes=(8,),
        epochs=4,
        batch_size=32,
        seed=5,
    )
    state_callbacks = proposal.state_callbacks(_state_condition_for_test)

    edges, _ = synthetic_spectrum("state_neural_catalog")

    sampling.sample(
        **synthetic_line_model(edges),
        fittmaxmnumbelempop0=3,
        inittype="rand",
        typeseed=8,
        numbproc=1,
        probtran=1.,
        probspmr=0.,
        probjump=0.,
        neural_proposal_features=np.array([0.25]),
        numbswep=400,
        numbburn=100,
        numbsamp=300,
        boolcheckconv=False,
        boolmakeplot=False,
        boolmakeplotinit=False,
        booldiag=False,
        typeverb=0,
        pathbase=str(tmp_path / "state_neural_catalog"),
        strgcnfg="state_neural_catalog",
        **state_callbacks,
    )

    path_output = tmp_path / "state_neural_catalog" / "data" / "outp" / "state_neural_catalog"
    with h5py.File(path_output / "gdatmodi0000post.h5", "r") as output:
        proposal_types = np.asarray(output["listpostindxproptype"][()]).reshape(-1)
        assert np.any(proposal_types == 1)
        assert np.any(proposal_types == 2)
        assert np.isfinite(output["listpostaccplprb"][()]).any()
