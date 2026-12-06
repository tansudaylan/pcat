import numpy as np
import pytest

from examples.mejiro_time_delay_cosmography.mejiro_time_delay_cosmography import (
    REFERENCE_H0,
    TRUE_H0,
    make_synthetic_lensed_supernova,
    run_example,
    scale_time_delays,
)


def test_synthetic_mejiro_supernova_has_four_consistent_image_delays():
    pytest.importorskip("mejiro")
    lens = make_synthetic_lensed_supernova()
    delays = np.asarray(lens.get_time_delays(), dtype=float)

    assert len(delays) == 4
    assert delays[0] == pytest.approx(0.0)
    assert np.isfinite(delays).all()
    assert np.all(np.diff(np.sort(delays)) > 0.0)
    assert lens.z_lens == pytest.approx(0.5)
    assert lens.z_source == pytest.approx(1.5)


def test_fixed_lens_delay_scaling_is_inverse_in_h0():
    reference = np.array([0.0, 1.0, 2.0])
    np.testing.assert_allclose(
        scale_time_delays(reference, 2.0 * REFERENCE_H0),
        reference / 2.0,
    )


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('all_invalid', [False, True])
def test_time_delay_likelihood_reuses_finite_positive_mask(dtype, all_invalid, monkeypatch):
    from unittest.mock import Mock
    from examples.mejiro_time_delay_cosmography import mejiro_time_delay_cosmography as example
    from tdpy.statistics import finite_positive_mask

    errors = np.array([np.inf, np.nan, 0., -1., .2, .5], dtype=dtype)  # [day]
    if all_invalid:
        errors[4:] = 0.
    state = {'reference_delays_days': np.arange(6, dtype=dtype),
             'observed_delays_days': np.arange(6, dtype=dtype) + dtype(.1),
             'uncertainties_days': errors, 'reference_h0': example.REFERENCE_H0}
    originals = {name: value.copy() for name, value in state.items() if isinstance(value, np.ndarray)}
    predicted = example.scale_time_delays(state['reference_delays_days'], example.TRUE_H0, state['reference_h0'])
    valid = np.isfinite(errors) & (errors > 0.)
    residual = (state['observed_delays_days'][valid] - predicted[valid]) / errors[valid]
    expected = float(-0.5 * residual @ residual)
    assert example.finite_positive_mask is finite_positive_mask
    shared = Mock(wraps=finite_positive_mask)
    monkeypatch.setattr(example, 'finite_positive_mask', shared)
    actual = example.time_delay_log_likelihood([example.TRUE_H0], state)
    assert actual == expected and type(actual) is type(expected)
    shared.assert_called_once_with(errors)
    for name, original in originals.items():
        np.testing.assert_array_equal(state[name], original)


def test_time_delay_likelihood_rejects_invalid_h0_before_mask(monkeypatch):
    from unittest.mock import Mock
    from examples.mejiro_time_delay_cosmography import mejiro_time_delay_cosmography as example

    shared = Mock()
    monkeypatch.setattr(example, 'finite_positive_mask', shared)
    for value in (0., -1., np.nan, np.inf):
        assert example.time_delay_log_likelihood([value], {}) == -np.inf
    shared.assert_not_called()


def test_pcat_infers_synthetic_h0_and_writes_figure(tmp_path, monkeypatch):
    from unittest.mock import Mock
    from examples.mejiro_time_delay_cosmography import mejiro_time_delay_cosmography as example
    from tdpy.statistics import exp_relative_to_max

    pytest.importorskip("mejiro")
    assert example.exp_relative_to_max is exp_relative_to_max
    shared = Mock(wraps=exp_relative_to_max)
    monkeypatch.setattr(example, 'exp_relative_to_max', shared)
    result = run_example(
        tmp_path, sample_count=800, burn_count=400, chain_count=2, seed=2026,
    )

    assert result["chains"].shape[0] == 2
    assert result["chains"].shape[2] == 1
    assert np.isfinite(result["chains"]).all()
    assert abs(result["posterior_quantiles_km_s_mpc"][1] - TRUE_H0) < 5.0
    assert result["figure_path"].is_file()
    assert result["summary_path"].is_file()
    shared.assert_called_once()
    log_likelihood = shared.call_args.args[0]
    np.testing.assert_array_equal(exp_relative_to_max(log_likelihood),
                                  np.exp(log_likelihood - np.max(log_likelihood)))