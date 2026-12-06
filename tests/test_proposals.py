import numpy as np
import pytest


@pytest.mark.parametrize('quantile', [-1., 0., 0.2, 0.5, 1., 1.1, np.nan])
@pytest.mark.parametrize('maximum_index', [0, 2, np.int64(3)])
@pytest.mark.parametrize('as_int', [False, True])
def test_bounded_cdf_index_preserves_search_and_result_type(quantile, maximum_index, as_int):
    from pcat.proposals import bounded_cdf_index

    cumulative = np.array([0.2, 0.2, 1.0])
    original = cumulative.copy()
    index = np.searchsorted(cumulative, quantile)
    expected = min(int(index) if as_int else index, maximum_index)
    actual = bounded_cdf_index(cumulative, quantile, maximum_index, as_int=as_int)
    assert actual == expected and type(actual) is type(expected)
    np.testing.assert_array_equal(cumulative, original)
from types import SimpleNamespace

from pcat.main import retr_indxelemfree, retr_unitrefl


@pytest.mark.parametrize('action,expected', [('death', 2), ('birth', 1), ('ordinary', 0)])
def test_fixed_count_honors_explicit_birth_and_death(monkeypatch, action, expected):
    from pcat import main

    class ProposalSelected(Exception):
        pass

    class ProposalState:
        def __setattr__(self, name, value):
            if name == 'indxproptype':
                raise ProposalSelected(value)
            object.__setattr__(self, name, value)

    class Modification:
        def __init__(self):
            self.this = ProposalState()

        @property
        def stdp(self):
            raise ProposalSelected(0)

    model = SimpleNamespace(numbpopl=1, indxpopl=np.array([0]), boollens=False,
                            indxpara=SimpleNamespace(numbelem=np.array([0])),
                            minmpara=SimpleNamespace(numbelem=np.array([4])),
                            maxmpara=SimpleNamespace(numbelem=np.array([4])))
    current = SimpleNamespace(indxelemfull=[[0, 1, 2, 3]],
                              paragenrscalfull=np.array([4.]), paragenrunitfull=np.array([4.]))
    following = SimpleNamespace()
    state = SimpleNamespace(fitt=model, typeverb=0, booldiag=True, probtran=1., probspmr=0.)
    monkeypatch.setattr(main, 'retr_gdatobjt', lambda *args: SimpleNamespace(this=current, next=following))
    monkeypatch.setattr(main, 'retr_indxparagenrelemfull', lambda *args: [{}])
    monkeypatch.setattr(np.random, 'rand', lambda: 0.)
    with pytest.raises(ProposalSelected) as selected:
        main.prop_stat(state, Modification(), 'fitt', thisindxpopl=0,
                       deth=action == 'death', brth=action == 'birth')
    assert selected.value.args == (expected,)


def test_retr_unitrefl_handles_both_boundaries_and_large_overshoots():
    values = np.array([-3.2, -1.2, -0.2, 0.2, 1.2, 2.2, 3.2])
    expected = np.array([0.8, 0.8, 0.2, 0.2, 0.8, 0.2, 0.8])

    np.testing.assert_allclose(retr_unitrefl(values), expected)


def test_retr_unitrefl_preserves_uniform_distribution():
    random = np.random.default_rng(42)
    values = random.uniform(size=200_000) + random.normal(scale=0.2, size=200_000)
    reflected = retr_unitrefl(values)

    assert abs(np.mean(reflected) - 0.5) < 0.003
    assert abs(np.mean(reflected < 0.1) - 0.1) < 0.003
    assert abs(np.mean(reflected > 0.9) - 0.1) < 0.003


def test_retr_indxelemfree_uses_allocated_capacity():
    assert retr_indxelemfree([], 3) == 0
    assert retr_indxelemfree([0, 1], 3) == 2
    assert retr_indxelemfree([0, 2], 3) == 1
    assert retr_indxelemfree([0, 1, 2], 3) is None


def test_prior_components_accumulate_without_overwriting():
    lpri = np.zeros(4)
    lpri[0] = -1.
    lpri[3] += -np.log(2.)
    lpri[3] += -np.log(4.)

    np.testing.assert_allclose(np.sum(lpri), -3.0794415416798357)
