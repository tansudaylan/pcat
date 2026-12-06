import importlib
import io
import os
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from pcat.main import (
    _resolve_population_elements,
    _should_plot_spatial_count_histograms,
    plot_genemaps,
    plot_scatcntp,
    retr_condcatl,
    retr_fromgdat,
    show_paragenrscalfull,
)


pcat_main = importlib.import_module("pcat.main")


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('kind', ['array', 'empty', 'masked'])
@pytest.mark.parametrize('parameter_count', [0, 3])
def test_hessian_proposal_scale_reuses_inverse_variance(dtype, kind, parameter_count):
    import ast
    from unittest.mock import Mock
    from tdpy.statistics import uncertainty_from_inverse_variance
    from tdpy.verbosity import print

    source = Path(pcat_main.__file__)
    print(f'Reading from {source}...')
    tree = ast.parse(source.read_text(), filename=str(source))
    assignment = next(node for node in ast.walk(tree) if isinstance(node, ast.Assign)
                      and len(node.targets) == 1 and isinstance(node.targets[0], ast.Attribute)
                      and node.targets[0].attr == 'stdpmatr' and isinstance(node.value, ast.BinOp))
    hessian = np.array([[1., 4.], [0., -1.]], dtype=dtype)
    if kind == 'empty':
        hessian = hessian[:0]
    elif kind == 'masked':
        hessian = np.ma.array(hessian, mask=[[False, True], [False, False]])
    original = hessian.copy()
    assert pcat_main.uncertainty_from_inverse_variance is uncertainty_from_inverse_variance
    shared = Mock(wraps=uncertainty_from_inverse_variance)
    state = SimpleNamespace(hess=hessian)
    namespace = {'np': np, 'gdatmodi': state, 'numbdoffefff': parameter_count,
                 'uncertainty_from_inverse_variance': shared}
    with np.errstate(divide='ignore', invalid='ignore'):
        expected = np.sqrt(1. / hessian) / np.sqrt(parameter_count)
        exec(compile(ast.Module(body=[assignment], type_ignores=[]), str(source), 'exec'), namespace)
    np.testing.assert_equal(state.stdpmatr, expected)
    assert type(state.stdpmatr) is type(expected) and state.stdpmatr.dtype == expected.dtype
    np.testing.assert_array_equal(np.ma.getmaskarray(state.stdpmatr), np.ma.getmaskarray(expected))
    np.testing.assert_equal(hessian, original)
    assert shared.call_count == 1 and shared.call_args.args[0] is hessian


def test_native_hessian_proposal_scales_match_original(monkeypatch):
    from unittest.mock import Mock
    from tdpy.statistics import uncertainty_from_inverse_variance

    model = SimpleNamespace(numbpopl=0, numbparagenrbase=2)
    data = SimpleNamespace(fitt=model, numbstdp=2, indxstdpprop=[0, 1],
                           indxstdp=np.arange(2), booldiag=False)

    def make_state():
        values = np.array([0.5, 0.4])
        current = SimpleNamespace(paragenrunitfull=values, lliktotl=-np.sum((values - 0.3)**2))
        return SimpleNamespace(this=current, next=SimpleNamespace(),
                               indxparastdp=[np.array([0]), np.array([1])])

    def evaluate(state, proposal, name, model_name):
        proposal.next.lliktotl = -np.sum((proposal.next.paragenrunitfull - 0.3)**2)

    monkeypatch.setattr(pcat_main, 'icdf_paragenrscalfull', lambda state, model_name, values, indices: values)
    monkeypatch.setattr(pcat_main, 'proc_samp', evaluate)
    monkeypatch.setattr(pcat_main, 'uncertainty_from_inverse_variance', lambda values: np.sqrt(1. / values))
    expected = make_state()
    pcat_main.opti_hess(data, expected)
    shared = Mock(wraps=uncertainty_from_inverse_variance)
    monkeypatch.setattr(pcat_main, 'uncertainty_from_inverse_variance', shared)
    actual = make_state()
    pcat_main.opti_hess(data, actual)
    np.testing.assert_array_equal(actual.hess, expected.hess)
    np.testing.assert_array_equal(actual.stdpmatr, expected.stdpmatr)
    np.testing.assert_array_equal(actual.stdp, expected.stdp)
    assert shared.call_count == 1 and shared.call_args.args[0] is actual.hess


@pytest.mark.parametrize('dtype', [np.int16, np.float32, np.float64])
@pytest.mark.parametrize('empty', [False, True])
def test_subhalo_mass_cross_check_reuses_ordered_product(dtype, empty):
    import ast
    from unittest.mock import Mock
    from tdpy.statistics import sum_of_products
    from tdpy.verbosity import print

    source = Path(pcat_main.__file__)
    print(f'Reading from {source}...')
    tree = ast.parse(source.read_text(), filename=str(source))
    assignment = next(node for node in ast.walk(tree) if isinstance(node, ast.Assign)
                      and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
                      and node.targets[0].id == 'masssubh')
    factor = np.array([1., 2., 4.], dtype=dtype)
    deflections = np.array([2., 3., 5.], dtype=dtype)
    if empty:
        factor, deflections = factor[:0], deflections[:0]
    originals = factor.copy(), deflections.copy()
    expected = np.array([np.sum(factor * deflections)])
    assert pcat_main.sum_of_products is sum_of_products
    shared = Mock(wraps=sum_of_products)
    namespace = {'np': np, 'sum_of_products': shared, 'factmcutfromdefs': factor, 'defs': deflections}
    exec(compile(ast.Module(body=[assignment], type_ignores=[]), str(source), 'exec'), namespace)
    np.testing.assert_array_equal(namespace['masssubh'], expected)
    assert namespace['masssubh'].dtype == expected.dtype
    np.testing.assert_array_equal(factor, originals[0])
    np.testing.assert_array_equal(deflections, originals[1])
    assert shared.call_count == 1
    assert shared.call_args.args[0] is factor and shared.call_args.args[1] is deflections


@pytest.mark.parametrize('saved_name', [None, 'previous'])
@pytest.mark.parametrize('verbosity', [0, 1])
def test_recovery_initialization_requires_saved_state(tmp_path, monkeypatch, saved_name, verbosity):
    model = SimpleNamespace(numbparagenr=1, numbpopl=0, this=SimpleNamespace(),
                            minmpara=SimpleNamespace(), maxmpara=SimpleNamespace(),
                            namepara=SimpleNamespace(genrbase=['flux']))
    state = SimpleNamespace(typeverb=verbosity, fitt=model, inittype='reco', booldiag=False,
                            namerecostat=saved_name, strgcnfg='current',
                            pathoutp=str(tmp_path) + os.sep, initpsfp=None, initpsfprefr=False)
    inverse_calls = []
    monkeypatch.setattr(pcat_main, 'icdf_paragenrscalfull',
                        lambda *args: inverse_calls.append(1) or np.array([.5]))
    expected = tmp_path / f'stat_{saved_name or "current"}.h5'

    with pytest.raises(FileNotFoundError, match='state') as error:
        pcat_main.init_stat(state)

    assert str(expected) in str(error.value)
    assert inverse_calls == []
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize('verbosity', [0, 1])
def test_recovery_initialization_reads_existing_state(tmp_path, monkeypatch, verbosity):
    import h5py

    model = SimpleNamespace(numbparagenr=1, numbpopl=0, numbparaelem=0,
                            this=SimpleNamespace(indxelemfull=[]),
                            minmpara=SimpleNamespace(), maxmpara=SimpleNamespace(),
                            namepara=SimpleNamespace(genrbase=['flux'], genr=SimpleNamespace(base='flux')))
    state = SimpleNamespace(typeverb=verbosity, fitt=model, inittype='reco', booldiag=False,
                            namerecostat='previous', strgcnfg='current',
                            pathoutp=str(tmp_path) + os.sep, initpsfp=None, initpsfprefr=False)
    saved = tmp_path / 'stat_previous.h5'
    with h5py.File(saved, 'w') as stream:
        stream['flux'] = .75
        stream['lliktotl'] = -2.
    original = saved.read_bytes()
    monkeypatch.setattr(pcat_main, 'cdfn_paragenrscalbase', lambda *args: .25)
    monkeypatch.setattr(pcat_main, 'retr_indxparagenrelemfull', lambda *args: None)
    monkeypatch.setattr(pcat_main, 'icdf_paragenrscalfull', lambda *args: np.array([.75]))

    pcat_main.init_stat(state)

    np.testing.assert_array_equal(model.this.paragenrunitfull, [.25])
    np.testing.assert_array_equal(model.this.paragenrscalfull, [.75])
    assert saved.read_bytes() == original


@pytest.mark.parametrize('verbosity', [0, 1])
@pytest.mark.parametrize('problem', [None, 'missing_count', 'missing_component', 'fractional_count', 'conversion_failure'])
def test_recovery_initialization_restores_nonempty_catalog(tmp_path, monkeypatch, verbosity, problem):
    import h5py

    model = SimpleNamespace(
        numbparagenr=3, numbpopl=1, numbparaelem=1, indxpopl=np.array([0]),
        typemodltran='unif', this=SimpleNamespace(),
        minmpara=SimpleNamespace(numbelem=np.array([0]), xpos=0.),
        maxmpara=SimpleNamespace(numbelem=np.array([2]), xpos=1.),
        indxpara=SimpleNamespace(numbelem=np.array([0]), genrfull=np.arange(3)),
        scalpara=SimpleNamespace(genrelem=[['self']]),
        namepara=SimpleNamespace(genrbase=['numbelempop0'], genr=SimpleNamespace(base='flux'),
                                 elem=['xpos'], genrelem=[['xpos']]),
    )
    state = SimpleNamespace(typeverb=verbosity, fitt=model, inittype='reco', booldiag=False,
                            namerecostat='previous', strgcnfg='current',
                            pathoutp=str(tmp_path) + os.sep, initpsfp=None, initpsfprefr=False)
    saved = tmp_path / 'stat_previous.h5'
    with h5py.File(saved, 'w') as stream:
        if problem != 'missing_count':
            stream['numbelempop0'] = 1.5 if problem == 'fractional_count' else 2
        stream['xpospop00000'] = .2
        if problem != 'missing_component':
            stream['xpospop00001'] = .8
        stream['lliktotl'] = -2.
    original = saved.read_bytes()
    monkeypatch.setattr(pcat_main, 'retr_indxparagenrelemfull',
                        lambda gdat, indices, kind: [{'xpos': np.arange(1, 1 + len(indices[0]))}])
    monkeypatch.setattr(pcat_main, 'icdf_paragenrscalfull',
                        lambda gdat, kind, values, indices: values.copy())
    monkeypatch.setattr(pcat_main, 'cdfn_paragenrscalbase', lambda *args: .5)
    monkeypatch.setattr(pcat_main.np.random, 'randint', lambda *args: 0)
    if problem == 'conversion_failure':
        def fail_conversion(*args):
            raise ValueError('invalid component conversion')
        monkeypatch.setattr(pcat_main.tdpy, 'cdfn_self', fail_conversion)

    if problem is None:
        pcat_main.init_stat(state)

        np.testing.assert_array_equal(model.this.paragenrunitfull, [2., .2, .8])
        np.testing.assert_array_equal(model.this.paragenrscalfull, [2., .2, .8])
        assert model.this.indxelemfull == [[0, 1]]
        assert model.this.numbelempop0 == 2
    else:
        with pytest.raises((KeyError, ValueError)):
            pcat_main.init_stat(state)
    assert saved.read_bytes() == original


def test_recovery_initialization_uses_native_catalog_transforms(tmp_path):
    import h5py

    model = SimpleNamespace(
        numbparagenr=4, numbparagenrbase=2, numbpopl=1, numbparaelem=1,
        numbparagenrelemcuml=np.array([0]), numbparagenrelemsing=np.array([1]),
        indxparagenrelemsing=[np.array([0])], indxpopl=np.array([0]),
        typemodltran='unif', this=SimpleNamespace(),
        minmpara=SimpleNamespace(numbelem=np.array([0]), genrbase=np.array([0., 10.]), xpos=10.),
        maxmpara=SimpleNamespace(numbelem=np.array([2]), genrbase=np.array([2., 20.]), xpos=20.),
        indxpara=SimpleNamespace(numbelem=np.array([0]), genrfull=np.arange(4),
                                 genrbasescal={'drct': np.array([0]), 'self': np.array([1])}),
        scalpara=SimpleNamespace(genrbase=['drct', 'self'], genrelem=[['self']]),
        namepara=SimpleNamespace(genrbase=['numbelempop0', 'flux'], elem=['xpos'], genrelem=[['xpos']]),
    )
    state = SimpleNamespace(typeverb=0, fitt=model, inittype='reco', booldiag=False,
                            namerecostat='previous', strgcnfg='current', listscaltype=['drct', 'self'],
                            pathoutp=str(tmp_path) + os.sep, initpsfp=None, initpsfprefr=False)
    saved = tmp_path / 'stat_previous.h5'
    with h5py.File(saved, 'w') as stream:
        stream['lliktotl'] = -2.
        stream['numbelempop0'] = 2
        stream['flux'] = 15.
        stream['xpospop00000'] = 12.
        stream['xpospop00001'] = 18.
    original = saved.read_bytes()

    pcat_main.init_stat(state)

    np.testing.assert_allclose(model.this.paragenrunitfull, [2., .5, .2, .8])
    np.testing.assert_allclose(model.this.paragenrscalfull, [2., 15., 12., 18.])
    np.testing.assert_array_equal(model.this.indxparagenrelemfull[0]['xpos'], [2, 3])
    np.testing.assert_array_equal(model.this.numbelem, [2])
    assert saved.read_bytes() == original


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('masked', [False, True])
def test_galactic_coordinates_share_ordered_quadrature(dtype, masked, monkeypatch):
    from unittest.mock import Mock
    from tdpy.quadrature import quadrature_components

    distance = np.array([200., 2000., 8500.], dtype=dtype)
    theta = np.array([.4, 1.1, 2.], dtype=dtype)
    phi = np.array([.2, .7, 1.5], dtype=dtype)
    if masked:
        distance = np.ma.array(distance, mask=[False, True, False])
    original_distance = distance.copy()
    original_theta = theta.copy()
    original_phi = phi.copy()
    xpos = distance * np.sin(theta) * np.cos(phi)
    ypos = distance * np.sin(theta) * np.sin(phi)
    zpos = distance * np.cos(theta)
    expected_distance = np.sqrt(zpos**2 + xpos**2 + (8.5e3 - ypos)**2)
    expected_longitude = np.arctan2(8.5e3 - ypos, xpos) - np.pi / 2
    expected_latitude = np.arcsin(zpos / expected_distance)
    assert pcat_main.quadrature_components is quadrature_components
    shared = Mock(wraps=quadrature_components)
    monkeypatch.setattr(pcat_main, 'quadrature_components', shared)

    actual = pcat_main.retr_glc3(distance, theta, phi)

    for result, expected in zip(actual, (expected_distance, expected_longitude, expected_latitude)):
        np.testing.assert_array_equal(result, expected)
        assert result.dtype == expected.dtype
        np.testing.assert_array_equal(np.ma.getmaskarray(result), np.ma.getmaskarray(expected))
    shared.assert_called_once()
    np.testing.assert_array_equal(distance, original_distance)
    np.testing.assert_array_equal(np.ma.getmaskarray(distance), np.ma.getmaskarray(original_distance))
    np.testing.assert_array_equal(theta, original_theta)
    np.testing.assert_array_equal(phi, original_phi)


@pytest.mark.parametrize(('label', 'unit', 'expected'), [
    ('Radius', '', 'Radius'), ('Flux', 'Jy', 'Flux [Jy]'), ('Epoch', None, 'Epoch'),
])
def test_setp_varb_uses_tdpy_label_formatter(label, unit, expected, monkeypatch):
    from unittest.mock import Mock
    import tdpy

    shared = Mock(wraps=tdpy.retr_labltotl)
    core = Mock()
    monkeypatch.setattr(tdpy, 'retr_labltotl', shared)
    monkeypatch.setattr(pcat_main, 'setp_namevarbsing', lambda *args: ['quantity'])
    monkeypatch.setattr(pcat_main, 'setp_varbcore', core)
    state = SimpleNamespace(typedata='data', fitt=SimpleNamespace(existing=True))
    pcat_main.setp_varb(state, 'quantity', labl=[label, unit])
    assert shared.call_count == 2
    shared.assert_any_call(label, unit)
    labels = [call.args[-2] for call in core.call_args_list if call.args[-1] == 'labltotlpara']
    assert labels == [expected, expected]


@pytest.mark.parametrize('reverse', [False, True])
def test_setp_varb_uses_shared_midpoints_for_parameter_bins(reverse, monkeypatch):
    from unittest.mock import Mock
    from tdpy.numerics import arithmetic_midpoint

    names = ('indxbinspara', 'numbbinspara', 'limtpara', 'blimpara', 'bctrpara', 'deltpara')
    fitting = SimpleNamespace(existing=True, **{name: SimpleNamespace() for name in names})
    state = SimpleNamespace(typedata='data', fitt=fitting, booldiag=False, typeverb=0,
                            **{name: SimpleNamespace() for name in names})
    monkeypatch.setattr(pcat_main, 'setp_namevarbsing', lambda *args: ['quantity'])
    assert pcat_main.arithmetic_midpoint is arithmetic_midpoint
    midpoint = Mock(wraps=arithmetic_midpoint)
    monkeypatch.setattr(pcat_main, 'arithmetic_midpoint', midpoint)
    pcat_main.setp_varb(state, 'quantity', minm=1., maxm=9., numbbins=4, scal='self', boolinvr=reverse)
    edges = np.linspace(1., 9., 5)
    if reverse:
        edges = edges[::-1]
    expected = (edges[1:] + edges[:-1]) / 2.
    for model in (state.fitt, state):
        np.testing.assert_array_equal(model.blimpara.quantity, edges)
        np.testing.assert_array_equal(model.bctrpara.quantity, expected)
        np.testing.assert_array_equal(model.deltpara.quantity, np.diff(edges))
    assert midpoint.call_count == 2
    for call in midpoint.call_args_list:
        np.testing.assert_array_equal(call.args[0], edges[1:])
        np.testing.assert_array_equal(call.args[1], edges[:-1])
        assert call.kwargs == {'divide': True}


def test_importing_pcat_does_not_inject_tdpy_functions():
    import subprocess
    import sys

    code = '''
import tdpy, tdpy.util
from tdpy.util import mexp
assert not hasattr(tdpy, 'retr_labltotlsing')
import pcat, pcat.test
assert not hasattr(tdpy, 'retr_labltotlsing')
assert tdpy.util.mexp is mexp
assert tdpy.util.mexp(12.345678) == '12.3457'
'''
    result = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_instrument_angular_factors_reuse_arcseconds_per_radian():
    import ast
    from unittest.mock import Mock
    from tdpy.angles import arcseconds_per_radian
    from tdpy.verbosity import print

    source = Path(pcat_main.__file__)
    print(f'Reading from {source}...')
    tree = ast.parse(source.read_text(), filename=str(source))
    assignments = [node for node in ast.walk(tree) if isinstance(node, ast.Assign)
                   and any(isinstance(target, ast.Attribute) and target.attr == 'anglfact'
                           for target in node.targets)
                   and isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Name)
                   and node.value.func.id == 'arcseconds_per_radian']
    assert len(assignments) == 3
    assert pcat_main.arcseconds_per_radian is arcseconds_per_radian
    shared = Mock(wraps=arcseconds_per_radian)
    for assignment in assignments:
        state = SimpleNamespace()
        exec(compile(ast.Module(body=[assignment], type_ignores=[]), str(source), 'exec'),
             {'gdat': state, 'arcseconds_per_radian': shared})
        assert state.anglfact == 3600 * 180. / np.pi
        assert type(state.anglfact) is type(3600 * 180. / np.pi)
    assert shared.call_count == 3


def test_initialization_and_luminosity_use_shared_rounded_parsec():
    import ast
    from unittest.mock import Mock
    from tdpy.astro import rounded_parsec_cm
    from tdpy.verbosity import print

    source = Path(pcat_main.__file__)
    print(f'Reading from {source}...')
    tree = ast.parse(source.read_text(), filename=str(source))
    assignment = next(node for node in ast.walk(tree) if isinstance(node, ast.Assign)
                      and any(isinstance(target, ast.Attribute) and target.attr == 'prsccmtr'
                              for target in node.targets))
    assert pcat_main.rounded_parsec_cm is rounded_parsec_cm
    shared = Mock(wraps=rounded_parsec_cm)
    state = SimpleNamespace(ergsgevv=624.151)
    exec(compile(ast.Module(body=[assignment], type_ignores=[]), str(source), 'exec'),
         {'gdat': state, 'rounded_parsec_cm': shared})
    shared.assert_called_once_with()
    assert state.prsccmtr == 3.086e18  # [cm / pc]
    flux = np.array([1.e-10, 2.e-8])
    distance = np.array([100., 500.])  # [pc]
    expected = flux * 4. * np.pi * distance**2 * (3.086e18)**2 / state.ergsgevv
    np.testing.assert_array_equal(pcat_main.retr_lumi(state, flux, distance), expected)
    np.testing.assert_array_equal(pcat_main.retr_flux(state, expected, distance),
                                  expected / 4. / np.pi / distance**2 / (3.086e18)**2 * state.ergsgevv)


def test_rounded_parsec_uses_tdpy():
    import subprocess
    import sys

    code = '''
import tdpy.astro
import tdpy.util
assert callable(tdpy.astro.rounded_parsec_cm)
from pcat.main import rounded_parsec_cm
assert rounded_parsec_cm() == 3.086e18
assert type(rounded_parsec_cm()) is float
'''
    result = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('values', [[-np.inf, -1., -0., 0., 1., np.nan, np.inf], [], [1., 2., 3.]])
def test_pcat_finite_positive_selections_use_shared_mask(dtype, values):
    import ast
    from unittest.mock import Mock
    from tdpy.statistics import finite_positive_mask
    from tdpy.verbosity import print

    source = Path(pcat_main.__file__)
    print(f'Reading from {source}...')
    tree = ast.parse(source.read_text(), filename=str(source))
    calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)
             and isinstance(node.func, ast.Name) and node.func.id == 'finite_positive_mask']
    assert len(calls) == 4 and pcat_main.finite_positive_mask is finite_positive_mask
    data = np.asarray(values, dtype=dtype)
    original = data.copy()
    expected = np.isfinite(data) & (data > 0.)
    for call in calls:
        shared = Mock(wraps=finite_positive_mask)
        namespace = {name: data for name in ('stdpvalid', 'variance', 'memory_by_sweep', 'cntpplot')}
        namespace['finite_positive_mask'] = shared
        actual = eval(compile(ast.Expression(call), str(source), 'eval'), namespace)
        np.testing.assert_array_equal(actual, expected)
        assert actual.dtype == expected.dtype
        shared.assert_called_once_with(data)
    np.testing.assert_equal(data, original)


@pytest.mark.parametrize('count', [0, 1, 5, np.int32(7), 2.5])
def test_data_informed_proposal_uses_unit_midpoints(count):
    import ast
    from unittest.mock import Mock
    from tdpy.grids import unit_interval_midpoints
    from tdpy.verbosity import print

    source = Path(pcat_main.__file__)
    print(f'Reading from {source}...')
    tree = ast.parse(source.read_text(), filename=str(source))
    calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)
             and isinstance(node.func, ast.Name) and node.func.id == 'unit_interval_midpoints']
    assert len(calls) == 1 and pcat_main.unit_interval_midpoints is unit_interval_midpoints
    shared = Mock(wraps=unit_interval_midpoints)
    with np.errstate(divide='ignore', invalid='ignore'):
        actual = eval(compile(ast.Expression(calls[0]), str(source), 'eval'),
                      {'unit_interval_midpoints': shared, 'numbgrid': count})
        expected = (np.arange(count) + 0.5) / count
    np.testing.assert_array_equal(actual, expected)
    assert actual.dtype == expected.dtype
    shared.assert_called_once_with(count)


@pytest.mark.parametrize('scale', ['self', 'logt'])
@pytest.mark.parametrize('energy_widths', [False, True])
def test_data_informed_proposal_grid_preserves_proposal(scale, energy_widths, monkeypatch):
    from unittest.mock import Mock
    from tdpy.grids import unit_interval_midpoints

    def make_state():
        model = SimpleNamespace(numbpopl=1, namepara=SimpleNamespace(genrelem=[['elin', 'flux']]),
                                typeelem=['line'], spectype=['line'],
                                minmpara=SimpleNamespace(elin=1., flux=.1),
                                maxmpara=SimpleNamespace(elin=10., flux=5.),
                                scalpara=SimpleNamespace(elin=scale))
        return SimpleNamespace(fitt=model, typeexpr='fire', numbpixl=1, numbener=4,
                               expo=np.ones((4, 1, 1)), apix=1., enerdiff=energy_widths,
                               deltener=np.array([.5, 1., 1.5, 2.]),
                               cntpdata=np.array([2., 4., 7., 3.]).reshape(4, 1, 1), typeverb=0)

    def spectrum(state, element_type, spectrum_type, elements):
        return np.exp(-0.2 * (np.arange(4)[:, None] - elements['elin'][None, :])**2)

    monkeypatch.setattr(pcat_main, 'retr_elem_spec', spectrum)
    monkeypatch.setattr(pcat_main, 'unit_interval_midpoints', lambda count: (np.arange(count) + 0.5) / count)
    expected = make_state()
    pcat_main.setp_propelemdata(expected, numbgrid=5)
    shared = Mock(wraps=unit_interval_midpoints)
    monkeypatch.setattr(pcat_main, 'unit_interval_midpoints', shared)
    actual = make_state()
    original_data = actual.cntpdata.copy()
    pcat_main.setp_propelemdata(actual, numbgrid=5)
    shared.assert_called_once_with(5)
    assert actual.__dict__.keys() == expected.__dict__.keys()
    for name in actual.__dict__.keys() - {'fitt'}:
        if callable(getattr(actual, name)):
            assert getattr(actual, name) is getattr(expected, name)
        else:
            np.testing.assert_equal(getattr(actual, name), getattr(expected, name))
    np.testing.assert_array_equal(actual.cntpdata, original_data)


@pytest.mark.parametrize('dtype', [np.float16, np.float32, np.float64])
def test_plot_bin_centers_share_original_midpoint_arithmetic(dtype):
    import ast
    from unittest.mock import Mock
    from tdpy.numerics import bin_centers_from_edges

    source = Path(pcat_main.__file__)
    from tdpy.verbosity import print
    print(f'Reading from {source}...')
    tree = ast.parse(source.read_text(), filename=str(source))
    calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)
             and isinstance(node.func, ast.Name) and node.func.id == 'bin_centers_from_edges']
    assert len(calls) == 10
    edges = np.array([-0., 0., np.nextafter(dtype(0), dtype(1)), 0.1, 0.7, 2.], dtype=dtype)
    original = edges.copy()
    shared = Mock(wraps=pcat_main.bin_centers_from_edges)
    assert pcat_main.bin_centers_from_edges is bin_centers_from_edges
    namespace = {'bin_centers_from_edges': shared, 'bins': edges, 'binsxdat': edges,
                 'blimx': edges, 'blimy': edges, 'binssing': edges, 'binsdoub': edges}
    for call in calls:
        actual = eval(compile(ast.Expression(call), str(source), 'eval'), namespace)
        np.testing.assert_array_equal(actual, 0.5 * (edges[:-1] + edges[1:]))
        np.testing.assert_array_equal(actual, (edges[:-1] + edges[1:]) / 2.)
        np.testing.assert_array_equal(np.signbit(actual), np.signbit((edges[:-1] + edges[1:]) / 2.))
        assert actual.dtype == edges.dtype
    np.testing.assert_array_equal(edges, original)
    assert shared.call_count == 10


@pytest.mark.parametrize('dtype', [np.float32, np.float64, np.int16])
def test_lens_magnitudes_share_quadrature_without_changing_axes(dtype):
    import ast
    from unittest.mock import Mock
    from tdpy.numerics import quadrature_sum
    from tdpy.verbosity import print

    source = Path(pcat_main.__file__)
    print(f'Reading from {source}...')
    tree = ast.parse(source.read_text(), filename=str(source))
    cases = {
        'deflsingmgtd': ('deflsing', (4, 2, 3), 1),
        'cntplensgradmgtd': ('cntplensgrad', (2, 4, 3, 2), 3),
        'deflmgtd': ('deflcurr', (4, 2), 1),
        'deflresimgtd': ('deflresi', (4, 2), 1),
    }
    assignments = {target.id: node for node in ast.walk(tree) if isinstance(node, ast.Assign)
                   for target in node.targets if isinstance(target, ast.Name) and target.id in cases}
    assert set(assignments) == set(cases)
    assert pcat_main.quadrature_sum is quadrature_sum
    for output, (name, shape, axis) in cases.items():
        values = (np.arange(np.prod(shape)).reshape(shape) % 7 - 3).astype(dtype)
        original = values.copy()
        shared = Mock(wraps=quadrature_sum)
        namespace = {name: values, 'quadrature_sum': shared}
        exec(compile(ast.Module(body=[assignments[output]], type_ignores=[]), str(source), 'exec'), namespace)
        expected = np.sqrt(np.sum(values**2, axis=axis))
        np.testing.assert_array_equal(namespace[output], expected)
        assert namespace[output].dtype == expected.dtype
        np.testing.assert_array_equal(values, original)
        shared.assert_called_once()
        assert shared.call_args.kwargs == {'axis': axis}
        np.testing.assert_array_equal(shared.call_args.args[0], values)


def test_lens_quadrature_uses_tdpy():
    import subprocess
    import sys

    code = '''
import numpy as np
import tdpy.numerics
import tdpy.util
assert callable(tdpy.numerics.quadrature_sum)
from pcat.main import quadrature_sum
values = np.array([[3., 4.], [1., 2.]], dtype=np.float32)
actual = quadrature_sum(values, axis=1)
expected = np.sqrt(np.sum(values**2, axis=1))
np.testing.assert_array_equal(actual, expected)
assert actual.dtype == expected.dtype
'''
    result = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_bin_centers_use_tdpy():
    import subprocess
    import sys

    code = '''
import numpy as np
import tdpy.numerics
assert callable(tdpy.numerics.bin_centers_from_edges)
from pcat.main import bin_centers_from_edges
edges = np.array([0., 1., 3.], dtype=np.float32)
result = bin_centers_from_edges(edges)
np.testing.assert_array_equal(result, 0.5 * (edges[:-1] + edges[1:]))
assert result.dtype == edges.dtype
'''
    result = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(('name', 'x_name', 'y_name'), [
    ('wvec', 'wvecxpos', 'wvecypos'), ('mpol', 'mpolxpos', 'mpolypos'),
])
@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_fourier_grid_radius_uses_shared_cartesian_radius(name, x_name, y_name, dtype):
    import ast
    from unittest.mock import Mock
    from tdpy.verbosity import print

    source = Path(pcat_main.__file__)
    print(f'Reading from {source}...')
    tree = ast.parse(source.read_text(), filename=str(source))
    assignment = next(node for node in ast.walk(tree) if isinstance(node, ast.Assign)
                      and any(ast.unparse(target) == f'gdat.bctrpara.{name}' for target in node.targets))
    horizontal, vertical = np.meshgrid(np.array([-2., 0., 1.], dtype=dtype),
                                       np.array([-.5, 0., 2.], dtype=dtype), indexing='ij')
    parameters = SimpleNamespace(**{x_name: horizontal, y_name: vertical})
    state = SimpleNamespace(bctrpara=parameters)
    shared = Mock(wraps=pcat_main.retr_gang)
    exec(compile(ast.Module(body=[assignment], type_ignores=[]), str(source), 'exec'),
         {'gdat': state, 'retr_gang': shared})
    expected = np.sqrt(horizontal**2 + vertical**2)
    actual = getattr(parameters, name)
    np.testing.assert_array_equal(actual, expected)
    assert actual.dtype == expected.dtype
    shared.assert_called_once_with(horizontal, vertical)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_circular_exposure_mask_reuses_cartesian_radius_with_strict_boundary(dtype):
    import ast
    from unittest.mock import Mock
    from tdpy.verbosity import print

    source = Path(pcat_main.__file__)
    print(f'Reading from {source}...')
    tree = ast.parse(source.read_text(), filename=str(source))
    branch = next(node for node in ast.walk(tree) if isinstance(node, ast.If)
                  and ast.unparse(node.test) == "mask[0] == 'circ'")
    x_grid = np.array([-.5, 0., .5, 1., 1.5], dtype=dtype)
    y_grid = np.array([0., 0., 0., 0., 0.], dtype=dtype)
    state = SimpleNamespace(xposgrid=x_grid, yposgrid=y_grid)
    mask = ['circ', dtype(0.), dtype(0.), dtype(1.)]
    shared = Mock(wraps=pcat_main.retr_gang)
    namespace = {'gdat': state, 'mask': mask, 'np': np, 'retr_gang': shared}
    exec(compile(ast.Module(body=[branch], type_ignores=[]), str(source), 'exec'), namespace)
    expected = np.where(np.sqrt((x_grid - mask[1])**2 + (y_grid - mask[2])**2) < mask[3])[0]
    np.testing.assert_array_equal(namespace['indxpixlmask'], expected)
    np.testing.assert_array_equal(expected, [0, 1, 2])
    shared.assert_called_once()


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_host_centered_map_and_spatial_prior_use_shared_radius(dtype):
    import ast
    from unittest.mock import Mock
    from tdpy.verbosity import print

    source = Path(pcat_main.__file__)
    print(f'Reading from {source}...')
    tree = ast.parse(source.read_text(), filename=str(source))
    host_assignment = next(node for node in ast.walk(tree) if isinstance(node, ast.Assign)
                           and any(isinstance(target, ast.Name) and target.id == 'angl' for target in node.targets)
                           and 'xposcartmesh' in ast.unparse(node.value))
    prior_branch = next(node for node in ast.walk(tree) if isinstance(node, ast.If)
                        and ast.unparse(node.test) == "strgpdfn == 'dsrcexpo'")
    xpos, ypos = np.meshgrid(np.array([-1., 0., 1.], dtype=dtype),
                             np.array([-.5, .5], dtype=dtype))
    state = SimpleNamespace(bctrpara=SimpleNamespace(xposcartmesh=xpos, yposcartmesh=ypos))
    model = SimpleNamespace(xposhost=np.array([.25], dtype=dtype), yposhost=np.array([-.25], dtype=dtype),
                            dsrcdistsexppop0=2.)
    shared = Mock(wraps=pcat_main.retr_gang)
    namespace = {'gdat': state, 'gmodstat': model, 'indxisfrtemp': 0, 'retr_gang': shared}
    exec(compile(ast.Module(body=[host_assignment], type_ignores=[]), str(source), 'exec'), namespace)
    expected_radius = np.sqrt((xpos - model.xposhost[0])**2 + (ypos - model.yposhost[0])**2).flatten()
    np.testing.assert_array_equal(namespace['angl'], expected_radius)
    assert namespace['angl'].dtype == expected_radius.dtype
    shared.assert_called_once()
    shared.reset_mock()
    elements = [{'xpos': xpos.ravel(), 'ypos': ypos.ravel()}]
    namespace = {'np': np, 'strgpdfn': 'dsrcexpo', 'lpri': 3., 'dictelem': elements, 'l': 0,
                 'xpossour': dtype(.25), 'ypossour': dtype(-.25), 'gmod': model, 'retr_gang': shared}
    exec(compile(ast.Module(body=[prior_branch], type_ignores=[]), str(source), 'exec'), namespace)
    expected_prior = 3. - np.sum(expected_radius / model.dsrcdistsexppop0)
    np.testing.assert_equal(namespace['lpri'], expected_prior)
    shared.assert_called_once()


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_spatial_template_uses_numpy_gaussian_integral(dtype):
    import ast
    from unittest.mock import Mock
    from tdpy.statistics import standard_gaussian_integral
    from tdpy.verbosity import print

    source = Path(pcat_main.__file__)
    print(f'Reading from {source}...')
    tree = ast.parse(source.read_text(), filename=str(source))
    assignment = next(node for node in ast.walk(tree) if isinstance(node, ast.AugAssign)
                      and ast.unparse(node.target) == 'gdat.pdfnspatpriotemp[:]')
    xpos, ypos = np.meshgrid(np.array([-1., 0., 1.], dtype=dtype), np.array([-.5, .5], dtype=dtype))
    state = SimpleNamespace(pdfnspatpriotemp=np.full(xpos.shape, .25), stdvspatprio=dtype(.7),
                            blimpara=SimpleNamespace(xposcartmesh=xpos, yposcartmesh=ypos),
                            xposprio=np.array([.2], dtype=dtype), yposprio=np.array([-.1], dtype=dtype))
    expected = state.pdfnspatpriotemp.copy()
    expected[:] += 1. / np.sqrt(2. * np.pi) / state.stdvspatprio * \
        np.exp(-0.5 * (xpos - state.xposprio[0])**2 / state.stdvspatprio**2) * \
        np.exp(-0.5 * (ypos - state.yposprio[0])**2 / state.stdvspatprio**2)
    shared = Mock(wraps=standard_gaussian_integral)
    exec(compile(ast.Module(body=[assignment], type_ignores=[]), str(source), 'exec'),
         {'gdat': state, 'k': 0, 'exp': np.exp, 'standard_gaussian_integral': shared})
    np.testing.assert_array_equal(state.pdfnspatpriotemp, expected)
    assert state.pdfnspatpriotemp.dtype == expected.dtype
    shared.assert_called_once_with(use_numpy=True)


@pytest.mark.parametrize('side', [1, 2, 7])
def test_lens_grid_blocks_preserve_original_coordinates(side):
    import ast
    from tdpy.verbosity import print

    source = Path(pcat_main.__file__)
    print(f'Reading from {source}...')
    tree = ast.parse(source.read_text(), filename=str(source))
    blocks = [node.body[index:index + 7] for node in ast.walk(tree) if isinstance(node, ast.If)
              for index in range(len(node.body) - 6)
              if isinstance(node.body[index], ast.Assign)
              and any(isinstance(target, ast.Name) and target.id == 'blimx' for target in node.body[index].targets)
              and isinstance(node.body[index + 2], ast.Assign)
              and any(isinstance(target, ast.Name) and target.id == 'bctrx' for target in node.body[index + 2].targets)]
    assert len(blocks) == 2
    extent = 0.13
    edges = np.linspace(-extent, extent, side + 1)
    centers = (edges[:-1] + edges[1:]) / 2.
    mesh = np.meshgrid(np.arange(side), np.arange(side), indexing='ij')
    expected_x = centers[mesh[0].flatten()]
    expected_y = centers[mesh[1].flatten()]
    for body in blocks:
        state = SimpleNamespace(maxmgangdata=extent, numbsidecart=side)
        namespace = {'np': np, 'gdat': state, 'maxmgangdata': extent, 'numbsidecart': side,
                     'bin_centers_from_edges': pcat_main.bin_centers_from_edges}
        exec(compile(ast.Module(body=body[:7], type_ignores=[]), str(source), 'exec'), namespace)
        np.testing.assert_array_equal(namespace.get('xposgrid', getattr(state, 'xposgrid', None)), expected_x)
        np.testing.assert_array_equal(namespace.get('yposgrid', getattr(state, 'yposgrid', None)), expected_y)


@pytest.mark.parametrize('probability, draw, expected', [
    (0.0, 0.0, False), (1.0, 0.0, True), (0.5, 0.5, False), (0.5, 0.25, True),
])
def test_proposal_acceptance_uses_strict_uniform_boundary(monkeypatch, probability, draw, expected):
    monkeypatch.setattr(pcat_main.np.random, 'rand', lambda: draw)
    assert pcat_main._accept_proposal(probability) == expected


@pytest.mark.parametrize('scale, index', [('atan', 0), ('eerr', 1)])
@pytest.mark.parametrize('unit', [0.1, 0.5, 0.9])
@pytest.mark.parametrize('booldiag', [False, True])
def test_base_parameter_cdf_round_trip_preserves_transform_metadata(scale, index, unit, booldiag):
    from scipy.special import ndtr

    minimum = np.array([0.2, 0.2])
    maximum = np.array([2., 3.])
    mean = np.array([0., 1.])
    standard_deviation = np.array([1., 0.5])
    lower_cdf = ndtr((minimum - mean) / standard_deviation)
    cdf_span = ndtr((maximum - mean) / standard_deviation) - lower_cdf
    model = SimpleNamespace(
        scalpara=SimpleNamespace(genrbase=np.array(['atan', 'eerr'])),
        minmpara=SimpleNamespace(genrbase=minimum), maxmpara=SimpleNamespace(genrbase=maximum),
        meanpara=SimpleNamespace(genrbase=mean), stdvpara=SimpleNamespace(genrbase=standard_deviation),
        listmaxmparagenrscalbase=maximum.copy(), cdfnminmparagenrscalbaseunit=lower_cdf.copy(),
        listparagenrscalbaseunitdiff=cdf_span.copy(),
    )
    state = SimpleNamespace(fitt=model, booldiag=booldiag)
    snapshots = {name: getattr(model, name).copy() for name in (
        'listmaxmparagenrscalbase', 'cdfnminmparagenrscalbaseunit', 'listparagenrscalbaseunitdiff')}
    physical = pcat_main.icdf_paragenrscalbase(state, 'fitt', np.array([unit]), scale, np.array([index]))[0]
    for _ in range(2):
        assert pcat_main.cdfn_paragenrscalbase(state, 'fitt', physical, index) == pytest.approx(unit)
    for name, original in snapshots.items():
        np.testing.assert_array_equal(getattr(model, name), original)


def test_mcmc_probability_traces_preserve_chains_and_mark_burn_in(tmp_path, monkeypatch):
    history = np.arange(36., dtype=float).reshape(6, 2, 3)
    state = SimpleNamespace(listpostlogprob=history.reshape(12, 3), numbproc=2,
                            numbburn=2, pathpostfinl=str(tmp_path), typefileplot='png')
    captured = {}

    def capture(figure, path, **kwargs):
        captured['figure'] = figure
        return path

    monkeypatch.setattr(pcat_main.tdpy, 'save_figure', capture)
    pcat_main._plot_mcmc_log_probabilities(state, 'post')
    figure = captured['figure']
    try:
        assert len(figure.axes) == 3
        for column, axis in enumerate(figure.axes):
            np.testing.assert_array_equal(axis.lines[0].get_xdata(), np.arange(6))
            np.testing.assert_array_equal(axis.lines[1].get_ydata(), history[:, 1, column])
            boundary = axis.lines[-1]
            assert boundary.get_linestyle() == '--'
            np.testing.assert_array_equal(boundary.get_xdata(), [2, 2])
    finally:
        pcat_main.plt.close(figure)


def test_mcmc_likelihood_changes_use_each_chains_recorded_states(tmp_path, monkeypatch):
    history = np.zeros((4, 2, 3))
    history[:, :, 0] = [[1., 10.], [1., 12.], [3., 12.], [2., 11.]]
    state = SimpleNamespace(listpostlogprob=history.reshape(-1, 3), numbproc=2,
                            numbburn=2, pathpostfinl=str(tmp_path), typefileplot='png')
    captured = {}

    def capture(figure, path, **kwargs):
        captured['figure'] = figure
        return path

    monkeypatch.setattr(pcat_main.tdpy, 'save_figure', capture)
    pcat_main._plot_mcmc_likelihood_changes(state, 'post')
    figure = captured['figure']
    try:
        assert len(figure.axes) == 2
        for chain, expected in enumerate(([0., 2., -1.], [2., 0., -1.])):
            np.testing.assert_array_equal(figure.axes[0].lines[chain].get_xdata(), [1, 2, 3])
            np.testing.assert_array_equal(figure.axes[0].lines[chain].get_ydata(), expected)
        assert sum(patch.get_height() for patch in figure.axes[1].patches) == 6
        assert figure.axes[0].lines[-1].get_linestyle() == '--'
    finally:
        pcat_main.plt.close(figure)


def test_mcmc_likelihood_changes_allow_all_zero_steps(tmp_path, monkeypatch):
    state = SimpleNamespace(listpostlogprob=np.ones((4, 3)), numbproc=1,
                            numbburn=2, pathpostfinl=str(tmp_path), typefileplot='png')
    captured = {}
    monkeypatch.setattr(pcat_main.tdpy, 'save_figure',
                        lambda figure, path, **kwargs: captured.setdefault('figure', figure))
    pcat_main._plot_mcmc_likelihood_changes(state, 'post')
    try:
        np.testing.assert_array_equal(captured['figure'].axes[0].lines[0].get_ydata(), [0., 0., 0.])
        assert sum(patch.get_height() for patch in captured['figure'].axes[1].patches) == 3
    finally:
        pcat_main.plt.close(captured['figure'])


def test_proposal_likelihood_changes_distinguish_accepted_and_rejected(tmp_path, monkeypatch):
    values = np.array([[1., -2.], [np.nan, 3.], [-1., 0.]])
    accepted = np.array([[1, 0], [0, 1], [0, 1]])
    evaluated = np.array([[1, 1], [0, 1], [1, 1]])
    state = SimpleNamespace(listpostdeltllikprop=values.reshape(-1, 1),
                            listpostboolpropaccp=accepted.reshape(-1, 1),
                            listpostboolpropfilt=evaluated.reshape(-1, 1), numbproc=2,
                            numbburn=1, pathpostfinl=str(tmp_path), typefileplot='png')
    captured = {}
    monkeypatch.setattr(pcat_main.tdpy, 'save_figure',
                        lambda figure, path, **kwargs: captured.setdefault('figure', figure))
    pcat_main._plot_mcmc_proposal_likelihood_changes(state, 'post')
    try:
        axes = captured['figure'].axes
        points = {collection.get_label(): collection.get_offsets() for collection in axes[0].collections}
        np.testing.assert_array_equal(points['Chain 1 accepted'], [[0, 1]])
        np.testing.assert_array_equal(points['Chain 1 rejected'], [[2, -1]])
        np.testing.assert_array_equal(points['Chain 2 accepted'], [[1, 3], [2, 0]])
        np.testing.assert_array_equal(points['Chain 2 rejected'], [[0, -2]])
        collections = {collection.get_label(): collection for collection in axes[0].collections}
        assert collections['Chain 1 accepted'].get_zorder() > collections['Chain 1 rejected'].get_zorder()
        assert axes[0].get_yscale() == axes[1].get_xscale() == 'symlog'
        assert {patch.get_label() for patch in axes[1].patches} == {'Accepted', 'Rejected'}
        assert axes[0].lines[0].get_linestyle() == '--'
    finally:
        pcat_main.plt.close(captured['figure'])


def test_proposal_likelihood_changes_skip_legacy_states(tmp_path):
    state = SimpleNamespace(numbproc=1, numbburn=1, pathpostfinl=str(tmp_path), typefileplot='png')
    assert pcat_main._plot_mcmc_proposal_likelihood_changes(state, 'post') is None
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize('chain_count', [1.5, 1., True, 0, -1, np.nan, '1'])
def test_proposal_likelihood_changes_reject_invalid_chain_count(tmp_path, chain_count):
    state = SimpleNamespace(listpostdeltllikprop=[1.], listpostboolpropaccp=[1],
                            listpostboolpropfilt=[1], numbproc=chain_count, numbburn=0,
                            pathpostfinl=str(tmp_path), typefileplot='png')
    with pytest.raises(ValueError, match='chains'):
        pcat_main._plot_mcmc_proposal_likelihood_changes(state, 'post')
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize('chain_count', [1, np.int64(1)])
def test_proposal_likelihood_changes_accept_integer_chain_count(tmp_path, chain_count):
    state = SimpleNamespace(listpostdeltllikprop=[1.], listpostboolpropaccp=[1],
                            listpostboolpropfilt=[1], numbproc=chain_count, numbburn=0,
                            pathpostfinl=str(tmp_path), typefileplot='png')
    assert Path(pcat_main._plot_mcmc_proposal_likelihood_changes(state, 'post')).is_file()
    assert state.numbproc is chain_count


@pytest.mark.parametrize('log_ratio, probability, accepted', [
    (0.0, 0.5, 1), (-1000.0, 0.0, 1), (np.nan, 0.0, 0),
    (0.0, np.nan, 0), (0.0, -0.1, 0), (0.0, 1.1, 0),
])
def test_proposal_likelihood_changes_reject_inconsistent_acceptance(tmp_path, log_ratio, probability, accepted):
    state = SimpleNamespace(listpostdeltllikprop=[-50.], listpostboolpropaccp=[accepted],
                            listpostboolpropfilt=[1], listpostaccplprb=[log_ratio],
                            listpostaccpprob=[probability], numbproc=1, numbburn=0,
                            pathpostfinl=str(tmp_path), typefileplot='png')
    with pytest.raises(ValueError, match='acceptance'):
        pcat_main._plot_mcmc_proposal_likelihood_changes(state, 'post')
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize('field, value', [
    ('listpostaccplprb', [0., 0.]), ('listpostaccpprob', [1., 1.]),
    ('listpostaccplprb', np.ma.array([0.], mask=[True])),
    ('listpostaccpprob', [1. + 0.j]),
])
def test_proposal_likelihood_changes_reject_invalid_acceptance_histories(tmp_path, field, value):
    state = SimpleNamespace(listpostdeltllikprop=[1.], listpostboolpropaccp=[1],
                            listpostboolpropfilt=[1], listpostaccplprb=[0.],
                            listpostaccpprob=[1.], numbproc=1, numbburn=0,
                            pathpostfinl=str(tmp_path), typefileplot='png')
    setattr(state, field, value)
    with pytest.raises(ValueError, match='acceptance'):
        pcat_main._plot_mcmc_proposal_likelihood_changes(state, 'post')
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize('field,value', [
    ('listpostaccplprb', [np.nan]),
    ('listpostaccplprb', [0., 0.]),
    ('listpostaccplprb', np.ma.array([0.], mask=[True])),
    ('listpostaccplprb', [-np.inf]),
    ('listpostaccpprob', [1.1]),
    ('listpostaccpprob', [1., 1.]),
    ('listpostaccpprob', [1. + 0.j]),
    ('listpostaccpprob', [0.]),
])
def test_proposal_likelihood_changes_reject_invalid_partial_acceptance_history(tmp_path, field, value):
    state = SimpleNamespace(listpostdeltllikprop=[1.], listpostboolpropaccp=[1],
                            listpostboolpropfilt=[1], numbproc=1, numbburn=0,
                            pathpostfinl=str(tmp_path), typefileplot='png')
    setattr(state, field, value)
    with pytest.raises(ValueError, match='acceptance'):
        pcat_main._plot_mcmc_proposal_likelihood_changes(state, 'post')
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize('field,value', [
    ('listpostaccplprb', np.array([0., -np.inf, np.nan])),
    ('listpostaccpprob', np.array([1., 0., 0.])),
])
def test_proposal_likelihood_changes_accept_valid_partial_history(tmp_path, field, value):
    state = SimpleNamespace(listpostdeltllikprop=[1., -2., np.nan], listpostboolpropaccp=[1, 0, 0],
                            listpostboolpropfilt=[1, 1, 0], numbproc=1, numbburn=0,
                            pathpostfinl=str(tmp_path), typefileplot='png')
    original = value.copy()
    setattr(state, field, value)
    output = Path(pcat_main._plot_mcmc_proposal_likelihood_changes(state, 'post'))
    assert output.is_file()
    np.testing.assert_array_equal(value, original)


@pytest.mark.parametrize('bad_history', [None, 'accepted', 'rejected'])
def test_proposal_likelihood_changes_match_retained_history(tmp_path, monkeypatch, bad_history):
    from unittest.mock import Mock
    from tdpy.statistics import finite_values_mask

    values = np.array([[np.nan, np.nan], [1., 999.], [4., -5.]])
    accepted = np.array([[0, 0], [1, 0], [0, 1]])
    evaluated = np.array([[0, 0], [1, 1], [1, 1]])
    history = np.zeros((3, 2, 3))
    history[:, :, 0] = [[10., 30.], [11., 30.], [11., 25.]]
    if bad_history == 'accepted':
        history[1, 0, 0] = 12.
    elif bad_history == 'rejected':
        history[1, 1, 0] = 31.
    original = history.copy()
    state = SimpleNamespace(listpostdeltllikprop=values.reshape(-1, 1),
                            listpostboolpropaccp=accepted.reshape(-1, 1),
                            listpostboolpropfilt=evaluated.reshape(-1, 1),
                            listpostlogprob=history.reshape(-1, 3), numbproc=2,
                            numbburn=1, pathpostfinl=str(tmp_path), typefileplot='png')
    assert pcat_main.finite_values_mask is finite_values_mask
    shared = Mock(wraps=finite_values_mask)
    monkeypatch.setattr(pcat_main, 'finite_values_mask', shared)
    if bad_history:
        with pytest.raises(ValueError, match='retained likelihood'):
            pcat_main._plot_mcmc_proposal_likelihood_changes(state, 'post')
        assert not list(tmp_path.iterdir())
    else:
        assert Path(pcat_main._plot_mcmc_proposal_likelihood_changes(state, 'post')).is_file()
    assert shared.call_count == 1
    np.testing.assert_array_equal(shared.call_args.args[0], history[:-1, :, 0])
    np.testing.assert_array_equal(shared.call_args.args[1], history[1:, :, 0])
    np.testing.assert_array_equal(shared.call_args.args[2], np.where(accepted[1:], values[1:], 0.))
    np.testing.assert_array_equal(history, original)


@pytest.mark.parametrize('history', [
    [[0., 0.]],
    np.ma.array([[1., 0., 0.]], mask=[[True, False, False]]),
    [[1. + 0.j, 0., 0.]],
])
def test_proposal_likelihood_changes_reject_invalid_retained_history(tmp_path, history):
    state = SimpleNamespace(listpostdeltllikprop=[1.], listpostboolpropaccp=[1],
                            listpostboolpropfilt=[1], listpostlogprob=history,
                            numbproc=1, numbburn=0, pathpostfinl=str(tmp_path), typefileplot='png')
    with pytest.raises(ValueError, match='log probabilities'):
        pcat_main._plot_mcmc_proposal_likelihood_changes(state, 'post')
    assert not list(tmp_path.iterdir())


def test_proposal_likelihood_changes_handle_rounding_and_nonfinite_history(tmp_path, monkeypatch):
    from unittest.mock import Mock
    from tdpy.statistics import finite_values_mask

    history = np.array([[1.e16, 0., 0.], [1.e16, 0., 0.], [np.inf, 0., 0.]])
    state = SimpleNamespace(listpostdeltllikprop=[np.nan, 1., np.inf],
                            listpostboolpropaccp=[0, 1, 1], listpostboolpropfilt=[0, 1, 1],
                            listpostlogprob=history, numbproc=1, numbburn=0,
                            pathpostfinl=str(tmp_path), typefileplot='png')
    shared = Mock(wraps=finite_values_mask)
    monkeypatch.setattr(pcat_main, 'finite_values_mask', shared)
    with np.errstate(all='raise'):
        assert Path(pcat_main._plot_mcmc_proposal_likelihood_changes(state, 'post')).is_file()
    assert shared.call_count == 1
    np.testing.assert_array_equal(shared.call_args.args[0], [[1.e16], [1.e16]])
    np.testing.assert_array_equal(shared.call_args.args[1], [[1.e16], [np.inf]])
    np.testing.assert_array_equal(shared.call_args.args[2], [[1.], [np.inf]])
    np.testing.assert_array_equal(history[:, 0], [1.e16, 1.e16, np.inf])


def test_proposal_likelihood_changes_preserve_valid_extremes_and_count_nonfinite(tmp_path, monkeypatch):
    state = SimpleNamespace(listpostdeltllikprop=[-50., 0., -np.inf, np.nan],
                            listpostboolpropaccp=[1, 1, 0, 0], listpostboolpropfilt=[1, 1, 1, 0],
                            listpostaccplprb=[np.inf, 0., -np.inf, np.nan], listpostaccpprob=[1., 1., 0., 0.],
                            numbproc=1, numbburn=1, pathpostfinl=str(tmp_path), typefileplot='png')
    captured = {}
    monkeypatch.setattr(pcat_main.tdpy, 'save_figure',
                        lambda figure, path, **kwargs: captured.setdefault('figure', figure))
    pcat_main._plot_mcmc_proposal_likelihood_changes(state, 'post')
    try:
        axes = captured['figure'].axes
        np.testing.assert_array_equal(axes[0].collections[0].get_offsets(), [[0, -50.], [1, 0.]])
        assert axes[1].get_title() == '1 nonfinite evaluated proposals excluded'
        lower, upper = axes[0].get_ylim()
        assert lower < -50. and 0. < upper < 10.
    finally:
        pcat_main.plt.close(captured['figure'])


def test_proposal_likelihood_changes_plot_float_limits(tmp_path, monkeypatch):
    from matplotlib.axes import Axes

    maximum = np.finfo(float).max
    state = SimpleNamespace(listpostdeltllikprop=[-maximum, 0., maximum],
                            listpostboolpropaccp=[0, 1, 0], listpostboolpropfilt=[1, 1, 1],
                            numbproc=1, numbburn=1, pathpostfinl=str(tmp_path), typefileplot='png')
    original = Axes.hist
    totals = {}

    def capture(axis, values, *args, **kwargs):
        counts, bins, patches = original(axis, values, *args, **kwargs)
        totals[kwargs['label']] = int(np.sum(counts))
        return counts, bins, patches

    monkeypatch.setattr(Axes, 'hist', capture)
    with np.errstate(all='raise'):
        output = pcat_main._plot_mcmc_proposal_likelihood_changes(state, 'post')
    assert Path(output).is_file()
    assert totals == {'Accepted': 1, 'Rejected': 2}


@pytest.mark.parametrize('background', ['white', 'dark'])
@pytest.mark.parametrize('typefileplot', ['png', 'pdf'])
def test_proposal_likelihood_changes_follow_plot_theme(tmp_path, monkeypatch, background, typefileplot):
    from matplotlib.colors import to_rgba
    from PIL import Image

    state = SimpleNamespace(listpostdeltllikprop=[1., -2.], listpostboolpropaccp=[1, 0],
                            listpostboolpropfilt=[1, 1], numbproc=1, numbburn=1,
                            pathpostfinl=str(tmp_path), typefileplot=typefileplot)
    original = pcat_main.tdpy.save_figure
    colors = {}

    def capture(figure, path, **options):
        output = original(figure, path, **options)
        colors.update({collection.get_label(): tuple(collection.get_facecolor()[0])
                       for collection in figure.axes[0].collections})
        return output

    monkeypatch.setattr(pcat_main.tdpy, 'save_figure', capture)
    with pcat_main.tdpy.plot_style(background):
        output = Path(pcat_main._plot_mcmc_proposal_likelihood_changes(state, 'post'))
    assert output.suffix == '.' + typefileplot and output.is_file()
    assert colors['Chain 1 accepted'] == to_rgba('#007360')
    assert colors['Chain 1 rejected'] == to_rgba('#b54c32')
    if typefileplot == 'png':
        with Image.open(output) as image:
            assert image.convert('RGB').getpixel((0, 0)) == ((255, 255, 255) if background == 'white' else (0, 0, 0))


def test_final_probability_fallback_writes_proposal_plot(tmp_path, monkeypatch):
    state = SimpleNamespace(listpostdeltllikprop=[1., -2.], listpostboolpropaccp=[1, 0],
                            listpostboolpropfilt=[1, 1], numbproc=1, numbburn=1,
                            pathpostfinl=str(tmp_path), typefileplot='png')
    monkeypatch.setattr(pcat_main, '_plot_mcmc_log_probabilities', lambda *args: None)
    monkeypatch.setattr(pcat_main, '_plot_mcmc_likelihood_changes', lambda *args: None)
    monkeypatch.setattr(pcat_main, '_plot_element_likelihood_differences', lambda *args: None)
    pcat_main._plot_finl_lpdf_fallback(state, 'post')
    assert (tmp_path / 'mcmc_proposal_likelihood_changes.png').is_file()


@pytest.mark.parametrize('typefileplot', ['png', 'pdf'])
@pytest.mark.parametrize('run_tag', ['example_20261130_030916', 'example'])
def test_scalar_parameter_plots_include_kind_and_run(tmp_path, typefileplot, run_tag):
    trace_dir = tmp_path / 'trace'
    hist_dir = tmp_path / 'hist'
    trace_dir.mkdir()
    hist_dir.mkdir()
    state = SimpleNamespace(pathpostfinlvarbscaltrac=str(trace_dir) + '/',
                            pathpostfinlvarbscalhist=str(hist_dir) + '/',
                            strgcnfg=run_tag, typefileplot=typefileplot)
    values = np.array([1., 2., 3., 4.])
    pcat_main._plot_scalar_parameter(state, 'post', 'flux', values, 'Flux',
                                     truepara=None, scalpara='self', listvarbdraw=[2.])
    trace = trace_dir / f'pcat_flux_post_trac_{run_tag}.{typefileplot}'
    hist = hist_dir / f'pcat_flux_post_hist_{run_tag}.{typefileplot}'
    assert trace.is_file() and hist.is_file() and trace.name != hist.name
    signature = b'\x89PNG\r\n\x1a\n' if typefileplot == 'png' else b'%PDF-'
    assert trace.read_bytes().startswith(signature) and hist.read_bytes().startswith(signature)
    np.testing.assert_array_equal(values, [1., 2., 3., 4.])


@pytest.mark.parametrize('field, value', [
    ('listpostdeltllikprop', np.ma.array([1.], mask=[True])),
    ('listpostdeltllikprop', [1. + 2.j]),
    ('listpostboolpropaccp', [2]),
    ('listpostboolpropfilt', [np.nan]),
    ('listpostboolpropaccp', [0, 1]),
    ('listpostboolpropfilt', [0]),
])
def test_proposal_likelihood_changes_reject_invalid_histories(tmp_path, field, value):
    state = SimpleNamespace(listpostdeltllikprop=[1.], listpostboolpropaccp=[1],
                            listpostboolpropfilt=[1], numbproc=1, numbburn=1,
                            pathpostfinl=str(tmp_path), typefileplot='png')
    setattr(state, field, value)
    with pytest.raises(ValueError):
        pcat_main._plot_mcmc_proposal_likelihood_changes(state, 'post')
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize('invalid_index', [0, 1, 2])
@pytest.mark.parametrize('kind', ['masked', 'complex'])
def test_proposal_likelihood_checks_use_shared_predicate_in_order(tmp_path, monkeypatch, invalid_index, kind):
    from unittest.mock import Mock
    from tdpy.numerics import has_masked_or_complex_values

    values = [[0.], [0], [1]]
    values[invalid_index] = (np.ma.array([1.], mask=[True]) if kind == 'masked'
                             else np.array([1. + 0.j]))
    state = SimpleNamespace(listpostdeltllikprop=values[0], listpostboolpropaccp=values[1],
                            listpostboolpropfilt=values[2], numbproc=1, numbburn=1,
                            pathpostfinl=str(tmp_path), typefileplot='png')
    shared = Mock(wraps=has_masked_or_complex_values)
    monkeypatch.setattr(pcat_main, 'has_masked_or_complex_values', shared)
    with pytest.raises(ValueError, match='unmasked and real'):
        pcat_main._plot_mcmc_proposal_likelihood_changes(state, 'post')
    checked = [call.args[0] for call in shared.call_args_list]
    assert len(checked) == invalid_index + 1
    assert all(actual is expected for actual, expected in zip(checked, values))
    assert not list(tmp_path.iterdir())


def test_element_likelihood_differences_preserve_chains_and_saved_sweeps(tmp_path, monkeypatch):
    catalogs = [[{'deltllik': np.array(values)}] for values in ([1., -2.], [0.], [], [3.])]
    state = SimpleNamespace(listpostdictelem=catalogs, listpostnumbelem=np.array([[2], [1], [0], [1]]),
                            numbproc=2, indxswepsave=np.array([20, 25]),
                            pathpostfinl=str(tmp_path), typefileplot='png')
    captured = {}
    monkeypatch.setattr(pcat_main.tdpy, 'save_figure',
                        lambda figure, path, **kwargs: captured.setdefault('figure', figure))

    pcat_main._plot_element_likelihood_differences(state, 'post')

    try:
        axes = captured['figure'].axes
        np.testing.assert_array_equal(axes[0].lines[0].get_xdata(), [20, 20])
        np.testing.assert_array_equal(axes[0].lines[0].get_ydata(), [1., -2.])
        np.testing.assert_array_equal(axes[0].lines[1].get_xdata(), [20, 25])
        np.testing.assert_array_equal(axes[0].lines[1].get_ydata(), [0., 3.])
        assert sum(patch.get_height() for patch in axes[1].patches) == 4
    finally:
        pcat_main.plt.close(captured['figure'])


def test_element_likelihood_differences_skip_incomplete_or_empty_catalogs(tmp_path):
    state = SimpleNamespace(listpostdictelem=[[{'deltllik': [1.]}], [{'flux': [1.]}]], numbproc=1,
                            pathpostfinl=str(tmp_path), typefileplot='png')
    assert pcat_main._plot_element_likelihood_differences(state, 'post') is None
    state.listpostdictelem = [[{'deltllik': []}]]
    assert pcat_main._plot_element_likelihood_differences(state, 'post') is None
    assert not list(tmp_path.iterdir())


def test_element_likelihood_differences_reject_count_mismatch(tmp_path):
    state = SimpleNamespace(listpostdictelem=[[{'deltllik': [1.]}]],
                            listpostnumbelem=np.array([[2]]), numbproc=1,
                            pathpostfinl=str(tmp_path), typefileplot='png')
    with pytest.raises(ValueError, match='element count'):
        pcat_main._plot_element_likelihood_differences(state, 'post')
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize('counts', [
    [[np.nan]], [[-1]], [[0.5]], np.ma.array([[1]], mask=[[True]]), [[1. + 2.j]], [[1, 0]],
])
def test_element_likelihood_differences_reject_invalid_counts(tmp_path, counts):
    state = SimpleNamespace(listpostdictelem=[[{'deltllik': [1.]}]], listpostnumbelem=counts,
                            numbproc=1, pathpostfinl=str(tmp_path), typefileplot='png')
    with pytest.raises(ValueError, match='element count'):
        pcat_main._plot_element_likelihood_differences(state, 'post')
    assert not list(tmp_path.iterdir())


def test_zero_element_likelihood_difference_can_be_valid(tmp_path):
    data = np.array([1., 2.])
    background = np.array([0.8, 2.2])
    with_element = background + np.zeros_like(background)
    difference = -0.5 * np.sum((data - with_element) ** 2) + 0.5 * np.sum((data - background) ** 2)
    assert difference == 0.
    state = SimpleNamespace(listpostdictelem=[[{'deltllik': [difference]}]],
                            listpostnumbelem=np.array([[1]]), numbproc=1,
                            pathpostfinl=str(tmp_path), typefileplot='png')
    assert Path(pcat_main._plot_element_likelihood_differences(state, 'post')).is_file()


@pytest.mark.parametrize('typefileplot', ['png', 'pdf'])
def test_element_likelihood_differences_support_old_states_and_finite_values(tmp_path, monkeypatch, typefileplot):
    values = np.array([0., np.nan, np.inf, -1.])
    state = SimpleNamespace(listpostdictelem=[[{'deltllik': values}]], numbproc=1,
                            pathpostfinl=str(tmp_path), typefileplot=typefileplot)
    original = pcat_main.tdpy.save_figure
    observed = {}

    def capture(figure, path, **options):
        observed['times'] = figure.axes[0].lines[0].get_xdata().copy()
        observed['values'] = figure.axes[0].lines[0].get_ydata().copy()
        observed['xlabel'] = figure.axes[0].get_xlabel()
        observed['title'] = figure.axes[1].get_title()
        return original(figure, path, **options)

    monkeypatch.setattr(pcat_main.tdpy, 'save_figure', capture)
    path = pcat_main._plot_element_likelihood_differences(state, 'post')
    np.testing.assert_array_equal(observed['times'], [0, 0])
    np.testing.assert_array_equal(observed['values'], [0., -1.])
    assert observed['xlabel'] == 'Retained sample index'
    assert observed['title'] == '2 nonfinite values excluded'
    assert Path(path).suffix == '.' + typefileplot and Path(path).is_file()
    np.testing.assert_array_equal(values, [0., np.nan, np.inf, -1.])


@pytest.mark.parametrize('background, foreground', [('white', 'black'), ('dark', 'white')])
def test_element_likelihood_differences_follow_plot_theme(tmp_path, monkeypatch, background, foreground):
    from matplotlib.colors import to_rgba
    from PIL import Image

    state = SimpleNamespace(listpostdictelem=[[{'deltllik': [0., 1.]}]], numbproc=1,
                            pathpostfinl=str(tmp_path), typefileplot='png')
    original = pcat_main.tdpy.save_figure
    colors = {}

    def capture(figure, path, **options):
        colors['points'] = to_rgba(figure.axes[0].lines[0].get_color())
        colors['bars'] = figure.axes[1].patches[0].get_facecolor()
        return original(figure, path, **options)

    monkeypatch.setattr(pcat_main.tdpy, 'save_figure', capture)
    with pcat_main.tdpy.plot_style(background):
        output = pcat_main._plot_element_likelihood_differences(state, 'post')
    assert colors['points'] == to_rgba(foreground)
    assert colors['bars'] == to_rgba(foreground)
    with Image.open(output) as image:
        assert image.convert('RGB').getpixel((0, 0)) == ((255, 255, 255) if background == 'white' else (0, 0, 0))


@pytest.mark.parametrize('values', [[1. + 2.j], [[1.]], np.ma.array([1.], mask=[True])])
def test_element_likelihood_differences_reject_invalid_values(tmp_path, values):
    state = SimpleNamespace(listpostdictelem=[[{'deltllik': values}]], numbproc=1,
                            pathpostfinl=str(tmp_path), typefileplot='png')
    with pytest.raises(ValueError, match='Element likelihood differences'):
        pcat_main._plot_element_likelihood_differences(state, 'post')
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize('history', [
    np.ones((3, 2)), np.array([[1. + 1.j, 1., 1.]]),
    np.ma.array(np.ones((2, 3)), mask=[[0, 0, 0], [1, 0, 0]]),
])
def test_mcmc_likelihood_changes_reject_invalid_history(tmp_path, history):
    state = SimpleNamespace(listpostlogprob=history, numbproc=1,
                            numbburn=1, pathpostfinl=str(tmp_path), typefileplot='png')
    with pytest.raises(ValueError, match='log probabilities'):
        pcat_main._plot_mcmc_likelihood_changes(state, 'post')
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize('file_format,expected_format', [('png', 'png'), ('pdf', 'pdf'), (None, 'png')])
def test_final_probability_histograms_and_traces_use_distinct_files(tmp_path, monkeypatch, file_format, expected_format):
    state = SimpleNamespace(pathpostfinl=str(tmp_path) + '/', typedata='inpt',
                            listpostlpritotl=np.array([-2., -1.]),
                            listpostlliktotl=np.array([-4., -3.]),
                            listpostlpostotl=np.array([-6., -4.]))
    if file_format is not None:
        state.typefileplot = file_format
    for name in ('_plot_mcmc_log_probabilities', '_plot_mcmc_likelihood_changes',
                 '_plot_mcmc_proposal_likelihood_changes', '_plot_element_likelihood_differences'):
        monkeypatch.setattr(pcat_main, name, lambda *args: None)

    pcat_main._plot_finl_lpdf_fallback(state, 'post')

    expected = {f'pcat_{quantity}_{kind}.{expected_format}'
                for quantity in ('lpritotl', 'lliktotl', 'lpostotl')
                for kind in ('hist', 'trac')}
    assert {file.name for file in tmp_path.iterdir()} == expected
    signature = b'\x89PNG\r\n\x1a\n' if expected_format == 'png' else b'%PDF-'
    assert all((tmp_path / name).read_bytes().startswith(signature) for name in expected)
    if expected_format == 'png':
        from PIL import Image

        for name in expected:
            with Image.open(tmp_path / name) as image:
                assert image.info['dpi'] == pytest.approx((300., 300.), abs=.1)


def test_final_probability_histograms_use_distinct_probability_labels(tmp_path, monkeypatch):
    state = SimpleNamespace(pathpostfinl=str(tmp_path) + '/', typedata='inpt',
                            listpostlpritotl=np.array([-2., -1.]),
                            listpostlliktotl=np.array([-4., -3.]),
                            listpostlpostotl=np.array([-6., -4.]))
    labels = {}
    monkeypatch.setattr(pcat_main, '_plot_mcmc_log_probabilities', lambda *args: None)
    monkeypatch.setattr(pcat_main._PCATMCMCCompat, 'plot_hist',
                        lambda path, values, label, **options: labels.update({path.rsplit('/', 1)[-1]: label}))
    monkeypatch.setattr(pcat_main._PCATMCMCCompat, 'plot_trac', lambda *args, **kwargs: None)

    pcat_main._plot_finl_lpdf_fallback(state, 'post')

    assert labels == {'lpritotl_hist': r'$\ln P(M)$', 'lliktotl_hist': r'$\ln P(D|M)$',
                      'lpostotl_hist': r'$\ln P(M|D)$'}


def test_final_probability_traces_allow_missing_true_posterior(tmp_path, monkeypatch):
    state = SimpleNamespace(pathpostfinl=str(tmp_path) + '/', typedata='simu',
                            true=SimpleNamespace(lpritotl=-2., lliktotl=-4.),
                            refr=SimpleNamespace(colr='red'),
                            listpostlpritotl=np.array([-2.]),
                            listpostlliktotl=np.array([-4.]),
                            listpostlpostotl=np.array([-6.]))
    overlays = {}
    monkeypatch.setattr(pcat_main, '_plot_mcmc_log_probabilities', lambda *args: None)
    monkeypatch.setattr(pcat_main._PCATMCMCCompat, 'plot_hist', lambda *args, **kwargs: None)
    monkeypatch.setattr(pcat_main._PCATMCMCCompat, 'plot_trac',
                        lambda path, values, label, **options: overlays.update(
                            {path.rsplit('/', 1)[-1]: options['listvarbdraw']}))

    pcat_main._plot_finl_lpdf_fallback(state, 'post')

    assert overlays == {'lpritotl_trac': [-2.], 'lliktotl_trac': [-4.], 'lpostotl_trac': []}


def test_final_probability_traces_do_not_invent_missing_truth_values(tmp_path, monkeypatch):
    state = SimpleNamespace(pathpostfinl=str(tmp_path) + '/', typedata='simu',
                            true=SimpleNamespace(), refr=SimpleNamespace(colr='red'),
                            listpostlpritotl=np.array([-2.]),
                            listpostlliktotl=np.array([-4.]),
                            listpostlpostotl=np.array([-6.]))
    overlays = []
    monkeypatch.setattr(pcat_main, '_plot_mcmc_log_probabilities', lambda *args: None)
    monkeypatch.setattr(pcat_main._PCATMCMCCompat, 'plot_hist', lambda *args, **kwargs: None)
    monkeypatch.setattr(pcat_main._PCATMCMCCompat, 'plot_trac',
                        lambda *args, **options: overlays.append(options['listvarbdraw']))

    pcat_main._plot_finl_lpdf_fallback(state, 'post')

    assert overlays == [[], [], []]
    assert vars(state.true) == {}


@pytest.mark.parametrize('scale, tick, expected', [('asnh', np.arcsinh(100.), 100.), ('logt', 2., 100.)])
def test_map_colorbar_labels_native_values(scale, tick, expected):
    figure, axis = pcat_main.plt.subplots()
    try:
        image = axis.imshow(np.array([[0., 1.], [2., 3.]]))
        state = SimpleNamespace(scalpara=SimpleNamespace(cntpdata=scale))
        colorbar = pcat_main.make_cbar(state, axis, image, 'cntpdata')
        assert float(colorbar.formatter(tick)) == pytest.approx(expected)
        assert 'native units' in colorbar.ax.get_ylabel()
    finally:
        pcat_main.plt.close(figure)


def test_native_angular_parameter_labels_use_radians():
    model = SimpleNamespace(namepara=SimpleNamespace(genr=['xpospop00000']),
                            labltotlpara=SimpleNamespace(xpospop00000='Position [arcsec]'))
    assert pcat_main._retr_parameter_label(model, 0) == 'Position [rad]'


def test_final_likelihood_map_uses_saved_samples_instead_of_zeros():
    samples = -np.arange(24., dtype=float).reshape(4, 2, 3, 1)
    state = SimpleNamespace(cntpdata=np.ones((2, 3, 1)), listpostllik=samples)
    actual = retr_fromgdat(state, None, 'pdfn', 'fitt', 'llik', 'post')
    np.testing.assert_array_equal(actual, samples.mean(axis=0))
    del state.listpostllik
    with pytest.raises(AttributeError, match='llik'):
        retr_fromgdat(state, None, 'pdfn', 'fitt', 'llik', 'post')


def test_saved_frame_replay_preserves_models_and_catalog_histograms(monkeypatch):
    model = np.arange(6.).reshape(1, 6, 1)
    snapshots = SimpleNamespace(listanimstate=[
        dict(cntrswep=sweep, boolburn=sweep == 0, cntpmodl=model + sweep,
             dictelem=[{'xpos': np.array([0.2, 0.8] if sweep == 0 else [0.2] * 5)}])
        for sweep in (0, 5)
    ])
    state = SimpleNamespace(boolplotelem=True, numbener=1, numbpixl=6,
                            indxener=[0], indxdqlt=[0],
                            fitt=SimpleNamespace(namepara=SimpleNamespace(genrelem=[['xpos']]),
                                                 labltotlpara=SimpleNamespace()),
                            blimpara=SimpleNamespace(xpos=np.array([0., 0.5, 1.])))
    maps, histograms = [], []
    monkeypatch.setattr(pcat_main, 'retr_llik_bind', lambda context, name, values: -values)
    monkeypatch.setattr(pcat_main, 'plot_scatcntp', lambda *args, **kwargs: None)
    monkeypatch.setattr(pcat_main, 'plot_genemaps',
                        lambda context, worker, *args, **kwargs: maps.append(worker.this.cntpmodl.copy()))
    monkeypatch.setattr(pcat_main, 'plot_gene',
                        lambda context, worker, *args, **kwargs: histograms.append(
                            (worker.this.histxpospop0.copy(), kwargs['limtydat'])))

    pcat_main._replot_animation_frames(state, snapshots, 'post')

    assert len(maps) == 8 and len(histograms) == 2
    np.testing.assert_array_equal(maps[0], model)
    np.testing.assert_array_equal(maps[-1], model + 5)
    np.testing.assert_array_equal(histograms[0][0], [1, 1])
    np.testing.assert_array_equal(histograms[1][0], [5, 0])
    assert histograms[0][1] == histograms[1][1] == [0., 5.25]
    np.testing.assert_array_equal(snapshots.listanimstate[0]['cntpmodl'], model)
    assert state.boolplotelem and not hasattr(state.fitt, 'this')


def test_saved_frame_replay_sets_nonzero_scale_for_empty_catalogs(monkeypatch):
    snapshots = SimpleNamespace(listanimstate=[
        dict(cntrswep=sweep, cntpmodl=np.ones((1, 1, 1)), dictelem=[{'xpos': np.array([])}])
        for sweep in (0, 5)
    ])
    state = SimpleNamespace(numbpixl=1, indxener=[0], indxdqlt=[0],
                            fitt=SimpleNamespace(namepara=SimpleNamespace(genrelem=[['xpos']]),
                                                 labltotlpara=SimpleNamespace()),
                            blimpara=SimpleNamespace(xpos=np.array([0., 0.5, 1.])))
    limits = []
    monkeypatch.setattr(pcat_main, 'retr_llik_bind', lambda context, name, values: -values)
    monkeypatch.setattr(pcat_main, 'plot_scatcntp', lambda *args, **kwargs: None)
    monkeypatch.setattr(pcat_main, 'plot_gene', lambda *args, **kwargs: limits.append(kwargs['limtydat']))

    pcat_main._replot_animation_frames(state, snapshots, 'post')

    assert limits == [[0., 1.], [0., 1.]]


@pytest.mark.parametrize('typehist', ['hist', 'histcorrreca'])
def test_native_histogram_draws_reference_and_optional_completeness(tmp_path, monkeypatch, typehist):
    state = SimpleNamespace(plotsize=4, fitt=SimpleNamespace(this=SimpleNamespace()),
                            bctrpara=SimpleNamespace(xpos=np.array([0.25, 0.75])),
                            blimpara=SimpleNamespace(xpos=np.array([0., 0.5, 1.])),
                            indxrefr=[0], refr=SimpleNamespace(labl='Reference', colr='blue'),
                            refrhistxpospop0=np.array([4., 3.]), alphhist=0.5, alphline=0.5,
                            true=SimpleNamespace(recaxpospop0=np.array([0.2, 0.4])),
                            lablsamp='Sample', lablparagenrscalfull='Model')
    captured = []
    monkeypatch.setattr(pcat_main, 'retr_fromgdat', lambda *args, **kwargs: np.array([1., 2.]))
    monkeypatch.setattr(pcat_main, 'retr_plotpath', lambda *args, **kwargs: str(tmp_path / 'hist.png'))
    monkeypatch.setattr(pcat_main, 'savefigr', lambda context, worker, figure, output: captured.append(figure))

    pcat_main.plot_gene(state, SimpleNamespace(), 'this', 'fitt', 'post', 'histxpospop0',
                        'bctrxpos', typehist=typehist, histodim=True, boolhistprio=False, limtxdat=[0., 1.],
                        limtydat=[0., 5.])

    assert len(captured) == 1
    axis = captured[0].axes[0]
    np.testing.assert_array_equal([patch.get_height() for patch in axis.patches], [1., 2., 4., 3.])
    assert len(axis.lines) == (1 if typehist == 'histcorrreca' else 0)
    if axis.lines:
        np.testing.assert_array_equal(axis.lines[0].get_ydata(), [2., 4.])
    assert axis.get_ylim() == (0., 5.)


@pytest.mark.parametrize('reference_type', ['catalog', 'line', 'line_small', 'shaded'])
def test_saved_frame_replay_keeps_reference_within_fixed_limits(tmp_path, monkeypatch, reference_type):
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    snapshots = SimpleNamespace(listanimstate=[
        dict(cntrswep=sweep, cntpmodl=np.ones((1, 1, 1)),
             dictelem=[{'flux': np.array([0.2] if sweep == 0 else [0.2] * 5)}])
        for sweep in (0, 5)
    ])
    state = SimpleNamespace(numbpixl=1, indxener=[0], indxdqlt=[0],
                            fitt=SimpleNamespace(namepara=SimpleNamespace(genrelem=[['flux']]),
                                                 labltotlpara=SimpleNamespace()),
                            plotsize=4, bctrpara=SimpleNamespace(flux=np.array([0.25, 0.75])),
                            blimpara=SimpleNamespace(flux=np.array([0., 0.5, 1.])),
                            indxrefr=[0] if reference_type == 'catalog' else [],
                            refr=SimpleNamespace(labl='Reference', colr='blue'),
                            alphhist=0.5, lablparagenrscalfull='Model')
    if reference_type == 'catalog':
        state.refrhistfluxpop0 = np.array([6., 4.])
    else:
        state.listprefhistfluxlabl = ['Reference']
        state.listprefhistfluxtype = ['shad' if reference_type == 'shaded' else 'line']
        values = np.array([0.25, 0.75])
        state.listprefhistfluxflux = [[values, values, values]] if reference_type == 'shaded' else [values]
        state.listprefhistfluxhist = [[np.array([3., 6.]), np.array([2., 4.]), np.array([5., 8.])]
                         if reference_type == 'shaded' else
                         np.array([-2., 3. if reference_type == 'line_small' else 8.])]
    figures = []
    monkeypatch.setattr(pcat_main, 'retr_llik_bind', lambda context, name, values: -values)
    monkeypatch.setattr(pcat_main, 'plot_scatcntp', lambda *args, **kwargs: None)
    monkeypatch.setattr(pcat_main, 'retr_fromgdat', lambda context, worker, *args, **kwargs: worker.this.histfluxpop0)
    monkeypatch.setattr(pcat_main, 'retr_plotpath', lambda *args, **kwargs: str(tmp_path / 'hist.png'))
    monkeypatch.setattr(pcat_main, 'savefigr', lambda context, worker, figure, output: figures.append(figure))

    pcat_main._replot_animation_frames(state, snapshots, 'post')

    assert len(figures) == 2
    axes = [figure.axes[0] for figure in figures]
    for figure in figures:
        canvas = FigureCanvasAgg(figure)
        canvas.draw()
        assert np.any(np.asarray(canvas.buffer_rgba())[:, :, :3] != 255)
    np.testing.assert_allclose(axes[0].get_ylim(), axes[1].get_ylim())
    expected_upper = {'catalog': 6., 'line': 8., 'line_small': 5., 'shaded': 8.}[reference_type]
    assert axes[0].get_ylim()[1] >= expected_upper
    if reference_type in ('line', 'line_small'):
        assert axes[0].get_ylim()[0] <= -2.
    assert max(patch.get_height() for patch in axes[1].containers[0]) == 5.


def test_condensed_catalog_clusters_persistent_sources():
    element_names = ["xpos", "ypos", "flux"]
    posterior_catalogs = [
        [
            {
                "xpos": np.array([0.0, 1.0]),
                "ypos": np.array([0.0, 1.0]),
                "flux": np.array([2.0, 4.0]),
            }
        ],
        [
            {
                "xpos": np.array([0.01, 1.01]),
                "ypos": np.array([0.0, 1.0]),
                "flux": np.array([2.2, 3.8]),
            }
        ],
        [
            {
                "xpos": np.array([-0.01, 0.99]),
                "ypos": np.array([0.0, 1.0]),
                "flux": np.array([1.8, 4.2]),
            }
        ],
    ]
    gdat = SimpleNamespace(
        fitt=SimpleNamespace(
            indxpopl=np.array([0]),
            numbparagenrelem=len(element_names),
            namepara=SimpleNamespace(genrelem=[element_names]),
        ),
        indxsamptotl=np.arange(3),
        numbsamptotl=3,
        listpostindxelemfull=[[[0, 1]], [[0, 1]], [[0, 1]]],
        listpostdictelem=posterior_catalogs,
        typeverb=0,
        functime=time.time,
        anglassc=0.1,
        dictglob={},
        blimpara=SimpleNamespace(),
    )

    retr_condcatl(gdat)

    assert gdat.numbstkscond == 2
    assert gdat.numbprvlhigh == 2
    assert gdat.prvl == pytest.approx([1.0, 1.0])
    assert [
        entry["xpos"][0] for entry in gdat.dictglob["poststkscond"]
    ] == pytest.approx([0.0, 1.0])


def test_spatial_count_histograms_are_disabled_for_spectroscopy():
    assert not _should_plot_spatial_count_histograms(SimpleNamespace(anlytype="spec"))
    assert _should_plot_spatial_count_histograms(SimpleNamespace(anlytype="imag"))


def test_fixed_population_count_does_not_require_sampled_count_index():
    model = SimpleNamespace(indxpara=SimpleNamespace(numbelem=np.array([], dtype=int)))
    state = SimpleNamespace(numbelempopl=np.array([2]))

    count, indices = _resolve_population_elements(
        model, state, 0, np.arange(8, dtype=float), [[0, 1]]
    )

    assert count == 2
    np.testing.assert_array_equal(indices, [0, 1])


def test_retr_fromgdat_rejects_missing_uncertainty_map():
    gdat = SimpleNamespace(
        cntpdata=np.ones((1, 2, 1)),
        numbener=1,
        fitt=SimpleNamespace(),
    )

    with pytest.raises(AttributeError, match="cntpmodl is unavailable"):
        retr_fromgdat(
            gdat,
            None,
            "pdfn",
            "fitt",
            "cntpmodl",
            "post",
            strgmome="errr",
            indxvarb=[slice(None), slice(None), 0],
        )


def test_retr_fromgdat_rejects_missing_posterior_model():
    gdat = SimpleNamespace(
        cntpdata=np.array([4.0, 9.0]),
        numbener=1,
        fitt=SimpleNamespace(),
    )

    with pytest.raises(AttributeError, match="cntpmodl is unavailable"):
        retr_fromgdat(gdat, None, "pdfn", "fitt", "cntpmodl", "post")


def test_count_scatter_skips_missing_optional_posterior_model(capsys, monkeypatch):
    monkeypatch.setenv("TDPY_VERBOSITY", "1")
    gdat = SimpleNamespace(
        cntpdata=np.ones((1, 2, 1)),
        numbener=1,
        fitt=SimpleNamespace(),
    )

    plot_scatcntp(gdat, None, "pdfn", "fitt", "post", 0)

    assert "skipping count scatter plot" in capsys.readouterr().out


@pytest.mark.parametrize("asymmetric", [False, True])
def test_spectral_count_plot_preserves_posterior_error_bounds(monkeypatch, asymmetric):
    captured = {}
    monkeypatch.setitem(pcat_main.plt.rcParams, "text.usetex", False)
    model = SimpleNamespace(colr="tab:blue", indxpopl=np.array([], dtype=int), typeelem=[])
    center = np.array([4.0, 5.0, 6.0])
    lower = np.array([0.2, 0.3, 0.4])
    upper = np.array([0.5, 0.6, 0.7]) if asymmetric else lower.copy()
    errors = np.stack((lower, upper))[:, :, None, None] if asymmetric else lower[:, None, None]
    state = SimpleNamespace(
        cntpdata=np.array([5.0, 6.0, 7.0])[:, None, None],
        pmeapostcntpmodl=center[:, None, None], errrpostcntpmodl=errors,
        numbener=3, numbpixl=1, typeexpr="fire", typedata="inpt",
        bctrpara=SimpleNamespace(ener=np.array([4e5, 7e5, 1e6])),
        lablener="E", strgenerunit="unit", fitt=model, plotsize=4,
    )
    original = errors.copy()
    monkeypatch.setattr(pcat_main, "retr_plotpath", lambda *args, **kwargs: "unused.png")
    monkeypatch.setattr(pcat_main, "savefigr", lambda gdat, gdatmodi, figure, path: captured.update(figure=figure))
    plot_scatcntp(state, None, "pdfn", "fitt", "post", 0)
    segments = captured["figure"].axes[0].containers[0].lines[2][0].get_segments()
    np.testing.assert_allclose(np.asarray(segments)[:, :, 1], np.column_stack((center - lower, center + upper)))
    np.testing.assert_array_equal(errors, original)


@pytest.mark.parametrize("profiles", [["flardav"], np.array(["flardav", "flarfred"])])
def test_flare_count_plot_preserves_time_coordinates(monkeypatch, profiles):
    captured = {}
    monkeypatch.setitem(pcat_main.plt.rcParams, "text.usetex", False)
    model = SimpleNamespace(colr="tab:blue", indxpopl=np.array([], dtype=int),
                            typeelem=[], spectype=profiles)
    times = np.array([1.0, 1.5, 2.0])
    counts = np.array([5.0, 6.0, 7.0])
    state = SimpleNamespace(
        cntpdata=counts[:, None, None], numbener=3, numbpixl=1,
        typeexpr="fire", typedata="inpt", bctrpara=SimpleNamespace(ener=times),
        lablener="E", strgenerunit="unit", fitt=model, plotsize=4,
    )
    model_state = SimpleNamespace(cntpmodl=np.array([4.0, 5.0, 6.0])[:, None, None])
    monkeypatch.setattr(pcat_main, "retr_plotpath", lambda *args, **kwargs: "unused.png")
    monkeypatch.setattr(pcat_main, "savefigr", lambda gdat, gdatmodi, figure, path: captured.update(figure=figure))
    plot_scatcntp(state, SimpleNamespace(this=model_state), "this", "fitt", "post", 0)
    axis = captured["figure"].axes[0]
    data = next(line for line in axis.lines if line.get_label() == "Data")
    assert axis.get_xlabel() == "Time"
    assert axis.get_ylabel() == "Counts per time bin"
    assert data.get_linestyle() == "None"
    np.testing.assert_array_equal(data.get_xdata(), times)
    np.testing.assert_array_equal(data.get_ydata(), counts)


def test_count_plot_uses_spectral_axis_and_line_centers(monkeypatch):
    captured = {}
    monkeypatch.setitem(pcat_main.plt.rcParams, "text.usetex", False)
    model = SimpleNamespace(
        colr="tab:blue",
        colrelem=["tab:orange"],
        indxpopl=np.array([0]),
        typeelem=["lghtlinevoig"],
    )
    gdat = SimpleNamespace(
        cntpdata=np.ones((3, 1, 1)),
        numbener=3,
        numbpixl=1,
        typeexpr="fire",
        typedata="simu",
        bctrpara=SimpleNamespace(ener=np.array([4.0e5, 7.0e5, 1.0e6])),
        refr=SimpleNamespace(dictelem=[{"elin": np.array([[4.5e5, 8.0e5]])}]),
        lablener="E",
        strgenerunit=r"$\mu$m$^{-1}$",
        fitt=model,
        plotsize=4,
    )
    model_state = SimpleNamespace(
        cntpmodl=np.array([[[0.8]], [[1.2]], [[0.9]]]),
        dictelem=[{"elin": np.array([5.0e5, 9.0e5])}],
    )
    gdatmodi = SimpleNamespace(this=model_state)
    monkeypatch.setattr(
        pcat_main, "retr_plotpath", lambda *args, **kwargs: "unused.png"
    )
    monkeypatch.setattr(
        pcat_main,
        "savefigr",
        lambda gdat, gdatmodi, figure, path: captured.update(figure=figure),
    )

    plot_scatcntp(gdat, gdatmodi, "this", "fitt", "post", 0)

    axis = captured["figure"].axes[0]
    assert axis.get_xlabel() == r"$1 / \lambda$ [$\mu$m$^{-1}$]"
    assert axis.get_ylabel() == "Counts per spectral bin"
    assert [line.get_label() for line in axis.lines].count("True line") == 1
    assert [line.get_label() for line in axis.lines].count("Fitted line") == 1
    assert [
        line.get_xdata()[0] for line in axis.lines if line.get_linestyle() == "--"
    ] == pytest.approx([0.45, 0.8])
    assert [
        line.get_xdata()[0] for line in axis.lines if line.get_linestyle() == ":"
    ] == pytest.approx([0.5, 0.9])


def test_generic_map_skips_missing_optional_posterior_product(capsys, monkeypatch):
    monkeypatch.setenv("TDPY_VERBOSITY", "1")
    gdat = SimpleNamespace(
        cntpdata=np.ones((1, 2, 1)),
        numbener=1,
        fitt=SimpleNamespace(),
    )

    plot_genemaps(gdat, None, "pdfn", "fitt", "post", "cntpresi")

    assert "skipping cntpresi map" in capsys.readouterr().out


def test_final_count_maps_request_posterior_median(monkeypatch):
    requested = {}

    def record_moment(*args, **kwargs):
        requested["moment"] = kwargs["strgmome"]
        raise RuntimeError("stop after checking map summary")

    monkeypatch.setattr(pcat_main, "retr_fromgdat", record_moment)
    gdat = SimpleNamespace(fitt=SimpleNamespace())

    with pytest.raises(RuntimeError, match="stop after checking"):
        plot_genemaps(gdat, None, "pdfn", "fitt", "post", "cntpresi")

    assert requested["moment"] == "medi"


@pytest.mark.parametrize('distribution', ['post', 'prio'])
@pytest.mark.parametrize('variable', ['cntpmodl', 'cntpresi'])
def test_final_map_reconstructs_missing_cached_medians(monkeypatch, distribution, variable):
    data = np.arange(12., dtype=float).reshape(2, 3, 2)
    state = SimpleNamespace(fitt=SimpleNamespace(), cntpdata=data)
    setattr(state, 'list' + distribution + 'cntpmodl', np.stack([data, data + 2., data + 19.]))
    original = pcat_main.retr_fromgdat

    def check_retrieval(*args, **kwargs):
        values = original(*args, **kwargs)
        expected = data + 2. if variable == 'cntpmodl' else np.full(data.shape, -2.)
        np.testing.assert_array_equal(values, expected)
        raise RuntimeError('verified cached median retrieval')

    monkeypatch.setattr(pcat_main, 'retr_fromgdat', check_retrieval)
    with pytest.raises(RuntimeError, match='verified cached median retrieval'):
        plot_genemaps(state, None, 'pdfn', 'fitt', distribution, variable)


def test_show_paragenrscalfull_accepts_empty_element_indices(capsys, monkeypatch):
    monkeypatch.setenv("TDPY_VERBOSITY", "1")
    model_state = SimpleNamespace(
        paragenrunitfull=np.array([0.5]),
        paragenrscalfull=np.array([0.5]),
    )
    model = SimpleNamespace(
        indxpara=SimpleNamespace(genrfull=np.array([0])),
        indxpopl=np.array([0]),
        indxparagenrelemsing=[np.array([], dtype=int)],
        numbpopl=1,
        namepara=SimpleNamespace(genr=["value"]),
        scalpara=SimpleNamespace(genr=["self"]),
        this=model_state,
    )
    gdat = SimpleNamespace(fitt=model, booldiag=False)

    show_paragenrscalfull(gdat, None)

    assert "value" in capsys.readouterr().out


def test_animation_frames_require_makeanim_and_plotfram():
    gdat = SimpleNamespace(makeanim=True, boolmakeplotfram=True)
    assert pcat_main.should_make_animation_frames(gdat)
    gdat.makeanim = False
    assert not pcat_main.should_make_animation_frames(gdat)
    gdat.makeanim = True
    gdat.boolmakeplotfram = False
    assert not pcat_main.should_make_animation_frames(gdat)


def test_output_path_does_not_insert_underscore_after_directory(tmp_path):
    from pcat.plotting import _output_path

    directory = str(tmp_path) + os.sep
    assert _output_path(directory, "daylan2021a_radius_posterior", "png") == tmp_path / "pcat_daylan2021a_radius_posterior.png"
    assert _output_path(str(tmp_path / "prefix"), "posterior", "png") == tmp_path / "pcat_prefix_posterior.png"


def test_pipeline_visual_paths_start_with_pcat_prefix(tmp_path):
    state = SimpleNamespace(pathinit=str(tmp_path / "init") + os.sep, typefileplot="png")

    assert pcat_main._PCATMCMCCompat._path_with_ext(str(tmp_path / "posterior"), "png") == (
        str(tmp_path / "pcat_posterior.png")
    )
    assert pcat_main.retr_plotpath(state, None, "post", "", "true", "model") == (
        str(tmp_path / "init" / "pcat_model.png")
    )


def test_proc_anim_uses_explicit_output_root(tmp_path, monkeypatch):
    captured = {}

    def fake_output_path(pathbase, run_name):
        captured["pathbase"] = pathbase
        captured["run_name"] = run_name
        return str(tmp_path) + "/"

    monkeypatch.setattr(pcat_main, "retr_pathoutpcnfg", fake_output_path)
    monkeypatch.setattr(
        pcat_main,
        "readfile",
        lambda path: SimpleNamespace(liststrgpdfn=[], liststrgfoldanim=[]),
    )
    monkeypatch.setattr(pcat_main, "open_narr", lambda path, mode: io.StringIO())

    pcat_main.proc_anim("demo", pathbase=tmp_path)

    assert captured == {"pathbase": tmp_path, "run_name": "demo"}


@pytest.mark.parametrize('frame_stem', ['sample', 'pcat_sample'])
def test_proc_anim_preserves_numeric_sweep_order(tmp_path, monkeypatch, frame_stem):
    from PIL import Image

    run_root = tmp_path / "pcat_runs" / "demo"
    output_path = run_root / "data" / "outp" / "demo"
    frame_path = run_root / "visuals" / "post" / "fram" / "maps"
    output_path.mkdir(parents=True)
    frame_path.mkdir(parents=True)
    Image.new("RGB", (2, 2), "blue").save(frame_path / f"{frame_stem}_swep000000010.png")
    Image.new("RGB", (2, 2), "red").save(frame_path / f"{frame_stem}_swep000000002.png")
    legacy_animation = run_root / "visuals" / "post" / "anim" / "maps" / "sample.gif"
    legacy_animation.parent.mkdir(parents=True)
    legacy_animation.write_bytes(b'older animation')

    monkeypatch.setattr(
        pcat_main,
        "retr_pathoutpcnfg",
        lambda pathbase, run_name: str(output_path) + "/",
    )
    monkeypatch.setattr(
        pcat_main,
        "readfile",
        lambda path: SimpleNamespace(
            liststrgpdfn=["post"],
            pathbase=str(tmp_path),
            pathvisu=str(run_root / "visuals") + "/",
            typefileplot="png",
        ),
    )

    pcat_main.proc_anim("demo", pathbase=tmp_path)

    animation_path = run_root / "visuals" / "post" / "anim" / "maps" / "pcat_sample.gif"
    assert legacy_animation.read_bytes() == b'older animation'
    with Image.open(animation_path) as animation:
        assert animation.n_frames == 2
        animation.seek(0)
        assert animation.convert("RGB").getpixel((0, 0)) == (255, 0, 0)
        animation.seek(1)
        assert animation.convert("RGB").getpixel((0, 0)) == (0, 0, 255)

    assert not frame_path.exists()


@pytest.mark.parametrize('existing', ['matching', 'different', 'corrupt'])
def test_proc_anim_existing_animation_requires_matching_frames(tmp_path, monkeypatch, existing):
    from PIL import Image

    run_root = tmp_path / "pcat_runs" / "demo"
    output_path = run_root / "data" / "outp" / "demo"
    frame_path = run_root / "visuals" / "post" / "fram" / "maps"
    animation_path = run_root / "visuals" / "post" / "anim" / "maps" / "pcat_sample.gif"
    output_path.mkdir(parents=True)
    frame_path.mkdir(parents=True)
    animation_path.parent.mkdir(parents=True)
    Image.new("RGB", (2, 2), "red").save(frame_path / "sample_swep000000001.png")
    Image.new("RGB", (2, 2), "blue").save(frame_path / "sample_swep000000002.png")
    if existing == 'matching':
        Image.new('RGB', (2, 2), 'red').save(
            animation_path, save_all=True, append_images=[Image.new('RGB', (2, 2), 'blue')], duration=200, loop=0)
    elif existing == 'different':
        Image.new('RGB', (2, 2), 'green').save(
            animation_path, save_all=True, append_images=[Image.new('RGB', (2, 2), 'blue')], duration=200, loop=0)
    else:
        animation_path.write_bytes(b'not a GIF')
    original = animation_path.read_bytes()

    monkeypatch.setattr(pcat_main, "retr_pathoutpcnfg", lambda pathbase, run_name: str(output_path) + "/")
    monkeypatch.setattr(pcat_main, "readfile", lambda path: SimpleNamespace(
        liststrgpdfn=["post"], pathbase=str(tmp_path),
        pathvisu=str(run_root / "visuals") + "/", typefileplot="png",
    ))

    pcat_main.proc_anim("demo", pathbase=tmp_path)

    assert animation_path.read_bytes() == original
    if existing == 'matching':
        assert not frame_path.exists()
    else:
        assert len(list(frame_path.glob('sample_swep*.png'))) == 2


def test_proc_anim_preserves_frames_when_no_animation_is_generated(tmp_path, monkeypatch):
    from PIL import Image

    run_root = tmp_path / "pcat_runs" / "demo"
    output_path = run_root / "data" / "outp" / "demo"
    frame_path = run_root / "visuals" / "post" / "fram" / "maps"
    output_path.mkdir(parents=True)
    frame_path.mkdir(parents=True)
    frame = frame_path / "sample_swep000000001.png"
    Image.new("RGB", (2, 2), "red").save(frame)
    monkeypatch.setattr(pcat_main, "retr_pathoutpcnfg", lambda pathbase, run_name: str(output_path) + "/")
    monkeypatch.setattr(pcat_main, "readfile", lambda path: SimpleNamespace(
        liststrgpdfn=["post"], pathbase=str(tmp_path), makeanim=False,
        pathvisu=str(run_root / "visuals") + "/", typefileplot="png",
    ))

    pcat_main.proc_anim("demo", pathbase=tmp_path)

    assert frame.is_file()
    assert not (run_root / "visuals" / "post" / "anim" / "maps" / "pcat_sample.gif").exists()


def test_proc_anim_preserves_frames_when_proposal_activity_is_empty(tmp_path, monkeypatch):
    from PIL import Image

    run_root = tmp_path / "pcat_runs" / "demo"
    output_path = run_root / "data" / "outp" / "demo"
    frame_path = run_root / "visuals" / "post" / "fram"
    output_path.mkdir(parents=True)
    frame_path.mkdir(parents=True)
    frame = frame_path / "sample_swep000000001.png"
    Image.new("RGB", (2, 2), "red").save(frame)
    (output_path / "gdatfinlpost.p").touch()
    (output_path / "gdatfinlpost.h5").touch()
    initial = SimpleNamespace(liststrgpdfn=["post"], typefileplot="png", numbburn=0)
    posterior = SimpleNamespace(listpostindxproptype=[], listpostboolpropaccp=[], lablproptype=["Birth"])
    monkeypatch.setattr(pcat_main, "retr_pathoutpcnfg", lambda pathbase, run_name: str(output_path) + "/")
    monkeypatch.setattr(pcat_main, "retr_pathplotcnfg", lambda pathbase, run_name: str(run_root / "visuals") + "/")
    monkeypatch.setattr(pcat_main, "readfile", lambda path: initial if path.endswith("gdatinit") else posterior)

    pcat_main.proc_anim("demo", pathbase=tmp_path)

    assert frame.is_file()
    assert not (run_root / "visuals" / "post" / "anim" / "pcat_proposal_activity.gif").exists()


def test_proc_anim_preserves_unassembled_frames_and_other_files(tmp_path, monkeypatch):
    from PIL import Image

    run_root = tmp_path / "pcat_runs" / "demo"
    output_path = run_root / "data" / "outp" / "demo"
    frame_path = run_root / "visuals" / "post" / "fram" / "maps"
    output_path.mkdir(parents=True)
    frame_path.mkdir(parents=True)
    for sweep, color in [(1, "red"), (2, "blue")]:
        Image.new("RGB", (2, 2), color).save(frame_path / f"sample_swep{sweep:09d}.png")
    orphan = frame_path / "other_swep000000001.png"
    Image.new("RGB", (2, 2), "green").save(orphan)
    other_file = frame_path / "notes.txt"
    other_file.write_text("keep")
    monkeypatch.setattr(pcat_main, "retr_pathoutpcnfg", lambda pathbase, run_name: str(output_path) + "/")
    monkeypatch.setattr(pcat_main, "readfile", lambda path: SimpleNamespace(
        liststrgpdfn=["post"], pathbase=str(tmp_path),
        pathvisu=str(run_root / "visuals") + "/", typefileplot="png",
    ))

    pcat_main.proc_anim("demo", pathbase=tmp_path)

    assert (run_root / "visuals" / "post" / "anim" / "maps" / "pcat_sample.gif").is_file()
    assert not list(frame_path.glob("sample_swep*.png"))
    assert orphan.is_file()
    assert other_file.read_text() == "keep"


def test_proc_anim_preserves_frames_when_gif_write_fails(tmp_path, monkeypatch):
    from PIL import Image

    run_root = tmp_path / "pcat_runs" / "demo"
    output_path = run_root / "data" / "outp" / "demo"
    frame_path = run_root / "visuals" / "post" / "fram" / "maps"
    output_path.mkdir(parents=True)
    frame_path.mkdir(parents=True)
    frames = [frame_path / f"sample_swep{sweep:09d}.png" for sweep in (1, 2)]
    for frame, color in zip(frames, ("red", "blue")):
        Image.new("RGB", (2, 2), color).save(frame)
    monkeypatch.setattr(pcat_main, "retr_pathoutpcnfg", lambda pathbase, run_name: str(output_path) + "/")
    monkeypatch.setattr(pcat_main, "readfile", lambda path: SimpleNamespace(
        liststrgpdfn=["post"], pathbase=str(tmp_path),
        pathvisu=str(run_root / "visuals") + "/", typefileplot="png",
    ))
    def fail_save(*args, **kwargs):
        raise OSError("simulated GIF write failure")
    monkeypatch.setattr(Image.Image, "save", fail_save)

    with pytest.raises(OSError, match="simulated GIF write failure"):
        pcat_main.proc_anim("demo", pathbase=tmp_path)

    assert all(frame.is_file() for frame in frames)


def test_proc_anim_separates_posterior_states_from_all_proposals(tmp_path, monkeypatch):
    from PIL import Image

    run_root = tmp_path / "pcat_runs" / "demo"
    output_path = run_root / "data" / "outp" / "demo"
    frame_path = run_root / "visuals" / "post" / "fram"
    output_path.mkdir(parents=True)
    frame_path.mkdir(parents=True)
    for sweep in range(5):
        color = (sweep * 40, 0, 0)
        Image.new("RGB", (4, 4), color).save(
            frame_path / f"thiscntpmodl_swep{sweep:09d}.png"
        )
        Image.new("RGB", (4, 4), color).save(
            frame_path / f"proposal_candidates_swep{sweep:09d}.png"
        )
    (output_path / "gdatfinlpost.p").touch()
    (output_path / "gdatfinlpost.h5").touch()
    animation_root = run_root / "visuals" / "post" / "anim"
    animation_root.mkdir(parents=True)
    legacy_paths = [animation_root / name for name in ("proposal_sequence.gif", "proposal_activity.gif")]
    for path in legacy_paths:
        path.write_bytes(b'older animation')

    posterior = SimpleNamespace(
        listpostindxproptype=np.arange(5),
        listpostboolpropaccp=np.array([True, False, True, False, True]),
        lablproptype=["Within", "Birth", "Death", "Split", "Merge"],
    )
    monkeypatch.setattr(
        pcat_main,
        "retr_pathoutpcnfg",
        lambda pathbase, run_name: str(output_path) + "/",
    )
    monkeypatch.setattr(
        pcat_main,
        "retr_pathplotcnfg",
        lambda pathbase, run_name: str(run_root / "visuals") + "/",
    )
    monkeypatch.setattr(
        pcat_main,
        "readfile",
        lambda path: (
            SimpleNamespace(
                liststrgpdfn=["post"],
                liststrgfoldanim=[],
                typefileplot="png",
                numbburn=2,
            )
            if path.endswith("gdatinit")
            else posterior
        ),
    )
    monkeypatch.setattr(pcat_main, "open_narr", lambda path, mode: io.StringIO())

    pcat_main.proc_anim("demo", pathbase=tmp_path)

    assert all(path.read_bytes() == b'older animation' for path in legacy_paths)
    with Image.open(animation_root / "pcat_proposal_sequence.gif") as animation:
        assert animation.n_frames == 3
    with Image.open(animation_root / "pcat_proposal_candidates.gif") as animation:
        assert animation.n_frames == 5
    with Image.open(animation_root / "pcat_proposal_activity.gif") as animation:
        assert animation.n_frames >= 2


@pytest.mark.parametrize("typeexpr", ["chan", "ferm", "fire", "gmix", "HST_WFC3_IR"])
def test_sample_routes_image_experiments_through_image_initialization(
    typeexpr, monkeypatch
):
    captured = {}

    def fake_init_image(**configuration):
        captured["image"] = configuration
        return SimpleNamespace(typeexpr=typeexpr)

    monkeypatch.setattr(pcat_main, "init_image", fake_init_image)
    monkeypatch.setattr(pcat_main, "init", lambda configuration: configuration)

    result = pcat_main.sample(typeexpr=typeexpr)

    assert captured["image"]["typeexpr"] == typeexpr
    assert result == {"typeexpr": typeexpr}
