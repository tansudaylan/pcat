from types import SimpleNamespace

import numpy as np
import pytest

from pcat.psf import CubicSubpixelPSF, FieldDependentPSF, psf_poly_fit


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('masked', [False, True])
@pytest.mark.parametrize('degrees_of_freedom', [0, 1, 3])
def test_reduced_chi_squared_reuses_variance_weighted_sum(dtype, masked, degrees_of_freedom):
	import ast
	from pathlib import Path
	from unittest.mock import Mock
	from pcat import main
	from tdpy.statistics import sum_squared_residuals_over_variance

	source = Path(main.__file__)
	print(f'Reading from {source}...')
	tree = ast.parse(source.read_text())
	statement = next(node for node in ast.walk(tree) if isinstance(node, ast.Assign)
	                 and any(isinstance(target, ast.Name) and target.id == 'chi2doff' for target in node.targets))
	residual = np.array([-.7, .1, 1.1], dtype=dtype)
	variance = np.array([.1, .2, .3], dtype=dtype)
	if masked:
		residual = np.ma.array(residual, mask=[False, True, False])
	residual_before, variance_before = residual.copy(), variance.copy()
	expected = np.sum(residual**2 / variance) / max(degrees_of_freedom, 1)
	assert main.sum_squared_residuals_over_variance is sum_squared_residuals_over_variance
	shared = Mock(wraps=sum_squared_residuals_over_variance)
	namespace = dict(cntp={'resi': residual}, gdat=SimpleNamespace(varidata=variance),
	                 numbdoff=degrees_of_freedom, sum_squared_residuals_over_variance=shared)
	exec(compile(ast.Module(body=[statement], type_ignores=[]), str(source), 'exec'), namespace)
	np.testing.assert_equal(namespace['chi2doff'], expected)
	assert type(namespace['chi2doff']) is type(expected)
	assert shared.call_args.args[0] is residual and shared.call_args.args[1] is variance
	shared.assert_called_once()
	np.testing.assert_equal(residual, residual_before)
	np.testing.assert_equal(variance, variance_before)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('masked', [False, True])
def test_diffuse_prior_reuses_shared_sum_of_squares(dtype, masked):
	import ast
	from pathlib import Path
	from unittest.mock import Mock
	from pcat import main
	from tdpy.statistics import sum_of_squares

	source = Path(main.__file__)
	print(f'Reading from {source}...')
	tree = ast.parse(source.read_text())
	statement = next(node for node in ast.walk(tree) if isinstance(node, ast.AugAssign)
	                 and isinstance(node.target, ast.Name) and node.target.id == 'lpridiff')
	actual_values = np.arange(12, dtype=dtype).reshape(2, 3, 2)
	prior_values = actual_values * dtype(0.3)
	if masked:
		actual_values = np.ma.array(actual_values, mask=False)
		actual_values.mask[1, 1, 0] = True
	residual = actual_values[1, :, 0] - prior_values[1, :, 0]
	expected = 2.0 + -0.5 * np.sum(residual**2)
	assert main.sum_of_squares is sum_of_squares
	shared = Mock(wraps=main.sum_of_squares)
	namespace = dict(lpridiff=2.0, sum_of_squares=shared, psecodimdatapnts=actual_values,
	                 psecodimdatapntsprio=prior_values, i=1, m=0)
	exec(compile(ast.Module(body=[statement], type_ignores=[]), str(source), 'exec'), namespace)
	assert type(namespace['lpridiff']) is type(expected)
	np.testing.assert_equal(namespace['lpridiff'], expected)
	np.testing.assert_equal(shared.call_args.args[0], residual)
	shared.assert_called_once()


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('scalar', [False, True])
def test_cartesian_distances_reuse_tdpy_radius_without_changing_results(dtype, scalar, monkeypatch):
	from unittest.mock import Mock
	from pcat import main
	import tdpy

	x_grid = np.array([-.5, 0., 1.], dtype=dtype)
	y_grid = np.array([1., -.5, .25], dtype=dtype)
	x_position, y_position = dtype(.2), dtype(-.3)
	indices = np.array([2, 0])
	state = SimpleNamespace(typepixl='cart', xposgrid=x_grid, yposgrid=y_grid)
	assert main.retr_gang is tdpy.retr_gang
	shared = Mock(wraps=tdpy.retr_gang)
	monkeypatch.setattr(main, 'retr_gang', shared)
	actual_grid = main.retr_angldistunit(state, x_position, y_position, indices)
	expected_grid = np.sqrt((x_position - x_grid[indices])**2 + (y_position - y_grid[indices])**2)
	np.testing.assert_array_equal(actual_grid, expected_grid)
	assert actual_grid.dtype == expected_grid.dtype
	shared.assert_called_once()
	shared.reset_mock()
	x_other, y_other = (x_grid[0], y_grid[0]) if scalar else (x_grid, y_grid)
	actual_pair = main.retr_angldist(state, x_position, y_position, x_other, y_other)
	expected_pair = np.sqrt((x_position - x_other)**2 + (y_position - y_other)**2)
	np.testing.assert_array_equal(actual_pair, expected_pair)
	assert type(actual_pair) is type(expected_pair)
	assert actual_pair.dtype == expected_pair.dtype
	shared.assert_called_once()


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_sersic_profile_uses_shared_radius_after_rotation(dtype, monkeypatch):
	from unittest.mock import Mock
	from pcat import main

	x_grid = np.array([-.5, 0., .5], dtype=dtype)
	y_grid = np.array([.4, -.1, .2], dtype=dtype)
	xpos, ypos, ellipticity, angle = .1, -.2, .3, .4
	x_rotated = (1. - ellipticity) * (np.cos(angle) * (x_grid - xpos) - np.sin(angle) * (y_grid - ypos))
	y_rotated = np.sin(angle) * (x_grid - xpos) + np.cos(angle) * (y_grid - ypos)
	expected_radius = np.sqrt(x_rotated**2 + y_rotated**2)
	shared = Mock(wraps=main.retr_gang)
	normalize = Mock(side_effect=lambda radius, size: radius)
	monkeypatch.setattr(main, 'retr_gang', shared)
	monkeypatch.setattr(main, 'retr_sbrtsersnorm', normalize)
	actual = main.retr_sbrtsers(SimpleNamespace(typesers='vauc'), x_grid, y_grid, xpos, ypos,
	                            np.array([2.]), .4, ellipticity, angle)
	np.testing.assert_array_equal(actual, 2. * expected_radius[None, :, None])
	assert actual.dtype == (2. * expected_radius[None, :, None]).dtype
	shared.assert_called_once()
	np.testing.assert_array_equal(normalize.call_args.args[0], expected_radius)


@pytest.mark.parametrize('case', ['increasing', 'duplicate', 'descending', 'nan'])
def test_field_dependent_psf_reuses_nonpositive_step_check(case, monkeypatch):
	from unittest.mock import Mock
	import pcat.psf as psf
	from tdpy.statistics import has_nonpositive_adjacent_difference

	axis = np.array([0., 2.])
	if case == 'duplicate':
		axis[1] = axis[0]
	elif case == 'descending':
		axis = axis[::-1].copy()
	elif case == 'nan':
		axis[1] = np.nan
	original = axis.copy()
	other = np.array([0., 2.])
	values = np.ones((2, 2, 2, 2, 1, 1))
	assert psf.has_nonpositive_adjacent_difference is has_nonpositive_adjacent_difference
	monkeypatch.setattr(psf, 'has_nonpositive_adjacent_difference',
	                    lambda samples: np.any(np.diff(samples) <= 0))
	if case == 'increasing':
		expected = psf.FieldDependentPSF(axis, other, other, other, values).evaluate(1., 1., [1.], [1.])
	else:
		with pytest.raises(ValueError) as expected_error:
			psf.FieldDependentPSF(axis, other, other, other, values)
	shared = Mock(wraps=has_nonpositive_adjacent_difference)
	monkeypatch.setattr(psf, 'has_nonpositive_adjacent_difference', shared)
	if case == 'increasing':
		actual = psf.FieldDependentPSF(axis, other, other, other, values).evaluate(1., 1., [1.], [1.])
		np.testing.assert_array_equal(actual, expected)
	else:
		with pytest.raises(ValueError) as actual_error:
			psf.FieldDependentPSF(axis, other, other, other, values)
		assert str(actual_error.value) == str(expected_error.value)
	assert shared.call_count == (4 if case == 'increasing' else 0 if case == 'nan' else 1)
	np.testing.assert_equal(axis, original)


def test_field_dependent_psf_interpolates_detector_position_and_offset():
	field_x = np.array([0., 2.])
	field_y = np.array([0., 4.])
	offset_x = np.array([-1., 1.])
	offset_y = np.array([-2., 2.])
	grid = np.meshgrid(field_x, field_y, offset_x, offset_y, indexing='ij')
	values = (10. + grid[0] + 2. * grid[1] + 3. * grid[2] + grid[3])[..., None, None]
	model = FieldDependentPSF(field_x, field_y, offset_x, offset_y, values)
	actual = model.evaluate(1., 2., np.array([-0.5, 0.5, 2.]), np.array([-1., 1., 0.]))
	np.testing.assert_allclose(actual, np.array([[[12.5], [17.5], [0.]]]))
	values[...] = 0.
	np.testing.assert_allclose(model.evaluate(1., 2., np.array([-0.5]), np.array([-1.])), [[[12.5]]])
	with pytest.raises(ValueError, match='field grid'):
		model.evaluate(3., 2., np.array([0.]), np.array([0.]))


def test_point_source_pipeline_uses_field_dependent_psf():
	from pcat.main import retr_sbrtpnts

	field = np.array([0., 2.])
	offsets = np.array([-1., 1.])
	grid = np.meshgrid(field, field, offsets, offsets, indexing='ij')
	values = (5. + grid[0] + grid[1] + grid[2] + grid[3])[..., None, None]
	model = FieldDependentPSF(field, field, offsets, offsets, values)
	state = SimpleNamespace(typepixl='cart', kernevaltype='ulip',
	                        xposgrid=np.array([0., 1., 2.]), yposgrid=np.array([1., 1., 1.]))
	actual = retr_sbrtpnts(state, 1., 1., np.array([2.]), model, np.arange(3))
	np.testing.assert_allclose(actual, np.array([[[12.], [14.], [16.]]]))
	state.typepixl = 'heal'
	with pytest.raises(ValueError, match='Cartesian'):
		retr_sbrtpnts(state, 1., 1., np.array([2.]), model, np.arange(3))


def test_field_dependent_psf_uses_all_pixels_for_local_sources(monkeypatch):
	from pcat import main

	axis = np.array([0., 2.])
	profile = FieldDependentPSF(axis, axis, axis, axis, np.ones((2, 2, 2, 2, 1, 1)))
	model = SimpleNamespace(field_psf=profile, boolelempsfn=np.array([True]),
	                        typeelemspateval=['locl'], nameparagenrelemampl=['flux'])
	state = SimpleNamespace(fitt=model, indxpixl=np.arange(5))
	monkeypatch.setattr(main, 'retr_indxpixl', lambda *args: pytest.fail('A radial proximity cut was used'))
	sources = [{'xpos': np.array([0.5, 1.5]), 'ypos': np.array([1., 1.]), 'flux': np.array([2., 3.])}]
	pixel_lists, combined = main.retr_indxpixlelemconc(state, 'fitt', sources, 0)
	assert len(pixel_lists) == 2
	for pixels in pixel_lists:
		np.testing.assert_array_equal(pixels, state.indxpixl)
	np.testing.assert_array_equal(combined, state.indxpixl)


@pytest.mark.parametrize('bad_value', [np.nan, np.inf, -0.1, 2.1, np.ma.masked, 1.0 + 0j])
def test_field_dependent_psf_rejects_invalid_field_position(bad_value):
	axis = np.array([0., 2.])
	model = FieldDependentPSF(axis, axis, axis, axis, np.ones((2, 2, 2, 2, 1, 1)))
	with pytest.raises(ValueError):
		model.evaluate(bad_value, 1., np.array([1.]), np.array([1.]))


@pytest.mark.parametrize('bad_values', [
	np.zeros((2, 2, 2, 2)),
	np.full((2, 2, 2, 2, 1, 1), -1.),
	np.full((2, 2, 2, 2, 1, 1), np.nan),
	np.ones((2, 2, 2, 2, 1, 1), dtype=complex),
	np.ma.array(np.ones((2, 2, 2, 2, 1, 1)), mask=True),
])
def test_field_dependent_psf_rejects_invalid_samples(bad_values):
	axis = np.array([0., 2.])
	with pytest.raises(ValueError):
		FieldDependentPSF(axis, axis, axis, axis, bad_values)


def test_field_dependent_psf_preserves_energy_quality_and_pickle():
	import pickle

	axis = np.array([0., 2.])
	values = np.broadcast_to(np.array([[1., 2.], [3., 4.]]), (2, 2, 2, 2, 2, 2)).copy()
	model = FieldDependentPSF(axis, axis, axis, axis, values)
	restored = pickle.loads(pickle.dumps(model))
	expected = np.array([[[1., 2.], [1., 2.]], [[3., 4.], [3., 4.]]])
	np.testing.assert_allclose(restored.evaluate(1., 1., np.array([0., 2.]), np.array([1., 1.])), expected)


@pytest.mark.parametrize('scale', [1.0, 0.1, 0.43])
@pytest.mark.parametrize('masked', [False, True])
def test_approximate_gaussian_width_preserves_original_arithmetic(scale, masked, monkeypatch):
	from unittest.mock import Mock
	import pcat.psf as psf
	from tdpy.numerics import rounded_gaussian_fwhm_sigma_ratio

	assert psf.rounded_gaussian_fwhm_sigma_ratio is rounded_gaussian_fwhm_sigma_ratio
	shared = Mock(wraps=rounded_gaussian_fwhm_sigma_ratio)
	pixel_width = Mock(wraps=psf.gaussian_sigma_in_pixels)
	monkeypatch.setattr(psf, 'rounded_gaussian_fwhm_sigma_ratio', shared)
	monkeypatch.setattr(psf, 'gaussian_sigma_in_pixels', pixel_width)

	widths = np.array([0.0, 0.08, 1.35, 1.45])
	if masked:
		widths = np.ma.array(widths, mask=[False, True, False, False])
	actual = psf._gaussian_sigma_approx(widths, scale)
	expected = widths / (2.355 * scale)
	np.testing.assert_array_equal(np.ma.getdata(actual), np.ma.getdata(expected))
	np.testing.assert_array_equal(np.ma.getmaskarray(actual), np.ma.getmaskarray(expected))
	assert psf._gaussian_sigma_approx(0.7) == 0.7 / 2.355
	assert shared.call_count == 2
	assert pixel_width.call_count == 2
	assert pixel_width.call_args_list[0].kwargs == {'fwhm_sigma_ratio': 2.355, 'combine_denominator': True}


def test_approximate_gaussian_width_uses_tdpy():
	import subprocess
	import sys

	code = '''
import numpy as np
import tdpy.numerics
import tdpy.util
assert callable(tdpy.numerics.rounded_gaussian_fwhm_sigma_ratio)
assert callable(tdpy.numerics.gaussian_sigma_in_pixels)
from pcat.psf import _gaussian_sigma_approx
width = np.array([0., .08, 1.35], dtype=np.float32)
expected = width / (2.355 * 0.43)
actual = _gaussian_sigma_approx(width, 0.43)
np.testing.assert_array_equal(actual, expected)
assert actual.dtype == expected.dtype
'''
	result = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True)
	assert result.returncode == 0, result.stderr


@pytest.mark.parametrize('angle_factor', [0.1, 0.43, 1.0])
def test_sdss_psf_widths_preserve_separate_pixel_scale_division(angle_factor):
	from pcat.main import retr_psfpsdss

	model = SimpleNamespace()
	retr_psfpsdss(SimpleNamespace(anglfact=angle_factor), model)
	fwhm = np.array([1.35, 1.25, 1.20, 1.30, 1.45])  # [arcsec]
	np.testing.assert_array_equal(model.psfpexpr, fwhm / 2.355 / angle_factor)


def test_cubic_subpixel_evaluation_matches_normalized_psf_and_deepcopy():
	from copy import deepcopy
	from pcat.main import PointSpreadFunction

	grid_x, grid_y = np.meshgrid(np.arange(-4., 5.), np.arange(-4., 5.), indexing='ij')
	state = SimpleNamespace(numbener=2, numbdqlt=1, typeexpr='test')
	profile = PointSpreadFunction(state, [1.5, 2.0], 'singgaus')
	model = CubicSubpixelPSF(profile, grid_x.ravel(), grid_y.ravel(), 1.)
	indices = np.arange(grid_x.size)
	for xpos, ypos in ((0., 0.), (0.37, -0.29), (-0.49, 0.49), (12., 13.), (1e20, -1e20)):
		expected = profile(np.hypot(grid_x.ravel() - xpos, grid_y.ravel() - ypos))
		actual = model.evaluate(xpos, ypos, indices)
		np.testing.assert_allclose(actual, expected, rtol=0, atol=2e-4)
		assert np.all(actual >= 0)
		assert actual.shape == (2, grid_x.size, 1)
	assert deepcopy(model) is model
	np.testing.assert_array_equal(model(np.array([0., 1., 2.])), profile(np.array([0., 1., 2.])))
	np.testing.assert_allclose(model.evaluate(0.1, 0.2, indices[::3]),
	                           model.evaluate(0.1, 0.2, indices)[:, ::3, :])


@pytest.mark.parametrize('fallback', ['direct_cells', 'distant_source'])
def test_cubic_subpixel_fallbacks_share_direct_profile(fallback, monkeypatch):
	from unittest.mock import Mock

	grid_x, grid_y = np.meshgrid(np.arange(-1., 2.), np.arange(-1., 2.), indexing='ij')
	def profile(distances):
		return np.exp(-distances**2)[None, :, None]
	model = CubicSubpixelPSF(profile, grid_x.ravel(), grid_y.ravel(), 1.)
	indices = np.array([8, 2, 2, 0])
	xpos, ypos = (0.2, -0.1) if fallback == 'direct_cells' else (1e20, -1e20)
	if fallback == 'direct_cells':
		model._direct_cells = np.ones_like(model._direct_cells, dtype=bool)
	expected = profile(np.hypot(grid_x.ravel()[indices] - xpos, grid_y.ravel()[indices] - ypos))
	shared = Mock(wraps=model._evaluate_direct)
	monkeypatch.setattr(model, '_evaluate_direct', shared)
	actual = model.evaluate(xpos, ypos, indices)
	np.testing.assert_array_equal(actual, expected)
	shared.assert_called_once()
	assert shared.call_args.args[:2] == (xpos, ypos)
	np.testing.assert_array_equal(shared.call_args.args[2], indices)


def test_cubic_subpixel_rejects_irregular_coordinates():
	with pytest.raises(ValueError, match='lattice'):
		CubicSubpixelPSF(None, [0., 1.1], [0., 1.], 1.)


@pytest.mark.parametrize('field', ['coordinates', 'pixel_size', 'tolerance', 'callback', 'position'])
@pytest.mark.parametrize('kind', ['masked', 'complex'])
def test_cubic_subpixel_rejects_masked_or_complex_inputs(field, kind):
	bad_scalar = np.ma.masked if kind == 'masked' else 1.0 + 0j
	bad_vector = np.ma.array([0.0], mask=True) if kind == 'masked' else np.array([0j])

	def profile(distances):
		values = np.exp(-distances**2)[None, :, None]
		if field == 'callback':
			return np.ma.array(values, mask=True) if kind == 'masked' else values.astype(complex)
		return values

	arguments = dict(
		profile=profile, x_coordinates=bad_vector if field == 'coordinates' else [0.0],
		y_coordinates=[0.0], pixel_size=bad_scalar if field == 'pixel_size' else 1.0,
		relative_tolerance=bad_scalar if field == 'tolerance' else 1e-3,
	)
	with pytest.raises(ValueError):
		model = CubicSubpixelPSF(**arguments)
		if field == 'position':
			model.evaluate(bad_scalar, 0.0, np.array([0]))


@pytest.mark.parametrize('width', [0.1, 0.5, 2.0])
def test_cubic_subpixel_preserves_flux_continuity_and_serialization(width):
	import pickle
	from pcat.main import PointSpreadFunction

	grid_x, grid_y = np.meshgrid(np.arange(-5., 6.), np.arange(-5., 6.), indexing='ij')
	profile = PointSpreadFunction(SimpleNamespace(numbener=1, numbdqlt=1, typeexpr='test'), [width], 'singgaus')
	model = CubicSubpixelPSF(profile, grid_x.ravel(), grid_y.ravel(), 1.)
	restored = pickle.loads(pickle.dumps(model))
	indices = np.arange(grid_x.size)
	peak = profile(np.array([0.])).max()
	for xpos in (0.499999, 0.500001, -0.499999, -0.500001):
		expected = profile(np.hypot(grid_x.ravel() - xpos, grid_y.ravel() - 0.17))
		actual = model.evaluate(xpos, 0.17, indices)
		np.testing.assert_allclose(actual, expected, rtol=0, atol=1.1e-3 * peak)
		assert abs(actual.sum() - expected.sum()) < 2e-3 * max(expected.sum(), peak)
		np.testing.assert_array_equal(restored.evaluate(xpos, 0.17, indices), actual)
	left = model.evaluate(0.499999, 0.17, indices)
	right = model.evaluate(0.500001, 0.17, indices)
	assert np.max(np.abs(left - right)) < 2e-3 * peak


@pytest.mark.parametrize('value', [0, np.nan, np.inf, True, [1.0], 1 + 1j])
def test_cubic_subpixel_rejects_invalid_pixel_scale(value):
	with pytest.raises(ValueError, match='positive finite scalars'):
		CubicSubpixelPSF(None, [0.], [0.], value)


def test_point_source_pipeline_selects_cubic_evaluation_without_distance_recomputation(monkeypatch):
	from pcat import main

	grid_x, grid_y = np.meshgrid(np.arange(-3., 4.), np.arange(-3., 4.), indexing='ij')
	state = SimpleNamespace(numbener=2, numbdqlt=1, typeexpr='test', typepixl='cart',
	                        xposgrid=grid_x.ravel(), yposgrid=grid_y.ravel(), sizepixl=1., kernevaltype='ulip')
	profile = main.PointSpreadFunction(state, [1.5, 2.0], 'singgaus')
	model = CubicSubpixelPSF(profile, state.xposgrid, state.yposgrid, 1.)
	indices = np.arange(grid_x.size)
	spectrum = np.array([2., 3.])
	expected = main.retr_sbrtpnts(state, 0.23, -0.17, spectrum, profile, indices)
	state.kernevaltype = 'bspx'
	monkeypatch.setattr(main, 'retr_angldistunit', lambda *args: pytest.fail('Cubic path recomputed direct angular distances'))
	actual = main.retr_sbrtpnts(state, 0.23, -0.17, spectrum, model, indices)
	np.testing.assert_allclose(actual, expected, rtol=0, atol=6e-4)
	state.typepixl = 'heal'
	with pytest.raises(ValueError, match='Cartesian'):
		main.retr_sbrtpnts(state, 0., 0., spectrum, model, indices)


def test_native_cartesian_sampler_runs_with_cubic_psf(tmp_path, monkeypatch):
	from pathlib import Path
	import runpy
	from unittest.mock import Mock
	from pcat import main
	from pcat.main import readfile
	from pcat.sampling import sample

	shared = Mock(wraps=main.sum_squared_residuals_over_variance)
	monkeypatch.setattr(main, 'sum_squared_residuals_over_variance', shared)
	script = Path(__file__).parents[1] / 'examples' / 'daylan+2017_fermi_point_sources' / 'daylan+2017_fermi_point_sources.py'
	example = runpy.run_path(str(script))
	configuration = example['build_configuration'](smoke=True)
	template = example['build_ngpc_diffuse_template'](8)
	model = dict(configuration['dicttrue'],
	             sbrtbacknorm=[np.ones_like(template), template],
	             typemodlpsfn='singgaus', psfpexpr=np.full(6, 0.13))
	configuration.update(
		kernevaltype='bspx', numbsidecart=8, truenumbelempop0=1,
		truemaxmnumbelempop0=1, numbelempop0reg0=1,
		fittminmnumbelempop0=0, fittmaxmnumbelempop0=2,
		dicttrue=model, dictfitt=model, fermscalfact=np.ones((3, 2)),
		numbswep=12, numbburn=4, numbsamp=8, numbproc=1,
		boolcondcatl=False, boolmakeplot=False, boolmakeplotinit=False,
		boolmakeplotfram=False, boolmakeplotfinlpost=False, makeanim=False,
		pathbase=str(tmp_path), strgcnfg='cubic_psf_native_test',
	)
	run = sample(**configuration)
	posterior = readfile(run.pathoutpcnfg + 'gdatfinlpost')
	assert posterior.kernevaltype == 'bspx'
	assert np.isfinite(posterior.listpostlpostotl).all()
	assert shared.call_count > 0


@pytest.mark.parametrize('case', ['valid', 'narrow_field', 'wrong_channels', 'convolution', 'diffuse_prior'])
def test_native_cartesian_sampler_uses_supplied_field_psf(tmp_path, case):
	from pathlib import Path
	import runpy
	from pcat.main import readfile
	from pcat.sampling import sample

	script = Path(__file__).parents[1] / 'examples' / 'daylan+2017_fermi_point_sources' / 'daylan+2017_fermi_point_sources.py'
	example = runpy.run_path(str(script))
	configuration = example['build_configuration'](smoke=True)
	template = example['build_ngpc_diffuse_template'](8)
	field_axis = np.array([-1e-8, 1e-8]) if case == 'narrow_field' else np.array([-1., 1.])
	offset_axis = np.array([-2., 2.])
	numbener = 1 if case == 'wrong_channels' else 3
	values = np.broadcast_to(np.array([1., 2.])[:, None, None, None, None, None],
	                         (2, 2, 2, 2, numbener, 2)).copy()
	field_psf = FieldDependentPSF(field_axis, field_axis, offset_axis, offset_axis, values)
	model = dict(configuration['dicttrue'], field_psf=field_psf,
	             sbrtbacknorm=[np.ones_like(template), template],
	             typemodlpsfn='singgaus', psfpexpr=np.full(6, 0.13))
	if case == 'convolution':
		model['typeevalpsfn'] = 'full'
	configuration.update(
		kernevaltype='ulip', numbsidecart=8, truenumbelempop0=1,
		truemaxmnumbelempop0=1, numbelempop0reg0=1,
		fittminmnumbelempop0=0, fittmaxmnumbelempop0=2,
		dicttrue=model, dictfitt=model, fermscalfact=np.ones((3, 2)),
		boolpenalpridiff=case == 'diffuse_prior',
		numbswep=12, numbburn=4, numbsamp=8, numbproc=1,
		boolcondcatl=False, boolmakeplot=False, boolmakeplotinit=False,
		boolmakeplotfram=False, boolmakeplotfinlpost=False, makeanim=False,
		pathbase=str(tmp_path), strgcnfg='field_psf_native_test',
	)
	if case != 'valid':
		message = {'narrow_field': 'source position prior', 'wrong_channels': 'energy and quality dimensions',
		           'convolution': 'Cartesian kernel evaluation', 'diffuse_prior': 'no diffuse PSF-width prior'}[case]
		with pytest.raises(ValueError, match=message):
			sample(**configuration)
		return
	run = sample(**configuration)
	posterior = readfile(run.pathoutpcnfg + 'gdatfinlpost')
	assert isinstance(posterior.fitt.this.psfnintp, FieldDependentPSF)
	assert np.isfinite(posterior.listpostlpostotl).all()


def test_psf_poly_fit_reconstructs_cubic_profile():
	factusam = 4
	indxusam = np.arange(12, dtype=np.float32)
	psfnusam = (12. - indxusam) * (1. + 0.1 * indxusam + 0.01 * indxusam**2)
	gdat = SimpleNamespace()

	coefspix = psf_poly_fit(gdat, psfnusam, factusam)
	offs = np.linspace(0., 1., factusam + 1, dtype=np.float32)
	design = np.column_stack((np.ones_like(offs), offs, offs**2, offs**3))
	reconstructed = (design @ coefspix).T.reshape(-1)[
		np.r_[0:5, 6:10, 11:15]
	]
	expected = np.pad(psfnusam, (0, 1))

	assert coefspix.shape == (4, 3)
	assert coefspix.dtype == np.float32
	assert np.allclose(reconstructed, expected, rtol=2e-5, atol=2e-5)
	assert np.array_equal(gdat.enerpsfnusam, np.arange(13) - 6.)


@pytest.mark.parametrize('factusam', [0, 2, 3.5])
def test_psf_poly_fit_rejects_invalid_oversampling(factusam):
	with pytest.raises(ValueError):
		psf_poly_fit(SimpleNamespace(), np.ones(12), factusam)


def test_psf_width_compatibility_wrapper_uses_shared_tdpy_interpolation():
	from pcat.main import retr_psfnwdth
	import tdpy

	angles = np.linspace(0.0, 4.0, 401)
	sigmas = np.array([[0.5, 1.0], [1.5, 2.0]])
	profiles = np.exp(-angles[None, :, None] ** 2 / (2.0 * sigmas[:, None, :] ** 2))
	state = SimpleNamespace(
		numbener=2,
		numbdqlt=2,
		indxener=np.arange(2),
		indxdqlt=np.arange(2),
		blimpara=SimpleNamespace(angl=angles),
	)

	np.testing.assert_array_equal(
		retr_psfnwdth(state, profiles, 0.5),
		tdpy.retr_psfnwdth(profiles, angles, 0.5),
	)


def test_bspx_point_spread_uses_cached_cubic_coefficients(monkeypatch):
	from pcat.main import PointSpreadFunction
	import tdpy.util

	parameters = np.array([0.5])
	exact_state = SimpleNamespace(numbener=1, numbdqlt=1, typeexpr='test', kernevaltype='ulip')
	interpolated_state = SimpleNamespace(
		numbener=1, numbdqlt=1, typeexpr='test', kernevaltype='bspx',
		typepixl='cart', sizepixl=0.2, maxmgangdata=2.0,
	)
	exact = PointSpreadFunction(exact_state, parameters, 'singgaus')
	interpolated = PointSpreadFunction(interpolated_state, parameters, 'singgaus')
	angles = np.linspace(0.0, 3.0, 121)
	expected = exact(angles)
	parameters[0] = 0.8
	assert interpolated.psfp[0] == 0.5

	def exact_evaluation_disabled(*args, **kwargs):
		raise RuntimeError('bspx evaluation called the analytic PSF')

	monkeypatch.setattr(tdpy.util, 'retr_singgaus', exact_evaluation_disabled)
	actual = interpolated(angles)

	assert actual.shape == expected.shape
	np.testing.assert_allclose(actual, expected, rtol=0.01, atol=1e-7)


def test_cubic_psf_benchmark_uses_actual_evaluators_and_writes_nonblank_figures(tmp_path, monkeypatch):
	from pathlib import Path
	import runpy
	import matplotlib.image as mpimg
	from tdpy.statistics import maximum_absolute_over_peak

	script = Path(__file__).parents[1] / 'examples' / 'psf_cubic_interpolation' / 'psf_cubic_interpolation.py'
	example = runpy.run_path(str(script))
	example['run_benchmark'].__globals__['EXAMPLE_PATH'] = tmp_path
	values = []
	def record(residual, peak):
		value = maximum_absolute_over_peak(residual, peak)
		assert value == np.max(np.abs(residual)) / peak
		values.append(value)
		return value
	monkeypatch.setitem(example['run_benchmark'].__globals__, 'maximum_absolute_over_peak', record)
	result = example['run_benchmark'](evaluations=12, repeats=1)
	assert [record['energy_bins'] for record in result['records']] == [3, 16]
	assert len(values) == 24
	for index, record in enumerate(result['records']):
		np.testing.assert_array_equal(record['errors_over_peak'], values[12 * index:12 * (index + 1)])
	for record in result['records']:
		assert record['direct_seconds'] > 0 and record['cubic_seconds'] > 0
		assert record['maximum_error_over_peak'] < 1e-3
	for path in (result['timing_figure'], result['error_figure']):
		assert path.parent == tmp_path / 'visuals'
		assert np.ptp(mpimg.imread(path)[..., :3]) > 0.2


def test_cubic_psf_benchmark_writes_interactive_bokeh_html(tmp_path):
	pytest.importorskip('bokeh')
	from pathlib import Path
	import runpy

	script = Path(__file__).parents[1] / 'examples' / 'psf_cubic_interpolation' / 'psf_cubic_interpolation.py'
	example = runpy.run_path(str(script))
	example['run_benchmark'].__globals__['EXAMPLE_PATH'] = tmp_path
	result = example['run_benchmark'](evaluations=12, repeats=1)
	output_path = example['run_bokeh_example'](result, tmp_path / 'cubic_psf_benchmark.html')

	assert output_path.is_file()
	html = output_path.read_text(encoding='utf-8')
	assert 'Synthetic double-King PSF evaluation cost' in html
	assert 'Held-out cubic PSF error' in html