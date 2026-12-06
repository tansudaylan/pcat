import numpy as np
import pytest

from pcat.associate import associate_catalogs


def test_associate_catalogs_filters_distance_and_value():
	coordinates_source = [[0., 0.], [2., 0.], [5., 0.]]
	coordinates_target = [[0.1, 0.], [0.2, 0.], [2.1, 0.], [5.1, 0.]]
	values_source = [20., 21., 22.]
	values_target = [20.1, 20.8, 22., 22.1]

	matched = associate_catalogs(
		coordinates_source, values_source, coordinates_target, values_target, 0.3, 0.5,
	)

	assert np.array_equal(matched, [True, False, True])


def test_associate_catalogs_summarizes_valid_targets():
	result = associate_catalogs(
		[[0., 0.]], [20.], [[0.1, 0.], [0.2, 0.], [0.25, 0.]],
		[20.1, 20.2, 21.], 0.3, 0.5,
		confidence_target=[0.4, 0.9, 1.], significance_target=[3., 2., 1.],
	)

	matched, confidence, significance = result
	assert matched[0]
	assert confidence[0] == pytest.approx(0.9)
	assert significance[0] == pytest.approx(2.)


def test_associate_catalogs_handles_empty_catalogs():
	matched = associate_catalogs([], [], [[0., 0.]], [20.], 0.3, 0.5)

	assert matched.size == 0


@pytest.mark.parametrize('argument_index', range(4))
@pytest.mark.parametrize('invalid_kind', ['masked', 'complex'])
def test_associate_catalogs_rejects_invalid_coordinates_and_values(argument_index, invalid_kind):
	arguments = [np.array([[0., 0.]]), np.array([20.]),
				 np.array([[0.1, 0.]]), np.array([20.])]
	if invalid_kind == 'masked':
		arguments[argument_index] = np.ma.array(arguments[argument_index], mask=True)
	else:
		arguments[argument_index] = arguments[argument_index].astype(complex) + 1j
	with pytest.raises(ValueError, match='unmasked'):
		associate_catalogs(*arguments, 0.3, 0.5)


@pytest.mark.parametrize('name', ['confidence_target', 'significance_target'])
@pytest.mark.parametrize('invalid_value', [np.ma.array([1.], mask=True), np.array([1. + 1j])])
def test_associate_catalogs_rejects_invalid_optional_targets(name, invalid_value):
	with pytest.raises(ValueError, match='unmasked'):
		associate_catalogs([[0., 0.]], [20.], [[0.1, 0.]], [20.], 0.3, 0.5,
						   **{name: invalid_value})


def test_associate_catalogs_accepts_unmasked_arrays():
	arguments = [np.ma.array(value, mask=False) for value in (
		[[0., 0.]], [20.], [[0.1, 0.]], [20.],
	)]
	result = associate_catalogs(*arguments, 0.3, 0.5,
		confidence_target=np.ma.array([0.9], mask=False),
		significance_target=np.ma.array([3.], mask=False))
	for actual, expected in zip(result, ([True], [0.9], [3.])):
		np.testing.assert_array_equal(actual, expected)
	assert all(not np.ma.getmaskarray(value).any() for value in arguments)


def test_multiple_reference_catalogs_have_independent_one_to_one_rates():
	from pcat.associate import associate_reference_catalogs

	model_coordinates = np.array([[0., 0.], [0.1, 0.], [3., 0.]])
	model_values = np.array([10., 10., 20.])
	references = [
		(np.array([[0.02, 0.], [9., 0.]]), np.array([10., 30.])),
		(np.array([[3.02, 0.]]), np.array([20.])),
		(np.empty((0, 2)), np.empty(0)),
	]
	results = associate_reference_catalogs(model_coordinates, model_values, references, 0.2, 1.)
	assert len(results) == 3
	np.testing.assert_array_equal(results[0]['model_indices'], [0])
	np.testing.assert_array_equal(results[0]['reference_indices'], [0])
	assert results[0]['completeness'] == pytest.approx(0.5)
	assert results[0]['false_discovery_rate'] == pytest.approx(2. / 3.)
	np.testing.assert_array_equal(results[1]['model_indices'], [2])
	assert results[1]['completeness'] == 1.
	assert results[1]['false_discovery_rate'] == pytest.approx(2. / 3.)
	assert np.isnan(results[2]['completeness'])
	assert results[2]['false_discovery_rate'] == 1.
	np.testing.assert_array_equal(model_coordinates, [[0., 0.], [0.1, 0.], [3., 0.]])
	np.testing.assert_array_equal(model_values, [10., 10., 20.])


def test_posterior_reference_associations_keep_draws_and_chains_separate():
	from types import SimpleNamespace
	from pcat.associate import associate_posterior_reference_catalogs

	catalogs = [[{'center': np.array(positions), 'flux': np.array(fluxes)}]
				for positions, fluxes in [([0.], [10.]), ([3.], [20.]),
										([0., 2.], [10., 30.]), ([], [])]]
	state = SimpleNamespace(numbproc=2, listpostdictelem=catalogs)
	references = [([[0.]], [10.]), ([[3.]], [20.])]
	results = associate_posterior_reference_catalogs(
		state, references, 0.1, 1., coordinate_names=('center',),
	)
	assert len(results) == 2
	np.testing.assert_array_equal(results[0]['completeness'], [[1., 0.], [1., 0.]])
	np.testing.assert_array_equal(results[1]['completeness'], [[0., 1.], [0., 0.]])
	np.testing.assert_allclose(results[0]['false_discovery_rate'], [[0., 1.], [0.5, np.nan]], equal_nan=True)
	np.testing.assert_array_equal(results[1]['matches'][0][1]['model_indices'], [0])
	assert results[0]['matches'][1][1]['model_indices'].size == 0


@pytest.mark.parametrize('chain_count, catalogs', [
	(0, [[{'center': [0.], 'flux': [1.]}]]),
	(True, [[{'center': [0.], 'flux': [1.]}]]),
	(2, [[{'center': [0.], 'flux': [1.]}]]),
	(1, []),
	(1, [[{'center': [0.]}]]),
	(1, [[{'center': np.ma.array([0.], mask=[True]), 'flux': [1.]}]]),
	(1, [[{'center': [0. + 1.j], 'flux': [1.]}]]),
])
def test_posterior_reference_associations_reject_invalid_states(chain_count, catalogs):
	from types import SimpleNamespace
	from pcat import associate_posterior_reference_catalogs

	state = SimpleNamespace(numbproc=chain_count, listpostdictelem=catalogs)
	with pytest.raises(ValueError):
		associate_posterior_reference_catalogs(state, [([[0.]], [1.])], 1., 1., coordinate_names=('center',))


def test_multiple_reference_catalogs_handle_empty_models_and_strict_thresholds():
	from pcat import associate_reference_catalogs

	empty = associate_reference_catalogs([], [], [([[0., 0.]], [10.])], 1., 1.)[0]
	assert empty['completeness'] == 0.
	assert np.isnan(empty['false_discovery_rate'])
	result = associate_reference_catalogs(
		[[0., 0.], [2., 0.]], [10., 20.],
		[([[1., 0.], [2., 0.]], [10., 21.])], 1., 1.,
	)[0]
	assert result['model_indices'].size == 0
	assert result['completeness'] == 0.
	assert result['false_discovery_rate'] == 1.


def test_reference_associations_preserve_unmasked_containers():
	from pcat.associate import associate_reference_catalogs

	model_coordinates = np.ma.array([[0., 0.]], mask=False)
	model_values = np.ma.array([10.], mask=False)
	reference_coordinates = np.ma.array([[0.1, 0.]], mask=False)
	reference_values = np.ma.array([10.], mask=False)
	result = associate_reference_catalogs(
		model_coordinates, model_values, [(reference_coordinates, reference_values)], 0.2, 1.,
	)[0]
	np.testing.assert_array_equal(result['model_indices'], [0])
	np.testing.assert_array_equal(result['reference_indices'], [0])
	assert result['completeness'] == 1. and result['false_discovery_rate'] == 0.
	for values in (model_coordinates, model_values, reference_coordinates, reference_values):
		assert not np.ma.getmaskarray(values).any()


def test_multiple_reference_catalogs_resolve_distance_ties_by_index():
	from pcat import associate_reference_catalogs

	result = associate_reference_catalogs(
		[[-1., 0.], [1., 0.]], [10., 10.], [([[0., 0.]], [10.])], 2., 1.,
	)[0]
	np.testing.assert_array_equal(result['model_indices'], [0])


@pytest.mark.parametrize('bad_limit', [0., -1., np.nan, np.inf, True])
def test_multiple_reference_catalogs_reject_invalid_thresholds(bad_limit):
	from pcat import associate_reference_catalogs

	with pytest.raises(ValueError, match='thresholds'):
		associate_reference_catalogs([], [], [], bad_limit, 1.)


@pytest.mark.parametrize('coordinates, values', [
	([[np.nan, 0.]], [1.]), ([[0., 0.]], []), ([[0., 0.]], [np.inf]),
	([[0., 0.]], np.ma.array([1.], mask=[True])), ([[0., 0.]], [1. + 2.j]),
	(np.empty((1, 0)), [1.]),
])
def test_multiple_reference_catalogs_reject_invalid_model_inputs_even_without_references(coordinates, values):
	from pcat import associate_reference_catalogs

	with pytest.raises(ValueError, match='Model'):
		associate_reference_catalogs(coordinates, values, [], 1., 1.)


@pytest.mark.parametrize('coordinates, values', [
	([[np.nan, 0.]], [1.]), ([[0., 0.]], []), ([[0., 0.]], [np.inf]),
	([[0., 0.]], np.ma.array([1.], mask=[True])), ([[0., 0.]], [1. + 2.j]),
])
def test_multiple_reference_catalogs_reject_invalid_reference_inputs(coordinates, values):
	from pcat import associate_reference_catalogs

	with pytest.raises(ValueError):
		associate_reference_catalogs([[0., 0.]], [1.], [(coordinates, values)], 1., 1.)


def test_neighbors_within_radius_returns_sorted_indices_and_empty_rows():
	from pcat.associate import neighbors_within_radius

	coordinates_source = [[0., 0.], [2., 0.]]
	coordinates_target = [[0.2, 0.], [-0.2, 0.], [2., 0.]]
	neighbors = neighbors_within_radius(coordinates_source, coordinates_target, 0.3)

	assert [indices.tolist() for indices in neighbors] == [[0, 1], [2]]
	assert neighbors_within_radius([], coordinates_target, 0.3) == []
	empty_rows = neighbors_within_radius(coordinates_source, [], 0.3)
	assert all(indices.size == 0 for indices in empty_rows)


@pytest.mark.parametrize('bad_coordinates', [np.ma.array([[0.]], mask=True), [[1. + 1j]]])
@pytest.mark.parametrize('bad_source', [True, False])
def test_neighbors_within_radius_rejects_masked_or_complex_coordinates(bad_coordinates, bad_source):
	from pcat.associate import neighbors_within_radius

	coordinates = (bad_coordinates, [[0.]]) if bad_source else ([[0.]], bad_coordinates)
	with pytest.raises(ValueError, match='unmasked'):
		neighbors_within_radius(*coordinates, 1.)


def test_associate_catalogs_rejects_mismatched_lengths():
	with pytest.raises(ValueError, match='Source coordinates'):
		associate_catalogs([[0., 0.]], [], [[0., 0.]], [20.], 0.3, 0.5)


@pytest.mark.parametrize('configuration', [
	{'condcatl_coordinate_names': 'center', 'condcatl_distance_maximum': 0.1},
	{'condcatl_coordinate_names': ('center', 'center'), 'condcatl_distance_maximum': 0.1},
	{'condcatl_coordinate_names': ('center',)},
	{'condcatl_coordinate_names': ('center',), 'condcatl_distance_maximum': 0.},
	{'condcatl_coordinate_names': ('center',), 'condcatl_distance_maximum': np.nan},
	{'condcatl_distance_maximum': True},
])
def test_condensation_configuration_is_validated_before_sampling(configuration):
	from pcat.main import init

	with pytest.raises(ValueError):
		init(configuration)


def test_one_dimensional_condensation_uses_explicit_coordinate_and_tolerance():
	from types import SimpleNamespace
	from pcat.main import retr_condcatl

	catalogs = [[dict(center=np.array(centers), flux=np.array(fluxes))]
				for centers, fluxes in [([0., 2.], [10., 100.]),
									([0.02, 2.02], [12., 102.]), ([0.01], [14.])]]
	snapshots = [[{name: values.copy() for name, values in population.items()}
				  for population in draw] for draw in catalogs]
	posterior = SimpleNamespace(
		fitt=SimpleNamespace(indxpopl=np.arange(1), numbparagenrelem=2,
						 namepara=SimpleNamespace(genrelem=[['flux', 'center']])),
		indxsamptotl=np.arange(3), numbsamptotl=3, typeverb=0,
		listpostindxelemfull=[[np.arange(len(draw[0]['center']))] for draw in catalogs],
		listpostdictelem=catalogs, dictglob={}, blimpara=SimpleNamespace(),
	)
	with pytest.raises(ValueError, match='explicit.*tolerance'):
		retr_condcatl(posterior, coordinate_names=('center',))
	assert posterior.dictglob == {}
	retr_condcatl(posterior, coordinate_names=('center',), distance_maximum=0.1)
	assert posterior.numbstkscond == 2
	assert sorted(sorted(entry['sample_index']) for entry in posterior.dictglob['liststkscond']) == [[0, 1], [0, 1, 2]]
	summaries = posterior.dictglob['poststkscond']
	order = np.argsort([entry['center'][0] for entry in summaries])
	np.testing.assert_allclose([summaries[index]['center'][0] for index in order], [0.01, 2.01])
	np.testing.assert_allclose([summaries[index]['flux'][0] for index in order], [12., 101.])
	np.testing.assert_allclose(posterior.prvl[order], [1., 2. / 3.])
	for draw, snapshot in zip(catalogs, snapshots):
		for population, saved in zip(draw, snapshot):
			for name, values in population.items():
				np.testing.assert_array_equal(values, saved[name])


@pytest.mark.parametrize('bad_coordinate', [np.nan, np.inf, -np.inf, np.ma.masked, 1 + 2j, True])
def test_condensation_rejects_invalid_active_coordinates_without_partial_summary(bad_coordinate, monkeypatch):
	from types import SimpleNamespace
	from unittest.mock import Mock
	import pcat.main as pcat_main
	from tdpy.numerics import has_masked_or_complex_values

	catalogs = [[dict(center=np.array([0.]), flux=np.array([1.]))],
				[dict(center=np.ma.array([1.], mask=[True]) if np.ma.is_masked(bad_coordinate)
					  else np.array([bad_coordinate]), flux=np.array([2.]))]]
	posterior = SimpleNamespace(
		fitt=SimpleNamespace(indxpopl=np.arange(1), numbparagenrelem=2,
							 namepara=SimpleNamespace(genrelem=[['center', 'flux']])),
		indxsamptotl=np.arange(2), numbsamptotl=2, typeverb=0,
		listpostindxelemfull=[[np.array([0])] for _ in catalogs],
		listpostdictelem=catalogs, dictglob={}, blimpara=SimpleNamespace(),
	)
	assert pcat_main.has_masked_or_complex_values is has_masked_or_complex_values
	shared = Mock(wraps=has_masked_or_complex_values)
	monkeypatch.setattr(pcat_main, 'has_masked_or_complex_values', shared)
	with pytest.raises(ValueError, match='coordinate'):
		pcat_main.retr_condcatl(posterior, coordinate_names=('center',), distance_maximum=0.1)
	assert shared.call_count == 2
	np.testing.assert_equal(shared.call_args_list[0].args[0], catalogs[0][0]['center'][0])
	np.testing.assert_equal(shared.call_args_list[1].args[0], catalogs[1][0]['center'][0])
	assert posterior.dictglob == {}


@pytest.mark.parametrize('flux, error, message', [
	(None, KeyError, 'flux'),
	(np.array([]), ValueError, 'missing an active element'),
])
def test_condensation_feature_failure_does_not_publish_partial_catalog(flux, error, message):
	from types import SimpleNamespace
	from pcat.main import retr_condcatl

	catalog = {'center': np.array([0.25])}
	if flux is not None:
		catalog['flux'] = flux
	posterior = SimpleNamespace(
		fitt=SimpleNamespace(indxpopl=np.arange(1), numbparagenrelem=2,
							 namepara=SimpleNamespace(genrelem=[['center', 'flux']])),
		indxsamptotl=np.arange(1), numbsamptotl=1, typeverb=0,
		listpostindxelemfull=[[np.array([0])]],
		listpostdictelem=[[catalog]],
		dictglob={'other': 'preserved'}, blimpara=SimpleNamespace(), prvlthrs=0.7,
	)
	with pytest.raises(error, match=message):
		retr_condcatl(posterior, coordinate_names=('center',), distance_maximum=0.1)
	assert posterior.dictglob == {'other': 'preserved'}
	assert posterior.prvlthrs == 0.7


@pytest.mark.parametrize('missing_flux', [np.array([]), np.empty((2, 0))])
def test_condensation_rejects_feature_missing_from_one_associated_draw(missing_flux):
	from types import SimpleNamespace
	from pcat.main import retr_condcatl

	catalogs = [[dict(center=np.array([0.25]), flux=np.array([1.]))],
				[dict(center=np.array([0.26]), flux=missing_flux)]]
	originals = [{name: value.copy() for name, value in draw[0].items()} for draw in catalogs]
	posterior = SimpleNamespace(
		fitt=SimpleNamespace(indxpopl=np.arange(1), numbparagenrelem=2,
							 namepara=SimpleNamespace(genrelem=[['center', 'flux']])),
		indxsamptotl=np.arange(2), numbsamptotl=2, typeverb=0,
		listpostindxelemfull=[[np.array([0])] for _ in catalogs],
		listpostdictelem=catalogs, dictglob={'other': 'preserved'},
		blimpara=SimpleNamespace(), prvlthrs=0.7,
	)
	with pytest.raises(ValueError, match='flux.*missing an active element'):
		retr_condcatl(posterior, coordinate_names=('center',), distance_maximum=0.1)
	assert posterior.dictglob == {'other': 'preserved'}
	assert posterior.prvlthrs == 0.7
	for draw, original in zip(catalogs, originals):
		for name, value in original.items():
			np.testing.assert_array_equal(draw[0][name], value)


@pytest.mark.parametrize('bad_value', [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize('multidimensional', [False, True])
def test_condensation_rejects_nonfinite_active_features(bad_value, multidimensional):
	from types import SimpleNamespace
	from pcat.main import retr_condcatl

	first = np.array([[1.], [2.]]) if multidimensional else np.array([1.])
	second = np.array([[3.], [bad_value]]) if multidimensional else np.array([bad_value])
	catalogs = [[dict(center=np.array([0.25]), flux=first)],
				[dict(center=np.array([0.26]), flux=second)]]
	originals = [{name: value.copy() for name, value in draw[0].items()} for draw in catalogs]
	posterior = SimpleNamespace(
		fitt=SimpleNamespace(indxpopl=np.arange(1), numbparagenrelem=2,
							 namepara=SimpleNamespace(genrelem=[['center', 'flux']])),
		indxsamptotl=np.arange(2), numbsamptotl=2, typeverb=0,
		listpostindxelemfull=[[np.array([0])] for _ in catalogs],
		listpostdictelem=catalogs, dictglob={'other': 'preserved'},
		blimpara=SimpleNamespace(), prvlthrs=0.7,
	)
	with pytest.raises(ValueError, match='flux.*nonfinite active values'):
		retr_condcatl(posterior, coordinate_names=('center',), distance_maximum=0.1)
	assert posterior.dictglob == {'other': 'preserved'}
	assert posterior.prvlthrs == 0.7
	for draw, original in zip(catalogs, originals):
		for name, value in original.items():
			np.testing.assert_array_equal(draw[0][name], value)


def test_condensation_rejects_feature_with_short_last_axis():
	from types import SimpleNamespace
	from pcat.main import retr_condcatl

	catalog = dict(center=np.array([0.25, 1.25]), flux=np.array([[1.], [2.]]))
	posterior = SimpleNamespace(
		fitt=SimpleNamespace(indxpopl=np.arange(1), numbparagenrelem=2,
							 namepara=SimpleNamespace(genrelem=[['center', 'flux']])),
		indxsamptotl=np.arange(1), numbsamptotl=1, typeverb=0,
		listpostindxelemfull=[[np.arange(2)]], listpostdictelem=[[catalog]],
		dictglob={'other': 'preserved'}, blimpara=SimpleNamespace(),
	)
	with pytest.raises(ValueError, match='flux.*missing an active element'):
		retr_condcatl(posterior, coordinate_names=('center',), distance_maximum=0.1)
	assert posterior.dictglob == {'other': 'preserved'}


@pytest.mark.parametrize('existing', [False, True])
def test_condensation_histogram_failure_preserves_previous_state(existing, monkeypatch):
	from types import SimpleNamespace
	import pcat.main as pcat_main

	catalog = {'center': np.array([0.25]), 'flux': np.array([1.])}
	posterior = SimpleNamespace(
		fitt=SimpleNamespace(indxpopl=np.arange(1), numbparagenrelem=2,
							 namepara=SimpleNamespace(genrelem=[['center', 'flux']])),
		indxsamptotl=np.arange(1), numbsamptotl=1, typeverb=0,
		listpostindxelemfull=[[np.array([0])]], listpostdictelem=[[catalog]],
		dictglob={'other': 'preserved'}, blimpara=SimpleNamespace(),
	)
	fields = ('numbstkscond', 'indxstkscond', 'prvl', 'minmprvl', 'maxmprvl',
			  'histprvl', 'prvlthrs', 'indxprvlhigh', 'numbprvlhigh')
	if existing:
		for field in fields:
			setattr(posterior, field, 'old-' + field)
		posterior.blimpara.prvl = 'old-bins'

	def fail_histogram(*args, **kwargs):
		raise RuntimeError('histogram failed')

	monkeypatch.setattr(pcat_main.np, 'histogram', fail_histogram)
	with pytest.raises(RuntimeError, match='histogram failed'):
		pcat_main.retr_condcatl(posterior, coordinate_names=('center',), distance_maximum=0.1)
	assert posterior.dictglob == {'other': 'preserved'}
	for field in fields:
		assert getattr(posterior, field, None) == ('old-' + field if existing else None)
	assert getattr(posterior.blimpara, 'prvl', None) == ('old-bins' if existing else None)


@pytest.mark.parametrize('masked', [False, True])
def test_condensation_checks_active_feature_masks(masked):
	from types import SimpleNamespace
	from pcat.main import retr_condcatl

	flux = np.ma.array([1., 999.], mask=[False, masked])
	catalogs = [[dict(center=np.array([0.]), flux=flux[:1])],
				[dict(center=np.array([0.01]), flux=flux[1:])]]
	posterior = SimpleNamespace(
		fitt=SimpleNamespace(indxpopl=np.arange(1), numbparagenrelem=2,
							 namepara=SimpleNamespace(genrelem=[['center', 'flux']])),
		indxsamptotl=np.arange(2), numbsamptotl=2, typeverb=0,
		listpostindxelemfull=[[np.array([0])] for _ in catalogs],
		listpostdictelem=catalogs, dictglob={'other': 'preserved'}, blimpara=SimpleNamespace(),
	)
	if masked:
		with pytest.raises(ValueError, match='masked'):
			retr_condcatl(posterior, coordinate_names=('center',), distance_maximum=0.1)
		assert posterior.dictglob == {'other': 'preserved'}
	else:
		retr_condcatl(posterior, coordinate_names=('center',), distance_maximum=0.1)
		assert posterior.dictglob['poststkscond'][0]['flux'][0] == 500.
	assert np.ma.getmaskarray(flux).tolist() == [False, masked]


@pytest.mark.parametrize('padding', [np.nan, np.inf, -np.inf])
def test_condensation_allows_nonfinite_inactive_feature_padding(padding):
	from types import SimpleNamespace
	from pcat.main import retr_condcatl

	flux = np.array([2., padding])
	posterior = SimpleNamespace(
		fitt=SimpleNamespace(indxpopl=np.arange(1), numbparagenrelem=2,
							 namepara=SimpleNamespace(genrelem=[['center', 'flux']])),
		indxsamptotl=np.arange(1), numbsamptotl=1, typeverb=0,
		listpostindxelemfull=[[np.array([0])]],
		listpostdictelem=[[dict(center=np.array([0.25]), flux=flux)]],
		dictglob={}, blimpara=SimpleNamespace(),
	)
	retr_condcatl(posterior, coordinate_names=('center',), distance_maximum=0.1)
	assert posterior.dictglob['poststkscond'][0]['flux'][0] == 2.
	np.testing.assert_array_equal(flux, [2., padding])


def test_condensation_allows_masked_feature_padding():
	from types import SimpleNamespace
	from pcat.main import retr_condcatl

	flux = np.ma.array([2., 999.], mask=[False, True])
	posterior = SimpleNamespace(
		fitt=SimpleNamespace(indxpopl=np.arange(1), numbparagenrelem=2,
							 namepara=SimpleNamespace(genrelem=[['center', 'flux']])),
		indxsamptotl=np.arange(1), numbsamptotl=1, typeverb=0,
		listpostindxelemfull=[[np.array([0])]],
		listpostdictelem=[[dict(center=np.array([0.25]), flux=flux)]],
		dictglob={}, blimpara=SimpleNamespace(),
	)
	retr_condcatl(posterior, coordinate_names=('center',), distance_maximum=0.1)
	assert posterior.dictglob['poststkscond'][0]['flux'][0] == 2.
	assert np.ma.getmaskarray(flux).tolist() == [False, True]


@pytest.mark.parametrize('padding', [np.nan, 99.])
def test_condensation_accepts_unmasked_active_coordinates_with_masked_padding(padding):
	from types import SimpleNamespace
	from pcat.main import retr_condcatl

	coordinates = np.ma.array([0.25, padding], mask=[False, True])
	catalogs = [[dict(center=coordinates, flux=np.array([2.]))]]
	posterior = SimpleNamespace(
		fitt=SimpleNamespace(indxpopl=np.arange(1), numbparagenrelem=2,
							 namepara=SimpleNamespace(genrelem=[['center', 'flux']])),
		indxsamptotl=np.arange(1), numbsamptotl=1, typeverb=0,
		listpostindxelemfull=[[np.array([0])]], listpostdictelem=catalogs,
		dictglob={}, blimpara=SimpleNamespace(),
	)
	retr_condcatl(posterior, coordinate_names=('center',), distance_maximum=0.1)
	assert posterior.numbstkscond == 1
	assert posterior.dictglob['poststkscond'][0]['center'][0] == 0.25
	assert np.ma.getmaskarray(coordinates).tolist() == [False, True]


@pytest.mark.parametrize('coordinate_names', [(), 'xpos', ('xpos', 'xpos'), ('',), ('a', 'b', 'c')])
def test_condensation_rejects_invalid_coordinate_names(coordinate_names):
	from types import SimpleNamespace
	from pcat.main import retr_condcatl

	posterior = SimpleNamespace(dictglob={})
	with pytest.raises(ValueError, match='coordinate_names'):
		retr_condcatl(posterior, coordinate_names=coordinate_names, distance_maximum=0.1)
	assert posterior.dictglob == {}


@pytest.mark.parametrize('distance', [0., -1., np.nan, np.inf, -np.inf, True, [], '0.1'])
def test_condensation_rejects_invalid_explicit_tolerance(distance):
	from types import SimpleNamespace
	from pcat.main import retr_condcatl

	posterior = SimpleNamespace(dictglob={})
	with pytest.raises(ValueError, match='finite and positive'):
		retr_condcatl(posterior, coordinate_names=('center',), distance_maximum=distance)
	assert posterior.dictglob == {}


@pytest.mark.parametrize('one_dimensional', [False, True])
@pytest.mark.parametrize('crossing', [False, True])
@pytest.mark.parametrize('reverse_populations', [False, True])
@pytest.mark.parametrize('reordered_features', [False, True])
def test_condensation_keeps_distinct_populations_separate(crossing, reverse_populations, reordered_features, one_dimensional):
	from types import SimpleNamespace
	from pcat.main import retr_condcatl

	positions = [[0., 0.08], [0.09, 0.01]] if crossing else [[0., 2.], [0.01, 2.01]]
	catalogs = [
		[dict(xpos=np.array([position]), ypos=np.zeros(1), flux=np.array([flux]))
		 for position, flux in zip(draw, (10. + 2 * draw_index, 100. + 2 * draw_index))]
		for draw_index, draw in enumerate(positions)
	]
	if reverse_populations:
		catalogs = [list(reversed(draw)) for draw in catalogs]
	snapshots = [[{name: values.copy() for name, values in population.items()}
				  for population in draw] for draw in catalogs]
	features = [['xpos', 'ypos', 'flux'],
				['flux', 'ypos', 'xpos'] if reordered_features else ['xpos', 'ypos', 'flux']]
	posterior = SimpleNamespace(
		fitt=SimpleNamespace(indxpopl=np.arange(2), numbparagenrelem=3,
						 namepara=SimpleNamespace(genrelem=features)),
		indxsamptotl=np.arange(2), numbsamptotl=2, typeverb=0, anglassc=0.2,
		listpostindxelemfull=[[np.array([0]), np.array([0])] for draw in catalogs],
		listpostdictelem=catalogs, dictglob={}, blimpara=SimpleNamespace(),
	)
	if one_dimensional:
		retr_condcatl(posterior, coordinate_names=('xpos',), distance_maximum=0.2)
	else:
		retr_condcatl(posterior)
	assert posterior.numbstkscond == 2
	medians = sorted(float(entry['flux'][0]) for entry in posterior.dictglob['poststkscond'])
	np.testing.assert_allclose(medians, [11., 101.])
	np.testing.assert_array_equal(posterior.prvl, [1., 1.])
	for draw, snapshot in zip(catalogs, snapshots):
		for population, saved in zip(draw, snapshot):
			for name, values in population.items():
				np.testing.assert_array_equal(values, saved[name])


def test_condensation_keeps_exact_distance_boundary_separate():
	from types import SimpleNamespace
	from pcat.main import retr_condcatl

	catalogs = [[dict(center=np.array([center]), flux=np.array([flux]))]
				for center, flux in [(0., 10.), (0.1, 20.)]]
	posterior = SimpleNamespace(
		fitt=SimpleNamespace(indxpopl=np.arange(1), numbparagenrelem=2,
							 namepara=SimpleNamespace(genrelem=[['center', 'flux']])),
		indxsamptotl=np.arange(2), numbsamptotl=2, typeverb=0,
		listpostindxelemfull=[[np.array([0])] for _ in catalogs],
		listpostdictelem=catalogs, dictglob={}, blimpara=SimpleNamespace(),
	)

	retr_condcatl(posterior, coordinate_names=('center',), distance_maximum=0.1)

	assert posterior.numbstkscond == 2
	assert sorted(posterior.prvl) == pytest.approx([0.5, 0.5])


@pytest.mark.parametrize('center', [2**53 + 1, -(2**53 + 1)])
def test_condensation_rejects_integer_coordinates_lost_in_float_conversion(center):
	from types import SimpleNamespace
	from pcat.main import retr_condcatl

	catalogs = [[dict(center=np.array([center], dtype=np.int64), flux=np.array([1.]))]]
	posterior = SimpleNamespace(
		fitt=SimpleNamespace(indxpopl=np.arange(1), numbparagenrelem=2,
							 namepara=SimpleNamespace(genrelem=[['center', 'flux']])),
		indxsamptotl=np.arange(1), numbsamptotl=1, typeverb=0,
		listpostindxelemfull=[[np.array([0])]], listpostdictelem=catalogs,
		dictglob={}, blimpara=SimpleNamespace(),
	)
	with pytest.raises(ValueError, match='precision'):
		retr_condcatl(posterior, coordinate_names=('center',), distance_maximum=0.5)
	assert posterior.dictglob == {}
	assert catalogs[0][0]['center'][0] == center


@pytest.mark.parametrize('center', [2**53, -(2**53), 2**53 + 2])
def test_condensation_accepts_exact_large_integer_coordinates(center):
	from types import SimpleNamespace
	from pcat.main import retr_condcatl

	catalogs = [[dict(center=np.array([center], dtype=np.int64), flux=np.array([1.]))]]
	posterior = SimpleNamespace(
		fitt=SimpleNamespace(indxpopl=np.arange(1), numbparagenrelem=2,
							 namepara=SimpleNamespace(genrelem=[['center', 'flux']])),
		indxsamptotl=np.arange(1), numbsamptotl=1, typeverb=0,
		listpostindxelemfull=[[np.array([0])]], listpostdictelem=catalogs,
		dictglob={}, blimpara=SimpleNamespace(),
	)
	retr_condcatl(posterior, coordinate_names=('center',), distance_maximum=0.5)
	assert posterior.numbstkscond == 1
	assert posterior.dictglob['poststkscond'][0]['center'][0] == center


@pytest.mark.parametrize('persistent_draws', [0, 5])
def test_condensation_prevalence_counts_draws_not_elements(persistent_draws):
	from types import SimpleNamespace
	from pcat.main import retr_condcatl

	centers_by_draw = [[0.] * 6] + [[5.] for _ in range(persistent_draws)]
	centers_by_draw += [[] for _ in range(100 - len(centers_by_draw))]
	catalogs = [[dict(center=np.array(centers), flux=np.ones(len(centers)))]
				for centers in centers_by_draw]
	posterior = SimpleNamespace(
		fitt=SimpleNamespace(indxpopl=np.arange(1), numbparagenrelem=2,
							 namepara=SimpleNamespace(genrelem=[['center', 'flux']])),
		indxsamptotl=np.arange(100), numbsamptotl=100, typeverb=0,
		listpostindxelemfull=[[np.arange(len(draw[0]['center']))] for draw in catalogs],
		listpostdictelem=catalogs, dictglob={}, blimpara=SimpleNamespace(),
	)

	retr_condcatl(posterior, coordinate_names=('center',), distance_maximum=0.1)

	assert posterior.numbstkscond == (1 if persistent_draws else 0)
	if persistent_draws:
		assert posterior.prvl == pytest.approx([0.05])
		assert posterior.dictglob['poststkscond'][0]['center'][0] == 5.