"""Catalog association utilities."""

import numpy as np
from scipy.spatial import cKDTree
from tdpy.numerics import has_masked_or_complex_values


def _coordinate_pair(coordinates_source, coordinates_target):
	if any(has_masked_or_complex_values(value) for value in (coordinates_source, coordinates_target)):
		raise ValueError('Catalog coordinates must be unmasked and real.')
	coordinates_source = np.asarray(coordinates_source, dtype=float)
	coordinates_target = np.asarray(coordinates_target, dtype=float)
	if coordinates_source.size == 0 and coordinates_source.ndim == 1:
		numbdimension = coordinates_target.shape[1] if coordinates_target.ndim == 2 else 0
		coordinates_source = coordinates_source.reshape(0, numbdimension)
	if coordinates_target.size == 0 and coordinates_target.ndim == 1:
		numbdimension = coordinates_source.shape[1] if coordinates_source.ndim == 2 else 0
		coordinates_target = coordinates_target.reshape(0, numbdimension)
	if coordinates_source.ndim != 2 or coordinates_target.ndim != 2:
		raise ValueError('Catalog coordinates must be two-dimensional arrays.')
	if coordinates_source.shape[1] != coordinates_target.shape[1]:
		raise ValueError('Catalog coordinates must have the same dimension.')
	return coordinates_source, coordinates_target


def neighbors_within_radius(coordinates_source, coordinates_target, distance_maximum):
	"""Return sorted target indices for unmasked, real catalog coordinates."""
	coordinates_source, coordinates_target = _coordinate_pair(
		coordinates_source, coordinates_target,
	)
	if coordinates_source.shape[0] == 0:
		return []
	if coordinates_target.shape[0] == 0:
		return [np.empty(0, dtype=int) for _ in coordinates_source]
	nearby = cKDTree(coordinates_target).query_ball_point(
		coordinates_source, r=distance_maximum,
	)
	return [np.sort(np.asarray(indices, dtype=int)) for indices in nearby]


def associate_catalogs(
	coordinates_source,
	values_source,
	coordinates_target,
	values_target,
	distance_maximum,
	value_difference_maximum,
	confidence_target=None,
	significance_target=None,
):
	"""Associate sources with all nearby targets having compatible values.

	Returns a Boolean array indicating whether each source has at least one
	match. Optional target confidence and significance arrays add the maximum
	confidence and minimum significance among each source's valid matches.
	Coordinates, values, and optional target arrays must be unmasked and real.
	"""
	coordinates_source, coordinates_target = _coordinate_pair(
		coordinates_source, coordinates_target,
	)
	if any(has_masked_or_complex_values(value) for value in (values_source, values_target)):
		raise ValueError('Catalog values must be unmasked and real.')
	values_source = np.asarray(values_source, dtype=float)
	values_target = np.asarray(values_target, dtype=float)
	if coordinates_source.shape[0] != values_source.size:
		raise ValueError('Source coordinates and values must have equal lengths.')
	if coordinates_target.shape[0] != values_target.size:
		raise ValueError('Target coordinates and values must have equal lengths.')

	confidence_target = _validate_optional_target(
		confidence_target, values_target.size, 'confidence_target',
	)
	significance_target = _validate_optional_target(
		significance_target, values_target.size, 'significance_target',
	)
	matched = np.zeros(values_source.size, dtype=bool)
	confidence_matched = np.zeros(values_source.size) if confidence_target is not None else None
	significance_matched = (
		np.full(values_source.size, np.inf) if significance_target is not None else None
	)

	if values_source.size and values_target.size:
		nearby = neighbors_within_radius(
			coordinates_source, coordinates_target, distance_maximum,
		)
		for index_source, indices_target in enumerate(nearby):
			indices_target = np.asarray(indices_target, dtype=int)
			if not indices_target.size:
				continue
			indices_target = indices_target[
				np.abs(values_source[index_source] - values_target[indices_target])
				< value_difference_maximum
			]
			if not indices_target.size:
				continue
			matched[index_source] = True
			if confidence_matched is not None:
				confidence_matched[index_source] = np.max(confidence_target[indices_target])
			if significance_matched is not None:
				significance_matched[index_source] = np.min(significance_target[indices_target])

	outputs = [matched]
	if confidence_matched is not None:
		outputs.append(confidence_matched)
	if significance_matched is not None:
		outputs.append(significance_matched)

	return outputs[0] if len(outputs) == 1 else tuple(outputs)


def associate_reference_catalogs(
	coordinates_model, values_model, reference_catalogs, distance_maximum, value_difference_maximum,
):
	"""Match each reference independently, using nearest-first one-to-one associations.

	Each reference is a (coordinates, values) pair. Completeness is the matched
	fraction of reference objects; false discovery rate is the unmatched fraction
	of model objects. A rate with an empty denominator is NaN.
	"""
	for limit in (distance_maximum, value_difference_maximum):
		if (not isinstance(limit, (int, float, np.integer, np.floating))
				or isinstance(limit, (bool, np.bool_)) or not np.isfinite(limit) or limit <= 0):
			raise ValueError('Association thresholds must be finite and positive.')
	if any(has_masked_or_complex_values(value)
		   for value in (coordinates_model, values_model)):
		raise ValueError('Model coordinates and values must be unmasked and real.')
	values_model = np.asarray(values_model, dtype=float)
	if values_model.ndim != 1 or not np.isfinite(values_model).all():
		raise ValueError('Model values must be a finite one-dimensional array.')
	coordinates_model = np.asarray(coordinates_model, dtype=float)
	if (not (coordinates_model.ndim == 2 or (coordinates_model.ndim == 1 and coordinates_model.size == 0))
			or coordinates_model.shape[0] != values_model.size or not np.isfinite(coordinates_model).all()
			or (coordinates_model.ndim == 2 and coordinates_model.shape[0] and not coordinates_model.shape[1])):
		raise ValueError('Model coordinates and values must be finite and have matching lengths.')

	results = []
	for coordinates_reference, values_reference in reference_catalogs:
		if any(has_masked_or_complex_values(value)
			   for value in (coordinates_reference, values_reference)):
			raise ValueError('Reference coordinates and values must be unmasked and real.')
		model, reference = _coordinate_pair(coordinates_model, coordinates_reference)
		values_reference = np.asarray(values_reference, dtype=float)
		if (values_reference.ndim != 1 or not np.isfinite(values_reference).all()
				or model.shape[0] != values_model.size or reference.shape[0] != values_reference.size
				or not np.isfinite(model).all() or not np.isfinite(reference).all()):
			raise ValueError('Catalog coordinates and values must be finite and have matching lengths.')

		candidates = []
		for model_index, neighbors in enumerate(neighbors_within_radius(model, reference, distance_maximum)):
			for reference_index in neighbors:
				distance = np.linalg.norm(model[model_index] - reference[reference_index])
				if (distance < distance_maximum
						and abs(values_model[model_index] - values_reference[reference_index]) < value_difference_maximum):
					candidates.append((distance, model_index, reference_index))
		used_model = set()
		used_reference = set()
		model_indices = []
		reference_indices = []
		for distance, model_index, reference_index in sorted(candidates):
			if model_index in used_model or reference_index in used_reference:
				continue
			used_model.add(model_index)
			used_reference.add(reference_index)
			model_indices.append(model_index)
			reference_indices.append(reference_index)
		matched = len(model_indices)
		results.append({
			'model_indices': np.asarray(model_indices, dtype=int),
			'reference_indices': np.asarray(reference_indices, dtype=int),
			'completeness': matched / values_reference.size if values_reference.size else np.nan,
			'false_discovery_rate': 1. - matched / values_model.size if values_model.size else np.nan,
		})
	return results


def associate_posterior_reference_catalogs(
	state, reference_catalogs, distance_maximum, value_difference_maximum,
	*, coordinate_names=('xpos', 'ypos'), value_name='flux', population=0,
):
	"""Associate every retained catalog independently with each reference catalog.

	Rates have shape (retained draws per chain, chains), and ``matches`` has
	the same nested ordering as PCAT's sample-major, chain-minor storage.
	"""
	if isinstance(coordinate_names, str):
		raise ValueError('coordinate_names must be a sequence of distinct feature names.')
	coordinate_names = tuple(coordinate_names)
	if (not coordinate_names or any(not isinstance(name, str) or not name for name in coordinate_names)
			or len(set(coordinate_names)) != len(coordinate_names)):
		raise ValueError('coordinate_names must be a sequence of distinct feature names.')
	if not isinstance(value_name, str) or not value_name:
		raise ValueError('value_name must be a nonempty feature name.')
	if not isinstance(population, (int, np.integer)) or isinstance(population, (bool, np.bool_)) or population < 0:
		raise ValueError('population must be a nonnegative integer.')
	chain_count = getattr(state, 'numbproc', 1)
	if (not isinstance(chain_count, (int, np.integer)) or isinstance(chain_count, (bool, np.bool_))
			or chain_count < 1):
		raise ValueError('The posterior must have a positive integer number of chains.')
	catalogs = getattr(state, 'listpostdictelem', None)
	if catalogs is None or len(catalogs) == 0 or len(catalogs) % chain_count:
		raise ValueError('Posterior catalogs must contain complete retained draws for every chain.')
	references = tuple(reference_catalogs)
	results = [{'matches': []} for reference in references]
	for sample in catalogs:
		if population >= len(sample):
			raise ValueError('The requested population is missing from a posterior catalog.')
		catalog = sample[population]
		if any(name not in catalog for name in (*coordinate_names, value_name)):
			raise ValueError('A posterior catalog is missing a requested feature.')
		coordinates = [catalog[name] for name in coordinate_names]
		if any(has_masked_or_complex_values(value) for value in coordinates):
			raise ValueError('Posterior coordinates must be unmasked and real.')
		coordinates = [np.asarray(value) for value in coordinates]
		if any(value.ndim != 1 for value in coordinates):
			raise ValueError('Posterior coordinates must be one-dimensional arrays.')
		matches = associate_reference_catalogs(
			np.column_stack(coordinates), catalog[value_name], references,
			distance_maximum, value_difference_maximum,
		)
		for result, match in zip(results, matches):
			result['matches'].append(match)
	for result in results:
		flat = result['matches']
		for name in ('completeness', 'false_discovery_rate'):
			result[name] = np.asarray([match[name] for match in flat]).reshape(-1, chain_count)
		result['matches'] = [flat[index:index + chain_count] for index in range(0, len(flat), chain_count)]
	return results


def _validate_optional_target(values, size_target, name):
	if values is None:
		return None
	if has_masked_or_complex_values(values):
		raise ValueError('%s must be unmasked and real.' % name)
	values = np.asarray(values, dtype=float)
	if values.ndim != 1 or values.size != size_target:
		raise ValueError('%s must match the target catalog length.' % name)

	return values