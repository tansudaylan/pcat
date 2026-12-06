"""Birth/death posterior sampling for variable catalogs with custom likelihoods."""

import copy
import math

import numpy as np
from scipy.special import gammaln
from tdpy.numerics import has_masked_or_complex_values
from tdpy.statistics import sum_log_density

from .proposals import normalize_log_weights


def poisson_count_log_weights(counts, mean):
    """Return Poisson count log weights without the count-independent term."""
    return counts * np.log(mean) - gammaln(counts + 1)


def sample_catalog_abc(observed, draw_prior, simulate, distance, *, tolerance,
                       number_samples=1000, maximum_proposals=100000, seed=None):
    """Draw independent rejection-ABC samples from a hierarchical catalog prior.

    ``draw_prior(rng)`` returns a one-dimensional hyperparameter array and a
    two-dimensional catalog whose row count may vary. ``simulate`` receives
    copies of those arrays and the generator. ``distance(observed, simulated)``
    returns a nonnegative scalar. Accepted draws target the supplied prior
    weighted by the probability that the distance is at most ``tolerance``.
    """
    if not all(callable(callback) for callback in (draw_prior, simulate, distance)):
        raise TypeError('Prior, simulator, and distance must be callable')
    for value in (number_samples, maximum_proposals):
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 1:
            raise ValueError('Sample and proposal counts must be positive integers')
    if maximum_proposals < number_samples:
        raise ValueError('maximum_proposals must be at least number_samples')
    if has_masked_or_complex_values(tolerance):
        raise ValueError('Tolerance must be an unmasked, finite, nonnegative real scalar')
    threshold = np.asarray(tolerance)
    if threshold.shape != () or threshold.dtype.kind not in 'iuf' or not np.isfinite(threshold) or threshold < 0:
        raise ValueError('Tolerance must be an unmasked, finite, nonnegative real scalar')
    threshold = threshold.item()
    threshold_ratio = threshold.as_integer_ratio() if isinstance(threshold, (float, np.floating)) else None
    generator = np.random.default_rng(seed)
    accepted_base, accepted_catalogs, accepted_distances = [], [], []
    base_shape = component_count = None
    for proposal_index in range(maximum_proposals):
        base, catalog = draw_prior(generator)
        if any(has_masked_or_complex_values(value) for value in (base, catalog)):
            raise ValueError('Prior draws must contain unmasked real arrays')
        base, catalog = np.asarray(base), np.asarray(catalog)
        if (base.ndim != 1 or catalog.ndim != 2 or catalog.shape[1] == 0
                or base.dtype.kind not in 'iuf' or catalog.dtype.kind not in 'iuf'
                or not np.isfinite(base).all() or not np.isfinite(catalog).all()):
            raise ValueError('Prior draws require finite real hyperparameters and a two-dimensional catalog')
        if base_shape is None:
            base_shape, component_count = base.shape, catalog.shape[1]
        if base.shape != base_shape or catalog.shape[1] != component_count:
            raise ValueError('Prior draws must keep the hyperparameter and component dimensions fixed')
        simulated = simulate(base.copy(), catalog.copy(), generator)
        discrepancy = distance(observed, simulated)
        if has_masked_or_complex_values(discrepancy):
            raise ValueError('Distance must be an unmasked, finite, nonnegative real scalar')
        discrepancy = np.asarray(discrepancy)
        if (discrepancy.shape != () or discrepancy.dtype.kind not in 'iuf'
                or not np.isfinite(discrepancy) or discrepancy < 0):
            raise ValueError('Distance must be an unmasked, finite, nonnegative real scalar')
        value = discrepancy.item()
        if isinstance(value, int) and threshold_ratio is not None:
            accepted = value * threshold_ratio[1] <= threshold_ratio[0]
        elif isinstance(threshold, int) and isinstance(value, (float, np.floating)):
            numerator, denominator = value.as_integer_ratio()
            accepted = numerator <= threshold * denominator
        else:
            accepted = value <= threshold
        if accepted:
            accepted_base.append(base.copy())
            accepted_catalogs.append(catalog.copy())
            accepted_distances.append(discrepancy[()])
            if len(accepted_base) == number_samples:
                distances = np.asarray(accepted_distances)
                if distances.dtype.kind == 'f' and any(
                        isinstance(value, np.integer) and int(value) != int(converted)
                        for value, converted in zip(accepted_distances, distances)):
                    distances = np.asarray(accepted_distances, dtype=object)
                base_samples = np.stack(accepted_base)
                if base_samples.dtype.kind == 'f' and any(
                        int(value) != int(converted)
                        for sample, row in zip(accepted_base, base_samples)
                        if sample.dtype.kind in 'iu'
                        for value, converted in zip(sample, row)):
                    base_samples = np.stack([sample.astype(object) for sample in accepted_base])
                return {'base_samples': base_samples, 'catalog_samples': accepted_catalogs,
                        'component_counts': np.array([len(sample) for sample in accepted_catalogs]),
                        'distances': distances, 'proposal_count': proposal_index + 1}
    raise RuntimeError(f'ABC accepted {len(accepted_base)} of {number_samples} samples in {maximum_proposals} proposals')


def sample_catalog(
    log_likelihood, base_bounds, component_bounds,
    *, maximum_components=3, count_prior_mean=1.0, number_steps=12000,
    burn_steps=4000, thinning=10, proposal_fraction=0.05, seed=None,
    initial_base=None, draw_component=None, log_component_density=None,
    draw_catalog=None, log_catalog_density=None, catalog_move_probability=0.8,
    initial_catalog=None, capture_rng_state=False, _initial_rng_state=None,
    _expected_initial_log_posterior=None,
):
    """Sample a custom-likelihood catalog with finite uniform parameter priors.

    The count prior is Poisson, normalized over 0..maximum_components. Catalog
    rows are exchangeable. Births draw a row from its normalized prior and insert
    it at a random position; deaths choose a row uniformly. Hastings factors
    include state-dependent move probabilities, row-selection probabilities,
    and the birth density. The augmentation Jacobian is one. Within-dimension
    proposals reflect at prior bounds. This routine is single-chain and does
    not perform evidence estimation or establish convergence.

    Optional ``draw_component(base, catalog, generator)`` returns one component
    in physical coordinates. Its paired ``log_component_density(base, catalog,
    component)`` returns the normalized log density in those coordinates. A
    removal evaluates this density using the catalog after removing the object.

    Optional independent ``draw_catalog(generator)`` returns a base vector and
    complete ordered catalog. ``log_catalog_density(base, catalog)`` evaluates
    its normalized joint density, including the probability of the source count.
    These fixed-distribution suggestions replace a fraction of ordinary steps.

    ``initial_base`` and ``initial_catalog`` can start a new chain at a retained
    state. Set ``capture_rng_state`` to retain the generator state associated
    with the last saved sample for an optional continuation.
    """

    if any(has_masked_or_complex_values(value)
           for value in (count_prior_mean, proposal_fraction, catalog_move_probability)):
        raise ValueError('Sampler settings must contain unmasked real values')
    if (draw_component is None) != (log_component_density is None):
        raise ValueError('Component selection requires both draw and density functions')
    if draw_component is not None and not (callable(draw_component) and callable(log_component_density)):
        raise ValueError('Component draw and density functions must be callable')
    if (draw_catalog is None) != (log_catalog_density is None):
        raise ValueError('Catalog selection requires both draw and density functions')
    if draw_catalog is not None and not (callable(draw_catalog) and callable(log_catalog_density)):
        raise ValueError('Catalog draw and density functions must be callable')
    if not np.isfinite(catalog_move_probability) or not 0.0 <= catalog_move_probability <= 1.0:
        raise ValueError('catalog_move_probability must lie between zero and one')
    if any(has_masked_or_complex_values(value)
           or (isinstance(value, np.ndarray) and value.dtype.kind == 'O'
               and any(has_masked_or_complex_values(item) for item in value.flat))
              for value in (base_bounds, component_bounds, initial_base, initial_catalog)):
          raise ValueError('Prior bounds and initial values must contain unmasked real values')
    base_bounds = np.asarray(base_bounds, dtype=float)
    component_bounds = np.asarray(component_bounds, dtype=float)
    for bounds in (base_bounds, component_bounds):
        if (bounds.ndim != 2 or bounds.shape[1] != 2 or bounds.shape[0] == 0
                or not np.isfinite(bounds).all() or np.any(bounds[:, 1] <= bounds[:, 0])):
            raise ValueError('Parameter bounds must be finite increasing [minimum, maximum] pairs')
    for value in (maximum_components, number_steps, burn_steps, thinning):
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
            raise ValueError('Counts and iteration settings must be integers')
    if maximum_components < 0 or not 0 <= burn_steps < number_steps or thinning < 1:
        raise ValueError('Provide nonnegative count bounds, burn < steps, and positive thinning')
    if not np.isfinite(count_prior_mean) or count_prior_mean <= 0:
        raise ValueError('count_prior_mean must be finite and positive')
    if not np.isfinite(proposal_fraction) or proposal_fraction <= 0:
        raise ValueError('proposal_fraction must be finite and positive')
    if not isinstance(capture_rng_state, (bool, np.bool_)):
        raise ValueError('capture_rng_state must be a boolean')
    if _initial_rng_state is not None and seed is not None:
        raise ValueError('Restoring an RNG state cannot also use a seed')
    if _initial_rng_state is None:
        generator = np.random.default_rng(seed)
    else:
        bit_generators = {kind.__name__: kind for kind in
                          (np.random.PCG64, np.random.PCG64DXSM, np.random.MT19937,
                           np.random.Philox, np.random.SFC64)}
        try:
            generator = np.random.Generator(bit_generators[_initial_rng_state['bit_generator']](0))
            generator.bit_generator.state = copy.deepcopy(_initial_rng_state)
        except (TypeError, ValueError, KeyError, OverflowError) as error:
            raise ValueError('Invalid saved RNG state') from error
    base = generator.uniform(base_bounds[:, 0], base_bounds[:, 1]) if initial_base is None else np.asarray(initial_base, dtype=float).copy()
    if (base.shape != (base_bounds.shape[0],) or not np.isfinite(base).all()
            or np.any(base < base_bounds[:, 0]) or np.any(base > base_bounds[:, 1])):
        raise ValueError('Initial base parameters must lie inside their bounds')
    catalog = (np.empty((0, component_bounds.shape[0])) if initial_catalog is None
               else np.asarray(initial_catalog, dtype=float).copy())
    if (catalog.ndim != 2 or catalog.shape[1] != component_bounds.shape[0]
            or len(catalog) > maximum_components or not np.isfinite(catalog).all()
            or np.any(catalog < component_bounds[:, 0]) or np.any(catalog > component_bounds[:, 1])):
        raise ValueError('Initial catalog must contain finite real parameters inside the bounds')
    counts = np.arange(maximum_components + 1)
    log_count_prior = poisson_count_log_weights(counts, count_prior_mean)
    log_count_prior = normalize_log_weights(log_count_prior)
    log_component_volume = sum_log_density(np.diff(component_bounds, axis=1)[:, 0])
    log_birth_density = -log_component_volume

    def posterior(current_base, current_catalog):
        likelihood = log_likelihood(current_base, current_catalog)
        if np.ma.is_masked(likelihood):
            raise ValueError('Likelihood must return an unmasked real value')
        if isinstance(likelihood, np.ndarray) and likelihood.ndim == 0 and likelihood.dtype.kind == 'O':
            likelihood = likelihood.item()
        if np.iscomplexobj(likelihood):
            raise ValueError('Likelihood must return an unmasked real value')
        likelihood = float(likelihood)
        if np.isnan(likelihood) or likelihood == np.inf:
            raise ValueError('Likelihood must return a finite value or negative infinity')
        return likelihood + log_count_prior[len(current_catalog)] - len(current_catalog) * log_component_volume

    def move_probabilities(count):
        weights = np.array([0.5, 0.25 if count < maximum_components else 0.0,
                            0.25 if count > 0 else 0.0])
        return weights / weights.sum()

    def reflected(value, lower, upper):
        width = upper - lower
        phase = (value - lower) % (2.0 * width)
        return lower + min(phase, 2.0 * width - phase)

    def component_density(current_base, current_catalog, component):
        if log_component_density is None:
            return log_birth_density
        density = log_component_density(current_base.copy(), current_catalog.copy(), component.copy())
        if has_masked_or_complex_values(density):
            raise ValueError('Component log density must be a real scalar below positive infinity')
        density = np.asarray(density)
        if (density.shape != () or density.dtype.kind not in 'iuf'
                or np.isnan(density) or density == np.inf):
            raise ValueError('Component log density must be a real scalar below positive infinity')
        return float(density)

    current_posterior = posterior(base, catalog)
    if not np.isfinite(current_posterior):
        raise ValueError('Initial catalog state must have a finite likelihood')
    if _expected_initial_log_posterior is not None:
        expected = float(_expected_initial_log_posterior)
        tolerance = max(1.e-12, 8. * math.ulp(max(abs(current_posterior), abs(expected))))
        with np.errstate(over='ignore', invalid='ignore'):
            difference = abs(np.longdouble(current_posterior) - np.longdouble(expected))
        if not math.isfinite(expected) or difference > tolerance:
            raise ValueError('The supplied model does not reproduce the saved log posterior')
    base_samples, catalogs, log_samples, count_trace = [], [], [], []
    endpoint_rng_state = None
    last_retained_step = burn_steps + ((number_steps - burn_steps - 1) // thinning) * thinning
    move_names = ('within', 'birth', 'death') + (('catalog',) if draw_catalog is not None else ())
    proposals = np.zeros(len(move_names), dtype=int)
    acceptances = np.zeros(len(move_names), dtype=int)
    current_catalog_density = None
    for step in range(number_steps):
        count = len(catalog)
        if draw_catalog is not None and generator.random() < catalog_move_probability:
            move = 3
            probabilities = None
        else:
            probabilities = move_probabilities(count)
            move = generator.choice(3, p=probabilities)
        proposals[move] += 1
        proposed_base, proposed_catalog = base.copy(), catalog.copy()
        log_hastings = 0.0
        if move == 3:
            proposed_base, proposed_catalog = draw_catalog(generator)
            if any(has_masked_or_complex_values(value) for value in (proposed_base, proposed_catalog)):
                raise ValueError('Suggested catalog must contain finite real parameters inside the bounds')
            proposed_base = np.asarray(proposed_base, dtype=float)
            proposed_catalog = np.asarray(proposed_catalog, dtype=float)
            if (proposed_base.shape != base.shape or proposed_catalog.ndim != 2
                    or proposed_catalog.shape[1] != component_bounds.shape[0]
                    or len(proposed_catalog) > maximum_components
                    or not np.isfinite(proposed_base).all() or not np.isfinite(proposed_catalog).all()
                    or np.any(proposed_base < base_bounds[:, 0]) or np.any(proposed_base > base_bounds[:, 1])
                    or np.any(proposed_catalog < component_bounds[:, 0]) or np.any(proposed_catalog > component_bounds[:, 1])):
                raise ValueError('Suggested catalog must contain finite real parameters inside the bounds')
            densities = [current_catalog_density]
            candidates = [(proposed_base, proposed_catalog)]
            if current_catalog_density is None:
                densities = []
                candidates.insert(0, (base, catalog))
            for candidate_base, candidate_catalog in candidates:
                value = log_catalog_density(candidate_base.copy(), candidate_catalog.copy())
                if has_masked_or_complex_values(value):
                    raise ValueError('Catalog selection log density must be finite and real')
                value = np.asarray(value)
                if value.shape != () or value.dtype.kind not in 'iuf' or not np.isfinite(value):
                    raise ValueError('Catalog selection log density must be finite and real')
                densities.append(float(value))
            current_catalog_density = densities[0]
            log_hastings = densities[0] - densities[1]
        elif move == 1:
            if draw_component is None:
                row = generator.uniform(component_bounds[:, 0], component_bounds[:, 1])
            else:
                row = draw_component(base.copy(), catalog.copy(), generator)
                if has_masked_or_complex_values(row):
                    raise ValueError('Suggested component must contain finite real parameters inside the bounds')
                row = np.asarray(row, dtype=float)
                if (row.shape != (component_bounds.shape[0],) or not np.isfinite(row).all()
                        or np.any(row < component_bounds[:, 0]) or np.any(row > component_bounds[:, 1])):
                    raise ValueError('Suggested component must contain finite real parameters inside the bounds')
            birth_density = component_density(base, catalog, row)
            if not np.isfinite(birth_density):
                raise ValueError('A generated component must have finite selection log density')
            position = generator.integers(count + 1)
            proposed_catalog = np.insert(catalog, position, row, axis=0)
            log_hastings = np.log(move_probabilities(count + 1)[2]) - np.log(probabilities[1]) - birth_density
        elif move == 2:
            position = generator.integers(count)
            proposed_catalog = np.delete(catalog, position, axis=0)
            birth_density = component_density(proposed_base, proposed_catalog, catalog[position])
            log_hastings = np.log(move_probabilities(count - 1)[1]) - np.log(probabilities[2]) + birth_density
        else:
            coordinate = generator.integers(base.size + catalog.size)
            if coordinate < base.size:
                bounds = base_bounds[coordinate]
                value = base[coordinate] + generator.normal() * proposal_fraction * (bounds[1] - bounds[0])
                proposed_base[coordinate] = reflected(value, *bounds)
            else:
                row, column = divmod(coordinate - base.size, component_bounds.shape[0])
                bounds = component_bounds[column]
                value = catalog[row, column] + generator.normal() * proposal_fraction * (bounds[1] - bounds[0])
                proposed_catalog[row, column] = reflected(value, *bounds)
        proposed_posterior = posterior(proposed_base, proposed_catalog)
        if np.log(generator.random()) < proposed_posterior - current_posterior + log_hastings:
            base, catalog, current_posterior = proposed_base, proposed_catalog, proposed_posterior
            acceptances[move] += 1
            current_catalog_density = densities[1] if move == 3 else None
        count_trace.append(len(catalog))
        if step >= burn_steps and (step - burn_steps) % thinning == 0:
            base_samples.append(base.copy())
            catalogs.append(catalog.copy())
            log_samples.append(current_posterior)
            if capture_rng_state and step == last_retained_step:
                endpoint_rng_state = copy.deepcopy(generator.bit_generator.state)
    result = {
        'base_samples': np.asarray(base_samples), 'catalog_samples': catalogs,
        'component_counts': np.asarray([len(sample) for sample in catalogs]),
        'count_trace': np.asarray(count_trace), 'log_posterior': np.asarray(log_samples),
        'proposal_counts': dict(zip(move_names, proposals)),
        'acceptance_counts': dict(zip(move_names, acceptances)),
    }
    if capture_rng_state:
        result['endpoint_rng_state'] = endpoint_rng_state
    return result


def continue_catalog(previous, log_likelihood, base_bounds, component_bounds, *, seed, append=False,
                     restore_rng=False, **options):
    """Start a new catalog chain at the last retained state of ``previous``.

    The saved endpoint posterior is checked against the supplied model, but this
    cannot establish model identity. A fresh seed initializes a new generator.
    ``restore_rng=True`` instead restores a previously captured endpoint state
    and requires ``seed=None``. By default the returned segment is separate;
    ``append=True`` combines it with the validated prior history and records
    the retained-sample and step counts of each segment. The old step trace can
    extend past the retained endpoint from which the new run starts.
    """
    if not isinstance(previous, dict) or not all(key in previous for key in (
            'base_samples', 'catalog_samples', 'component_counts', 'log_posterior')):
        raise ValueError('Previous result must contain aligned retained samples')
    if any(has_masked_or_complex_values(previous[key]) for key in (
            'base_samples', 'component_counts', 'log_posterior')):
        raise ValueError('Previous retained samples must be unmasked and real')
    base = np.asarray(previous['base_samples'])
    counts = np.asarray(previous['component_counts'])
    log_posterior = np.asarray(previous['log_posterior'])
    catalogs = previous['catalog_samples']
    if (base.ndim != 2 or base.shape[0] == 0 or base.dtype.kind != 'f'
            or not np.isfinite(base).all() or counts.shape != (len(base),)
            or counts.dtype.kind not in 'iu' or np.any(counts < 0)
            or log_posterior.shape != (len(base),) or log_posterior.dtype.kind != 'f'
            or not np.isfinite(log_posterior).all()
            or not isinstance(catalogs, (list, tuple)) or len(catalogs) != len(base)):
        raise ValueError('Previous result must contain aligned finite retained samples')
    if has_masked_or_complex_values(catalogs[-1]) or np.ndim(catalogs[-1]) != 2:
        raise ValueError('Previous endpoint catalog must be an unmasked real matrix')
    if len(catalogs[-1]) != counts[-1]:
        raise ValueError('Previous endpoint catalog count does not match the retained count')
    if not isinstance(restore_rng, (bool, np.bool_)):
        raise ValueError('restore_rng must be a boolean')
    if restore_rng and (seed is not None or previous.get('endpoint_rng_state') is None):
        raise ValueError('RNG restoration requires a saved endpoint state and seed=None')
    if not restore_rng and (isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)) or seed < 0):
        raise ValueError('Continuation requires a nonnegative integer seed')
    if any(name in options for name in ('initial_base', 'initial_catalog', 'burn_steps',
                                        '_initial_rng_state', '_expected_initial_log_posterior')):
        raise ValueError('Continuation supplies its own initial state and zero burn-in')
    if restore_rng:
        if ('capture_rng_state' in options and
                (not isinstance(options['capture_rng_state'], (bool, np.bool_)) or not options['capture_rng_state'])):
            raise ValueError('RNG restoration requires capturing the new endpoint state')
        options['capture_rng_state'] = True
    if not isinstance(append, (bool, np.bool_)):
        raise ValueError('append must be a boolean')
    if append:
        trace = previous.get('count_trace')
        proposed = previous.get('proposal_counts')
        accepted = previous.get('acceptance_counts')
        if has_masked_or_complex_values(trace):
            raise ValueError('Previous count trace and proposal statistics must be valid')
        trace = np.asarray(trace)
        if (trace.ndim != 1 or trace.dtype.kind not in 'iu' or np.any(trace < 0)
                or not isinstance(proposed, dict) or not isinstance(accepted, dict)
                or set(proposed) != set(accepted)
                or not {'within', 'birth', 'death'} <= set(proposed)
                or not set(proposed) <= {'within', 'birth', 'death', 'catalog'}):
            raise ValueError('Previous count trace and proposal statistics must be valid')
        if (any(isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 0
                for mapping in (proposed, accepted) for value in mapping.values())
                or any(int(accepted[move]) > int(proposed[move]) for move in proposed)
                or sum(int(value) for value in proposed.values()) != len(trace)):
            raise ValueError('Previous count trace and proposal statistics must be valid')
        if any(has_masked_or_complex_values(value)
               or (isinstance(value, np.ndarray) and value.dtype.kind == 'O'
                   and any(has_masked_or_complex_values(item) for item in value.flat))
               for value in (base_bounds, component_bounds)):
            raise ValueError('Prior bounds must contain unmasked real values')
        try:
            prior_base = np.asarray(base_bounds, dtype=float)
            prior_component = np.asarray(component_bounds, dtype=float)
        except (TypeError, ValueError) as error:
            raise ValueError('Prior bounds must contain unmasked real values') from error
        component_count = np.shape(catalogs[-1])[1]
        for bounds, dimension in ((prior_base, base.shape[1]), (prior_component, component_count)):
            if (bounds.shape != (dimension, 2) or not np.isfinite(bounds).all()
                    or np.any(bounds[:, 1] <= bounds[:, 0])):
                raise ValueError('Parameter bounds must be finite increasing [minimum, maximum] pairs')
        maximum = options.get('maximum_components', 3)
        if isinstance(maximum, (bool, np.bool_)) or not isinstance(maximum, (int, np.integer)) or maximum < 0:
            raise ValueError('maximum_components must be a nonnegative integer')
        if (np.any(base < prior_base[:, 0]) or np.any(base > prior_base[:, 1])
                or np.any(counts > maximum) or np.any(trace > maximum)):
            raise ValueError('Previous retained samples and count trace must lie within the supplied prior bounds')
        for sample, count in zip(catalogs, counts):
            if has_masked_or_complex_values(sample):
                raise ValueError('Previous catalog samples must be finite unmasked real matrices matching their counts')
            sample = np.asarray(sample)
            if (sample.shape != (count, component_count) or sample.dtype.kind not in 'iuf'
                    or not np.isfinite(sample).all() or np.any(sample < prior_component[:, 0])
                    or np.any(sample > prior_component[:, 1])):
                raise ValueError('Previous catalog samples must be finite unmasked real matrices matching their counts')
        lengths = previous.get('segment_lengths', {'retained': [len(base)], 'steps': [len(trace)]})
        if (not isinstance(lengths, dict) or set(lengths) != {'retained', 'steps'}
                or not all(isinstance(lengths[key], (list, tuple)) for key in lengths)
                or not lengths['retained'] or len(lengths['retained']) != len(lengths['steps'])
                or any(isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 1
                       for values in lengths.values() for value in values)
                or sum(int(value) for value in lengths['retained']) != len(base)
                or sum(int(value) for value in lengths['steps']) != len(trace)):
            raise ValueError('Previous segment lengths must match the retained samples and step trace')
    segment = sample_catalog(
        log_likelihood, base_bounds, component_bounds, initial_base=base[-1].copy(),
        initial_catalog=catalogs[-1], _expected_initial_log_posterior=log_posterior[-1],
        burn_steps=0, seed=None if restore_rng else int(seed),
        _initial_rng_state=previous['endpoint_rng_state'] if restore_rng else None, **options,
    )
    if not append:
        return segment
    result = {
        'base_samples': np.concatenate((base, segment['base_samples'])),
        'catalog_samples': [np.asarray(sample).copy() for sample in catalogs] + segment['catalog_samples'],
        'component_counts': np.concatenate((counts, segment['component_counts'])),
        'count_trace': np.concatenate((trace, segment['count_trace'])),
        'log_posterior': np.concatenate((log_posterior, segment['log_posterior'])),
        'proposal_counts': {move: int(proposed.get(move, 0)) + int(segment['proposal_counts'].get(move, 0))
                                                        for move in dict.fromkeys((*proposed, *segment['proposal_counts']))},
        'acceptance_counts': {move: int(accepted.get(move, 0)) + int(segment['acceptance_counts'].get(move, 0))
                                                            for move in dict.fromkeys((*accepted, *segment['acceptance_counts']))},
                'segment_lengths': {'retained': [*lengths['retained'], len(segment['base_samples'])],
                                                        'steps': [*lengths['steps'], len(segment['count_trace'])]},
    }
    if 'endpoint_rng_state' in segment:
        result['endpoint_rng_state'] = segment['endpoint_rng_state']
    return result