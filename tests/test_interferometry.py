import numpy as np
import pytest
from astropy import units as u
from scipy.special import jn_zeros
from scipy.stats import ncx2, rice

from pcat.interferometry import (
    profile_ring_likelihood, thin_ring_visibility_amplitude, visibility_amplitude_log_likelihood,
)


def test_thin_ring_zero_baseline_and_first_null():
    diameter = 40.0
    first_null = jn_zeros(0, 1)[0] / (np.pi * diameter * u.uas.to(u.rad))
    baseline = np.array([0., first_null])
    original = baseline.copy()
    amplitude = thin_ring_visibility_amplitude(baseline, 2.0, diameter)
    np.testing.assert_allclose(amplitude, [2., 0.], atol=1e-14)
    np.testing.assert_array_equal(baseline, original)


def test_visibility_likelihood_matches_scipy_rice_density():
    observed = np.array([0.3, 1., 2.])
    expected = np.array([0.2, 0.9, 2.1])
    uncertainty = np.array([0.05, 0.1, 0.2])
    originals = [value.copy() for value in (observed, expected, uncertainty)]
    actual = visibility_amplitude_log_likelihood(observed, expected, uncertainty)
    assert actual == pytest.approx(np.sum(rice.logpdf(observed, expected / uncertainty, scale=uncertainty)))
    for value, original in zip((observed, expected, uncertainty), originals):
        np.testing.assert_array_equal(value, original)


def test_visibility_likelihood_remains_finite_in_real_data_tail():
    observed = np.array([0.15033433])
    expected = np.array([0.4026143157507676])
    uncertainty = np.array([0.00471922])
    reference = (ncx2.logpdf((observed / uncertainty)**2, 2, (expected / uncertainty)**2)
                 + np.log(2 * observed / uncertainty**2)).sum()
    assert visibility_amplitude_log_likelihood(observed, expected, uncertainty) == pytest.approx(reference)


def test_visibility_likelihood_handles_zero_expected_amplitude():
    observed = np.array([0.2, 1.0])
    expected = np.zeros(2)
    uncertainty = np.array([0.1, 0.3])
    reference = np.sum(rice.logpdf(observed, 0., scale=uncertainty))
    assert visibility_amplitude_log_likelihood(observed, expected, uncertainty) == pytest.approx(reference)


@pytest.mark.parametrize('container', [lambda value: value, lambda value: [value]])
def test_visibility_likelihood_handles_extreme_finite_inputs_without_nan(container):
    with np.errstate(all='raise'):
        impossible = visibility_amplitude_log_likelihood(container(1.), container(0.), container(1e-310))
        matched = visibility_amplitude_log_likelihood(container(1.), container(1.), container(1e-200))
    assert impossible == -np.inf
    assert matched == pytest.approx(-np.log(1e-200) - 0.5 * np.log(2 * np.pi))


def test_ring_likelihood_profile_matches_direct_flux_grid():
    baseline = np.linspace(0., 8.e9, 20)
    observed = thin_ring_visibility_amplitude(baseline, 1.2, 40.)
    uncertainty = np.full(baseline.shape, 0.05)
    diameters = np.array([30., 40., 50.])
    originals = [value.copy() for value in (baseline, observed, uncertainty, diameters)]
    fluxes, values = profile_ring_likelihood(baseline, observed, uncertainty, diameters, (0.5, 2.))
    flux_grid = np.linspace(0.5, 2., 3001)
    for index, diameter in enumerate(diameters):
        unit = thin_ring_visibility_amplitude(baseline, 1., diameter)
        grid_values = [visibility_amplitude_log_likelihood(observed, unit * flux, uncertainty)
                       for flux in flux_grid]
        assert values[index] >= max(grid_values) - 1e-7
        assert abs(fluxes[index] - flux_grid[np.argmax(grid_values)]) <= 0.001
    assert np.argmax(values) == 1
    for value, original in zip((baseline, observed, uncertainty, diameters), originals):
        np.testing.assert_array_equal(value, original)


@pytest.mark.parametrize('observation,bounds,expected_flux', [
    (2., (0.5, 1.), 1.),
    (0.1, (0.5, 2.), 0.5),
])
def test_ring_likelihood_profile_includes_flux_boundaries(observation, bounds, expected_flux):
    baseline = np.array([0., 1.e9])
    observed = np.full(2, observation)
    uncertainty = np.full(2, 0.1)
    fluxes, values = profile_ring_likelihood(baseline, observed, uncertainty, [40.], bounds)
    expected = thin_ring_visibility_amplitude(baseline, expected_flux, 40.)
    reference = np.sum(rice.logpdf(observed, expected / uncertainty, scale=uncertainty))
    assert fluxes[0] == expected_flux
    assert values[0] == pytest.approx(reference)


@pytest.mark.parametrize('diameters,bounds', [
    ([], (0.5, 2.)), ([40., 30.], (0.5, 2.)), ([40., np.nan], (0.5, 2.)),
    ([40.], (0., 2.)), ([40.], (2., 1.)), (np.ma.array([40.], mask=[True]), (0.5, 2.)),
    (np.array([50, 40], dtype=np.uint64), (0.5, 2.)), ([True, 40.], (0.5, 2.)),
    ([40.], (True, 2.)),
])
def test_ring_likelihood_profile_rejects_invalid_grid(diameters, bounds):
    with pytest.raises(ValueError):
        profile_ring_likelihood([0., 1.], [1., 1.], [0.1, 0.1], diameters, bounds)


@pytest.mark.parametrize('bad_value', [np.nan, np.inf, -1., 1 + 1j, True, np.ma.masked])
def test_ring_rejects_invalid_baselines(bad_value):
    with pytest.raises(ValueError):
        thin_ring_visibility_amplitude([bad_value], 1., 40.)


@pytest.mark.parametrize('bad_value', [0., -1., np.nan, np.inf, 1 + 1j, True, np.ma.masked])
@pytest.mark.parametrize('index', [1, 2])
def test_ring_rejects_invalid_parameters(index, bad_value):
    values = [np.array([0., 1.]), 1., 40.]
    values[index] = bad_value
    with pytest.raises(ValueError):
        thin_ring_visibility_amplitude(*values)


@pytest.mark.parametrize('observed,expected,uncertainty', [
    ([1.], [1., 2.], [0.1]), ([1.], [1.], [0.]), ([-1.], [1.], [0.1]),
    ([1.], [-1.], [0.1]), ([np.nan], [1.], [0.1]),
    (np.ma.array([1.], mask=[True]), [1.], [0.1]),
])
def test_visibility_likelihood_rejects_invalid_inputs(observed, expected, uncertainty):
    with pytest.raises(ValueError):
        visibility_amplitude_log_likelihood(observed, expected, uncertainty)


def test_pcat_samples_synthetic_ring_amplitudes(tmp_path):
    from pcat.fixed import sample_fixed_chains

    baseline = np.linspace(0., 8.e9, 32)
    expected = thin_ring_visibility_amplitude(baseline, 1.2, 40.)
    uncertainty = np.full(baseline.shape, 0.1)
    observed = rice.rvs(expected / uncertainty, scale=uncertainty, random_state=np.random.default_rng(42))

    def likelihood(parameters, state):
        model = thin_ring_visibility_amplitude(state['baseline'], parameters[0], parameters[1])
        return visibility_amplitude_log_likelihood(state['observed'], model, state['uncertainty'])

    state = {'baseline': baseline, 'observed': observed, 'uncertainty': uncertainty}
    chains, log_probability = sample_fixed_chains(
        state, likelihood, None, ('flux', 'diameter'), ('self', 'self'),
        (0.1, 10.), (3., 80.), None, None, None, 1, 24, 6,
        pathbase=tmp_path, seed=42, booldiag=False,
    )
    assert chains.shape == (1, 24, 2)
    assert np.isfinite(chains).all() and np.isfinite(log_probability).all()


def test_eht_notebook_runs_with_offline_synthetic_tables(tmp_path):
    import base64
    from io import BytesIO
    from pathlib import Path
    import sys
    from PIL import Image
    from tdpy.verbosity import print

    nbformat = pytest.importorskip('nbformat')
    nbclient = pytest.importorskip('nbclient')
    from jupyter_client import KernelManager
    from jupyter_client.kernelspec import KernelSpec

    path = Path(__file__).parents[1] / 'examples' / 'eht_visibility' / 'eht_visibility.ipynb'
    print(f'Reading from {path}...')
    original = path.read_bytes()
    notebook = nbformat.reads(original.decode('utf-8'), as_version=4)
    nbformat.validate(notebook)
    assert all(cell.metadata['id'] == cell.id and cell.metadata['language'] for cell in notebook.cells)
    assert all(not cell.get('outputs') for cell in notebook.cells)
    setup = '''
from io import BytesIO
import urllib.request
def fake_urlopen(url, timeout):
    target = 'SGRA' if 'SGRA' in url else 'M87'
    header = f'#SRC:{target},DATE(MJD):57849,FREQ:227.0707GHz\\n'
    columns = '#time(UTC),T1,T2,U(lambda),V(lambda),Iamp(Jy),Iphase(d),Isigma(Jy)\\n'
    rows = ''.join(f'{index},AA,PV,{index * 1e9},0,{1.0 / (index + 1)},0,0.1\\n' for index in range(8))
    return BytesIO((header + columns + rows).encode())
urllib.request.urlopen = fake_urlopen
'''
    notebook.cells.insert(0, nbformat.v4.new_code_cell(setup))
    sampling = next(cell for cell in notebook.cells if 'sample_fixed_chains(' in cell.source)
    assert '2, 1000, 500,' in sampling.source
    sampling.source = sampling.source.replace('2, 1000, 500,', '2, 24, 6,')
    seeded_sampling = next(cell for cell in notebook.cells if 'profile_seeded_fits = {}' in cell.source)
    assert '2, 1000, 500,' in seeded_sampling.source
    seeded_sampling.source = seeded_sampling.source.replace('2, 1000, 500,', '2, 24, 6,')
    notebook.cells.append(nbformat.v4.new_code_cell(
        "assert set(observations) == {'M87', 'SGRA'}\n"
        "assert all(result['chains'].shape == (2, 24, 2) for result in fits.values())\n"
        "assert all(np.isfinite(result['log_probability']).all() for result in fits.values())\n"
        "assert all(result['chains'].shape == (2, 24, 2) for result in profile_seeded_fits.values())\n"
        "assert all(np.isfinite(result['log_probability']).all() for result in profile_seeded_fits.values())\n"
        "for target, seeded in profile_seeded_fits.items():\n"
        "    profile = profiles[target]\n"
        "    grid_index = np.argmax(profile['log_likelihood'])\n"
        "    expected_initial = np.clip([profile['flux'][grid_index], diameter_grid[grid_index]], [0.050001, 5.000001], [9.999999, 119.999999])\n"
        "    np.testing.assert_array_equal(seeded['initial'], expected_initial)\n"
        "    row = profile_comparison.loc[profile_comparison['Target'] == target].iloc[0]\n"
        "    assert row['Grid start diameter [µas]'] == expected_initial[1]\n"
        "    for result, column in ((fits[target], 'Original best grid log-likelihood gap'), (seeded, 'Seeded best grid log-likelihood gap')):\n"
        "        best = np.unravel_index(np.argmax(result['log_probability']), result['log_probability'].shape)\n"
        "        expected_gap = profile['log_likelihood'][grid_index] - log_likelihood(result['chains'][best], observations[target])\n"
        "        np.testing.assert_allclose(row[column], expected_gap)\n"
        "    assert row['Distinct seeded draws'] == len(np.unique(seeded['chains'].reshape(-1, 2), axis=0))\n"
        "for target, result in fits.items():\n"
        "    for index, column in enumerate(('Flux R-hat', 'Diameter R-hat')):\n"
        "        trace = result['chains'][:, :, index]\n"
        "        within = np.var(trace, axis=1, ddof=1).mean()\n"
        "        between = np.var(trace.mean(axis=1), ddof=1)\n"
        "        reference = np.sqrt((trace.shape[1] - 1) / trace.shape[1] + between / within) if within else (np.inf if between else np.nan)\n"
        "        np.testing.assert_allclose(chain_comparison.loc[chain_comparison['Target'] == target, column].iloc[0], reference, equal_nan=True)\n"
        "for row, result in enumerate(fits.values()):\n"
        "    for column in range(2):\n"
        "        for index, chain in enumerate(result['chains']):\n"
        "            np.testing.assert_array_equal(trace_axes[row, column].lines[index].get_ydata(), chain[:, column])\n"
        "    target = list(fits)[row]\n"
        "    score = profiles[target]['log_likelihood']\n"
        "    plotted = profile_axes[row].collections[0].get_offsets()\n"
        "    np.testing.assert_array_equal(plotted[:, 0], diameter_grid)\n"
        "    np.testing.assert_allclose(plotted[:, 1], np.log10(1. + np.maximum(score.max() - score, 0.)))\n"
        "    for index, chain in enumerate(result['chains']):\n"
        "        np.testing.assert_array_equal(profile_axes[row].lines[index].get_xdata(), [np.median(chain[:, 1])] * 2)\n"
    ))
    manager = KernelManager(kernel_name='python3')
    manager._kernel_spec = KernelSpec(argv=[sys.executable, '-m', 'ipykernel_launcher', '-f', '{connection_file}'],
                                      display_name='Test Python', language='python')
    nbclient.NotebookClient(notebook, km=manager, timeout=120,
                            resources={'metadata': {'path': str(tmp_path)}}).execute()
    images = [output.data['image/png'] for cell in notebook.cells if cell.cell_type == 'code'
              for output in cell.outputs if output.output_type == 'display_data' and 'image/png' in output.data]
    assert len(images) == 3
    for image in images:
        with Image.open(BytesIO(base64.b64decode(image))) as figure:
            assert figure.width > 1000 and figure.height > 500
    print(f'Reading from {path}...')
    assert path.read_bytes() == original