# tests check console narration, which pipelines otherwise suppress
import os

import pytest

os.environ.setdefault('TDPY_VERBOSITY', '1')


@pytest.fixture
def synthetic_spectrum(tmp_path):
	import astropy.io.fits
	import numpy as np

	def create(run_name, edge_count=41, *, edges=None, counts=None, exposure=None, overwrite=False):
		if edges is None:
			edges = np.linspace(1.8e5, 1.82e5, edge_count)
		if counts is None:
			centers = 0.5 * (edges[1:] + edges[:-1])
			counts = np.round(1000. + 800. * np.exp(-0.5 * ((centers - 1.81e5) / 60.)**2))
		if exposure is None:
			exposure = 1. / np.diff(edges)
		path_inpt = tmp_path / run_name / 'data' / 'inpt'
		path_inpt.mkdir(parents=True)
		for name, data in (('sbrt.fits', counts[:, None, None, None].astype(float)),
						   ('expo.fits', exposure[:, None, None])):
			path = path_inpt / name
			print(f'Writing to {path}...')
			astropy.io.fits.writeto(path, data, **({'overwrite': True} if overwrite else {}))
		return edges, counts

	return create


@pytest.fixture
def synthetic_line_model():
	import numpy as np

	def create(edges, *, profile='voig', limits=None):
		if limits is None:
			limits = {'flux': (1e3, 1e6), 'sigm': (20., 200.), 'gamm': (1., 50.)}
		return {
			'typeexpr': 'fire', 'typedata': 'inpt', 'strgexprsbrt': 'sbrt.fits',
			'typeexpo': 'file', 'strgexpo': 'expo.fits', 'binsenerfull': edges,
			'spectype': [profile], 'spatdisttype': ['line'], 'typeelem': ['lghtlinevoig'],
			'dictfitt': {'typeelem': ['lghtlinevoig'], 'spectype': [profile],
			             'sbrtbacknorm': [np.full((edges.size - 1, 1, 1), 1000.)],
			             'listnamediff': ['back0000']},
			'limtparaelem': limits, 'maxmgangdata': 1e-4, 'anlytype': 'spec',
			'fittminmnumbelempop0': 0,
		}

	return create
