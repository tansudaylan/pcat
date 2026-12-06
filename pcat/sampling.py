"""Stable public entry points for the PCAT sampling engine.

The implementation remains in :mod:`pcat.main` while that legacy module is
gradually decomposed. New integrations should import sampling operations here.
"""

from .main import init, init_image, sample, sample_parallel
from .fixed import continue_fixed_chains, sample_allesfitter_pcat, sample_fixed, sample_fixed_chains, sample_posterior
from .transdimensional import continue_catalog, sample_catalog

__all__ = [
	"init",
	"init_image",
	"continue_catalog",
	"continue_fixed_chains",
	"sample",
	"sample_allesfitter_pcat",
	"sample_fixed",
	"sample_fixed_chains",
	"sample_parallel",
	"sample_catalog",
	"sample_posterior",
]