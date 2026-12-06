"""Read the published Magellan/FIRE J0020-3653 spectrum."""

import numpy as np
from astropy.io import fits

from pcat.likelihood import gaussian_log_likelihood
from pcat.transdimensional import sample_catalog
from tdpy.numerics import gaussian_peak_profile


def read_spectrum(filename):
    """Return usable observed wavelengths [Angstrom], flux, and standard errors.

    Flux and error use the published units of 1e-17 erg/s/cm^2/Angstrom.
    The released mask is true for usable pixels; masked pixels are omitted.
    """
    with fits.open(filename) as hdus:
        data = hdus[1].data
        good = np.asarray(data['mask'], dtype=bool)
        wavelength = np.asarray(data['wave'][good], dtype=float)
        flux = np.asarray(data['flux'][good], dtype=float)
        inverse_variance = np.asarray(data['ivar'][good], dtype=float)
    if (wavelength.size == 0 or not np.isfinite(wavelength).all()
            or np.any(wavelength <= 0) or not np.isfinite(flux).all()
            or not np.isfinite(inverse_variance).all() or np.any(inverse_variance <= 0)):
        raise ValueError('Usable spectrum pixels require finite wavelengths, flux and positive inverse variance')
    return wavelength, flux, 1.0 / np.sqrt(inverse_variance)


def spectrum_model(wavelength, baseline, catalog):
    """Evaluate a constant continuum plus Gaussian emission components."""
    model = np.full_like(wavelength, baseline, dtype=float)
    for amplitude, center, width in catalog:
        model += amplitude * gaussian_peak_profile(wavelength, center, width)
    return model


def fit_spectrum(wavelength, flux, error, *, number_steps=8000, seed=17):
    """Fit an exploratory Gaussian catalog to every tenth selected pixel."""
    window = (wavelength >= 9600.) & (wavelength <= 10200.)
    wavelength, flux, error = (values[window][::10] for values in (wavelength, flux, error))
    if wavelength.size == 0:
        raise ValueError('No usable samples in the selected wavelength window')

    def log_likelihood(base, catalog):
        return gaussian_log_likelihood(flux, spectrum_model(wavelength, base[0], catalog), error)

    posterior = sample_catalog(
        log_likelihood, [[0., 2.]], [[0., 2.], [9600., 10200.], [5., 200.]],
        maximum_components=3, count_prior_mean=1.5, number_steps=number_steps,
        burn_steps=number_steps // 2, thinning=10, seed=seed,
    )
    return wavelength, flux, error, posterior