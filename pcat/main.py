# plotting

from tdpy.verbosity import print, retr_boolverb
import matplotlib as mpl
mpl.use('agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import seaborn as sns

# numpy
import numpy as np

# scipy
import scipy as sp
import scipy.interpolate
from scipy.special import erfinv, erf
from scipy.stats import poisson as pss
import scipy.fftpack
import scipy.sparse

# jit
from numba import jit

import ctypes

import astropy
import astropy as ap
#from astropy.convolution import convolve_fft, AiryDisk2DKernel

import pickle

# multiprocessing
import multiprocessing as mp

from collections import deque
from copy import deepcopy
from pathlib import Path
from .likelihood import poisson_log_likelihood
from .psf import CubicSubpixelPSF, FieldDependentPSF, _gaussian_sigma_approx
from .proposals import normalize_log_weights

# utilities
import os, time, sys, glob, fnmatch, inspect, traceback, functools, shutil, re

# HealPix
#import healpy as hp

# ignore warnings if not in diagnostic mode
import warnings
    
#seterr(divide='raise', over='raise', invalid='raise')
#seterr(all='raise')
#seterr(under='ignore')
#warnings.simplefilter('ignore')
#np.set_printoptions(linewidth=180)
#sns.set(context='poster', style='ticks', color_codes=True)

import h5py

# utilities

# secondaries
## Symbolic Jacobian calculation
#import sympy

# tdpy
import tdpy
import tdpy.util as tdpy_util
from tdpy.angles import arcseconds_per_radian
from tdpy.paths import make_directory, make_symlink, open_narr
from tdpy.serialization import dump_pickle
from tdpy.grids import unit_interval_midpoints
from tdpy.numerics import arithmetic_midpoint, has_masked_or_complex_values, logmeanexp, logpdf_gaus
from tdpy.statistics import finite_positive_mask, finite_values_mask, median_spacing, standard_gaussian_integral, sum_log_density, sum_of_products, sum_of_squares, sum_squared_residuals_over_variance, uncertainty_from_inverse_variance
from tdpy.astro import rounded_parsec_cm
from tdpy.quadrature import quadrature_components

from tdpy.numerics import bin_centers_from_edges
from tdpy.numerics import quadrature_sum
from tdpy.spectral import evaluate_continuum_spectrum
from tdpy.util import summgene
from .paths import get_repository_path, get_visuals_path, prefix_visual_filename

from .plotting import _pad_animation_text, histogram_frame_limits, plot_grid as plot_grid_native
from .spectral import apply_gaussian_resolving_power, apply_line_spread_function, evaluate_line_profile, spectral_profile_parameters
from .time_series import (
    FLARE_PROFILE_PARAMETERS,
    ROTATING_SPOT_PARAMETERS,
    evaluate_flare_profile,
    evaluate_rotating_spot_profile,
    flare_profile_parameters,
    rotating_spot_parameters,
)

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO_ROOT not in sys.path:
    sys.path.append(_REPO_ROOT)

try:
    import chalcedon
except ImportError:
    chalcedon = None


retr_spec = tdpy.retr_spec


def retr_elem_spec(gdat, typeelem, spectype, dictelem):
    if typeelem == 'lghtlinekepl':
        # Keplerian RV curves [m/s] at the observation times gdat.timervel [day], one column per element
        from tdpy.exoplanet import keplerian_radial_velocity
        return keplerian_radial_velocity(gdat.timervel[:, None], dictelem['elin'][None, :], dictelem['flux'][None, :],
                                         dictelem['ecce'][None, :], dictelem['argp'][None, :], dictelem['phas'][None, :],
                                         getattr(gdat, 'timervelrefr', 0.))
    if spectype in ('flargauss', 'flarexpd', 'flarfred', 'flardav'):
        return evaluate_flare_profile(
            gdat.bctrpara.ener, spectype, dictelem['flux'], dictelem['elin'],
            rise_time=dictelem.get('scalrise'), decay_time=dictelem.get('scalfall'),
            fwhm=dictelem.get('fwhm'))
    if spectype == 'spotrot':
        return evaluate_rotating_spot_profile(
            gdat.bctrpara.ener,
            dictelem['flux'],
            dictelem['elin'],
            dictelem['fwhm'],
            period_days=gdat.spot_period_days,
            reference_time_days=getattr(gdat, 'spot_reference_time_days', 0.0),
        )
    if typeelem.startswith('lghtline'):
        spec = retr_spec(
            gdat, dictelem['flux'], elin=dictelem['elin'], edisintp=getattr(gdat, 'edisintp', None),
            sigm=dictelem.get('sigm'), gamm=dictelem.get('gamm'), frac=dictelem.get('frac'),
            skew=dictelem.get('skew'), spectype=spectype)
        lsftype = getattr(gdat, 'lsftype', 'none')
        if lsftype == 'gaus':
            return apply_gaussian_resolving_power(
                gdat.bctrpara.ener, spec, dictelem['elin'], gdat.lsfresolvingpower)
        if lsftype == 'tabu':
            return apply_line_spread_function(spec, gdat.lsfkernel)
        if lsftype != 'none':
            raise ValueError("lsftype must be 'none', 'gaus', or 'tabu'")
        return spec
    sindcolr = [dictelem['sindcolr%04d' % i] for i in gdat.indxenerinde]
    return retr_spec(gdat, dictelem['flux'], sind=dictelem['sind'], curv=dictelem['curv'],
                     expc=dictelem['expc'], sindcolr=sindcolr, spectype=spectype)


def retr_pathcnfg(pathroot, strgcnfg):
    if not strgcnfg or os.path.basename(strgcnfg) != strgcnfg or strgcnfg in ['.', '..']:
        raise ValueError('Invalid run tag %r.' % strgcnfg)
    return os.path.join(pathroot, strgcnfg)


def retr_pathrun(pathbase, strgcnfg):
    """Return one self-contained run root beneath ``pcat_runs``."""
    pathbase = os.path.normpath(os.fspath(pathbase))
    retr_pathcnfg(pathbase, strgcnfg)
    if os.path.basename(pathbase) == strgcnfg:
        return pathbase
    if os.path.basename(pathbase) != 'pcat_runs':
        pathbase = os.path.join(pathbase, 'pcat_runs')
    return retr_pathcnfg(pathbase, strgcnfg)


def retr_pathplotcnfg(pathbase, strgcnfg):
    """Return the visual root for one self-contained run."""
    return os.path.join(retr_pathrun(pathbase, strgcnfg), 'visuals') + os.sep


def _remove_empty_directories(pathroot):
    """Remove empty descendants after optional output generation finishes."""
    pathroot = os.path.normpath(os.fspath(pathroot))
    if not os.path.isdir(pathroot):
        return []
    listpathremo = []
    for path, _, _ in os.walk(pathroot, topdown=False):
        if path == pathroot:
            continue
        try:
            os.rmdir(path)
        except OSError:
            continue
        listpathremo.append(path)
    return listpathremo


def _retr_chalcedon():
    """Return the Chalcedon lensing module, importing it on first use."""
    global chalcedon
    if chalcedon is None:
        import chalcedon as chalcedon_mod
        chalcedon = chalcedon_mod
    return chalcedon


class _PCATMCMCCompat(object):

    is_compat = True

    @staticmethod
    def _path_with_ext(path, typefileplot='pdf'):
        path = prefix_visual_filename(path)
        root, extn = os.path.splitext(path)
        if extn in ['.pdf', '.png', '.jpg', '.jpeg', '.svg']:
            return path
        return path + '.%s' % typefileplot

    @staticmethod
    def gmrb_test(griddata):
        from .diagnostics import gelman_rubin

        return gelman_rubin(griddata)

    @staticmethod
    def retr_timeatcr(listpara, typeverb=0, atcrtype='maxm'):
        from .diagnostics import autocorrelation_time

        return autocorrelation_time(listpara, typeverb=typeverb, atcrtype=atcrtype)

    @staticmethod
    def plot_plot(path, xdat, ydat, lablxdat='', lablydat='', scalpara='self', titl=None, colr=None, linestyl=None, legd=None, typefileplot='pdf', **kwargs):
        figr, axis = plt.subplots(figsize=(5, 4))
        if isinstance(ydat, list):
            for k, ydattemp in enumerate(ydat):
                colrtemp = None if colr is None else colr[k]
                linstemp = '-' if linestyl is None else linestyl[k]
                labltemp = None if legd is None else legd[k]
                axis.plot(xdat, ydattemp, color=colrtemp, ls=linstemp, label=labltemp)
        else:
            axis.plot(xdat, ydat)
        if scalpara == 'logt':
            axis.set_xscale('log')
        axis.set_xlabel(lablxdat)
        axis.set_ylabel(lablydat)
        if titl is not None:
            axis.set_title(titl)
        if legd is not None:
            axis.legend(loc='best', fontsize=8)
        plt.tight_layout()
        tdpy.apply_plot_theme(figr, kwargs.get('typeplotback'))
        figr.savefig(_PCATMCMCCompat._path_with_ext(path, typefileplot), facecolor=figr.get_facecolor())
        plt.close(figr)

    @staticmethod
    def plot_trac(path, listpara, labl, truepara=None, scalpara='self', titl=None, listvarbdraw=None, listlabldraw=None, listcolrdraw=None, typefileplot='pdf', **kwargs):
        ydat = np.asarray(listpara).reshape(-1)
        xdat = np.arange(ydat.size)
        figr, axis = plt.subplots(figsize=(6, 3.5))
        foreground = tdpy.plot_background_colors(kwargs.get('typeplotback'))[1]
        axis.plot(xdat, ydat, color=foreground, lw=0.8)
        if truepara is not None and np.isfinite(truepara):
            axis.axhline(truepara, color='g', ls='--', lw=1.)
        for indxdraw, draw in enumerate(listvarbdraw or []):
            draw_value = np.asarray(draw).item()
            if np.isfinite(draw_value):
                color = 'r' if listcolrdraw is None else listcolrdraw[indxdraw]
                axis.axhline(draw_value, color=color, ls='--', lw=1.)
        axis.set_xlabel('Sample')
        axis.set_ylabel(labl)
        if titl is not None:
            axis.set_title(titl)
        plt.tight_layout()
        tdpy.apply_plot_theme(figr, kwargs.get('typeplotback'))
        figr.savefig(_PCATMCMCCompat._path_with_ext(path, typefileplot), facecolor=figr.get_facecolor())
        plt.close(figr)

    @staticmethod
    def plot_hist(path, listvarb, strg, titl=None, numbbins=30, truepara=None, typefileplot='pdf', **kwargs):
        ydat = np.asarray(listvarb).reshape(-1)
        # element slots that are never occupied in the posterior hold only NaNs
        ydat = ydat[np.isfinite(ydat)]
        if ydat.size == 0:
            return
        figr, axis = plt.subplots(figsize=(5, 4))
        foreground = tdpy.plot_background_colors(kwargs.get('typeplotback'))[1]
        axis.hist(ydat, bins=numbbins, histtype='step', color=foreground)
        if truepara is not None and np.isfinite(truepara):
            axis.axvline(truepara, color='g', ls='--', lw=1.)
        for draw in kwargs.get('listvarbdraw', []) or []:
            draw_value = np.asarray(draw).item()
            if np.isfinite(draw_value):
                axis.axvline(draw_value, color='r', ls='--', lw=1.)
        axis.set_xlabel(strg)
        axis.set_ylabel('N')
        if titl is not None:
            axis.set_title(titl)
        plt.tight_layout()
        tdpy.apply_plot_theme(figr, kwargs.get('typeplotback'))
        figr.savefig(_PCATMCMCCompat._path_with_ext(path, typefileplot), facecolor=figr.get_facecolor())
        plt.close(figr)

    @staticmethod
    def plot_grid(path, name, listpara, listlablparatotl, scalpara=None, truepara=None, join=False, listvarbdraw=None, typefileplot='pdf', **kwargs):
        return plot_grid_native(
            path,
            name,
            listpara,
            listlablparatotl,
            scalpara=scalpara,
            truepara=truepara,
            join=join,
            listvarbdraw=listvarbdraw,
            typefileplot=typefileplot,
            **kwargs,
        )

    @staticmethod
    def plot_atcr(path, atcr, timeatcr, strgextn='', typefileplot='pdf', **kwargs):
        atcrarr = np.asarray(atcr).reshape(-1)
        figr, axis = plt.subplots(figsize=(5, 3.5))
        foreground = tdpy.plot_background_colors(kwargs.get('typeplotback'))[1]
        axis.plot(np.arange(atcrarr.size), atcrarr, color=foreground)
        axis.set_xlabel('Lag')
        axis.set_ylabel('Autocorrelation')
        axis.set_title('tau = %.3g' % float(timeatcr))
        plt.tight_layout()
        pathplot = path + 'atcr%s' % strgextn
        tdpy.apply_plot_theme(figr, kwargs.get('typeplotback'))
        figr.savefig(_PCATMCMCCompat._path_with_ext(pathplot, typefileplot), facecolor=figr.get_facecolor())
        plt.close(figr)


def _retr_representative_atcr(atcr, timeatcr):
    """Return the unmasked finite series with the longest valid correlation time.

    Require one time per flattened series. Two empty inputs have no result.
    """
    atcrvalues = np.ma.asarray(atcr, dtype=float)
    timeflat = np.ma.asarray(timeatcr, dtype=float).reshape(-1)
    if atcrvalues.ndim < 1:
        raise ValueError("Autocorrelation curves must have a lag axis")
    if not atcrvalues.size:
        if timeflat.size:
            raise ValueError("Require one correlation time per autocorrelation series")
        return None, None
    atcrflat = atcrvalues.reshape(-1, atcrvalues.shape[-1])
    if atcrflat.shape[0] != timeflat.size:
        raise ValueError("Require one correlation time per autocorrelation series")
    atcrdata = np.ma.getdata(atcrflat)
    timedata = np.ma.getdata(timeflat)
    boolvalid = (np.isfinite(timedata) & np.all(np.isfinite(atcrdata), axis=1)
                 & ~np.ma.getmaskarray(timeflat)
                 & ~np.any(np.ma.getmaskarray(atcrflat), axis=1))
    indxvalid = np.flatnonzero(boolvalid)
    if indxvalid.size == 0:
        return None, None
    indx = indxvalid[np.argmax(timedata[indxvalid])]
    return atcrdata[indx], timedata[indx]


def _retr_multichain_convergence(listchains, maxmrhat=1.01, minmess=200.):
    """Evaluate Gelman-Rubin R-hat and effective sample size across two or more independent chains."""
    numbchain = len(listchains)
    if numbchain < 2:
        return False, np.inf, 0.
    listvalues = []
    for chain in listchains:
        values = np.asarray(chain, dtype=float)
        if values.ndim == 1:
            values = values[:, None]
        elif values.ndim > 2:
            values = values.reshape(values.shape[0], -1)
        values = values[np.all(np.isfinite(values), axis=1)]
        listvalues.append(values)
    numbsamp = min(values.shape[0] for values in listvalues)
    if numbsamp < 4:
        return False, np.inf, 0.
    listvalues = [values[-numbsamp:] for values in listvalues]

    boolvary = np.std(listvalues[0], axis=0) > 0.
    for values in listvalues[1:]:
        boolvary = boolvary | (np.std(values, axis=0) > 0.)
    if not np.any(boolvary):
        return False, np.inf, 0.
    listvalues = [values[:, boolvary] for values in listvalues]

    chains = np.stack(listvalues, axis=1)
    variwith = np.mean(np.var(chains, axis=0, ddof=1), axis=0)
    varibtwn = numbsamp * np.var(np.mean(chains, axis=0), axis=0, ddof=1)
    varipool = (numbsamp - 1.) / numbsamp * variwith + varibtwn / numbsamp
    rhat = np.sqrt(np.divide(varipool, variwith, out=np.full_like(varipool, np.inf), where=variwith > 0.))

    listtimeatcr = []
    for values in listvalues:
        centered = values - np.mean(values, axis=0)
        numbfft = 1 << (2 * numbsamp - 1).bit_length()
        fourier = np.fft.rfft(centered, n=numbfft, axis=0)
        covariance = np.fft.irfft(fourier * np.conjugate(fourier), n=numbfft, axis=0)[:numbsamp]
        covariance /= np.arange(numbsamp, 0, -1)[:, None]
        correlation = covariance / covariance[0]
        numbpairs = (numbsamp - 1) // 2
        pair_sums = correlation[1:1 + 2 * numbpairs:2] + correlation[2:2 + 2 * numbpairs:2]
        negative = pair_sums <= 0.
        first_negative = np.where(np.any(negative, axis=0), np.argmax(negative, axis=0), pair_sums.shape[0])
        timeatcr = np.ones(values.shape[1])
        for indxvarb, indxstop in enumerate(first_negative):
            timeatcr[indxvarb] += 2. * np.sum(pair_sums[:indxstop, indxvarb])
        listtimeatcr.append(np.maximum(timeatcr, 1.))
    timeatcr = np.mean(listtimeatcr, axis=0)
    effsamp = numbchain * numbsamp / timeatcr

    maxmrhatcalc = float(np.max(rhat))
    minmesscalc = float(np.min(effsamp))
    boolconv = maxmrhatcalc <= maxmrhat and minmesscalc >= minmess
    return boolconv, maxmrhatcalc, minmesscalc


def _retr_chain_convergence(listvarb, maxmrhat=1.01, minmess=200.):
    """Evaluate split-chain R-hat and effective sample size for varying columns."""
    values = np.asarray(listvarb, dtype=float)
    if values.ndim == 1:
        values = values[:, None]
    elif values.ndim > 2:
        values = values.reshape(values.shape[0], -1)
    values = values[np.all(np.isfinite(values), axis=1)]
    numbsamp = values.shape[0]
    if numbsamp < 4:
        return False, np.inf, 0.
    numbsamphalf = numbsamp // 2
    return _retr_multichain_convergence(
        (values[:numbsamphalf], values[-numbsamphalf:]), maxmrhat=maxmrhat, minmess=minmess
    )


def _retr_adapted_proposal_scale(scale, accepted, count, target=0.44):
    """Return a Robbins-Monro proposal-scale update during burn-in."""
    gain = min(0.05, 1. / np.sqrt(max(int(count), 1)))
    # steps wider than the unit interval only reflect back, so unconstrained parameters stop growing there
    return min(float(scale) * np.exp(gain * (float(accepted) - target)), 1.)


def _update_burn_covariance(count, mean, sum_products, values):
    count += 1
    difference = values - mean
    mean = mean + difference / count
    sum_products = sum_products + np.outer(difference, values - mean)
    return count, mean, sum_products


def _plot_burn_in_covariance(covariance, labels, output_path, typefileplot):
    figure, axis = plt.subplots(figsize=(7, 6), constrained_layout=True)
    maximum = np.max(np.abs(covariance))
    if maximum == 0:
        maximum = 1.
    image = axis.imshow(covariance, cmap='RdBu_r', vmin=-maximum, vmax=maximum)
    if len(labels) <= 16:
        axis.set_xticks(np.arange(len(labels)), labels, rotation=45, ha='right')
        axis.set_yticks(np.arange(len(labels)), labels)
    axis.set(xlabel='Base parameter', ylabel='Base parameter', title='Burn-in sample covariance')
    axis.grid(False)
    figure.colorbar(image, ax=axis, label='Unit-parameter covariance')
    return tdpy.save_figure(figure, output_path, typefileplot=typefileplot, close_figure=True)


def _retr_burn_inverse_temperature(sweep, burn_count, tempered_fraction=0.75, enabled=False):
    """Return the likelihood inverse temperature for one burn-in sweep."""
    if not enabled or burn_count <= 0:
        return 1.
    if not 0. < tempered_fraction <= 1.:
        raise ValueError('factburntmpr must be in (0, 1].')
    tempered_count = max(1, int(np.ceil(tempered_fraction * burn_count)))
    if sweep >= tempered_count:
        return 1.
    return float((sweep + 1.) / tempered_count) ** 4


def _retr_tempered_log_target_difference(current, candidate, inverse_temperature, target='post'):
    """Return a posterior difference with an untempered prior and tempered likelihood."""
    if target == 'prio':
        return float(candidate.lpritotl - current.lpritotl)
    if target != 'post':
        raise ValueError('Unknown target distribution %s.' % target)
    return float(
        candidate.lpritotl - current.lpritotl
        + inverse_temperature * (candidate.lliktotl - current.lliktotl)
    )


def _accept_proposal(probability):
    return np.random.rand() < probability


def _retr_posterior_summary_channels(gdatfinl, gdatmodi, strgpdfn):
    """Return channels with meaningful posterior summaries and saved histograms."""
    channels = [
        name for name in getattr(gdatmodi, 'liststrgchan', [])
        if name != 'accplprb'
    ]
    for name in getattr(gdatmodi, 'liststrgvarbarrysamp', []):
        if name.startswith('hist') and hasattr(gdatfinl, 'list' + strgpdfn + name) and name not in channels:
            channels.append(name)
    for name in ('cntpmodl', 'cntpresi'):
        if hasattr(gdatfinl, 'list' + strgpdfn + name) and name not in channels:
            channels.append(name)
    return channels


def _set_posterior_median_count_maps(gdatfinl, strgpdfn):
    """Store the pixelwise posterior-median model and corresponding residual."""
    models = getattr(gdatfinl, 'list' + strgpdfn + 'cntpmodl', None)
    data = getattr(gdatfinl, 'cntpdata', None)
    if models is None or data is None:
        return
    models = np.asarray(models)
    data = np.asarray(data)
    if models.ndim != data.ndim + 1 or models.shape[1:] != data.shape or models.shape[0] == 0:
        return
    model_median = np.nanmedian(models, axis=0)
    setattr(gdatfinl, 'medi' + strgpdfn + 'cntpmodl', model_median)
    setattr(gdatfinl, 'medi' + strgpdfn + 'cntpresi', data - model_median)


def _retr_count_map_summary(strgstat, strgvarb, strgmome):
    """Use posterior medians for final model and residual maps."""
    if strgstat == 'pdfn' and strgvarb in ('cntpmodl', 'cntpresi'):
        return 'medi'
    return strgmome


def _plot_mcmc_log_probabilities(gdat, strgpdfn):
    """Plot recorded log probabilities against sweep, retaining burn-in."""
    history = getattr(gdat, 'list' + strgpdfn + 'logprob', None)
    chain_count = int(getattr(gdat, 'numbproc', 1))
    burn = int(gdat.numbburn)
    sparse = False
    if history is not None:
        history = np.asarray(history, dtype=float).reshape(-1, chain_count, 3)
        sweeps = np.arange(history.shape[0])
    else:
        snapshots = sorted(getattr(gdat, 'listanimstate', []), key=lambda snapshot: snapshot['cntrswep'])
        if not snapshots:
            print('Skipping MCMC probability trace because no sweep history was recorded.')
            return None
        sweeps = np.array([snapshot['cntrswep'] for snapshot in snapshots])
        likelihood = np.array([snapshot['lliktotl'] for snapshot in snapshots])
        posterior = np.array([snapshot['lpostotl'] for snapshot in snapshots])
        prior = posterior - likelihood if strgpdfn == 'post' else posterior
        history = np.stack((likelihood, prior, likelihood + prior), axis=-1)[:, None, :]
        chain_count = 1
        sparse = True
    figure, axes = plt.subplots(3, 1, figsize=(10, 7), sharex=True, constrained_layout=True)
    for column, (axis, label) in enumerate(zip(axes, ('Log likelihood', 'Log prior', 'Log posterior'))):
        for chain in range(chain_count):
            axis.plot(sweeps, history[:, chain, column], marker='.' if sparse else None,
                      linewidth=0.9, label='Chain %d' % (chain + 1))
        axis.axvline(burn, color='black', linestyle='--', linewidth=1.2, label='End of burn-in')
        axis.set_ylabel(label)
        axis.grid(False)
    axes[0].legend(loc='best', fancybox=True, framealpha=1.)
    if sparse:
        axes[0].set_title('Recorded snapshots of chain 1')
    axes[-1].set_xlabel('MCMC sweep index')
    path = os.path.join(getattr(gdat, 'path' + strgpdfn + 'finl'), 'mcmc_log_probabilities')
    return tdpy.save_figure(figure, path, typefileplot=gdat.typefileplot, close_figure=True)


def _plot_mcmc_likelihood_changes(gdat, strgpdfn):
    """Plot changes between consecutive recorded likelihoods within each chain."""
    history = getattr(gdat, 'list' + strgpdfn + 'logprob', None)
    if history is None:
        return None
    if has_masked_or_complex_values(history):
        raise ValueError('Recorded log probabilities must be unmasked and real.')
    history = np.asarray(history, dtype=float)
    chain_count = int(getattr(gdat, 'numbproc', 1))
    if chain_count < 1 or history.ndim < 2 or history.shape[-1] != 3 or history.size % (3 * chain_count):
        raise ValueError('Recorded log probabilities must contain three values per sweep and chain.')
    history = history.reshape(-1, chain_count, 3)
    if history.shape[0] < 2:
        return None
    with np.errstate(invalid='ignore', over='ignore'):
        changes = np.diff(history[:, :, 0], axis=0)
    finite = changes[np.isfinite(changes)]
    if finite.size == 0:
        return None
    figure, axes = plt.subplots(2, 1, figsize=(9, 6), constrained_layout=True)
    for chain in range(chain_count):
        axes[0].plot(np.arange(1, history.shape[0]), changes[:, chain], '.', markersize=2,
                     label='Chain %d' % (chain + 1))
    axes[0].axvline(gdat.numbburn, color='black', linestyle='--', label='End of burn-in')
    axes[0].set(xlabel='MCMC sweep index', ylabel='Change in log likelihood [nat]')
    if chain_count > 1:
        axes[0].legend(fancybox=True, framealpha=1.)
    axes[1].hist(finite, bins=50, color='black')
    axes[1].set(xlabel='Change in log likelihood [nat]', ylabel='Finite step count')
    for axis in axes:
        axis.grid(False)
    path = os.path.join(getattr(gdat, 'path' + strgpdfn + 'finl'), 'mcmc_likelihood_changes')
    return tdpy.save_figure(figure, path, typefileplot=gdat.typefileplot, close_figure=True)


def _plot_mcmc_proposal_likelihood_changes(gdat, strgpdfn):
    """Plot evaluated candidate-minus-current likelihoods by acceptance."""
    values = getattr(gdat, 'list' + strgpdfn + 'deltllikprop', None)
    accepted = getattr(gdat, 'list' + strgpdfn + 'boolpropaccp', None)
    evaluated = getattr(gdat, 'list' + strgpdfn + 'boolpropfilt', None)
    if values is None or accepted is None or evaluated is None:
        return None
    if any(has_masked_or_complex_values(item) for item in (values, accepted, evaluated)):
        raise ValueError('Proposal likelihood changes and flags must be unmasked and real.')
    values = np.asarray(values, dtype=float)
    accepted = np.asarray(accepted)
    evaluated = np.asarray(evaluated)
    chain_count = getattr(gdat, 'numbproc', 1)
    if isinstance(chain_count, (bool, np.bool_)) or not isinstance(chain_count, (int, np.integer)) or chain_count < 1:
        raise ValueError('The number of chains must be a positive integer.')
    chain_count = int(chain_count)
    if (chain_count < 1 or values.size != accepted.size or values.size != evaluated.size
            or values.size % chain_count or not np.isin(accepted, [0, 1]).all()
            or not np.isin(evaluated, [0, 1]).all()):
        raise ValueError('Proposal likelihood changes and flags must align across chains.')
    values = values.reshape(-1, chain_count)
    accepted = accepted.reshape(-1, chain_count).astype(bool)
    evaluated = evaluated.reshape(-1, chain_count).astype(bool)
    if np.any(accepted & ~evaluated):
        raise ValueError('Filtered proposals cannot be marked accepted.')
    log_ratio = getattr(gdat, 'list' + strgpdfn + 'accplprb', None)
    probability = getattr(gdat, 'list' + strgpdfn + 'accpprob', None)
    if log_ratio is not None:
        if has_masked_or_complex_values(log_ratio):
            raise ValueError('Proposal acceptance histories must be unmasked and real.')
        log_ratio = np.asarray(log_ratio, dtype=float)
        if log_ratio.size != values.size:
            raise ValueError('Proposal acceptance histories must align across chains.')
        log_ratio = log_ratio.reshape(values.shape)
        if np.isnan(log_ratio[evaluated]).any() or np.any(accepted & np.isneginf(log_ratio)):
            raise ValueError('Proposal acceptance log ratios are inconsistent with the recorded decisions.')
    if probability is not None:
        if has_masked_or_complex_values(probability):
            raise ValueError('Proposal acceptance histories must be unmasked and real.')
        probability = np.asarray(probability, dtype=float)
        if probability.size != values.size:
            raise ValueError('Proposal acceptance histories must align across chains.')
        probability = probability.reshape(values.shape)
        if (not np.isfinite(probability).all() or np.any((probability < 0.) | (probability > 1.))
                or np.any(accepted & (probability == 0.))):
            raise ValueError('Proposal acceptance probabilities are inconsistent with the recorded decisions.')
    if log_ratio is not None and probability is not None:
        with np.errstate(under='ignore', invalid='ignore'):
            expected = np.exp(np.minimum(log_ratio, 0.))
        expected = np.where(np.isfinite(expected), expected, 0.)
        if not np.allclose(probability, expected, rtol=1e-12, atol=0.):
            raise ValueError('Proposal acceptance probabilities are inconsistent with the recorded log ratios or decisions.')
    history = getattr(gdat, 'list' + strgpdfn + 'logprob', None)
    if history is not None:
        if has_masked_or_complex_values(history):
            raise ValueError('Recorded log probabilities must be unmasked and real.')
        history = np.asarray(history, dtype=float)
        if history.ndim < 2 or history.shape[-1] != 3 or history.size != 3 * values.size:
            raise ValueError('Recorded log probabilities must align across sweeps and chains.')
        likelihood = history.reshape(-1, chain_count, 3)[:, :, 0]
        previous, current = likelihood[:-1], likelihood[1:]
        expected = np.where(accepted[1:], values[1:], 0.)
        valid = finite_values_mask(previous, current, expected)
        tolerance = 8 * np.finfo(float).eps * np.maximum(1., np.maximum(np.abs(previous), np.abs(current)))
        with np.errstate(over='ignore', invalid='ignore', under='ignore'):
            consistent = np.isclose(current - previous, expected, rtol=1e-12, atol=tolerance)
        if np.any(valid & ~consistent):
            raise ValueError('Proposal decisions are inconsistent with the retained likelihood history.')
    finite = evaluated & np.isfinite(values)
    if not finite.any():
        return None
    figure, axes = plt.subplots(2, 1, figsize=(9, 6), constrained_layout=True)
    axes[0].set_yscale('symlog', linthresh=1.)
    trace_transform = axes[0].yaxis.get_transform()
    transformed = trace_transform.transform(values[finite])
    lower, upper = np.min(transformed), np.max(transformed)
    padding = 0.03 * max(upper - lower, 1.)
    transform_limit = np.nextafter(trace_transform.transform(np.array([np.finfo(float).max]))[0], 0.)
    trace_limits = trace_transform.inverted().transform(
        np.clip([lower - padding, upper + padding], -transform_limit, transform_limit))
    trace_limits[0] = min(trace_limits[0], np.min(values[finite]))
    trace_limits[1] = max(trace_limits[1], np.max(values[finite]))
    axes[0].set_xlim(-0.5, max(0.5, values.shape[0] - 0.5))
    axes[0].set_ylim(trace_limits)
    sweeps = np.arange(values.shape[0])
    for chain in range(chain_count):
        for flag, color, label in ((True, '#007360', 'Accepted'), (False, '#b54c32', 'Rejected')):
            selected = finite[:, chain] & (accepted[:, chain] == flag)
            if selected.any():
                axes[0].scatter(sweeps[selected], values[selected, chain], s=10, color=color,
                                label=f'Chain {chain + 1} {label.lower()}', zorder=4 if flag else 3)
    axes[0].plot([gdat.numbburn, gdat.numbburn], trace_limits, color='black', linestyle='--', label='End of burn-in')
    axes[0].set(xlabel='MCMC sweep index', ylabel='Proposed change in log likelihood [nat]')
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc='outside upper center', ncols=min(3, len(handles)),
                  fancybox=True, framealpha=1.)
    axes[1].set_xscale('symlog', linthresh=1.)
    transform = axes[1].xaxis.get_transform()
    transformed_bins = np.histogram_bin_edges(transform.transform(values[finite]), bins=50)
    bins = transform.inverted().transform(np.clip(transformed_bins, -transform_limit, transform_limit))
    bins[0] = min(bins[0], np.min(values[finite]))
    bins[-1] = max(bins[-1], np.max(values[finite]))
    axes[1].set_xlim(bins[0], bins[-1])
    for flag, color, label in ((True, '#007360', 'Accepted'), (False, '#b54c32', 'Rejected')):
        selected = finite & (accepted == flag)
        if selected.any():
            axes[1].hist(values[selected], bins=bins, histtype='step', color=color, label=label)
    axes[1].set(xlabel='Proposed change in log likelihood [nat]', ylabel='Finite proposal count')
    axes[1].set_title(f'{np.count_nonzero(evaluated & ~np.isfinite(values))} nonfinite evaluated proposals excluded')
    for axis in axes:
        axis.grid(False)
    path = os.path.join(getattr(gdat, 'path' + strgpdfn + 'finl'), 'mcmc_proposal_likelihood_changes')
    return tdpy.save_figure(figure, path, typefileplot=gdat.typefileplot, close_figure=True)


def _plot_element_likelihood_differences(gdat, strgpdfn):
    """Plot retained element-wise likelihood changes from removing each element."""
    catalogs = getattr(gdat, 'list' + strgpdfn + 'dictelem', None)
    if catalogs is None or len(catalogs) == 0:
        return None
    chain_count = int(getattr(gdat, 'numbproc', 1))
    if chain_count < 1 or len(catalogs) % chain_count:
        raise ValueError('Retained catalogs must contain complete draws for each chain.')
    draw_count = len(catalogs) // chain_count
    saved_sweeps = getattr(gdat, 'indxswepsave', None)
    if saved_sweeps is None:
        times = np.arange(draw_count)
        time_label = 'Retained sample index'
    else:
        if has_masked_or_complex_values(saved_sweeps):
            raise ValueError('Saved sweep indices must be unmasked and real.')
        times = np.asarray(saved_sweeps)
        if times.ndim != 1 or times.dtype.kind not in 'iu' or times.size < draw_count or (times < 0).any():
            raise ValueError('Saved sweep indices must cover the retained catalogs.')
        times = times[:draw_count]
        time_label = 'MCMC sweep index'
    counts = getattr(gdat, 'list' + strgpdfn + 'numbelem', None)
    if counts is not None:
        if has_masked_or_complex_values(counts):
            raise ValueError('Retained element counts must be unmasked and real.')
        counts = np.asarray(counts)
        if counts.ndim == 1:
            counts = counts[:, None]
        if (counts.ndim != 2 or counts.shape[0] != len(catalogs) or counts.dtype.kind not in 'iuf'
                or not np.isfinite(counts).all() or (counts < 0).any() or (counts != np.floor(counts)).any()):
            raise ValueError('Retained element counts must align with the catalogs.')
    chain_times = [[] for _ in range(chain_count)]
    chain_values = [[] for _ in range(chain_count)]
    nonfinite_count = 0
    for sample_index, catalog in enumerate(catalogs):
        chain = sample_index % chain_count
        if counts is not None and counts.shape[1] != len(catalog):
            raise ValueError('Retained element counts must align with the catalog populations.')
        for population_index, population in enumerate(catalog):
            if 'deltllik' not in population:
                return None
            values = population['deltllik']
            if has_masked_or_complex_values(values):
                raise ValueError('Element likelihood differences must be unmasked and real.')
            values = np.asarray(values, dtype=float)
            if values.ndim != 1:
                raise ValueError('Element likelihood differences must be one-dimensional.')
            if counts is not None and values.size != counts[sample_index, population_index]:
                raise ValueError('Element likelihood differences must match the retained element count.')
            nonfinite_count += np.count_nonzero(~np.isfinite(values))
            values = values[np.isfinite(values)]
            chain_times[chain].extend([times[sample_index // chain_count]] * values.size)
            chain_values[chain].extend(values)
    finite = np.concatenate([np.asarray(values) for values in chain_values])
    if finite.size == 0:
        return None
    figure, axes = plt.subplots(2, 1, figsize=(9, 6), constrained_layout=True)
    foreground = tdpy.plot_background_colors()[1]
    for chain in range(chain_count):
        options = {'color': foreground} if chain_count == 1 else {}
        axes[0].plot(chain_times[chain], chain_values[chain], '.', markersize=2,
                     label='Chain %d' % (chain + 1), **options)
    axes[0].set(xlabel=time_label, ylabel='Element likelihood difference [nat]')
    if chain_count > 1:
        axes[0].legend(fancybox=True, framealpha=1.)
    axes[1].hist(finite, bins=50, color=foreground)
    axes[1].set(xlabel='Element likelihood difference [nat]', ylabel='Finite element count')
    if nonfinite_count:
        axes[1].set_title('%d nonfinite values excluded' % nonfinite_count)
    for axis in axes:
        axis.grid(False)
    path = os.path.join(getattr(gdat, 'path' + strgpdfn + 'finl'), 'element_likelihood_differences')
    return tdpy.save_figure(figure, path, typefileplot=gdat.typefileplot, close_figure=True)


def _retr_persistent_element_parameter_indices(gmod, listindxelemfull):
    """Return full-vector indices for element slots occupied in every sample."""
    if len(listindxelemfull) == 0:
        return np.array([], dtype=int)
    fullname_to_index = {str(name): index for index, name in enumerate(gmod.namepara.genr)}
    indices = []
    for population in gmod.indxpopl:
        persistent = set(listindxelemfull[0][population])
        for sample in listindxelemfull[1:]:
            persistent.intersection_update(sample[population])
        for element in sorted(persistent):
            for name in gmod.namepara.genrelem[population]:
                fullname = '%spop%d%04d' % (name, population, element)
                if fullname in fullname_to_index:
                    indices.append(fullname_to_index[fullname])
    return np.asarray(indices, dtype=int)


def _retr_true_parameter_value(gdat, name):
    """Return an active simulated truth matched by full parameter name."""
    if getattr(gdat, 'typedata', None) != 'simu' or not hasattr(gdat, 'true'):
        return None
    gmodtrue = gdat.true
    if not hasattr(gmodtrue, 'namepara') or not hasattr(gmodtrue.namepara, 'genr') or not hasattr(gmodtrue, 'this'):
        return None
    names = [str(nametemp) for nametemp in np.asarray(gmodtrue.namepara.genr).reshape(-1)]
    matching = [index for index, nametemp in enumerate(names) if nametemp == str(name)]
    if len(matching) != 1 or not hasattr(gmodtrue.this, 'paragenrscalfull'):
        return None
    index = matching[0]
    active = set(np.asarray(getattr(getattr(gmodtrue, 'indxpara', tdpy.gdatstrt()),
                                    'genrbase', []), dtype=int).reshape(-1))
    mappings = getattr(gmodtrue.this, 'indxparagenrelemfull', [])
    if isinstance(mappings, dict):
        mappings = [mappings]
    for mapping in mappings:
        if isinstance(mapping, dict):
            active.update(np.asarray(mapping.get('full', []), dtype=int).reshape(-1))
    values = np.asarray(gmodtrue.this.paragenrscalfull).reshape(-1)
    if index not in active or index >= values.size or not np.isfinite(values[index]):
        return None
    return float(values[index])


def _configure_proposal_types(gdat, gmod):
    """Set proposal probabilities and descriptive names after model setup."""
    if getattr(gdat, 'probtran', None) is None:
        gdat.probtran = 0.4 if gmod.numbpopl > 0 else 0.
    if getattr(gdat, 'probspmr', None) is None:
        gdat.probspmr = gdat.probtran / 2. if gmod.numbpopl > 0 else 0.
    gdat.probbrde = 1. - gdat.probspmr
    if getattr(gdat, 'probjump', None) is None:
        # catalog models propose every move type: within, birth, death, split, merge, and jump
        gdat.probjump = 0.1 if gmod.numbpopl > 0 else 0.
    if getattr(gdat, 'probdemc', None) is None:
        gdat.probdemc = 0.
    if getattr(gdat, 'probstud', None) is None:
        gdat.probstud = 0.
    if getattr(gdat, 'numbdemchist', None) is None:
        gdat.numbdemchist = 1000
    if (not 0. <= gdat.probtran <= 1. or not 0. <= gdat.probspmr <= 1.
            or not 0. <= gdat.probjump <= 1. or not 0. <= gdat.probdemc <= 1.
            or not 0. <= gdat.probstud <= 1.
            or gdat.probdemc + gdat.probstud > 1.):
        raise ValueError('Proposal probabilities must be between zero and one.')
    gdat.nameproptype = ['with']
    if gmod.numbpopl > 0:
        gdat.nameproptype += ['brth', 'deth', 'splt', 'merg', 'jump']
    gdat.nameproptype = np.asarray(gdat.nameproptype)
    gdat.lablproptype = _retr_proposal_type_labels(gdat.nameproptype)
    gdat.numbproptype = len(gdat.nameproptype)
    gdat.indxproptype = np.arange(gdat.numbproptype)


def _retr_proposal_type_labels(names):
    """Return descriptive labels for stable serialized proposal identifiers."""
    labels = {
        'with': 'Within-model proposal',
        'brth': 'Birth proposal',
        'deth': 'Death proposal',
        'splt': 'Split proposal',
        'merg': 'Merge proposal',
        'jump': 'Jump proposal',
    }
    return [labels.get(str(name), str(name)) for name in names]


def _retr_parameter_label(gmod, index):
    """Return a readable plot label for a full generative parameter."""
    name = str(gmod.namepara.genr[index])
    label = getattr(getattr(gmod, 'labltotlpara', tdpy.gdatstrt()), name, None)
    if label is not None and str(label) != name:
        if name.startswith(('xpos', 'ypos')):
            for unit in ('arcsec', 'arcmin', 'deg'):
                label = str(label).replace('[' + unit + ']', '[rad]')
        return str(label)
    match = re.match(r'^(.*)pop(\d+)(\d{4})$', name)
    if match is None:
        return name.replace('_', ' ')
    feature, population, element = match.groups()
    descriptions = {
        'flux': 'Line flux',
        'elin': 'Line center',
        'sigm': 'Gaussian line width',
        'gamm': 'Lorentzian line width',
    }
    feature_label = descriptions.get(feature, feature.replace('_', ' '))
    return '%s, population %d, element %d' % (feature_label, int(population) + 1, int(element) + 1)


def _set_element_amplitude_indices(gmod):
    """Resolve each population's amplitude name to its element-vector index."""
    indices = []
    for population in gmod.indxpopl:
        name = gmod.nameparagenrelemampl[population]
        if name not in gmod.namepara.genrelem[population]:
            raise ValueError('Amplitude parameter %s is missing from population %d.' % (name, population))
        indices.append(gmod.namepara.genrelem[population].index(name))
    gmod.indxpara.genrelemampl = np.asarray(indices, dtype=int)
    # split/merge move these components with a Gaussian offset of width radispmr
    gmod.boolcompposi = [np.array([name in ('xpos', 'ypos', 'elin') for name in gmod.namepara.genrelem[population]])
                         for population in gmod.indxpopl]


def narr_task(message, gdat=None, phase='during', major=False, force=False, typeverb=None):

    '''

    Print structured task narration for major/minor steps.

    phase should be one of: before, during, after.

    '''

    if typeverb is None:
        typeverb = getattr(gdat, 'typeverb', 1)

    # Narration policy by verbosity:
    # typeverb == 0: only critical narration (force=True).
    # typeverb == 1: major narration.
    # typeverb >= 2: major + minor narration.
    if not force:
        if typeverb <= 0:
            return
        if typeverb == 1 and not major:
            return

    if phase not in ['before', 'during', 'after']:
        phase = 'during'

    tag = 'MAJOR' if major else 'minor'
    print('[%s][%s] %s' % (tag, phase, message))


def _explain_runtime_abbrev(strg):

    dictexpl = {
        'init': 'initial diagnostics',
        'intr': 'intermediate diagnostics',
        'fram': 'per-sweep frame outputs',
        'finl': 'final products',
        'prio': 'prior distribution products',
        'post': 'posterior/final products',
        'this': 'the current sampler state',
        'true': 'the ground-truth model state',
        'opti': 'optimization outputs',
        'anim': 'animation outputs',
    }

    return dictexpl.get(strg, strg)



def samp_xposyposfromtmpl(gdat, probtmpl):
    
    indxpixldraw = np.random.choice(gdat.indxpixl, p=probtmpl)
    xpos = gdat.xposgrid[indxpixldraw] + randn(gdat.sizepixl)
    ypos = gdat.yposgrid[indxpixldraw] + randn(gdat.sizepixl)
    
    return xpos, ypos


## custom random variables, pdfs, cdfs and icdfs
### probability distribution functions
def retr_lprbpois(data, modl):
    """Return normalized Poisson log probabilities for broadcastable inputs."""
    if np.ma.is_masked(data) or np.ma.is_masked(modl):
        raise ValueError("Poisson inputs must contain unmasked real values")
    data, modl = np.broadcast_arrays(data, modl)
    return poisson_log_likelihood(data, modl, include_constant=True)
    
        
### probability density functions
pdfn_self = tdpy.pdfn_self


def retr_sbrtpnts(gdat, xpos, ypos, spec, psfnintp, indxpixlelem):
    """Return the surface brightness of one PSF-convolved point source."""
    if isinstance(psfnintp, FieldDependentPSF):
        if gdat.typepixl != 'cart':
            raise ValueError('Field-dependent PSFs require Cartesian pixels')
        psfntemp = psfnintp.evaluate(xpos, ypos, gdat.xposgrid[indxpixlelem] - xpos,
                                    gdat.yposgrid[indxpixlelem] - ypos)
    elif gdat.kernevaltype == 'ulip':
        dist = retr_angldistunit(gdat, xpos, ypos, indxpixlelem)
        psfntemp = psfnintp(dist)
    elif gdat.kernevaltype == 'bspx':
        if gdat.typepixl != 'cart' or not isinstance(psfnintp, CubicSubpixelPSF):
            raise ValueError('bspx requires a fitted cubic Cartesian PSF')
        psfntemp = psfnintp.evaluate(xpos, ypos, indxpixlelem)
    else:
        raise ValueError('Unknown PSF evaluation type: %s' % gdat.kernevaltype)
    return spec[:, None, None] * psfntemp


def retr_psfn(gdat, psfp, indxener, angl, typemodlpsfn, strgmodl='fitt'):
    """Return the PSF [sr^-1] with shape (energy, angle, data-quality class).

    ``psfp`` holds one parameter block per full energy bin and data-quality class,
    with the energy index varying fastest. Fermi-LAT profiles are evaluated in
    angles scaled by ``gdat.fermscalfact``; every profile integrates to one.
    """
    return PointSpreadFunction(gdat, psfp, typemodlpsfn, indxener)(angl)


class PointSpreadFunction:
    """Picklable PSF evaluated exactly at any angular separations [rad]."""

    def __init__(self, gdat, psfp, typemodlpsfn, indxener=None, use_cubic=None):
        self.numbpara = {'singgaus': 1, 'singking': 2, 'doubking': 5}[typemodlpsfn]
        self.typemodlpsfn = typemodlpsfn
        self.psfp = np.asarray(psfp, dtype=float).ravel()
        self.numbblock = self.psfp.size // self.numbpara
        if self.numbblock == 0:
            raise ValueError('The %s PSF needs %d parameters per block.' % (typemodlpsfn, self.numbpara))
        self.indxener = np.arange(gdat.numbener) if indxener is None else np.asarray(indxener)
        self.numbdqlt = gdat.numbdqlt
        incl = getattr(gdat, 'indxenerincl', None)
        self.indxenerincl = np.arange(gdat.numbener) if incl is None else np.asarray(incl)
        incl = getattr(gdat, 'indxdqltincl', None)
        self.indxdqltincl = np.arange(gdat.numbdqlt) if incl is None else np.asarray(incl)
        self.numbenerfull = max(int(getattr(gdat, 'numbenerfull', gdat.numbener) or gdat.numbener),
                                int(self.indxenerincl.max()) + 1)
        scal = getattr(gdat, 'fermscalfact', None) if gdat.typeexpr == 'ferm' else None
        self.scal = None if scal is None else np.asarray(scal, dtype=float)  # [rad]
        self._cubic = None
        if use_cubic is None:
            use_cubic = getattr(gdat, 'kernevaltype', 'ulip') == 'bspx'
        if use_cubic:
            from scipy.interpolate import CubicSpline

            self.psfp = self.psfp.copy()
            self.scal = None if self.scal is None else self.scal.copy()
            if getattr(gdat, 'typepixl', None) != 'cart':
                raise ValueError('bspx requires Cartesian pixels')
            radius = 2 * np.sqrt(2) * float(gdat.maxmgangdata) # [rad]
            spacing = min(float(gdat.sizepixl) / 8, radius / 2048) # [rad]
            if not np.isfinite(radius) or not np.isfinite(spacing) or min(radius, spacing) <= 0:
                raise ValueError('Cubic PSF grid requires positive finite angular scales')
            angles = np.linspace(0, radius, int(np.ceil(radius / spacing)) + 1) # [rad]
            self._cubic = CubicSpline(angles, self._evaluate_exact(angles), axis=1, extrapolate=False)

    def __call__(self, angl):
        if self._cubic is None:
            return self._evaluate_exact(angl)
        angles = np.asarray(angl, dtype=float).ravel() # [rad]
        result = self._cubic(angles)
        direct = (~np.isfinite(result) | (result < 0)).any(axis=(0, 2))
        if direct.any():
            result[:, direct, :] = self._evaluate_exact(angles[direct])
        return result

    def _evaluate_exact(self, angl):
        from tdpy.util import retr_doubking, retr_singgaus, retr_singking

        angl = np.asarray(angl, dtype=float).ravel()  # [rad]
        psfn = np.empty((self.indxener.size, angl.size, self.numbdqlt))
        for a, i in enumerate(self.indxener):
            indxenerfull = int(self.indxenerincl[min(i, self.indxenerincl.size - 1)])
            for m in range(self.numbdqlt):
                indxdqltfull = int(self.indxdqltincl[min(m, self.indxdqltincl.size - 1)])
                block = min(indxenerfull + self.numbenerfull * indxdqltfull, self.numbblock - 1)
                para = self.psfp[block * self.numbpara:(block + 1) * self.numbpara]
                scalangl = 1. if self.scal is None else float(self.scal[indxenerfull, indxdqltfull])  # [rad]
                scaldevi = angl / scalangl
                if self.typemodlpsfn == 'singgaus':
                    prof = retr_singgaus(scaldevi, para[0])
                elif self.typemodlpsfn == 'singking':
                    prof = retr_singking(scaldevi, para[0], para[1])
                else:
                    prof = retr_doubking(scaldevi, para[4], para[0], para[1], para[2], para[3])
                psfn[a, :, m] = prof / scalangl**2
        return psfn


def retr_psfnwdth(gdat, psfn, frac):
    """Return PCAT's PSF widths through TDpy's shared interpolation helper."""

    return tdpy.retr_psfnwdth(psfn, gdat.blimpara.angl, frac)


pdfn_expo = tdpy.pdfn_expo
pdfn_dexp = tdpy.pdfn_dexp
pdfn_dpow = tdpy.pdfn_dpow
pdfn_powr = tdpy.pdfn_powr
pdfn_logt = tdpy.pdfn_logt
pdfn_igam = tdpy.pdfn_igam
pdfn_lnor = tdpy.pdfn_lnor
pdfn_lgau = tdpy.pdfn_lgau
pdfn_gaus = tdpy.pdfn_gaus
pdfn_atan = tdpy.pdfn_atan


def cdfn_paragenrscalbase(gdat, strgmodl, paragenrscalbase, thisindxparagenrbase):
    
    gmod = getattr(gdat, strgmodl)

    scalparagenrbase = gmod.scalpara.genrbase[thisindxparagenrbase]
    
    if scalparagenrbase == 'self' or scalparagenrbase == 'logt' or scalparagenrbase == 'atan':
        
        listminmparagenrscalbase = gmod.minmpara.genrbase[thisindxparagenrbase]
        maxmparagenrscalbase = gmod.maxmpara.genrbase[thisindxparagenrbase]

        if scalparagenrbase == 'self':
            paragenrscalbaseunit = tdpy.cdfn_self(paragenrscalbase, listminmparagenrscalbase, maxmparagenrscalbase)
        elif scalparagenrbase == 'logt':
            paragenrscalbaseunit = tdpy.cdfn_logt(paragenrscalbase, listminmparagenrscalbase, maxmparagenrscalbase)

        elif scalparagenrbase == 'atan':
            maxmatan = gmod.listmaxmparagenrscalbase[thisindxparagenrbase]
            paragenrscalbaseunit = tdpy.cdfn_atan(paragenrscalbase, listminmparagenrscalbase, maxmatan)
    
    elif scalparagenrbase == 'gaus' or scalparagenrbase == 'eerr':
        meanparagenrscalbase = gmod.meanpara.genrbase[thisindxparagenrbase]
        stdvparagenrscalbase = gmod.stdvpara.genrbase[thisindxparagenrbase]
        if scalparagenrbase == 'eerr':
            cdfnminm = gmod.cdfnminmparagenrscalbaseunit[thisindxparagenrbase]
            cdfndiff = gmod.listparagenrscalbaseunitdiff[thisindxparagenrbase]
            paragenrscalbaseunit = tdpy.cdfn_eerr(paragenrscalbase, meanparagenrscalbase, stdvparagenrscalbase, \
                                                   cdfnminm, cdfndiff)
        else:
            paragenrscalbaseunit = tdpy.cdfn_gaus(paragenrscalbase, meanparagenrscalbase, stdvparagenrscalbase)

    elif scalparagenrbase == 'pois':
        paragenrscalbaseunit = paragenrscalbase
    
    if gdat.booldiag:
        if paragenrscalbaseunit == 0:
            print('Warning. CDF is zero.')

    return paragenrscalbaseunit


def icdf_paragenrscalfull(gdat, strgmodl, paragenrunitfull, indxparagenrfullelem):
    
    gmod = getattr(gdat, strgmodl)

    paragenrscalfull = np.empty_like(paragenrunitfull)
    for scaltype in gdat.listscaltype:
        listindxparagenrbasescal = gmod.indxpara.genrbasescal[scaltype]
        if len(listindxparagenrbasescal) == 0:
            continue
        paragenrscalfull[listindxparagenrbasescal] = icdf_paragenrscalbase(gdat, strgmodl, paragenrunitfull[listindxparagenrbasescal], \

                            scaltype, listindxparagenrbasescal)
    
        if gdat.booldiag and not np.isfinite(paragenrscalfull).all():
            print('')
            print('')
            print('')
            raise Exception('')

    if indxparagenrfullelem is not None:
        for l in gmod.indxpopl:
            for g in gmod.indxparagenrelemsing[l]:
                indxparagenrfulltemp = indxparagenrfullelem[l][gmod.namepara.genrelem[l][g]]
                if indxparagenrfulltemp.size == 0:
                    continue
                
                paragenrscalfull[indxparagenrfulltemp] = icdf_trap(gdat, strgmodl, paragenrunitfull[indxparagenrfulltemp], paragenrscalfull, \

        gmod.scalpara.genrelem[l][g], gmod.namepara.genrelem[l][g], l)
    
                if gdat.booldiag:
                    if not np.isfinite(paragenrscalfull[indxparagenrfulltemp]).all():
                        print('')
                        print('')
                        print('')
                        print('paragenrscalfull')
                        print(paragenrscalfull)
                        raise Exception('')

    if gdat.booldiag and not np.isfinite(paragenrscalfull).all():
        print('')
        print('')
        print('')
        print('paragenrscalfull')
        print(paragenrscalfull)
        raise Exception('')
    
    return paragenrscalfull

    
def icdf_paragenrscalbase(gdat, strgmodl, paragenrunitbase, scaltype, indxparagenrbasescal):
    
    gmod = getattr(gdat, strgmodl)
    
    if scaltype == 'self' or scaltype == 'logt' or scaltype == 'atan':
        minmparagenrscalbase = np.asarray(gmod.minmpara.genrbase[indxparagenrbasescal], dtype=float)
        maxmparagenrscalbase = np.asarray(gmod.maxmpara.genrbase[indxparagenrbasescal], dtype=float)

    if scaltype == 'self':
        paragenrscalbase = tdpy.icdf_self(paragenrunitbase, minmparagenrscalbase, maxmparagenrscalbase)
    elif scaltype == 'logt':
        paragenrscalbase = tdpy.icdf_logt(paragenrunitbase, minmparagenrscalbase, maxmparagenrscalbase)
    elif scaltype == 'atan':
        listmaxmparagenrscalbase = gmod.listmaxmparagenrscalbase[indxparagenrbasescal]
        paragenrscalbase = tdpy.icdf_atan(paragenrunitbase, minmparagenrscalbase, listmaxmparagenrscalbase)
    elif scaltype == 'gaus' or scaltype == 'eerr':
        listmeanparagenrscalbase = np.asarray(gmod.meanpara.genrbase[indxparagenrbasescal], dtype=float)
        liststdvparagenrscalbase = np.asarray(gmod.stdvpara.genrbase[indxparagenrbasescal], dtype=float)
        if scaltype == 'eerr':
            cdfnminmparagenrscalbaseunit = np.asarray(gmod.cdfnminmparagenrscalbaseunit[indxparagenrbasescal], dtype=float)
            listparagenrscalbaseunitdiff = np.asarray(gmod.listparagenrscalbaseunitdiff[indxparagenrbasescal], dtype=float)
            paragenrscalbase = tdpy.icdf_eerr(paragenrunitbase, listmeanparagenrscalbase, liststdvparagenrscalbase, \
                                                                cdfnminmparagenrscalbaseunit, listparagenrscalbaseunitdiff)
        else:
            paragenrscalbase = tdpy.icdf_gaus(paragenrunitbase, listmeanparagenrscalbase, liststdvparagenrscalbase)
    elif scaltype == 'drct':
        paragenrscalbase = paragenrunitbase
    
    if gdat.booldiag:
        if not np.isfinite(paragenrscalbase).all():
            print('')
            print('')
            print('')
            print('scaltype')
            print(scaltype)
            print('paragenrscalbase')
            print(paragenrscalbase)
            print('type(paragenrscalbase)')
            print(type(paragenrscalbase))
            print('paragenrscalbase.dtype')
            print(paragenrscalbase.dtype)
            raise Exception('')

    return paragenrscalbase


def icdf_trap(gdat, strgmodl, cdfn, paragenrscalfull, scalcomp, nameparagenrelem, l):
    
    gmod = getattr(gdat, strgmodl)

    if scalcomp == 'powrfix':
        minm = getattr(gmod.minmpara, nameparagenrelem)
        maxm = getattr(gmod.maxmpara, nameparagenrelem)
        exponent = float(gdat.truefluxdistslop)
        if exponent == -1.:
            return tdpy.icdf_logt(cdfn, minm, maxm)
        return tdpy.icdf_powr(cdfn, minm, maxm, -exponent)
    
    if scalcomp == 'self' or scalcomp == 'powr' or scalcomp == 'dpowslopbrek' or scalcomp == 'logt':
        minm = getattr(gmod.minmpara, nameparagenrelem)
    
    if scalcomp != 'self':
        maxm = getattr(gmod.maxmpara, nameparagenrelem)
    
    if scalcomp == 'powr':
        slop = paragenrscalfull[getattr(gmod.indxpara, 'slopprio%spop%d' % (nameparagenrelem, l))]
        if gdat.booldiag:
            if not np.isfinite(slop):
                print('')
                print('')
                print('')
                raise Exception('')
            if maxm < minm:
                print('')
                print('')
                print('')
                raise Exception('')
        icdf = tdpy.icdf_powr(cdfn, minm, maxm, slop)

    if scalcomp == 'dpowslopbrek':
        distbrek = paragenrscalfull[getattr(gmod.indxpara, 'brekprio' + nameparagenrelem)[l]]
        sloplowr = paragenrscalfull[getattr(gmod.indxpara, 'sloplowrprio' + nameparagenrelem)[l]]
        slopuppr = paragenrscalfull[getattr(gmod.indxpara, 'slopupprprio' + nameparagenrelem)[l]]
        icdf = tdpy.icdf_dpow(cdfn, minm, maxm, distbrek, sloplowr, slopuppr)
    
    if scalcomp == 'expo':
        sexp = getattr(gmod, nameparagenrelem + 'distsexppop%d' % l)
        icdf = tdpy.icdf_expo(cdfn, maxm, sexp)
    
    if scalcomp == 'self':
        minm = getattr(gmod.minmpara, nameparagenrelem)
        maxm = getattr(gmod.maxmpara, nameparagenrelem)
        icdf = tdpy.icdf_self(cdfn, minm, maxm)
    
    if scalcomp == 'logt':
        icdf = tdpy.icdf_logt(cdfn, minm, maxm)
    
    if scalcomp == 'dexp':
        scal = paragenrscalfull[getattr(gmod.indxpara, nameparagenrelem + 'distscal')[l]]
        icdf = tdpy.icdf_dexp(cdfn, maxm, scal)
    
    if scalcomp == 'lnormeanstdv':
        distmean = paragenrscalfull[getattr(gmod.indxpara, nameparagenrelem + 'distmean')[l]]
        diststdv = paragenrscalfull[getattr(gmod.indxpara, nameparagenrelem + 'diststdv')[l]]
        icdf = tdpy.icdf_lnor(cdfn, distmean, diststdv)
    
    if scalcomp == 'igam':
        slop = paragenrscalfull[getattr(gmod.indxpara, 'slopprio%s%d' % (nameparagenrelem, l))[l]]
        cutf = getattr(gdat, 'cutf' + nameparagenrelem)
        icdf = tdpy.icdf_igam(cdfn, slop, cutf)
    
    if scalcomp == 'gaus':
        distmean = paragenrscalfull[getattr(gmod.indxpara, nameparagenrelem + 'distmean')[l]]
        diststdv = paragenrscalfull[getattr(gmod.indxpara, nameparagenrelem + 'diststdv')[l]]
        icdf = tdpy.icdf_gaus(cdfn, distmean, diststdv)
    
    if gdat.booldiag:
        if not np.isfinite(icdf).all():
            print('')
            print('')
            print('')
            print('icdf')
            print(icdf)
            raise Exception('')

    return icdf


def cdfn_trap(gdat, gdatmodi, strgmodl, icdf, indxpoplthis):
    
    gmod = getattr(gdat, strgmodl)
    gdatobjt = retr_gdatobjt(gdat, gdatmodi, strgmodl)
    
    scaltemp = gmod.scalpara.genrelem[indxpoplthis]
    
    cdfn = np.empty_like(icdf)
    for k, nameparagenrelem in enumerate(gmod.namepara.genrelem[indxpoplthis]):
        
        if scaltemp[k] == 'self' or scaltemp[k] == 'dexp' or scaltemp[k] == 'expo' \
                                                                        or scaltemp[k] == 'powr' or scaltemp[k] == 'dpowslopbrek':
            minm = getattr(gdat.fitt.minmpara, nameparagenrelem)
            if scaltemp[k] == 'powr':
                maxm = getattr(gdat.fitt.maxm, nameparagenrelem)
                slop = gdatobjt.this.paragenrscalfull[getattr(gdat.fitt.indxpara, 'genrbase' + nameparagenrelem + 'slop')[indxpoplthis]]
                cdfn[k] = cdfn_powr(icdf[k], minm, maxm, slop)
            elif scaltemp[k] == 'dpowslopbrek':
                maxm = getattr(gdat.fitt.maxm, nameparagenrelem)
                brek = gdatobjt.this.paragenrscalfull[getattr(gdat.fitt.indxpara, 'genrbase' + nameparagenrelem + 'distbrek')[indxpoplthis]]
                sloplowr = gdatobjt.this.paragenrscalfull[getattr(gdat.fitt.indxpara, 'genrbase' + nameparagenrelem + 'sloplowr')[indxpoplthis]]
                slopuppr = gdatobjt.this.paragenrscalfull[getattr(gdat.fitt.indxpara, 'genrbase' + nameparagenrelem + 'slopuppr')[indxpoplthis]]
                cdfn[k] = cdfn_dpow(icdf[k], minm, maxm, brek, sloplowr, slopuppr)
            else:
                maxm = getattr(gdat.fitt.maxmpara, nameparagenrelem)
                cdfn[k] = tdpy.cdfn_self(icdf[k], minm, maxm)
        if scaltemp[k] == 'logt':
            cdfn[k] = tdpy.cdfn_logt(icdf[k], getattr(gdat.fitt.minmpara, nameparagenrelem),
                                     getattr(gdat.fitt.maxmpara, nameparagenrelem))
        if scaltemp[k] == 'lnormeanstdv':
            distmean = gdatmodi.paragenrscalfull[getattr(gdat.fitt.indxpara, 'genrbase' + nameparagenrelem + 'distmean')[indxpoplthis]]
            diststdv = gdatmodi.paragenrscalfull[getattr(gdat.fitt.indxpara, 'genrbase' + nameparagenrelem + 'diststdv')[indxpoplthis]]
            cdfn[k] = cdfn_lnor(icdf[k], distmean, slop)
        if scaltemp[k] == 'igam':
            slop = gdatmodi.paragenrscalfull[getattr(gdat.fitt.indxpara, 'genrbase' + nameparagenrelem + 'slop')[indxpoplthis]]
            cutf = getattr(gdat, 'cutf' + nameparagenrelem)
            cdfn[k] = cdfn_igam(icdf[k], slop, cutf)
        if scaltemp[k] == 'gaus':
            distmean = gdatmodi.paragenrscalfull[getattr(gdat.fitt.indxpara, 'genrbase' + nameparagenrelem + 'distmean')[indxpoplthis]]
            diststdv = gdatmodi.paragenrscalfull[getattr(gdat.fitt.indxpara, 'genrbase' + nameparagenrelem + 'diststdv')[indxpoplthis]]
            cdfn[k] = cdfn_gaus(icdf[k], distmean, diststdv)
    
    return cdfn


### update sampler state
def updt_stat(gdat, gdatmodi):
   
    if gdat.typeverb > 1:
        print('updt_stat()')
    
    # update the sample and the unit sample vectors
    gdatmodi.this.lpritotl = gdatmodi.next.lpritotl
    gdatmodi.this.lliktotl = gdatmodi.next.lliktotl
    gdatmodi.this.lpostotl = gdatmodi.next.lpostotl
    gdatmodi.this.paragenrscalfull[gdatmodi.indxsampmodi] = np.copy(gdatmodi.next.paragenrscalfull[gdatmodi.indxsampmodi])
    gdatmodi.this.paragenrunitfull[gdatmodi.indxsampmodi] = np.copy(gdatmodi.next.paragenrunitfull[gdatmodi.indxsampmodi])

    # Keep derived map/stat products synchronized with accepted state so
    # per-sweep frame plots reflect chain evolution between checkpoints.
    listnamevarbsync = ['cntpmodl', 'cntpresi', 'llik', 'llikmean', 'llikcmea', 'lpri',
                        'conv', 'convelem', 'magn', 'defl', 'deflsubh', 'deflextr',
                        'convpsec', 'convpsecodim', 'convpsecelem', 'convpsecelemodim',
                        'cntplens', 'cntplensgrad', 'cntplensgradmgtd']
    for e in getattr(gdat.fitt, 'indxsersfgrd', []):
        listnamevarbsync.append('deflhostisf%d' % e)

    for namevarb in listnamevarbsync:
        if hasattr(gdatmodi.next, namevarb):
            setattr(gdatmodi.this, namevarb, deepcopy(getattr(gdatmodi.next, namevarb)))

    if gdatmodi.this.indxproptype > 0:
        gdatmodi.this.indxelemfull = deepcopy(gdatmodi.next.indxelemfull)
        gdatmodi.this.indxparagenrelemfull = retr_indxparagenrelemfull(gdat, gdatmodi.this.indxelemfull, 'fitt')


def initcompfromstat(gdat, gdatmodi, namerefr, boolstrict=False):

    gmod = gdat.fitt
    statethis = gmod.this if gdatmodi is None else gdatmodi.this
    
    for l in gmod.indxpopl:
        for g, nameparagenrelem in enumerate(gmod.namepara.genrelem[l]):
            minm = getattr(gdat.fitt.minmpara, nameparagenrelem)
            maxm = getattr(gdat.fitt.maxmpara, nameparagenrelem)
            try:
                comp = getattr(gdat, namerefr + nameparagenrelem)[l][0, :]
                if gmod.scalpara.genrelem[l][g] == 'self' or gmod.scalpara.genrelem[l][g] == 'logt':
                    if gmod.scalpara.genrelem[l][g] == 'self':
                        compunit = tdpy.cdfn_self(comp, minm, maxm)
                    if gmod.scalpara.genrelem[l][g] == 'logt':
                        compunit = tdpy.cdfn_logt(comp, minm, maxm)
                if gmod.scalpara.genrelem[l][g] == 'expo':
                    scal = getattr(gdat.fitt, 'gangdistsexp')
                    maxm = getattr(gdat.fitt.maxm, nameparagenrelem)
                    compunit = cdfn_expo(icdf, maxm, scal)
                if gmod.scalpara.genrelem[l][g] == 'powr' or gmod.scalpara.genrelem[l][g] == 'igam':
                    slop = statethis.paragenrscalfull[getattr(gdat.fitt.indxpara, 'genrbase' + nameparagenrelem + 'slop')[l]]
                    if gmod.scalpara.genrelem[l][g] == 'powr':
                        compunit = cdfn_powr(comp, minm, maxm, slop)
                    if gmod.scalpara.genrelem[l][g] == 'igam':
                        cutf = getattr(gdat, 'cutf' + nameparagenrelem)
                        compunit = cdfn_igam(comp, slop, cutf)
                if gmod.scalpara.genrelem[l][g] == 'dpowslopbrek':
                    brek = statethis.paragenrscalfull[getattr(gdat.fitt.indxpara, 'genrbase' + nameparagenrelem + 'distbrek')[l]]
                    sloplowr = statethis.paragenrscalfull[getattr(gdat.fitt.indxpara, 'genrbase' + nameparagenrelem + 'sloplowr')[l]]
                    slopuppr = statethis.paragenrscalfull[getattr(gdat.fitt.indxpara, 'genrbase' + nameparagenrelem + 'slopuppr')[l]]
                    compunit = cdfn_powr(comp, minm, maxm, brek, sloplowr, slopuppr)
                if gmod.scalpara.genrelem[l][g] == 'gaus':
                    distmean = statethis.paragenrscalfull[getattr(gdat.fitt.indxpara, 'genrbase' + nameparagenrelem + 'distmean')[l]]
                    diststdv = statethis.paragenrscalfull[getattr(gdat.fitt.indxpara, 'genrbase' + nameparagenrelem + 'diststdv')[l]]
                    compunit = cdfn_gaus(comp, distmean, diststdv)
            except:
                if boolstrict:
                    raise
                if gdat.typeverb > 0:
                    print('Initialization from the reference catalog failed for %s. Sampling randomly...' % nameparagenrelem)
                compunit = np.random.rand(statethis.paragenrscalfull[gmod.indxpara.numbelem[l]].astype(int))
            if l >= len(statethis.indxparagenrelemfull) or nameparagenrelem not in statethis.indxparagenrelemfull[l]:
                if boolstrict:
                    raise ValueError('Missing component parameter indices: %s' % nameparagenrelem)
                continue
            indxelemtemp = statethis.indxparagenrelemfull[l][nameparagenrelem]
            if len(indxelemtemp) == 0:
                continue
            if np.ndim(compunit) == 0:
                compunittarg = np.full(len(indxelemtemp), compunit)
            else:
                compunit = np.asarray(compunit)
                if compunit.size < len(indxelemtemp):
                    if boolstrict:
                        raise ValueError('Incomplete component parameters: %s' % nameparagenrelem)
                    compunittarg = np.random.rand(len(indxelemtemp))
                else:
                    compunittarg = compunit[:len(indxelemtemp)]
            statethis.paragenrunitfull[indxelemtemp] = compunittarg


### find the set of pixels in proximity to a position on the map
def retr_indxpixlelemconc(gdat, strgmodl, dictelem, l):
    
    gmod = getattr(gdat, strgmodl)

    if l >= len(dictelem) or 'xpos' not in dictelem[l] or 'ypos' not in dictelem[l]:
        return np.array([], dtype=int), np.array([], dtype=int)
    amplname = gmod.nameparagenrelemampl[l]
    if amplname not in dictelem[l]:
        return np.array([], dtype=int), np.array([], dtype=int)
    
    xpos = dictelem[l]['xpos']
    ypos = dictelem[l]['ypos']
    varbampl = dictelem[l][amplname]
    
    field_psf = isinstance(getattr(gmod, 'field_psf', None), FieldDependentPSF)
    if gmod.typeelemspateval[l] == 'locl' and not (field_psf and gmod.boolelempsfn[l]):
        listindxpixlelem = [[] for k in range(xpos.size)]
        for k in range(xpos.size):
            indxpixlpnts = retr_indxpixl(gdat, ypos[k], xpos[k])
            
            indxfluxproxtemp = np.digitize(varbampl[k], gdat.blimpara.prox)
            if indxfluxproxtemp > 0:
                indxfluxproxtemp -= 1
            if indxfluxproxtemp == gdat.blimpara.prox.size - 1:
                print('Warning! Index of the proximity pixel list overflew. Taking the largest list...')
                indxfluxproxtemp -= 1
            indxpixlelem = gdat.indxpixlprox[indxfluxproxtemp][indxpixlpnts]
            if isinstance(indxpixlelem, int):
                indxpixlelem = gdat.indxpixl
            listindxpixlelem[k] = indxpixlelem

        listindxpixlelemconc = np.unique(np.concatenate(listindxpixlelem))
    else:
        listindxpixlelemconc = gdat.indxpixl
        listindxpixlelem = [gdat.indxpixl for _ in range(np.size(xpos))]
    
    return listindxpixlelem, listindxpixlelemconc


### find the distance between two points on the map
def retr_angldistunit(gdat, xpos, ypos, indxpixlelem, retranglcosi=False):
   
    if gdat.typepixl == 'heal':
        xdat, ydat, zaxi = retr_unit(xpos, ypos)
        anglcosi = gdat.xdatgrid[indxpixlelem] * xdat + gdat.ydatgrid[indxpixlelem] * ydat + gdat.zaxigrid[indxpixlelem] * zaxi
        
        if retranglcosi:
            return anglcosi
        else:
            angldist = np.arccos(anglcosi)
            return angldist
    
    else:
        angldist = retr_gang(xpos - gdat.xposgrid[indxpixlelem], ypos - gdat.yposgrid[indxpixlelem])
        
        return angldist
    

### find the pixel index of a point on the map
def retr_indxpixl(gdat, ypos, xpos):

    if gdat.typepixl == 'heal':
        indxpixl = gdat.pixlcnvt[hp.ang2pix(gdat.numbsideheal, np.pi / 2. - ypos, xpos)]
        if gdat.booldiag:
            if (indxpixl == -1).any():  
                print('')
                print('')
                print('')
                raise Exception('pixlcnvt went negative!')

    if gdat.typepixl == 'cart':
        indxlgcr = np.floor(gdat.numbsidecart * (xpos - gdat.minmxposdata) / 2. / gdat.maxmgangdata).astype(int)
        indxbgcr = np.floor(gdat.numbsidecart * (ypos - gdat.minmyposdata) / 2. / gdat.maxmgangdata).astype(int)

        if np.isscalar(indxlgcr):
            if indxlgcr < 0:
                indxlgcr = 0
            if indxlgcr >= gdat.numbsidecart:
                indxlgcr = gdat.numbsidecart - 1
        else:
            indxlgcr[np.where(indxlgcr < 0)] = 0
            indxlgcr[np.where(indxlgcr >= gdat.numbsidecart)] = gdat.numbsidecart - 1
            
        if np.isscalar(indxbgcr):
            if indxbgcr < 0:
                indxbgcr = 0
            if indxbgcr >= gdat.numbsidecart:
                indxbgcr = gdat.numbsidecart - 1
        else:
            indxbgcr[np.where(indxbgcr < 0)] = 0
            indxbgcr[np.where(indxbgcr >= gdat.numbsidecart)] = gdat.numbsidecart - 1
            
        indxpixl = indxlgcr * gdat.numbsidecart + indxbgcr
    
    # convert to an index of non-zero exposure pixels
    #indxpixl = gdat.indxpixlroficnvt[indxpixl]

    return indxpixl


## obtain count maps
def retr_cntp(gdat, sbrt):
   
    if gdat.typeverb > 0:
        print('Computing the counts per pixel...')
        print('Array convention: (energy_bin, spatial_pixel, event_class).')
        print('Using dimensions (numbener, numbpixl, numbdqlt) = (%d, %d, %d).' % (gdat.numbener, gdat.numbpixl, gdat.numbdqlt))
    if gdat.typeverb > 1:
        print('sbrt')
        summgene(sbrt)
        print('gdat.expo')
        summgene(gdat.expo)
        print('gdat.apix')
        print(gdat.apix)

    cntp = sbrt * gdat.expo * gdat.apix
    if gdat.enerdiff:
        if gdat.typeverb > 1:
            print('gdat.deltener')
            print(gdat.deltener)
        cntp *= gdat.deltener[:, None, None] 
    
    if gdat.typeverb > 1:
        print('cntp')
        summgene(cntp)

    return cntp


def _retr_sbrt_from_cntp(gdat, cntp):
    """Return brightness whose exposure conversion reproduces ``cntp``."""
    count_scale = np.asarray(gdat.expo, dtype=float) * gdat.apix
    if gdat.enerdiff:
        count_scale = count_scale * np.asarray(gdat.deltener)[:, None, None]
    count_scale = np.broadcast_to(count_scale, np.shape(cntp))
    brightness = np.zeros_like(cntp, dtype=float)
    np.divide(cntp, count_scale, out=brightness, where=count_scale > 0.0)
    return brightness


## plotting
### construct path for plots
def retr_plotpath(gdat, gdatmodi, strgpdfn, strgstat, strgmodl, strgplot, nameinte=''):
    
    if strgmodl == 'true' or strgstat == '':
        path = gdat.pathinit + nameinte + strgplot + '.%s' % gdat.typefileplot
    elif strgstat == 'pdfn' or strgstat == 'mlik':
        path = gdat.pathplotcnfg + strgpdfn + '/finl/' + nameinte + strgstat + strgplot + '.%s' % gdat.typefileplot
    elif strgstat == 'this':
        if gdatmodi is None or not hasattr(gdatmodi, 'cntrswep'):
            # Post-processing may request "this" plots without a live sampler state.
            path = gdat.pathplotcnfg + strgpdfn + '/finl/' + nameinte + strgstat + strgplot + '.%s' % gdat.typefileplot
        else:
            path = gdat.pathplotcnfg + strgpdfn + '/fram/' + nameinte + strgstat + strgplot + '_swep%09d.%s' % (gdatmodi.cntrswep, gdat.typefileplot)
    
    return prefix_visual_filename(path)


### determine the marker size
def retr_mrkrsize(gdat, strgmodl, compampl, nameparagenrelemampl):
    
    gmod = getattr(gdat, strgmodl)
    minm = getattr(gdat.minmpara, nameparagenrelemampl) 
    maxm = getattr(gdat.maxmpara, nameparagenrelemampl)
    mrkrsize = (np.sqrt(compampl) - np.sqrt(minm)) / (np.sqrt(maxm) - np.sqrt(minm)) * (gdat.maxmmrkrsize - gdat.minmmrkrsize) + gdat.minmmrkrsize
    
    return mrkrsize


## experiment specific
def retr_psfphubb(gdat, gmod):

    gmod.psfpexpr = np.array([0.080, 0.087]) / gdat.anglfact


def retr_psfpchan(gdat, gmod):

    if gdat.numbenerfull == 5:
        gmod.psfpexpr = np.array([0.424 / gdat.anglfact, 2.75, 0.424 / gdat.anglfact, 2.59, 0.440 / gdat.anglfact, 2.47, 0.457 / gdat.anglfact, 2.45, 0.529 / gdat.anglfact, 3.72])
    if gdat.numbenerfull == 2:
        gmod.psfpexpr = np.array([0.427 / gdat.anglfact, 2.57, 0.449 / gdat.anglfact, 2.49])


def retr_psfpsdss(gdat, gmod):
    """Set representative Gaussian PSF widths for the five SDSS bands."""
    fwhm_arcsec = np.array([1.35, 1.25, 1.20, 1.30, 1.45])  # [arcsec], z i r g u
    gmod.psfpexpr = _gaussian_sigma_approx(fwhm_arcsec) / gdat.anglfact
   

def retr_psfpsdyn(gmod):

    gmod.psfpexpr = np.array([0.05])
   

def retr_refrchaninit(gdat):
    
    gdat.indxrefr = np.arange(gdat.numbrefr)
    
    gdat.dictrefr = []
    for q in gdat.indxrefr:
        gdat.dictrefr.append(dict())
    
    gdat.refr.namepara.elemsign = ['flux', 'magt']
    
    gdat.refr.lablelem = ['Xue+2011', 'Wolf+2008']
    
    gdat.listnamerefr += ['xu11', 'wo08']
    
    setattr(gdat, 'plotminmotyp', 0.)
    setattr(gdat, 'plottmaxmotyp', 1.)
    setattr(gmod.lablrootpara, 'otyp', 'O')
    setattr(gdat, 'scalotypplot', 'self')
    
    setattr(gmod.lablrootpara, 'otypxu11', 'O')
    for name in gdat.listnamerefr:
        setattr(gdat, 'plotminmotyp' + name, 0.)
        setattr(gdat, 'plotmaxmotyp' + name, 1.)
    
    if gdat.strgcnfg == 'pcat_chan_inpt_home4msc':
        with open_narr(gdat.pathinpt + 'ECDFS_Cross_ID_Hsu2014.txt', 'r') as thisfile:
            for k, line in enumerate(thisfile):
                if k < 18:
                    continue
                rasccand =line[2]
                declcand =line[2]
       
    gdat.refr.namepara.elem[0] += ['xpos', 'ypos', 'flux', 'sind', 'otyp', 'lumi']
    gdat.refr.namepara.elem[1] += ['xpos', 'ypos', 'magt', 'reds', 'otyp']


def retr_refrchanfinl(gdat):
    
    booltemp = False
    if gdat.anlytype.startswith('extr'):
        if gdat.numbsidecart == 300:
            gdat.numbpixlxposshft[0] = 1490
            gdat.numbpixlyposshft[0] = 1430
        else:
            booltemp = True
    elif gdat.anlytype.startswith('home'):
        gdat.numbpixlxposshft[0] = 0
        gdat.numbpixlyposshft[0] = 0
    
        if gdat.numbsidecart == 600:
            pass
        elif gdat.numbsidecart == 100:
            indxtile = int(gdat.anlytype[-4:])
            numbsidecntr = int(gdat.anlytype[8:12])
            numbtileside = numbsidecntr / gdat.numbsidecart
            indxtilexaxi = indxtile // numbtileside
            indxtileyaxi = indxtile % numbtileside
            gdat.numbpixlxposshft[0] += indxtilexaxi * gdat.numbsidecart
            gdat.numbpixlyposshft[0] += indxtileyaxi * gdat.numbsidecart
        elif gdat.numbsidecart == 300:
            gdat.numbpixlxposshft[0] += 150
            gdat.numbpixlyposshft[0] += 150
        else:
            booltemp = True
    else:
        booltemp = True

    if booltemp:
        print('')
        print('')
        print('')
        raise Exception('Reference elements cannot be aligned with the spatial axes!')
    
    ## WCS object for rotating reference elements into the ROI
    if gdat.numbener == 2:
        gdat.listpathwcss.append(gdat.pathinpt + 'CDFS-4Ms-0p5to2-asca-im-bin1.fits')
    else:
        gdat.listpathwcss.append(gdat.pathinpt + '0.5-0.91028_flux_%sMs.img' % gdat.anlytype[4])
    
    # Xue et al. (2011)
    #with open(gdat.pathinpt + 'chancatl.txt', 'r') as thisfile:
    pathfile = gdat.pathinpt + 'Xue2011.fits'
    _narrate_io(pathfile, 'r')
    hdun = pf.open(pathfile)
    hdun.info()
    xposchan = hdun[1].data['_Glon'] / 180. * pi
    yposchan = hdun[1].data['_Glat'] / 180. * pi
    fluxchansoft = hdun[1].data['SFlux']
    fluxchanhard = hdun[1].data['HFlux']
    objttypechan = hdun[1].data['Otype']
    gdat.refrlumi[0][0] = hdun[1].data['Lx']
    
    # position
    gdat.refr.dictelem[0]['xpos'] = xposchan
    gdat.refr.dictelem[0]['ypos'] = yposchan

    # spectra
    gdat.refrspec = [[np.zeros((3, gdat.numbener, xposchan.size))]]
    if gdat.numbener == 2:
        gdat.refrspec[0][0, 0, :] = fluxchansoft * 0.624e9
        gdat.refrspec[0][0, 1, :] = fluxchanhard * 0.624e9 / 16.
    else:
        gdat.refrspec[0][0, :, :] = 2. * fluxchansoft[None, :] * 0.624e9
    gdat.refrspec[0][1, :, :] = gdat.refrspec[0][0, :, :]
    gdat.refrspec[0][2, :, :] = gdat.refrspec[0][0, :, :]
   
    # fluxes
    gdat.refrflux[0] = gdat.refrspec[0][:, gdat.indxenerpivt, :]

    # spectral indices
    if gdat.numbener > 1:
        gdat.refrsind[0] = -np.log(gdat.refrspec[0][0, 1, :] / gdat.refrspec[0][0, 0, :]) / np.log(np.sqrt(7. / 2.) / np.sqrt(0.5 * 2.))

    ## object type
    objttypechantemp = np.zeros(xposchan.size) - 1.
    indx = np.where(objttypechan == 'AGN')[0]
    objttypechantemp[indx] = 0.165
    indx = np.where(objttypechan == 'Galaxy')[0]
    objttypechantemp[indx] = 0.495
    indx = np.where(objttypechan == 'Star')[0]
    objttypechantemp[indx] = 0.835
    gdat.refrotyp[0][0] = objttypechantemp

    # Wolf et al. (2011)
    path = gdat.pathdata + 'inpt/Wolf2008.fits'
    data = astropy.io.fits.getdata(path)
    gdat.refrxpos[1] = np.deg2rad(data['_Glon'])
    gdat.refrxpos[1] = ((gdat.refrxpos[1] - pi) % (2. * pi)) - pi
    gdat.refrypos[1] = np.deg2rad(data['_Glat'])
    gdat.refrmagt[1][0] = data['Rmag']
    gdat.refrreds[1][0] = data['MCz']
  
    #listname = []
    #for k in range(data['MCclass'].size):
    #    if not data['MCclass'][k] in listname:
    #        listname.append(data['MCclass'][k])
    listname = ['Galaxy', 'Galaxy  (Uncl!)', 'QSO     (Gal?)', 'Galaxy  (Star?)', 'Star', 'Strange Object', 'QSO', 'WDwarf']
    gdat.refrotyp[1][0] = np.zeros_like(gdat.refrreds[1][0]) - 1. 
    for k, name in enumerate(listname):
        indx = np.where(data['MCclass'] == name)[0]
        gdat.refrotyp[1][0][indx] = k / 10.
    
    # error budget
    for name in ['xpos', 'ypos', 'sind', 'otyp', 'lumi', 'magt', 'reds']:
        refrtile = [[] for q in gdat.indxrefr]
        refrfeat = getattr(gdat.refr, name)
        for q in gdat.indxrefr:
            if len(refrfeat[q]) > 0:
                refrtile[q] = np.tile(refrfeat[q], (3, 1))
        setattr(gdat.refr, name, refrtile)
        

def retr_refrferminit(gdat):
    
    gdat.listnamerefr += ['ac15', 'ma05']
    gdat.indxrefr = np.arange(gdat.numbrefr)
    
    gdat.refr.lablelem = ['Acero+2015', 'Manchester+2005']

    gdat.refr.namepara.elemsign = ['flux', 'flux0400']
    
    setattr(gmod.lablrootpara, 'curvac15', '%s_{3FGL}' % gdat.lablcurv)
    setattr(gmod.lablrootpara, 'expcac15', 'E_{c,3FGL}')
    
    for name in gdat.listnamerefr:
        setattr(gdat.minmpara, 'curv' + name, -1.)
        setattr(gdat.maxmpara, 'curv' + name, 1.)
        setattr(gdat.minmpara, 'expc' + name, 0.1)
        setattr(gdat.maxmpara, 'expc' + name, 10.)
   
    gdat.refr.namepara.elem[0] += ['xpos', 'ypos', 'flux', 'sind', 'curv', 'expc', 'tvar', 'etag', 'styp', 'sindcolr0001', 'sindcolr0002']
    gdat.refr.namepara.elem[1] += ['xpos', 'ypos', 'flux0400', 'per0', 'per1']


def retr_refrfermfinl(gdat):

    gdat.minmstyp = -0.5
    gdat.maxmstyp = 3.5
    gdat.lablstyp = 'S'
    gmod.scalstypplot = 'self'
    
    gdat.minmtvar = 0.
    gdat.maxmtvar = 400.
    gdat.labltvar = 'T'
    gmod.scaltvarplot = 'logt'
    
    # Acero+2015
    path = gdat.pathdata + 'expr/pnts/gll_psc_v16.fit'
    fgl3 = astropy.io.fits.getdata(path)
    
    gdat.refr.dictelem[0]['xpos'] = np.deg2rad(fgl3['glon'])
    gdat.refr.dictelem[0]['xpos'] = np.pi - ((gdat.refr.dictelem[0]['xpos'] - np.pi) % (2. * np.pi))
    gdat.refr.dictelem[0]['ypos'] = np.deg2rad(fgl3['glat'])
    
    gdat.refr.numbelemfull = gdat.refr.dictelem[0]['xpos'].size

    gdat.refrspec = [np.empty((3, gdat.numbener, gdat.refr.dictelem[0]['xpos'].size))]
    gdat.refrspec[0][0, :, :] = np.stack((fgl3['Flux300_1000'], fgl3['Flux1000_3000'], fgl3['Flux3000_10000']))[gdat.indxenerincl, :] / gdat.deltener[:, None]
    
    fgl3specstdvtemp = np.stack((fgl3['Unc_Flux100_300'], fgl3['Unc_Flux300_1000'], fgl3['Unc_Flux1000_3000'], fgl3['Unc_Flux3000_10000'], \
                                                        fgl3['Unc_Flux10000_100000']))[gdat.indxenerincl, :, :] / gdat.deltener[:, None, None] 
    gdat.refrspec[0][1, :, :] = gdat.refrspec[0][0, :, :] + fgl3specstdvtemp[:, :, 0]
    gdat.refrspec[0][2, :, :] = gdat.refrspec[0][0, :, :] + fgl3specstdvtemp[:, :, 1]
    if not np.isfinite(gdat.refrspec[0]).all():
        raise ValueError('The Fermi reference catalog contains non-finite spectra; refusing to replace them with zero flux')
    
    gdat.refrflux[0] = gdat.refrspec[0][:, gdat.indxenerpivt, :]
    gdat.refrsindcolr0001[0] = -np.log(gdat.refrspec[0][:, 1, :] / gdat.refrflux[0]) / np.log(gdat.bctrpara.ener[1] / gdat.enerpivt)
    gdat.refrsindcolr0002[0] = -np.log(gdat.refrspec[0][:, 2, :] / gdat.refrflux[0]) / np.log(gdat.bctrpara.ener[2] / gdat.enerpivt)
    fgl3axisstdv = (fgl3['Conf_68_SemiMinor'] + fgl3['Conf_68_SemiMajor']) * 0.5
    fgl3anglstdv = np.deg2rad(fgl3['Conf_68_PosAng']) # [rad]
    fgl3xposstdv = fgl3axisstdv * abs(np.cos(fgl3anglstdv))
    fgl3yposstdv = fgl3axisstdv * abs(np.sin(fgl3anglstdv))

    gdat.refretag[0] = np.zeros(gdat.refr.dictelem[0]['xpos'].size, dtype=object)
    for k in range(gdat.refr.dictelem[0]['xpos'].size):
        gdat.refretag[0][k] = '%s, %s, %s' % (fgl3['Source_Name'][k], fgl3['CLASS1'][k], fgl3['ASSOC1'][k])
    gdat.refrtvar[0] = fgl3['Variability_Index']
    
    gdat.refrstyp[0] = np.zeros_like(gdat.refr.dictelem[0]['xpos']) - 1
    gdat.refrstyp[0][np.where(fgl3['SpectrumType'] == 'PowerLaw        ')] = 0
    gdat.refrstyp[0][np.where(fgl3['SpectrumType'] == 'LogParabola     ')] = 1
    gdat.refrstyp[0][np.where(fgl3['SpectrumType'] == 'PLExpCutoff     ')] = 2
    gdat.refrstyp[0][np.where(fgl3['SpectrumType'] == 'PLSuperExpCutoff')] = 3
    indx = np.where(gdat.refrstyp[0] == -1)[0]
    if indx.size > 0:
        print('')
        print('')
        print('')
        raise Exception('')
    gdat.refrsind[0] = fgl3['Spectral_Index']
    gdat.refrcurv[0] = fgl3['beta']
    gdat.refrexpc[0] = fgl3['Cutoff'] * 1e-3
    
    gdat.refrcurv[0][np.where(np.logical_not(np.isfinite(gdat.refrcurv[0])))] = -10.
    gdat.refrexpc[0][np.where(np.logical_not(np.isfinite(gdat.refrexpc[0])))] = 0.
    
    gdat.refrsind[0] = np.tile(gdat.refrsind[0], (3, 1)) 
    gdat.refrcurv[0] = np.tile(gdat.refrcurv[0], (3, 1)) 
    gdat.refrexpc[0] = np.tile(gdat.refrexpc[0], (3, 1)) 

    # Manchester+2005
    path = gdat.pathdata + 'inpt/Manchester2005.fits'
    data = astropy.io.fits.getdata(path)
   
    gdat.refrxpos[1] = np.deg2rad(data['glon'])
    gdat.refrxpos[1] = ((gdat.refrxpos[1] - np.pi) % (2. * np.pi)) - np.pi
    gdat.refrypos[1] = np.deg2rad(data['glat'])
    
    gdat.refrper0[1] = data['P0']
    gdat.refrper1[1] = data['P1']
    gdat.refrflux0400[1] = data['S400']
    #gdat.refrdism[1] = data['DM']
    #gdat.refrdlos[1] = data['Dist']

    # error budget
    for name in ['xpos', 'ypos', 'per0', 'per1', 'flux0400', 'tvar', 'styp']:
        refrtile = [[] for q in gdat.indxrefr]
        refrfeat = getattr(gdat.refr, name)
        for q in gdat.indxrefr:
            if len(refrfeat[q]) > 0:
                refrtile[q] = np.tile(refrfeat[q], (3, 1))
        setattr(gdat.refr, name, refrtile)


def show_paragenrscalfull(gdat, gdatmodi, strgstat='this', strgmodl='fitt', indxsampshow=None):
    
    gmod = getattr(gdat, strgmodl)
    gdatobjt = retr_gdatobjt(gdat, gdatmodi, strgmodl)
    if not hasattr(gdatobjt, strgstat):
        setattr(gdatobjt, strgstat, tdpy.gdatstrt())
    gmodstat = getattr(gdatobjt, strgstat)
    
    print('strgmodl: ' + strgmodl)
    print('strgstat: ' + strgstat)
    print('%5s %20s %30s %30s %15s' % ('index', 'namepara', 'paragenrunitfull', 'paragenrscalfull', 'scalpara'))
    for k in gmod.indxpara.genrfull:
        
        if indxsampshow is not None and not k in indxsampshow:
            continue
        
        if gdat.booldiag:
            if gmod.namepara.genr[k] == '0.0':
                print('')
                print('')
                print('')
                raise Exception('')
            if gmod.scalpara.genr[k] == '0.0':
                print('')
                print('')
                print('')
                raise Exception('')
        
        if gmod.numbpopl > 0:
            
            booltemp = False
            for l in gmod.indxpopl:
                indxelem = gmod.indxparagenrelemsing[l]
                if len(indxelem) > 0 and k == indxelem[0]:
                    booltemp = True
            if booltemp:
                print('')
        print('%5d %20s %30g %30g %15s' % (k, gmod.namepara.genr[k], gmodstat.paragenrunitfull[k], gmodstat.paragenrscalfull[k], gmod.scalpara.genr[k]))
    

def prop_stat(gdat, gdatmodi, strgmodl, thisindxelem=None, thisindxpopl=None, brth=False, deth=False):
 
    if gdat.typeverb > 1:
        print('prop_stat()')
    
    #indxproptype
    # within, birth, death, split, merge
    # 0, 1, 2, 3, 4
    gmod = getattr(gdat, strgmodl)
    gdatobjt = retr_gdatobjt(gdat, gdatmodi, strgmodl)
    gmodthis = getattr(gdatobjt, 'this')
    gmodnext = getattr(gdatobjt, 'next')
    boollensmodel = bool(getattr(gmod, 'boollens', False))
    if not boollensmodel:
        boollensmodel = any(str(typeelemtemp) == 'lens' for typeelemtemp in getattr(gmod, 'typeelem', []))
    gmod.boollens = boollensmodel
    probtran = gdat.probtran if hasattr(gdat, 'probtran') and gdat.probtran is not None else 0.
    probspmr = gdat.probspmr if hasattr(gdat, 'probspmr') and gdat.probspmr is not None else 0.
    probspmr = min(max(float(probspmr), 0.), 1.)
    probbrde = 1. - probspmr
    
    if gmod.numbpopl > 0:
        if gdat.booldiag:
            for l in gmod.indxpopl:
                if l >= len(gmodthis.indxelemfull):
                    continue
                if len(gmodthis.indxelemfull[l]) > len(set(gmodthis.indxelemfull[l])):
                    print('')
                    print('')
                    print('')
                    raise Exception('Repeating entry in the element index list!')

        thisindxparagenrfullelem = retr_indxparagenrelemfull(gdat, gmodthis.indxelemfull, strgmodl)
        setattr(gmodthis, 'indxparagenrfullelem', thisindxparagenrfullelem)
        # Keep numbelem parameters consistent with active element lists.
        for l in gmod.indxpopl:
            if l >= len(gmod.indxpara.numbelem) or l >= len(gmodthis.indxelemfull):
                continue
            numbactvelem = len(gmodthis.indxelemfull[l])
            gmodthis.paragenrscalfull[gmod.indxpara.numbelem[l]] = float(numbactvelem)
            if hasattr(gmodthis, 'paragenrunitfull') and gmod.indxpara.numbelem[l] < gmodthis.paragenrunitfull.size:
                gmodthis.paragenrunitfull[gmod.indxpara.numbelem[l]] = float(numbactvelem)
            if hasattr(gmodnext, 'paragenrscalfull') and gmod.indxpara.numbelem[l] < gmodnext.paragenrscalfull.size:
                gmodnext.paragenrscalfull[gmod.indxpara.numbelem[l]] = float(numbactvelem)
            if hasattr(gmodnext, 'paragenrunitfull') and gmod.indxpara.numbelem[l] < gmodnext.paragenrunitfull.size:
                gmodnext.paragenrunitfull[gmod.indxpara.numbelem[l]] = float(numbactvelem)
    else:
        thisindxparagenrfullelem = None
    
    gdatmodi.this.boolpropfilt = True 
    if getattr(gdat, 'boolmakeanimprop', False):
        gdatmodi.this.strgproposalsubtype = 'Gaussian random walk'
    # log density [unit-cube] of an optional data-informed element proposal; zero when elements are drawn from the prior
    gdatmodi.this.lpdfpropelem = 0.
    if getattr(gdat, 'retr_drawpropelem_state', None) is not None or getattr(gdat, 'retr_lpdfpropelem_state', None) is not None:
        _retr_stateproposalcallbacks(gdat)

    # maintain a bounded history of visited unit-parameter vectors for the optional DE-MC within-model proposal
    if getattr(gdat, 'probdemc', 0.) > 0.:
        if not hasattr(gdatmodi, 'dequedemchist'):
            gdatmodi.dequedemchist = deque(maxlen=int(getattr(gdat, 'numbdemchist', 1000)))
        gdatmodi.dequedemchist.append(np.copy(gmodthis.paragenrunitfull))

    # index of the population in which a transdimensional proposal will be attempted
    numbelemtemp = 0
    if gmod.numbpopl > 0:
        if thisindxpopl is None:
            gdatmodi.indxpopltran = np.random.choice(gmod.indxpopl)
        else:
            gdatmodi.indxpopltran = thisindxpopl
        if gdatmodi.indxpopltran < len(gmod.indxpara.numbelem):
            numbelemtemp = gmodthis.paragenrscalfull[gmod.indxpara.numbelem[gdatmodi.indxpopltran]]
    minmnumbelemtran = None
    maxmnumbelemtran = None
    if gmod.numbpopl > 0 and gdatmodi.indxpopltran is not None:
        minmnumbelemtran = gmod.minmpara.numbelem[gdatmodi.indxpopltran]
        maxmnumbelemtran = gmod.maxmpara.numbelem[gdatmodi.indxpopltran]
    
    # forced death or birth does not check for the prior on the dimensionality on purpose!
    if gmod.numbpopl > 0 and numbelemtemp > 0 and not brth and not deth and \
                        np.random.rand() < getattr(gdat, 'probjump', 0.):

        # dimension-preserving jump: redraw one existing element from its own prior
        gdatmodi.this.indxproptype = 5
        gdatmodi.this.indxjumpindxelem = int(np.random.choice(int(numbelemtemp)))

    elif gmod.numbpopl > 0 and (deth or brth or (np.random.rand() < probtran and \
                        not (numbelemtemp == minmnumbelemtran and numbelemtemp == maxmnumbelemtran))):

        if brth or deth or np.random.rand() < probbrde or \
                            numbelemtemp == gmod.maxmpara.numbelem[gdatmodi.indxpopltran] and numbelemtemp == 1 or numbelemtemp == 0:
            
            ## births and deaths
            if deth:
                gdatmodi.this.indxproptype = 2
            elif brth:
                gdatmodi.this.indxproptype = 1
            elif numbelemtemp == maxmnumbelemtran:
                gdatmodi.this.indxproptype = 2
            elif numbelemtemp == minmnumbelemtran or (gmod.boollens and numbelemtemp <= 1):
                gdatmodi.this.indxproptype = 1
            else:
                if np.random.rand() < 0.5:
                    gdatmodi.this.indxproptype = 1
                else:
                    gdatmodi.this.indxproptype = 2

        else:
            ## splits and merges
            if numbelemtemp == minmnumbelemtran or numbelemtemp < 2:
                gdatmodi.this.indxproptype = 3
            elif numbelemtemp == maxmnumbelemtran:
                gdatmodi.this.indxproptype = 4
            else:
                if np.random.rand() < 0.5:
                    gdatmodi.this.indxproptype = 3
                else:
                    gdatmodi.this.indxproptype = 4
    else:
        
        if gdat.booldiag and (gdatmodi.stdp > 1e2).any():
            print('')
            print('')
            print('')
            raise Exception('')

        thisindxparagenrfullelemconc = []
        for l in gmod.indxpopl:
            thisindxparagenrfullelemconc.append(thisindxparagenrfullelem[l]['full'])

        # get the indices of the current parameter vector
        if gmod.numbpopl > 0:
            thisindxsampfull = np.concatenate([gmod.indxpara.genrbasepert] + thisindxparagenrfullelemconc)
        else:
            thisindxsampfull = gmod.indxpara.genrbasepert

        boolforceimag = False
        # In sparse HST lens compatibility runs, random type-0 moves can drift on
        # prior-only parameters and leave image-driving maps unchanged. Force the
        # move to target one active lens/source imaging base parameter so frame
        # residuals evolve with sampler state.
        if strgmodl == 'fitt' and gdat.typeexpr.startswith('HST_WFC3') and gdat.typedata == 'simu' and boollensmodel:
            listnameparaimag = [
                'xpossour', 'ypossour', 'fluxsour', 'sizesour', 'ellpsour', 'anglsour',
                'sherextr', 'sangextr',
                'xposhostisf0', 'yposhostisf0', 'fluxhostisf0', 'sizehostisf0',
                'ellphostisf0', 'anglhostisf0', 'serihostisf0', 'beinhostisf0'
            ]
            listindximag = []
            listindxlensstrg = []

            # Prefer active lens-element parameters when available.
            if gmod.numbpopl > 0:
                for l in gmod.indxpopl:
                    if l >= len(getattr(gmod, 'typeelem', [])) or gmod.typeelem[l] != 'lens':
                        continue
                    if l >= len(thisindxparagenrfullelem):
                        continue
                    dictelemindx = thisindxparagenrfullelem[l]
                    for nameelem in ['xpos', 'ypos', 'defs', 'asca', 'acut']:
                        if nameelem not in dictelemindx:
                            continue
                        indxarr = np.atleast_1d(dictelemindx[nameelem]).astype(int)
                        numbthiselem = indxarr.size
                        if l < len(getattr(gmod.indxpara, 'numbelem', [])):
                            indxnumbelem = int(gmod.indxpara.numbelem[l])
                            if 0 <= indxnumbelem < gmodthis.paragenrscalfull.size:
                                numbthiselem = int(np.rint(gmodthis.paragenrscalfull[indxnumbelem]))
                                numbthiselem = max(0, min(numbthiselem, indxarr.size))
                        indxarr = indxarr[:numbthiselem]
                        for indxparaimag in indxarr:
                            if indxparaimag < 0 or indxparaimag >= gmodthis.paragenrunitfull.size:
                                continue
                            listindximag.append(int(indxparaimag))
                            if nameelem in ['defs', 'asca', 'acut']:
                                listindxlensstrg.append(int(indxparaimag))

            for nameparaimag in listnameparaimag:
                if not hasattr(gmod.indxpara, nameparaimag):
                    continue
                indxparaimag = int(getattr(gmod.indxpara, nameparaimag))
                if indxparaimag < 0 or indxparaimag >= gmodthis.paragenrunitfull.size:
                    continue
                if indxparaimag >= gdat.indxstdppara.size:
                    continue
                if gdat.indxstdppara[indxparaimag] < 0:
                    continue
                listindximag.append(indxparaimag)

            # Fallback: derive imaging indices from base-name arrays when explicit
            # indxpara.<name> bindings are missing.
            if len(listindximag) == 0 and hasattr(gmod.namepara, 'genrbase') and hasattr(gmod.indxpara, 'genrbase'):
                listnamebase = list(np.asarray(gmod.namepara.genrbase).astype(object))
                listindxbase = np.asarray(gmod.indxpara.genrbase).astype(int)
                if len(listnamebase) == len(listindxbase):
                    for namebase, indxbase in zip(listnamebase, listindxbase):
                        namebase = str(namebase)
                        boolisimag = (
                            ('sour' in namebase) or ('hostisf0' in namebase) or
                            (namebase in ['sherextr', 'sangextr'])
                        )
                        if not boolisimag:
                            continue
                        if indxbase < 0 or indxbase >= gmodthis.paragenrunitfull.size:
                            continue
                        if indxbase >= gdat.indxstdppara.size:
                            continue
                        if gdat.indxstdppara[indxbase] < 0:
                            continue
                        listindximag.append(int(indxbase))

            if len(listindximag) > 0:
                thisindxsampfull = np.array([np.random.choice(np.array(listindximag, dtype=int))], dtype=int)
                boolforceimag = True

        if gdat.propwithsing and thisindxsampfull.size > 1:
            probpropblock = getattr(gdat, 'probpropblock', 0.)
            if np.random.rand() < probpropblock:
                proposal_blocks = getattr(gdat, 'proposal_blocks', ())
                valid_blocks = [
                    np.asarray(block, dtype=int)
                    for block in proposal_blocks
                    if np.all(np.isin(block, thisindxsampfull))
                ]
                if valid_blocks:
                    thisindxsampfull = valid_blocks[np.random.randint(len(valid_blocks))]
                    if getattr(gdat, 'boolmakeanimprop', False):
                        gdatmodi.this.strgproposalsubtype = 'Correlated Gaussian block'
            else:
                thisindxsampfull = np.array([np.random.choice(thisindxsampfull)], dtype=int)
        
        thisindxstdp = np.full(thisindxsampfull.size, -1, dtype=int)
        if hasattr(gdat, 'indxstdppara') and gdat.indxstdppara is not None and np.size(gdat.indxstdppara) > 0:
            thisindxstdptemp = np.asarray(gdat.indxstdppara[thisindxsampfull], dtype=int)
            thisindxstdp[:thisindxstdptemp.size] = thisindxstdptemp
        thisstdp = np.empty(thisindxsampfull.size, dtype=float)
        stdpfallback = 5e-2
        stdp = np.asarray(getattr(gdatmodi, 'stdp', []), dtype=float)
        if stdp.size > 0:
            stdpvalid = stdp
            stdpvalid = stdpvalid[np.where(finite_positive_mask(stdpvalid))[0]]
            if stdpvalid.size > 0:
                stdpfallback = float(np.median(stdpvalid))
        for k, indxstdp in enumerate(thisindxstdp):
            if 0 <= indxstdp < stdp.size and np.isfinite(stdp[indxstdp]) and stdp[indxstdp] > 0.:
                thisstdp[k] = float(stdp[indxstdp])
            else:
                thisstdp[k] = stdpfallback
        gdatmodi.this.indxstdpprop = np.unique(thisindxstdp[thisindxstdp >= 0])
        if boolforceimag:
            # Keep image-driving moves active but avoid over-large unit-space
            # jumps that collapse post-burn acceptance in sparse lens runs.
            thisstdp = np.maximum(thisstdp, 1e-3)
        if not np.isfinite(thisstdp).all():
            print('')
            print('')
            print('')
            raise Exception('')
        gdatmodi.this.indxproptype = 0
    
    if gdat.booldiag:
        if gdat.probspmr == 0 and gdatmodi.this.indxproptype in (3, 4):
            print('')
            print('')
            print('')
            raise Exception('')

    if gdat.typeverb > 1:
        print('gdatmodi.this.indxproptype')
        print(gdatmodi.this.indxproptype)

    if gdatmodi.this.indxproptype == 0:
        gmodnext.paragenrunitfull = np.copy(gmodthis.paragenrunitfull)
        if gmod.numbpopl > 0:
            gmodnext.indxelemfull = gmodthis.indxelemfull
    if gdatmodi.this.indxproptype > 0:
        gmodnext.paragenrunitfull = np.copy(gmodthis.paragenrunitfull)
        gmodnext.paragenrscalfull = np.copy(gmodthis.paragenrscalfull)
        if gmod.numbpopl > 0:
            gmodnext.indxelemfull = deepcopy(gmodthis.indxelemfull)
    
    if gdatmodi.this.indxproptype == 0:
        
        ## propose a step
        numbdemchist = len(getattr(gdatmodi, 'dequedemchist', ()))
        probdemc = float(getattr(gdat, 'probdemc', 0.))
        probstud = float(getattr(gdat, 'probstud', 0.))
        booldemc = probdemc > 0. and numbdemchist >= 10
        randproptype = np.random.rand() if booldemc or probstud > 0. else None
        if booldemc and randproptype < probdemc:
            # differential-evolution jump using two random past visited states (ter Braak 2006);
            # this proposal is symmetric, so it leaves the standard Metropolis acceptance ratio unchanged
            factdemcgamma = getattr(gdat, 'factdemcgamma', None)
            if factdemcgamma is None:
                factdemcgamma = 2.38 / np.sqrt(2. * thisindxsampfull.size)
            indxa, indxb = np.random.choice(numbdemchist, size=2, replace=False)
            vecta = gdatmodi.dequedemchist[indxa][thisindxsampfull]
            vectb = gdatmodi.dequedemchist[indxb][thisindxsampfull]
            diffparagenrunitfull = factdemcgamma * (vecta - vectb) + 1e-6 * np.random.normal(size=thisindxsampfull.size)
            if getattr(gdat, 'boolmakeanimprop', False):
                gdatmodi.this.strgproposalsubtype = 'Differential evolution'
        elif probstud > 0. and (
                randproptype < probdemc + probstud if booldemc else randproptype < probstud):
            # Independent Student-t(5) steps remain symmetric after per-coordinate reflection.
            degrstud = 5.
            diffparagenrunitfull = (
                np.random.standard_t(degrstud, size=thisindxsampfull.size)
                * np.sqrt((degrstud - 2.) / degrstud) * thisstdp
            )
            if getattr(gdat, 'boolmakeanimprop', False):
                gdatmodi.this.strgproposalsubtype = 'Student-t(5)'
        elif gdat.typeexpr == 'gener' and hasattr(gdat, 'proposal_correlation'):
            correlation = gdat.proposal_correlation[
                np.ix_(thisindxsampfull, thisindxsampfull)
            ]
            block_factor = getattr(gdat, 'factpropblock', 1.) if thisindxsampfull.size > 1 else 1.
            covariance = correlation * np.outer(thisstdp, thisstdp) * block_factor**2
            diffparagenrunitfull = np.random.multivariate_normal(
                np.zeros(thisindxsampfull.size), covariance
            )
            if getattr(gdat, 'boolmakeanimprop', False) and thisindxsampfull.size > 1:
                gdatmodi.this.strgproposalsubtype = 'Correlated Gaussian block'
        else:
            diffparagenrunitfull = np.random.normal(size=thisindxsampfull.size) * thisstdp
        gmodnext.paragenrunitfull[thisindxsampfull] = gmodthis.paragenrunitfull[thisindxsampfull] + diffparagenrunitfull
        
        if gdat.booldiag:
            if (gmodnext.paragenrunitfull[gmod.numbpopl:] == 1).any():
                raise Exception('')

            if (gmodnext.paragenrunitfull[gmod.numbpopl:] == 0).any():
                raise Exception('')

            if not np.isfinite(gmodnext.paragenrunitfull).all():
                raise Exception('')

        gmodnext.paragenrunitfull[gmod.numbpopl:] = retr_unitrefl(gmodnext.paragenrunitfull[gmod.numbpopl:])
        
        if gdat.booldiag:
            if (gmodnext.paragenrunitfull[gmod.numbpopl:] == 1).any():
                raise Exception('')

            if (gmodnext.paragenrunitfull[gmod.numbpopl:] == 0).any():
                raise Exception('')

        if gdat.booldiag:
            if (gmodnext.paragenrunitfull[gmod.numbpopl:] == 1).any():
                raise Exception('')

            if (gmodnext.paragenrunitfull[gmod.numbpopl:] == 0).any():
                raise Exception('')

            if not np.isfinite(gmodnext.paragenrunitfull).all():
                raise Exception('')

        gmodnext.paragenrscalfull = icdf_paragenrscalfull(gdat, strgmodl, gmodnext.paragenrunitfull, thisindxparagenrfullelem)
        for l in gmod.indxpopl:
            indxnumbelem = gmod.indxpara.numbelem[l]
            numbactvelem = len(gmodnext.indxelemfull[l])
            gmodnext.paragenrscalfull[indxnumbelem] = float(numbactvelem)
            gmodnext.paragenrunitfull[indxnumbelem] = float(numbactvelem)

        if gdat.booldiag:
            if not np.isfinite(gmodnext.paragenrunitfull).all():
                raise Exception('')
        
            paragenrunittemp = gmodnext.paragenrunitfull[gmod.numbpopl:]
            if paragenrunittemp.size > 0:
                if np.amin(paragenrunittemp) < 0.:
                    raise Exception('')
                if np.amax(paragenrunittemp) > 1.:
                    raise Exception('')
        
            if not np.isfinite(gmodnext.paragenrscalfull).all():
                raise Exception('')
        
    if gdatmodi.this.indxproptype > 0:
        gdatmodi.indxsamptran = []
        if gdatmodi.this.indxproptype == 1:
            proposal_context = _retr_proposal_context(
                gmod,
                gmodthis.paragenrunitfull,
                gmodthis.indxelemfull,
                gdatmodi.indxpopltran,
            )
            gdatmodi.this.auxipara = retr_auxiparaelem(
                gdat, gmod.numbparagenrelemsing[gdatmodi.indxpopltran], proposal_context
            )
            log_density_forward = _retr_lpdfpropelem(
                gdat, gdatmodi.this.auxipara, proposal_context
            )
            gdatmodi.this.lpdfpropelem = _retr_logproposal_penalty(
                log_density_forward, 0.
            )
        elif gdatmodi.this.indxproptype != 2:
            gdatmodi.this.auxipara = np.empty(gmod.numbparagenrelemsing[gdatmodi.indxpopltran])

        # Guard against stale full-element indices that no longer map into
        # the current parameter vector layout.
        def retr_indxparagenrelem_safe(indxelem):
            indx = np.array(retr_indxparagenrelem(gmod, gdatmodi.indxpopltran, indxelem), dtype=int)
            if indx.size != gmod.numbparagenrelemsing[gdatmodi.indxpopltran]:
                return None
            if np.any(indx < 0) or np.any(indx >= gmodthis.paragenrscalfull.size):
                return None
            return indx

        listindxelemfullsafe = []
        for indxelem in gmodthis.indxelemfull[gdatmodi.indxpopltran]:
            if retr_indxparagenrelem_safe(indxelem) is not None:
                listindxelemfullsafe.append(indxelem)
        if len(listindxelemfullsafe) != len(gmodthis.indxelemfull[gdatmodi.indxpopltran]):
            gmodthis.indxelemfull[gdatmodi.indxpopltran] = listindxelemfullsafe
            gmodnext.indxelemfull[gdatmodi.indxpopltran] = deepcopy(listindxelemfullsafe)
            gmodthis.paragenrscalfull[gmod.indxpara.numbelem[gdatmodi.indxpopltran]] = float(len(listindxelemfullsafe))
            gmodnext.paragenrscalfull[gmod.indxpara.numbelem[gdatmodi.indxpopltran]] = float(len(listindxelemfullsafe))
    
    if gdatmodi.this.indxproptype == 1 or gdatmodi.this.indxproptype == 3:
       
        # find an empty slot in the allocated element list
        u = retr_indxelemfree(gdatmodi.this.indxelemfull[gdatmodi.indxpopltran], maxmnumbelemtran)
        if u is None:
            gdatmodi.this.boolpropfilt = False
            return
        gdatmodi.indxelemmodi = [u]
        gdatmodi.indxelemfullmodi = [gmodthis.paragenrscalfull[gmod.indxpara.numbelem[gdatmodi.indxpopltran]].astype(int)]
       
        # sample indices to add the new element
        indxparagenrfullelemaddd = retr_indxparagenrelem_safe(gdatmodi.indxelemmodi[0])
        if indxparagenrfullelemaddd is None:
            gdatmodi.this.boolpropfilt = False
            return
        gdatmodi.indxparagenrfullelemaddd = indxparagenrfullelemaddd
        gdatmodi.indxsamptran.append(indxparagenrfullelemaddd)
        gmodnext.indxelemfull[gdatmodi.indxpopltran].append(gdatmodi.indxelemmodi[0])
    if gdatmodi.this.indxproptype == 1:
        
        # sample auxiliary variables
        gmodnext.paragenrunitfull[gdatmodi.indxsamptran[0]] = gdatmodi.this.auxipara
        gmodnext.paragenrscalfull[gdatmodi.indxsamptran[0]] = cdfn_trap(gdat, gdatmodi, strgmodl, gdatmodi.this.auxipara, gdatmodi.indxpopltran)
    
    # death
    if gdatmodi.this.indxproptype == 2:
        
        # occupied element index to be killed
        numbactvelem = int(np.rint(gmodthis.paragenrscalfull[gmod.indxpara.numbelem[gdatmodi.indxpopltran]]))
        if numbactvelem <= 0:
            gdatmodi.this.boolpropfilt = False
            return
        if thisindxelem is None:
            dethindxindxelem = np.random.choice(np.arange(numbactvelem, dtype=int))
        else:
            dethindxindxelem = thisindxelem

        # element index to be killed
        gdatmodi.indxelemmodi = []
        gdatmodi.indxelemfullmodi = []
        if gdat.typeverb > 1:
            print('dethindxindxelem')
            print(dethindxindxelem)

        gdatmodi.indxelemmodi.append(gmodthis.indxelemfull[gdatmodi.indxpopltran][dethindxindxelem])
        gdatmodi.indxelemfullmodi.append(dethindxindxelem)
        # parameter indices to be killed
        indxparagenrfullelemdeth = retr_indxparagenrelem_safe(gdatmodi.indxelemmodi[0])
        if indxparagenrfullelemdeth is None:
            gdatmodi.this.boolpropfilt = False
            return
        gdatmodi.indxsamptran.append(indxparagenrfullelemdeth)
        
        gdatmodi.this.auxipara = gmodthis.paragenrscalfull[indxparagenrfullelemdeth]
        proposal_context = _retr_proposal_context(
            gmod,
            gmodthis.paragenrunitfull,
            gmodthis.indxelemfull,
            gdatmodi.indxpopltran,
            removed_element=gdatmodi.indxelemmodi[0],
        )
        log_density_reverse = _retr_lpdfpropelem(
            gdat, gmodthis.paragenrunitfull[indxparagenrfullelemdeth], proposal_context
        )
        gdatmodi.this.lpdfpropelem = _retr_logproposal_penalty(
            0., log_density_reverse
        )

    # jump: redraw one existing element's parameters from its own prior, keeping numbelem fixed
    if gdatmodi.this.indxproptype == 5:
        numbactvelem = len(gmodthis.indxelemfull[gdatmodi.indxpopltran])
        if numbactvelem <= 0:
            gdatmodi.this.boolpropfilt = False
            return
        jumpindxindxelem = getattr(gdatmodi.this, 'indxjumpindxelem', None)
        if jumpindxindxelem is None or jumpindxindxelem >= numbactvelem:
            jumpindxindxelem = int(np.random.choice(numbactvelem))

        gdatmodi.indxelemmodi = [gmodthis.indxelemfull[gdatmodi.indxpopltran][jumpindxindxelem]]
        gdatmodi.indxelemfullmodi = [jumpindxindxelem]
        # parameter indices to be redrawn
        indxparagenrfullelemjump = retr_indxparagenrelem_safe(gdatmodi.indxelemmodi[0])
        if indxparagenrfullelemjump is None:
            gdatmodi.this.boolpropfilt = False
            return
        gdatmodi.indxsamptran.append(indxparagenrfullelemjump)

        proposal_context = _retr_proposal_context(
            gmod,
            gmodthis.paragenrunitfull,
            gmodthis.indxelemfull,
            gdatmodi.indxpopltran,
            removed_element=gdatmodi.indxelemmodi[0],
        )
        gdatmodi.this.auxipara = retr_auxiparaelem(
            gdat, gmod.numbparagenrelemsing[gdatmodi.indxpopltran], proposal_context
        )
        log_density_forward = _retr_lpdfpropelem(
            gdat, gdatmodi.this.auxipara, proposal_context
        )
        log_density_reverse = _retr_lpdfpropelem(
                gdat,
                gmodthis.paragenrunitfull[indxparagenrfullelemjump],
                proposal_context,
            )
        gdatmodi.this.lpdfpropelem = _retr_logproposal_penalty(
            log_density_forward, log_density_reverse
        )
        gmodnext.paragenrunitfull[indxparagenrfullelemjump] = gdatmodi.this.auxipara

    if gdatmodi.this.indxproptype in (3, 4):
        gdatmodi.comppare = np.empty(gmod.numbparagenrelemsing[gdatmodi.indxpopltran])
        gdatmodi.compfrst = np.empty(gmod.numbparagenrelemsing[gdatmodi.indxpopltran])
        gdatmodi.compseco = np.empty(gmod.numbparagenrelemsing[gdatmodi.indxpopltran])
    
    # split
    if gdatmodi.this.indxproptype == 3:
        
        # find the probability of splitting elements
        gdatmodi.indxelemfullsplt = np.random.choice(np.arange(gmodthis.paragenrscalfull[gmod.indxpara.numbelem[gdatmodi.indxpopltran]], dtype=int))
        gdatmodi.indxelemsplt = gmodthis.indxelemfull[gdatmodi.indxpopltran][gdatmodi.indxelemfullsplt]
        gdatmodi.indxelemfullmodi.insert(0, gdatmodi.indxelemfullsplt)
        gdatmodi.indxelemmodi.insert(0, gdatmodi.indxelemsplt)

        # sample indices for the first element
        gdatmodi.indxparagenrfullelemfrst = retr_indxparagenrelem_safe(gdatmodi.indxelemmodi[0])
        if gdatmodi.indxparagenrfullelemfrst is None:
            gdatmodi.this.boolpropfilt = False
            return
        gdatmodi.indxsamptran.insert(0, gdatmodi.indxparagenrfullelemfrst)
        
        # sample indices for the second element
        gdatmodi.indxsampseco = gdatmodi.indxparagenrfullelemaddd
        
        # take the parent element parameters
        for k, nameparagenrelem in enumerate(gmod.namepara.genrelem[gdatmodi.indxpopltran]):
            gdatmodi.comppare[k] = np.copy(gmodthis.paragenrscalfull[thisindxparagenrfullelem[gdatmodi.indxpopltran][nameparagenrelem][gdatmodi.indxelemfullmodi[0]]])
        
        # draw the auxiliary parameters
        for g, nameparagenrelem in enumerate(gmod.namepara.genrelem[gdatmodi.indxpopltran]):
            if gmod.boolcompposi[gdatmodi.indxpopltran][g]:
                gdatmodi.this.auxipara[g] = np.random.randn() * gdat.radispmr
            elif g == gmod.indxpara.genrelemampl[gdatmodi.indxpopltran]:
                gdatmodi.this.auxipara[g] = np.random.rand()
            else:
                gdatmodi.this.auxipara[g] = icdf_trap(gdat, strgmodl, np.random.rand(), gmodthis.paragenrscalfull, gmod.scalpara.genrelem[gdatmodi.indxpopltran][g], \
                                                                                                     gmod.namepara.genrelem[gdatmodi.indxpopltran][g], gdatmodi.indxpopltran)

        # determine the new parameters so that the amplitude-weighted position is conserved
        indxcompposi = np.where(gmod.boolcompposi[gdatmodi.indxpopltran])[0]
        fracampl = gdatmodi.this.auxipara[gmod.indxpara.genrelemampl[gdatmodi.indxpopltran]]
        gdatmodi.compfrst[indxcompposi] = gdatmodi.comppare[indxcompposi] + (1. - fracampl) * gdatmodi.this.auxipara[indxcompposi]
        gdatmodi.compseco[indxcompposi] = gdatmodi.comppare[indxcompposi] - fracampl * gdatmodi.this.auxipara[indxcompposi]
        gdatmodi.compfrst[gmod.indxpara.genrelemampl[gdatmodi.indxpopltran]] = gdatmodi.this.auxipara[gmod.indxpara.genrelemampl[gdatmodi.indxpopltran]] * \
                                                                                                        gdatmodi.comppare[gmod.indxpara.genrelemampl[gdatmodi.indxpopltran]]
        gdatmodi.compseco[gmod.indxpara.genrelemampl[gdatmodi.indxpopltran]] = (1. - gdatmodi.this.auxipara[gmod.indxpara.genrelemampl[gdatmodi.indxpopltran]]) * \
                                                                                                        gdatmodi.comppare[gmod.indxpara.genrelemampl[gdatmodi.indxpopltran]]
        for g in range(gmod.numbparagenrelemsing[gdatmodi.indxpopltran]):
            if not gmod.boolcompposi[gdatmodi.indxpopltran][g] and g != gmod.indxpara.genrelemampl[gdatmodi.indxpopltran]:
                gdatmodi.compfrst[g] = gdatmodi.comppare[g]
                gdatmodi.compseco[g] = gdatmodi.this.auxipara[g]
       
        # place the new parameters into the sample vector
        gmodnext.paragenrunitfull[gdatmodi.indxsamptran[0]] = cdfn_trap(gdat, gdatmodi, strgmodl, gdatmodi.compfrst, gdatmodi.indxpopltran)
        gmodnext.paragenrscalfull[gdatmodi.indxsamptran[0]] = gdatmodi.compfrst
        gmodnext.paragenrunitfull[gdatmodi.indxsamptran[1]] = cdfn_trap(gdat, gdatmodi, strgmodl, gdatmodi.compseco, gdatmodi.indxpopltran)
        gmodnext.paragenrscalfull[gdatmodi.indxsamptran[1]] = gdatmodi.compseco
        
        # check for prior boundaries of the positional components (spatial positions default to the data half-width)
        for g in np.where(gmod.boolcompposi[gdatmodi.indxpopltran])[0]:
            nameposi = gmod.namepara.genrelem[gdatmodi.indxpopltran][g]
            minmposi = getattr(gmod.minmpara, nameposi, -gdat.maxmgangdata)
            maxmposi = getattr(gmod.maxmpara, nameposi, gdat.maxmgangdata)
            if not (minmposi <= gdatmodi.compfrst[g] <= maxmposi and minmposi <= gdatmodi.compseco[g] <= maxmposi):
                gdatmodi.this.boolpropfilt = False
        if gdatmodi.compfrst[gmod.indxpara.genrelemampl[gdatmodi.indxpopltran]] < getattr(gmod.minmpara, gmod.nameparagenrelemampl[gdatmodi.indxpopltran]) or \
           gdatmodi.compseco[gmod.indxpara.genrelemampl[gdatmodi.indxpopltran]] < getattr(gmod.minmpara, gmod.nameparagenrelemampl[gdatmodi.indxpopltran]):
            gdatmodi.this.boolpropfilt = False
        if gdat.typeverb > 1:
            if not gdatmodi.this.boolpropfilt:
                print('Rejecting the proposal due to a split that falls out of the prior...')
    
    if gdatmodi.this.indxproptype == 4:
        
        # determine the index of the primary element to be merged (in the full element list)
        gdatmodi.indxelemfullmergfrst = np.random.choice(np.arange(len(gmodthis.indxelemfull[gdatmodi.indxpopltran])))

        ## first element index to be merged
        gdatmodi.mergindxelemfrst = gmodthis.indxelemfull[gdatmodi.indxpopltran][gdatmodi.indxelemfullmergfrst]
         
        # find the probability of merging this element with the others (weights are relative to the chosen primary)
        gdatmodi.indxelemfullmodi = [gdatmodi.indxelemfullmergfrst]
        probmerg = retr_probmerg(gdat, gdatmodi, gmodthis.paragenrscalfull, thisindxparagenrfullelem, gdatmodi.indxpopltran, 'seco', typeelem=gmod.typeelem)
        
        indxelemfulltemp = np.arange(len(gmodthis.indxelemfull[gdatmodi.indxpopltran]))
        if gdat.booldiag:
            if indxelemfulltemp.size < 2:
                raise Exception('')
        indxelemfullcand = np.setdiff1d(indxelemfulltemp, np.array([gdatmodi.indxelemfullmergfrst]))
        probcand = np.asarray(probmerg, dtype=float)
        if probcand.size == indxelemfulltemp.size:
            probcand = np.delete(probcand, gdatmodi.indxelemfullmergfrst)
        elif probcand.size != indxelemfullcand.size:
            raise ValueError('Merge proposal weights do not match the candidate elements')
        if not np.isfinite(probcand).all() or (probcand < 0.).any():
            raise FloatingPointError('Merge proposal weights must be finite and nonnegative')
        probcand_sum = np.sum(probcand)
        if not np.isfinite(probcand_sum) or probcand_sum <= 0.:
            raise FloatingPointError('Merge proposal weights have no positive finite total')
        probcand /= probcand_sum
        gdatmodi.indxelemfullmergseco = np.random.choice(indxelemfullcand, p=probcand)
        gdatmodi.indxelemfullmodi = np.sort(np.array([gdatmodi.indxelemfullmergfrst, gdatmodi.indxelemfullmergseco]))
        
        # parameters of the first element to be merged
        for k, nameparagenrelem in enumerate(gmod.namepara.genrelem[gdatmodi.indxpopltran]):
            ## first
            gdatmodi.compfrst[k] = gmodthis.paragenrscalfull[thisindxparagenrfullelem[gdatmodi.indxpopltran][nameparagenrelem][gdatmodi.indxelemfullmodi[0]]]
        
        # determine indices of the modified elements in the sample vector
        ## first element
        # retr_indxparagenrelem_safe is scoped to gdatmodi.indxpopltran, so this already generalizes to multiple populations.
        gdatmodi.indxparagenrfullelemfrst = retr_indxparagenrelem_safe(gdatmodi.mergindxelemfrst)
        if gdatmodi.indxparagenrfullelemfrst is None:
            gdatmodi.this.boolpropfilt = False
            return
        gdatmodi.indxsamptran.append(gdatmodi.indxparagenrfullelemfrst)

        ## second element index to be merged
        gdatmodi.mergindxelemseco = gmodthis.indxelemfull[gdatmodi.indxpopltran][gdatmodi.indxelemfullmergseco]
       
        ## second element
        gdatmodi.indxparagenrfullelemseco = retr_indxparagenrelem_safe(gdatmodi.mergindxelemseco)
        if gdatmodi.indxparagenrfullelemseco is None:
            gdatmodi.this.boolpropfilt = False
            return
        gdatmodi.indxsamptran.append(gdatmodi.indxparagenrfullelemseco)
        
        # parameters of the elements to be merged
        for k, nameparagenrelem in enumerate(gmod.namepara.genrelem[gdatmodi.indxpopltran]):
            ## second
            gdatmodi.compseco[k] = gmodthis.paragenrscalfull[thisindxparagenrfullelem[gdatmodi.indxpopltran][nameparagenrelem][gdatmodi.indxelemfullmodi[1]]]

        # indices of the element to be merged
        gdatmodi.indxelemmodi = [gdatmodi.mergindxelemfrst, gdatmodi.mergindxelemseco]

        # auxiliary parameters
        indxcompposi = np.where(gmod.boolcompposi[gdatmodi.indxpopltran])[0]
        gdatmodi.this.auxipara[indxcompposi] = gdatmodi.compseco[indxcompposi] - gdatmodi.compfrst[indxcompposi]
        gdatmodi.this.auxipara[gmod.indxpara.genrelemampl[gdatmodi.indxpopltran]] = gdatmodi.compfrst[gmod.indxpara.genrelemampl[gdatmodi.indxpopltran]] / \
                                        (gdatmodi.compfrst[gmod.indxpara.genrelemampl[gdatmodi.indxpopltran]] + gdatmodi.compseco[gmod.indxpara.genrelemampl[gdatmodi.indxpopltran]]) 
        for g, nameparagenrelem in enumerate(gmod.namepara.genrelem[gdatmodi.indxpopltran]):
            if not gmod.boolcompposi[gdatmodi.indxpopltran][g] and g != gmod.indxpara.genrelemampl[gdatmodi.indxpopltran]:
                gdatmodi.this.auxipara[g] = gdatmodi.compseco[g]

        # merged element
        gdatmodi.comppare[gmod.indxpara.genrelemampl[gdatmodi.indxpopltran]] = gdatmodi.compfrst[gmod.indxpara.genrelemampl[gdatmodi.indxpopltran]] + \
                                                                                                gdatmodi.compseco[gmod.indxpara.genrelemampl[gdatmodi.indxpopltran]]
        if gdatmodi.comppare[gmod.indxpara.genrelemampl[gdatmodi.indxpopltran]] > getattr(gmod.maxmpara, gmod.nameparagenrelemampl[gdatmodi.indxpopltran]):
            gdatmodi.this.boolpropfilt = False
            if gdat.typeverb > 1:
                print('Proposal rejected due to falling outside the prior.')
            return

        for g, nameparagenrelem in enumerate(gmod.namepara.genrelem[gdatmodi.indxpopltran]):
            if gmod.boolcompposi[gdatmodi.indxpopltran][g]:
                gdatmodi.comppare[g] = gdatmodi.compfrst[g] + (1. - gdatmodi.this.auxipara[gmod.indxpara.genrelemampl[gdatmodi.indxpopltran]]) * \
                                                                                            (gdatmodi.compseco[g] - gdatmodi.compfrst[g])
            elif g == gmod.indxpara.genrelemampl[gdatmodi.indxpopltran]:
                gdatmodi.comppare[g] = gdatmodi.compfrst[g] + gdatmodi.compseco[g]
            else:
                gdatmodi.comppare[g] = gdatmodi.compfrst[g]

        gmodnext.paragenrunitfull[gdatmodi.indxsamptran[0]] = cdfn_trap(gdat, gdatmodi, strgmodl, gdatmodi.comppare, gdatmodi.indxpopltran)
        gmodnext.paragenrscalfull[gdatmodi.indxsamptran[0]] = gdatmodi.comppare

        # calculate the proposed list of pairs
        if gdat.typeverb > 1:
            print('mergindxfrst: ', gdatmodi.mergindxelemfrst)
            print('gdatmodi.indxelemfullmergfrst: ', gdatmodi.indxelemfullmergfrst)
            print('mergindxseco: ', gdatmodi.mergindxelemseco)
            print('gdatmodi.indxelemfullmergseco: ', gdatmodi.indxelemfullmergseco)
            print('indxparagenrfullelemfrst: ', gdatmodi.indxparagenrfullelemfrst)
            print('indxparagenrfullelemseco: ', gdatmodi.indxparagenrfullelemseco)

    if gdat.typeverb > 1 and (gdatmodi.this.indxproptype == 3 or gdatmodi.this.boolpropfilt and gdatmodi.this.indxproptype == 4):
        
        if gmod.typeelem[gdatmodi.indxpopltran].startswith('lghtline'):
            print('elinfrst: ', gdatmodi.compfrst[0])
            print('amplfrst: ', gdatmodi.compfrst[1])
            print('elinseco: ', gdatmodi.compseco[0])
            print('amplseco: ', gdatmodi.compseco[1])
            print('elinpare: ', gdatmodi.comppare[0])
            print('fluxpare: ', gdatmodi.comppare[1])
            print('auxipara[0][0]: ', gdatmodi.this.auxipara[0])
            print('auxipara[0][1]: ', gdatmodi.this.auxipara[1])
        else:
            print('xposfrst: ', gdat.anglfact * gdatmodi.compfrst[0])
            print('yposfrst: ', gdat.anglfact * gdatmodi.compfrst[1])
            print('amplfrst: ', gdatmodi.compfrst[2])
            print('xposseco: ', gdat.anglfact * gdatmodi.compseco[0])
            print('yposseco: ', gdat.anglfact * gdatmodi.compseco[1])
            print('amplseco: ', gdatmodi.compseco[2])
            print('xpospare: ', gdat.anglfact * gdatmodi.comppare[0])
            print('ypospare: ', gdat.anglfact * gdatmodi.comppare[1])
            print('fluxpare: ', gdatmodi.comppare[2])
            print('auxipara[0][0]: ', gdat.anglfact * gdatmodi.this.auxipara[0])
            print('auxipara[0][1]: ', gdat.anglfact * gdatmodi.this.auxipara[1])
            print('auxipara[0][2]: ', gdatmodi.this.auxipara[2])
                
    if gmod.numbpopl > 0 and gdatmodi.this.indxproptype > 0 and gdatmodi.this.boolpropfilt:
        # change the number of elements
        if gdatmodi.this.indxproptype == 1 or gdatmodi.this.indxproptype == 3:
            gmodnext.paragenrscalfull[gmod.indxpara.numbelem[gdatmodi.indxpopltran]] = gmodthis.paragenrscalfull[gmod.indxpara.numbelem[gdatmodi.indxpopltran]] + 1
        if gdatmodi.this.indxproptype == 2 or gdatmodi.this.indxproptype == 4:
            gmodnext.paragenrscalfull[gmod.indxpara.numbelem[gdatmodi.indxpopltran]] = gmodthis.paragenrscalfull[gmod.indxpara.numbelem[gdatmodi.indxpopltran]] - 1
        gmodnext.paragenrunitfull[gmod.indxpara.numbelem[gdatmodi.indxpopltran]] = gmodnext.paragenrscalfull[gmod.indxpara.numbelem[gdatmodi.indxpopltran]]
        
        # remove the element from the occupied element list
        if (gdatmodi.this.indxproptype == 2 or gdatmodi.this.indxproptype == 4):
            for a, indxelem in enumerate(gdatmodi.indxelemmodi):
                if a == 0 and gdatmodi.this.indxproptype == 2 or a == 1 and gdatmodi.this.indxproptype == 4:
                    gmodnext.indxelemfull[gdatmodi.indxpopltran].remove(indxelem)
    
    if gdatmodi.this.indxproptype == 0:
        gdatmodi.indxsampmodi = thisindxsampfull
    else:
        if gdatmodi.this.indxproptype == 1:
            gdatmodi.indxsampmodi = np.concatenate((np.array([gmod.indxpara.numbelem[gdatmodi.indxpopltran]]), gdatmodi.indxsamptran[0]))
        if gdatmodi.this.indxproptype == 2:
            gdatmodi.indxsampmodi = [gmod.indxpara.numbelem[gdatmodi.indxpopltran]]
        if gdatmodi.this.indxproptype == 3:
            gdatmodi.indxsampmodi = np.concatenate((np.array([gmod.indxpara.numbelem[gdatmodi.indxpopltran]]), \
                                                                            gdatmodi.indxsamptran[0], gdatmodi.indxsamptran[1]))
        if gdatmodi.this.indxproptype == 4:
            gdatmodi.indxsampmodi = np.concatenate((np.array([gmod.indxpara.numbelem[gdatmodi.indxpopltran]]), gdatmodi.indxsamptran[0]))
        if gdatmodi.this.indxproptype == 5:
            gdatmodi.indxsampmodi = gdatmodi.indxsamptran[0]
    
    if gmod.numbpopl > 0:
        if gdatmodi.this.indxproptype == 0:
            indxparagenrfullelem = thisindxparagenrfullelem
        else:
            indxparagenrfullelem = retr_indxparagenrelemfull(gdat, gmodnext.indxelemfull, strgmodl)
    if gdat.typeverb > 1:
        print('gdatmodi.indxsampmodi')
        print(gdatmodi.indxsampmodi)
        if gmod.numbpopl > 0:
            print('gmodthis.indxelemfull')
            print(gmodthis.indxelemfull)
            print('gmodthis.paragenrscalfull[gmod.indxpara.numbelem[gdatmodi.indxpopltran]].astype(int)')
            print(gmodthis.paragenrscalfull[gmod.indxpara.numbelem[gdatmodi.indxpopltran]].astype(int))
            if gdatmodi.this.indxproptype > 0:
                print('gdatmodi.indxelemmodi')
                print(gdatmodi.indxelemmodi)
                print('gdatmodi.indxelemfullmodi')
                print(gdatmodi.indxelemfullmodi)
                print('gdatmodi.this.boolpropfilt')
                print(gdatmodi.this.boolpropfilt)
            print('indxparagenrfullelem')
            print(indxparagenrfullelem)
    
    if gdatmodi.this.indxproptype == 1 or gdatmodi.this.indxproptype == 5:
        for g, nameparagenrelem in enumerate(gmod.namepara.genrelem[gdatmodi.indxpopltran]):
            gmodnext.paragenrscalfull[gdatmodi.indxsamptran[0][g]] = icdf_trap(gdat, strgmodl, gdatmodi.this.auxipara[g], gmodthis.paragenrscalfull, \
                                                                            gmod.scalpara.genrelem[gdatmodi.indxpopltran][g], \
                                                                            gmod.namepara.genrelem[gdatmodi.indxpopltran][g], gdatmodi.indxpopltran)

    if gdat.booldiag:
        if gmod.numbpopl > 0:
            for l in gmod.indxpopl:
                if l >= len(gmod.indxpara.numbelem):
                    continue
                if gmodthis.paragenrunitfull[gmod.indxpara.numbelem[l]] != round(gmodthis.paragenrunitfull[gmod.indxpara.numbelem[l]]):
                    print('l')
                    print(l)
                    print('gmod.indxpara.numbelem')
                    print(gmod.indxpara.numbelem)
                    print('gmodthis.paragenrunitfull')
                    print(gmodthis.paragenrunitfull)
                    raise Exception('')
                if gmodthis.paragenrscalfull[gmod.indxpara.numbelem[l]] != round(gmodthis.paragenrscalfull[gmod.indxpara.numbelem[l]]):
                    raise Exception('')
                if gmodnext.paragenrunitfull[gmod.indxpara.numbelem[l]] != round(gmodnext.paragenrunitfull[gmod.indxpara.numbelem[l]]):
                    raise Exception('')
                if gmodnext.paragenrscalfull[gmod.indxpara.numbelem[l]] != round(gmodnext.paragenrscalfull[gmod.indxpara.numbelem[l]]):
                    raise Exception('')

        if strgmodl == 'fitt':
            diffparagenrscalfull = abs(gmodnext.paragenrscalfull - gmodthis.paragenrscalfull)
            #size = np.where(((gmodthis.paragenrscalfull == 0.) & (diffparagenrscalfull > 0.)) | ((gmodthis.paragenrscalfull != 0.) & (diffparagenrscalfull / gmodthis.paragenrscalfull > 0)))[0].size
            size = np.where(diffparagenrscalfull != 0.)[0].size
            if gdatmodi.this.indxproptype == 1:
                if size - 1 != gmod.numbparagenrelemsing[gdatmodi.indxpopltran]:
                    if gdat.typeverb > 1:
                        print('Warning: diagnostic mismatch in split proposal dimensionality (compatibility mode).')
    

def calc_probprop(gdat, gdatmodi):
    
    gmod = gdat.fitt

    # In sparse compatibility states, a proposed next sample may fail to
    # materialize all posterior terms. Reject safely instead of crashing.
    boolmiss = False
    for name in ['lpritotl', 'lliktotl', 'lpostotl']:
        if not hasattr(gdatmodi.next, name):
            boolmiss = True
            if hasattr(gdatmodi.this, name):
                setattr(gdatmodi.next, name, deepcopy(getattr(gdatmodi.this, name)))
    if boolmiss:
        gdatmodi.this.lpau = 0.
        gdatmodi.this.ltrp = 0.
        gdatmodi.this.ljcb = 0.
        gdatmodi.next.lpostotl = gdatmodi.this.lpostotl - 1e12
        return

    # calculate the factor to multiply the acceptance rate, i.e., 
    ## probability of the auxiliary parameters,
    if gdatmodi.this.indxproptype == 0:
        gdatmodi.this.lpau = 0.
    elif gdatmodi.this.indxproptype == 1 or gdatmodi.this.indxproptype == 2:
        gdatmodi.this.lpau = gdatmodi.next.lpritotl - gdatmodi.this.lpritotl
        lpautemp = 0.5 * gdat.factpriodoff * gmod.numbparagenrelemsing[gdatmodi.indxpopltran]
        if gdatmodi.this.indxproptype == 1:
            gdatmodi.this.lpau += lpautemp
        if gdatmodi.this.indxproptype == 2:
            gdatmodi.this.lpau -= lpautemp
    elif gdatmodi.this.indxproptype == 3 or gdatmodi.this.indxproptype == 4:
        if not hasattr(gmod, 'boolcompposi'):
            gdatmodi.this.lpau = 0.
            gdatmodi.this.ltrp = 0.
            gdatmodi.this.ljcb = 0.
            gdatmodi.next.lpostotl = gdatmodi.this.lpostotl - 1e12
            return
        gdatmodi.this.lpau = 0.
        dictelemtemp = [dict()]
        for g, nameparagenrelem in enumerate(gmod.namepara.genrelem[gdatmodi.indxpopltran]):
            if gmod.boolcompposi[gdatmodi.indxpopltran][g]:
                gdatmodi.this.lpau += -0.5 * np.log(2. * np.pi * gdat.radispmr**2) - 0.5 * (gdatmodi.this.auxipara[g] / gdat.radispmr)**2
            elif g != gmod.indxpara.genrelemampl[gdatmodi.indxpopltran]:
                dictelemtemp[0][nameparagenrelem] = gdatmodi.this.auxipara[g]
                gdatmodi.this.lpau += retr_lprielem(gdat, 'fitt', gdatmodi.indxpopltran, g, \
                                            gmod.namepara.genrelem[gdatmodi.indxpopltran][g], gmod.scalpara.genrelem[gdatmodi.indxpopltran][g], \
                                            gdatmodi.this.paragenrscalfull, dictelemtemp, [1])
        if gdatmodi.this.indxproptype == 4:
            gdatmodi.this.lpau *= -1.
    elif gdatmodi.this.indxproptype == 5:
        # the redrawn element's own prior term cancels its independence-proposal density exactly
        gdatmodi.this.lpau = gdatmodi.next.lpritotl - gdatmodi.this.lpritotl

    # Hastings correction when births, deaths, and jumps draw elements from a data-informed density instead of the prior
    if gdatmodi.this.indxproptype in (1, 2, 5):
        gdatmodi.this.lpau += getattr(gdatmodi.this, 'lpdfpropelem', 0.)

    if gdatmodi.this.indxproptype in (3, 4) and gdatmodi.this.boolpropfilt:
        # gdatmodi.this.numbelem is not refreshed for every model type, so read the size from the state vector
        numbelemthis = int(np.rint(gdatmodi.this.paragenrscalfull[gmod.indxpara.numbelem[gdatmodi.indxpopltran]]))
        ## the ratio of the probability of the reverse and forward proposals, and
        if gdatmodi.this.indxproptype == 3:
            gdatmodi.this.probmergtotl = retr_probmerg(gdat, gdatmodi, gdatmodi.next.paragenrscalfull, gdatmodi.next.indxparagenrelemfull, gdatmodi.indxpopltran, 'pair', \
                                                                               typeelem=gmod.typeelem)
            gdatmodi.this.ltrp = np.log(numbelemthis + 1) + np.log(gdatmodi.this.probmergtotl)

        else:
            gdatmodi.this.probmergtotl = retr_probmerg(gdat, gdatmodi, gdatmodi.this.paragenrscalfull, gdatmodi.this.indxparagenrelemfull, gdatmodi.indxpopltran, 'pair', \
                                                                               typeelem=gmod.typeelem)
            
            gdatmodi.this.ltrp = -np.log(numbelemthis) - np.log(gdatmodi.this.probmergtotl)
        
        ## Jacobian of the amplitude-fraction split, i.e., the parent amplitude
        gdatmodi.this.ljcb = np.log(gdatmodi.comppare[gmod.indxpara.genrelemampl[gdatmodi.indxpopltran]])
        if gdatmodi.this.indxproptype == 4:
            gdatmodi.this.ljcb *= -1.
        
    else:
        gdatmodi.this.ljcb = 0.
        gdatmodi.this.ltrp = 0.
    
    # ratio of the probabilities of selecting the reverse and forward dimension-changing moves
    if gdatmodi.this.indxproptype in (1, 2):
        l = gdatmodi.indxpopltran
        numbelem = int(np.rint(gdatmodi.this.paragenrscalfull[gmod.indxpara.numbelem[l]]))
        limt = (gmod.minmpara.numbelem[l], gmod.maxmpara.numbelem[l])
        if gdatmodi.this.indxproptype == 1:
            gdatmodi.this.ltrp = np.log(retr_probpropbrde(gdat, gmod, numbelem + 1, *limt)[1]) - \
                                 np.log(retr_probpropbrde(gdat, gmod, numbelem, *limt)[0])
        else:
            gdatmodi.this.ltrp = np.log(retr_probpropbrde(gdat, gmod, numbelem - 1, *limt)[0]) - \
                                 np.log(retr_probpropbrde(gdat, gmod, numbelem, *limt)[1])
    
    for l in gmod.indxpopl:
        if gdatmodi.this.indxproptype > 0:
            setattr(gdatmodi, 'auxiparapop%d' % l, gdatmodi.this.auxipara)


def _retr_stateproposalcallbacks(gdat):
    draw = getattr(gdat, 'retr_drawpropelem_state', None)
    log_density = getattr(gdat, 'retr_lpdfpropelem_state', None)
    if (draw is None) != (log_density is None):
        raise ValueError('State-conditioned element proposals require paired draw and log-density callbacks.')
    if draw is not None and (
        getattr(gdat, 'retr_drawpropelem', None) is not None
        or getattr(gdat, 'retr_lpdfpropelem', None) is not None
    ):
        raise ValueError('Configure either state-conditioned or legacy element proposal callbacks, not both.')
    return draw, log_density


def _retr_proposal_context(gmod, unit_parameters, element_indices, population_index, removed_element=None):
    from .proposal_context import ProposalContext

    populations = []
    for current_population in range(gmod.numbpopl):
        slots = list(element_indices[current_population]) if current_population < len(element_indices) else []
        if current_population == population_index and removed_element is not None:
            slots.remove(removed_element)
        dimensions = int(gmod.numbparagenrelemsing[current_population])
        rows = []
        for slot in slots:
            indices = np.asarray(retr_indxparagenrelem(gmod, current_population, slot), dtype=int)
            if indices.size != dimensions or np.any(indices < 0) or np.any(indices >= unit_parameters.size):
                raise ValueError('Active element parameter indices are inconsistent with the proposal state.')
            rows.append(np.asarray(unit_parameters[indices], dtype=float))
        if rows:
            populations.append(np.stack(rows))
        else:
            populations.append(np.empty((0, dimensions), dtype=float))
    return ProposalContext(population_index, tuple(populations))


def _retr_lpdfpropelem(gdat, unit_element, proposal_context):
    _, state_log_density = _retr_stateproposalcallbacks(gdat)
    if state_log_density is not None:
        if proposal_context is None:
            raise ValueError('State-conditioned element proposals require a ProposalContext.')
        return float(state_log_density(gdat, unit_element, proposal_context))
    log_density = getattr(gdat, 'retr_lpdfpropelem', None)
    if log_density is None:
        return 0.
    return float(log_density(gdat, unit_element))


def _retr_logproposal_penalty(log_density_forward, log_density_reverse):
    """Return log q(forward) - log q(reverse), which calc_probprop subtracts."""
    return float(log_density_forward - log_density_reverse)


def retr_auxiparaelem(gdat, numbparagenrelemsing, proposal_context=None):
    '''Draw the unit-cube parameters of a new element from the prior or from an optional data-informed density.'''

    state_draw, _ = _retr_stateproposalcallbacks(gdat)
    if state_draw is not None:
        if proposal_context is None:
            raise ValueError('State-conditioned element proposals require a ProposalContext.')
        return np.asarray(state_draw(gdat, proposal_context), dtype=float)
    retr_drawpropelem = getattr(gdat, 'retr_drawpropelem', None)
    if retr_drawpropelem is None:
        return np.random.rand(numbparagenrelemsing)
    return np.asarray(retr_drawpropelem(gdat), dtype=float)


def retr_probpropbrde(gdat, gmod, numbelem, minmnumbelem, maxmnumbelem):
    '''Probabilities that prop_stat proposes a birth and a death from a state with numbelem elements.'''

    if minmnumbelem == maxmnumbelem:
        return 0., 0.
    probtran = gdat.probtran if getattr(gdat, 'probtran', None) is not None else 0.
    probspmr = min(max(float(gdat.probspmr if getattr(gdat, 'probspmr', None) is not None else 0.), 0.), 1.)
    probnotjump = 1. - getattr(gdat, 'probjump', 0.) if numbelem > 0 else 1.
    probbrde = 1. if numbelem == 0 or (numbelem == maxmnumbelem and numbelem == 1) else 1. - probspmr
    if numbelem == maxmnumbelem:
        fracbrth = 0.
    elif numbelem == minmnumbelem or (gmod.boollens and numbelem <= 1):
        fracbrth = 1.
    else:
        fracbrth = 0.5
    probbrde = probnotjump * probtran * probbrde
    return probbrde * fracbrth, probbrde * (1. - fracbrth)


def retr_unitrefl(valu):
    '''Reflect values into the closed unit interval.'''

    valumod = np.mod(valu, 2.)
    return np.where(valumod <= 1., valumod, 2. - valumod)


def retr_indxelemfree(indxelemfull, maxmnumbelem):
    '''Return the first unoccupied element slot within the allocated capacity.'''

    setindxelemfull = set(indxelemfull)
    return next((indxelem for indxelem in range(int(maxmnumbelem)) if indxelem not in setindxelemfull), None)


def retr_indxparagenrelemfull(gdat, indxelemfull, strgmodl):
    '''
    Compute the generative parameter indices of the occupied (full) elements
    '''
    
    gmod = getattr(gdat, strgmodl)

    def _safe_elem_dict(nameparalist):
        elem = dict()
        for name in nameparalist:
            elem[name] = np.array([], dtype=int)
        elem['full'] = np.array([], dtype=int)
        return elem
    
    ## element parameters
    if gmod.numbpopl > 0:
        indxparagenrfullelem = [[] for l in gmod.indxpopl]
        numbparagenrelemcuml = np.array(getattr(gmod, 'numbparagenrelemcuml', np.zeros(gmod.numbpopl, dtype=int)), dtype=int)
        numbparagenrelemsing = np.array(getattr(gmod, 'numbparagenrelemsing', np.zeros(gmod.numbpopl, dtype=int)), dtype=int)
        if numbparagenrelemcuml.size < gmod.numbpopl:
            numbparagenrelemcuml = np.pad(numbparagenrelemcuml, (0, gmod.numbpopl - numbparagenrelemcuml.size), mode='constant')
        if numbparagenrelemsing.size < gmod.numbpopl:
            numbparagenrelemsing = np.pad(numbparagenrelemsing, (0, gmod.numbpopl - numbparagenrelemsing.size), mode='constant')
        if not hasattr(gmod, 'indxparagenrelemsing') or len(getattr(gmod, 'indxparagenrelemsing', [])) < gmod.numbpopl:
            gmod.indxparagenrelemsing = [np.array([], dtype=int) for _ in range(gmod.numbpopl)]
        if not hasattr(gmod, 'namepara') or not hasattr(gmod.namepara, 'genrelem') or len(getattr(gmod.namepara, 'genrelem', [])) < gmod.numbpopl:
            if not hasattr(gmod, 'namepara'):
                gmod.namepara = tdpy.gdatstrt()
            gmod.namepara.genrelem = [[] for _ in range(gmod.numbpopl)]

        for l in gmod.indxpopl:
            nameparagenrelem = gmod.namepara.genrelem[l]
            if l >= len(indxelemfull):
                indxparagenrfullelem[l] = _safe_elem_dict(nameparagenrelem)
                continue

            numbparasing = int(numbparagenrelemsing[l])
            if numbparasing <= 0:
                indxparagenrfullelem[l] = _safe_elem_dict(nameparagenrelem)
                continue

            indxelemarr = np.array(indxelemfull[l], dtype=int)
            indxparagenrfulltemp = gmod.numbparagenrbase + numbparagenrelemcuml[l] + indxelemarr * numbparasing

            # Guard against inconsistent sparse-state bookkeeping that can
            # produce out-of-range element parameter indices.
            if hasattr(gmod, 'numbparagenr'):
                maxmparagenr = int(gmod.numbparagenr)
                boolvalid = (indxparagenrfulltemp >= 0) & (indxparagenrfulltemp + max(numbparasing - 1, 0) < maxmparagenr)
                indxelemarr = indxelemarr[boolvalid]
                indxparagenrfulltemp = indxparagenrfulltemp[boolvalid]
            if indxparagenrfulltemp.size == 0:
                indxparagenrfullelem[l] = _safe_elem_dict(nameparagenrelem)
                continue
            
            cntr = tdpy.cntr()
            
            indxparagenrfullelem[l] = dict()
            for name in nameparagenrelem:
                indxname = indxparagenrfulltemp + cntr.incr()
                if hasattr(gmod, 'numbparagenr'):
                    indxname = indxname[np.where((indxname >= 0) & (indxname < int(gmod.numbparagenr)))[0]]
                indxparagenrfullelem[l][name] = indxname
            indxfull = np.repeat(indxparagenrfulltemp, numbparasing) + np.tile(gmod.indxparagenrelemsing[l], len(indxelemarr))
            if hasattr(gmod, 'numbparagenr'):
                indxfull = indxfull[np.where((indxfull >= 0) & (indxfull < int(gmod.numbparagenr)))[0]]
            indxparagenrfullelem[l]['full'] = indxfull
        
        if gdat.booldiag:
            
            for l in gmod.indxpopl:
                if len(indxparagenrfullelem[l]['full']) > 0:

                    boolindxrangbadd = np.amax(indxparagenrfullelem[l]['full']) > gmod.numbparagenrelempopl[l] + gmod.numbparagenrbase
                    boolnumbelemattr = hasattr(gmod, 'this') and hasattr(gmod.this, 'numbelempop0') and \
                                       hasattr(gmod.minmpara, 'numbelempop0') and hasattr(gmod.maxmpara, 'numbelempop0')
                    boolnumbelemrangbadd = False
                    if boolnumbelemattr:
                        boolnumbelemrangbadd = gmod.this.numbelempop0 < gmod.minmpara.numbelempop0 or \
                                              gmod.this.numbelempop0 > gmod.maxmpara.numbelempop0

                    if boolindxrangbadd or boolnumbelemrangbadd:
                        print('')
                        print('')
                        print('')
                        print('l')
                        print(l)
                        print('strgmodl')
                        print(strgmodl)
                        print('indxparagenrfullelem[l][full]')
                        summgene(indxparagenrfullelem[l]['full'])
                        print('gmod.numbparagenrelempopl[l]')
                        print(gmod.numbparagenrelempopl[l])
                        print('gmod.numbparagenrbase')
                        print(gmod.numbparagenrbase)
                        print('gmod.numbparagenrelemcuml[l]')
                        print(gmod.numbparagenrelemcuml[l])
                        print('np.array(indxelemfull[l], dtype=int)')
                        print(np.array(indxelemfull[l], dtype=int))
                        print('gmod.numbparagenrelemsing[l]')
                        print(gmod.numbparagenrelemsing[l])
                        print('indxelemfull')
                        print(indxelemfull)
                        if boolnumbelemattr:
                            print('gmod.this.numbelempop0')
                            print(gmod.this.numbelempop0)
                            print('gmod.minmpara.numbelempop0')
                            print(gmod.minmpara.numbelempop0)
                            print('gmod.maxmpara.numbelempop0')
                            print(gmod.maxmpara.numbelempop0)
                        if boolindxrangbadd:
                            raise Exception('np.amax(indxparagenrfullelem[l][full]) > gmod.numbparagenrelempopl[l] + gmod.numbparagenrbase')
                        elif boolnumbelemattr and gmod.this.numbelempop0 < gmod.minmpara.numbelempop0:
                            raise Exception('gmod.this.numbelempop0 < gmod.minmpara.numbelempop0')
                        else:
                            raise Exception('gmod.this.numbelempop0 > gmod.maxmpara.numbelempop0')
        
    else:
        indxparagenrfullelem = None
    
    return indxparagenrfullelem
    

def retr_probmerg(gdat, gdatmodi, paragenrscalfull, indxparagenrfullelem, indxpopltran, strgtype, typeelem=None):
    
    # calculate the weights
    if strgtype == 'seco':
        numb = 1
    if strgtype == 'pair':
        numb = 2
    if not hasattr(gdatmodi, 'indxelemfullmodi') or gdatmodi.indxelemfullmodi is None or len(gdatmodi.indxelemfullmodi) < numb:
        if strgtype == 'seco':
            return np.array([1.])
        return 1.
    listweigmerg = []
    listlogwpair = []
    for a in range(numb):
        indxelemfullreff = gdatmodi.indxelemfullmodi[a]
        if typeelem[indxpopltran].startswith('lghtline'):
            elintotl = paragenrscalfull[indxparagenrfullelem[indxpopltran]['elin']]
            distsqrd = ((elintotl - elintotl[indxelemfullreff]) / gdat.radispmr)**2
        else:
            xpostotl = paragenrscalfull[indxparagenrfullelem[indxpopltran]['xpos']]
            ypostotl = paragenrscalfull[indxparagenrfullelem[indxpopltran]['ypos']]
            distsqrd = ((xpostotl - xpostotl[indxelemfullreff])**2 + (ypostotl - ypostotl[indxelemfullreff])**2) / gdat.radispmr**2
        # normalize in log space so that distant pairs keep a finite, nonzero merge probability
        logweig = np.delete(-0.5 * distsqrd, indxelemfullreff)
        logweig = normalize_log_weights(logweig)
        listweigmerg.append(np.exp(logweig))
        if strgtype == 'pair':
            indxothr = gdatmodi.indxelemfullmodi[1 - a]
            listlogwpair.append(logweig[indxothr - (indxothr > indxelemfullreff)])

    # determine the probability of merging the second element given the first element
    if strgtype == 'seco':
        probmerg = listweigmerg[0]
    
    # determine the probability of merging the pair
    if strgtype == 'pair':
        probmerg = np.exp(listlogwpair[0]) + np.exp(listlogwpair[1])
        
    if gdat.booldiag:
        if not np.isfinite(probmerg).all():
            raise Exception('Merge probability is infinite.')

    return probmerg

    
def retr_indxparagenrelem(gmod, l, u):

    indxparagenrelem = gmod.numbparagenrbase + gmod.numbparagenrelemcuml[l] + u * gmod.numbparagenrelemsing[l] + gmod.indxparagenrelemsing[l]

    return indxparagenrelem


def gang_detr():

    gang, aang, xpos, ypos = sympy.symbols('gang aang xpos ypos')

    AB = sympy.matrices.Matrix([[a1*b1,a1*b2,a1*b3],[a2*b1,a2*b2,a2*b3],[a3*b1,a3*b2,a3*b3]])


def retr_unit(xpos, ypos):

    xdat = np.cos(ypos) * np.cos(xpos)
    ydat = -np.cos(ypos) * np.sin(xpos)
    zaxi = np.sin(ypos)

    return xdat, ydat, zaxi


def retr_psec(gdat, conv):

    psec = _retr_chalcedon().retr_psecconv(conv.reshape((gdat.numbsidecart, gdat.numbsidecart))).flatten()

    return psec
   

def retr_psecodim(gdat, psec):
    
    psec = psec.reshape((gdat.numbsidecarthalf, gdat.numbsidecarthalf))
    psecodim = np.zeros(gdat.numbsidecarthalf)
    for k in gdat.indxmpolodim:
        indxmpol = np.where((gdat.bctrpara.mpol > gdat.blimpara.mpolodim[k]) & (gdat.bctrpara.mpol < gdat.blimpara.mpolodim[k+1]))
        psecodim[k] = np.mean(psec[indxmpol])
    
    return psecodim


def retr_eerrnorm(minmvarb, maxmvarb, meanvarb, stdvvarb):
   
    cdfnminm = 0.5 * (sp.special.erf((minmvarb - meanvarb) / stdvvarb / np.sqrt(2.)) + 1.)
    cdfnmaxm = 0.5 * (sp.special.erf((maxmvarb - meanvarb) / stdvvarb / np.sqrt(2.)) + 1.)
    cdfndiff = cdfnmaxm - cdfnminm
    
    return cdfnminm, cdfndiff
    

def _validate_condcatl_configuration(coordinate_names, distance_maximum):
    if isinstance(coordinate_names, str):
        raise ValueError('coordinate_names must contain one or two distinct feature names')
    try:
        coordinate_names = tuple(coordinate_names)
    except TypeError as excp:
        raise ValueError('coordinate_names must contain one or two distinct feature names') from excp
    if (len(coordinate_names) not in (1, 2)
            or any(not isinstance(name, str) or not name for name in coordinate_names)
            or len(set(coordinate_names)) != len(coordinate_names)):
        raise ValueError('coordinate_names must contain one or two distinct feature names')
    if distance_maximum is None and coordinate_names != ('xpos', 'ypos'):
        raise ValueError('Nonspatial coordinates require an explicit distance tolerance')
    if distance_maximum is not None and (not isinstance(distance_maximum, (int, float, np.integer, np.floating))
            or isinstance(distance_maximum, (bool, np.bool_))
            or not np.isfinite(distance_maximum) or distance_maximum <= 0):
        raise ValueError('distance_maximum must be finite and positive')
    return coordinate_names


def retr_condcatl(gdat, *, coordinate_names=('xpos', 'ypos'), distance_maximum=None):
    """Condense posterior catalogs using one or two caller-selected coordinates.

    Nonspatial coordinates require an explicit distance tolerance in their input
    units. The default spatial pair retains the existing angular tolerance.
    """
    coordinate_names = _validate_condcatl_configuration(coordinate_names, distance_maximum)
    if distance_maximum is None:
        distance_maximum = gdat.anglassc
        _validate_condcatl_configuration(coordinate_names, distance_maximum)
    gmod = gdat.fitt

    # setup
    ## number of stacked samples
    numbstks = 0
    indxtupl = []
    indxstks = []
    indxstksparagenrscalfull = []
    for n in gdat.indxsamptotl:
        indxstks.append([])
        indxstkssamptemp = []
        for l in gmod.indxpopl:
            indxstks[n].append([])
            for k in range(len(gdat.listpostindxelemfull[n][l])):
                indxstks[n][l].append(numbstks)
                indxstkssamptemp.append(numbstks)
                indxtupl.append([n, l, k])
                numbstks += 1
        indxstksparagenrscalfull.append(np.array(indxstkssamptemp, dtype=int))
    
    if gdat.typeverb > 1:
        print('indxstks')
        print(indxstks)
        print('indxtupl')
        print(indxtupl)
        print('indxstkssamp')
        print(indxstksparagenrscalfull)
        print('numbstks')
        print(numbstks)

    coordinates = np.zeros((numbstks, 2))
    for stacked_index, (draw_index, population_index, element_index) in enumerate(indxtupl):
        catalog = gdat.listpostdictelem[draw_index][population_index]
        for coordinate_index, name in enumerate(coordinate_names):
            coordinate = catalog[name][element_index]
            if has_masked_or_complex_values(coordinate):
                raise ValueError('Condensation coordinate must be an unmasked finite real scalar')
            coordinate = np.asarray(coordinate)
            if coordinate.ndim != 0 or coordinate.dtype.kind not in 'iuf':
                raise ValueError('Condensation coordinate must be an unmasked finite real scalar')
            if coordinate.dtype.kind in 'iu' and int(float(coordinate)) != int(coordinate):
                raise ValueError('Condensation coordinate loses integer precision in float conversion')
            with np.errstate(over='ignore', invalid='ignore'):
                coordinate = np.asarray(coordinate, dtype=float)
            if not np.isfinite(coordinate):
                raise ValueError('Condensation coordinate must be an unmasked finite real scalar')
            coordinates[stacked_index, coordinate_index] = coordinate

    populations = np.asarray([sample[1] for sample in indxtupl])
    if gdat.typeverb > 0:
        print('Finding radius neighbors for %d stacked samples...' % numbstks)
        timeinit = gdat.functime()

    from .associate import neighbors_within_radius

    neighbors = [np.empty(0, dtype=int) for _ in range(numbstks)]
    for population_index in np.unique(populations):
        population_samples = np.flatnonzero(populations == population_index)
        finite = np.isfinite(coordinates[population_samples]).all(axis=1)
        valid_samples = population_samples[finite]
        if valid_samples.size == 0:
            continue
        local_neighbors = neighbors_within_radius(
            coordinates[valid_samples], coordinates[valid_samples], distance_maximum,
        )
        for stacked_index, local_indices in zip(valid_samples, local_neighbors):
            candidate_indices = valid_samples[local_indices]
            distances = np.hypot(
                coordinates[candidate_indices, 0] - coordinates[stacked_index, 0],
                coordinates[candidate_indices, 1] - coordinates[stacked_index, 1],
            )
            neighbors[stacked_index] = candidate_indices[distances < distance_maximum]

    if gdat.typeverb > 0:
        timefinl = gdat.functime()
    
    indxstksleft = list(range(numbstks))

    # list of sample lists of the labeled element
    indxstksassc = []
    cntr = 0
    
    prvlthrs = 0.05

    while len(indxstksleft) > 0:
        
        # count number of associations
        numbdist = np.zeros(numbstks, dtype=int) - 1
        available_samples = set(indxstksleft)
        for stacked_index in indxstksleft:
            numbdist[stacked_index] = len({
                indxtupl[neighbor][0] for neighbor in neighbors[stacked_index]
                if neighbor in available_samples
            })
            
        prvlmaxmesti = np.amax(numbdist) / float(gdat.numbsamptotl)
        
        if prvlmaxmesti < prvlthrs:
            break

        # determine the element with the highest number of neighbors
        indxstkscntr = np.argmax(numbdist)
        indxsamptotlcntr = indxtupl[indxstkscntr][0]
        indxpoplcntr = indxtupl[indxstkscntr][1]
        indxelemcntr = indxtupl[indxstkscntr][2]

        # add the central element sample
        indxstksassc.append([])
        indxstksassc[cntr].append(indxstkscntr)
        indxstksleft.remove(indxstkscntr)

        if gdat.typeverb > 1:
            print('Match step %d' % cntr)
            print('numbdist')
            print(numbdist)
            print('indxstkscntr')
            print(indxstkscntr)
            print('indxstksleft')
            print(indxstksleft)
        
        # add the associated element samples
        if len(indxstksleft) > 0:
            for n in gdat.indxsamptotl:
                
                indxstkstemp = np.intersect1d(np.array(indxstksleft), indxstksparagenrscalfull[n])
                
                if n == indxsamptotlcntr:
                    continue
                
                if indxstkstemp.size > 0:
                    nearby = np.intersect1d(indxstkstemp, neighbors[indxstkscntr])
                    if nearby.size > 0:
                        distances = np.hypot(
                            coordinates[nearby, 0] - coordinates[indxstkscntr, 0],
                            coordinates[nearby, 1] - coordinates[indxstkscntr, 1],
                        )
                        indxstksthis = nearby[np.argmin(distances)]
                        indxstksassc[cntr].append(indxstksthis)
                        indxstksleft.remove(indxstksthis)
            cntr += 1
        
    poststkscond = []
    liststkscond = []
    # for each condensed element
    for r in range(len(indxstksassc)): 
        liststkscond.append({})
        poststkscond.append({})
        indxpoplcntr = indxtupl[indxstksassc[r][0]][1]
        liststkscond[r]['sample_index'] = []
        liststkscond[r]['population'] = indxpoplcntr
        for strgfeat in gmod.namepara.genrelem[indxpoplcntr]:
            liststkscond[r][strgfeat] = []

        # for each associated sample associated with the central stacked sample 
        for k in range(len(indxstksassc[r])):
            indxsamptotlcntr = indxtupl[indxstksassc[r][k]][0]
            indxpoplcntr = indxtupl[indxstksassc[r][k]][1]
            indxelemcntr = indxtupl[indxstksassc[r][k]][2]
            liststkscond[r]['sample_index'].append(indxsamptotlcntr)
            
            for strgfeat in gmod.namepara.genrelem[indxpoplcntr]:
                temp = gdat.listpostdictelem[indxsamptotlcntr][indxpoplcntr][strgfeat]
                if np.ndim(temp) == 0 or np.shape(temp)[-1] <= indxelemcntr:
                    raise ValueError('Condensation feature %r is missing an active element' % strgfeat)
                temp = temp[..., indxelemcntr]
                if np.ma.is_masked(temp):
                    raise ValueError('Condensation feature %r contains masked active values' % strgfeat)
                if np.ma.isMaskedArray(temp):
                    temp = np.asarray(temp)
                if not np.isfinite(temp).all():
                    raise ValueError('Condensation feature %r contains nonfinite active values' % strgfeat)
                liststkscond[r][strgfeat].append(temp)

    for r in range(len(liststkscond)):
        indxpoplcntr = indxtupl[indxstksassc[r][0]][1]
        for strgfeat in gmod.namepara.genrelem[indxpoplcntr]:
            arry = np.stack(liststkscond[r][strgfeat], axis=0)
            poststkscond[r][strgfeat] = np.zeros(([3] + list(arry.shape[1:])))
            poststkscond[r][strgfeat][0, ...] = np.median(arry, axis=0)
            poststkscond[r][strgfeat][1, ...] = np.percentile(arry, 16., axis=0)
            poststkscond[r][strgfeat][2, ...] = np.percentile(arry, 84., axis=0)
            
    numbstkscond = len(liststkscond)
    indxstkscond = np.arange(numbstkscond)
    prvl = np.empty(numbstkscond)
    for r in indxstkscond:
        prvl[r] = len(np.unique([indxtupl[indx][0] for indx in indxstksassc[r]]))
    prvl /= gdat.numbsamptotl
    blimprvl = np.linspace(0., 1., 11)
    histprvl = np.histogram(prvl, bins=blimprvl)[0]
    prvlthrs = 0.1
    indxprvlhigh = np.where(prvl > prvlthrs)[0]

    gdat.numbstkscond = numbstkscond
    gdat.indxstkscond = indxstkscond
    gdat.prvl = prvl
    gdat.minmprvl = 0.
    gdat.maxmprvl = 1.
    gdat.blimpara.prvl = blimprvl
    gdat.histprvl = histprvl
    gdat.prvlthrs = prvlthrs
    gdat.indxprvlhigh = indxprvlhigh
    gdat.numbprvlhigh = indxprvlhigh.size
    gdat.dictglob['poststkscond'] = poststkscond
    gdat.dictglob['liststkscond'] = liststkscond


def retr_conv(gdat, defl):
    
    conv = _retr_chalcedon().retr_convfromdefl(defl.reshape((gdat.numbsidecart, gdat.numbsidecart, 2)), gdat.sizepixl).flatten()
    
    return conv


def retr_invm(gdat, defl):
    
    invm = _retr_chalcedon().retr_invmfromdefl(defl.reshape((gdat.numbsidecart, gdat.numbsidecart, 2)), gdat.sizepixl).flatten()
    
    return invm


def setp_indxswepsave(gdat):

    gdat.indxswep = np.arange(gdat.numbswep)
    gdat.boolsave = np.zeros(gdat.numbswep, dtype=bool)
    gdat.indxswepsave = np.arange(gdat.numbburn, gdat.numbburn + gdat.numbsamp * gdat.factthin, gdat.factthin)
    gdat.boolsave[gdat.indxswepsave] = True
    gdat.indxsampsave = np.zeros(gdat.numbswep, dtype=int) - 1
    gdat.indxsampsave[gdat.indxswepsave] = np.arange(gdat.numbsamp)
    gdat.indxswepanim = retr_indxswepanim(gdat.numbswep, gdat.numbburn, getattr(gdat, 'numbframanim', None))
    gdat.boolanim = np.zeros(gdat.numbswep, dtype=bool)
    gdat.boolanim[gdat.indxswepanim] = True


def retr_indxswepanim(numbswep, numbburn, numbframanim):
    '''Sweeps whose state is recorded for animations: one third through burn-in from the initial state, the rest after it.'''

    if not numbframanim:
        return np.array([], dtype=int)
    if numbframanim < 2:
        raise ValueError('numbframanim must be at least two.')
    numbframburn = int(round(numbframanim / 3.)) if numbburn > 0 else 0
    indxburn = np.linspace(0, numbburn, numbframburn, endpoint=False).astype(int)
    indxpost = np.linspace(numbburn, numbswep - 1, numbframanim - numbframburn).astype(int)
    return np.unique(np.concatenate((indxburn, indxpost)))


def setp_propelemdata(gdat, numbgrid=400):
    '''Build a data-informed birth, death, and jump density for one-dimensional element catalogs.

    When a single population of 1D elements (``typeexpr='fire'``) has no user-supplied
    ``retr_drawpropelem``, element positions are proposed in proportion to a matched-filter
    score of the data, computed with the population's own profile at typical shape
    parameters. The density does not depend on the sampler state, so PCAT's Hastings
    term keeps the chain exact. Set ``boolpropelemdata=False`` to draw elements from the prior.
    '''
    from .time_series import retr_dictpropelemtmpl

    gmod = gdat.fitt
    if not getattr(gdat, 'boolpropelemdata', True) or any(
        getattr(gdat, name, None) is not None
        for name in ('retr_drawpropelem', 'retr_drawpropelem_state')
    ):
        return
    if gdat.typeexpr != 'fire' or gmod.numbpopl != 1 or gdat.numbpixl != 1 or gdat.numbener < 3:
        return
    names = list(gmod.namepara.genrelem[0])
    if 'elin' not in names or 'flux' not in names or gmod.typeelem[0] == 'lghtlinekepl':
        return

    def icdf(name, unit):
        minm, maxm = getattr(gmod.minmpara, name), getattr(gmod.maxmpara, name)
        if getattr(gmod.scalpara, name, 'self') == 'logt':
            return minm * (maxm / minm)**unit
        return minm + (maxm - minm) * unit

    unit = unit_interval_midpoints(numbgrid)
    dictelem = {name: np.full(numbgrid, icdf(name, 0.5)) for name in names}
    dictelem['elin'] = icdf('elin', unit)
    dictelem['flux'] = np.ones(numbgrid)
    spec = np.asarray(retr_elem_spec(gdat, gmod.typeelem[0], gmod.spectype[0], dictelem), dtype=float)
    # counts per bin of a unit-amplitude element, matching retr_cntp
    templates = spec * gdat.expo[:, 0, 0][:, None] * gdat.apix
    if gdat.enerdiff:
        templates = templates * gdat.deltener[:, None]
    data = np.asarray(gdat.cntpdata, dtype=float)[:, 0, 0]
    if not np.all(np.isfinite(templates)) or not np.any(templates):
        return
    proposal = retr_dictpropelemtmpl(
        data - np.median(data), np.maximum(data, 1.), templates.T,
        getattr(gmod.minmpara, 'flux'), getattr(gmod.maxmpara, 'flux'),
        index_position=names.index('elin'), index_flux=names.index('flux'), number_parameters=len(names),
    )
    for name, valu in proposal.items():
        setattr(gdat, name, valu)
    if gdat.typeverb > 0:
        print('Using a matched-filter density for element births, deaths, and jumps.')


def retr_psfpstat(gmod, gmodstat):
    '''Return PSF parameters: sampled ones when registered, otherwise the fixed experiment values.'''

    indxpsfp = getattr(gmod.indxpara, 'psfp', None)
    if indxpsfp is not None and np.size(indxpsfp) > 0:
        return gmodstat.paragenrscalfull[indxpsfp]
    return np.asarray(gmod.psfpexpr, dtype=float)


def retr_animstate(gdat, gdatmodi):
    '''Return a copy of the current chain state for animation frames.'''

    this = gdatmodi.this
    state = dict(cntrswep=int(gdatmodi.cntrswep), boolburn=bool(gdatmodi.cntrswep < gdat.numbburn),
                 facttmpr=float(getattr(this, 'facttmpr', 1.)), paragenrscalfull=np.copy(this.paragenrscalfull),
                 lliktotl=float(np.ravel(this.lliktotl)[0]), lpostotl=float(np.ravel(this.lpostotl)[0]))
    for name in ('numbelem', 'cntpmodl'):
        if hasattr(this, name):
            state[name] = np.copy(getattr(this, name))
    if hasattr(this, 'dictelem'):
        state['dictelem'] = deepcopy(this.dictelem)
    return state
    

def retr_cntspnts(gdat, listposi, spec):
    
    cnts = np.zeros((gdat.numbener, spec.shape[1]))
    
    if gdat.boolbindspat:
        xpos = listposi[0]
        ypos = listposi[1]
        indxpixlpnts = retr_indxpixl(gdat, ypos, xpos)
    else:
        elin = listposi[0]
        indxpixlpnts = np.zeros_like(elin, dtype=int)
    expototl = getattr(gdat, 'expototl', np.sum(gdat.expo, axis=2))
    for k in range(spec.shape[1]):
        cnts[:, k] += spec[:, k] * expototl[:, indxpixlpnts[k]]
    if gdat.enerdiff:
        cnts *= gdat.deltener[:, None]
    cnts = np.sum(cnts, axis=0)

    return cnts


def retr_negalogt(varb):
    
    negalogt = sign(varb) * np.log10(np.fabs(varb))
    
    return negalogt


def retr_gradmaps(gdat, maps):
    
    maps = np.asarray(maps)
    if not np.isfinite(maps).all():
        raise ValueError('Relevance-gradient input contains non-finite pixels; refusing to assign them zero signal')
    maps = maps.reshape((gdat.numbsidecart, gdat.numbsidecart))
    grad = np.dstack((np.gradient(maps, gdat.sizepixl, axis=0), np.gradient(maps, gdat.sizepixl, axis=1))).reshape((gdat.numbsidecart, gdat.numbsidecart, 2))
    grad = grad.reshape((gdat.numbpixlcart, 2))

    return grad


def retr_spatmean(gdat, inpt, boolcntp=False):
    
    listspatmean = [[] for b in gdat.indxspatmean]
    listspatstdv = [[] for b in gdat.indxspatmean]
    for b, namespatmean in enumerate(gdat.listnamespatmean):
        try:
            if boolcntp:
                cntp = inpt[gdat.listindxcubespatmean[b]]
            else:
                cntp = inpt[gdat.listindxcubespatmean[b]] * gdat.expo[gdat.listindxcubespatmean[b]] * gdat.apix
                if gdat.enerdiff:
                    cntp *= gdat.deltener[:, None, None]
        except IndexError:
            # Legacy configuration lists can reference energy bins that are not
            # present in lightweight mock setups; fall back to available bins.
            if boolcntp:
                cntp = inpt[:inpt.shape[0], ...]
            else:
                nener = min(inpt.shape[0], gdat.expo.shape[0])
                cntp = inpt[:nener, ...] * gdat.expo[:nener, ...] * gdat.apix
                if gdat.enerdiff:
                    cntp *= gdat.deltener[:nener, None, None]
        spatmean = np.mean(np.sum(cntp, 2), axis=1) / gdat.apix
        # Poisson spread of the counts; data interpreted by a custom likelihood can be negative
        spatstdv = np.sqrt(np.maximum(np.sum(cntp, axis=(1, 2)), 0.)) / gdat.numbdata / gdat.apix
        if gdat.boolcorrexpo:
            spatmean /= gdat.expototlmean
            spatstdv /= gdat.expototlmean
        if gdat.enerdiff:
            spatmean /= gdat.deltener
            spatstdv /= gdat.deltener
        listspatmean[b] = spatmean
        listspatstdv[b] = spatstdv

    return listspatmean, listspatstdv


def retr_rele(gdat, maps, xpos, ypos, defs, asca, acut, indxpixlelem, absv=True, cntpmodl=None):
    
    grad = retr_gradmaps(gdat, maps)
        
    defl = chalcedon.retr_defl(gdat.xposgrid, gdat.yposgrid, indxpixlelem, xpos, ypos, defs, asca=asca, acut=acut)

    prod = grad * defl
    if cntpmodl is not None:
        prod /= cntpmodl[:, None]
    dotstemp = np.sum(prod, 1)
    if absv:
        dotstemp = np.fabs(dotstemp)
    else:
        dotstemp = dotstemp
    
    dots = np.mean(dotstemp)
    
    return dots


def retr_fromgdat(gdat, gdatmodi, strgstat, strgmodl, strgvarb, strgpdfn, strgmome='pmea', indxvarb=None, indxlist=None):

    def _retr_default_missing(varbname):
        if 'mea' in varbname or 'std' in varbname:
            return np.zeros(gdat.numbener)
        if varbname.startswith('sbrt') or varbname.startswith('cntp'):
            return np.zeros_like(gdat.cntpdata)
        return np.zeros_like(gdat.cntpdata)

    def _raise_missing(varbname):
        raise AttributeError('Requested product %s is unavailable for %s %s.' % (varbname, strgmodl, strgstat))
    
    if strgvarb.startswith('cntpdata'):
        varb = getattr(gdat, strgvarb)
    elif strgvarb.startswith('histcntpdata'):
        varb = getattr(gdat, strgvarb)
    else:
        if strgmodl == 'true':
            gmod = getattr(gdat, strgmodl)
            gmodstat = getattr(gmod, strgstat)
            if hasattr(gmodstat, strgvarb):
                varb = getattr(gmodstat, strgvarb)
            else:
                varb = _retr_default_missing(strgvarb)
        if strgmodl == 'fitt':
            if strgstat == 'this':
                gmodithis = getattr(gdatmodi, 'this', None)
                if strgmome == 'errr':
                    nameerrr = strgstat + 'errr' + strgvarb
                    if hasattr(gdatmodi, nameerrr):
                        varb = getattr(gdatmodi, nameerrr)
                    else:
                        _raise_missing(strgvarb)
                else:
                    namethis = strgstat + strgvarb
                    if strgvarb == 'cntpmodl':
                        namecntpmodl = strgstat + 'cntpmodl'
                        if gmodithis is not None and hasattr(gmodithis, 'cntpmodl'):
                            varb = getattr(gmodithis, 'cntpmodl')
                        elif hasattr(gdatmodi, namecntpmodl):
                            varb = getattr(gdatmodi, namecntpmodl)
                        else:
                            _raise_missing(strgvarb)
                    elif strgvarb == 'cntpresi':
                        if gmodithis is not None and hasattr(gmodithis, 'cntpmodl'):
                            varb = getattr(gdat, 'cntpdata') - getattr(gmodithis, 'cntpmodl')
                        else:
                            namecntpdata = strgstat + 'cntpdata'
                            namecntpmodl = strgstat + 'cntpmodl'
                            if hasattr(gdatmodi, namecntpdata) and hasattr(gdatmodi, namecntpmodl):
                                varb = getattr(gdatmodi, namecntpdata) - getattr(gdatmodi, namecntpmodl)
                            else:
                                _raise_missing(strgvarb)
                    elif strgvarb == 'cntpdata':
                        varb = getattr(gdat, 'cntpdata')
                    elif gmodithis is not None and hasattr(gmodithis, strgvarb):
                        varb = getattr(gmodithis, strgvarb)
                    elif hasattr(gdatmodi, namethis):
                        varb = getattr(gdatmodi, namethis)
                    else:
                        varb = _retr_default_missing(strgvarb)
            if strgstat == 'pdfn':
                namevarb = strgmome + strgpdfn + strgvarb
                if hasattr(gdat, namevarb):
                    varb = getattr(gdat, namevarb)
                elif strgmome == 'errr':
                    _raise_missing(strgvarb)
                elif strgvarb == 'cntpresi':
                    namecntpdata = strgmome + strgpdfn + 'cntpdata'
                    namecntpmodl = strgmome + strgpdfn + 'cntpmodl'
                    if hasattr(gdat, namecntpdata) and hasattr(gdat, namecntpmodl):
                        varb = getattr(gdat, namecntpdata) - getattr(gdat, namecntpmodl)
                    else:
                        _raise_missing(strgvarb)
                elif strgvarb == 'cntpdata':
                    varb = getattr(gdat, 'cntpdata')
                elif strgvarb == 'cntpmodl':
                    if hasattr(gdat, 'cntpmodl'):
                        varb = getattr(gdat, 'cntpmodl')
                    else:
                        _raise_missing(strgvarb)
                elif strgvarb.startswith('cntp'):
                    _raise_missing(strgvarb)
                elif strgvarb == 'llik':
                    samples = getattr(gdat, 'list' + strgpdfn + strgvarb, None)
                    if samples is None or np.size(samples) == 0:
                        _raise_missing(strgvarb)
                    summary = np.median if strgmome == 'medi' else np.mean
                    varb = summary(samples, axis=0)
                else:
                    varb = np.zeros_like(gdat.cntpdata)

    boolmapvarb = strgvarb.startswith('cntp') or strgvarb.startswith('sbrt') or strgvarb in ['conv', 'convelem', 'magn', 'defl', 'cntplens']
    if boolmapvarb:
        varbarr = np.asarray(varb)
        if varbarr.ndim == 0 or varbarr.size == 1:
            _raise_missing(strgvarb)

    if indxlist is not None:
        varb = varb[indxlist]

    if indxvarb is not None:
        if strgmome == 'errr' and np.ndim(varb) > len(indxvarb):
            varb = varb[tuple([slice(None)] + list(indxvarb))]
        else:
            varb = varb[tuple(indxvarb)]

    return np.copy(varb)






def retr_strgcalc(gdat):

    ## list of strings indicating different methods of calculating the subhalo mass fraction
    gdat.liststrgcalcmasssubh = ['delt', 'intg']
        


def plot_lens(gdat):
    
    if gmod.boolelemdeflsubh:
        xdat = gdat.blimpara.angl[1:] * gdat.anglfact
        lablxdat = gdat.labltotlpara.gang
        
        listdeflscal = np.array([4e-2, 4e-2, 4e-2]) / gdat.anglfact
        listanglscal = np.array([0.05, 0.1, 0.05]) / gdat.anglfact
        listanglcutf = np.array([1.,    1.,  10.]) / gdat.anglfact
        listasym = [False, False, False]
        listydat = []
        for deflscal, anglscal, anglcutf, asym in zip(listdeflscal, listanglscal, listanglcutf, listasym):
            listydat.append(chalcedon.retr_deflcutf(gdat.blimpara.angl[1:], deflscal, anglscal, anglcutf, asym=asym) * gdat.anglfact)
        
        for scalxdat in ['self', 'logt']:
            path = gdat.pathinitintr + 'deflcutf' + scalxdat + '.%s' % gdat.typefileplot
            tdpy.plot_gene(path, xdat, listydat, scalxdat=scalxdat, scalydat='logt', lablxdat=lablxdat, \
                                                             lablydat=r'$\alpha_n$ [$^{\prime\prime}$]', limtydat=[1e-3, 1.5e-2], limtxdat=[None, 2.])
       
        # pixel-convoltuion of the Sersic profile
        lablsbrttotl = getattr(gdat, 'lablsbrtunit', gdat.lablflux)
        xdat = gdat.blimpara.xpossers * gdat.anglfact
        for n in range(gdat.numbindxsers + 1):
            for k in range(gdat.numbhalfsers + 1):
                if k != 5:
                    continue
                path = gdat.pathinitintr + 'sersprofconv%04d%04d.%s' % (n, k, gdat.typefileplot)
                tdpy.plot_gene(path, xdat, gdat.sersprof[:, n, k], scalydat='logt', lablxdat=lablxdat, lablydat=lablsbrttotl, limtydat=[1e6, 1e12])
                #path = gdat.pathinitintr + 'sersprofcntr%04d%04d.%s' % (n, k, gdat.typefileplot)
                #tdpy.plot_gene(path, xdat, gdat.sersprofcntr[:, n, k], scalydat='logt', lablxdat=lablxdat, lablydat=lablsbrttotl, limtydat=[1e6, 1e12])
                path = gdat.pathinitintr + 'sersprofdiff%04d%04d.%s' % (n, k, gdat.typefileplot)
                tdpy.plot_gene(path, xdat, abs(gdat.sersprof[:, n, k] - gdat.sersprofcntr[:, n, k]) / gdat.sersprofcntr[:, n, k], \
                                                                     scalydat='logt', lablxdat=lablxdat, lablydat=lablsbrttotl, limtydat=[1e-6, 1.])
                path = gdat.pathinitintr + 'sersprofdiff%04d%04d.%s' % (n, k, gdat.typefileplot)
                tdpy.plot_gene(path, xdat, abs(gdat.sersprof[:, n, k] - gdat.sersprofcntr[:, n, k]) / gdat.sersprofcntr[:, n, k], scalxdat='logt', \
                                                                     scalydat='logt', lablxdat=lablxdat, lablydat=lablsbrttotl, limtydat=[1e-6, 1.])
       
        xdat = gdat.blimpara.angl * gdat.anglfact
        listspec = np.array([1e-19, 1e-18, 1e-18, 1e-18]) / gdat.anglfact
        listsize = np.array([0.3, 1., 1., 1.]) / gdat.anglfact
        listindx = np.array([4., 2., 4., 10.])
        listydat = []
        listlabl = []
        for spec, size, indx in zip(listspec, listsize, listindx):
            listydat.append(spec * retr_sbrtsersnorm(gdat.blimpara.angl, size, indxsers=indx))
            listlabl.append(r'$R_e = %.3g ^{\prime\prime}, n = %.2g$' % (size * gdat.anglfact, indx))
        path = gdat.pathinitintr + 'sersprof.%s' % gdat.typefileplot
        tdpy.plot_gene(path, xdat, listydat, scalxdat='logt', scalydat='logt', lablxdat=lablxdat, lablydat=lablsbrttotl, \
                                                                                                   listlegd=listlegd, listhlin=1e-7, limtydat=[1e-8, 1e0])
    
        #valulevl = np.linspace(7.5, 9., 5)
        valulevl = [7.0, 7.3, 7.7, 8., 8.6]
        figr, axis = plt.subplots(figsize=(gdat.plotsize, gdat.plotsize))
        cont = axis.contour(gdat.blimpara.redshost, gdat.blimpara.redssour, minmmass, 10, colors='g', levels=valulevl)
        axis.clabel(cont, inline=1, fontsize=20, fmt='%.3g')
        axis.set_xlabel(r'$z_{\rm{hst}}$')
        axis.set_ylabel(r'$z_{\rm{src}}$')
        axis.set_title(r'$M_{c,min}$ [$M_{\odot}$]')
        path = gdat.pathinitintr + 'massredsminm.%s' % gdat.typefileplot
        plt.tight_layout()
        print('Writing to %s...' % path)
        figr.savefig(path)
        plt.close(figr)
        
        valulevl = np.linspace(9., 11., 20)
        figr, axis = plt.subplots(figsize=(gdat.plotsize, gdat.plotsize))
        imag = axis.imshow(maxmmass, extent=[minmredshost, maxmredshost, minmredssour, maxmredssour], aspect='auto', vmin=9., vmax=11.)
        cont = axis.contour(gdat.blimpara.redshost, gdat.blimpara.redssour, maxmmass, 10, colors='g', levels=valulevl)
        axis.clabel(cont, inline=1, fontsize=15, fmt='%.3g')
        axis.set_xlabel('$z_{hst}$')
        axis.set_ylabel('$z_{src}$')
        axis.set_title(r'$M_{c,max}$ [$M_{\odot}$]')
        path = gdat.pathinitintr + 'massredsmaxm.%s' % gdat.typefileplot
        plt.colorbar(imag) 
        plt.tight_layout()
        print('Writing to %s...' % path)
        figr.savefig(path)
        plt.close(figr)
        
        figr, axis = plt.subplots(figsize=(gdat.plotsize, gdat.plotsize))
        axis.plot(gdat.meanpara.redshost, gdat.meanpara.adislens * gdat.sizepixl * 1e-3)
        axis.plot(gdat.meanpara.redshost, gdat.meanpara.adislens * 2. * gdat.maxmgangdata * 1e-3)
        axis.set_xlabel('$z_h$')
        axis.set_yscale('log')
        axis.set_ylabel(r'$\lambda$ [kpc]')
        path = gdat.pathinitintr + 'wlenreds.%s' % gdat.typefileplot
        plt.tight_layout()
        print('Writing to %s...' % path)
        figr.savefig(path)
        plt.close(figr)
        
        figr, axis = plt.subplots(figsize=(gdat.plotsize, gdat.plotsize))
        fracacutasca = np.logspace(-1., 2., 20)
        mcut = chalcedon.retr_mcutfrommscl(fracacutasca)
        axis.lognp.log(fracacutasca, mcut)
        axis.set_xlabel(r'$\tau_n$')
        axis.set_ylabel(r'$M_{c,n} / M_{0,n}$')
        axis.axhline(1., ls='--')
        path = gdat.pathinitintr + 'mcut.%s' % gdat.typefileplot
        plt.tight_layout()
        print('Writing to %s...' % path)
        figr.savefig(path)
        plt.close(figr)
       

def setup_pcat(gdat):
    '''
    Routines common among sample() and wrappers()
    These should be made feedable to sample()
    '''

    # folders
    if gdat.pathbase is None:
        gdat.pathbase = str(get_repository_path())
    gdat.pathbase = os.path.normpath(gdat.pathbase)

    gdat.pathrun = retr_pathrun(gdat.pathbase, gdat.strgcnfg) + '/'
    gdat.pathdata = os.path.join(gdat.pathrun, 'data') + '/'
    gdat.pathvisu = os.path.join(gdat.pathrun, 'visuals') + '/'

    gdat.pathoutp = os.path.join(gdat.pathdata, 'outp') + '/'
    gdat.pathinpt = os.path.join(gdat.pathdata, 'inpt') + '/'

    # run tag
    # list of parameter features to be turned into lists
    gdat.liststrgfeatparalist = ['minm', 'maxm', 'scal', 'lablroot', 'lablunit', 'labl', 'labltotl', 'name', 'mean', 'stdv']

    # list of parameter features
    gdat.liststrgfeatpara = gdat.liststrgfeatparalist + ['limt', 'numbbins', 'blim', 'delt', 'indxbins', 'cmap', 'bctr', 'tick', 'numbbins', 'valutickmajr', \
                                                                                                                # index of the parameter in the parameter vector
                                                                                                                'indx', \
                                                                                                            'labltickmajr', 'valutickminr', 'labltickminr']
    # list of scalings
    gdat.listscaltype = ['self', 'logt', 'atan', 'gaus', 'pois', 'expo', 'drct']
        
    # number of standard deviations around Gaussian mean used to plot variables
    gdat.numbstdvgaus = 4.
    

def setup_pcat_model(gdat):
    '''
    Routines that act on the models common among sample() and wrappers()
    These should be made feedable to sample()
    '''
    
    #setp_varb(gdat, 'colr', valu='mediumseagreen', strgmodl='refr')
    setp_varb(gdat, 'colr', valu='b', strgmodl='fitt')
    if gdat.typedata == 'simu':
        setp_varb(gdat, 'colr', valu='g', strgmodl='true')
        

def init_image( \
              
         ## type of experiment
         ### 'gmix': two-dimensional Gaussian Mixture Model (GMM)
         typeexpr='gmix', \
        
         # Boolean flag to bin the data in energy
         boolbinsener=None, \
        
         dicttrue=None, \
         dictfitt=None, \

         indxdqltincl=None, \
         indxenerincl=None, \
        
         listmask=None, \
        
         anlytype=None, \
         
         strgexprsbrt=None, \
         
         # type of mask for the exposure map
         typemaskexpo='ignr', \
         
         # type of exposure
         ## 'cons': constant
         ## 'file': provided in a file
         typeexpo='cons', \

         # modes of operation
         ## only generate and plot simulated data
         boolsimuonly=False, \
         
         ### Sersic type
         typesers='vauc', \
         ## transdimensional parameters (elements)
         ### vary projected scale radius
         variasca=True, \
         ### vary projected cutoff radius
         variacut=True, \

         # maximum spatial distance out to which element kernel will be evaluated
         maxmangleval=None, \
         
         ## exposure map
         expo=None, \
        
         strgcnfgsimu=None, \
        
         # initial state
         initpsfprefr=False, \
         initpsfp=None, \
        
         # diagnostics
         ## Boolean to turn on diagnostic mode
         booldiag=True, \
         
         # Boolean flag to perform inference
         boolinfe=True, \

         # Boolean flag to make the frame plots only for the central energy and PSF bin
         boolmakeframcent=True, \
         
         # strings for energy bins
         strgenerfull=None, \
         
         strgexprname=None, \
         
         strganglunit=None, \
         
         strganglunittext=None, \
         
         anglfact=None, \
            
         limtydathistfeat=None, \
            
         ## optional deterministic seed for sampling element parameters
         typeseedelem=None, \
         
         # model
         # emission
         ## elements

         ## Boolean to thin down the data
         boolthindata=False, \
         
         ## PSF
         specfraceval=None, \
         numbangl=1000, \
         binsangltype='logt', \
         numbsidepntsprob=100, \
    
         listprefsbrtsbrt=None, \
         listprefsbrtener=None, \
         listprefsbrtlabltotl=None, \

         lablgangunit=None, \
         lablxpos=None, \
         lablypos=None, \
         lablfluxunit=None, \
         lablflux=None, \
         strgenerunit=None, \
         indxenerfull=None, \
         indxdqltfull=None, \
         binsenerfull=None, \
         ## dictionary of (minimum, maximum) bounds overriding default element-parameter bounds, e.g. {'sigm': (1., 10.)}
         limtparaelem=None, \
         asymfluxprop=False, \
         
         ## Boolean flag to make the PSF model informed
         boolpriopsfninfo=False, \
         
         ## spectral

         margfactmodl=1., \
         maxmgangdata=None, \
        
         # proposals
         stdvprophypr=0.01, \
         stdvproppsfp=0.1, \
         stdvpropbacp=0.01, \
         stdvproplenp=1e-4, \
         stdvxpos=0.001, \
         stdvypos=0.001, \
         stdvflux=0.001, \
         stdvspep=0.001, \
         stdvspmrsind=0.2, \
         varistdvlbhl=True, \
        
         # hyperparameters
         fittampldisttype=None, \
         # metamodel settings
         
         ## PSF evaluation type
         ## kernel evaluation type
         kernevaltype='ulip', \

         # photometric model
        
         # random state
         ## seed for numpy random number generator
         typeseed=0, \
         
         boolpenalpridiff=False, \
         loadvaripara=False, \
         
         anglassc=None, \
         nameexpr=None, \
         
         xposprio=None, \
         yposprio=None, \
         minmcntpdata=None, \
         strgexpo=None, \
         
         # likelihood function
         liketype='pois', \
         
         xposcntr=0., \
         yposcntr=0., \
         
         maxmangl=None, \
         
         ## Boolean flag to make the frame plots short
         boolmakeshrtfram=False, \
        
         # spatial grid
         ## type of spatial pixelization
         typepixl=None, \
         ## Boolean flag to force Cartesian spatial grid
         boolforccart=False, \
         # number of pixels on a side in the Cartesian grid
         numbsidecart=None, \
         # Nside in Healpix
         numbsideheal=256, \
         
         allwfixdtrue=True, \
         asscmetrtype='dist', \

         boolmakeplot=True, \
         boolmakeplotinit=True, \
         boolmakeplotfram=True, \
         boolmakeplotfinlprio=True, \
         boolmakeplotfinlpost=True, \
         
         ## Boolean to overplot the elements
         boolplotelem=True, \
         
         boolmakeplotintr=False, \
         scalmaps='asnh', \
         
         ## file type of the plot
         typefileplot='png', \
         
         
         # arguments common among sample() and wrappers
         
         # modes of operation
         ## perform an additional run sampling from the prior
         checprio=False, \

         # name of the configuration
         strgcnfg=None, \
        
         # elements
         ## reference element catalog
         ## Boolean flag to associate elements to those in reference element catalogs
         boolasscrefr=None, \
         
         # data
         ## type of data
         ### 'simu': simulated data
         ### 'inpt': input data
         ### 'real': real data retrieved from databases
         typedata=None, \
         
         # type of verbosity
         ## -1: absolutely no text
         ##  0: no text output except critical warnings
         ##  1: minimal description of the execution
         ##  2: detailed description of the execution
         typeverb=1, \

         ## base path where visuals and data will be written
         pathbase=None, \
        
         ## transdimensional proposal probabilities
         probtran=None, \
         probspmr=None, \
         # when proposing from the covariance, fracproprand should be very small!
         fracproprand=0., \
         # standard deviation of the Gaussian from which the angular splitting will be drawn for splits and merges
         radispmr=None, \
         
         # factor by which to multiply the prior for each additional degree of freedom in the model
         factpriodoff=None, \

         # Boolean flag to force the posterior towards the reference
         boolrefeforc=False, \
         # index of the reference catalog towards which the posterior will be forced
         indxrefrforc=None, \

         **dictpcat

              ):
   
    # preliminary setup
    # construct the global object 
    gdat = tdpy.gdatstrt()
    
    # copy locals (inputs) to the global object
    dictinpt = dict(locals())
    for attr, valu in dictinpt.items():
        if '__' not in attr and attr != 'gdat':
            setattr(gdat, attr, valu)

    # Promote extra caller kwargs captured in dictpcat (e.g. inittype) so they
    # survive the HST init_image -> init(gdat.__dict__) pathway.
    for attr, valu in dictpcat.items():
        setattr(gdat, attr, valu)
    if 'varidata' in dictpcat:
        gdat.boolvaridatauser = dictpcat['varidata'] is not None

    print('gdat.typeexpr')
    print(gdat.typeexpr)
        
    dictpcatinpt = retr_dictpcatinpt()
    
    listlablcnfg = ['', '', '', '', '']
    listnamecnfgextn = ['truevlow', 'trueloww', 'nomi', 'truehigh', 'truevhig']
    dictpcatinptvari = {}
    for namecnfgextn in listnamecnfgextn:
        dictpcatinptvari[namecnfgextn] = retr_dictpcatinpt()
    
    # defaults
    if gdat.typedata is None:
        if gdat.strgexprsbrt is None:
            gdat.typedata = 'simu'
        else:
            gdat.typedata = 'inpt'
    print('gdat.typedata')
    print(gdat.typedata)

    # list of models
    gdat.liststrgmodl = []
    if gdat.typedata == 'simu':
        gdat.liststrgmodl += ['true']
    gdat.liststrgmodl += ['fitt']
    
    for strgmodl in gdat.liststrgmodl:
        for strgstat in ['this', 'next']:
            setattr(gdat, strgstat, tdpy.gdatstrt())
        
    if gdat.strgcnfg is None:
        gdat.strgcnfg = inspect.stack()[1][3]

    setup_pcat(gdat)

    for strgmodl in gdat.liststrgmodl + ['refr']:
        setattr(gdat, strgmodl, tdpy.gdatstrt())
        gmod = getattr(gdat, strgmodl)
        # Ensure indxpopl exists for this model (will be properly set later, default to empty range)
        if not hasattr(gmod, 'indxpopl'):
            gmod.indxpopl = np.arange(0)
        for strgfeatpara in gdat.liststrgfeatpara:
            setattr(gmod, strgfeatpara + 'para', tdpy.gdatstrt())
    
    # copy user-provided inputs into gmod
    for strgfeatpara in gdat.liststrgfeatpara:
        setattr(gdat, strgfeatpara + 'para', tdpy.gdatstrt())
        
    if gdat.dicttrue is not None:
        for name in gdat.dicttrue:
            setattr(gdat.true, name, gdat.dicttrue[name])
    if gdat.dictfitt is not None:
        for name in gdat.dictfitt:
            setattr(gdat.fitt, name, gdat.dictfitt[name])
    
    if gdat.typedata == 'inpt' and gdat.strgcnfgsimu is not None:
        print('Will use %s to account for selection effects.' % gdat.strgcnfgsimu)
        gdat.pathoutpcnfgsimu = retr_pathoutpcnfg(gdat.pathbase, gdat.strgcnfgsimu)

    if gdat.anlytype is None:
        if gdat.typeexpr == 'chan':
            gdat.anlytype = 'home'
        elif gdat.typeexpr == 'ferm':
            gdat.anlytype = 'rec8pnts'
        else:
            gdat.anlytype = 'nomi'
    
    # experiment defaults
    if gdat.typeexpr == 'ferm':
        gdat.lablenerunit = 'GeV'
    if gdat.typeexpr == 'chan':
        gdat.lablenerunit = 'keV'
    if gdat.typeexpr == 'gmix':
        gdat.lablenerunit = ''
    if gdat.typeexpr == 'fire':
        gdat.lablenerunit = r'$\mu$m^{-1}'
    if gdat.typeexpr == 'sdss':
        gdat.lablenerunit = ''
    
    # energy axis
    if gdat.typeexpr == 'ferm':
        if gdat.anlytype[4:8] == 'pnts':
            blim = np.logspace(np.log10(0.3), np.log10(10.), 4)
        if gdat.anlytype[4:8] == 'back':
            blim = np.logspace(np.log10(0.3), np.log10(300.), 31)
    elif gdat.typeexpr == 'chan':
        if gdat.anlytype.startswith('home'):
            blim = np.array([0.5, 0.91, 1.66, 3.02, 5.49, 10.])
        if gdat.anlytype.startswith('extr'):
            blim = np.array([0.5, 2., 8.])
        if gdat.anlytype.startswith('spec'):
            blim = np.logspace(np.log10(0.5), np.log10(10.), 21)
    elif gdat.typeexpr == 'fire':
        blim = np.logspace(np.log10(1. / 2.5e-6), np.log10(1. / 0.8e-6), 31)
    elif gdat.typeexpr.startswith('HST_WFC3'):
        blim = np.array([750, 1000.])
    elif gdat.typeexpr == 'gmix':
        blim = None
    elif gdat.typeexpr == 'sdss':
        blim = np.arange(1.0, 7.0)
    else:
        print('')
        print('')
        print('')
        print('gdat.typeexpr')
        print(gdat.typeexpr)
        raise Exception('gdat.typeexpr is not defined.')

    # user-provided energy bin edges, e.g. those of an observed spectrum
    if gdat.binsenerfull is not None:
        blim = np.sort(np.asarray(gdat.binsenerfull, dtype=float))

    if gdat.typeexpr != 'gmix':
        setp_varb(gdat, 'enerfull', blim=blim)
    
    setp_varb(gdat, 'numbpixl', labl=['$N_{pix}$', ''])
    
    if gdat.expo is not None:
        setp_varb(gdat, 'expo', minm=np.amin(gdat.expo), maxm=np.amax(gdat.expo), labl=[r'$\epsilon$', ''], cmap='OrRd', scal='logt')
    
    # string indicating the energy band
    if gdat.strgenerfull is None:
        if gdat.typeexpr == 'tess':
            gdat.strgenerfull = ['T']
        if gdat.typeexpr == 'sdss':
            gdat.strgenerfull = ['z-band', 'i-band', 'r-band', 'g-band', 'u-band']
        if gdat.typeexpr.startswith('HST_WFC3'):
            #gdat.strgenerfull = ['F606W', 'F814W']
            gdat.strgenerfull = ['F814W']
        if gdat.typeexpr == 'ferm' or gdat.typeexpr == 'chan' or gdat.typeexpr == 'fire': 
            gdat.strgenerfull = []
            for i in range(len(gdat.blimpara.enerfull) - 1):
                gdat.strgenerfull.append('%.3g %s - %.3g %s' % (gdat.blimpara.enerfull[i], gdat.lablenerunit, gdat.blimpara.enerfull[i+1], gdat.lablenerunit))
        if gdat.typeexpr == 'gmix':
            gdat.strgenerfull = ['']
    
    ## PSF class
    if gdat.indxdqltfull is None:
        if gdat.typeexpr == 'ferm':
            gdat.indxdqltfull = np.arange(2)
        else:
            gdat.indxdqltfull = np.arange(1)
    
    if gdat.indxdqltincl is None:
        if gdat.typeexpr == 'ferm':
            gdat.indxdqltincl = np.array([0, 1])
        else:
            gdat.indxdqltincl = np.arange(1)
    
    if gdat.indxdqltincl is not None:
        gdat.boolbinddqlt = True
    else:
        gdat.boolbinddqlt = False
    
    # number of data quality bins
    if gdat.boolbinddqlt:
        gdat.numbdqlt = gdat.indxdqltincl.size
        gdat.numbdqltfull = gdat.indxdqltfull.size
    else:
        gdat.numbdqlt = 1
        gdat.numbdqltfull = 1
        gdat.indxdqltincl = np.array([0])
    gdat.indxdqlt = np.arange(gdat.numbdqlt)
    
    # Boolean flag to indicate that the data are binned in energy
    if gdat.boolbinsener is None:
        if gdat.typeexpr == 'gmix':
            gdat.boolbinsener = False
        else:
            gdat.boolbinsener = True
    
    if gdat.boolbinsener:
        gdat.numbenerfull = len(gdat.strgenerfull)
    else:
        gdat.numbenerfull = 1
    gdat.indxenerfull = np.arange(gdat.numbenerfull)

    if gdat.typepixl is None:
        if gdat.typeexpr == 'ferm':
            gdat.typepixl = 'heal'
        else:
            gdat.typepixl = 'cart'
    
    if gdat.boolbinsener:
        gdat.bctrpara.enerfull = np.sqrt(gdat.blimpara.enerfull[1:] * gdat.blimpara.enerfull[:-1])
    
    ## Boolean flag to vary the PSF
    setp_varb(gdat, 'boolmodipsfn', valu=False, strgmodl='fitt')
    
    # default values for model types
    print('Starting to determine the default values for model types using setp_varbvalu()...')
    if gdat.typeexpr.startswith('HST_WFC3'):
        typeemishost = 'sers'
    else:
        typeemishost = 'none'
    setp_varb(gdat, 'typeemishost', valu=typeemishost)

    ### background type
    #### template
    if gdat.typeexpr == 'ferm':
        if gdat.anlytype == 'bfun':
            gdat.ordrexpa = 10
            gdat.numbexpasing = gdat.ordrexpa**2
            gdat.numbexpa = gdat.numbexpasing * 4
            gdat.indxexpa = np.arange(gdat.numbexpa)
            typeback = ['bfun%04d' % k for k in gdat.indxexpa]
        else:
            typeback = [1., 'sbrtfdfmsmthrec8pntsnorm.fits']
    if gdat.typeexpr == 'chan':
        # particle background
        if gdat.anlytype.startswith('spec'):
            # Approximate particle-background spectrum digitized from the Chandra deep-field analysis; not a per-observation calibration.
            sbrtparttemp = np.array([70.04, 70.04, 12.12, 15.98, 10.79, 73.59, 73.59])
            binsenerpart = np.logspace(np.log10(0.5), np.log10(10.), 6)
            meanenerpart = np.sqrt(binsenerpart[:-1] * binsenerpart[1:])
            meanenerparttemp = np.concatenate((np.array([0.5]), meanenerpart, np.array([10.])))
            typebacktemp = interp(gdat.bctrpara.enerfull, meanenerparttemp, sbrtparttemp)
        if gdat.anlytype.startswith('home') :
            typebacktemp = 1.
            #typebacktemp = np.array([70.04, 12.12, 15.98, 10.79, 73.59]) / 70.04
        if gdat.anlytype.startswith('extr'):
            #typebacktemp = 'sbrtchanback' + gdat.anlytype + '.fits'
            typebacktemp = 1.
        
        if gdat.anlytype.startswith('spec'):
            typeback = [[1e2, 2.], typebacktemp]
        else:
            typeback = [1., typebacktemp]
    
    if gdat.typeexpr.startswith('HST_WFC3'):
        typeback = [1.]
    if gdat.typeexpr == 'tess':
        typeback = [1.]
    if gdat.typeexpr == 'gmix':
        typeback = [1.]
    if gdat.typeexpr == 'fire':
        typeback = [1.]
    if gdat.typeexpr == 'sdss':
        typeback = [1.]
    setp_varb(gdat, 'typeback', valu=typeback)
    
    # number of Sersic components for the lensing galaxy
    if gdat.typeexpr.startswith('HST_WFC3'):
        numbsersfgrd = 1
    else:
        numbsersfgrd = 0
    setp_varb(gdat, 'numbsersfgrd', valu=numbsersfgrd)
    
    if gdat.typeexpr == 'gmix':
        typeelem = ['clus']
    if gdat.typeexpr == 'ferm':
        typeelem = ['lghtpnts']
    if gdat.typeexpr == 'tess':
        typeelem = ['lghtpnts']
    if gdat.typeexpr == 'chan':
        typeelem = ['lghtpnts']
    if gdat.typeexpr == 'sdss':
        typeelem = ['lghtpnts']
    if gdat.typeexpr.startswith('HST_WFC3'):
        typeelem = ['lens']
        #typeelem = ['lghtpnts', 'lens', 'lghtgausbgrd']
    if gdat.typeexpr == 'fire':
        typeelem = ['lghtlineabso']
    setp_varb(gdat, 'typeelem', valu=typeelem)
    
    if gdat.typeexpr == 'gmix':
        legdelem = ['Cluster']
    elif gdat.typeexpr in ['ferm', 'tess', 'chan', 'sdss']:
        legdelem = ['Point source']
    elif gdat.typeexpr.startswith('HST_WFC3'):
        legdelem = ['Subhalo']
    elif gdat.typeexpr == 'fire':
        legdelem = ['Spectral line']
    setp_varb(gdat, 'legdelem', valu=legdelem)

    ### PSF model
    #### angular profile
    if gdat.typeexpr == 'ferm':
        typemodlpsfn = 'doubking'
    if gdat.typeexpr == 'chan':
        typemodlpsfn = 'singking'
    if gdat.typeexpr == 'sdss':
        typemodlpsfn = 'singgaus'
    if gdat.typeexpr.startswith('HST_WFC3'):
        typemodlpsfn = 'singgaus'
    if gdat.typeexpr == 'tess':
        typemodlpsfn = 'singgaus'
    if gdat.typeexpr == 'gmix':
        typemodlpsfn = 'singgaus'
    if gdat.typeexpr == 'fire':
        typemodlpsfn = None
    setp_varb(gdat, 'typemodlpsfn', valu=typemodlpsfn)
    
    #### background names
    listnameback = ['isot']
    if gdat.typeexpr == 'ferm':
        listnameback.append('fdfm')
    #if gdat.typeexpr == 'chan':
    #    listnameback.append('part')
    setp_varb(gdat, 'listnameback', valu=listnameback)
        
    defn_tdim(gdat)
    
    gdat.numbdeflsubhplot = 2
    #gdat.refr.colr = 'mediumseagreen'
    #gdat.fitt.colr = 'deepskyblue'

    if gdat.factpriodoff is None:
        gdat.factpriodoff = 1.
        
    # input data
    if gdat.typedata == 'inpt':
        path = gdat.pathinpt + gdat.strgexprsbrt
        gdat.sbrtdata = astropy.io.fits.getdata(path)
            
        if gdat.typepixl == 'heal' or gdat.typepixl == 'cart' and gdat.boolforccart:
            if gdat.sbrtdata.ndim != 3:
                raise Exception('exprsbrtdata should be a 3D numpy np.array if pixelization is HealPix.')
        else:
            if gdat.sbrtdata.ndim != 4:
                raise Exception('exprsbrtdata should be a 4D numpy np.array if pixelization is Cartesian.')
        
        if gdat.typepixl == 'cart' and not gdat.boolforccart:
            gdat.sbrtdata = gdat.sbrtdata.reshape((gdat.sbrtdata.shape[0], -1, gdat.sbrtdata.shape[3]))
                    
        gdat.numbenerfull = gdat.sbrtdata.shape[0]
        if gdat.typepixl == 'heal':
            gdat.numbpixlfull = gdat.sbrtdata.shape[1]
        elif gdat.boolforccart:
            gdat.numbpixlfull = gdat.numbsidecart**2
        else:
            gdat.numbpixlfull = gdat.sbrtdata.shape[1] * gdat.sbrtdata.shape[2]
        gdat.numbdqltfull = gdat.sbrtdata.shape[2]
        
        if gdat.typepixl == 'heal':
            # Cartesian re-projection grid used only for visualization of HEALPix-pixelized data.
            gdat.numbsidecart = 100
            gdat.numbsidecarthalf = int(gdat.numbsidecart / 2)
            gdat.numbsideheal = int(np.sqrt(gdat.numbpixlfull / 12))
    
    if gdat.strgexpo is None:
        if gdat.typeexpr == 'ferm':
            gdat.strgexpo = 'expofermrec8pntsigal0256.fits'
    
    if gdat.typeexpo is None:
        if gdat.typeexpr == 'ferm':
            gdat.typeexpo = 'file'
        else:
            gdat.typeexpo = 'cons'
    
    print('strgexpo') 
    print(strgexpo)
    
    ## generative model
    # the factor to convert radians (i.e., internal angular unit of PCAT) to the angular unit that will be used in the output (i.e., plots and tables)
    if gdat.anglfact is None:
        if gdat.typeexpr == 'ferm':
            gdat.anglfact = 180. / np.pi
        if gdat.typeexpr == 'tess':
            gdat.anglfact = 60 * 180. / np.pi
        if gdat.typeexpr == 'sdss' or gdat.typeexpr == 'chan' or gdat.typeexpr.startswith('HST'):
            gdat.anglfact = arcseconds_per_radian()
        if gdat.typeexpr in ['fire', 'sche', 'gmix']:
            gdat.anglfact = 1.
    
    if gdat.numbsidecart is not None and gdat.typepixl == 'cart' and not gdat.boolforccart and isinstance(strgexpo, str):
        raise Exception('numbsidecart argument should not be provided when strgexpo is a file name and pixelization is Cartesian.')
                
    if gdat.typepixl == 'heal' or gdat.typepixl == 'cart' and gdat.boolforccart:
        if gdat.numbsidecart is None:
            gdat.numbsidecart = 100
    
    # exposure time
    gdat.boolcorrexpo = gdat.expo is not None
    if gdat.typeexpo == 'cons':
        valueexpo = float(gdat.strgexpo) if isinstance(gdat.strgexpo, (int, float, np.number)) else 1.
        if gdat.typedata == 'simu':
            if gdat.numbsidecart is None:
                gdat.numbsidecart = 100
        if gdat.typedata == 'simu':
            if gdat.typepixl == 'heal':
                gdat.expo = np.full((gdat.numbenerfull, gdat.numbpixlfull, gdat.numbdqltfull), valueexpo)
            if gdat.typepixl == 'cart':
                gdat.expo = np.full((gdat.numbenerfull, gdat.numbsidecart**2, gdat.numbdqltfull), valueexpo)
                if gdat.typeexpr.startswith('HST') and valueexpo == 1.:
                    gdat.expo *= 420. # [seconds]

        if gdat.typedata == 'inpt':
            gdat.expo = np.full((gdat.numbenerfull, gdat.numbpixlfull, gdat.numbdqltfull), valueexpo)
    if gdat.typeexpo == 'file':
        path = gdat.pathinpt + gdat.strgexpo
        if gdat.typeverb > 0:
            print('Reading %s...' % path)
        gdat.expo = astropy.io.fits.getdata(path)
        
        if gdat.typepixl == 'cart':
            gdat.expo = gdat.expo.reshape((gdat.expo.shape[0], -1, gdat.expo.shape[-1]))
    
        if gdat.numbsidecart is None:
            # Multi-region exposure files are not supported; the Cartesian grid size is inferred from region 0.
            if np.sqrt(gdat.expo.shape[1]) % 1. != 0.:
                raise Exception('')
            gdat.numbsidecart = int(np.sqrt(gdat.expo.shape[1]))
    
    if gdat.typedata == 'simu':
        if gdat.typepixl == 'cart':
            gdat.numbpixlfull = gdat.numbsidecart**2
        if gdat.typepixl == 'heal':
            gdat.numbpixlfull = 12 * gdat.numbsideheal**2
        
   
    # Boolean flag to indicate binning in space
    gdat.boolbindspat = gdat.numbpixlfull != 1
    if not gdat.boolbindspat:
        gdat.apix = 1.
        gdat.numbpixlcart = 1

    print('gdat.boolbindspat')
    print(gdat.boolbindspat)
    
    if gdat.boolcorrexpo and np.amin(gdat.expo) == np.amax(gdat.expo) and not isinstance(gdat.strgexpo, float):
        raise Exception('Bad input exposure map.')
    
    if gdat.boolbindspat:
        if gdat.typepixl == 'cart' and isinstance(gdat.strgexpo, float) and gdat.typedata == 'inpt':
            if np.sqrt(gdat.sbrtdata.shape[1]) % 1. != 0.:
                raise Exception('')
            gdat.numbsidecart = int(np.sqrt(gdat.sbrtdata.shape[1]))
        
        gdat.numbsidecarthalf = int(gdat.numbsidecart / 2)

        if gdat.typepixl == 'cart':
            gdat.numbpixlcart = gdat.numbsidecart**2
    
        ### spatial extent of the data
        if gdat.maxmgangdata is None:
            if gdat.typeexpr == 'chan':
                gdat.maxmgangdata = 0.492 / gdat.anglfact * gdat.numbsidecarthalf
            if gdat.typeexpr == 'sdss':
                gdat.maxmgangdata = 0.396 / gdat.anglfact * gdat.numbsidecarthalf
            if gdat.typeexpr == 'ferm':
                gdat.maxmgangdata = 15. / gdat.anglfact
            if gdat.typeexpr == 'tess':
                gdat.maxmgangdata = 20. / gdat.anglfact
            if gdat.typeexpr.startswith('HST_WFC3'):
                gdat.maxmgangdata = 2. / gdat.anglfact
            if gdat.typeexpr == 'gmix':
                gdat.maxmgangdata = 1. / gdat.anglfact
        
        print('gdat.numbsidecart')
        print(gdat.numbsidecart)
        print('gdat.maxmgangdata')
        print(gdat.maxmgangdata)
    
        # pixelization
        if gdat.typepixl == 'cart':
            if gdat.typeexpr == 'chan':
                gdat.sizepixl = 0.492  # [arcsec]
            if gdat.typeexpr == 'sdss':
                gdat.sizepixl = 0.396  # [arcsec]
            if gdat.typeexpr in ['ferm', 'gmix']:
                gdat.sizepixl = 2. * gdat.maxmgangdata / gdat.numbsidecart
            if gdat.typeexpr == 'HST_WFC3_UVIS':
                gdat.sizepixl = 0.04 # [arcsec]
            if gdat.typeexpr == 'HST_WFC3_IR':
                gdat.sizepixl = 0.13 # [arcsec]
            gdat.apix = gdat.sizepixl**2
        if gdat.typepixl == 'heal':
            temp, temp, temp, gdat.apix = tdpy.retr_healgrid(gdat.numbsideheal)
            gdat.sizepixl = np.sqrt(gdat.apix)
    
    # factor by which to multiply the y axis limits of the surface brightness plot
    if gdat.numbpixlfull == 1:
        gdat.factylimtbrt = [1e-4, 1e7]
    else:
        gdat.factylimtbrt = [1e-4, 1e3]

    # grid
    gdat.minmxposdata = -gdat.maxmgangdata
    gdat.maxmxposdata = gdat.maxmgangdata
    gdat.minmyposdata = -gdat.maxmgangdata
    gdat.maxmyposdata = gdat.maxmgangdata
    
    if gdat.typepixl == 'cart' and gdat.boolforccart:
        if gdat.typedata == 'inpt':
            sbrtdatatemp = np.empty((gdat.numbenerfull, gdat.numbpixlfull, gdat.numbdqltfull))
            for i in gdat.indxenerfull:
                for m in gdat.indxdqltfull:
                    sbrtdatatemp[i, :, m] = tdpy.retr_cart(gdat.sbrtdata[i, :, m], \
                                                    numbsidexpos=gdat.numbsidecart, numbsideypos=gdat.numbsidecart, \
                                                    minmxpos=gdat.anglfact*gdat.minmxposdata, maxmxpos=gdat.anglfact*gdat.maxmxposdata, \
                                                    minmypos=gdat.anglfact*gdat.minmyposdata, maxmypos=gdat.anglfact*gdat.maxmyposdata).flatten()
            gdat.sbrtdata = sbrtdatatemp

        if gdat.boolcorrexpo:
            expotemp = np.empty((gdat.numbenerfull, gdat.numbpixlfull, gdat.numbdqltfull))
            for i in gdat.indxenerfull:
                for m in gdat.indxdqltfull:
                    expotemp[i, :, m] = tdpy.retr_cart(gdat.expo[i, :, m], \
                                                    numbsidexpos=gdat.numbsidecart, numbsideypos=gdat.numbsidecart, \
                                                    minmxpos=gdat.anglfact*gdat.minmxposdata, maxmxpos=gdat.anglfact*gdat.maxmxposdata, \
                                                    minmypos=gdat.anglfact*gdat.minmyposdata, maxmypos=gdat.anglfact*gdat.maxmyposdata).flatten()
            gdat.expo = expotemp
    
    gdat.sdenunit = 'degr'

    gdat.factergskevv = 1.6e-9
    if gdat.typeexpr == 'ferm':
        gdat.listspecconvunit = [['en02', 'gevv']]
    if gdat.typeexpr == 'chan':
        gdat.listspecconvunit = [['en00', 'kevv'], ['en02', 'kevv'], ['en02', 'ergs'], ['en03', 'ergs', '0520', 0.5,  2.], \
                                                                                       ['en03', 'ergs', '0210',  2., 10.], \
                                                                                       ['en03', 'ergs', '0510', 0.5, 10.], \
                                                                                       ['en03', 'ergs', '0208',  2.,  8.], \
                                                                                       ['en03', 'ergs', '0508', 0.5,  8.], \
                                                                                       ['en03', 'ergs', '0207',  2.,  7.], \
                                                                                       ['en03', 'ergs', '0507', 0.5,  7.]]
    if gdat.typeexpr == 'sdss':
        gdat.listspecconvunit = []
    if gdat.typeexpr.startswith('HST_WFC3'):
        gdat.listspecconvunit = [['en03', 'ergs']]
    if gdat.typeexpr == 'fire':
        gdat.listspecconvunit = [['en00', 'imum']]

    if gdat.typeexpr == 'ferm' or gdat.typeexpr == 'chan' or gdat.typeexpr == 'fire':
        gdat.enerdiff = True
    if gdat.typeexpr.startswith('HST_WFC3') or gdat.typeexpr == 'gmix' or gdat.typeexpr == 'tess':
        gdat.enerdiff = False
    
    if gdat.indxenerincl is None:
        
        # default
        if gdat.boolbinsener:
            gdat.indxenerincl = np.arange(gdat.blimpara.enerfull.size - 1)
        
        if gdat.typeexpr == 'ferm':
            if gdat.anlytype[4:8] == 'pnts':
                gdat.indxenerincl = np.arange(3)
            if gdat.anlytype[4:8] == 'back':
                gdat.indxenerincl = np.arange(30)
        if gdat.typeexpr == 'chan':
            if gdat.anlytype.startswith('home'):
                gdat.indxenerincl = np.arange(5)
            if gdat.anlytype.startswith('extr'):
                gdat.indxenerincl = np.arange(2)
        if gdat.typeexpr.startswith('HST_WFC3'):
            gdat.indxenerincl = np.array([0])
        if gdat.typeexpr == 'gmix':
            gdat.indxenerincl = np.array([0])
    
    if gdat.indxenerincl is None:
        gdat.numbener = 1
    else:
        gdat.numbener = gdat.indxenerincl.size
    gdat.indxener = np.arange(gdat.numbener, dtype=int)
    
    if gdat.indxenerincl is None:
        gdat.indxenerincl = gdat.indxener
    
    if gdat.boolbinsener:
        gdat.indxenerinclbins = np.empty(gdat.numbener+1, dtype=int)
        gdat.indxenerinclbins[0:-1] = gdat.indxenerincl
        gdat.indxenerinclbins[-1] = gdat.indxenerincl[-1] + 1
        gdat.indxenerpivt = 0
        gdat.numbenerplot = 100
        gdat.strgener = [gdat.strgenerfull[k] for k in gdat.indxenerincl]
        gdat.blimpara.ener = gdat.blimpara.enerfull[gdat.indxenerinclbins]
        gdat.bctrpara.ener = np.sqrt(gdat.blimpara.ener[1:] * gdat.blimpara.ener[:-1])
        gdat.deltener = gdat.blimpara.ener[1:] - gdat.blimpara.ener[:-1]
        gdat.minmener = gdat.blimpara.ener[0]
        gdat.maxmener = gdat.blimpara.ener[-1]
        setp_varb(gdat, 'ener')

        gdat.limtener = [np.amin(gdat.blimpara.ener), np.amax(gdat.blimpara.ener)] 
    if gdat.boolbinsener: 
        if gdat.numbener > 1:
            gdat.enerpivt = gdat.bctrpara.ener[gdat.indxenerpivt]
        # energy bin indices other than that of the pivot bin
        gdat.indxenerinde = np.setdiff1d(gdat.indxener, gdat.indxenerpivt)
    
        if gdat.typeexpr == 'chan':
            gdat.edis = 0.3 * np.sqrt(gdat.blimpara.ener) / 2.35
            gdat.edisintp = sp.interpolate.interp1d(gdat.blimpara.ener, gdat.edis, fill_value='extrapolate')
        else:
            gdat.edis = None
            gdat.edisintp = None

    for strgmodl in gdat.liststrgmodl:
        gmod = getattr(gdat, strgmodl)

        if not hasattr(gmod, 'indxback') or gmod.indxback is None:
            gmod.indxback = np.arange(len(getattr(gmod, 'listnameback', [])), dtype=int)
    
        setp_varb(gdat, 'cntpmodl', labl=['$C_{M}$', ''], scal='asnh', strgmodl=strgmodl)
        
        if isinstance(gmod.maxmpara, dict):
            raise Exception('')

        for strgstat in ['this', 'next']:
            setattr(gmod, strgstat, tdpy.gdatstrt())
        
        # number of elements
        if strgmodl == 'true':
            for l in gmod.indxpopl:
                name = 'numbelempop%d' % l
                numbelem = int(getattr(gdat, 'true' + name, 2))
                maxmnumbelem = max(numbelem, int(getattr(gdat, 'truemaxm' + name, 3)))
                setp_varb(gdat, 'numbelem', minm=0, maxm=maxmnumbelem, labl=['N', ''], scal='drct', valu=numbelem, popl=l, strgmodl=strgmodl, strgstat='this')
                setattr(gmod.this, name, numbelem)
                setattr(gmod.maxmpara, name, maxmnumbelem)
        if strgmodl == 'fitt':
            minmnumbelemfitt = int(getattr(gdat, 'fittminmnumbelem', getattr(gdat, 'fittminmnumbelempop0', 0)))
            maxmnumbelemfitt = int(getattr(gdat, 'fittmaxmnumbelem', getattr(gdat, 'fittmaxmnumbelempop0', 3)))
            if maxmnumbelemfitt < minmnumbelemfitt:
                maxmnumbelemfitt = minmnumbelemfitt
            setp_varb(gdat, 'numbelem', minm=minmnumbelemfitt, maxm=maxmnumbelemfitt, labl=['N', ''], scal='drct', popl='full', strgmodl=strgmodl)
            # Keep per-population bounds in sync with explicit fit controls,
            # since downstream pathways often read numbelempop%d directly.
            for l in gmod.indxpopl:
                setattr(gmod.minmpara, 'numbelempop%d' % l, minmnumbelemfitt)
                setattr(gmod.maxmpara, 'numbelempop%d' % l, maxmnumbelemfitt)
                name = 'numbelempop%d' % l
                if hasattr(gmod.this, name):
                    valu = int(np.rint(getattr(gmod.this, name)))
                    valu = max(minmnumbelemfitt, min(maxmnumbelemfitt, valu))
                    setattr(gmod.this, name, valu)
        
        # total number of elements summed over populations
        setp_varb(gdat, 'numbelemtotl', maxm=10, labl=['$N_{tot}$', ''], scal='drct', strgmodl=strgmodl)

        ## hyperparameters
        setp_varb(gdat, 'typemodltran', valu='drct', strgmodl=strgmodl)
        
        if gmod.typemodltran == 'pois':
            setp_varb(gdat, 'meanelem', minm=0.1, maxm=1000., scal='logt', popl='full', strgmodl=strgmodl)
    
        #### boolean flag background
        if gdat.typeexpr == 'chan':
            if gdat.numbpixlfull == 1:
                boolspecback = [True, True]
            else:
                boolspecback = [False, False]
        else:
            boolspecback = [False for k in gmod.indxback]
        setp_varb(gdat, 'boolspecback', valu=boolspecback, strgmodl=strgmodl)
    
        # type of the spatial extent of the model evaluation due to elements
        typeelemspateval = [[] for l in gmod.indxpopl]
        for l in gmod.indxpopl:
            # these  element types slow down execution!
            if gmod.typeelem[l] == 'lens' or gmod.typeelem[l].startswith('lghtline') or gmod.typeelem[l] == 'clusvari' or gmod.typeelem[l] == 'lghtgausbgrd':
                typeelemspateval[l] = 'full'
            else:
                typeelemspateval[l] = 'locl'
        setp_varb(gdat, 'typeelemspateval', valu=typeelemspateval, strgmodl=strgmodl)
        
        # spatial distribution type
        typespatdist = [[] for l in gmod.indxpopl]
        for l in gmod.indxpopl:
            typespatdist[l] = 'unif'
        setp_varb(gdat, 'typespatdist', valu=typespatdist, strgmodl=strgmodl)
        
        # flux distribution type
        typeprioflux = [[] for l in gmod.indxpopl]
        for l in gmod.indxpopl:
            # Default assumption for any 'lght*' population; callers can override per population via the typeprioflux argument.
            if gmod.typeelem[l].startswith('lght'):
                typeprioflux[l] = 'powr'
            else:
                typeprioflux[l] = None
        setp_varb(gdat, 'typeprioflux', valu=typeprioflux, strgmodl=strgmodl)
    
    # name of the experiment
    if gdat.strgexprname is None:
        if gdat.typeexpr == 'chan':
            gdat.strgexprname = 'Chandra'
        if gdat.typeexpr == 'ferm':
            gdat.strgexprname = 'Fermi-LAT'
        if gdat.typeexpr.startswith('HST_WFC3'):
            gdat.strgexprname = 'HST'
        if gdat.typeexpr == 'sche':
            gdat.strgexprname = 'XXXXX'
        if gdat.typeexpr == 'gmix':
            gdat.strgexprname = 'TGAS-RAVE'
    
    if gdat.lablgangunit is None:
        if gdat.typeexpr == 'ferm':
            gdat.lablgangunit = '$^o$'
        if gdat.typeexpr == 'gmix':
            gdat.lablgangunit = ''
        if gdat.typeexpr == 'sdss' or gdat.typeexpr == 'chan' or gdat.typeexpr.startswith('HST'):
            gdat.lablgangunit = r'$^{\prime\prime}$'
    if not hasattr(gdat, 'lablgangunit') or gdat.lablgangunit is None:
        gdat.lablgangunit = ''
    
    if gdat.lablxpos is None:
        if gdat.typeexpr == 'gmix':
            gdat.lablxpos = r'L_{z}'
        else:
            if gdat.typeexpr == 'ferm' and gdat.xposcntr == 0 and gdat.yposcntr == 0:
                gdat.lablxpos = r'l'
            else:
                gdat.lablxpos = r'\theta_1'
    if gdat.lablypos is None:
        if gdat.typeexpr == 'gmix':
            gdat.lablypos = r'E_k'
        else:
            if gdat.typeexpr == 'ferm' and gdat.xposcntr == 0 and gdat.yposcntr == 0:
                gdat.lablypos = r'b'
            else:
                gdat.lablypos = r'\theta_2'

    if gdat.strgenerunit is None:
        if gdat.typeexpr == 'ferm':
            gdat.strgenerunit = 'GeV'
            gdat.nameenerunit = 'gevv'
        if gdat.typeexpr == 'chan':
            gdat.strgenerunit = 'keV'
            gdat.nameenerunit = 'kevv'
        if gdat.typeexpr == 'gmix':
            gdat.strgenerunit = ''
            gdat.nameenerunit = ''
        if gdat.typeexpr.startswith('HST_WFC3'):
            gdat.strgenerunit = 'erg'
            gdat.nameenerunit = 'ergs'
        if gdat.typeexpr == 'fire':
            gdat.strgenerunit = r'$\mu$ m$^{-1}$'
            gdat.nameenerunit = 'imum'

    if gdat.nameexpr is None:
        if gdat.typeexpr == 'ferm':
            gdat.nameexpr = 'Fermi-LAT'
        if gdat.typeexpr == 'sdss':
            gdat.nameexpr = 'SDSS'
        if gdat.typeexpr == 'chan':
            gdat.nameexpr = 'Chandra'
        if gdat.typeexpr.startswith('HST_WFC3'):
            gdat.nameexpr = 'HST'
        if gdat.typeexpr == 'gaia':
            gdat.nameexpr = 'Gaia'
    
    ## Lensing
    if gdat.radispmr is None:
        if gdat.typeexpr == 'ferm':
            gdat.radispmr = 0.6 / gdat.anglfact
        if gdat.typeexpr.startswith('HST_WFC3'):
            gdat.radispmr = 0.15 / gdat.anglfact
        if gdat.typeexpr == 'tess':
            gdat.radispmr = 1. / gdat.anglfact
        if gdat.typeexpr == 'chan':
            if gdat.anlytype == 'spec':
                gdat.radispmr = 0.1
            else:
                gdat.radispmr = 0.2 / gdat.anglfact
        if gdat.typeexpr == 'sdss':
            gdat.radispmr = 0.5 / gdat.anglfact
        if gdat.typeexpr == 'gmix':
            gdat.radispmr = 0.2
        if gdat.typeexpr == 'fire':
            # blended lines are closer than the narrowest allowed line width, 0.1 of the geometric-mean energy
            gdat.radispmr = 0.1 * np.sqrt(gdat.limtener[0] * gdat.limtener[1])
    
    print('gdat.radispmr')
    print(gdat.radispmr)

    if gdat.anglassc is None and gdat.radispmr is not None:
        gdat.anglassc = 5. * gdat.radispmr
    
    print('gdat.anglassc')
    print(gdat.anglassc)

    for strgmodl in gdat.liststrgmodl:
        gmod = getattr(gdat, strgmodl)
    
        if gdat.boolbindspat:
            if gdat.typeexpr == 'chan' or gdat.typeexpr == 'sdss':
                numbpsfpform = 0
                gmod.numbpsfptotl = 0
            if gdat.typeexpr == 'chan':
                retr_psfpchan(gdat, gmod)
            if gdat.typeexpr == 'ferm':
                if not hasattr(gmod, 'psfpexpr') or not hasattr(gdat, 'fermscalfact'):
                    tdpy.retr_psfpferm(gdat, gmod)
            if gdat.typeexpr == 'sdss':
                retr_psfpsdss(gdat, gmod)
            if gdat.typeexpr.startswith('HST_WFC3'):
                retr_psfphubb(gdat, gmod)
            if gdat.typeexpr == 'tess':
                retr_psfptess(gmod)
            if gdat.typeexpr == 'gmix':
                retr_psfpsdyn(gmod)

    for strgmodl in gdat.liststrgmodl:
        setp_modlemis_init(gdat, strgmodl=strgmodl)
    

    # model evaluation approximation error tolerance in units of the fraction of the lowest PS flux
    if gdat.specfraceval is None:
        if gdat.typeexpr == 'ferm':
            gdat.specfraceval = 0.5
        else:
            gdat.specfraceval = 0.1

    if not hasattr(gdat.blimpara, 'xposcart') or not hasattr(gdat.bctrpara, 'xposcart'):
        if not hasattr(gdat, 'maxmgangdata') or gdat.maxmgangdata is None:
            gdat.maxmgangdata = 1.
        if not hasattr(gdat, 'numbsidecart') or gdat.numbsidecart is None:
            gdat.numbsidecart = int(np.sqrt(max(getattr(gdat, 'numbpixl', 1), 1)))
        if not hasattr(gdat, 'minmxposdata'):
            gdat.minmxposdata = -gdat.maxmgangdata
        if not hasattr(gdat, 'maxmxposdata'):
            gdat.maxmxposdata = gdat.maxmgangdata
        if not hasattr(gdat, 'minmyposdata'):
            gdat.minmyposdata = -gdat.maxmgangdata
        if not hasattr(gdat, 'maxmyposdata'):
            gdat.maxmyposdata = gdat.maxmgangdata
        gdat.blimpara.xposcart = np.linspace(gdat.minmxposdata, gdat.maxmxposdata, gdat.numbsidecart + 1)
        gdat.blimpara.yposcart = np.linspace(gdat.minmyposdata, gdat.maxmyposdata, gdat.numbsidecart + 1)
        gdat.bctrpara.xposcart = (gdat.blimpara.xposcart[0:-1] + gdat.blimpara.xposcart[1:]) / 2.
        gdat.bctrpara.yposcart = (gdat.blimpara.yposcart[0:-1] + gdat.blimpara.yposcart[1:]) / 2.
    
    # reference elements
    gdat.numbrefr = 0
    if gdat.typedata == 'simu':
        gdat.numbrefr = gmod.numbpopl
    if gdat.typedata == 'inpt':
        if gdat.typeexpr == 'ferm':
            gdat.numbrefr = 2
        if gdat.typeexpr == 'chan':
            gdat.numbrefr = 2
    print('gdat.numbrefr')
    print(gdat.numbrefr)

    gdat.indxrefr = np.arange(gdat.numbrefr)
    # Boolean flag indicating whether each reference catalogs will be associated with the model catalog
    if gdat.boolasscrefr is None:
        gdat.boolasscrefr = [True for q in gdat.indxrefr]
    
    gdat.listnamerefr = [] 
    gdat.refr.nameparagenrelemampl = [[] for q in gdat.indxrefr]
    gdat.refr.namepara.elem = [[] for q in gdat.indxrefr]
    gdat.refr.namepara.elemodim = [[] for q in gdat.indxrefr]
    gdat.boolinforefr = False
    gdat.listpathwcss = []
    
    gdat.numbpixlxposshft = []
    gdat.numbpixlyposshft = []
    gdat.refrindxpoplassc = [[] for q in gdat.indxrefr] 
    
    # colors used to distinguish populations in plots; cycle through a colormap for more than 3 populations
    numbcolrelem = max(gmod.numbpopl, 3)
    if gdat.typedata == 'simu':
        gdat.true.colrelem = ['darkgreen', 'olivedrab', 'mediumspringgreen'][:3] + \
                              [plt.get_cmap('Greens')(k / numbcolrelem) for k in range(3, numbcolrelem)]
    gdat.fitt.colrelem = ['royalblue', 'dodgerblue', 'navy'][:3] + \
                              [plt.get_cmap('Blues')(k / numbcolrelem) for k in range(3, numbcolrelem)]
    if gdat.typedata == 'simu':
        gdat.boolinforefr = True
        gdat.listnamerefr = ['moc%d' % l for l in gmod.indxpopl] 
        gdat.indxrefr = np.arange(gdat.numbrefr)
    if gdat.typedata == 'inpt':
        if gdat.typeexpr == 'ferm':
            gdat.boolinforefr = True
            retr_refrferminit(gdat)
            for q in gdat.indxrefr:
                gdat.refrindxpoplassc[q] = gmod.indxpopl
        if gdat.typeexpr == 'chan':
            gdat.boolinforefr = True
            retr_refrchaninit(gdat)
            for q in gdat.indxrefr:
                gdat.refrindxpoplassc[q] = gmod.indxpopl
        
        for q in gdat.indxrefr:
            if 'xpos' in gdat.refr.namepara.elem[q] and 'ypos' in gdat.refr.namepara.elem[q]:
                gdat.refr.namepara.elem[q] += ['gang', 'aang']
            for strgfeat in gdat.refr.namepara.elem[q]:
                setattr(gdat.refr, strgfeat, [[] for q in gdat.indxrefr])
        
        if gdat.typeexpr == 'ferm':
            retr_refrfermfinl(gdat)
        if gdat.typeexpr == 'chan':
            retr_refrchanfinl(gdat)
    
    if gdat.typeexpr.startswith('HST_WFC3'):
        boollenshost = getattr(gdat.fitt, 'boollenshost', True)
    else:
        boollenshost = False
    setp_varb(gdat, 'boollenshost', valu=boollenshost)
  
    ## Boolean flag to turn on deflection due to elements
    if gdat.typeexpr.startswith('HST_WFC3'):
        boollenssubh = True
    else:
        boollenssubh = False
    setp_varb(gdat, 'boollenssubh', valu=boollenssubh)
  
    if gdat.typeexpr.startswith('HST_WFC3'):
        boollens = True
    else:
        boollens = False
    setp_varb(gdat, 'boollens', valu=boollens)
  
    if gdat.typeexpr.startswith('HST_WFC3'):
        boolemishost = getattr(gdat.fitt, 'boolemishost', True)
    else:
        boolemishost = False
    setp_varb(gdat, 'boolemishost', valu=boolemishost)
  
    for strgmodl in gdat.liststrgmodl:
        
        gmod = getattr(gdat, strgmodl)

        if not hasattr(gmod, 'indxback') or gmod.indxback is None:
            gmod.indxback = np.arange(len(gmod.listnameback), dtype=int)

        ## names of the variables for which cumulative posteriors will be plotted
        if gmod.boollenssubh:
            gmod.listnamevarbcpct = ['convelem']
        else:
            gmod.listnamevarbcpct = []
    
    # the adis in the file is kpc
    pathadis = gdat.pathdata + 'inpt/adis.h5'
    if os.path.isfile(pathadis):
        fileh5py = open_h5_narr(pathadis, 'r')

        gdat.redsintp = fileh5py['reds'][()]
        gdat.adisintp = fileh5py['adis'][()] * 1e6 # [pc]

        gdat.adisobjt = sp.interpolate.interp1d(gdat.redsintp, gdat.adisintp, fill_value='extrapolate')

        gdat.redsfromdlosobjt = sp.interpolate.interp1d(gdat.adisintp * gdat.redsintp, gdat.redsintp, fill_value='extrapolate')
        fileh5py.close()
    else:
        print('Reading %s... skipped; using a built-in fallback distance table.' % pathadis)
        gdat.redsintp = np.array([0.1, 2.0])
        gdat.adisintp = np.array([1.0e6, 2.5e6])
        gdat.adisobjt = sp.interpolate.interp1d(gdat.redsintp, gdat.adisintp, fill_value='extrapolate')
        gdat.redsfromdlosobjt = sp.interpolate.interp1d(gdat.adisintp * gdat.redsintp, gdat.redsintp, fill_value='extrapolate')
    
    #setp_varb(gdat, 'xpos', minm=-10., maxm=10., labl=['$l$', ''])
    
    for strgmodl in gdat.liststrgmodl:
        
        gmod = getattr(gdat, strgmodl)

        if strgmodl == 'fitt':
            minmnumbelemfitt = int(getattr(gdat, 'fittminmnumbelem', getattr(gdat, 'fittminmnumbelempop0', getattr(gdat, 'minmnumbelempop0', 0))))
            maxmnumbelemfitt = int(getattr(gdat, 'fittmaxmnumbelem', getattr(gdat, 'fittmaxmnumbelempop0', getattr(gdat, 'maxmnumbelempop0', 3))))
            if maxmnumbelemfitt < minmnumbelemfitt:
                maxmnumbelemfitt = minmnumbelemfitt
            for l in gmod.indxpopl:
                setattr(gmod.minmpara, 'numbelempop%d' % l, minmnumbelemfitt)
                setattr(gmod.maxmpara, 'numbelempop%d' % l, maxmnumbelemfitt)
        elif strgmodl == 'true':
            for l in gmod.indxpopl:
                name = 'numbelempop%d' % l
                numbelem = int(getattr(gdat, 'true' + name, 2))
                maxmnumbelem = max(numbelem, int(getattr(gdat, 'truemaxm' + name, 3)))
                setattr(gmod.this, name, numbelem)
                setattr(gmod.maxmpara, name, maxmnumbelem)
        
        ## group the maximum number of elements for each population into an array 'temp' this repeats the generic process and need to be removed
        gmod.minmpara.numbelem = np.empty(gmod.numbpopl, dtype=int)
        gmod.maxmpara.numbelem = np.zeros(gmod.numbpopl, dtype=int)
        for l in gmod.indxpopl:
            gmod.minmpara.numbelem[l] = getattr(gmod.minmpara, 'numbelempop%d' % l)
            gmod.maxmpara.numbelem[l] = getattr(gmod.maxmpara, 'numbelempop%d' % l)
    
    # builds the fitting model, and the true model for simulated data
    setp_modlemis_finl(gdat, strgmodl='true' if gdat.typedata == 'simu' else 'fitt')
            
    for strgmodl in gdat.liststrgmodl:
        
        gmod = getattr(gdat, strgmodl)
        
        if gdat.typeexpr.startswith('HST_WFC3'):
            minm = 0.1
            maxm = 10.
            
            setp_varb(gdat, 'defs', minm=minm, maxm=maxm, scal='powr', labl=[r'$\alpha$', ''], strgmodl=strgmodl)
            setp_varb(gdat, 'mcut', minm=minm, maxm=maxm, scal='powr', labl=[r'$m_c$', ''], strgmodl=strgmodl)
            setp_varb(gdat, 'asca', minm=minm, maxm=maxm, scal='self', labl=[r'$\theta_s$', ''], strgmodl=strgmodl)
            setp_varb(gdat, 'acut', minm=minm, maxm=maxm, scal='self', labl=[r'$\theta_c$', ''], strgmodl=strgmodl)
            setp_varb(gdat, 'rele', minm=minm, maxm=maxm, scal='self', labl=[r'$R$', ''], strgmodl=strgmodl)
            ## distance to the source
            setp_varb(gdat, 'distsour', minm=minm, maxm=maxm, scal='powr', labl=[r'$\delta \theta_S$', ''], strgmodl=strgmodl)
            ## relevance
            #setp_varb(gdat, 'rele', minm=minm, maxm=maxm, scal='powr', labl=['$R_{%d}$', ''], strgmodl=strgmodl)
            
            # fields defined on a specific grid
            ## total deflection
            setp_varb(gdat, 'defl', minm=gdat.maxmgangdata/1e4, maxm=gdat.maxmgangdata, numbbins=10, scal='powr', labl=[r'$\alpha$', ''], strgmodl=strgmodl)
            ## subhalo deflection
            setp_varb(gdat, 'deflsubh', minm=gdat.maxmgangdata/1e4, maxm=gdat.maxmgangdata, numbbins=10, scal='powr', labl=[r'$\alpha_s$', ''], strgmodl=strgmodl)
            ## deflection profile of an individual subhalo
            setp_varb(gdat, 'deflprof', minm=minm, maxm=maxm, scal='powr', labl=[r'$\alpha(r)$', ''], strgmodl=strgmodl)
            
            for l in gmod.indxpopl:
                setp_varb(gdat, 'defs', minm=minm, maxm=maxm, scal='powr', labl=[r'$\alpha$', ''], popl=l, strgmodl=strgmodl)
                setp_varb(gdat, 'defs', minm=minm, maxm=maxm, scal='powr', labl=[r'$\alpha$', ''], popl=l, iele='full', strgmodl=strgmodl)
        
                setp_varb(gdat, 'asca', minm=minm, maxm=maxm, scal='self', labl=['$\theta_s$', ''], popl=l, strgmodl=strgmodl)
                setp_varb(gdat, 'asca', minm=minm, maxm=maxm, scal='self', labl=['$\theta_s$', ''], popl=l, iele='full', strgmodl=strgmodl)
        
                setp_varb(gdat, 'acut', minm=minm, maxm=maxm, scal='self', labl=['$\theta_c$', ''], popl=l, strgmodl=strgmodl)
                setp_varb(gdat, 'acut', minm=minm, maxm=maxm, scal='self', labl=['$\theta_c$', ''], popl=l, iele='full', strgmodl=strgmodl)
        
                setp_varb(gdat, 'mcut', minm=minm, maxm=maxm, scal='powr', labl=['$m_c$', ''], popl=l, strgmodl=strgmodl)
                setp_varb(gdat, 'mcut', minm=minm, maxm=maxm, scal='powr', labl=['$m_c$', ''], popl=l, strgmodl=strgmodl, iele='full')
        
                setp_varb(gdat, 'rele', minm=minm, maxm=maxm, scal='powr', labl=['$R_{%d}$' % l, ''], popl=l, strgmodl=strgmodl)
                setp_varb(gdat, 'rele', minm=minm, maxm=maxm, scal='powr', labl=['$R_{%d}$' % l, ''], popl=l, strgmodl=strgmodl, iele='full')
        
                setp_varb(gdat, 'deflprof', minm=minm, maxm=maxm, scal='powr', labl=[r'$\alpha_{%d}(r)$' % l, ''], popl=l, strgmodl=strgmodl)
                setp_varb(gdat, 'deflprof', minm=minm, maxm=maxm, scal='powr', labl=[r'$\alpha_{%d}(r)$' % l, ''], popl=l, strgmodl=strgmodl, iele='full')
                
                setp_varb(gdat, 'distsour', minm=minm, maxm=maxm, scal='powr', labl=[r'$\delta \theta_S$', ''], popl=l, strgmodl=strgmodl)
                setp_varb(gdat, 'distsour', minm=minm, maxm=maxm, scal='powr', labl=[r'$\delta \theta_S$', ''], popl=l, strgmodl=strgmodl, iele='full')
        
        ### background parameters
        if gdat.typeexpr == 'chan':
            if gdat.anlytype.startswith('extr'):
                meanbacpbac1 = 1.
            else:
                meanbacpbac1 = 70.04
            stdvbacpbac1 = 1e-5 * meanbacpbac1
            setp_varb(gdat, 'bacp', mean=meanbacpbac1, stdv=stdvbacpbac1, back=1, scal='gaus', strgmodl='true')

            if gdat.numbpixlfull == 1:
                setp_varb(gdat, 'bacp', minm=1., maxm=100., back=0)
            else:
                setp_varb(gdat, 'bacp', minm=0.1, maxm=1000., ener='full', back=0)
            if gdat.numbpixlfull == 1:
                bacp = 10.
                setp_varb(gdat, 'bacp', valu=bacp)
            else:
                setp_varb(gdat, 'bacp', valu=170., back=0, ener=0)
                setp_varb(gdat, 'bacp', valu=17.4, back=0, ener=1)
                setp_varb(gdat, 'bacp', valu=27., back=0, ener=2)
                setp_varb(gdat, 'bacp', valu=11.8, back=0, ener=3)
                setp_varb(gdat, 'bacp', valu=101., back=0, ener=4)
        if gdat.typeexpr == 'ferm':
            if 'ferm_bubb' in gdat.strgcnfg:
                setp_varb(gdat, 'bacp', limt=[1e-10, 1e10], ener='full', back='full')
            else:
                # isotropic + unresolved
                setp_varb(gdat, 'bacp', limt=[1e-7, 1e-2], ener=0, back=0)
                setp_varb(gdat, 'bacp', limt=[1e-9, 1e-3], ener=1, back=0)
                setp_varb(gdat, 'bacp', limt=[1e-10, 1e-4], ener=2, back=0)
                # diffuse
                setp_varb(gdat, 'bacp', limt=[1e-6, 1e-2], ener=0, back=1)
                setp_varb(gdat, 'bacp', limt=[1e-7, 1e-3], ener=1, back=1)
                setp_varb(gdat, 'bacp', limt=[1e-8, 1e-4], ener=2, back=1)
                # dark
                setp_varb(gdat, 'bacp', limt=[1e-11, 1e-4], ener=0, back=2)
                setp_varb(gdat, 'bacp', limt=[1e-11, 1e-4], ener=1, back=2)
                setp_varb(gdat, 'bacp', limt=[1e-11, 1e-4], ener=2, back=2)

            setp_varb(gdat, 'bacp', valu=5e-6, ener=0, back=0)
            setp_varb(gdat, 'bacp', valu=5e-6, ener=0, back=0)
            setp_varb(gdat, 'bacp', valu=2e-8, ener=1, back=0)
            setp_varb(gdat, 'bacp', valu=2e-9, ener=2, back=0)
            setp_varb(gdat, 'bacp', valu=1e-5, ener=4, back=0)
            setp_varb(gdat, 'bacp', valu=7e-7, ener=0, back=1)
            setp_varb(gdat, 'bacp', valu=1e-4, ener=0, back=1)
            setp_varb(gdat, 'bacp', valu=1e-5, ener=1, back=1)
            setp_varb(gdat, 'bacp', valu=7e-7, ener=2, back=1)
            setp_varb(gdat, 'bacp', valu=3e-8, ener=4, back=1)

            # Fourier basis
            for strgmodl in gdat.liststrgmodl:
                for c in gmod.indxback:
                    if isinstance(typeback[c], str):
                        if 'bfun' in typeback[c]:
                            setp_varb(gdat, 'bacp', limt=[1e-10, 1e10], ener='full', back=c)

        if gdat.typeexpr.startswith('HST_WFC3'):
            for strgmodltemp in gdat.liststrgmodl:
                setp_varb(gdat, 'bacp', minm=1e0, maxm=1e2, valu=1e1, labl=['$A$', ''], \
                          scal='logt', ener=0, back=0, strgmodl=strgmodltemp, strgstat='this')
        
        if gdat.typeexpr == 'gmix':
            setp_varb(gdat, 'bacp', minm=1e-1, maxm=1e3, valu=1e1, labl=['$A$', ''], scal='logt', ener=0, back=0, strgmodl=strgmodl)
        
        if gdat.typeexpr == 'fire':
            bacp = [1e-1, 1e1]
        
        if gdat.typeexpr == 'tess':
            bacp = [1e-1, 1e1]
            setp_varb(gdat, 'bacp', limt=bacp, ener='full', back=0)
        
        if gdat.typeexpr == 'chan':
            bacp = 1.
            if gdat.numbpixlfull == 1:
                setp_varb(gdat, 'bacp', valu=bacp, back=0)
            else:
                setp_varb(gdat, 'bacp', valu=bacp, ener='full', back=0)

                # particle background
                if gdat.typeexpr == 'chan':
                    bacp = 70.04
                    setp_varb(gdat, 'bacp', valu=bacp, back=1)
                
                #if gdat.typeexpr == 'chan':
                #    if gdat.anlytype == 'spec':
                #        bacp = [1e-8, 1e-6]
                #    else:
                #        bacp = [1e-1, 1e2]
                #    setp_varb(gdat, 'bacp', limt=bacp, back=1)
        

        if gmod.boollens:
            # Single source-plane lensing model; multiple source planes are not supported.
            gmod.indxisfr = np.arange(1)

        ### element parameter boundaries
        #### spatial
        if gdat.boolbindspat:
            if gdat.typeexpr == 'ferm':
                minmgang = 1e-1 / gdat.anglfact
            else:
                minmgang = 1e-2 / gdat.anglfact
            setp_varb(gdat, 'minmgang', valu=minmgang, popl='full', strgmodl=strgmodl)
    
        # parameter defaults
        for l in gmod.indxpopl:
            if gmod.typeelem[l].startswith('lghtline'):
                enertemp = np.sqrt(gdat.limtener[0] * gdat.limtener[1])
                setp_varb(gdat, 'elin', limt=gdat.limtener, strgmodl=strgmodl, popl=l)
                setp_varb(gdat, 'sigm', limt=np.array([1e-1, 1e0]) * enertemp, strgmodl=strgmodl, popl=l)
                setp_varb(gdat, 'gamm', limt=np.array([1e-1, 1e0]) * enertemp, strgmodl=strgmodl, popl=l)
        
        if gdat.boolbindspat:
            minmdefs = 0.003 / gdat.anglfact
            setp_varb(gdat, 'minmdefs', valu=minmdefs, strgmodl=strgmodl)
    
        if gdat.typeexpr == 'ferm':
            setp_varb(gdat, 'curv', limt=[-1., 1.], strgmodl=strgmodl)
    
        if gdat.boolbindspat:
            maxmdefs = 1. / gdat.anglfact
            setp_varb(gdat, 'maxmdefs', valu=maxmdefs, strgmodl=strgmodl)
    
        # true model parameters
        if gdat.typedata == 'simu':
            gmod.numbelem = np.zeros(gmod.numbpopl, dtype=int)
            for l in gmod.indxpopl:
                if strgmodl == 'true':
                    name = 'numbelempop%d' % l
                    gmod.numbelem[l] = int(getattr(gmod.this, name, getattr(gdat, 'true' + name, 2)))
                    gmod.maxmpara.numbelem[l] = max(
                        gmod.maxmpara.numbelem[l], gmod.numbelem[l]
                    )
                if gmod.typemodltran == 'pois':
                    setattr(gdat.true.this, 'meanelempop%d' % l, getattr(gdat.true.this, 'numbelempop%d' % l))

                if gmod.numbelem[l] > gmod.maxmpara.numbelem[l]:
                    raise ValueError(
                        'True population %d has %d elements, exceeding its maximum of %d.'
                        % (l, gmod.numbelem[l], gmod.maxmpara.numbelem[l])
                    )

        gdat.stdvhostsour = 0.04 / gdat.anglfact
        
        ## distribution
        ### flux
        if gmod.boollenssubh:
            ### projected scale radius
            minm = 0.
            maxm = 0.1 / gdat.anglfact
            setp_varb(gdat, 'asca', minm=minm, maxm=maxm, strgmodl=strgmodl, popl=l)
            
            ### projected cutoff radius
            limtacut = np.array([0., 2.]) / gdat.anglfact
            minm = 0.
            maxm = 2. / gdat.anglfact
            setp_varb(gdat, 'acut', minm=minm, maxm=maxm, strgmodl=strgmodl, popl=l)

        if gdat.boolbindspat:

            setp_varb(gdat, 'gangdisttype', valu=['self'], strgmodl=strgmodl)
    
            for l in gmod.indxpopl:
                if gmod.typespatdist[l] == 'gangexpo':
                    setp_varb(gdat, 'maxmgang', valu=gmod.maxmxpos, strgmodl=strgmodl)
                    if gdat.typeexpr == 'ferm':
                        gangdistsexp = 5. / gdat.anglfact
                    setp_varb(gdat, 'gangdistsexp', valu=gangdistsexp, strgmodl=strgmodl, popl=l)
                if gmod.typespatdist[l] == 'dsrcexpo':
                    if gdat.typeexpr.startswith('HST_WFC3'):
                        dsrcdistsexp = 0.5 / gdat.anglfact
                    setp_varb(gdat, 'dsrcdistsexp', valu=dsrcdistsexp, strgmodl=strgmodl, popl=l)
    
            if gmod.boollens:
                setp_varb(gdat, 'xpossour', valu=0., mean=0., stdv=gdat.stdvhostsour, labl=['$x_{S}$', 'arcsec'], strgmodl=strgmodl, strgstat='this')
                setp_varb(gdat, 'ypossour', valu=0., mean=0., stdv=gdat.stdvhostsour, labl=['$y_{S}$', 'arcsec'], strgmodl=strgmodl, strgstat='this')
                
                setp_varb(gdat, 'sherextr', limt=[0., 0.1], labl=[r'$\rho_{ext}$', ''], strgmodl=strgmodl, strgstat='this')
                setp_varb(gdat, 'anglsour', limt=[0., np.pi], labl=[r'$\phi_{S}$', 'degree'], strgmodl=strgmodl, strgstat='this')
                setp_varb(gdat, 'sangextr', limt=[0., np.pi], labl=[r'$\phi_{ext}$', ''], strgmodl=strgmodl, strgstat='this')
                setp_varb(gdat, 'sangextr', labl=[r'$\phi_{ext}$', ''], strgmodl=strgmodl, strgstat='this')
                setp_varb(gdat, 'sizesour', limt=[0.1 / gdat.anglfact, 2. / gdat.anglfact], \
                                                                        labl=[r'$R_{S}$', 'arcsec'], strgmodl=strgmodl, strgstat='this')
                setp_varb(gdat, 'ellpsour', limt=[0., 0.5], labl=[r'$\epsilon_{S}$', ''], strgmodl=strgmodl, strgstat='this')
            
                setp_varb(gdat, 'fluxsour', valu=1e-17, limt=np.array([1e-22, 1e-17]), labl=['$f_{S}$', 'erg/s'], strgmodl=strgmodl, strgstat='this')
                setp_varb(gdat, 'sindsour', limt=np.array([0., 4.]), strgmodl=strgmodl, strgstat='this')
        
            if gmod.boollenshost or gmod.boolemishost:
                for e in gmod.indxsersfgrd:
                    setp_varb(gdat, 'xposhost', labl=['$x_{H%d}$' % e, 'arcsec'], isfr=e)
                    setp_varb(gdat, 'yposhost', labl=['$y_{H%d}$' % e, 'arcsec'], isfr=e)
                    setp_varb(gdat, 'fluxhost', labl=['$f_{H%d}$' % e, 'erg/s'], isfr=e)
                    setp_varb(gdat, 'sizehost', labl=['$R_{H%d}$' % e, 'arcsec'], isfr=e)
                    setp_varb(gdat, 'beinhost', labl=[r'$\theta_{E,H%d}$' % e, 'arcsec'], isfr=e)
                    setp_varb(gdat, 'serihost', labl=[r'$n_{Ser,H%d}$' % e, ''], isfr=e)
            
                    setp_varb(gdat, 'sindhost', limt=np.array([0., 4.]), isfr=e, strgmodl=strgmodl)
                    setp_varb(gdat, 'beinhost', limt=[0.5 / gdat.anglfact, 2. / gdat.anglfact], isfr=e, strgmodl=strgmodl)
                    setp_varb(gdat, 'ellphost', limt=[0., 0.5], labl=[r'$\epsilon_{H%d}$' % e, ''], isfr=e, strgmodl=strgmodl)
                    setp_varb(gdat, 'anglhost', limt=[0., np.pi], labl=[r'$\phi_{H%d}$' % e, 'degree'], isfr=e, strgmodl=strgmodl, strgstat='this')
                    setp_varb(gdat, 'xposhost', valu=0., mean=0., stdv=gdat.stdvhostsour, strgmodl='true', isfr=e, strgstat='this')
                    setp_varb(gdat, 'yposhost', valu=0., mean=0., stdv=gdat.stdvhostsour, strgmodl='true', isfr=e, strgstat='this')
                
            if gmod.boolemishost:
                for e in gmod.indxsersfgrd:
                    setp_varb(gdat, 'fluxhost', valu=8e-16, limt=np.array([1e-20, 2e-15]), strgmodl=strgmodl, strgstat='this', isfr=e)
                    setp_varb(gdat, 'sizehost', valu=1. / gdat.anglfact, limt=[0.1 / gdat.anglfact, 4. / gdat.anglfact], strgmodl=strgmodl, strgstat='this', isfr=e)
                    setp_varb(gdat, 'serihost', valu=4., limt=[1., 8.], strgmodl=strgmodl, strgstat='this', isfr=e)
            
            if gmod.boollenshost:
                setp_varb(gdat, 'beinhost', valu=1.5 / gdat.anglfact, isfr='full', strgmodl=strgmodl, strgstat='this')
                setp_varb(gdat, 'xpossour', valu=0.22 / gdat.anglfact, strgmodl='true', strgstat='this')
                setp_varb(gdat, 'ypossour', valu=-0.14 / gdat.anglfact, strgmodl='true', strgstat='this')
                setp_varb(gdat, 'sizesour', valu=0.28 / gdat.anglfact, strgmodl='true', strgstat='this')
                setp_varb(gdat, 'ellpsour', valu=0.22, strgmodl='true', strgstat='this')
                setp_varb(gdat, 'anglsour', valu=1.1, strgmodl='true', strgstat='this')
                setp_varb(gdat, 'fluxsour', valu=3e-17, strgmodl='true', strgstat='this')
                setp_varb(gdat, 'sindsour', valu=1.2, strgmodl='true', strgstat='this')
                setp_varb(gdat, 'sindhost', valu=2.5, strgmodl='true', isfr='full', strgstat='this')
            
            if strgmodl == 'fitt':
                if gmod.boollenshost or gmod.boolemishost:
                    setp_varb(gdat, 'xposhost', limt=[-gdat.maxmgangdata, gdat.maxmgangdata], strgmodl='fitt', isfr='full')
                    setp_varb(gdat, 'yposhost', limt=[-gdat.maxmgangdata, gdat.maxmgangdata], strgmodl='fitt', isfr='full')
                if gmod.boollens:
                    setp_varb(gdat, 'xpossour', limt=[-gdat.maxmgangdata, gdat.maxmgangdata], strgmodl='fitt')
                    setp_varb(gdat, 'ypossour', limt=[-gdat.maxmgangdata, gdat.maxmgangdata], strgmodl='fitt')
        
        # hyperparameters
        for l in gmod.indxpopl:
            if gmod.typeelem[l] == 'lens':
                scal = 'gaus'
                minm = None
                maxm = None
                mean = 1.9
                stdv = 0.5
            elif gmod.typeelem[l].startswith('clus'):
                scal = 'logt'
                minm = 0.5
                maxm = 2.
                valu = 1.5
                mean = None
                stdv = None
            else:
                scal = 'logt'
                minm = 0.5
                maxm = 3.
                mean = None
                stdv = None
            name = 'slopprio' + gmod.nameparagenrelemampl[l]
            
            setp_varb(gdat, name, minm=minm, maxm=maxm, scal=scal, mean=mean, stdv=stdv, labl=[r'$\alpha$', ''], popl=l, strgmodl=strgmodl)
            
            if gmod.typeelem[l] == 'lghtgausbgrd' or gmod.typeelem[l] == 'clusvari':
                setp_varb(gdat, 'gwdtslop', limt=[0.5, 4.], scal='logt', popl=l, strgmodl=strgmodl)
    
            if gdat.boolbindspat:
                setp_varb(gdat, 'spatdistcons', valu=1e-3, popl=l, strgmodl=strgmodl)
                setp_varb(gdat, 'gangslop', valu=1.1, popl=l, strgmodl=strgmodl)
                setp_varb(gdat, 'yposdistscal', valu=2. / gdat.anglfact, popl=l, strgmodl=strgmodl)

            if gdat.typeexpr == 'ferm':
                setp_varb(gdat, 'sloplowrprioflux', valu=1.5, popl=l)
                setp_varb(gdat, 'slopupprprioflux', valu=2.5, popl=l)
                setp_varb(gdat, 'brekprioflux', valu=1e-9, popl=l)
            if gmod.typeelem[l] == 'lghtpnts':
                setp_varb(gdat, 'slopprioflux', valu=2.2, popl=l, strgmodl=strgmodl)
            if gmod.typeelem[l].startswith('lghtline'):
                setp_varb(gdat, 'slopprioflux', valu=2., popl=l, strgmodl=strgmodl)
            if gmod.typeelem[l] == 'lens':
                setp_varb(gdat, 'sloppriodefs', valu=1.9, popl=l, strgmodl=strgmodl, strgstat='this')
            
            if gmod.typeelem[l] == 'lens':
                setp_varb(gdat, 'meanprioasca', valu=0.05 / gdat.anglfact, popl=l, strgmodl=strgmodl)
                setp_varb(gdat, 'stdvprioasca', valu=0.04 / gdat.anglfact, popl=l, strgmodl=strgmodl)
                setp_varb(gdat, 'meanprioacut', valu=1. / gdat.anglfact, popl=l, strgmodl=strgmodl)
                setp_varb(gdat, 'stdvprioacut', valu=0.04 / gdat.anglfact, popl=l, strgmodl=strgmodl)
            
            if gmod.typeelem[l] == 'lghtgausbgrd' or gmod.typeelem[l] == 'clusvari':
                setp_varb(gdat, 'gwdtslop', valu=2., popl=l, strgmodl=strgmodl)
            
            if gdat.typeexpr == 'ferm':
                sinddistmean = 2.15
            if gdat.typeexpr == 'chan':
                sinddistmean = 1.
            if gdat.typeexpr.startswith('HST_WFC3'):
                sinddistmean = 1.
            if gdat.typeexpr == 'ferm' or gdat.typeexpr == 'chan' or gdat.typeexpr.startswith('HST'):
                setp_varb(gdat, 'sinddistmean', valu=sinddistmean, popl=l, strgmodl=strgmodl)
                setp_varb(gdat, 'sinddiststdv', valu=0.5, popl=l, strgmodl=strgmodl)
                setp_varb(gdat, 'curvdistmean', valu=2., popl=l, strgmodl=strgmodl)
                setp_varb(gdat, 'curvdiststdv', valu=0.2, popl=l, strgmodl=strgmodl)
                setp_varb(gdat, 'expcdistmean', valu=2., popl=l, strgmodl=strgmodl)
                setp_varb(gdat, 'expcdiststdv', valu=0.2, popl=l, strgmodl=strgmodl)
        
            if gmod.typeelem[l] == 'lghtpntspuls':
                setp_varb(gdat, 'per0distmean', valu=3e-3, popl=l, strgmodl=strgmodl)
                setp_varb(gdat, 'per0diststdv', valu=0.3, popl=l, strgmodl=strgmodl)
                setp_varb(gdat, 'magfdistmean', valu=10**8.5, popl=l, strgmodl=strgmodl)
                setp_varb(gdat, 'magfdiststdv', valu=0.7, popl=l, strgmodl=strgmodl)
                setp_varb(gdat, 'dglcslop', valu=2., popl=l, strgmodl=strgmodl)
            elif gmod.typeelem[l] == 'lghtpntsagnntrue':
                setp_varb(gdat, 'dlosslop', valu=-2., popl=l, strgmodl=strgmodl)
                
                setp_varb(gdat, 'lum0sloplowr', valu=0.5, popl=l, strgmodl=strgmodl)
                setp_varb(gdat, 'lum0slopuppr', valu=1.5, popl=l, strgmodl=strgmodl)
            
    # check inputs
    if gdat.typepixl == 'heal' and gdat.numbspatdims > 2:
        raise Exception('More than 2 spatial dimensions require Cartesian binning.')
    
    # list of names of variables to be calculated
    retr_strgcalc(gdat)

    if gdat.typedata == 'inpt':
        gdat.minmpara.sind = -1.
        gdat.maxmpara.sind = 2.
        gdat.minmpara.curv = -1.
        gdat.maxmpara.curv = 1.
        gdat.minmpara.expc = 0.1
        gdat.maxmpara.expc = 10.

        for q in gdat.indxrefr:
            for strgfeat in gdat.refr.namepara.elem[q]:
                if strgfeat == 'etag' or strgfeat == 'gang' or strgfeat == 'aang':
                    continue
                refrfeat = getattr(gdat.refr, strgfeat)
                    
                if len(refrfeat[q]) == 0 or refrfeat[q].ndim < 2:
                    raise Exception('')
    
    if gdat.typedata != 'simu':
        gdat.refr.numbelem = np.zeros(gdat.numbrefr, dtype=int)

    return gdat


def setp_modlemis_init(gdat, strgmodl='fitt'):

    gmod = getattr(gdat, strgmodl)

    if not hasattr(gmod, 'indxpopl') or gmod.indxpopl is None or len(gmod.indxpopl) == 0:
        if hasattr(gmod, 'typeelem') and len(getattr(gmod, 'typeelem', [])) > 0:
            gmod.indxpopl = np.arange(len(gmod.typeelem), dtype=int)
        elif gdat.typeexpr.startswith('HST_WFC3'):
            gmod.indxpopl = np.arange(1, dtype=int)
        else:
            gmod.indxpopl = np.arange(0, dtype=int)

    gmod.numbpopl = int(len(gmod.indxpopl))

    if not hasattr(gmod, 'typeelem') or len(getattr(gmod, 'typeelem', [])) == 0:
        gmod.typeelem = ['lens'] * gmod.numbpopl

    if not hasattr(gmod, 'boollens'):
        gmod.boollens = gdat.typeexpr.startswith('HST_WFC3')
    if not hasattr(gmod, 'typeemishost'):
        gmod.typeemishost = 'sers' if gdat.typeexpr.startswith('HST_WFC3') else 'none'
    if not hasattr(gmod, 'indxsersfgrd'):
        gmod.indxsersfgrd = np.arange(1 if gdat.typeexpr.startswith('HST_WFC3') else 0, dtype=int)
    if not hasattr(gmod, 'listnameback') or gmod.listnameback is None:
        base_list = getattr(gdat, 'listnameback', None)
        if base_list is None:
            base_list = ['isot']
            if gdat.typeexpr == 'ferm':
                base_list.append('fdfm')
        gmod.listnameback = list(base_list)
    if not hasattr(gmod, 'indxback') or gmod.indxback is None:
        gmod.indxback = np.arange(len(getattr(gmod, 'listnameback', ['isot'])), dtype=int)
    if not hasattr(gmod, 'boolspecback') or len(getattr(gmod, 'boolspecback', [])) != len(gmod.indxback):
        gmod.boolspecback = [False] * len(gmod.indxback)
    if not hasattr(gmod, 'boolelemsbrt') or len(getattr(gmod, 'boolelemsbrt', [])) != getattr(gmod, 'numbpopl', 0):
        gmod.boolelemsbrt = [False] * getattr(gmod, 'numbpopl', 0)
    if not hasattr(gmod, 'lablpopl'):
        gmod.lablpopl = [''] * getattr(gmod, 'numbpopl', 0)
    if not hasattr(gmod, 'typeevalpsfn'):
        # point sources deposit flux only through their PSF kernel
        boolpnts = any(str(typeelem).startswith('lghtpnts') for typeelem in getattr(gmod, 'typeelem', []))
        gmod.typeevalpsfn = 'kern' if boolpnts else 'none'
    if not hasattr(gmod, 'boollens'):
        gmod.boollens = False
    if not hasattr(gmod, 'boollenssubh'):
        gmod.boollenssubh = False
    if not hasattr(gmod, 'typeemishost'):
        gmod.typeemishost = 'none'
    if not hasattr(gmod, 'nameparagenrelemampl'):
        if gdat.typeexpr.startswith('HST_WFC3'):
            gmod.nameparagenrelemampl = ['defs'] * gmod.numbpopl
        else:
            gmod.nameparagenrelemampl = [
                'nobj' if str(typeelem).startswith('clus') else 'flux'
                for typeelem in gmod.typeelem
            ]
    if not hasattr(gmod, 'numbelem') or len(getattr(gmod, 'numbelem', [])) != gmod.numbpopl:
        if gdat.typeexpr.startswith('HST_WFC3') and gmod.numbpopl > 0:
            gmod.numbelem = np.full(gmod.numbpopl, 2, dtype=int)
        else:
            gmod.numbelem = np.zeros(gmod.numbpopl, dtype=int)
    if not hasattr(gmod, 'boolelemsbrt') or len(getattr(gmod, 'boolelemsbrt', [])) != gmod.numbpopl:
        gmod.boolelemsbrt = [False] * gmod.numbpopl
    if not hasattr(gmod, 'typespatdist') or len(getattr(gmod, 'typespatdist', [])) != gmod.numbpopl:
        gmod.typespatdist = ['unif'] * gmod.numbpopl
    if not hasattr(gmod, 'typeprioflux') or len(getattr(gmod, 'typeprioflux', [])) != gmod.numbpopl:
        gmod.typeprioflux = [None] * gmod.numbpopl
    if not hasattr(gmod, 'typeelemspateval') or len(getattr(gmod, 'typeelemspateval', [])) != gmod.numbpopl:
        gmod.typeelemspateval = ['full' if gdat.typeexpr.startswith('HST_WFC3') else 'locl'] * gmod.numbpopl
    if not hasattr(gmod, 'boolspecback') or len(getattr(gmod, 'boolspecback', [])) != len(gmod.indxback):
        gmod.boolspecback = [False] * len(gmod.indxback)
    if not hasattr(gmod, 'minmpara'):
        gmod.minmpara = tdpy.gdatstrt()
    if not hasattr(gmod, 'maxmpara'):
        gmod.maxmpara = tdpy.gdatstrt()
    if not hasattr(gmod, 'namepara'):
        gmod.namepara = tdpy.gdatstrt()
    if not hasattr(gmod.namepara, 'genrelem') or len(getattr(gmod.namepara, 'genrelem', [])) != gmod.numbpopl:
        gmod.namepara.genrelem = [[] for _ in range(gmod.numbpopl)]
    for l in range(gmod.numbpopl):
        name = 'numbelempop%d' % l
        if not hasattr(gmod.minmpara, name):
            setattr(gmod.minmpara, name, 0)
        if not hasattr(gmod.maxmpara, name):
            setattr(gmod.maxmpara, name, 3)
    gmod.minmpara.numbelem = np.array(
        [getattr(gmod.minmpara, 'numbelempop%d' % l) for l in gmod.indxpopl], dtype=int
    )
    gmod.maxmpara.numbelem = np.array(
        [getattr(gmod.maxmpara, 'numbelempop%d' % l) for l in gmod.indxpopl], dtype=int
    )


def setp_modlemis_finl(gdat, strgmodl='fitt'):

    gmod = getattr(gdat, strgmodl)

    if not hasattr(gmod, 'indxpopl') or gmod.indxpopl is None:
        gmod.indxpopl = np.arange(0, dtype=int)
    if gdat.typeexpr.startswith('HST_WFC3') and len(gmod.indxpopl) == 0:
        # Keep at least one lens population active for HST runs so image-model
        # construction and plotting/sampling pipelines are not degenerate.
        gmod.indxpopl = np.arange(1, dtype=int)
    gmod.numbpopl = int(len(gmod.indxpopl))
    if gmod.numbpopl > 0:
        # Downstream loops assume zero-based contiguous population indices.
        gmod.indxpopl = np.arange(gmod.numbpopl, dtype=int)
    if gdat.typeexpr.startswith('HST_WFC3') and (not hasattr(gmod, 'typeelem') or len(getattr(gmod, 'typeelem', [])) == 0):
        gmod.typeelem = ['lens'] * gmod.numbpopl
    if not hasattr(gmod, 'indxback') or gmod.indxback is None:
        gmod.indxback = np.arange(len(getattr(gmod, 'listnameback', ['isot'])), dtype=int)
    
    setup_pcat_model(gdat)

    if not hasattr(gmod, 'boolelemlght') or len(gmod.boolelemlght) != gmod.numbpopl:
        gmod.boolelemlght = np.array([str(typeelem).startswith('lght') for typeelem in gmod.typeelem])
    if not hasattr(gmod, 'boolelempsfn') or len(gmod.boolelempsfn) != gmod.numbpopl:
        gmod.boolelempsfn = np.array([
            str(typeelem).startswith('lghtpnts') and gmod.typeevalpsfn in ['kern', 'full']
            for typeelem in gmod.typeelem
        ])
    if not hasattr(gmod, 'boolelemsbrtdfnc') or len(gmod.boolelemsbrtdfnc) != gmod.numbpopl:
        gmod.boolelemsbrtdfnc = np.array([
            boollght and typeelem != 'lghtgausbgrd' or typeelem == 'clusvari'
            for boollght, typeelem in zip(gmod.boolelemlght, gmod.typeelem)
        ])
    if not hasattr(gmod, 'boolelemsbrtextsbgrd') or len(gmod.boolelemsbrtextsbgrd) != gmod.numbpopl:
        gmod.boolelemsbrtextsbgrd = np.array([typeelem == 'lghtgausbgrd' for typeelem in gmod.typeelem])
    if not hasattr(gmod, 'boolelemsbrt') or len(gmod.boolelemsbrt) != gmod.numbpopl:
        gmod.boolelemsbrt = gmod.boolelemsbrtdfnc | gmod.boolelemsbrtextsbgrd
    if not hasattr(gmod, 'boolcalcerrr') or len(gmod.boolcalcerrr) != gmod.numbpopl:
        gmod.boolcalcerrr = np.zeros(gmod.numbpopl, dtype=bool)
    gmod.boolelemlghtanyy = bool(np.any(gmod.boolelemlght))
    gmod.boolelemsbrtdfncanyy = bool(np.any(gmod.boolelemsbrtdfnc))
    gmod.boolelemsbrtextsbgrdanyy = bool(np.any(gmod.boolelemsbrtextsbgrd))

    # set the reference model to true model
    gdat.refr.labl = 'True'
    print('Setting the remaining few parameters in the reference model to those in the true model...')
    for strgmodl in gdat.liststrgmodl:
        if strgmodl == 'true':
            
            #for strg, valu in gdat.true.__dict__.items():
            #    setattr(gdat.refr, strg, valu)
            
            for name in ['listmrkrmiss', 'listlablmiss', 'colr', 'colrelem', 'namepara', 'nameparagenrelemampl', 'numbelem']:
                if hasattr(gdat.true, name):
                    setattr(gdat.refr, name, getattr(gdat.true, name))

    for strgmodl in gdat.liststrgmodl:

        gmod = getattr(gdat, strgmodl)

        minmredshost = 0.01
        maxmredshost = 0.4
        minmredssour = 0.01
        maxmredssour = 2.
        numbreds = 200

        if gdat.boolbindspat:
            minm = -gdat.maxmgangdata
            maxm = gdat.maxmgangdata
            for l in gmod.indxpopl:
                lablxpos = '$%s$' % gdat.lablxpos
                lablypos = '$%s$' % gdat.lablypos
                lablunitxpos = ''
                lablunitypos = ''
                if gdat.typeexpr == 'ferm':
                    lablxpos = '$l$'
                    lablypos = '$b$'
                    lablunitxpos = 'degree'
                    lablunitypos = 'degree'
                if gdat.typeexpr == 'sdss' or gdat.typeexpr == 'chan' or gdat.typeexpr.startswith('HST_WFC3'):
                    lablunitxpos = 'arcsec'
                    lablunitypos = 'arcsec'
                if gdat.typeexpr.startswith('HST_WFC3'):
                    lablxpos = '$x$'
                    lablypos = '$y$'
                setp_varb(gdat, 'xpos', minm=minm, maxm=maxm, labl=[lablxpos, lablunitxpos], strgmodl=strgmodl)
                setp_varb(gdat, 'ypos', minm=minm, maxm=maxm, labl=[lablypos, lablunitypos], strgmodl=strgmodl)
                setp_varb(gdat, 'xpos', minm=minm, maxm=maxm, labl=[lablxpos, lablunitxpos], popl=l, strgmodl=strgmodl)
                setp_varb(gdat, 'ypos', minm=minm, maxm=maxm, labl=[lablypos, lablunitypos], popl=l, strgmodl=strgmodl)
                setp_varb(gdat, 'xpos', minm=minm, maxm=maxm, labl=[lablxpos, lablunitxpos], popl=l, iele='full', strgmodl=strgmodl)
                setp_varb(gdat, 'ypos', minm=minm, maxm=maxm, labl=[lablypos, lablunitypos], popl=l, iele='full', strgmodl=strgmodl)
        
        if gdat.typeexpr == 'gmix':
            minm = 0.1
            maxm = 10.
            for l in gmod.indxpopl:
                setp_varb(gdat, 'nobj', minm=minm, maxm=maxm, scal='powr', labl=['N', ''], strgmodl=strgmodl)
                setp_varb(gdat, 'nobj', minm=minm, maxm=maxm, scal='powr', labl=['N', ''], popl=l, strgmodl=strgmodl)
                setp_varb(gdat, 'nobj', minm=minm, maxm=maxm, scal='powr', labl=['N', ''], popl=l, iele='full', strgmodl=strgmodl)
        
        






        if gdat.boolbindspat:
            for l in gmod.indxpopl:
                setp_varb(gdat, 'aang', minm=-np.pi, maxm=np.pi, labl=[r'$\theta$', ''], strgmodl=strgmodl)
                setp_varb(gdat, 'aang', minm=-np.pi, maxm=np.pi, labl=[r'$\theta$', ''], popl=l, strgmodl=strgmodl)
                setp_varb(gdat, 'aang', minm=-np.pi, maxm=np.pi, labl=[r'$\theta$', ''], popl=l, strgmodl=strgmodl, iele='full')
                setp_varb(gdat, 'gang', minm=0, maxm=gdat.maxmgangdata, labl=[r'$\psi$', ''], strgmodl=strgmodl)
                setp_varb(gdat, 'gang', minm=0, maxm=gdat.maxmgangdata, labl=[r'$\psi$', ''], popl=l, strgmodl=strgmodl)
                setp_varb(gdat, 'gang', minm=0, maxm=gdat.maxmgangdata, labl=[r'$\psi$', ''], popl=l, strgmodl=strgmodl, iele='full')

        # loglikelihood difference for each element. The per-population
        # entries are optional; they are skipped when there are no populations.
        setp_varb(gdat, 'deltllik', labl=[r'$\Delta \log L$', ''], minm=1., maxm=100., strgmodl=strgmodl)
        if hasattr(gmod, 'indxpopl') and len(getattr(gmod, 'indxpopl', [])) > 0:
            for l in gmod.indxpopl:
                setp_varb(gdat, 'deltllik', labl=[r'$\Delta \log L$', ''], minm=1., maxm=100., popl=l, strgmodl=strgmodl)
                setp_varb(gdat, 'deltllik', labl=[r'$\Delta \log L$', ''], minm=1., maxm=100., popl=l, strgmodl=strgmodl, iele='full')
        
    # construct the fitting model
    setp_paragenrscalbase(gdat, strgmodl='fitt')

    if gdat.typedata == 'simu':
        # construct the true model
        setp_paragenrscalbase(gdat, strgmodl='true')
   
    gdat.refr.indxpoplfittassc = gdat.fitt.indxpopl
    gdat.fitt.indxpoplrefrassc = gdat.fitt.indxpopl

    print('Defining minima and maxima for derived parameters...')
    
    # derived lens parameter minima and maxima
    for strgmodl in gdat.liststrgmodl:
        for e in gmod.indxsersfgrd:
            strgsersfgrd = 'isf%d' % e
            # scalar
            setp_varb(gdat, 'masshost%stotl' % strgsersfgrd, limt=[1e7, 1e14], strgmodl=strgmodl, labl=[r'$M_{\rm{hst,%d}}$' % e, ''])
            setp_varb(gdat, 'masshost%sbein' % strgsersfgrd, limt=[1e7, 1e14], strgmodl=strgmodl, labl=[r'$M_{\rm{hst,E,%d}}$' % e, ''])
            
            # defined on a grid
            setp_varb(gdat, 'masshost%sdelt' % strgsersfgrd, limt=[1e7, 1e14], strgmodl=strgmodl, labl=[r'$dM_{\rm{hst,%d}}$' % e, ''])
            setp_varb(gdat, 'masshost%sintg' % strgsersfgrd, limt=[1e7, 1e14], strgmodl=strgmodl, labl=[r'$M_{\rm{hst,%d<}}$' % e, ''])
            
            if gmod.numbpopl > 0:
                if gmod.boollenssubh:
                    # scalar
                    setp_varb(gdat, 'masssubh%sbein' % strgsersfgrd, limt=[1e7, 1e10], strgmodl=strgmodl, labl=[r'$M_{\rm{sub,E,%d}}$' % e, ''])
                    setp_varb(gdat, 'fracsubh%sbein' % strgsersfgrd, limt=[0., 1.], strgmodl=strgmodl, labl=[r'$f_{\rm{sub,E,%d}}$' % e, ''])
                   
                    # defined on a grid
                    setp_varb(gdat, 'masssubh%sdelt' % strgsersfgrd, limt=[1e7, 1e10], strgmodl=strgmodl, labl=[r'$dM_{\rm{sub,%d}}$' % e, ''])
                    setp_varb(gdat, 'fracsubh%sdelt' % strgsersfgrd, limt=[0., 1.], strgmodl=strgmodl, labl=[r'$df_{\rm{sub,%d}}$' % e, ''])
    
                    setp_varb(gdat, 'masssubh%sintg' % strgsersfgrd, limt=[1e7, 1e10], strgmodl=strgmodl, labl=[r'$M_{\rm{sub,%d<}}$' % e, ''])
                    setp_varb(gdat, 'fracsubh%sintg' % strgsersfgrd, limt=[0., 1.], strgmodl=strgmodl, labl=[r'$f_{\rm{sub,%d<}}$' % e, ''])
    
    gdat.typeelem = []
    gdat.typeelemspateval = []
    for strgmodl in gdat.liststrgmodl:
        gmod = getattr(gdat, strgmodl)
        for typeelemtemp in gmod.typeelem:
            if not typeelemtemp in gdat.typeelem:
                gdat.typeelem.append(typeelemtemp)
        for typeelemspatevaltemp in getattr(gmod, 'typeelemspateval', []):
            if not typeelemspatevaltemp in gdat.typeelemspateval:
                gdat.typeelemspateval.append(typeelemspatevaltemp)
    
    for strgvarb in ['boolelempsfn']:
        varbcomm = False
        for strgmodl in gdat.liststrgmodl:
            gmod = getattr(gdat, strgmodl)
            varb = getattr(gmod, strgvarb, False)
            varbcomm = varbcomm or bool(np.any(varb))
        setattr(gdat, strgvarb + 'anyy', varbcomm) 

    #gdat.fitt.namepara.genrelemtagg = [[[] for l in gmod.indxpopl] for q in gdat.indxrefr]
    #for q in gdat.indxrefr:
    #    for strgfeat in gdat.refr.namepara.elem[q]:
    #        for l in gmod.indxpopl:
    #            gdat.fitt.namepara.genrelemtagg[q][l].append(strgfeat + gdat.listnamerefr[q])
    
    if not hasattr(gmod, 'boolelemsbrtdfncanyy'):
        gmod.boolelemsbrtdfncanyy = False
    if not hasattr(gmod, 'boolelemsbrtextsbgrdanyy'):
        gmod.boolelemsbrtextsbgrdanyy = False
    if not hasattr(gmod, 'boolelemdeflsubhanyy'):
        gmod.boolelemdeflsubhanyy = False
    if not hasattr(gmod, 'convdiffanyy'):
        gmod.convdiffanyy = False
    if not hasattr(gmod, 'typeevalpsfn'):
        gmod.typeevalpsfn = 'none'
    if not hasattr(gdat, 'boolthindata'):
        gdat.boolthindata = False
    if not hasattr(gdat, 'numbsidepntsprob'):
        gdat.numbsidepntsprob = 100
    if not hasattr(gdat, 'blimpara'):
        gdat.blimpara = tdpy.gdatstrt()
    if not hasattr(gdat, 'bctrpara'):
        gdat.bctrpara = tdpy.gdatstrt()
    if not hasattr(gdat.blimpara, 'xposcart'):
        if not hasattr(gdat, 'maxmgangdata') or gdat.maxmgangdata is None:
            gdat.maxmgangdata = 1. / getattr(gdat, 'anglfact', 1.)
        if not hasattr(gdat, 'numbsidecart') or gdat.numbsidecart is None:
            gdat.numbsidecart = int(np.sqrt(max(getattr(gdat, 'numbpixl', 1), 1)))
        if not hasattr(gdat, 'minmxposdata'):
            gdat.minmxposdata = -gdat.maxmgangdata
        if not hasattr(gdat, 'maxmxposdata'):
            gdat.maxmxposdata = gdat.maxmgangdata
        if not hasattr(gdat, 'minmyposdata'):
            gdat.minmyposdata = -gdat.maxmgangdata
        if not hasattr(gdat, 'maxmyposdata'):
            gdat.maxmyposdata = gdat.maxmgangdata
        gdat.blimpara.xposcart = np.linspace(gdat.minmxposdata, gdat.maxmxposdata, gdat.numbsidecart + 1)
        gdat.blimpara.yposcart = np.linspace(gdat.minmyposdata, gdat.maxmyposdata, gdat.numbsidecart + 1)
        gdat.bctrpara.xposcart = (gdat.blimpara.xposcart[0:-1] + gdat.blimpara.xposcart[1:]) / 2.
        gdat.bctrpara.yposcart = (gdat.blimpara.yposcart[0:-1] + gdat.blimpara.yposcart[1:]) / 2.
    gdat.listnamevarbstat = ['paragenrscalfull', 'paragenrunitfull', 'indxelemfull', 'lliktotl', 'llik', 'lpritotl', 'lpri']
    if gdat.typepixl == 'cart' and (gmod.typeevalpsfn == 'conv' or gmod.typeevalpsfn == 'full'):
        gdat.listnamevarbstat += ['psfnconv']
    if gmod.boolelemsbrtdfncanyy:
        gdat.listnamevarbstat += ['sbrtdfnc']
    if gmod.boolelemsbrtextsbgrdanyy:
        gdat.listnamevarbstat += ['sbrtextsbgrd']
    if gmod.boollens:
        gdat.listnamevarbstat += ['sbrtlens']
    if gmod.boollens or gmod.typeemishost != 'none':
        for e in gmod.indxsersfgrd:
            if gmod.boollens:
                gdat.listnamevarbstat += ['deflhostisf%d' % e]
            if gmod.typeemishost != 'none':
                gdat.listnamevarbstat += ['sbrthostisf%d' % e]
    if gmod.convdiffanyy and (gmod.typeevalpsfn == 'full' or gmod.typeevalpsfn == 'conv'):
        gdat.listnamevarbstat += ['sbrtmodlconv']
    if gmod.boolelemdeflsubhanyy:
        gdat.listnamevarbstat += ['deflsubh']
    
    # paths
    ## data
    gdat.pathpixlcnvt = gdat.pathdata + 'pixlcnvt/'
    gdat.pathprox = gdat.pathdata + 'prox/'
    ## plot
    gdat.pathplotcnfg = retr_pathplotcnfg(gdat.pathbase, gdat.strgcnfg)
    gdat.pathinit = gdat.pathplotcnfg + 'init/'
    gdat.pathinitintr = gdat.pathinit + 'intr/'
    
    if gdat.boolbindspat:
        gdat.ascaglob = 0.05 / gdat.anglfact
        gdat.acutglob = 1. / gdat.anglfact
        gdat.cutfdefs = 3e-3 / gdat.anglfact

    # plotting
    gdat.lablsampdist = 'Posterior'
    gdat.lablparagenrscalfull = 'Sample'
    gdat.lablmlik = 'Maximum likelihood'
    gdat.lablmedi = 'Median'
    gdat.lablpmea = 'Mean'
    gdat.lablstdv = 'Std. dev.'
  
    # number of samples for which cumulative posterior will be calculated
    gdat.numbsampcpct = 10
    gdat.indxsampcpct = np.arange(gdat.numbsampcpct)
    
    # p value contours 
    gdat.pvalcont = [0.317, 0.0455, 2.7e-3, 6e-5, 1.3e-6]

    ## number of bins in histogram plots
    gdat.numbbinsplot = 20
    gdat.indxbinsplot = np.arange(gdat.numbbinsplot)
    
    ## number of bins in hyperprior plots
    gdat.numbbinsplotprio = 100
    if gdat.typedata == 'inpt':
        for l in gmod.indxpopl:
            for strgpdfn in gmod.scalpara.genrelem[l]:
                if strgpdfn.startswith('gaum') and gmod.xposprio is None and gmod.yposprio is None:
                    raise Exception('If typespatdist is "gaus", spatial coordinates of the prior catalog should be provided via xposprio and yposprio.')
    
    # feature plotting factors and scalings; shared across populations rather than defined per-feature
    gdat.dictglob = {}
    
    gdat.listnamechro = ['totl', 'prop', 'diag', 'save', 'plot', 'proc', 'elem', 'modl', 'llik', 'sbrtmodl']
    gdat.listlablchro = ['Total', 'Proposal', 'Diagnostics', 'Save', 'Plot', 'Process', 'Parse', 'Model', 'Likelihood', 'Total emission']
    if gmod.numbpopl > 0:
        gdat.listnamechro += ['spec']
        gdat.listlablchro += ['Spectrum calculation']
    if gmod.boollens:
        gdat.listnamechro += ['deflzero', 'deflhost', 'deflextr', 'sbrtlens', 'sbrthost']
        gdat.listlablchro += ['Array initialization', 'Lens Host Deflection', 'External deflection', 'Lensed emission', 'Lens Host emission']
    if gmod.boolelemsbrtdfncanyy:
        gdat.listnamechro += ['elemsbrtdfnc']
        gdat.listlablchro += ['Dfnc S Brght']
    if gmod.boolelemdeflsubhanyy:
        gdat.listnamechro += ['elemdeflsubh']
        gdat.listlablchro += ['Subh Defl']
    if gmod.boolelemsbrtextsbgrdanyy:
        gdat.listnamechro += ['elemsbrtextsbgrd']
        gdat.listlablchro += ['Bkg Exts S Brght']
    booltemp = False
    for strgmodl in gdat.liststrgmodl:
        booltemp = booltemp or gmod.typeevalpsfn
    if booltemp or gmod.typeevalpsfn == 'full' or gmod.typeevalpsfn == 'full':
        gdat.listnamechro += ['psfnconv']
        gdat.listlablchro += ['Img for PSF Conv.']
    
    gdat.listnamechro += ['expo', 'lpri', 'tert']
    gdat.listlablchro += ['Exposure', 'Prior', 'Tertiary']
    gdat.numbchro = len(gdat.listnamechro)
    
    if gdat.typedata != 'simu':
        if gmod.boolelemlghtanyy and gdat.typeexpr == 'ferm' and gdat.maxmgangdata == 20. / gdat.anglfact:
            path = gdat.pathinpt + 'sbrt0018.png'
            gdat.sbrt0018 = sp.ndimage.imread(path, flatten=True)
            gdat.sbrt0018 -= np.amin(gdat.sbrt0018)
            gdat.sbrt0018 /= np.amax(gdat.sbrt0018)
            binsxpostemp = np.linspace(-gdat.maxmgangdata, gdat.maxmgangdata, gdat.sbrt0018.shape[1])
            binsypostemp = np.linspace(-gdat.maxmgangdata, gdat.maxmgangdata, gdat.sbrt0018.shape[0])
            gdat.sbrt0018objt = sp.interpolate.RectBivariateSpline(binsypostemp, binsxpostemp, gdat.sbrt0018)

    # log-prior register
    ## indices of split and merge term
    indxlprispme = -1
    ## number of elements
    numb = 0
    for l in gmod.indxpopl:
        numb += len(gmod.namepara.genrelem[l])
    
    if gmod.boollens or gdat.typedata == 'simu' and gmod.boollens:
        setp_varb(gdat, 'mcut')
        
        ## angular deviation
        setp_varb(gdat, 'anglhalf', minm=0., maxm=3*gdat.maxmgangdata, labl=[r'$\theta$', ''], numbbins=1000)
        setp_varb(gdat, 'anglfull', minm=0., maxm=3*gdat.maxmgangdata, numbbins=1000)
        
    setp_varb(gdat, 'anglfromhost', minm=0., maxm=3*gdat.maxmgangdata, numbbins=1000, labl=[r'$\theta_{\rm{0,hst}}$', ''])
    
    # plotting
    ## the normalized offset for text annotation of point sources in the frames
    gdat.offstextimag = gdat.maxmgangdata * 0.05
    
    ## figure size
    gdat.plotsize = 4.5
    ## size of the images
    gdat.sizeimag = 1.3 * gdat.plotsize
    
    ## label of the models
    gdat.fitt.lablmodl = 'Model'
    if gdat.typedata == 'simu':
        gdat.refr.lablmodl = 'True'
    else:
        gdat.refr.lablmodl = 'Ref'
    
    # element parameters common between the fitting and reference models
    #gdat.namepara.elemcomm = [[[] for l in gmod.indxpopl] for q in gdat.indxrefr]
    #for q in gdat.indxrefr:
    #    for l in gmod.indxpopl:
    #        for strgfeat in gmod.listnameparatotlelem[l]:
    #            if strgfeat in gdat.refr.namepara.elem[q]:
    #                gdat.namepara.elemcomm[q][l].append(strgfeat)
    
    if hasattr(gdat, 'true'):
        if not hasattr(gdat.true, 'lablpopl') and hasattr(gdat.true, 'typeelem'):
            gdat.true.lablpopl = [str(name).title() for name in gdat.true.typeelem]
        if not hasattr(gdat.true, 'lablmodl'):
            gdat.true.lablmodl = 'True'
    if not hasattr(gdat.fitt, 'lablpopl') and hasattr(gdat.fitt, 'typeelem'):
        gdat.fitt.lablpopl = [str(name).title() for name in gdat.fitt.typeelem]
    if not hasattr(gdat.fitt, 'lablmodl'):
        gdat.fitt.lablmodl = 'Fitted'

    if gdat.typedata == 'simu':
        gdat.refr.indxpopl = gdat.true.indxpopl
        gdat.refr.lablpopl = gdat.true.lablpopl

    
    for strgmodl in ['refr', 'fitt']:
    
        gmod = getattr(gdat, strgmodl)
        
        # labels of elements
        lablelem = [[] for l in gmod.indxpopl]
        for l in gmod.indxpopl:
            lablelem[l] = gmod.lablmodl + ' ' + gmod.lablpopl[l]
        setp_varb(gdat, 'lablelem', valu=lablelem, strgmodl=strgmodl)
        
        lablelemmiss = [[] for l in gmod.indxpopl]
        lablelemhits = [[] for l in gmod.indxpopl]
        for l in gmod.indxpopl:
            lablelemmiss[l] = gmod.lablelem[l] + ' miss'
            lablelemhits[l] = gmod.lablelem[l] + ' hit'
        setp_varb(gdat, 'lablelemmiss', valu=lablelemmiss, strgmodl=strgmodl)
        setp_varb(gdat, 'lablelemhits', valu=lablelemhits, strgmodl=strgmodl)
        
        lablhost = gmod.lablmodl + ' host'
        setp_varb(gdat, 'lablhost', valu=lablhost, strgmodl=strgmodl)
        
        lablsour = gmod.lablmodl + ' sour'
        setp_varb(gdat, 'lablsour', valu=lablsour, strgmodl=strgmodl)

    ## PSF class indices for which images will be plotted
    if gdat.numbdqlt == 1:
        gdat.indxdqltplot = gdat.indxdqlt
    else:
        gdat.indxdqltplot = np.concatenate((np.array([-1]), gdat.indxdqlt))
    
    gdat.numbenerdqlt = gdat.numbener * gdat.numbdqlt
    
    gdat.boolintpanglcosi = False

    if gdat.boolthindata:
        gdat.factdatathin = 10
        if gdat.typepixl != 'cart' or gdat.numbsidecart % gdat.factdatathin != 0:
            raise Exception('Cannot thin the data.')
        #gdat.indxpixlkeep = gdat.indxpixlfull[::gdat.factdatathin]
        #gdat.numbpixlkeep = gdat.indxpixlkeep.size
        gdat.indxpixlkill = np.setdiff1d(gdat.indxpixlfull, gdat.indxpixlkeep)
        gdat.numbsidecart = gdat.numbsidecart / 10
        gdat.numbsidecarthalf = int(gdat.numbsidecart / 2)
        gdat.xposgrid = gdat.xposgrid[gdat.indxpixlkeep]
        gdat.yposgrid = gdat.yposgrid[gdat.indxpixlkeep]
        gdat.indxpixlfull = gdat.indxpixlfull[gdat.indxpixlkeep]
        
    # the function to measure time
    gdat.strgfunctime = 'clck'
    if gdat.strgfunctime == 'clck':
        gdat.functime = getattr(time, 'perf_counter', time.time)
    if gdat.strgfunctime == 'time':
        gdat.functime = time.time

    ## longitude
    gdat.numbxpospntsprob = gdat.numbsidepntsprob
    gdat.numbypospntsprob = gdat.numbsidepntsprob
    gdat.blimpara.xpospntsprob = np.linspace(-gdat.maxmgangdata, gdat.maxmgangdata, gdat.numbsidepntsprob + 1)
    gdat.blimpara.ypospntsprob = np.linspace(-gdat.maxmgangdata, gdat.maxmgangdata, gdat.numbsidepntsprob + 1)
    gdat.indxxpospntsprob = np.arange(gdat.numbxpospntsprob)
    gdat.indxypospntsprob = np.arange(gdat.numbypospntsprob)

    # lensing problem setup
    ## number of deflection components to plot

    gdat.blimpara.xposcartmesh, gdat.blimpara.yposcartmesh = np.meshgrid(gdat.blimpara.xposcart, gdat.blimpara.yposcart, indexing='ij')
    gdat.bctrpara.xposcartmesh, gdat.bctrpara.yposcartmesh = np.meshgrid(gdat.bctrpara.xposcart, gdat.bctrpara.yposcart, indexing='ij')
    if gdat.typepixl == 'cart':
        gdat.sizepixl = np.sqrt(gdat.apix)
        gdat.indxsidecart = np.arange(gdat.numbsidecart)
        gdat.indxpixlrofi = np.arange(gdat.numbpixlcart)
        gdat.indxsidemesh = np.meshgrid(gdat.indxsidecart, gdat.indxsidecart, indexing='ij')
        gdat.xposgrid = gdat.bctrpara.xposcart[gdat.indxsidemesh[0].flatten()]
        gdat.yposgrid = gdat.bctrpara.yposcart[gdat.indxsidemesh[1].flatten()]
        gdat.shapcart = (gdat.numbsidecart, gdat.numbsidecart)
        gdat.xposgridfull = np.copy(gdat.xposgrid)
        gdat.yposgridfull = np.copy(gdat.yposgrid)
        gdat.xposgridcart = gdat.xposgrid.reshape(gdat.shapcart)
        gdat.yposgridcart = gdat.yposgrid.reshape(gdat.shapcart)
        gdat.indxpent = np.meshgrid(gdat.indxener, gdat.indxsidecart, gdat.indxsidecart, gdat.indxdqlt, indexing='ij')
    if gdat.typepixl == 'heal':
        xposheal, yposheal, gdat.numbpixlfull, gdat.apix = tdpy.retr_healgrid(gdat.numbsideheal)
        xposheal = np.deg2rad(xposheal)
        yposheal = np.deg2rad(yposheal)
   
        gdat.indxpixlrofi = np.where((np.fabs(xposheal) < gdat.maxmgangdata) & (np.fabs(yposheal) < gdat.maxmgangdata))[0]
        
        gdat.indxpixlrofimarg = np.where((np.fabs(xposheal) < 1.2 * gdat.maxmgangdata) & (np.fabs(yposheal) < 1.2 * gdat.maxmgangdata))[0]

        gdat.xposgrid = xposheal
        gdat.yposgrid = yposheal
    
    gdat.indxpixlfull = np.arange(gdat.numbpixlfull)
    if gdat.typepixl == 'cart':
        gdat.indxpixlcart = np.arange(gdat.numbpixlcart)
    
    if gdat.boolbinddqlt:
        # PSF class string
        gdat.strgdqlt = []
        for m in gdat.indxdqlt:
            gdat.strgdqlt.append('PSF%d' % gdat.indxdqltincl[m])
    
    for strgmodl in gdat.liststrgmodl:
        gmod = getattr(gdat, strgmodl)
        if gdat.typeexpr.startswith('HST_WFC3'):
            if not hasattr(gmod, 'adislens'):
                gmod.adislens = 1.0e6
            if not hasattr(gmod, 'adissour'):
                gmod.adissour = 2.5e6
            if not hasattr(gmod, 'adislenssour'):
                gmod.adislenssour = 1.5e6
            if not hasattr(gmod, 'mdencrit'):
                gmod.mdencrit = 1.

    # power spectra
    if gdat.typepixl == 'cart':
        setp_varb(gdat, 'wvecodim', minm=0., maxm=1., boolinvr=True)
        setp_varb(gdat, 'wlenodim', minm=0., maxm=1., boolinvr=True)
        setp_varb(gdat, 'anglodim', minm=0., maxm=1., boolinvr=True)
        setp_varb(gdat, 'mpolodim', minm=0., maxm=1.)
        gdat.numbmpolodim = gdat.bctrpara.mpolodim.size
        gdat.indxmpolodim = np.arange(gdat.numbmpolodim)
        #setp_varb(gdat, 'anglodim', boolinvr=True)
        #setp_varb(gdat, 'mpolodim')
            
        for strgmodl in gdat.liststrgmodl:
            gmod = getattr(gdat, strgmodl)
            
            gdat.numbwvecodim = gdat.numbsidecart
            gdat.minmpara.anglodim = 0.
            gdat.maxmpara.anglodim = 2. * gdat.maxmgangdata
            gdat.minmpara.mpolodim = 0.
            gdat.maxmpara.mpolodim = 1. / 2. / gdat.sizepixl

            if gmod.boollens or gdat.typedata == 'simu' and gmod.boollens:
                # Limitation: wavevector/wavelength bounds use only this model's adislens range, so 'true' and 'fitt'
                # models with very different lens distances get independently scaled (not jointly comparable) bins.
                gdat.minmpara.wvecodim = gdat.minmpara.mpolodim / np.amax(gmod.adislens)
                gdat.maxmpara.wvecodim = gdat.maxmpara.mpolodim / np.amin(gmod.adislens)
                gdat.minmpara.wlenodim = gdat.minmpara.anglodim * np.amin(gmod.adislens)
                gdat.maxmpara.wlenodim = gdat.maxmpara.anglodim * np.amax(gmod.adislens)
                setp_varb(gdat, 'wvecodim', strgmodl=strgmodl)
                setp_varb(gdat, 'wlenodim', strgmodl=strgmodl, boolinvr=True)
                gdat.bctrpara.wvecxpos, gdat.bctrpara.wvecypos = np.meshgrid(gdat.bctrpara.wvecodim, gdat.bctrpara.wvecodim, indexing='ij')
                gdat.bctrpara.wvec = retr_gang(gdat.bctrpara.wvecxpos, gdat.bctrpara.wvecypos)
        gdat.bctrpara.mpolxpos, gdat.bctrpara.mpolypos = np.meshgrid(gdat.bctrpara.mpolodim, gdat.bctrpara.mpolodim, indexing='ij')
        gdat.bctrpara.mpol = retr_gang(gdat.bctrpara.mpolxpos, gdat.bctrpara.mpolypos)

    for strgmodl in gdat.liststrgmodl:
        gmod = getattr(gdat, strgmodl)
        if gdat.typeexpr.startswith('HST_WFC3'):
            if not hasattr(gmod, 'adislens'):
                gmod.adislens = np.array([1.0e6])
            if not hasattr(gmod, 'adissour'):
                gmod.adissour = np.array([2.5e6])
            if not hasattr(gmod, 'adislenssour'):
                gmod.adislenssour = np.array([1.5e6])
            if not hasattr(gmod, 'mdencrit'):
                gmod.mdencrit = 1.
        
        # element parameter vector indices
        gmod.indxpara.genrelemxpos = 0
        gmod.indxpara.genrelemypos = 1
        gmod.indxpara.genrelemflux = 2
        gmod.indxpara.genrelemsind = 3
        gmod.indxpara.genrelemcurv = 4
        gmod.indxpara.genrelemexpc = 4

    # check the exposure map data structure
    if gdat.boolcorrexpo:
        booltemp = False
        if gdat.expo.ndim != 3:
            booltemp = True
        if gdat.typepixl == 'cart' and gdat.expo.shape[1] != gdat.numbpixlcart:
            booltemp = True
        if booltemp:
            raise Exception('Exposure does not have the right data structure. It should be a list of 3D np.arrays.')
        
        if gdat.boolsqzeexpo:
            gdat.expo *= 1e-10
        if gdat.boolexplexpo:
            gdat.expo *= 1e10
    
    if gdat.boolthindata:
        #gdat.expo[:, gdat.indxpixlkill, :] = 0.
        expotemp = np.copy(gdat.expo[:, gdat.indxpixlfull[::gdat.factdatathin], :])
        sbrttemp = np.copy(gdat.sbrtdata[:, gdat.indxpixlfull[::gdat.factdatathin], :])
        gdat.expo = expotemp 
        gdat.sbrtdata = sbrttemp
        
    # only include desired energy and PSF class bins
    gdat.indxcubeincl = np.meshgrid(gdat.indxenerincl, gdat.indxpixlfull, gdat.indxdqltincl, indexing='ij')
    
    ## exposure
    if gdat.boolcorrexpo:
        gdat.expo = gdat.expo[tuple(gdat.indxcubeincl)]
        if gdat.typedata == 'inpt':
            gdat.sbrtdata = gdat.sbrtdata[tuple(gdat.indxcubeincl)]
    
    ## backgrounds
    for strgmodl in gdat.liststrgmodl:
        gmod = getattr(gdat, strgmodl)
        if not hasattr(gmod, 'sbrtbacknorm'):
            gmod.sbrtbacknorm = [np.ones((gdat.numbenerfull, gdat.numbpixlfull, gdat.numbdqltfull)) for _ in gmod.indxback]
        gmod.sbrtbacknormincl = [[] for c in gmod.indxback]
        for c in gmod.indxback:
            gmod.sbrtbacknormincl[c] = gmod.sbrtbacknorm[c][tuple(gdat.indxcubeincl)]
    
    # obtain cartesian versions of the maps
    #if gdat.typepixl == 'cart':
    #    gdat.expocart = gdat.expo.reshape((gdat.numbener, gdat.numbsidecart, gdat.numbsidecart, gdat.numbdqlt))
    #    for strgmodl in gdat.liststrgmodl:
    #        gmod.sbrtbacknormcart = []
    #        for c in getattr(gmod, 'gmod.indxback'):
    #            gmod.sbrtbacknormcart.append(gmod.sbrtbacknorm[c].reshape((gdat.numbener, gdat.numbsidecart, gdat.numbsidecart, gdat.numbdqlt)))
    
    # mask the exposure map
    if gdat.listmask is not None:
        for mask in gdat.listmask:
            if mask[0] == 'sqre':
                indxpixlmask = np.where((gdat.xposgrid > mask[1]) & (gdat.xposgrid < mask[2]) & (gdat.yposgrid > mask[3]) & (gdat.yposgrid < mask[4]))[0]
            if mask[0] == 'circ':
                indxpixlmask = np.where(retr_gang(gdat.xposgrid - mask[1], gdat.yposgrid - mask[2]) < mask[3])[0]
            if mask[0] == 'hstr':
                indxpixlmask = np.where((gdat.yposgrid > mask[1]) & (gdat.yposgrid < mask[2]))[0]
            if gdat.typemaskexpo == 'zero':
                gdat.expo[:, indxpixlmask, :] = 0.
            if gdat.typemaskexpo == 'ignr':
                gdat.expo[:, indxpixlmask, :] = 1e-49

    # plotting
    ## ROI
    if gdat.boolbindspat:
        gdat.exttrofi = np.array([gdat.minmxposdata, gdat.maxmxposdata, gdat.minmyposdata, gdat.maxmyposdata])
        gdat.exttrofi *= gdat.anglfact 
        gdat.frambndrdata = gdat.maxmgangdata * gdat.anglfact

    ## marker size
    gdat.minmmrkrsize = 100
    gdat.maxmmrkrsize = 500
    ## marker line width
    gdat.mrkrlinewdth = 3
    ## marker opacity
    gdat.alphhist = 0.5
    gdat.alphline = 0.5
    gdat.alphbndr = 0.5
    gdat.alphelem = 1.
    gdat.alphmaps = 1.
    
    # number of colorbar ticks in the maps
    gdat.numbtickcbar = 11
    
    ## color bars
    gdat.minmlpdfspatpriointp = np.log(1. / 2. / gdat.maxmgangdata) - 10.
    gdat.maxmlpdfspatpriointp = np.log(1. / 2. / gdat.maxmgangdata) + 10.
    gmod.scallpdfspatpriointp = 'self'
    gdat.cmaplpdfspatpriointp = 'PuBu'
    
    gdat.minmllikmaps = -10.
    gdat.maxmllikmaps = 0.
    gmod.scalllikmaps = 'asnh'
    gdat.cmapllikmaps = 'YlGn'
    
    gdat.minmperc = 0.
    gdat.maxmperc = 1e2
    gdat.scalperc = 'asnh'
    gdat.cmapperc = 'afmhot'
    
    gdat.minmpercresi = -1e2
    gdat.maxmpercresi = 1e2
    gdat.scalpercresi = 'asnh'
    gdat.cmappercresi = 'coolwarm'
    
    gdat.scalpara.cntpresi = 'asnh'
    gdat.cmappara.cntpresi = 'RdBu_r'

    setp_varb(gdat, 'conv', minm=1e-2, maxm=10., labl=[r'$\kappa$', ''], cmap='Purples', scal='logt')
    setp_varb(gdat, 's2nr', minm=0., maxm=10., labl=['SNR', ''], cmap='magma', scal='asnh')
    setp_varb(gdat, 'magn', minm=-1e2, maxm=1e2, labl=[r'$\mu$', ''], cmap='BrBG', scal='asnh')
    
    gdat.minmdeflresiperc = -100.
    gdat.maxmdeflresiperc = 100.
    gmod.scaldeflresiperc = 'self'
    gdat.cmapdeflresiperc = 'Oranges'
    
    setp_varb(gdat, 'convelem', minm=1e-4, maxm=1e-1, labl=['$C_{el}$', ''], cmap='Purples', scal='logt')
    setp_varb(gdat, 'convelemresi', minm=-0.1, maxm=0.1, labl=['$C_{el} - $C_{el}$', ''], cmap='PiYG', scal='self')
    setp_varb(gdat, 'convelemresiperc', minm=-100., maxm=100., labl=['$C_{el} - $C_{el}$', ''], cmap='PiYG', scal='self')
    
    gdat.minmmagnresi = -10.
    gdat.maxmmagnresi = 10.
    gmod.scalmagnresi = 'self'
    gdat.cmapmagnresi = 'PRGn'
    
    gdat.minmmagnresiperc = -100.
    gdat.maxmmagnresiperc = 100.
    gmod.scalmagnresiperc = 'self'
    gdat.cmapmagnresiperc = 'PRGn'
    
    gdat.xposgrid = gdat.xposgrid[gdat.indxpixlrofi]
    gdat.yposgrid = gdat.yposgrid[gdat.indxpixlrofi]
   
    if gdat.boolcorrexpo:
        if np.amax(gdat.expo) <= 0.:
            raise Exception('Bad exposure.')

    # exclude voxels with vanishing exposure
    if gdat.boolcorrexpo:
        for i in gdat.indxener:
            for m in gdat.indxdqlt:
                gdat.indxpixlrofi = np.intersect1d(gdat.indxpixlrofi, np.where(gdat.expo[i, :, m] > 0.)[0])
    
    gdat.indxcuberofi = np.meshgrid(gdat.indxener, gdat.indxpixlrofi, gdat.indxdqlt, indexing='ij')
    gdat.numbpixl = gdat.indxpixlrofi.size
    gdat.indxpixl = np.arange(gdat.numbpixl)
    gdat.numbdata = gdat.numbener * gdat.numbdqlt * gdat.numbpixl

    #gdat.xposgridrofi = gdat.xposgrid[gdat.indxpixlrofi]
    #gdat.yposgridrofi = gdat.yposgrid[gdat.indxpixlrofi]


    if gdat.typedata == 'inpt':
        gdat.sbrtdata = gdat.sbrtdata[tuple(gdat.indxcuberofi)]

    ## exposure
    if gdat.boolcorrexpo:
        gdat.expofull = np.copy(gdat.expo)
        gdat.expo = gdat.expo[tuple(gdat.indxcuberofi)]
    
        gdat.minmpara.expo = np.amin(gdat.expo[np.where(gdat.expo > 1e-100)])
        gdat.maxmpara.expo = np.amax(gdat.expo)
        gdat.minmpara.expo = np.amin(gdat.minmpara.expo)
        gdat.maxmpara.expo = np.amax(gdat.maxmpara.expo)
    
    # required to convert to an index of non-zero exposure pixels
    #if gdat.minmpara.expo > 0:
    #    gdat.indxpixlroficnvt = np.arange(gdat.numbpixlfull)
    #else:
    #    cntr = 0
    #    gdat.indxpixlroficnvt = full(gdat.numbpixlfull, -1)


def setp_paragenrscalbase(gdat, strgmodl='fitt'):
    '''
    Setup labels and scales for base parameters
    '''

    def _dedup_names(names):
        namesoutp = []
        for name in names:
            if name not in namesoutp:
                namesoutp.append(name)
        return namesoutp
    
    print('setp_paragenrscalbase(): Building the %s model base paremeter names and scales...' % strgmodl)
    gmod = getattr(gdat, strgmodl)
    if not hasattr(gdat, 'indxrefr') or gdat.indxrefr is None:
        gdat.indxrefr = np.arange(0, dtype=int)
    if not hasattr(gdat, 'listnamerefr') or gdat.listnamerefr is None:
        gdat.listnamerefr = []
    if not hasattr(gmod, 'boollens'):
        gmod.boollens = bool('lens' in getattr(gmod, 'typeelem', [])) or gdat.typeexpr.startswith('HST_WFC3')
    if not hasattr(gmod, 'typeemishost'):
        gmod.typeemishost = 'sers' if gdat.typeexpr.startswith('HST_WFC3') else 'none'
    if not hasattr(gmod, 'indxsersfgrd'):
        gmod.indxsersfgrd = np.arange(1 if gdat.typeexpr.startswith('HST_WFC3') else 0, dtype=int)
    if not hasattr(gmod, 'listnameback') or gmod.listnameback is None:
        gmod.listnameback = list(getattr(gdat, 'listnameback', ['isot']))
    if not hasattr(gmod, 'indxback') or gmod.indxback is None:
        gmod.indxback = np.arange(len(getattr(gmod, 'listnameback', ['isot'])), dtype=int)
    if not hasattr(gmod, 'numbpopl') or gmod.numbpopl is None:
        gmod.numbpopl = int(len(getattr(gmod, 'indxpopl', [])))
    if not hasattr(gmod, 'indxpopl') or gmod.indxpopl is None:
        gmod.indxpopl = np.arange(gmod.numbpopl, dtype=int)
    if not hasattr(gmod, 'typeelem'):
        gmod.typeelem = []
    if not hasattr(gmod, 'namepara'):
        gmod.namepara = tdpy.gdatstrt()
    if not hasattr(gmod.namepara, 'genrelem') or len(getattr(gmod.namepara, 'genrelem', [])) != gmod.numbpopl:
        gmod.namepara.genrelem = [[] for _ in range(gmod.numbpopl)]
    if not hasattr(gmod.namepara, 'elem') or len(getattr(gmod.namepara, 'elem', [])) != gmod.numbpopl:
        gmod.namepara.elem = [list(names) for names in gmod.namepara.genrelem]
    if not hasattr(gmod, 'indxparagenrelemsing') or len(getattr(gmod, 'indxparagenrelemsing', [])) != gmod.numbpopl:
        gmod.indxparagenrelemsing = [np.array([], dtype=int) for _ in range(gmod.numbpopl)]
    if not hasattr(gmod, 'indxparaderielemsing') or len(getattr(gmod, 'indxparaderielemsing', [])) != gmod.numbpopl:
        gmod.indxparaderielemsing = [np.array([], dtype=int) for _ in range(gmod.numbpopl)]
    if not hasattr(gmod, 'numbparagenrelemsing') or len(np.atleast_1d(getattr(gmod, 'numbparagenrelemsing', np.zeros(gmod.numbpopl, dtype=int)))) != gmod.numbpopl:
        gmod.numbparagenrelemsing = np.zeros(gmod.numbpopl, dtype=int)
    if not hasattr(gmod, 'numbparaderielemsing') or len(np.atleast_1d(getattr(gmod, 'numbparaderielemsing', np.zeros(gmod.numbpopl, dtype=int)))) != gmod.numbpopl:
        gmod.numbparaderielemsing = np.zeros(gmod.numbpopl, dtype=int)
    if not hasattr(gmod, 'numbparagenrelemcuml') or len(np.atleast_1d(getattr(gmod, 'numbparagenrelemcuml', np.zeros(gmod.numbpopl, dtype=int)))) != gmod.numbpopl:
        gmod.numbparagenrelemcuml = np.zeros(gmod.numbpopl, dtype=int)
    if not hasattr(gmod, 'numbparagenrelempopl') or len(np.atleast_1d(getattr(gmod, 'numbparagenrelempopl', np.zeros(gmod.numbpopl, dtype=int)))) != gmod.numbpopl:
        gmod.numbparagenrelempopl = np.zeros(gmod.numbpopl, dtype=int)
    if not hasattr(gmod, 'numbparagenrelem'):
        gmod.numbparagenrelem = int(np.sum(gmod.numbparagenrelempopl))
    liststrgcalcmasssubh = list(getattr(gdat, 'liststrgcalcmasssubh', []))
    liststrgfeatparalist = list(getattr(gdat, 'liststrgfeatparalist', ['minm', 'maxm', 'scal', 'lablroot', 'lablunit', 'labl', 'labltotl', 'name', 'mean', 'stdv']))
    if not hasattr(gmod, 'indxpara'):
        gmod.indxpara = tdpy.gdatstrt()
    if not hasattr(gmod, 'boolelemlghtanyy'):
        gmod.boolelemlghtanyy = False
    if not hasattr(gmod, 'boolelemsbrt') or len(getattr(gmod, 'boolelemsbrt', [])) != getattr(gmod, 'numbpopl', 0):
        gmod.boolelemsbrt = [False for _ in range(getattr(gmod, 'numbpopl', 0))]
    if gdat.typeexpr.startswith('HST_WFC3') and len(getattr(gmod.indxpara, '__dict__', {})) == 0:
        if not hasattr(gmod, 'this'):
            gmod.this = tdpy.gdatstrt()
        hstparaprefs = ('numbelem', 'xpos', 'ypos', 'flux', 'sind', 'size', 'bein', 'seri', 'ellp', 'angl', 'sher', 'sang', 'defs', 'asca', 'acut', 'slopprio')
        hstparanames = []
        for obj in [gmod.this, getattr(gmod, 'minmpara', tdpy.gdatstrt()), getattr(gmod, 'maxmpara', tdpy.gdatstrt()), getattr(gmod, 'scalpara', tdpy.gdatstrt()), getattr(gmod, 'labltotlpara', tdpy.gdatstrt())]:
            for name in getattr(obj, '__dict__', {}).keys():
                if name.startswith(hstparaprefs) and name not in hstparanames:
                    hstparanames.append(name)
        for k, name in enumerate(hstparanames):
            setattr(gmod.indxpara, name, k)
    if gdat.typeexpr.startswith('HST_WFC3') and gmod.numbpopl > 0 and all(len(indx) == 0 for indx in gmod.indxparagenrelemsing):
        if not hasattr(gmod, 'namepara'):
            gmod.namepara = tdpy.gdatstrt()
        gmod.namepara.genrelem = [['xpos', 'ypos', 'defs', 'asca', 'acut'] for _ in gmod.indxpopl]
        gmod.namepara.elem = [list(names) for names in gmod.namepara.genrelem]
        gmod.namepara.derielemodim = [[] for _ in gmod.indxpopl]
        if not hasattr(gmod, 'scalpara'):
            gmod.scalpara = tdpy.gdatstrt()
        gmod.scalpara.genrelem = [['self', 'self', 'self', 'self', 'self'] for _ in gmod.indxpopl]
        gmod.indxparagenrelemsing = [np.arange(len(gmod.namepara.genrelem[l]), dtype=int) for l in gmod.indxpopl]
        gmod.indxparaderielemsing = [np.array([], dtype=int) for _ in gmod.indxpopl]
        gmod.numbparagenrelemsing = np.array([len(gmod.namepara.genrelem[l]) for l in gmod.indxpopl], dtype=int)
        gmod.numbparaderielemsing = np.zeros(gmod.numbpopl, dtype=int)
        gmod.numbparagenrelemcuml = np.zeros(gmod.numbpopl, dtype=int)
        if gmod.numbpopl > 1:
            gmod.numbparagenrelemcuml[1:] = np.cumsum(gmod.numbparagenrelemsing[:-1] * np.ones(gmod.numbpopl - 1, dtype=int))
        if not hasattr(gmod, 'minmpara'):
            gmod.minmpara = tdpy.gdatstrt()
        if not hasattr(gmod, 'maxmpara'):
            gmod.maxmpara = tdpy.gdatstrt()
        gmod.minmpara.numbelem = np.array([getattr(gmod.minmpara, 'numbelempop%d' % l, 0) for l in gmod.indxpopl], dtype=int)
        gmod.maxmpara.numbelem = np.array([getattr(gmod.maxmpara, 'numbelempop%d' % l, max(1, getattr(gmod.minmpara, 'numbelempop%d' % l, 1))) for l in gmod.indxpopl], dtype=int)
        gmod.numbparagenrelempopl = gmod.maxmpara.numbelem * gmod.numbparagenrelemsing
        gmod.numbparagenrelem = int(np.sum(gmod.numbparagenrelempopl))
    if gdat.typeexpr in ['chan', 'ferm', 'sdss'] and gmod.numbpopl > 0 and all(len(names) == 0 for names in gmod.namepara.genrelem):
        names = ['xpos', 'ypos', 'flux', 'sind', 'curv', 'expc']
        names += ['sindcolr%04d' % i for i in gdat.indxenerinde]
        energy_cutoff_bounds = (0.1, 100.) if gdat.typeexpr in ['chan', 'sdss'] else (0.1, 1e3)
        minimum_flux = 1e-11
        if gdat.typeexpr == 'chan' and strgmodl == 'fitt' and hasattr(gdat, 'fittminmflux'):
            value = gdat.fittminmflux
            if (has_masked_or_complex_values(value) or isinstance(value, (bool, np.bool_))
                    or np.asarray(value).ndim != 0 or np.asarray(value).dtype.kind not in 'iuf'
                    or not np.isfinite(value) or not 0 < value < 1e-7):
                raise ValueError('fittminmflux must be finite and between zero and the maximum flux')
            minimum_flux = float(value)
        bounds = {
            'xpos': (-gdat.maxmgangdata, gdat.maxmgangdata),
            'ypos': (-gdat.maxmgangdata, gdat.maxmgangdata),
            'flux': (minimum_flux, 1e-7),
            'sind': (0., 4.),
            'curv': (-1., 1.),
            'expc': energy_cutoff_bounds,  # [keV] for Chandra, [GeV] for Fermi-LAT
        }
        for i in gdat.indxenerinde:
            bounds['sindcolr%04d' % i] = (-4., 4.)
        for name, (minm, maxm) in bounds.items():
            setattr(gmod.minmpara, name, minm)
            setattr(gmod.maxmpara, name, maxm)
            setattr(gdat.minmpara, name, minm)
            setattr(gdat.maxmpara, name, maxm)
            if not hasattr(gdat.blimpara, name):
                numbbinsplot = getattr(gdat, 'numbbinsplot', 20)
                if name in ['flux', 'expc']:
                    bins = np.geomspace(minm, maxm, numbbinsplot + 1)
                else:
                    bins = np.linspace(minm, maxm, numbbinsplot + 1)
                setattr(gdat.blimpara, name, bins)
                setattr(gdat.bctrpara, name, bin_centers_from_edges(bins))
            for l in gmod.indxpopl:
                setattr(gmod.minmpara, name + 'pop%d' % l, minm)
                setattr(gmod.maxmpara, name + 'pop%d' % l, maxm)
        gmod.namepara.genrelem = [list(names) for _ in gmod.indxpopl]
        gmod.namepara.elem = [list(names) for _ in gmod.indxpopl]
        gmod.namepara.derielemodim = [[] for _ in gmod.indxpopl]
        gmod.scalpara.genrelem = [
            ['self', 'self', 'logt', 'self', 'self', 'logt'] + ['self' for _ in gdat.indxenerinde]
            for _ in gmod.indxpopl
        ]
        if gdat.typeexpr == 'ferm' and strgmodl == 'true' and hasattr(gdat, 'truefluxdistslop'):
            exponent = gdat.truefluxdistslop
            if (has_masked_or_complex_values(exponent) or isinstance(exponent, (bool, np.bool_))
                    or np.asarray(exponent).ndim != 0 or np.asarray(exponent).dtype.kind not in 'iuf'
                    or not np.isfinite(exponent)):
                raise ValueError('truefluxdistslop must be a finite real scalar')
            exponent = float(exponent)
            maximum_power = (np.log(np.finfo(float).max) - 64.) / max(abs(np.log(bound)) for bound in bounds['flux'])
            if max(abs(exponent), abs(exponent + 1.)) > maximum_power:
                raise ValueError('truefluxdistslop is outside the supported numerical range for the flux bounds')
            for l in gmod.indxpopl:
                gmod.scalpara.genrelem[l][names.index('flux')] = 'powrfix'
        gmod.indxparagenrelemsing = [np.arange(len(names), dtype=int) for _ in gmod.indxpopl]
        gmod.indxparaderielemsing = [np.array([], dtype=int) for _ in gmod.indxpopl]
        gmod.numbparagenrelemsing = np.full(gmod.numbpopl, len(names), dtype=int)
        gmod.numbparaderielemsing = np.zeros(gmod.numbpopl, dtype=int)
        gmod.numbparagenrelemcuml = np.zeros(gmod.numbpopl, dtype=int)
        if gmod.numbpopl > 1:
            gmod.numbparagenrelemcuml[1:] = np.cumsum(
                gmod.numbparagenrelemsing[:-1] * gmod.maxmpara.numbelem[:-1]
            )
        gmod.numbparagenrelempopl = gmod.maxmpara.numbelem * gmod.numbparagenrelemsing
        gmod.numbparagenrelem = int(np.sum(gmod.numbparagenrelempopl))
    if gdat.typeexpr == 'gmix' and gmod.numbpopl > 0 and all(len(names) == 0 for names in gmod.namepara.genrelem):
        names = ['xpos', 'ypos', 'nobj', 'gwdt']
        bounds = {
            'xpos': (-gdat.maxmgangdata, gdat.maxmgangdata),
            'ypos': (-gdat.maxmgangdata, gdat.maxmgangdata),
            'nobj': (0.1, 10.),
            'gwdt': (0.01, 1.),
        }
        for name, (minm, maxm) in bounds.items():
            scal = 'logt' if name in ['nobj', 'gwdt'] else 'self'
            setattr(gmod.minmpara, name, minm)
            setattr(gmod.maxmpara, name, maxm)
            setattr(gmod.scalpara, name, scal)
            setattr(gdat.minmpara, name, minm)
            setattr(gdat.maxmpara, name, maxm)
            if not hasattr(gdat.blimpara, name):
                numbbinsplot = getattr(gdat, 'numbbinsplot', 20)
                bins = np.geomspace(minm, maxm, numbbinsplot + 1) if minm > 0. else np.linspace(minm, maxm, numbbinsplot + 1)
                setattr(gdat.blimpara, name, bins)
                setattr(gdat.bctrpara, name, bin_centers_from_edges(bins))
            for l in gmod.indxpopl:
                setattr(gmod.minmpara, name + 'pop%d' % l, minm)
                setattr(gmod.maxmpara, name + 'pop%d' % l, maxm)
                setattr(gmod.scalpara, name + 'pop%d' % l, scal)
        gmod.namepara.genrelem = [list(names) for _ in gmod.indxpopl]
        gmod.namepara.elem = [list(names) for _ in gmod.indxpopl]
        gmod.namepara.derielemodim = [[] for _ in gmod.indxpopl]
        gmod.scalpara.genrelem = [['self', 'self', 'logt', 'logt'] for _ in gmod.indxpopl]
        gmod.indxparagenrelemsing = [np.arange(len(names), dtype=int) for _ in gmod.indxpopl]
        gmod.indxparaderielemsing = [np.array([], dtype=int) for _ in gmod.indxpopl]
        gmod.numbparagenrelemsing = np.full(gmod.numbpopl, len(names), dtype=int)
        gmod.numbparaderielemsing = np.zeros(gmod.numbpopl, dtype=int)
        gmod.numbparagenrelemcuml = np.zeros(gmod.numbpopl, dtype=int)
        if gmod.numbpopl > 1:
            gmod.numbparagenrelemcuml[1:] = np.cumsum(
                gmod.numbparagenrelemsing[:-1] * gmod.maxmpara.numbelem[:-1]
            )
        gmod.numbparagenrelempopl = gmod.maxmpara.numbelem * gmod.numbparagenrelemsing
        gmod.numbparagenrelem = int(np.sum(gmod.numbparagenrelempopl))
    if gdat.typeexpr == 'fire' and gmod.numbpopl > 0 and all(len(names) == 0 for names in gmod.namepara.genrelem):
        widthenerbin = median_spacing(gdat.blimpara.enerfull)  # [configured axis unit]
        rangeener = gdat.blimpara.enerfull[-1] - gdat.blimpara.enerfull[0]  # [configured axis unit]
        bounds = {
            'flux': (1e-3, 1e1),
            'elin': (gdat.blimpara.enerfull[0], gdat.blimpara.enerfull[-1]),
            'sigm': (0.25 * widthenerbin, 0.25 * rangeener),
            'gamm': (0.05 * widthenerbin, 0.25 * rangeener),
            'frac': (0., 1.),
            'skew': (-10., 10.),
            'fwhm': (0.25 * widthenerbin, 0.25 * rangeener),
            'scalrise': (0.25 * widthenerbin, 0.25 * rangeener),
            'scalfall': (0.25 * widthenerbin, 0.5 * rangeener),
            'phas': (0., 2. * np.pi),
            'ecce': (0., 0.8),
            'argp': (0., 2. * np.pi),
        }
        profiles = list(getattr(gmod, 'spectype', getattr(gdat, 'spectype', ['edis'] * gmod.numbpopl)))
        if len(profiles) == 1 and gmod.numbpopl > 1:
            profiles *= gmod.numbpopl
        namespopl = []
        for l in gmod.indxpopl:
            if gmod.typeelem[l] == 'lghtlinekepl':
                namespopl.append(['flux', 'elin', 'phas', 'ecce', 'argp'])
                bounds['flux'] = (0.3, 300.)  # [m/s]
                bounds['elin'] = (1.2, 2. * rangeener)  # [day]
            elif profiles[l] == 'spotrot':
                namespopl.append(list(rotating_spot_parameters(profiles[l])))
            elif profiles[l].startswith('flar'):
                namespopl.append(list(flare_profile_parameters(profiles[l])))
            else:
                namespopl.append(list(spectral_profile_parameters(profiles[l])))
        bounds.update(getattr(gdat, 'limtparaelem', None) or {})
        scales = {name: ('self' if name in ('frac', 'skew', 'phas', 'ecce', 'argp') else 'logt')
                  for names in namespopl for name in names}
        for name, scal in scales.items():
            minm, maxm = bounds[name]
            setattr(gmod.minmpara, name, minm)
            setattr(gmod.maxmpara, name, maxm)
            setattr(gmod.scalpara, name, scal)
            setattr(gdat.minmpara, name, minm)
            setattr(gdat.maxmpara, name, maxm)
            if not hasattr(gdat.blimpara, name):
                numbbinsplot = getattr(gdat, 'numbbinsplot', 20)
                bins = np.geomspace(minm, maxm, numbbinsplot + 1) if scal == 'logt' else np.linspace(minm, maxm, numbbinsplot + 1)
                setattr(gdat.blimpara, name, bins)
                setattr(gdat.bctrpara, name, bin_centers_from_edges(bins))
            for l, names in enumerate(namespopl):
                if name in names:
                    setattr(gmod.minmpara, name + 'pop%d' % l, minm)
                    setattr(gmod.maxmpara, name + 'pop%d' % l, maxm)
                    setattr(gmod.scalpara, name + 'pop%d' % l, scal)
        gmod.namepara.genrelem = [list(names) for names in namespopl]
        gmod.namepara.elem = [list(names) for names in namespopl]
        gmod.namepara.derielemodim = [[] for _ in gmod.indxpopl]
        gmod.scalpara.genrelem = [[scales[name] for name in names] for names in namespopl]
        gmod.indxparagenrelemsing = [np.arange(len(names), dtype=int) for names in namespopl]
        gmod.indxparaderielemsing = [np.array([], dtype=int) for _ in gmod.indxpopl]
        gmod.numbparagenrelemsing = np.array([len(names) for names in namespopl], dtype=int)
        gmod.numbparaderielemsing = np.zeros(gmod.numbpopl, dtype=int)
        gmod.numbparagenrelemcuml = np.zeros(gmod.numbpopl, dtype=int)
        if gmod.numbpopl > 1:
            gmod.numbparagenrelemcuml[1:] = np.cumsum(
                gmod.numbparagenrelemsing[:-1] * gmod.maxmpara.numbelem[:-1]
            )
        gmod.numbparagenrelempopl = gmod.maxmpara.numbelem * gmod.numbparagenrelemsing
        gmod.numbparagenrelem = int(np.sum(gmod.numbparagenrelempopl))

    if gmod.numbpopl > 0:
        _set_element_amplitude_indices(gmod)
    
    # list of labels for background components
    listlablback = []
    for nameback in gmod.listnameback:
        if nameback == 'isot':
            listlablback.append('Isotropic')
            listlablback.append(r'$\mathcal{I}$')
        if nameback == 'fdfm':
            listlablback.append('FDM')
            listlablback.append(r'$\mathcal{D}$')
        if nameback == 'dark':
            listlablback.append('NFW')
            listlablback.append(r'$\mathcal{D}_{dark}$')
        if nameback == 'part':
            listlablback.append('Particle Back.')
            listlablback.append(r'$\mathcal{I}_p$')

    # background templates
    listlablsbrt = deepcopy(listlablback)
    gdat.numblablsbrt = 0
    for l in gmod.indxpopl:
        if gmod.boolelemsbrt[l]:
            listlablsbrt.append(gmod.lablpopl[l])
            listlablsbrt.append(gmod.lablpopl[l] + ' subt')
            gdat.numblablsbrt += 2
    if gmod.boollens:
        listlablsbrt.append('Source')
        gdat.numblablsbrt += 1
    if gmod.typeemishost != 'none':
        for e in gmod.indxsersfgrd:
            listlablsbrt.append('Lens Host %d' % e)
            gdat.numblablsbrt += 1
    if gmod.numbpopl > 0:
        if 'clus' in gmod.typeelem or 'clusvari' in gmod.typeelem:
            listlablsbrt.append('Uniform')
            gdat.numblablsbrt += 1
    
    listlablsbrtspec = ['Data']
    listlablsbrtspec += deepcopy(listlablsbrt)
    if len(listlablsbrt) > 1:
        listlablsbrtspec.append('Total Model')
    
    gdat.numblablsbrtspec = len(listlablsbrtspec)
    
    # number of generative parameters per element, depends on population
    #numbparaelem = gmod.numbparagenrelempopl + numbparaelemderi

    # maximum total number of parameters
    #numbparagenrfull = gmod.numbparagenrbase + gmod.numbpara.totl.elem
    
    #numbparaelemkind = gmod.numbparagenrbase
    #for l in gmod.indxpopl:
    #    numbparaelemkind += gmod.numbparagenrelemsing[l]
    
    #nameparagenrbase
    #gmod.namepara.genr.elem
    
    #listnameparaderifixd
    #listnameparaderielem
    
    #gmod.namepara.genrelemextd = gmod.namepara.genr.elem * maxm.numbelem
    #listnameparaderielemextd = gmod.namepara.genr.elem * maxm.numbelem
    
    #
    ## stack
    ## gmod.listnameparastck
    #gmod.listnameparastck = np.zeros(gmod.maxmnumbpara, dtype=object)
    #gmod.listscalparastck = np.zeros(gmod.maxmnumbpara, dtype=object)
    #
    #gmod.listnameparastck[gmod.indxpara.genrbase] = gmod.namepara.genr.base
    #gmod.listscalparastck[gmod.indxpara.genrbase] = gmod.listscalparagenrbase
    #for k in range(gmod.numbpara.totl.elem):
    #    for l in gmod.indxpopl:  
    #        if k >= gmod.numbparagenrelemcuml[l]:
    #            indxpopltemp = l
    #            indxelemtemp = (k - gmod.numbparagenrelemcuml[indxpopltemp]) // gmod.numbparagenrelemsing[indxpopltemp]
    #            gmod.indxpara.genrelemtemp = (k - gmod.numbparagenrelemcuml[indxpopltemp]) % gmod.numbparagenrelemsing[indxpopltemp]
    #            break
    #    gmod.listnameparastck[gmod.numbparagenrbase+k] = '%spop%d%04d' % (gmod.namepara.genrelem[indxpopltemp][gmod.indxpara.genrelemtemp], indxpopltemp, indxelemtemp)
    #    gmod.listscalparastck[gmod.numbparagenrbase+k] = gmod.scalpara.genrelem[indxpopltemp][gmod.indxpara.genrelemtemp]
    #
    #
    #if np.where(gmod.listscalpara == 0)[0].size > 0:
    #    print('gmod.listscalpara[gmod.indxpara.genrbase]')
    #    print(gmod.listscalpara[gmod.indxpara.genrbase])
    #    raise Exception('')
    #
    ## labels and scales for variables
    if gmod.boollens:
        for e in gmod.indxsersfgrd:
            # scalar
            setp_varb(gdat, 'masshostisf%dbein' % e, labl=[r'$M_{\rm{hst,%d,C}}$' % e, ''])
            
        for namevarb in ['fracsubh', 'masssubh']:
            for strgcalcmasssubh in liststrgcalcmasssubh:
                for nameeval in ['', 'bein']:
                    setattr(gdat, 'scal' + namevarb + strgcalcmasssubh + nameeval, 'logt')
        for e in gmod.indxsersfgrd:
            setattr(gdat, 'scalmasshostisf%d' % e + 'bein', 'logt')
            for strgcalcmasssubh in liststrgcalcmasssubh:
                for nameeval in ['', 'bein']:
                    setattr(gdat, 'scalmasshostisf%d' % e + strgcalcmasssubh + nameeval, 'logt')
    
    # scalar variable setup
    gdat.lablhistcntplowrdfncsubten00evt0 = 'N_{pix,l}'
    gdat.lablhistcntphigrdfncsubten00evt0 = 'N_{pix,h}'
    gdat.lablhistcntplowrdfncen00evt0 = 'N_{pix,l}'
    gdat.lablhistcntphigrdfncen00evt0 = 'N_{pix,h}'
    
    gdat.lablbooldfncsubt = 'H'
    
    gdat.lablfactpriodoff = r'$\alpha_{p}$'
    gmod.scalfactpriodoff = 'self'

    gdat.minmreds = 0.
    gdat.maxmreds = 1.5
    
    gdat.minmmagt = 19.
    gdat.maxmmagt = 28.

    gmod.scalpara.numbelem = 'logt'
    gmod.scalpara.lliktotl = 'logt'

    gdat.lablener = 'E'
    #gdat.lablenertotl = '$%s$ [%s]' % (gdat.lablener, gdat.strgenerunit)
    
    # width of the Gaussian clusters
    gdat.lablgwdt = r'\sigma_G'
    
    gdat.lablgang = r'\theta'
    gdat.lablaang = r'\phi'
    gdat.lablxposunit = gdat.lablgangunit
    gdat.lablyposunit = gdat.lablgangunit
   
    gdat.labldefs = r'\alpha_s'
    gdat.lablflux = 'f'
    gdat.lablnobj = 'p'
    
    gdat.lablelin = r'\mathcal{E}'
    
    gdat.lablsbrt = r'\Sigma'
    
    gdat.labldeflprof = r'\alpha_a'
    gdat.labldeflprofunit = r'$^{\prime\prime}$'
    
    gdat.strgenerkevv = 'keV'
    gdat.strgenergevv = 'GeV'
    gdat.strgenerergs = 'erg'
    gdat.strgenerimum = r'\mu m^{-1}'

    if not hasattr(gdat, 'nameenerunit') or gdat.nameenerunit is None:
        gdat.nameenerunit = {
            'chan': 'kevv',
            'ferm': 'gevv',
            'fire': 'imum',
        }.get(gdat.typeexpr, '')

    gdat.labldefsunit = r'$^{\prime\prime}$'
    gdat.lablprat = 'cm$^{-2}$ s$^{-1}$'
    

    ### labels for derived fixed dimensional parameters
    if gdat.boolbinsener:
        for i in gdat.indxener:
            setattr(gmod.lablrootpara, 'fracsdenmeandarkdfncsubten%02d' % i, 'f_{D/ST,%d}' % i)
    else:
        gmod.lablrootpara.fracsdenmeandarkdfncsubt = 'f_{D/ST}'
        setattr(gmod.lablrootpara, 'fracsdenmeandarkdfncsubt', 'f_{D/ST}')
    
    ### labels for background units
    if gdat.typeexpr == 'ferm':
        for nameenerscaltype in ['en00', 'en01', 'en02', 'en03']:
            
            for labltemptemp in ['flux', 'sbrt']:

                # define the label
                labltemp = getattr(gdat, 'labl' + labltemptemp)
                if nameenerscaltype == 'en00':
                    strgenerscal = '%s' % labltemp
                if nameenerscaltype == 'en01':
                    strgenerscal = 'E%s' % labltemp
                if nameenerscaltype == 'en02':
                    strgenerscal = 'E^2%s' % labltemp
                if nameenerscaltype == 'en03':
                    strgenerscal = '%s' % labltemp
                labl = '%s' % strgenerscal

                for nameenerunit in ['gevv', 'ergs', 'kevv', 'imum']:
                    
                    strgenerunit = getattr(gdat, 'strgener' + nameenerunit)

                    if nameenerscaltype == 'en00':
                        strgenerscalunit = '%s$^{-1}$' % strgenerunit
                    if nameenerscaltype == 'en01':
                        strgenerscalunit = '' 
                    if nameenerscaltype == 'en02':
                        strgenerscalunit = '%s' % strgenerunit
                    if nameenerscaltype == 'en03':
                        strgenerscalunit = '%s' % strgenerunit
                    
                    # define the label unit
                    for namesoldunit in ['ster', 'degr']:
                        if labltemptemp == 'flux':
                            lablunit = '%s %s' % (strgenerscalunit, gdat.lablprat)
                            setattr(gmod.lablunitpara, 'lablflux' + nameenerscaltype + nameenerunit + 'unit', lablunit)
                        else:
                            if namesoldunit == 'ster':
                                lablunit = '%s %s sr$^{-1}$' % (strgenerscalunit, gdat.lablprat)
                            if namesoldunit == 'degr':
                                lablunit = '%s %s deg$^{-2}$' % (strgenerscalunit, gdat.lablprat)
                            setattr(gmod.lablunitpara, 'sbrt' + nameenerscaltype + nameenerunit + namesoldunit + 'unit', lablunit)

        if gdat.boolbinsener:
            gdat.lablfluxunit = getattr(gmod.lablunitpara, 'lablfluxen00' + gdat.nameenerunit + 'unit')
            gdat.lablsbrtunit = getattr(gmod.lablunitpara, 'sbrten00' + gdat.nameenerunit + 'sterunit')

    gdat.lablexpo = r'$\epsilon$'
    gdat.lablexpounit = 'cm$^2$ s'
    
    gdat.lablprvl = '$p$'
    
    gdat.lablreds = 'z'
    gdat.lablmagt = 'm_R'
    
    gdat.lablper0 = 'P_0'
    gmod.scalper0plot = 'logt'
  
    gdat.labldglc = 'd_{gc}'
    gmod.scaldglcplot = 'logt'
    
    gdat.labldlos = 'd_{los}'
    gmod.scaldlosplot = 'logt'
    if gdat.typeexpr == 'ferm':
        gdat.labldlosunit = 'kpc'
        gdat.labllumi = r'L_{\gamma}'
    if gdat.typeexpr == 'chan':
        gdat.labldlosunit = 'Mpc'
        gdat.labllumi = r'L_{X}'
        gdat.labllum0 = r'L_{X, 0}'
    
    gdat.lablgeff = r'\eta_{\gamma}'
    gmod.scalgeffplot = 'logt'
    
    gmod.scallumiplot = 'logt'
    gdat.labllumiunit = 'erg s$^{-1}$'
    gdat.labllum0unit = 'erg s$^{-1}$'
    
    gdat.lablthet = r'\theta_{gc}'
    gmod.scalthetplot = 'self'
    
    gdat.lablphii = r'\phi_{gc}'
    gmod.scalphiiplot = 'self'
    
    setattr(gmod.lablrootpara, 'magf', 'B')
    setattr(gdat, 'scalmagfplot', 'logt')
    
    setattr(gmod.lablrootpara, 'per1', 'P_1')
    if gdat.typedata == 'inpt':
        gdat.minmpara.per0 = 1e-3
        gdat.maxmpara.per0 = 1e1
        gdat.minmpara.per1 = 1e-20
        gdat.maxmpara.per1 = 1e-10
        gdat.minmpara.per1 = 1e-20
        gdat.maxmpara.per1 = 1e-10
        gdat.minmpara.flux0400 = 1e-1
        gdat.maxmpara.flux0400 = 1e4
    setattr(gdat, 'scalper1plot', 'logt')
    setattr(gmod.lablrootpara, 'flux0400', 'S_{400}')
    setattr(gdat, 'scalflux0400plot', 'logt')
    
    for q in gdat.indxrefr:
        setattr(gmod.lablrootpara, 'aerr' + gdat.listnamerefr[q], r'\Delta_{%d}' % q)
    gdat.lablsigm = r'\sigma_l'
    gdat.lablgamm = r'\gamma_l'

    gdat.lablbcom = r'\eta'
    
    gdat.lablinfopost = 'D_{KL}'
    gdat.lablinfopostunit = 'nat'
    gdat.lablinfoprio = 'D_{KL,pr}'
    gdat.lablinfopriounit = 'nat'
    
    gdat.labllevipost = r'\ln P(D)'
    gdat.labllevipostunit = 'nat'
    gdat.lablleviprio = r'\ln P_{pr}(D)'
    gdat.labllevipriounit = 'nat'
    
    gdat.lablsind = 's'
    if gdat.boolbinsener:
        for i in gdat.indxenerinde:
            setattr(gmod.lablrootpara, 'sindcolr%04d' % i, 's_%d' % i)

    gdat.lablexpcunit = gdat.strgenerunit
    
    gdat.labllliktotl = r'\ln P(D|M)'
    
    gdat.labllpripena = r'\ln P(N)'
    
    gdat.lablasca = r'\theta_s'
    gdat.lablascaunit = gdat.lablgangunit
    gdat.lablacut = r'\theta_c'
    gdat.lablacutunit = gdat.lablgangunit
    
    gdat.lablmcut = r'M_{c,n}'
    gdat.lablmcutunit = r'$M_{\odot}$'
    
    gdat.lablmcutcorr = r'\bar{M}_{c,n}'
    gdat.lablmcutcorrunit = r'$M_{\odot}$'
    
    gdat.lablspec = gdat.lablflux
    gdat.lablspecunit = gdat.lablfluxunit
    gdat.lablspecplot = gdat.lablflux
    gdat.lablspecplotunit = gdat.lablfluxunit
    gdat.lablcnts = 'C'
    gdat.labldeltllik = r'\Delta_n \ln P(D|M)'
    gdat.labldiss = r'\theta_{sa}'
    gdat.labldissunit = gdat.lablgangunit
    
    gdat.lablrele = r'\langle|\vec{\alpha}_n \cdot \vec{\nabla} k_l| \rangle'
    
    gdat.lablrelc = r'\langle\vec{\alpha}_n \cdot \vec{\nabla} k_l \rangle'
    
    gdat.lablreld = r'\langle|\vec{\alpha}_n \cdot \vec{\nabla} k_d| \rangle'
    
    gdat.lablreln = r'\langle \Delta \theta_{pix} |\hat{\alpha}_n \cdot \vec{\nabla} k_l| / \alpha_{s,n} \rangle'
    
    gdat.lablrelm = r'\langle |\vec{\nabla}_{\hat{\alpha}} k_l| / \alpha_{s,n} \rangle'
    gdat.lablrelk = r'\langle |\vec{\nabla}_{\hat{\alpha}} k_l| / \alpha_{s,n} \rangle'
    gdat.lablrelf = r'\langle |\vec{\nabla}_{\hat{\alpha}} k_l| / \alpha_{s,n} \rangle / k_m'
    
    for q in gdat.indxrefr:
        for l in gmod.indxpopl:
            setp_varb(gdat, 'fdispop%dpop%d' % (l, q), minm=0., maxm=1., labl=['$F_{%d%d}$' % (l, q), ''], strgmodl=strgmodl)
            setp_varb(gdat, 'cmplpop%dpop%d' % (l, q), minm=0., maxm=1., labl=['$C_{%d%d}$' % (l, q), ''], strgmodl=strgmodl)
                    
    if gdat.typeexpr == 'chan':
        if gdat.anlytype == 'spec':
            gdat.minmspec = 1e-2
            gdat.maxmspec = 1e1
        else:
            gdat.minmspec = 1e-11
            gdat.maxmspec = 1e-7
    else:
        gdat.minmspec = 1e-11
        gdat.maxmspec = 1e-7
    
    if gdat.typeexpr == 'ferm':
        gdat.minmlumi = 1e32
        gdat.maxmlumi = 1e36
    elif gdat.typeexpr == 'chan':
        if gdat.typedata == 'inpt':
            gdat.minmlum0 = 1e42
            gdat.maxmlum0 = 1e46
        gdat.minmlumi = 1e41
        gdat.maxmlumi = 1e45
    
    if gdat.typeexpr == 'chan':
        gdat.minmdlos = 1e7
        gdat.maxmdlos = 1e9
    else:
        gdat.minmdlos = 6e3
        gdat.maxmdlos = 1.1e4
    
    if gdat.typeexpr == 'ferm':
        gdat.minmcnts = 1e1
        gdat.maxmcnts = 1e5
    if gdat.typeexpr == 'chan':
        if gdat.numbpixlfull == 1:
            gdat.minmcnts = 1e4
            gdat.maxmcnts = 1e8
        else:
            gdat.minmcnts = 1.
            gdat.maxmcnts = 1e3
    if gdat.typeexpr.startswith('HST_WFC3'):
        gdat.minmcnts = 1.
        gdat.maxmcnts = 1e3
    if gdat.typeexpr == 'fire':
        gdat.minmcnts = 1.
        gdat.maxmcnts = 1e3

    gdat.minmspecplot = gdat.minmspec
    gdat.maxmspecplot = gdat.maxmspec
    
    gdat.minmdeltllik = 1.
    gdat.maxmdeltllik = 1e3
    gdat.minmdiss = 0.
    gdat.maxmdiss = gdat.maxmgangdata * np.sqrt(2.)
    
    gdat.minmrele = 1e-3
    gdat.maxmrele = 1e1

    gdat.minmreln = 1e-3
    gdat.maxmreln = 1.

    gdat.minmrelk = 1e-3
    gdat.maxmrelk = 1.

    gdat.minmrelf = 1e-5
    gdat.maxmrelf = 1e-1

    gdat.minmrelm = 1e-3
    gdat.maxmrelm = 1e1

    gdat.minmreld = 1e-3
    gdat.maxmreld = 1e1

    gdat.minmrelc = 1e-3
    gdat.maxmrelc = 1.

    gdat.minmmcut = 3e7
    gdat.maxmmcut = 2e9
    gdat.minmmcutcorr = gdat.minmmcut
    gdat.maxmmcutcorr = gdat.maxmmcut

    if gdat.boolbindspat:
        gdat.minmbein = 0.
        gdat.maxmbein = 1. / gdat.anglfact
    
    # scalar variables
    if gdat.boolbindspat:
        gdat.minmdeflprof = 1e-3 / gdat.anglfact
        gdat.maxmdeflprof = 0.1 / gdat.anglfact
    
    #gdat.minmfracsubh = 0.
    #gdat.maxmfracsubh = 0.3
    #gmod.scalfracsubh = 'self'

    #gdat.minmmasshost = 1e10
    #gdat.maxmmasshost = 1e13
    #gmod.scalmasshost = 'self'
    #
    #gdat.minmmasssubh = 1e8
    #gdat.maxmmasssubh = 1e10
    #gmod.scalmasssubh = 'self'

    # collect groups of parameter indices into lists
    ## labels and scales for base parameters
    gmod.namepara.genrbase = []
    for name, k in gmod.indxpara.__dict__.items():
        
        #print('name')
        #print(name)
        #print('k')
        #print(k)
        
        if np.isscalar(k):
            gmod.namepara.genrbase.append(name)
    
    gmod.numbparagenrbase = len(gmod.namepara.genrbase)
    gmod.indxpara.genrbase = np.arange(gmod.numbparagenrbase)
    if not hasattr(gmod.indxpara, 'genrfull') or len(getattr(gmod.indxpara, 'genrfull', [])) != gmod.numbparagenrbase:
        gmod.indxpara.genrfull = np.arange(gmod.numbparagenrbase)
    numbelemindx = getattr(gmod.indxpara, 'numbelem', np.array([], dtype=int))
    numbelemindx = np.atleast_1d(numbelemindx) if np.isscalar(numbelemindx) or isinstance(numbelemindx, list) else numbelemindx
    if 'numbelem' not in gmod.indxpara.__dict__ or len(numbelemindx) != gmod.numbpopl:
        gmod.indxpara.numbelem = np.arange(gmod.numbpopl, dtype=int)

    if gdat.booldiag:
        for name in gmod.namepara.genrbase:
            if 'pop0pop0' in name:
                raise Exception('')

        if gmod.numbparagenrbase == 0:
            print('gmod.namepara.genrbase')
            print(gmod.namepara.genrbase)
            raise Exception('')

        if len(gmod.namepara.genrbase) == 0:
            raise Exception('')

    # base parameters to be perturbed
    gmod.indxpara.genrbasepert = gmod.indxpara.genrbase[gmod.numbpopl:]
    ## list of scalar variable names
    gmod.namepara.scal = list(gmod.namepara.genrbase) 
    gmod.namepara.scal += ['lliktotl']

    # derived parameters
    print('Determining the list of derived, fixed-dimensional parameter names...')
    gmod.namepara.genrelemextd = [[[] for g in gmod.indxparagenrelemsing[l]] for l in gmod.indxpopl]
    gmod.namepara.derielemextd = [[[] for k in gmod.indxparaderielemsing[l]] for l in gmod.indxpopl]
    gmod.namepara.genrelemflat = []
    gmod.namepara.derielemflat = []
    gmod.namepara.genrelemextdflat = []
    gmod.namepara.derielemextdflat = []
    for l in gmod.indxpopl:
        for g in gmod.indxparagenrelemsing[l]:
            gmod.namepara.genrelemflat.append(gmod.namepara.genrelem[l][g] + 'pop%d' % l)
            for d in range(gmod.maxmpara.numbelem[l]):
                gmod.namepara.genrelemextd[l][g].append(gmod.namepara.genrelem[l][g] + 'pop%d' % l + '%04d' % d)
        for k in gmod.indxparaderielemsing[l]:  
            gmod.namepara.derielemflat.append(gmod.namepara.derielemodim[l][k] + 'pop%d' % l)
            for d in range(gmod.maxmpara.numbelem[l]):
                gmod.namepara.derielemextd[l][k].append(gmod.namepara.derielemodim[l][k] + 'pop%d' % l + '%04d' % d)
        # Flatten in element-major order to match transdimensional indexing:
        # [elem0:x,y,defs,..., elem1:x,y,defs,...].
        for d in range(gmod.maxmpara.numbelem[l]):
            for g in gmod.indxparagenrelemsing[l]:
                gmod.namepara.genrelemextdflat.append(gmod.namepara.genrelemextd[l][g][d])
            for k in gmod.indxparaderielemsing[l]:
                gmod.namepara.derielemextdflat.append(gmod.namepara.derielemextd[l][k][d])

    if gdat.booldiag:
        if len(gmod.namepara.genrbase) == 0:
            raise Exception('')

    # list of element parameter names (derived and generative), counting label-degenerate element parameters only once 
    gmod.namepara.elemflat = []
    for l in gmod.indxpopl:
        gmod.namepara.elemflat.extend(gmod.namepara.elem[l])

    gmod.namepara.genrelemdefa = deepcopy(gmod.namepara.elemflat)
    if gdat.boolbinsener and gmod.boolelemlghtanyy:
        for strgfeat in ['sind', 'curv', 'expc'] + ['sindcolr%04d' % i for i in gdat.indxenerinde]:
            if not strgfeat in gmod.namepara.genrelemdefa:
                gmod.namepara.genrelemdefa.append(strgfeat)

    if gdat.booldiag:
        if len(gmod.namepara.genrbase) == 0:
            raise Exception('')

    # list of flattened generative element parameter names, counting label-degenerate element parameters only once
    gmod.namepara.genrelemkind = gmod.namepara.genrelemflat + gmod.namepara.derielemflat
    gmod.numbparagenrelemkind = len(gmod.namepara.genrelemkind)
    
    gmod.numbparagenrelemextdflat = len(gmod.namepara.genrelemextdflat)
    gmod.indxpara.genrelemextdflat = np.arange(gmod.numbparagenrelemextdflat)
    
    gmod.namepara.deribase = ['numbelemtotl']

    gmod.namepara.base = _dedup_names(gmod.namepara.genrbase + gmod.namepara.deribase)

    # list of parameter names (derived and generative), counting label-degenerate element parameters only once, element lists flattened
    gmod.namepara.kind = _dedup_names(gmod.namepara.base + gmod.namepara.genrelemflat + gmod.namepara.derielemflat)
    
    if gdat.booldiag:
        if np.unique(np.array(gmod.namepara.kind)).size != len(gmod.namepara.kind):
            print('')
            print('')
            print('')
            print('gmod.namepara.kind')
            print(gmod.namepara.kind)
            print('gmod.namepara.base')
            print(gmod.namepara.base)
            print('gmod.namepara.genrelemflat')
            print(gmod.namepara.genrelemflat)
            print('gmod.namepara.derielemflat')
            print(gmod.namepara.derielemflat)
            raise Exception('np.unique(np.array(gmod.namepara.kind)).size != len(gmod.namepara.kind)')

    gmod.numbparakind = len(gmod.namepara.kind)
    gmod.indxparakind = np.arange(gmod.numbparakind)

    # list of generative parameter names, separately including all label-degenerate element parameters, element lists flattened
    # Each extended element slot must remain distinct in the generative
    # parameter vector. Deduplicating here truncates the parameter vector in
    # sparse HST lens runs and misaligns element bookkeeping.
    gmod.namepara.genrscalfull = np.array(gmod.namepara.genrbase + gmod.namepara.genrelemextdflat)
    gmod.numbparagenr = len(gmod.namepara.genrscalfull)
    gmod.indxpara.genrfull = np.arange(gmod.numbparagenr)

    # list of generative parameter names, counting label-degenerate element parameters only once, element lists flattened
    gmod.listnameparagenrscal = _dedup_names(gmod.namepara.genrbase + gmod.namepara.genrelemflat)
    
    # list of parameter names (derived and generative), element lists flattened
    gmod.namepara.para = _dedup_names(gmod.namepara.base + gmod.namepara.genrelemextdflat + gmod.namepara.derielemextdflat)
    
    if gmod.numbpopl > 0:
        gmod.namepara.scal += ['lpripena']
    if False and gmod.boolelemsbrtdfncanyy:
        for strgbins in ['lowr', 'higr']:
            gmod.namepara.scal += ['histcntp%sdfncen00evt0' % strgbins]
            gmod.namepara.scal += ['histcntp%sdfncsubten00evt0' % strgbins]
        for i in gdat.indxener:
            gmod.namepara.scal += ['fracsdenmeandarkdfncsubten%02d' % i]
        gmod.namepara.scal += ['booldfncsubt']
    
    if strgmodl == 'fitt':
        if gmod.numbpopl > 0:
            for q in gdat.indxrefr:
                if gdat.boolasscrefr[q]:
                    for l in gmod.indxpopl:
                        gmod.namepara.scal += ['cmplpop%dpop%d' % (l, q)]
                        gmod.namepara.scal += ['fdispop%dpop%d' % (q, l)]
    
    gmod.numbvarbscal = len(gmod.namepara.scal)
    gmod.indxvarbscal = np.arange(gmod.numbvarbscal)
    
    if gdat.booldiag:
        if len(gmod.namepara.genrbase) == 0:
            raise Exception('')

    # determine total label
    gmod.namepara.glob = gmod.namepara.kind + gmod.namepara.genrelemextdflat + gmod.namepara.derielemextdflat
    gmod.namepara.glob += ['cntpmodl']
    for l in gmod.indxpopl:
        for g in gmod.indxparagenrelemsing[l]:
            if not gmod.namepara.genrelem[l][g] in gmod.namepara.glob:
                gmod.namepara.glob.append(gmod.namepara.genrelem[l][g])
                if l < len(gmod.namepara.derielemodim) and g < len(gmod.namepara.derielemodim[l]):
                    gmod.namepara.glob.append(gmod.namepara.derielemodim[l][g])
    
    if gdat.typeverb > 1:
        print('gmod.namepara.base')
        print(gmod.namepara.base)
        print('gmod.namepara.kind')
        print(gmod.namepara.kind)
        print('gmod.namepara.genrelemextdflat')
        print(gmod.namepara.genrelemextdflat)
        print('gmod.namepara.derielemextdflat')
        print(gmod.namepara.derielemextdflat)
        print('gmod.namepara.glob')
        print(gmod.namepara.glob)
        print('gmod.namepara.genrelem')
        print(gmod.namepara.genrelem)
        print('gmod.namepara.derielemodim')
        print(gmod.namepara.derielemodim)
        print('gmod.indxparagenrelemsing')
        print(gmod.indxparagenrelemsing)
        print('gmod.namepara.glob')
        print(gmod.namepara.glob)
    
    for name in gmod.namepara.glob:
        
        # set default scaling to 'self'
        if not hasattr(gmod.scalpara, name):
            setattr(gmod.scalpara, name, 'self')
        
        # set default number of bins to 10
        if not hasattr(gmod.numbbinspara, name):
            setattr(gmod.numbbinspara, name, 10)

    if not hasattr(gmod.indxpara, 'genrelem'):
        gmod.indxpara.genrelem = np.arange(0, dtype=int)
    if gmod.numbpopl > 0:
        gmod.indxpara.genrelem = gmod.numbparagenrbase + np.arange(gmod.numbparagenrelem)
    else:
        gmod.indxpara.genrelem = np.arange(0, dtype=int)

    print('gmod.namepara.genrelem')
    print(gmod.namepara.genrelem)
    gmod.namepara.genr = np.concatenate((gmod.namepara.genrbase, gmod.namepara.genrelemextdflat))

    # array of indices of all (base and transdimensional) generative parameters
    gmod.indxpara.genr = np.concatenate((gmod.indxpara.genrbase, gmod.indxpara.genrelem))

    if gdat.booldiag:
        if len(gmod.namepara.genrbase) == 0:
            raise Exception('')
    
    ## arrays of parameter features (e.g., gmod.minmpara, maxm, labl, scal, etc.)
    print('Constructing arrays of parameter features such as minima, maxima, labels, scalings, etc...')
    for strgfeatpara in liststrgfeatparalist:
        
        if strgfeatpara == 'name':
            # names are the feature index itself, so only the array type needs to be fixed here
            gmod.namepara.genrbase = np.array(gmod.namepara.genrbase)
            continue

        gmodtypefeat = getattr(gmod, strgfeatpara + 'para')
                
        ### elements
        #for strgtypepara in gdat.liststrgtypepara:
        #    listname = getattr(gmod.namepara, strgtypepara + 'elem')
        #    listfeat = [[] for l in gmod.indxpopl]
        #    listfeatflat = []

        #    for l in gmod.indxpopl:
        #        
        #        numb = getattr(gmod, 'numbpara' + strgtypepara + 'elemsing')[l]
        #        listfeat[l] = [[] for k in range(numb)]
        #        for k in range(numb):
        #            scal = getattr(gmod.scalpara, listname[l][k])
        #            if featpara == 'fact' and not (scal == 'self' or scal == 'logt'):
        #                continue
        #            if featpara == 'mean' and (scal != 'gaus' and scal != 'lnor'):
        #                continue
        #            if featpara == 'stdv' and (scal != 'gaus' and scal != 'lnor'):
        #                continue
        #            
        #            if strgtypepara == 'genr':
        #                strgextn = 'pop%d' % l
        #            else:
        #                strgextn = ''
        #            print('featpara')
        #            print(featpara)
        #            print('listname')
        #            print(listname)
        #            listfeat[l][k] = getattr(gmodtypefeat, listname[l][k] + strgextn)
        #            listfeatflat.append(listfeat[l][k])
        #    setattr(gmodtypefeat, strgtypepara + 'elem', listfeat)
        #    setattr(gmodtypefeat, strgtypepara + 'elemflat', listfeatflat)
        
        if gdat.booldiag:
            if gmod.numbparagenrbase == 0:
                raise Exception('')
    
        # parameter subgroups (sgrp)
        # gdat.liststrgsgrppara is whatever follows gdat.liststrgfeatparalist after the dot (e.g., genrbase, genr)
        gdat.liststrgsgrppara = list(gmod.namepara.__dict__.keys())

        for strgsgrppara in gdat.liststrgsgrppara:
            
            if not strgsgrppara in ['genrbase', 'genr', 'numbelem', 'deribase', 'kind']:
                continue

            listtemp = getattr(gmod.namepara, strgsgrppara)
            if listtemp is None:
                listtemp = []
            if len(listtemp) == 0:
                setattr(gmodtypefeat, strgsgrppara, np.array([], dtype=object))
                continue

            if isinstance(listtemp[0], list):
                numbiter = len(listtemp)
                listname = listtemp
            else:
                numbiter = 1
                listname = [listtemp]

            for k in range(numbiter):
                
                feat = [0. for name in listname[k]]
                for n, name in enumerate(listname[k]):
                    
                    if hasattr(gmodtypefeat, name):
                        feat[n] = getattr(gmodtypefeat, name)
                    
                feat = np.array(feat, dtype=object)

                setattr(gmodtypefeat, strgsgrppara, feat)
    
    # dictionaries
    gmod.indxpara.kindscal = {}
    gmod.indxpara.genrbasescal = {}
    for scaltype in gdat.listscaltype:
        gmod.indxpara.kindscal[scaltype] = np.where(scaltype == gmod.scalpara.kind)[0]
        gmod.indxpara.genrbasescal[scaltype] = np.where(scaltype == gmod.scalpara.genrbase)[0]
    
    for strgfeatpara in liststrgfeatparalist:
        gmodtypefeat = getattr(gmod, strgfeatpara + 'para')
        if not isinstance(gmodtypefeat.genrbase, np.ndarray):
            raise TypeError('%spara.genrbase must be a numpy array after feature-array construction.' % strgfeatpara)

        dicttemp = dict()
        for scaltype in gdat.listscaltype:
            dicttemp[scaltype] = gmodtypefeat.genrbase[gmod.indxpara.genrbasescal[scaltype]]
        setattr(gmodtypefeat, 'genrbasescal', dicttemp)

    if gdat.booldiag:
        if len(gmod.namepara.genrbase) == 0:
            raise Exception('')

    ## population groups
    ### number of elements
    for strgvarb in ['numbelem', 'meanelem']:
        listindxpara = []
        if strgmodl == 'true':
            listpara = []
        for strg, valu in gmod.indxpara.__dict__.items():
            if strg.startswith(strgvarb + 'p'):
                listindxpara.append(valu)
                if strgmodl == 'true':
                    if hasattr(gmod.this, strg):
                        listpara.append(getattr(gmod.this, strg))
                    elif hasattr(gdat, 'true' + strg):
                        listpara.append(getattr(gdat, 'true' + strg))
                    else:
                        listpara.append(0)
        listindxpara = np.array(listindxpara)
        setattr(gmod.indxpara, strgvarb, listindxpara)
        if strgmodl == 'true':
            listpara = np.array(listpara)
            setattr(gmod, strgvarb, listpara)
        
    ### parameters of priors for element parameters
    gmod.indxpara.prioelem = []
    for strg, valu in gmod.indxpara.__dict__.items():
        if strg == 'dist' and np.isscalar(valu):
            gmod.indxpara.prioelem.append(valu)
    gmod.indxpara.prioelem = np.array(gmod.indxpara.prioelem) 
    
    ### hyperparameters
    if not hasattr(gmod, 'typemodltran') or gmod.typemodltran is None:
        gmod.typemodltran = 'pois'
    if not hasattr(gmod.indxpara, 'meanelem'):
        gmod.indxpara.meanelem = np.array([], dtype=int)
    if gmod.typemodltran == 'pois':
        gmod.indxpara.hypr = np.array(list(gmod.indxpara.prioelem) + list(gmod.indxpara.meanelem))
    else:
        gmod.indxpara.hypr = gmod.indxpara.prioelem
        
    ## generative base parameter indices for each scaling
    gmod.indxpara.genrbasescal = dict()
    for scaltype in gdat.listscaltype:
        gmod.indxpara.genrbasescal[scaltype] = np.where(np.array(gmod.scalpara.genrbase) == scaltype)[0]
    
    if gdat.booldiag:
        if np.where(gmod.scalpara.genrbase == 0)[0].size > 0:
            print('')
            print('')
            print('')
            print('gmod.scalpara.genrbase')
            print(gmod.scalpara.genrbase)
            raise Exception('np.where(gmod.scalpara.genrbase == 0)[0].size > 0')
    

def retr_liststrgcnfgprev(strgcnfg, pathbase):
    
    # list of self-contained PCAT runs
    pathruns = os.path.normpath(os.fspath(pathbase))
    if os.path.basename(pathruns) != 'pcat_runs':
        pathruns = os.path.join(pathruns, 'pcat_runs')
    if not os.path.isdir(pathruns):
        return []
    liststrgcnfg = fnmatch.filter(os.listdir(pathruns), '2*')
    
    liststrgcnfgprev = []
    for strgcnfg in liststrgcnfg:
        if os.path.isdir(retr_pathrun(pathbase, strgcnfg)) and \
                chec_statfile(pathbase, strgcnfg, 'gdatmodipost', typeverb=0) and \
                strgcnfg + '_' + strgcnfg[16:].split('_')[-1] == strgcnfg[16:]:
            liststrgcnfgprev.append(strgcnfg) 
    
    liststrgcnfgprev.sort()

    return liststrgcnfgprev


def make_legd(axis, offs=None, loca=1, numbcols=1, ptch=None, line=None):
   
    hand, labl = axis.get_legend_handles_labels()
    legd = axis.legend(hand, labl, fancybox=True, frameon=True, bbox_to_anchor=offs, bbox_transform=axis.transAxes, ncol=numbcols, loc=loca, labelspacing=1, handlelength=2)
    legd.get_frame().set_fill(True)
    legd.get_frame().set_facecolor('white')


def setp_namevarbsing(gdat, gmod, strgmodl, strgvarb, popl, ener, dqlt, back, isfr, iele):
    
    if popl == 'full':
        indxpopltemp = gmod.indxpopl
    elif popl != 'none':
        indxpopltemp = [popl]
    
    if ener == 'full':
        indxenertemp = gdat.indxener
    elif ener != 'none':
        indxenertemp = [ener]
    
    if dqlt == 'full':
        indxdqlttemp = gdat.indxdqlt
    elif dqlt != 'none':
        indxdqlttemp = [dqlt]
    
    if isfr == 'full':
        indxisfrtemp = gmod.indxisfr
    elif isfr != 'none':
        indxisfrtemp = [isfr]
    
    if back == 'full':
        gmod.indxbacktemp = gmod.indxback
    elif isinstance(back, int):
        gmod.indxbacktemp = np.array([back])
    
    liststrgvarb = []
    if iele != 'none':
        for l in gmod.indxpopl:
            if iele == 'full':
                if hasattr(gmod.maxmpara, 'numbelemtotl'):
                    numbelemmaxm = gmod.maxmpara.numbelemtotl
                elif hasattr(gmod.maxmpara, 'numbelem'):
                    numbelemmaxm = gmod.maxmpara.numbelem[l]
                else:
                    numbelemmaxm = getattr(gmod.maxmpara, 'numbelempop%d' % l, 3)
                listiele = np.arange(numbelemmaxm)
            else:
                listiele = [iele]
            for k in listiele:
                liststrgvarb.append(strgvarb + 'pop%d%04d' % (l, k))
    
    if popl != 'none' and ener == 'none' and dqlt == 'none' and back == 'none' and iele == 'none':
        for l in indxpopltemp:
            liststrgvarb.append(strgvarb + 'pop%d' % l)
    
    if popl == 'none' and ener == 'none' and dqlt == 'none' and back == 'none' and isfr != 'none':
        for e in indxisfrtemp:
            liststrgvarb.append(strgvarb + 'isf%d' % e)
    
    if popl == 'none' and ener != 'none' and dqlt != 'none' and back == 'none':
        for i in indxenertemp:
            for m in indxdqlttemp:
                liststrgvarb.append(strgvarb + 'en%02devt%d' % (i, m))
    
    if popl == 'none' and ener != 'none' and dqlt == 'none' and back != 'none':
        for c in gmod.indxbacktemp:
            for i in indxenertemp:
                liststrgvarb.append(strgvarb + 'back%04den%02d' % (c, i))
    
    if popl == 'none' and ener == 'none' and dqlt == 'none' and back != 'none':
        for c in gmod.indxbacktemp:
            liststrgvarb.append(strgvarb + 'back%04d' % c)
    
    if popl == 'none' and ener != 'none' and dqlt == 'none' and back == 'none':
        for i in indxenertemp:
            liststrgvarb.append(strgvarb + 'en%02d' % i)
    
    if popl == 'none' and ener == 'none' and dqlt == 'none' and back == 'none' and isfr == 'none':
        liststrgvarb.append(strgvarb)
    
    if gdat.booldiag:
        for strgvarb in liststrgvarb:
            if liststrgvarb.count(strgvarb) != 1:
                print('')
                print('')
                print('')
                print('liststrgvarb')
                print(liststrgvarb)
                print('popl')
                print(popl)
                print('ener')
                print(ener)
                print('dqlt')
                print(dqlt)
                print('back')
                print(back)
                print('isfr')
                print(isfr)
                print('iele')
                print(iele)
                raise Exception('liststrgvarb.count(strgvarb) != 1')
    
    return liststrgvarb


def setp_varb(gdat, \
              strgvarbbase, \
              
              valu=None, \
              
              minm=None, \
              maxm=None, \
              limt=None, \
              
              mean=None, \
              stdv=None, \
              
              scal=None, \
              
              bctr=None, \
              blim=None, \
              numbbins=None, \
              
              labl=None, \
              cmap=None, \
              
              popl='none', \
              ener='none', \
              dqlt='none', \
              back='none', \
              isfr='none', \
              iele='none', \
              
              boolinvr=False, \
              strgmodl=None, \
              strgstat=None, \
             ):
    '''
    Set up variable values across all models (true and fitting) as well as all populations, energy bins, 
    event bins, background components, and Sersic components 
    '''
    
    if limt is not None and (minm is not None or maxm is not None): 
        print('')
        print('')
        print('')
        raise Exception('limt is not None and (minm is not None or maxm is not None)')
    
    if limt is not None:
        minm = limt[0]
        maxm = limt[1]
    
    if valu is not None:
        if minm is not None:
            if minm > valu:
                print('')
                print('')
                print('')
                raise Exception('minm > valu')
        if maxm is not None:
            if maxm < valu:
                print('')
                print('')
                print('')
                raise Exception('maxm < valu')

    # determine the list of models
    if strgmodl is None:
        if gdat.typedata == 'simu':
            liststrgmodl = ['true', 'fitt', 'plot']
        else:
            liststrgmodl = ['fitt', 'plot']
    else:
        if strgmodl == 'true' or strgmodl == 'plot' or strgmodl == 'refr':
            liststrgmodl = [strgmodl]
        else:
            liststrgmodl = ['fitt', 'plot']
    
    # Only create a fresh gdat.fitt if it doesn't exist or is empty
    if not hasattr(gdat, 'fitt') or len(vars(gdat.fitt)) == 0:
        gdat.fitt = tdpy.gdatstrt()
    
    for strgmodl in liststrgmodl:
        
        if strgmodl == 'plot':
            gmod = gdat.fitt
            gmodoutp = gdat
        else:
            gmod = getattr(gdat, strgmodl)
            gmodoutp = gmod

        # get the list of names of the variable
        liststrgvarbnone = setp_namevarbsing(gdat, gmod, strgmodl, strgvarbbase, popl, ener, dqlt, back, isfr, 'none')
        
        if iele != 'none':
            liststrgvarb = setp_namevarbsing(gdat, gmod, strgmodl, strgvarbbase, popl, ener, dqlt, back, isfr, iele)
        else:
            liststrgvarb = liststrgvarbnone
        
        # set the values of each variable in the list
        for strgvarb in liststrgvarb:
            if minm is not None:
                setp_varbcore(gdat, strgmodl, gmodoutp, strgvarb, minm, 'minmpara')
            
            if maxm is not None:
                setp_varbcore(gdat, strgmodl, gmodoutp, strgvarb, maxm, 'maxmpara')
            
            if mean is not None:
                setp_varbcore(gdat, strgmodl, gmodoutp, strgvarb, mean, 'meanpara')
            
            if stdv is not None:
                setp_varbcore(gdat, strgmodl, gmodoutp, strgvarb, stdv, 'stdvpara')
            
            if bctr is not None:
                setp_varbcore(gdat, strgmodl, gmodoutp, strgvarb, bctr, 'bctrpara')
            
            if blim is not None:
                setp_varbcore(gdat, strgmodl, gmodoutp, strgvarb, blim, 'blimpara')
            
            if cmap is not None:
                setp_varbcore(gdat, strgmodl, gmodoutp, strgvarb, cmap, 'cmappara')
            
            if valu is not None:
                if strgstat is None:
                    setp_varbcore(gdat, strgmodl, gmodoutp, strgvarb, valu, '')
                elif strgstat == 'this':
                    setp_varbcore(gdat, strgmodl, gmodoutp, strgvarb, valu, 'this')
                else:
                    raise Exception('')

            if scal is not None:
                setp_varbcore(gdat, strgmodl, gmodoutp, strgvarb, scal, 'scalpara')
                
            if labl is not None:
                
                if len(labl) != 2 or not isinstance(labl[0], str) and isinstance(labl[1], str):
                    print('')
                    print('')
                    print('')
                    raise Exception('labl input to setp_varb() has an issue.')

                setp_varbcore(gdat, strgmodl, gmodoutp, strgvarb, labl[0], 'lablrootpara')
                setp_varbcore(gdat, strgmodl, gmodoutp, strgvarb, labl[1], 'lablunitpara')
                labltotl = tdpy.retr_labltotl(labl[0], labl[1])
                setp_varbcore(gdat, strgmodl, gmodoutp, strgvarb, labltotl, 'labltotlpara')
            
            if numbbins is not None:
                setp_varbcore(gdat, strgmodl, gmodoutp, strgvarb, numbbins, 'numbbinspara')
                
            # create limtpara, binspara, indxpara, meanpara, deltpara, etc.
            if minm is not None and maxm is not None or mean is not None and stdv is not None:
                
                if numbbins is None:
                    if isinstance(minm, int) and isinstance(maxm, int):
                        numbbins = maxm - minm + 1
                    else:
                        numbbins = 10

                if gdat.booldiag:
                    if numbbins is None:
                        print('')
                        print('')
                        print('')
                        raise Exception('numbbins is None')

                # determine minima and maxima for Gaussian or log-Gaussian distributed parameters
                if mean is not None:
                    minm = mean - gdat.numbstdvgaus * stdv
                    maxm = mean + gdat.numbstdvgaus * stdv
                
                # uniformly-distributed
                if scal == 'self' or scal == 'drct' or scal == 'pois' or scal == 'gaus' or scal is None:
                    binsunif = np.linspace(minm, maxm, numbbins + 1)
                # 'temp' fix below, every scal should be different
                elif scal == 'logt' or scal == 'powr':
                    binsunif = np.linspace(np.log10(minm), np.log10(maxm), numbbins + 1)
                    if gdat.booldiag:
                        if minm <= 0.:
                            print('')
                            print('')
                            print('')
                            print('minm')
                            print(minm)
                            print('scal')
                            print(scal)
                            raise Exception('minm <= 0 but scal == logt or scal == powr.')
                elif scal == 'asnh':
                    binsunif = np.linspace(np.arcsinh(minm), np.arcsinh(maxm), numbbins + 1)
                else:
                    print('scal')
                    print(scal)
                    raise Exception('')
                
                if boolinvr:
                    binsunif = binsunif[::-1]
                
                bctrunif = arithmetic_midpoint(binsunif[1:], binsunif[:-1], divide=True)
                
                if scal == 'self' or scal == 'drct' or scal == 'pois' or scal == 'gaus' or scal is None:
                    bctr = bctrunif
                    blim = binsunif
                    minmunif = minm
                    maxmunif = maxm
                if scal == 'logt' or scal == 'powr':
                    bctr = 10**bctrunif
                    blim = 10**binsunif
                    minmunif = np.log10(minm)
                    maxmunif = np.log10(maxm)
                if scal == 'asnh':
                    bctr = np.sinh(bctrunif)
                    blim = np.sinh(binsunif)
                    minmunif = np.arcsinh(minm)
                    maxmunif = np.arcsinh(maxm)
                
                indxbins = np.arange(numbbins)

                delt = np.diff(blim) 
                limt = np.array([minm, maxm]) 
                
                # 'self' is not yet defined
                if (scal == 'asnh' or scal == 'logt' or scal == 'powr'):
                    
                    if gdat.typeverb > 1:
                        print('Setting the tick labels for the non-linear axis for %s' % strgvarb)
                        print('minm')
                        print(minm)
                        print('maxm')
                        print(maxm)
                        print('scal')
                        print(scal)

                    listvalutickmajr, listlabltickmajr, listvalutickminr, listlabltickminr = tdpy.retr_valulabltick(minm, maxm, scal)
                    
                    if gdat.typeverb > 1:
                        print('listlabltickmajr')
                        print(listlabltickmajr)
                        print('listvalutickmajr')
                        print(listvalutickmajr)
                        print('listlabltickminr')
                        print(listlabltickminr)
                        print('listvalutickminr')
                        print(listvalutickminr)

                    setattr(gmodoutp.labltickmajrpara, strgvarb, listlabltickmajr)
                    setattr(gmodoutp.valutickmajrpara, strgvarb, listvalutickmajr)
                    setattr(gmodoutp.labltickminrpara, strgvarb, listlabltickminr)
                    setattr(gmodoutp.valutickminrpara, strgvarb, listvalutickminr)
                
                #labltick = np.empty(gdat.numbtickcbar, dtype=object)
                #for k in range(gdat.numbtickcbar):
                #    if scal == 'asnh':
                #        valutick[k] = np.sinh(tickunif[k])
                #    if scal == 'logt' or scal == 'powr':
                #        valutick[k] = 10**(tickunif[k])

                #    # avoid very small, but nonzero central values in the residual count color maps
                #    if strgcbar == 'cntpresi' and np.fabs(valutick[k]) < 1e-5:
                #        valutick[k] = 0.

                #    if strgcbar == 'cntpdata' and np.amax(valutick) > 1e3:
                #        labltick[k] = '%d' % valutick[k]
                #    else:
                #        labltick[k] = '%.3g' % valutick[k]

                setattr(gmodoutp.indxbinspara, strgvarb, indxbins)
                setattr(gmodoutp.numbbinspara, strgvarb, numbbins)
                setattr(gmodoutp.limtpara, strgvarb, limt)
                setattr(gmodoutp.blimpara, strgvarb, blim)
                setattr(gmodoutp.bctrpara, strgvarb, bctr)
                setattr(gmodoutp.deltpara, strgvarb, delt)
       

def setp_varbcore(gdat, strgmodl, gdattemptemp, strgvarbtemp, valu, strgtake):
    
    if strgtake == '':
        gdattemp = gdattemptemp
    else:
        # Check if the attribute exists; if not, create an empty object to hold it
        if not hasattr(gdattemptemp, strgtake):
            # Use repository-wide gdat container so downstream pickling remains valid.
            setattr(gdattemptemp, strgtake, tdpy.gdatstrt())
        gdattemp = getattr(gdattemptemp, strgtake)

    if hasattr(gdattemp, strgvarbtemp):
        valutemp = getattr(gdattemp, strgvarbtemp)
        if gdat.typeverb > 0:
            print('Received custom value for variable %s, model %s, and feature %s: %s' % (strgvarbtemp, strgmodl, strgtake, valutemp))
    else:
        if strgvarbtemp.startswith('beinh') or strgvarbtemp.startswith('cntpmod'):
            print('Setting default value for variable %s, model %s, and feature %s: %s' % (strgvarbtemp, strgmodl, strgtake, valu))
        setattr(gdattemp, strgvarbtemp, valu)


def intp_sinc(gdat, xpos, ypos):

    intpsinc = 4. * gdat.numbsidepsfn**2 * np.sum(gdat.temppsfn * sinc(gdat.numbsidepsfn * (gdat.gridpsfnxpos + xpos) - gdat.gridpsfnxpos) * \
                                                                                      sinc(gdat.numbsidepsfn * (gdat.gridpsfnypos + ypos) - gdat.gridpsfnypos))

    return intpsinc


def retr_fluxbrgt(gdat, xpos, ypos, flux):

    if xpos.size == 0:
        fluxbrgt = np.array([0.])
        fluxbrgtassc = np.array([0.])
    else:
        indxbrgt = np.argmax(flux)
        fluxbrgt = flux[indxbrgt]

    return fluxbrgt, fluxbrgtassc


def init_figr(gdat, gdatmodi, strgpdfn, strgplot, strgstat, strgmodl, indxenerplot, indxdqltplot, indxpoplplot):
    
    figrsize = (gdat.plotsize, gdat.plotsize)
    figr, axis = plt.subplots(figsize=figrsize)
    
    nameplot = strgplot

    if gdat.numbener > 1:
        nameplot += 'en%02d' % gdat.indxenerincl[indxenerplot]
    
    if gdat.numbener > 1:
        if indxdqltplot == -1:
            nameplot += 'evtA'
        else:
            nameplot += 'evt%d' % gdat.indxdqltincl[indxdqltplot]
    
    if gdat.fitt.numbpopl > 1:
        if indxpoplplot == -1:
            nameplot += 'popA'
        else:
            nameplot += 'pop%d' % indxpoplplot

    path = retr_plotpath(gdat, gdatmodi, strgpdfn, strgstat, strgmodl, nameplot)
    
    lablx = getattr(getattr(gdat.fitt, 'labltotlpara', tdpy.gdatstrt()), 'xpospop0', r'$x$')
    lably = getattr(getattr(gdat.fitt, 'labltotlpara', tdpy.gdatstrt()), 'ypospop0', r'$y$')
    axis.set_xlabel(lablx)
    axis.set_ylabel(lably)
    titl = ''
    if indxenerplot is not None and gdat.numbener > 1 and strgplot.endswith('cnts'):
        titl = gdat.strgener[indxenerplot]
    if indxdqltplot is not None and gdat.numbdqlt > 1 and strgplot.endswith('cnts'):
        titl += ' ' + gdat.strgdqlt[indxdqltplot]
    axis.set_title(titl)

    return figr, axis, path


def draw_frambndr(gdat, axis):
    
    outr = max(gdat.frambndrmodl, gdat.frambndrdata)
    axis.set_xlim([-outr, outr])
    axis.set_ylim([-outr, outr])
    innr = min(gdat.frambndrmodl, gdat.frambndrdata)
    axis.axvline(innr, ls='--', alpha=gdat.alphbndr, color='black')
    axis.axvline(-innr, ls='--', alpha=gdat.alphbndr, color='black')
    axis.axhline(innr, ls='--', alpha=gdat.alphbndr, color='black')
    axis.axhline(-innr, ls='--', alpha=gdat.alphbndr, color='black')


def retr_imag(gdat, axis, maps, strgstat, strgmodl, strgcbar, indxenerplot=None, indxdqltplot=-1, booltdim=False, imag=None):
    
    draw_frambndr(gdat, axis)
    if not hasattr(gdat, 'numbpixlfull'):
        gdat.numbpixlfull = gdat.numbpixl
    if not hasattr(gdat, 'numbsidecart'):
        gdat.numbsidecart = int(np.sqrt(gdat.numbpixlfull))
    if not hasattr(gdat, 'exttrofi'):
        gdat.exttrofi = [gdat.minmxpos, gdat.maxmxpos, gdat.minmypos, gdat.maxmypos]
    if not hasattr(gdat, 'alphmaps'):
        gdat.alphmaps = 1.
    if not hasattr(gdat, 'scalpara'):
        gdat.scalpara = tdpy.gdatstrt()
    if not hasattr(gdat, 'cmappara'):
        gdat.cmappara = tdpy.gdatstrt()
    if not hasattr(gdat, 'minmpara'):
        gdat.minmpara = tdpy.gdatstrt()
    if not hasattr(gdat, 'maxmpara'):
        gdat.maxmpara = tdpy.gdatstrt()
    
    # take the relevant energy and PSF bins
    if indxenerplot is not None:
        if indxdqltplot == -1:
            maps = np.sum(maps[indxenerplot, ...], axis=1)
        else:
            maps = maps[indxenerplot, :, indxdqltplot]
    
    # project the map to 2D
    if gdat.typepixl == 'heal':
        maps = tdpy.retr_cart(maps, indxpixlrofi=gdat.indxpixlrofi, numbsideinpt=gdat.numbsideheal, \
                                                                    minmxpos=gdat.anglfact*gdat.minmxposdata, maxmxpos=gdat.anglfact*gdat.maxmxposdata, \
                                                                    minmypos=gdat.anglfact*gdat.minmyposdata, maxmypos=gdat.anglfact*gdat.maxmyposdata)
    
    boolmapscartready = maps.ndim >= 2 and maps.shape[0] == gdat.numbsidecart and maps.shape[1] == gdat.numbsidecart
    if boolmapscartready and maps.ndim > 2:
        maps = np.mean(maps, axis=tuple(range(2, maps.ndim)))

    if gdat.typepixl == 'cart' and not boolmapscartready:
        shap = [gdat.numbsidecart] + list(maps.shape)
        shap[1] = gdat.numbsidecart
        shapflat = list(maps.shape)
        shapflat[0] = gdat.numbpixlfull
        mapstemp = np.zeros(shapflat)
        if maps.size == gdat.indxpixlrofi.size:
            mapstemp[gdat.indxpixlrofi, ...] = maps
        else:
            mapstemp[:, ...] = maps
        maps = mapstemp.reshape(shap).swapaxes(0, 1)

    # Fermi-LAT maps are stored in a mirrored orientation and must be flipped for on-sky display.
    if gdat.typeexpr == 'ferm':
        maps = np.fliplr(maps)

    if maps.ndim > 2:
        maps = np.mean(maps, axis=tuple(range(2, maps.ndim)))

    # rescale the map
    if strgmodl is not None:
        gmod = getattr(gdat, strgmodl)
    else:
        gmod = gdat

    if not hasattr(gdat.scalpara, strgcbar):
        setattr(gdat.scalpara, strgcbar, getattr(gmod, 'scal' + strgcbar, 'self'))
    if not hasattr(gdat.cmappara, strgcbar):
        setattr(gdat.cmappara, strgcbar, 'viridis')
    if not hasattr(gdat.minmpara, strgcbar):
        setattr(gdat.minmpara, strgcbar, float(np.nanmin(maps)))
    if not hasattr(gdat.maxmpara, strgcbar):
        maxmtemp = float(np.nanmax(maps))
        minmtemp = getattr(gdat.minmpara, strgcbar)
        if maxmtemp <= minmtemp:
            maxmtemp = minmtemp + 1.
        setattr(gdat.maxmpara, strgcbar, maxmtemp)

    scal = getattr(gdat.scalpara, strgcbar)
    cmap = getattr(gdat.cmappara, strgcbar)
    vmin = getattr(gdat.minmpara, strgcbar)
    vmax = getattr(gdat.maxmpara, strgcbar)
    if scal == 'asnh':
        maps = np.arcsinh(maps)
        vmin = np.arcsinh(vmin)
        vmax = np.arcsinh(vmax)
    if scal == 'logt':
        minmlogt = 1e-300
        maps = np.log10(np.maximum(maps, minmlogt))
        vmin = np.log10(max(vmin, minmlogt))
        vmax = np.log10(max(vmax, minmlogt))
    if imag is None:
        imag = axis.imshow(maps, cmap=cmap, origin='lower', extent=gdat.exttrofi, interpolation='nearest', vmin=vmin, vmax=vmax, alpha=gdat.alphmaps)
        return imag
    else:
        imag.set_data(maps)
    

def make_cbar(gdat, axis, imag, strgvarb):
    
    # make a color bar
    cbar = plt.colorbar(imag, ax=axis, fraction=0.05, aspect=15)
    from matplotlib.ticker import FuncFormatter

    scale = getattr(getattr(gdat, 'scalpara', None), strgvarb, 'self')
    if scale in ('asnh', 'logt'):
        inverse = np.sinh if scale == 'asnh' else lambda value: 10. ** value
        cbar.formatter = FuncFormatter(lambda value, position: '%.3g' % inverse(value))
        cbar.update_ticks()
    labels = {'cntpdata': 'Data / model [native units]', 'cntpmodl': 'Model [native units]',
              'cntpresi': 'Data - model [native units]', 'llikmaps': 'Log likelihood'}
    if strgvarb in labels:
        cbar.set_label(labels[strgvarb])
    
    #if hasattr(gdat.valutickmajrpara, strgvarb):
    #    valutickmajr = getattr(gdat.valutickmajrpara, strgvarb)
    #    labltickmajr = getattr(gdat.labltickmajrpara, strgvarb)
    #    cbar.set_ticks(valutickmajr)
    #    cbar.set_ticklabels(labltickmajr)
    
    #print('valutickmajr')
    #print(valutickmajr)
    #print('labltickmajr')
    #print(labltickmajr)
    #print('strgvarb')
    #print(strgvarb)
    #print('')
    
    return cbar


def _retr_population_legend_label(gmod, population, prefix):
    """Return a concise map legend label for an element population."""
    population_label = None
    if hasattr(gmod, 'legdpopl') and population < len(gmod.legdpopl):
        population_label = gmod.legdpopl[population]
    if not population_label and gmod.numbpopl > 1:
        population_label = 'Population %d' % population
    return '%s %s' % (prefix, population_label) if population_label else prefix


def make_legdmaps(gdat, strgstat, strgmodl, axis, mosa=False, assc=False):
    
    gmod = getattr(gdat, strgmodl)
    
    # transdimensional elements
    if strgmodl == 'fitt' and (strgstat == 'pdfn' and gdat.boolcondcatl or strgstat == 'this') and gmod.numbpopl > 0:
        for l in gmod.indxpopl:
            colr = retr_colr(gdat, strgstat, strgmodl, l)
            if strgstat == 'pdfn':
                labl = _retr_population_legend_label(gmod, l, 'Condensed')
                colr = 'tab:cyan'
            else:
                labl = _retr_population_legend_label(gmod, l, 'Sample')
            boolhaselem = hasattr(gmod, 'maxmpara') and hasattr(gmod.maxmpara, 'numbelem') and l < len(gmod.maxmpara.numbelem) and not gmod.maxmpara.numbelem[l] == 0
            if boolhaselem:
                mrkr = gmod.listelemmrkr[l] if hasattr(gmod, 'listelemmrkr') and l < len(gmod.listelemmrkr) else 'o'
                if strgstat == 'pdfn':
                    mrkr = '+'
                axis.scatter(gdat.anglfact * gdat.maxmgangdata * 5., gdat.anglfact * gdat.maxmgangdata * 5, s=50, alpha=gdat.alphelem, \
                                                                        label=labl, marker=mrkr, lw=gdat.mrkrlinewdth, color=colr)
    
    for q in gdat.indxrefr:
        if not np.amax(gdat.refr.numbelem[q]) == 0:
            if assc:
                axis.scatter(gdat.anglfact * gdat.maxmgangdata * 5., gdat.anglfact * gdat.maxmgangdata * 5, s=50, alpha=gdat.alphelem, \
                                       label=gdat.refr.lablhits[q], marker=gdat.refr.listmrkrhits[q], lw=gdat.mrkrlinewdth, color=gdat.refr.colrelem[q])
                axis.scatter(gdat.anglfact * gdat.maxmgangdata * 5., gdat.anglfact * gdat.maxmgangdata * 5, s=50, alpha=gdat.alphelem, facecolor='none', \
                                       label=gdat.refr.lablmiss[q], marker=gdat.refr.listmrkrmiss[q], lw=gdat.mrkrlinewdth, color=gdat.refr.colrelem[q])
            else:
                axis.scatter(gdat.anglfact * gdat.maxmgangdata * 5., gdat.anglfact * gdat.maxmgangdata * 5, s=50, alpha=gdat.alphelem, facecolor='none', \
                                       label=gdat.refr.lablelem[q], marker=gdat.refr.listmrkrmiss[q], lw=gdat.mrkrlinewdth, color=gdat.refr.colrelem[q])
    
    # fixed-dimensional objects
    if strgmodl == 'fitt':
        if gmod.boollens:
            axis.scatter(gdat.anglfact * gdat.maxmgangdata * 5., gdat.anglfact * gdat.maxmgangdata * 5, s=50, alpha=gdat.alphelem, facecolor='none', \
                                                           label='%s Source' % gmod.lablmodl, marker='<', lw=gdat.mrkrlinewdth, color=gmod.colr)
        
        if gmod.typeemishost != 'none':
            axis.scatter(gdat.anglfact * gdat.maxmgangdata * 5., gdat.anglfact * gdat.maxmgangdata * 5, s=50, alpha=gdat.alphelem, facecolor='none', \
                                                           label='%s Lens Host' % gmod.lablmodl, marker='s', lw=gdat.mrkrlinewdth, color=gmod.colr)
    
    if gdat.typedata == 'simu':
        refrlabl = getattr(gdat.refr, 'labl', 'Reference') if hasattr(gdat, 'refr') else 'Reference'
        refrcolr = getattr(gdat.refr, 'colr', 'k') if hasattr(gdat, 'refr') else 'k'
        if gmod.boollens:
            axis.scatter(gdat.anglfact * gdat.maxmgangdata * 5., gdat.anglfact * gdat.maxmgangdata * 5, s=50, alpha=gdat.alphelem, facecolor='none', \
                                                                label='%s Source' % refrlabl, marker='>', lw=gdat.mrkrlinewdth, color=refrcolr)
        
        if gmod.typeemishost != 'none':
            axis.scatter(gdat.anglfact * gdat.maxmgangdata * 5., gdat.anglfact * gdat.maxmgangdata * 5, s=50, alpha=gdat.alphelem, facecolor='none', \
                                                                label='%s Lens Host' % refrlabl, marker='D', lw=gdat.mrkrlinewdth, color=refrcolr)
    
    temphand, temp = axis.get_legend_handles_labels()
    numblabl = len(temp)
    
    if numblabl >= 4:
        numbcols = 2
    else:
        numbcols = 3
    if mosa:
        axis.legend(bbox_to_anchor=[1., 1.02], loc='lower center', ncol=numbcols)
    else:
        axis.legend(bbox_to_anchor=[0.5, 1.02], loc='lower center', ncol=numbcols)
        

def supr_fram(gdat, gdatmodi, strgstat, strgmodl, axis, indxpoplplot=-1, assc=False):
    
    gmod = getattr(gdat, strgmodl)
    gmodstat = getattr(gmod, strgstat)
    
    # associations with the reference elements
    for q in gdat.indxrefr:
        if gdat.refr.numbelem[q] > 0:
            if indxpoplplot == -1:
                listindxpoplplot = gmod.indxpopl
            else:
                listindxpoplplot = [indxpoplplot]
            for l in listindxpoplplot:
                reframpl = gdat.refr.dictelem[q][gdat.refr.nameparagenrelemampl[q]][0, :]
                mrkrsize = retr_mrkrsize(gdat, strgmodl, reframpl, gdat.refr.nameparagenrelemampl[q])
                xpos = np.copy(gdat.refr.dictelem[q]['xpos'][0, :])
                ypos = np.copy(gdat.refr.dictelem[q]['ypos'][0, :])
                numbelem = int(gdat.refr.numbelem[q])
                
                if gdatmodi is not None and gmod.numbpopl > 0 and assc:   
                    ### hit
                    indx = gdatmodi.this.indxelemrefrasschits[q][l]
                    if indx.size > 0:
                        axis.scatter(gdat.anglfact * xpos[indx], gdat.anglfact * ypos[indx], s=mrkrsize[indx], alpha=gdat.alphelem, label=gdat.refr.lablhits, \
                                                                      marker=gdat.refrlistmrkrhits[q], lw=gdat.mrkrlinewdth, color=gdat.refr.colrelem[q])
                    ### missed
                    indx = gdatmodi.this.indxelemrefrasscmiss[q][l]
                else:
                    indx = np.arange(xpos.size)
                
                if indx.size > 0: 
                    axis.scatter(gdat.anglfact * xpos[indx], gdat.anglfact * ypos[indx], s=mrkrsize[indx], alpha=gdat.alphelem, facecolor='none', \
                                                             label=gdat.refr.lablmiss[q], marker=gdat.refr.listmrkrmiss[q], \
                                                             lw=gdat.mrkrlinewdth, color=gdat.refr.colrelem[q])
        
            sizexoff = gdat.maxmgangdata * 0.05 * gdat.anglfact
            sizeyoff = gdat.maxmgangdata * 0.05 * gdat.anglfact
            if 'etag' in gdat.refr.namepara.elem[q]:
                for k in range(indx.size):
                    axis.text(gdat.anglfact * xpos[indx[k]] + sizexoff, gdat.anglfact * ypos[indx[k]] + sizeyoff, gdat.refretag[q][indx[k]], \
                                                                                            verticalalignment='center', horizontalalignment='center', \
                                                                                                             color='red', fontsize=1)

    if gdat.typedata == 'simu':
        refrlabl = getattr(gdat.refr, 'labl', 'Reference') if hasattr(gdat, 'refr') else 'Reference'
        refrcolr = getattr(gdat.refr, 'colr', 'k') if hasattr(gdat, 'refr') else 'k'

        def _retr_full_from_indx(name, default=None):
            if not hasattr(gmod.indxpara, name):
                return default
            indx = getattr(gmod.indxpara, name)
            if not isinstance(indx, (int, np.integer)):
                return default
            if indx < 0 or indx >= gmodstat.paragenrscalfull.size:
                return default
            return gmodstat.paragenrscalfull[indx]

        ## host galaxy position
        if gmod.typeemishost != 'none':
            for e in gmod.indxsersfgrd:
                xposhost = _retr_full_from_indx('xposhostisf%d' % e, None)
                yposhost = _retr_full_from_indx('yposhostisf%d' % e, None)
                if xposhost is None or yposhost is None:
                    continue
                axis.scatter(gdat.anglfact * xposhost, gdat.anglfact * yposhost, facecolor='none', alpha=0.7, \
                                             label='%s Lens Host %d' % (refrlabl, e), s=300, marker='D', lw=gdat.mrkrlinewdth, color=refrcolr)
        if gmod.boollens:
            ## host galaxy Einstein radius
            for e in gmod.indxsersfgrd:
                truexposhost = _retr_full_from_indx('xposhostisf%d' % e, None)
                trueyposhost = _retr_full_from_indx('yposhostisf%d' % e, None)
                truebeinhost = _retr_full_from_indx('beinhostisf%d' % e, None)
                if truexposhost is None or trueyposhost is None or truebeinhost is None:
                    continue
                axis.add_patch(plt.Circle((gdat.anglfact * truexposhost, \
                                           gdat.anglfact * trueyposhost), \
                                           gdat.anglfact * truebeinhost, \
                                           edgecolor=refrcolr, facecolor='none', lw=gdat.mrkrlinewdth))
            
        if gmod.boollens:
            ## source galaxy position
            truxpossour = _retr_full_from_indx('xpossour', None)
            truypossour = _retr_full_from_indx('ypossour', None)
            if truxpossour is not None and truypossour is not None:
                axis.scatter(gdat.anglfact * truxpossour, \
                                                        gdat.anglfact * truypossour, \
                                                        facecolor='none', \
                                                        alpha=0.7, \
                                                        #alpha=gdat.alphelem, \
                                                        label='%s Source' % refrlabl, s=300, marker='>', lw=gdat.mrkrlinewdth, color=refrcolr)
        
    # model catalog
    if indxpoplplot == -1:
        listindxpoplplot = gmod.indxpopl
    else:
        listindxpoplplot = [indxpoplplot]
    for l in listindxpoplplot:
        if gdatmodi is not None:
            if gmod.numbpopl > 0:
                colr = retr_colr(gdat, strgstat, strgmodl, l)
                nameampl = gmod.nameparagenrelemampl[l]
                indxampl = gdatmodi.this.indxparagenrelemfull[l][nameampl]
                mrkrsize = retr_mrkrsize(gdat, strgmodl, gdatmodi.this.paragenrscalfull[indxampl], nameampl)
                if 'xpos' in gdatmodi.this.indxparagenrelemfull[l]:
                    xpos = gdatmodi.this.paragenrscalfull[gdatmodi.this.indxparagenrelemfull[l]['xpos']]
                    ypos = gdatmodi.this.paragenrscalfull[gdatmodi.this.indxparagenrelemfull[l]['ypos']]
                else:
                    gang = gdatmodi.this.paragenrscalfull[gdatmodi.this.indxparagenrelemfull[l]['gang']]
                    aang = gdatmodi.this.paragenrscalfull[gdatmodi.this.indxparagenrelemfull[l]['aang']]
                    xpos, ypos = retr_xposypos(gang, aang)
                axis.scatter(gdat.anglfact * xpos, gdat.anglfact * ypos, s=mrkrsize, alpha=gdat.alphelem, label='Sample', marker=gmod.listelemmrkr[l], \
                                                                                                                           lw=gdat.mrkrlinewdth, color=colr)

            ## source
            if gmod.boollens:
                if hasattr(gmod.indxpara, 'xpossour') and hasattr(gmod.indxpara, 'ypossour'):
                    indxxsour = getattr(gmod.indxpara, 'xpossour')
                    indxysour = getattr(gmod.indxpara, 'ypossour')
                    if 0 <= indxxsour < gdatmodi.this.paragenrscalfull.size and 0 <= indxysour < gdatmodi.this.paragenrscalfull.size:
                        xpossour = gdatmodi.this.paragenrscalfull[indxxsour]
                        ypossour = gdatmodi.this.paragenrscalfull[indxysour]
                        axis.scatter(gdat.anglfact * xpossour, gdat.anglfact * ypossour, facecolor='none', \
                                                      alpha=gdat.alphelem, \
                                                      label='%s Source' % gmod.lablpara, s=300, marker='<', lw=gdat.mrkrlinewdth, color=gmod.colr)
    
            if gmod.typeemishost != 'none':
                ## host
                xposhost = [[] for e in gmod.indxsersfgrd]
                yposhost = [[] for e in gmod.indxsersfgrd]

                def _retr_from_indx(name, default=None):
                    if not hasattr(gmod.indxpara, name):
                        return default
                    indx = getattr(gmod.indxpara, name)
                    if not isinstance(indx, (int, np.integer)):
                        return default
                    if indx < 0 or indx >= gdatmodi.this.paragenrscalfull.size:
                        return default
                    return gdatmodi.this.paragenrscalfull[indx]

                for e in gmod.indxsersfgrd:
                    xposhost[e] = _retr_from_indx('xposhostisf%d' % e, None)
                    yposhost[e] = _retr_from_indx('yposhostisf%d' % e, None)
                    if xposhost[e] is None or yposhost[e] is None:
                        continue
                    axis.scatter(gdat.anglfact * xposhost[e], gdat.anglfact * yposhost[e], facecolor='none', \
                                                     alpha=gdat.alphelem, \
                                                     label='%s Lens Host' % gmod.lablpara, s=300, marker='s', lw=gdat.mrkrlinewdth, color=gmod.colr)
                    if gmod.boollens:
                        beinhost = _retr_from_indx('beinhostisf%d' % e, None)
                        if beinhost is not None:
                            axis.add_patch(plt.Circle((gdat.anglfact * xposhost[e], gdat.anglfact * yposhost[e]), \
                                                           gdat.anglfact * beinhost, edgecolor=gmod.colr, facecolor='none', \
                                                           lw=gdat.mrkrlinewdth, ls='--'))
                
    if strgstat == 'pdfn' and gdat.boolcondcatl and gmod.numbpopl > 0 and hasattr(gdat, 'numbprvlhigh') and gdat.numbprvlhigh > 0 and hasattr(gdat, 'indxstkscond') and hasattr(gdat, 'indxprvlhigh') and hasattr(gdat, 'dictglob'):
        xpos = np.zeros(gdat.numbprvlhigh)
        ypos = np.zeros(gdat.numbprvlhigh)
        ampl = np.zeros(gdat.numbprvlhigh)
        cntr = 0
        for r in gdat.indxstkscond:
            if r in gdat.indxprvlhigh:
                xpos[cntr] = gdat.dictglob['poststkscond'][r]['xpos'][0]
                ypos[cntr] = gdat.dictglob['poststkscond'][r]['ypos'][0]
                # Limitation: assumes all stacked samples in this condensed source share the current population's amplitude feature name.
                ampl[cntr] = gdat.dictglob['poststkscond'][r][gmod.nameparagenrelemampl[l]][0]
                cntr += 1
        mrkrsize = retr_mrkrsize(gdat, strgmodl, ampl, gmod.nameparagenrelemampl[l])
        
        colr = retr_colr(gdat, strgstat, strgmodl, l)
        axis.scatter(gdat.anglfact * xpos, gdat.anglfact * ypos, s=np.minimum(mrkrsize, 60.), \
                                    label='Condensed', marker='+', color='tab:cyan', lw=1.)


def retr_colr(gdat, strgstat, strgmodl, indxpopl=None):
    
    if strgmodl == 'true':
        if indxpopl is None:
            colr = gdat.refr.colr
        else:
            colr = gdat.refr.colrelem[indxpopl]
    if strgmodl == 'fitt':
        if strgstat == 'this' or strgstat == 'pdfn':
            gmod = getattr(gdat, strgmodl)
            if indxpopl is None:
                colr = getattr(gmod, 'colr', 'black')
            else:
                if hasattr(gmod, 'colrelem') and indxpopl < len(gmod.colrelem):
                    colr = gmod.colrelem[indxpopl]
                else:
                    listcolrdefa = ['tab:blue', 'tab:orange', 'tab:green', 'tab:red', 'tab:brown', 'tab:pink', 'tab:gray', 'tab:olive', 'tab:cyan']
                    colr = listcolrdefa[indxpopl % len(listcolrdefa)]
        if strgstat == 'mlik':
            colr = 'r'
    
    return colr


def retr_levipost(listllik):
    """Estimate log evidence with the harmonic mean of posterior likelihoods.

    The estimate is sensitive to posterior-tail coverage and does not by itself
    establish that the evidence is accurate.
    """

    log_likelihoods = np.asarray(listllik, dtype=float)
    if log_likelihoods.size == 0:
        raise ValueError("Posterior log-likelihood samples must not be empty")
    if not np.isfinite(log_likelihoods).all():
        raise ValueError("Posterior log-likelihood samples must be finite")
    with np.errstate(under="ignore"):
        return float(-logmeanexp(-log_likelihoods))


def retr_infofromlevi(pmeallik, levi):
    
    info = pmeallik - levi

    return info


def retr_jcbn():
    
    fluxpare, xpospare, ypospare, fluxauxi, xposauxi, yposauxi = sympy.symbols('fluxpare xpospare ypospare fluxauxi xposauxi yposauxi')
    
    matr = sympy.Matrix([[ fluxpare,      fluxauxi, 0,            0, 0,            0], \
                         [-fluxpare, 1  - fluxauxi, 0,            0, 0,            0], \
                         [-xposauxi,             0, 1, 1 - fluxauxi, 0,            0], \
                         [-xposauxi,             0, 1,    -fluxauxi, 0,            0], \
                         [-yposauxi,             0, 0,            0, 1, 1 - fluxauxi], \
                         [-yposauxi,             0, 0,            0, 1,    -fluxauxi]])

    jcbn = matr.det()

    return jcbn

# f1 = uf f0
# f2 = (1 - uf) f0
# x1 = x0 + (1 - uf) ux
# x2 = x0 - uf ux
# y1 = y0 + (1 - uf) uy
# y2 = y0 - uf uy

# f1/uf f1/f0 f1/x0 f1/ux f1/y0 f1/uy
# f2/uf f2/f0 f2/x0 f2/ux f2/y0 f2/uy
# x1/uf x1/f0 x1/x0 x1/ux x1/y0 x1/uy
# x2/uf x2/f0 x2/x0 x2/ux x2/y0 x2/uy
# y1/uf y1/f0 y1/x0 y1/ux y1/y0 y1/uy
# y2/uf y2/f0 y2/x0 y2/ux y2/y0 y2/uy

#  f0     uf 0      0 0      0
# -f0 1 - uf 0      0 0      0
# -ux      0 1 1 - uf 0      0
# -ux      0 1    -uf 0      0
# -uy      0 0      0 1 1 - uf
# -uy      0 0      0 1    -uf

# f0
#retr_jcbn()

def retr_angldist(gdat, xposfrst, yposfrst, xposseco, yposseco):
    
    if gdat.typepixl == 'heal':
        # healpy's angdist requires at least 1D coordinate arrays; restore scalar output if the input was scalar.
        boolscal = np.isscalar(xposfrst) or np.ndim(xposfrst) == 0
        dir1 = np.array([np.atleast_1d(xposfrst), np.atleast_1d(yposfrst)])
        dir2 = np.array([np.atleast_1d(xposseco), np.atleast_1d(yposseco)])
        angldist = hp.rotator.angdist(dir1, dir2)
        if boolscal:
            angldist = angldist[0]
    else:
        angldist = retr_gang(xposfrst - xposseco, yposfrst - yposseco)

    return angldist


retr_gang = tdpy.retr_gang
retr_aang = tdpy.retr_aang


def _narrate_io(path, mode):

    pathnorm = os.path.normpath(path)
    if mode.startswith('r') and '+' not in mode:
        action = 'Reading'
    elif mode.startswith('w') or mode.startswith('a') or '+' in mode:
        action = 'Writing'
    else:
        action = 'Opening'
    print('%s %s...' % (action, pathnorm))
    return pathnorm


def open_h5_narr(path, mode):

    pathnorm = _narrate_io(path, mode)
    return h5py.File(pathnorm, mode)


def _ensure_pickle_module_aliases():
    """Alias legacy NumPy pickle module paths for cross-version compatibility."""

    listmodl = [
        ('numpy._core.numeric', 'numpy.core.numeric'),
        ('numpy._core.multiarray', 'numpy.core.multiarray'),
        ('numpy._core.umath', 'numpy.core.umath'),
    ]
    for modlnew, modlold in listmodl:
        if modlnew in sys.modules:
            continue
        try:
            sys.modules[modlnew] = __import__(modlold, fromlist=['*'])
        except Exception:
            pass


def readfile(path):
    path = os.path.normpath(path)

    filepick = open_narr(path + '.p', 'rb')
    filearry = open_h5_narr(path + '.h5', 'r')
    _ensure_pickle_module_aliases()
    gdattemptemp = pickle.load(filepick)
    
    for attr in filearry:
        setattr(gdattemptemp, attr, filearry[attr][()])

    filepick.close()
    filearry.close()
    
    if 'gdatfinl' in path or 'gdatinit' in path:
        if hasattr(gdattemptemp, 'edis') and gdattemptemp.edis is not None and hasattr(gdattemptemp, 'binsener'):
            gdattemptemp.edisintp = sp.interpolate.interp1d(gdattemptemp.binsener, gdattemptemp.edis, fill_value='extrapolate')
        if hasattr(gdattemptemp, 'redsintp') and hasattr(gdattemptemp, 'adisintp') and \
                                        gdattemptemp.redsintp is not None and gdattemptemp.adisintp is not None:
            gdattemptemp.adisobjt = sp.interpolate.interp1d(gdattemptemp.redsintp, gdattemptemp.adisintp, fill_value='extrapolate')
            gdattemptemp.redsfromdlosobjt = sp.interpolate.interp1d(gdattemptemp.adisintp * gdattemptemp.redsintp, \
                                                                                            gdattemptemp.redsintp, fill_value='extrapolate')
    if not hasattr(gdattemptemp, 'functime'):
        gdattemptemp.functime = time.time
    
    return gdattemptemp


def init_stat(gdat):
    
    # construct the initial state
    if gdat.typeverb > 0:
        print('Initializing the sampler state...')
    if gdat.typeverb > 1:
        print('inittype')
        print(gdat.inittype)
    
    gmod = gdat.fitt
    
    ## initialization
    ### initialize the unit sample vector randomly
    gmod.this.paragenrunitfull = np.random.rand(gmod.numbparagenr)
    gmod.this.paragenrscalfull = np.empty(gmod.numbparagenr)

    ## impose user-specified initial state
    ### number of elements
    ## create dummy indxparagenrfullelem 
    gmod.this.indxparagenrelemfull = None
    if not hasattr(gmod, 'indxpara'):
        gmod.indxpara = tdpy.gdatstrt()
    if not hasattr(gmod.indxpara, 'numbelem') or len(getattr(gmod.indxpara, 'numbelem', [])) != gmod.numbpopl:
        gmod.indxpara.numbelem = np.arange(gmod.numbpopl, dtype=int)
    if not hasattr(gmod.indxpara, 'genrfull') or len(getattr(gmod.indxpara, 'genrfull', [])) != gmod.numbparagenr:
        gmod.indxpara.genrfull = np.arange(gmod.numbparagenr, dtype=int)
    if not hasattr(gmod.this, 'numbelem'):
        gmod.this.numbelem = np.array(getattr(gmod, 'numbelem', np.zeros(gmod.numbpopl, dtype=int)), dtype=int)
    numbelemindx = np.array(getattr(gmod.indxpara, 'numbelem', np.arange(gmod.numbpopl, dtype=int)), dtype=int)
    minmnumbelem = np.array(getattr(gmod.minmpara, 'numbelem', np.zeros(gmod.numbpopl, dtype=int)), dtype=int)
    maxmnumbelem = np.array(getattr(gmod.maxmpara, 'numbelem', np.full(gmod.numbpopl, 3, dtype=int)), dtype=int)
    if gmod.numbpopl > 0:
        if gdat.inittype == 'refr':
            for l in gmod.indxpopl:
                # Compatibility: some init_image pathways do not populate
                # gmod.paragenrunitfull on the fitting model.
                if hasattr(gmod, 'paragenrunitfull') and gmod.paragenrunitfull is not None and \
                                len(gmod.paragenrunitfull) > numbelemindx[l]:
                    gmod.this.paragenrunitfull[numbelemindx[l]] = gmod.paragenrunitfull[numbelemindx[l]]
                elif hasattr(gdat, 'true') and hasattr(gdat.true, 'this') and hasattr(gdat.true, 'indxpara') and \
                                hasattr(gdat.true.indxpara, 'numbelem') and len(gdat.true.indxpara.numbelem) > l and \
                                hasattr(gdat.true.this, 'paragenrscalfull'):
                    indxnumbelemtrue = gdat.true.indxpara.numbelem[l]
                    gmod.this.paragenrunitfull[numbelemindx[l]] = gdat.true.this.paragenrscalfull[indxnumbelemtrue]
                elif hasattr(gdat, 'true') and hasattr(gdat.true, 'this') and hasattr(gdat.true.this, 'numbelempopl'):
                    gmod.this.paragenrunitfull[numbelemindx[l]] = gdat.true.this.numbelempopl[l]
        else:
            for l in gmod.indxpopl:
                if gmod.typemodltran == 'pois':
                    meanelemtemp = icdf_paragenrscalfull(gdat, 'fitt', gmod.this.paragenrunitfull, \
                                                gmod.this.indxparagenrelemfull)[gmod.indxpara.meanelem[l]]
                
                if gdat.typeverb > 1:
                    print('temp -- user input is not working for numbelem')
                #namevarb = 'numbelempop%d' % l
                #initvalu = getattr(gmod.init, namevarb)
                #if initvalu > gmod.maxmpara.numbelem[l] or initvalu < gmod.minmpara.numbelem[l]:
                #    raise Exception('Bad initial number of elements...')
                #gmod.this.paragenrunitfull[gmod.indxpara.numbelem[l]] = initvalu
                
                if gmod.typemodltran == 'pois':
                    gmod.this.paragenrunitfull[numbelemindx[l]] = np.random.poisson(meanelemtemp)
                else:
                    # a random start draws the catalog size from its uniform prior
                    gmod.this.paragenrunitfull[numbelemindx[l]] = np.random.randint(minmnumbelem[l], maxmnumbelem[l] + 1)
                gmod.this.paragenrunitfull[numbelemindx[l]] = round(gmod.this.paragenrunitfull[numbelemindx[l]])
                gmod.this.paragenrunitfull[numbelemindx[l]] = \
                                        min(gmod.this.paragenrunitfull[numbelemindx[l]], maxmnumbelem[l])
                gmod.this.paragenrunitfull[numbelemindx[l]] = \
                                        max(gmod.this.paragenrunitfull[numbelemindx[l]], minmnumbelem[l])
                gmod.this.paragenrscalfull[numbelemindx[l]] = gmod.this.paragenrscalfull[numbelemindx[l]]

        # Keep transdimensional element-count parameters integer and in-range
        # for all initialization types, including sparse compatibility paths.
        for l in gmod.indxpopl:
            valu = gmod.this.paragenrunitfull[numbelemindx[l]]
            if not np.isfinite(valu):
                valu = minmnumbelem[l]
            valu = round(valu)
            valu = min(valu, maxmnumbelem[l])
            valu = max(valu, minmnumbelem[l])
            gmod.this.paragenrunitfull[numbelemindx[l]] = valu
            gmod.this.paragenrscalfull[numbelemindx[l]] = valu
    
    if gdat.booldiag:
        if gdat.typedata == 'simu' and gdat.inittype == 'refr':
            for l in gmod.indxpopl:
                if gmod.this.paragenrunitfull[gmod.indxpara.numbelem[l]] > gmod.maxmpara.numbelem[l]:
                    raise Exception('')

    if gmod.numbpopl > 0:
        gmod.this.indxelemfull = []
        for l in gmod.indxpopl:
            setattr(gmod.this, 'numbelempop%d' % l, int(gmod.this.paragenrunitfull[gmod.indxpara.numbelem[l]]))
            gmod.this.indxelemfull.append(list(range(gmod.this.paragenrunitfull[gmod.indxpara.numbelem[l]].astype(int))))
        gmod.this.indxparagenrelemfull = retr_indxparagenrelemfull(gdat, gmod.this.indxelemfull, 'fitt')

    if gdat.inittype == 'reco':
        if gdat.namerecostat is not None:
            strgcnfg = gdat.namerecostat
        else:
            strgcnfg = gdat.strgcnfg
        path = gdat.pathoutp + 'stat_' + strgcnfg + '.h5'
        if os.path.exists(path):
            boolinitreco = True
            thisfile = open_h5_narr(path, 'r')
            if gdat.typeverb > 0:
                print('Initializing from the state %s...' % path)
                print('Likelihood:')
                print(thisfile['lliktotl'][...])

            for namepara in gmod.namepara.genrbase:
                if namepara not in thisfile:
                    raise KeyError('Missing state parameter: %s' % namepara)

            for attr in thisfile:
                for k, namepara in enumerate(gmod.namepara.genrbase):
                    if namepara == attr:
                        if namepara.startswith('numbelempop'):
                            savednumbelem = thisfile[attr][()]
                            if not np.isfinite(savednumbelem) or savednumbelem < 0 or savednumbelem != np.floor(savednumbelem):
                                raise ValueError('Invalid saved element count: %s' % namepara)
                            try:
                                indxpopltemp = int(namepara[len('numbelempop'):])
                                initnumbelem = getattr(gdat, 'initnumbelempop%d' % indxpopltemp)
                                print('Initial condition for the number of elements conflicts with the state file. Defaulting to the argument...')
                            except:
                                initnumbelem = savednumbelem
                            if not np.isfinite(initnumbelem) or initnumbelem < 0 or initnumbelem != np.floor(initnumbelem):
                                raise ValueError('Invalid initial element count: %s' % namepara)
                            gmod.this.paragenrunitfull[k] = initnumbelem
                        else:
                            gmod.this.paragenrunitfull[k] = cdfn_paragenrscalbase(gdat, 'fitt', thisfile[attr][()], k)
                        if gmod.this.paragenrunitfull[k] == 0.:
                            print('Warning CDF is zero.')
                        if not np.isfinite(thisfile[attr][()]):
                            raise Exception('Retreived state parameter is not finite.')
                        if (gmod.numbparaelem == 0 or gmod.numbpopl > 0 and not k in gmod.indxpara.numbelem) and \
                                        (not np.isfinite(gmod.this.paragenrunitfull[k]) or gmod.this.paragenrunitfull[k] < 0. or \
                                        gmod.this.paragenrunitfull[k] > 1.):
                            raise Exception('CDF of the retreived state parameter is bad.')
            if gmod.numbpopl > 0:
                for l in gmod.indxpopl:
                    if gmod.this.paragenrunitfull[gmod.indxpara.numbelem[l]] > maxmnumbelem[l]:
                        gmod.this.paragenrunitfull[gmod.indxpara.numbelem[l]] = maxmnumbelem[l]
                        if gdat.typeverb > 0:
                            print('Tapering off the element list...')

                gmod.this.indxelemfull = []
                for l in gmod.indxpopl:
                    numbelem = int(gmod.this.paragenrunitfull[gmod.indxpara.numbelem[l]])
                    gmod.this.numbelem[l] = numbelem
                    setattr(gmod.this, 'numbelempop%d' % l, numbelem)
                    gmod.this.indxelemfull.append(list(range(numbelem)))
                if gdat.typeverb > 0:
                    print('gmod.this.paragenrunitfull[gmod.indxpara.numbelem]')
                    print(gmod.this.paragenrunitfull[gmod.indxpara.numbelem])
            
            gmod.this.indxparagenrelemfull = retr_indxparagenrelemfull(gdat, gmod.this.indxelemfull, 'fitt')
            gmod.this.paragenrscalfull = icdf_paragenrscalfull(gdat, 'fitt', gmod.this.paragenrunitfull, gmod.this.indxparagenrelemfull)
            
            if (gmod.this.paragenrunitfull == 0).all():
                raise Exception('Bad initialization.')
    
            if gmod.numbpopl > 0 and gmod.this.indxparagenrelemfull is not None:
                for nameparagenrelem in gmod.namepara.elem:
                    initcomp = [[] for l in gmod.indxpopl]
                    for l in gmod.indxpopl:
                        initcomp[l] = np.empty((1, len(gmod.this.indxelemfull[l])))
                        for k in range(len(gmod.this.indxelemfull[l])):
                            namefiel = '%spop%d%04d' % (nameparagenrelem, l, k)
                            initcomp[l][0, k] = thisfile[namefiel][()]
                    setattr(gdat, 'init' + nameparagenrelem, initcomp)
                initcompfromstat(gdat, None, 'init', boolstrict=True)
            thisfile.close()
        else:
            raise FileNotFoundError(f'Cannot initialize from missing state file: {path}')
    
    if gdat.inittype == 'refr':
        if gdat.typedata == 'inpt':
            for l in gmod.indxpopl:
                gmod.this.paragenrunitfull[gmod.indxpara.numbelem[l]] = gdat.refr.numbelem[l]
        if gdat.typedata == 'simu':
            gmodstat = gdat.true.this
            for k, namepara in enumerate(gmod.namepara.genrbase):
                if hasattr(gmod, 'indxpara') and hasattr(gmod.indxpara, 'numbelem') and k in gmod.indxpara.numbelem:
                    continue
                if not (gdat.inittype == 'pert' and gmod.namepara.genr.base.startswith('numbelem')):
                    gmod.indxpara.true = k
                    # placeholder slots with a zero-width prior have no defined CDF; keep their initial unit value
                    if gmod.scalpara.genrbase[k] in ['self', 'logt', 'atan'] and \
                            not gmod.maxmpara.genrbase[k] > gmod.minmpara.genrbase[k]:
                        continue
                    trueparascale = None
                    if hasattr(gmodstat, 'paragenrscalfull') and gmodstat.paragenrscalfull is not None and \
                                    len(gmodstat.paragenrscalfull) > gmod.indxpara.true:
                        trueparascale = gmodstat.paragenrscalfull[gmod.indxpara.true]
                    elif hasattr(gmodstat, namepara):
                        trueparascale = getattr(gmodstat, namepara)
                    if trueparascale is None:
                        continue
                    try:
                        gmod.this.paragenrunitfull[k] = cdfn_paragenrscalbase(gdat, 'fitt', trueparascale, k)
                    except AttributeError:
                        continue
        if gmod.numbpopl > 0:
            gmod.this.indxparagenrelemfull = retr_indxparagenrelemfull(gdat, gmod.this.indxelemfull, 'fitt')
        if gdat.typeverb > 1:
            show_paragenrscalfull(gdat, None)
        if gmod.this.indxparagenrelemfull is not None:
            print('Initializing elements from the reference element parameters...')
            show_paragenrscalfull(gdat, None)
            gmod.this.paragenrscalfull = icdf_paragenrscalfull(gdat, 'fitt', gmod.this.paragenrunitfull, gmod.this.indxparagenrelemfull)
            show_paragenrscalfull(gdat, None)
            initcompfromstat(gdat, None, 'refr')
        gmod.this.paragenrscalfull = icdf_paragenrscalfull(gdat, 'fitt', gmod.this.paragenrunitfull, gmod.this.indxparagenrelemfull)
    
    ## impose user-specified individual initial values
    for k, namepara in enumerate(gmod.namepara.genrbase):
        if namepara.startswith('numbelem'):
            continue
        nameinit = 'init' + namepara
        if not hasattr(gdat, nameinit):
            continue
        if gdat.inittype == 'reco' or  gdat.inittype == 'refr' or gdat.inittype == 'pert':
            getattr(gdat, nameinit)
            print('Conflicting initial state arguments detected, init keyword takes precedence.')
            
        initvalu = getattr(gdat, nameinit)
        gmod.this.paragenrunitfull[k] = cdfn_paragenrscalbase(gdat, 'fitt', initvalu, k)
        if gdat.typeverb > 0:
            print('Received initial condition for %s: %.3g' % (namepara, initvalu))
    
    ## PSF
    if gdat.initpsfp is not None:
        print('Initializing the metamodel PSF from the provided initial state...')
        if gdat.initpsfp.size != gmod.indxpara.psfp.size:
            raise Exception('')
        for k, namepara in enumerate(gmod.namepara.genrbase):
            if k in gmod.indxpara.psfp:
                gmod.this.paragenrunitfull[k] = cdfn_paragenrscalbase(gdat, 'fitt', gdat.initpsfp[k-gmod.indxpara.psfp[0]], k)
    if gdat.initpsfprefr:
        print('Initializing the metamodel PSF from the reference state...')
        for k, namepara in enumerate(gmod.namepara.genrbase):
            if k in gmod.indxpara.psfp:
                gmod.this.paragenrunitfull[k] = cdfn_paragenrscalbase(gdat, 'fitt', gmod.psfpexpr[k-gmod.indxpara.psfp[0]], k)

    if gdat.inittype == 'rand' or gdat.inittype == 'reco' and not boolinitreco:
        if gdat.typeverb > 0:
            print('Initializing from a random state...')
        gmod.this.paragenrscalfull = icdf_paragenrscalfull(gdat, 'fitt', gmod.this.paragenrunitfull, gmod.this.indxparagenrelemfull)
    
    if gmod.numbpopl > 0:
        gmod.this.indxparagenrelemfull = retr_indxparagenrelemfull(gdat, gmod.this.indxelemfull, 'fitt')

    # check the initial unit sample vector for bad entries
    if gmod.numbpopl > 0:
        indxsampdiff = np.setdiff1d(gmod.indxpara.genrfull, gmod.indxpara.numbelem)
        
        if np.logical_not(np.isfinite(gmod.this.paragenrunitfull[indxsampdiff])).any():
            raise Exception('')
        indxsampbaddlowr = np.where((gmod.this.paragenrunitfull[indxsampdiff] <= 0.) | np.logical_not(np.isfinite(gmod.this.paragenrunitfull[indxsampdiff])))[0]
        indxsampbadduppr = np.where(gmod.this.paragenrunitfull[indxsampdiff] >= 1.)[0]
        indxsampbaddlowr = indxsampdiff[indxsampbaddlowr]
        indxsampbadduppr = indxsampdiff[indxsampbadduppr]
    else:
        indxsampbaddlowr = np.where(gmod.this.paragenrunitfull <= 0.)[0]
        indxsampbadduppr = np.where(gmod.this.paragenrunitfull >= 1.)[0]
    
    indxsampbadd = np.concatenate((indxsampbaddlowr, indxsampbadduppr))
    if indxsampbadd.size > 0:
        print('Initial value caused unit sample vector to go outside the unit interval...')
        show_paragenrscalfull(gdat, None, indxsampshow=indxsampbadd)
        gmod.this.paragenrunitfull[indxsampbadd] = np.random.rand(indxsampbadd.size)
        raise Exception('')
    
    gmod.this.paragenrscalfull = icdf_paragenrscalfull(gdat, 'fitt', gmod.this.paragenrunitfull, gmod.this.indxparagenrelemfull)
    indxbadd = np.where(np.logical_not(np.isfinite(gmod.this.paragenrscalfull)))[0]
    if indxbadd.size > 0:
        raise Exception('')


def writfile(gdattemp, path):
    
    filepick = open_narr(path + '.p', 'wb')
    filearry = open_h5_narr(path + '.h5', 'w')
    
    gdattemptemp = tdpy.gdatstrt()
    for attr, valu in gdattemp.__dict__.items():
        if attr.endswith('psfnintp'):
            continue
        
        if isinstance(valu, np.ndarray) and valu.dtype.kind not in ['O', 'U']:# or isinstance(valu, str) or \
                                       #isinstance(valu, float) or isinstance(valu, bool) or isinstance(valu, int) or isinstance(valu, np.float):
            
            filearry.create_dataset(attr, data=valu)
        else:
            # Skip non-serializable interpolation objects; only pickle everything else.
            if attr != 'adisobjt' and attr != 'redsfromdlosobjt' and attr != 'edisintp':
                setattr(gdattemptemp, attr, valu)
    
    dump_pickle(gdattemptemp, filepick, protocol=pickle.HIGHEST_PROTOCOL)
    filepick.close()
    filearry.close()
   

def initchro(gdat, gdatmodi, name):
    
    if gdatmodi is not None:    
        setattr(gdatmodi.this, 'chro' + name, gdat.functime())
    

def stopchro(gdat, gdatmodi, name):
    
    if gdatmodi is not None:
        strgchro = 'chro' + name
        timestart = getattr(gdatmodi.this, strgchro, None)
        if timestart is None:
            setattr(gdatmodi.this, strgchro, 0.)
        else:
            setattr(gdatmodi.this, strgchro, gdat.functime() - timestart)


def retr_lpriselfdist(gdat, strgmodl, feat, strgfeat):
    
    gmod = getattr(gdat, strgmodl)
    minm = getattr(gmod.minmpara, strgfeat)
    maxm = getattr(gmod.maxmpara, strgfeat)
    
    lpri = sum_log_density(pdfn_self(feat, minm, maxm))
    
    return lpri


def retr_lprilogtdist(gdat, strgmodl, feat, strgfeat):
    
    gmod = getattr(gdat, strgmodl)
    minm = getattr(gmod.minmpara, strgfeat)
    maxm = getattr(gmod.maxmpara, strgfeat)
    
    lpri = sum_log_density(pdfn_logt(feat, minm, maxm))
    
    return lpri


def retr_lpripowrdist(gdat, strgmodl, feat, strgfeat, paragenrscalfull, l):
    
    gmod = getattr(gdat, strgmodl)
    
    minm = getattr(gmod.minmpara, strgfeat)
    maxm = getattr(gmod.maxmpara, strgfeat)
    
    slop = paragenrscalfull[getattr(gmod.indxpara, 'slopprio' + strgfeat + 'pop%d' % l)]
    
    lpri = sum_log_density(pdfn_powr(feat, minm, maxm, slop))
    
    return lpri


def retr_lpridpowdist(gdat, strgmodl, feat, strgfeat, paragenrscalfull, l):
    gmod = getattr(gdat, strgmodl)
    minm = getattr(gmod.minmpara, strgfeat)
    maxm = getattr(gmod.maxmpara, strgfeat)
    
    brek = paragenrscalfull[getattr(gmod.indxpara, strgfeat + 'distbrek')[l]]
    sloplowr = paragenrscalfull[getattr(gmod.indxpara, 'sloplowrprio' + strgfeat)[l]]
    slopuppr = paragenrscalfull[getattr(gmod.indxpara, 'slopupprprio' + strgfeat)[l]]
    
    lpri = sum_log_density(pdfn_dpow(feat, minm, maxm, brek, sloplowr, slopuppr))
    
    return lpri


def retr_lprigausdist(gdat, strgmodl, feat, strgfeat, paragenrscalfull, l):
    gmod = getattr(gdat, strgmodl)
    distmean = paragenrscalfull[getattr(gmod.indxpara, strgfeat + 'distmean')[l]]
    diststdv = paragenrscalfull[getattr(gmod.indxpara, strgfeat + 'diststdv')[l]]
    
    lpri = np.sum(logpdf_gaus(feat, distmean, diststdv))
    
    return lpri


def retr_lpriigamdist(gdat, strgmodl, feat, strgfeat, paragenrscalfull, l):
    
    slop = paragenrscalfull[getattr(gmod.indxpara, strgfeat + 'slop')[l]]
    cutf = getattr(gmod, 'cutf' + strgfeat)
    
    lpri = np.sum(np.log(pdfn_igam(feat, slop, cutf)))

    return lpri


def traptdim(gdat, arry):
    
    s1 = arry[0, 0] + arry[-1, 0] + arry[0, -1] + arry[-1, -1]
    s2 = np.sum(arry[1:-1, 0]) + np.sum(arry[1:-1, -1]) + np.sum(arry[0, 1:-1]) + np.sum(arry[-1, 1:-1])
    s3 = np.sum(arry[1:-1, 1:-1])
    summ = (s1 + 2*s2 + 4*s3) * gdat.apix
    
    return summ


def retr_spatprio(gdat, pdfnspatpriotemp, spatdistcons=None):
    
    pdfnspatprio = pdfnspatpriotemp
    if spatdistcons is not None:
        pdfnspatprio += spatdistcons

    summ = traptdim(gdat, pdfnspatprio)
    pdfnspatprio /= summ
    lpdfspatprio = np.log(pdfnspatprio)
    lpdfspatprioobjt = sp.interpolate.RectBivariateSpline(gdat.blimpara.yposcart, gdat.blimpara.xposcart, lpdfspatprio)
    
    return lpdfspatprio, lpdfspatprioobjt


def retr_gdatobjt(gdat, gdatmodi, strgmodl, boolinit=False):
    
    if strgmodl == 'true':
        gdatobjt = gdat.true
    elif strgmodl == 'fitt' and boolinit:
        gdatobjt = gdat.fitt
    else:
        if gdatmodi is None:
            gdatobjt = getattr(gdat, strgmodl)
        else:
            gdatobjt = gdatmodi

    return gdatobjt


def _resolve_population_elements(gmod, gmodstat, population, paragenr, indxelemfull):
    """Return the active count and indices for one model population."""

    count_indices = getattr(gmod.indxpara, 'numbelem', [])
    if len(count_indices) <= population:
        return int(gmodstat.numbelempopl[population]), np.asarray(indxelemfull[population], dtype=int)
    if paragenr.size == 0:
        return 0, np.arange(0, dtype=int)

    count_index = int(count_indices[population])
    if count_index < 0 or count_index >= paragenr.size:
        return 0, np.arange(0, dtype=int)
    count = int(np.sum(np.asarray(paragenr[count_index]).astype(int)))
    return count, np.arange(count, dtype=int)


def proc_samp(gdat, gdatmodi, strgstat, strgmodl, boolinit=False):
   
    gmod = getattr(gdat, strgmodl)

    # Ensure minimal model defaults exist so init-time processing does not rely on exception masking.
    if not hasattr(gmod, 'indxpopl'):
        gmod.indxpopl = np.arange(0, dtype=int)
    if not hasattr(gmod, 'numbpopl'):
        gmod.numbpopl = int(len(gmod.indxpopl))
    if not hasattr(gmod, 'typeevalpsfn'):
        gmod.typeevalpsfn = 'none'
    if not hasattr(gmod, 'typeelem'):
        gmod.typeelem = []
    if not hasattr(gmod, 'boollens'):
        gmod.boollens = False
    if not hasattr(gmod, 'typeemishost'):
        gmod.typeemishost = 'none'
    if not hasattr(gmod, 'indxsersfgrd'):
        gmod.indxsersfgrd = np.arange(0, dtype=int)
    if not hasattr(gmod, 'typespatdist'):
        gmod.typespatdist = ['none' for _ in range(gmod.numbpopl)]
    if not hasattr(gmod, 'spectype'):
        if hasattr(gdat, 'spectype') and gdat.spectype is not None:
            gmod.spectype = list(np.atleast_1d(gdat.spectype))
        else:
            spectype = 'colr' if gdat.typeexpr == 'chan' else 'powr'
            gmod.spectype = [spectype for _ in range(gmod.numbpopl)]
    if not hasattr(gmod, 'listnamediff'):
        gmod.listnamediff = []
    if not hasattr(gmod, 'listnamegcom'):
        gmod.listnamegcom = ['modl']
    if not hasattr(gmod, 'convdiffanyy'):
        gmod.convdiffanyy = False
    if not hasattr(gmod, 'boolelemsbrtdfncanyy'):
        gmod.boolelemsbrtdfncanyy = False
    if not hasattr(gmod, 'boolelemsbrtextsbgrdanyy'):
        gmod.boolelemsbrtextsbgrdanyy = False
    if not hasattr(gmod, 'boolelempsfn'):
        gmod.boolelempsfn = []
    if hasattr(gdat, 'refr') and not hasattr(gdat.refr, 'numbelem'):
        gdat.refr.numbelem = np.zeros(getattr(gdat, 'numbrefr', 0), dtype=int)
    gmod.numblpri = max(getattr(gmod, 'numblpri', 0), 4)
    for attr in ['indxpara', 'namepara', 'scalpara', 'minmpara', 'maxmpara']:
        if not hasattr(gmod, attr):
            setattr(gmod, attr, tdpy.gdatstrt())
    if not hasattr(gmod.indxpara, 'bacp'):
        gmod.indxpara.bacp = np.arange(0, dtype=int)
    if not hasattr(gmod.indxpara, 'genrbase'):
        gmod.indxpara.genrbase = np.arange(getattr(gmod, 'numbparagenrbase', 0), dtype=int)
    if not hasattr(gmod.indxpara, 'genrbasepert'):
        gmod.indxpara.genrbasepert = np.copy(gmod.indxpara.genrbase)
    
    gdatobjt = retr_gdatobjt(gdat, gdatmodi, strgmodl, boolinit=boolinit)
    gmodstat = getattr(gdatobjt, strgstat)
    if not hasattr(gmodstat, 'paragenrscalfull'):
        numbparagenr = getattr(gmod, 'numbparagenr', 0)
        gmodstat.paragenrscalfull = np.zeros(numbparagenr)

    if gdat.typeexpr == 'gener':
        values = np.asarray(gmodstat.paragenrscalfull, dtype=float)
        for name, value in zip(gmod.namepara.genrbase, values):
            setattr(gmodstat, name, float(value))
        llik = np.atleast_1d(gdat.retr_llik(gdat, strgmodl, values)).astype(float)
        if np.any(np.isnan(llik)) or np.any(np.isposinf(llik)):
            raise ValueError('The generic likelihood callback returned NaN or positive infinity.')
        gmodstat.lpri = np.zeros(gmod.numblpri)
        gmodstat.lpritotl = 0.
        gmodstat.llik = llik
        gmodstat.lliktotl = float(np.sum(llik))
        gmodstat.llikmean = float(np.mean(llik))
        gmodstat.llikcmea = gmodstat.llikmean
        gmodstat.lpostotl = retr_lpostotl(
            gmodstat.lpritotl,
            gmodstat.lliktotl,
            getattr(gdat, 'strgpdfn', 'post'),
        )
        gmodstat.cntpmodl = np.ones((1, 1, 1))
        gmodstat.numbelem = np.zeros(0, dtype=int)
        gmodstat.numbelempopl = np.zeros(0, dtype=int)
        gmodstat.indxelemfull = []
        return
    
    if gmod.typeevalpsfn != 'none' and (strgmodl == 'true' or boolinit or gdat.boolmodipsfn):
        psfp = retr_psfpstat(gmod, gmodstat)
        if gdat.booldiag:
            if np.where(psfp == 0)[0].size == psfp.size:
                raise Exception('')
        setattr(gmodstat, 'psfp', psfp)
    bacp = gmodstat.paragenrscalfull[gmod.indxpara.bacp]
    if np.asarray(bacp).size == 0:
        # Compatibility fallback: some lightweight HST paths do not retain
        # explicit bacp parameter indexing in the fitted model state.
        if hasattr(gmodstat, 'bacpback0000en00'):
            bacp = np.array([getattr(gmodstat, 'bacpback0000en00')], dtype=float)
        elif hasattr(gdat, 'true') and hasattr(gdat.true, 'this') and hasattr(gdat.true.this, 'bacpback0000en00'):
            bacp = np.array([getattr(gdat.true.this, 'bacpback0000en00')], dtype=float)
        else:
            bacp = np.ones(max(1, len(getattr(gmod, 'indxback', []))), dtype=float)
   
    # Boolean flag to indicate that the object to convolve the image is needed for this model
    gmod.boolneedpsfnconv = (gmod.typeevalpsfn == 'conv' or gmod.typeevalpsfn == 'full') and gdat.typepixl == 'cart'
    
    if gmod.boolneedpsfnconv:
        # Boolean flag to indicate that the object to convolve the image will be computed
        boolcalcpsfnconv = strgmodl == 'true' or boolinit or gdat.boolmodipsfn
    
    # Boolean flag to indicate that the object to interpolate the PSF is needed for this model
    gmod.boolneedpsfnintp = (gmod.typeevalpsfn == 'kern' or gmod.typeevalpsfn == 'full') and gmod.numbpopl > 0
    
    if gmod.boolneedpsfnintp:
        # Boolean flag to indicate that the object to interpolate the PSF will be computed
        boolcalcpsfnintp = strgmodl == 'true' or boolinit or gdat.boolmodipsfn

    # Restore local aliases used throughout this routine.
    indxpopl = gmod.indxpopl
    numbpopl = gmod.numbpopl
    indxpara = gmod.indxpara
    namepara = gmod.namepara
    scalpara = gmod.scalpara
    minmpara = gmod.minmpara
    maxmpara = gmod.maxmpara
    if gmod.boollens and hasattr(namepara, 'genrbase') and hasattr(indxpara, 'genrbase'):
        listnameparabase = list(np.asarray(namepara.genrbase).astype(object))
        listindxparabase = np.asarray(indxpara.genrbase).astype(int)
        if len(listnameparabase) == len(listindxparabase):
            listnameparalensbase = [
                'xpossour', 'ypossour', 'fluxsour', 'sindsour', 'sizesour', 'ellpsour', 'anglsour',
                'sherextr', 'sangextr',
                'xposhostisf0', 'yposhostisf0', 'fluxhostisf0', 'sindhostisf0', 'sizehostisf0',
                'ellphostisf0', 'anglhostisf0', 'serihostisf0', 'beinhostisf0'
            ]
            for nameparabase in listnameparalensbase:
                if hasattr(indxpara, nameparabase):
                    continue
                if nameparabase in listnameparabase:
                    indxbase = listnameparabase.index(nameparabase)
                    setattr(indxpara, nameparabase, int(listindxparabase[indxbase]))
    if not hasattr(namepara, 'genrelem') or len(getattr(namepara, 'genrelem', [])) < numbpopl:
        namepara.genrelem = [[] for _ in range(numbpopl)]
    if not hasattr(namepara, 'genrelemdefa'):
        namepara.genrelemdefa = []
    typeelem = gmod.typeelem
    typespatdist = gmod.typespatdist
    spectype = gmod.spectype
    paragenr = gmodstat.paragenrscalfull
    indxelemfull = getattr(gmodstat, 'indxelemfull', [[] for l in indxpopl])
    if not hasattr(gmodstat, 'indxelemfull'):
        setattr(gmodstat, 'indxelemfull', indxelemfull)
    if gmod.numbpopl > 0:
        try:
            boolhaselemmeta = hasattr(gmod, 'numbparagenrelemcuml') and hasattr(gmod, 'numbparagenrelemsing') and \
                              len(getattr(gmod, 'numbparagenrelemcuml', [])) >= gmod.numbpopl and \
                              len(getattr(gmod, 'numbparagenrelemsing', [])) >= gmod.numbpopl
            if boolhaselemmeta:
                indxparagenrelemfull = retr_indxparagenrelemfull(gdat, indxelemfull, strgmodl)
            else:
                indxparagenrelemfull = [{'full': np.array([], dtype=int)} for _ in indxpopl]
        except Exception:
            indxparagenrelemfull = [{'full': np.array([], dtype=int)} for _ in indxpopl]
        setattr(gmodstat, 'indxparagenrelemfull', indxparagenrelemfull)

    # next 157 lines got stripped of gmod and gmodstat by mistake...
    if gmod.numbpopl > 0:
        
        # check if all active generative parameters are finite
        if gdat.booldiag:
            indxparatemp = []
            for l in indxpopl:
                indxparatemp.append(indxparagenrelemfull[l]['full'])
            indxparatemp.append(indxpara.genrbase)
            indxpara.genrfull = np.concatenate(indxparatemp)
            if not np.isfinite(paragenr[indxpara.genrfull]).all():
                print('')
                print('')
                print('')
                raise Exception('')

        numbelem = np.empty(numbpopl, dtype=int)
        indxelem = [[] for l in indxpopl]
        for l in indxpopl:
            numbelem[l], indxelem[l] = _resolve_population_elements(
                gmod, gmodstat, l, paragenr, indxelemfull
            )
        
        numbelemtotl = np.sum(numbelem) 

        dictelem = [[] for l in indxpopl]
        for l in indxpopl:
            dictelem[l] = dict()
            for strgfeat in namepara.genrelemdefa:
                dictelem[l][strgfeat] = []
            for nameparagenrelem in namepara.genrelem[l]:
                dictelem[l][nameparagenrelem] = paragenr[indxparagenrelemfull[l][nameparagenrelem]]
                if gdat.booldiag:
                    if ((abs(paragenr[indxparagenrelemfull[l][nameparagenrelem]]) < 1e-100 ) & \
                        (abs(paragenr[indxparagenrelemfull[l][nameparagenrelem]]) > 0.)).any():
                        raise Exception('')

                    if numbelem[l] != len(dictelem[l][nameparagenrelem]):
                        if gdat.typeexpr.startswith('HST_WFC3'):
                            numbelem[l] = len(dictelem[l][nameparagenrelem])
                            continue
                        print('l')
                        print(l)
                        print('numbelem[l]')
                        print(numbelem[l])
                        print('dictelem[l]')
                        print(dictelem[l])
                        print('dictelem[l][nameparagenrelem]')
                        print(dictelem[l][nameparagenrelem])
                        print('nameparagenrelem')
                        print(nameparagenrelem)
                        raise Exception('')
    
        if gdat.boolbinsener:
            if gdat.typeverb > 1:
                print('Calculating element spectra...')
            initchro(gdat, gdatmodi, 'spec')
            for l in indxpopl:
                if typeelem[l].startswith('lght'):
                    dictelem[l]['spec'] = retr_elem_spec(gdat, typeelem[l], spectype[l], dictelem[l])

            stopchro(gdat, gdatmodi, 'spec')
        
        if gdat.booldiag:
            for l in indxpopl:
                for g, nameparagenrelem in enumerate(namepara.genrelem[l]):
                    if (scalpara.genrelem[l][g] != 'gaus' and not scalpara.genrelem[l][g].startswith('lnor')) and  \
                       (scalpara.genrelem[l][g] != 'expo' and (dictelem[l][nameparagenrelem] < getattr(minmpara, nameparagenrelem)).any()) or \
                                        (dictelem[l][nameparagenrelem] > getattr(maxmpara, nameparagenrelem)).any():
                        
                        print('')
                        print('')
                        print('')
                        print('l, g')
                        print(l, g)
                        print('nameparagenrelem')
                        print(nameparagenrelem)
                        print('dictelem[l][nameparagenrelem]')
                        summgene(dictelem[l][nameparagenrelem])
                        print('getattr(gmod, minm + nameparagenrelem)')
                        print(getattr(minmpara, nameparagenrelem))
                        print('getattr(gmod, maxm + nameparagenrelem)')
                        print(getattr(maxmpara, nameparagenrelem))
                        print('scalpara.genrelem[l][g]')
                        print(scalpara.genrelem[l][g])
                        raise Exception('')
           
            for l in indxpopl:
                if typeelem[l] == 'lens':
                    if gdat.variasca and 'acut' in indxparagenrelemfull[l]:
                        indx = np.where(paragenr[indxparagenrelemfull[l]['acut']] < 0.)[0]
                        if indx.size > 0:
                            raise Exception('')
                    if gdat.variacut and 'asca' in indxparagenrelemfull[l]:
                        indx = np.where(paragenr[indxparagenrelemfull[l]['asca']] < 0.)[0]
                        if indx.size > 0:
                            raise Exception('')
    
        # calculate element spectra
        for l in indxpopl:
            if typeelem[l].startswith('lght'):
                    
                # evaluate horizontal and vertical position for elements whose position is a power law in image-centric radius
                if typespatdist[l] == 'glc3':
                    dictelem[l]['dlos'], dictelem[l]['xpos'], dictelem[l]['ypos'] = retr_glc3(dictelem[l]['dglc'], \
                                                                                                        dictelem[l]['thet'], dictelem[l]['phii'])
                
                if typespatdist[l] == 'gangexpo':
                    dictelem[l]['xpos'], dictelem[l]['ypos'], = retr_xposypos(dictelem[l]['gang'], \
                                                                                                        dictelem[l]['aang'])
                    
                    if gdat.booldiag:
                        if numbelem[l] > 0:
                            if np.amin(dictelem[l]['xpos']) < minmxpos or \
                               np.amax(dictelem[l]['xpos']) > maxmxpos or \
                               np.amin(dictelem[l]['ypos']) < minmypos or \
                               np.amax(dictelem[l]['ypos']) > maxmypos:
                                raise Exception('Bad coordinates!')

                if typespatdist[l] == 'los3':
                    dictelem[l]['dglc'], dictelem[l]['thet'], dictelem[l]['phii'] = retr_los3(dictelem[l]['dlos'], \
                                                                                                        dictelem[l]['xpos'], dictelem[l]['ypos'])

                # evaluate flux for pulsars
                if typeelem[l] == 'lghtpntspuls':
                    dictelem[l]['lumi'] = retr_lumipuls(dictelem[l]['geff'], dictelem[l]['magf'], dictelem[l]['per0'])
                if typeelem[l] == 'lghtpntsagnntrue':
                    dictelem[l]['reds'] = gdat.redsfromdlosobjt(dictelem[l]['dlos'])
                    dictelem[l]['lumi'] = dictelem[l]['lum0'] * (1. + dictelem[l]['reds'])**4
                if typeelem[l] == 'lghtpntspuls' or typeelem[l] == 'lghtpntsagnntrue':
                    dictelem[l]['flux'] = retr_flux(gdat, dictelem[l]['lumi'], dictelem[l]['dlos'])
                # evaluate spectra
                dictelem[l]['spec'] = retr_elem_spec(gdat, typeelem[l], spectype[l], dictelem[l])

    # determine the indices of the pixels over which element kernels will be evaluated
    if gdat.boolbindspat:
        if numbpopl > 0:
            listindxpixlelem = [[] for l in indxpopl]
            listindxpixlelemconc = [[] for l in indxpopl]
            for l in indxpopl:
                if numbelem[l] > 0 and 'xpos' in dictelem[l] and 'ypos' in dictelem[l]:
                    listindxpixlelem[l], listindxpixlelemconc[l] = retr_indxpixlelemconc(gdat, strgmodl, dictelem, l)
                    
    stopchro(gdat, gdatmodi, 'elem')
    
    # evaluate the model brightness maps
    sbrt = eval_modl(gdat, gdatmodi, strgstat, strgmodl, boolinit=boolinit)

    ### count map
    initchro(gdat, gdatmodi, 'expo')
    cntp = dict()
    cntp['modl'] = retr_cntp(gdat, sbrt['modl'])

    stopchro(gdat, gdatmodi, 'expo')

    # simulated-data specific
    if strgmodl == 'true' and strgstat == 'this':
        cntptemp = draw_simulated_counts(cntp['modl'])
        setattr(gdat, 'cntpdata', cntptemp)

        print('Will process the true model...')
        proc_cntpdata(gdat)

    ## diagnostics
    if gdat.booldiag:
        meancntpmodl = np.mean(cntp['modl'])
        if meancntpmodl > 0.:
            frac = cntp['modl'] / meancntpmodl
        else:
            frac = np.zeros_like(cntp['modl'])
        if np.amin(frac) < -1e-3 and np.amin(cntp['modl']) < -0.1:
            if strgmodl == 'fitt' and gdat.typedata == 'simu' and gdat.typeexpr.startswith('HST_WFC3'):
                print('Warning: fitted HST model prediction went negative; clipping to 1e-20 for compatibility.')
                cntp['modl'] = np.where(cntp['modl'] < 1e-20, 1e-20, cntp['modl'])
            else:
                raise Exception('')
        
        indxcubebadd = np.where(cntp['modl'] < 0.)[0]
        if indxcubebadd.size > 0:
            print('Warning! Model prediction is negative. Correcting to 1e-20...')
            cntp['modl'][indxcubebadd] = 1e-20

    sbrt['modl'] = _retr_sbrt_from_cntp(gdat, cntp['modl'])
    cntp['modl'] = retr_cntp(gdat, sbrt['modl'])
    if (strgstat == 'next' and getattr(gdat, 'boolmakeanimprop', False)
            and getattr(gdatmodi, 'indxprocwork', 0) == 0):
        gmodstat.cntpmodl = np.copy(cntp['modl'])
    if gdat.booldiag:
        setattr(gmodstat, 'cntpmodl', cntp['modl'])
    stopchro(gdat, gdatmodi, 'modl')

    # log-prior
    initchro(gdat, gdatmodi, 'lpri')
    if gdat.typeverb > 1:
        print('Evaluating the prior...')
        
    lpri = np.zeros(gmod.numblpri)
    if gmod.numbpopl > 0:
        
        # parsimony
        for l in gmod.indxpopl:
            if l >= len(gmod.numbparagenrelemsing) or l >= len(gmodstat.numbelem):
                continue
            lpri[0] -= 0.5 * gdat.factpriodoff * gmod.numbparagenrelemsing[l] * gmodstat.numbelem[l]
        
    # power spectrum of the model
    if gdat.boolpenalpridiff:
        sbrtdatapnts = gdat.sbrtdata - sbrt['dfnc']
        if gdat.typepixl == 'heal':
            raise Exception('')
        if gdat.typepixl == 'cart':
            psecodimdatapnts = np.empty((gdat.numbener, gdat.numbsidecarthalf, gdat.numbdqlt))
            psfn = retr_psfn(gdat, psfp, gdat.indxener, gdat.blimpara.angl, gmod.typemodlpsfn, strgmodl)
            fwhm = 2. * retr_psfnwdth(gdat, gmodstat.psfn, 0.5)
            sigm = _gaussian_sigma_approx(fwhm)
            psecodimdatapntsprio = np.exp(-2. * gdat.bctrpara.mpolodim[None, :, None] / (0.1 / sigm[:, None, :]))
            lpridiff = 0.
            for i in gdat.indxener:
                for m in gdat.indxdqlt:
                    psecdatapnts = retr_psec(gdat, sbrtdatapnts[i, :, m])
                    psecodimdatapnts[i, :, m] = retr_psecodim(gdat, psecdatapnts)
                    psecodimdatapnts[i, :, m] /= psecodimdatapnts[i, 0, m]
                    lpridiff += -0.5 * sum_of_squares(psecodimdatapnts[i, :, m] - psecodimdatapntsprio[i, :, m])
                    setattr(gmodstat, 'psecodimdatapntsen%02devt%d' % (i, m), psecodimdatapnts[i, :, m])
                    setattr(gmodstat, 'psecodimdatapntsprioen%02devt%d'% (i, m), psecodimdatapntsprio[i, :, m])
        lpri[1] = lpridiff 
        setattr(gmodstat, 'lpridiff', lpridiff)
        
    if gmod.numbpopl > 0:
        # Poission prior on the number of elements
        if gmod.typemodltran == 'pois':
            meanelem = gmodstat.paragenrscalfull[gmod.indxpara.meanelem]
            for l in gmod.indxpopl:
                lpri[2] += retr_lprbpois(gmodstat.numbelem[l], meanelem[l])
        
        listnameparagenrelem = gmod.namepara.genrelem if hasattr(gmod, 'namepara') and hasattr(gmod.namepara, 'genrelem') else None
        listscalparagenrelem = gmod.scalpara.genrelem if hasattr(gmod, 'scalpara') and hasattr(gmod.scalpara, 'genrelem') else None
        for l in gmod.indxpopl:
            if listnameparagenrelem is None or listscalparagenrelem is None:
                continue
            if l >= len(listnameparagenrelem) or l >= len(listscalparagenrelem):
                continue
            for g, (strgfeat, strgpdfn) in enumerate(zip(listnameparagenrelem[l], listscalparagenrelem[l])):
                lpri[3] += retr_lprielem(gdat, strgmodl, l, g, strgfeat, strgpdfn, gmodstat.paragenrscalfull, gmodstat.dictelem, gmodstat.numbelem)
    lpritotl = np.sum(lpri)
    
    if gdat.typeverb > 1:
        print('lpritotl')
        print(lpritotl)
    
    ### log-likelihood
    initchro(gdat, gdatmodi, 'llik')
    
    if gdat.typeverb > 1:
        print('Evaluating the likelihood...')
    
    llik = retr_llik_eval(gdat, strgmodl, cntp['modl'])
    
    if gdat.typeverb > 1:
        print('cntp[modl]')
        summgene(cntp['modl'])
        print('np.sum(cntp[modl], (1, 2))')
        print(np.sum(cntp['modl'], (1, 2)))
        print('np.sum(gdat.cntpdata, (1, 2))')
        print(np.sum(gdat.cntpdata, (1, 2)))

    if gdat.booldiag:
        if not np.isfinite(llik).all():
            raise Exception('Likelihood is not finite.')
    
    gmodstat.lliktotl = np.sum(llik)
    if gdat.booldiag:
        if isinstance(gmodstat.lliktotl, np.ndarray):
            raise Exception('')
        if not np.isfinite(gmodstat.lliktotl).all():
            raise Exception('')

    numbdoff = gdat.numbdata - gmod.numbparagenrbase
    if gmod.numbpopl > 0:
        for l in gmod.indxpopl:
            numbdoff -= len(gmodstat.indxparagenrelemfull[l]['full'])

    setattr(gmodstat, 'llik', llik)
    setattr(gmodstat, 'llikmean', gmodstat.lliktotl / gdat.numbdata) 
    numbdoffefft = max(gdat.numbdata - numbdoff, 1)
    setattr(gmodstat, 'llikcmea', gmodstat.lliktotl / numbdoffefft) 

    if gdat.typeverb > 1:
        print('llik')
        summgene(llik)
    if gdat.typeverb > 1:
        print('gmodstat.lliktotl')
        print(gmodstat.lliktotl)
    stopchro(gdat, gdatmodi, 'llik')

    lpostotl = retr_lpostotl(lpritotl, gmodstat.lliktotl, getattr(gdat, 'strgpdfn', 'post'))
    if gdat.typeverb > 1:
        print('lpostotl')
        print(lpostotl)

    setattr(gmodstat, 'lpritotl', lpritotl) 
    setattr(gmodstat, 'gmodstat.lliktotl', gmodstat.lliktotl)
    setattr(gmodstat, 'lpostotl', lpostotl) 
    
    stopchro(gdat, gdatmodi, 'lpri')
    
    if strgstat == 'next':
        return

    initchro(gdat, gdatmodi, 'tert')
    
    for l in gmod.indxpopl:
        strgpopl = 'pop%d' % l
        if hasattr(gmodstat, 'numbelempopl') and l < len(gmodstat.numbelempopl):
            numbelemtemp = gmodstat.numbelempopl[l]
        elif hasattr(gmodstat, 'numbelem') and l < len(gmodstat.numbelem):
            numbelemtemp = gmodstat.numbelem[l]
        else:
            numbelemtemp = 0
        setattr(gmodstat, 'numbelem%s' % strgpopl, numbelemtemp)
    
    for name in ['fluxhost', 'sizehost', 'ellphost', 'anglhost', 'serihost', 'beinhost', 'xposhost', 'yposhost']:
        for e in gmod.indxsersfgrd:
            strgsersfgrd = 'isf%d' % e
            setattr(gmodstat, name + strgsersfgrd, getattr(gmodstat, name)[e])

    setattr(gmodstat, 'lpri', lpri)
    
    if gmod.numbpopl > 0:
        setattr(gmodstat, 'lpripena', lpri[0])
    
    dicttert = {}
    
    ## load necessary variables
        
    ## derived variables
    ## residual count map 
    cntp['resi'] = []
    cntp['resi'] = gdat.cntpdata - cntp['modl']
    
    setattr(gmodstat, 'cntpmodl', cntp['modl'])
    setattr(gmodstat, 'cntpresi', cntp['resi'])
    setattr(gmodstat, 'llik', llik)
    #if gmod.boollens:
    #    setattr(gmodstat, 'deflhost', deflhost)
    
    if gmod.boollens:
        chalcedon_mod = _retr_chalcedon()
        defltemp = getattr(gmodstat, 'defl', np.zeros((getattr(gdat, 'numbpixl', 0), 2)))
        setattr(gmodstat, 'defl', defltemp)
        ratimassbeinsqrd = getattr(gmod, 'ratimassbeinsqrd', 1.)
        if not hasattr(gmod, 'nameparaelemsort'):
            gmod.nameparaelemsort = list(getattr(gmod, 'nameparagenrelemampl', ['defs' for _ in gmod.indxpopl]))
        if hasattr(gdat, 'refr') and not hasattr(gdat.refr, 'numbelem'):
            gdat.refr.numbelem = np.zeros(getattr(gdat, 'numbrefr', 0), dtype=int)
        for e in gmod.indxsersfgrd:
            masshostbein = ratimassbeinsqrd * gmodstat.beinhost[e]**2
            setattr(gmodstat, 'masshostisf%dbein' % e, masshostbein)
        ### sort with respect to deflection at scale radius
        if gmod.numbpopl > 0:
            for l in gmod.indxpopl:
                nameparaelemsort = gmod.nameparaelemsort[l]
                if gmodstat.numbelem[l] > 0 and nameparaelemsort in gmodstat.dictelem[l]:
                    indxelemsortampl = np.argsort(gmodstat.dictelem[l][nameparaelemsort])[::-1]
                    for nameparagenrelem in gmod.namepara.genrelem[l]:
                        gmodstat.dictelem[l][nameparagenrelem + 'sort'] = gmodstat.dictelem[l][nameparagenrelem][indxelemsortampl]

        if not hasattr(gmod, 'numbdeflsingplot'):
            gmod.numbdeflsingplot = 2 + getattr(gdat, 'numbdeflsubhplot', 0) + 1
        if not hasattr(gmod, 'boolelemlens'):
            gmod.boolelemlens = 'lens' in getattr(gmod, 'typeelem', [])
        deflhosttemp = [getattr(gmodstat, 'deflhostisf%d' % e, np.zeros((gdat.numbpixlcart, 2))) for e in gmod.indxsersfgrd]
        deflextrtemp = getattr(gmodstat, 'deflextr', np.zeros((gdat.numbpixlcart, 2)))
        defltotltemp = getattr(gmodstat, 'defl', np.zeros((gdat.numbpixlcart, 2)))
        deflsubhtemp = getattr(gmodstat, 'deflsubh', np.zeros((gdat.numbpixl, 2)))

        # Compatibility fallback: some sparse paths leave total deflection unset,
        # even though component deflections are present.
        defltotltemp = np.asarray(defltotltemp)
        boolrebuilddefl = False
        if defltotltemp.shape != (gdat.numbpixlcart, 2):
            boolrebuilddefl = True
        else:
            booldeflzero = np.all(np.abs(defltotltemp) == 0.)
            boolcompnonzero = False
            if np.asarray(deflextrtemp).shape == (gdat.numbpixlcart, 2) and np.any(np.abs(deflextrtemp) > 0.):
                boolcompnonzero = True
            if np.asarray(deflsubhtemp).shape == (gdat.numbpixlcart, 2) and np.any(np.abs(deflsubhtemp) > 0.):
                boolcompnonzero = True
            if not boolcompnonzero:
                for hosttemp in deflhosttemp:
                    if np.asarray(hosttemp).shape == (gdat.numbpixlcart, 2) and np.any(np.abs(hosttemp) > 0.):
                        boolcompnonzero = True
                        break
            if booldeflzero and boolcompnonzero:
                boolrebuilddefl = True
        if boolrebuilddefl:
            defltotltemp = np.zeros((gdat.numbpixlcart, 2))
            for hosttemp in deflhosttemp:
                hostarr = np.asarray(hosttemp)
                if hostarr.shape == defltotltemp.shape:
                    defltotltemp += hostarr
            deflextrarr = np.asarray(deflextrtemp)
            if deflextrarr.shape == defltotltemp.shape:
                defltotltemp += deflextrarr
            deflsubharr = np.asarray(deflsubhtemp)
            if deflsubharr.shape == defltotltemp.shape:
                defltotltemp += deflsubharr
            setattr(gmodstat, 'defl', defltotltemp)
        deflsing = np.zeros((gdat.numbpixlcart, 2, gmod.numbdeflsingplot))
        conv = np.zeros((gdat.numbpixlcart))
        convpsec = np.zeros(((gdat.numbsidecarthalf)**2))
        convpsecodim = np.zeros((gdat.numbsidecarthalf))
        if gmod.numbpopl > 0:
            if gmod.boolelemlens:
                gmod.indxpopllens = gmod.typeelem.index('lens')
        numbdeflsing = 2
        if gmod.numbpopl > 0:
            if gmod.boolelemlens:
                if gmodstat.numbelem[gmod.indxpopllens] > 0:
                    numbdeflsing += min(gdat.numbdeflsubhplot, gmodstat.numbelem[gmod.indxpopllens]) 
                    numbdeflsing += 1
                for k in range(numbdeflsing):
                    indxpixltemp = gdat.indxpixlcart
                    if k == 0:
                        deflsing[indxpixltemp, :, k] = sum(deflhosttemp)
                    elif k == 1:
                        deflsing[indxpixltemp, :, k] = deflextrtemp
                    elif k == 2:
                        deflsing[indxpixltemp, :, k] = defltotltemp - deflextrtemp - sum(deflhosttemp)
                    else:
                        lensdict = gmodstat.dictelem[gmod.indxpopllens]
                        indxlens = k - 3

                        def _lens_val(name, default=0.):
                            valsort = lensdict.get(name + 'sort', None)
                            if valsort is not None:
                                arr = np.atleast_1d(valsort)
                            else:
                                arr = np.atleast_1d(lensdict.get(name, np.array([default])))
                            if arr.size == 0:
                                return np.array([default])
                            indxuse = min(max(indxlens, 0), arr.size - 1)
                            return np.array([arr[indxuse]])

                        asca = _lens_val('asca', 0.)
                        acut = _lens_val('acut', 0.)
                        xpossubh = _lens_val('xpos', 0.)
                        ypossubh = _lens_val('ypos', 0.)
                        defssubh = _lens_val('defs', 0.)
                        listindxpixlsubh = listindxpixlelem[gmod.indxpopllens]
                        if len(listindxpixlsubh) > 0:
                            indxpixlsubh = listindxpixlsubh[min(indxlens, len(listindxpixlsubh) - 1)]
                        else:
                            indxpixlsubh = gdat.indxpixlcart
                        deflsing[indxpixlsubh, :, k] = chalcedon_mod.retr_defl(gdat.xposgrid, gdat.yposgrid, indxpixlsubh, \
                                                                                xpossubh, ypossubh, defssubh, asca=asca, acut=acut)

        # convergence
        ## total
        conv[:] = retr_conv(gdat, defltotltemp) 
        convhost = np.zeros((gmod.numbsersfgrd, gdat.numbpixlcart))
        for e in gmod.indxsersfgrd:
            convhost[e, :] = retr_conv(gdat, deflhosttemp[e]) 
        
        ### power spectrum
        #### two dimensional
        convpsec[:] = retr_psec(gdat, conv[:])
        
        #### one dimensional
        convpsecodim[:] = retr_psecodim(gdat, convpsec[:]) 
        setattr(gmodstat, 'convpsec', convpsec)
        setattr(gmodstat, 'convpsecodim', convpsecodim)
        setattr(gmodstat, 'conv', conv[...])
        for e in gmod.indxsersfgrd:
            setattr(gmodstat, 'convisf%d' % e, convhost[e, ...])
        
        ## subhalos
        if gmod.numbpopl > 0:
            if gmod.boolelemlens:
                convelem = np.zeros((gdat.numbpixl))
                convpsecelem = np.zeros(((gdat.numbsidecarthalf)**2))
                convpsecelemodim = np.zeros((gdat.numbsidecarthalf))
                ### convergence
                convelem[:] = retr_conv(gdat, deflsubhtemp) 
                ###  power spectrum
                ##### two dimensional
                convpsecelem[:] = retr_psec(gdat, convelem[:])
                ##### one dimensional
                convpsecelemodim[:] = retr_psecodim(gdat, convpsecelem[:]) 
                setattr(gmodstat, 'convpsecelem', convpsecelem)
                setattr(gmodstat, 'convpsecelemodim', convpsecelemodim)
                setattr(gmodstat, 'convelem', convelem[...])
                setattr(gmodstat, 'defl', defltotltemp)
        
        ### magnification
        deflsingmgtd = np.zeros((gdat.numbpixlcart, gmod.numbdeflsingplot))
        magn = 1. / retr_invm(gdat, defltotltemp) 
        histdefl = np.histogram(defltotltemp, bins=gmod.blimpara.defl)[0]
        deflsingmgtd = quadrature_sum(deflsing[...], axis=1)
        if gmod.numbpopl > 0:
            if gmod.boolelemlens:
                histdeflsubh = np.histogram(deflsubhtemp, bins=gdat.blimpara.deflsubh)[0]
                setattr(gmodstat, 'histdeflsubh', histdeflsubh)
        setattr(gmodstat, 'histdefl', histdefl)
        setattr(gmodstat, 'magn', magn)
        setattr(gmodstat, 'deflsing', deflsing)
        setattr(gmodstat, 'deflsingmgtd', deflsingmgtd)
    
    ## element related
    if gmod.numbpopl > 0:
        if gdat.numbpixl == 1:
            for l in gmod.indxpopl:
                for k in range(gmodstat.numbelem[l]):
                    setattr(gmodstat, 'speclinepop%d%04d' % (l, k), gmodstat.dictelem[l]['spec'][:, k])
        
        if gdat.typedata == 'simu' and strgmodl == 'true' and gdat.numbpixl > 1:
            gdat.refrxpos = [[] for l in gmod.indxpopl]
            gdat.refrypos = [[] for l in gmod.indxpopl]
            for l in gmod.indxpopl:
                xposarr = np.asarray(gmodstat.dictelem[l]['xpos'])
                yposarr = np.asarray(gmodstat.dictelem[l]['ypos'])
                gdat.refrxpos[l] = np.tile(xposarr, [3] + list(np.ones(xposarr.ndim, dtype=int)))
                gdat.refrypos[l] = np.tile(yposarr, [3] + list(np.ones(yposarr.ndim, dtype=int)))
    
        for l in gmod.indxpopl:
            if gmod.typeelem[l] == 'lghtpntspuls':
                gmodstat.dictelem[l]['per1'] = retr_per1(gmodstat.dictelem[l]['per0'], gmodstat.dictelem[l]['magf'])
        
    if gmod.numbpopl > 0:
        if strgstat == 'this' or gdat.boolrefeforc and strgmodl == 'fitt':
            indxrefr = getattr(gdat, 'indxrefr', [])
            indxelemrefrasschits = [[[] for l in gmod.indxpopl] for q in indxrefr]
            indxelemfittasschits = [[[] for l in gmod.indxpopl] for q in indxrefr]
            for q in indxrefr:
                # correlate the fitting model elements with the reference elements
                if gdat.boolinforefr and not (strgmodl == 'true' and gdat.typedata == 'simu') and gdat.boolasscrefr[q]:
                    for l in gmod.indxpopl:
                        if gdat.refr.numbelem[q] == 0:
                            continue
                        
                        indxelemfittmatr = np.empty((gdat.refr.numbelem[q], gmodstat.numbelem[l]), dtype=int)
                        indxelemrefrmatr = np.empty((gdat.refr.numbelem[q], gmodstat.numbelem[l]), dtype=int)
                        matrdist = np.empty((gdat.refr.numbelem[q], gmodstat.numbelem[l]))
                        for k in range(gmodstat.numbelem[l]):
                            # construct a matrix of angular distances between reference and fitting elements
                            if gmod.typeelem[l].startswith('lghtline'):
                                matrdist[:, k] = abs(gdat.refrelin[q][0, :] - gmodstat.dictelem[l]['elin'][k]) / gdat.refrelin[q][0, :]
                            else:
                                matrdist[:, k] = retr_angldist(gdat, gdat.refr.dictelem[q]['xpos'][0, :], gdat.refr.dictelem[q]['ypos'][0, :], gmodstat.dictelem[l]['xpos'][k], gmodstat.dictelem[l]['ypos'][k])
                            indxelemrefrmatr[:, k] = np.arange(gdat.refr.numbelem[q])
                            indxelemfittmatr[:, k] = k
                        matrdist = matrdist.flatten()
                        indxelemrefrmatr = indxelemrefrmatr.flatten()
                        indxelemfittmatr = indxelemfittmatr.flatten()

                        # take only angular separations smaller than some threshold
                        indxmatrthrs = np.where(matrdist < gdat.anglassc)
                        matrdist = matrdist[indxmatrthrs]
                        indxelemrefrmatr = indxelemrefrmatr[indxmatrthrs]
                        indxelemfittmatr = indxelemfittmatr[indxmatrthrs]

                        # sort the remaining associations with respect to distance
                        indxmatrsort = np.argsort(matrdist)
                        matrdist = matrdist[indxmatrsort]
                        indxelemrefrmatr = indxelemrefrmatr[indxmatrsort]
                        indxelemfittmatr = indxelemfittmatr[indxmatrsort]
                        
                        for c in range(matrdist.size):
                            if indxelemrefrmatr[c] in indxelemrefrasschits[q][l] or indxelemfittmatr[c] in indxelemfittasschits[q][l]:
                                continue
                            indxelemrefrasschits[q][l].append(indxelemrefrmatr[c])
                            indxelemfittasschits[q][l].append(indxelemfittmatr[c])
                        
                        indxelemrefrasschits[q][l] = np.array(indxelemrefrasschits[q][l])
                        indxelemfittasschits[q][l] = np.array(indxelemfittasschits[q][l])
                setattr(gmodstat, 'indxelemrefrasschits', indxelemrefrasschits)
                setattr(gmodstat, 'indxelemfittasschits', indxelemfittasschits)
                
                indxelemrefrasscmiss = [[[] for l in gmod.indxpopl] for q in gdat.indxrefr]
                indxelemfittasscfals = [[[] for l in gmod.indxpopl] for q in gdat.indxrefr]
                for q in gdat.indxrefr:
                    for l in gmod.indxpopl:
                        # indices of the reference elements not associated with the fitting model elements
                        if gdat.refr.numbelem[q] > 0:
                            indxelemrefrasscmiss[q][l] = np.setdiff1d(np.arange(gdat.refr.numbelem[q]), indxelemrefrasschits[q][l])
                        # indices of the fitting model elements not associated with the reference elements
                        if gmodstat.numbelem[l] > 0:
                            indxelemfittasscfals[q][l] = np.setdiff1d(np.arange(gmodstat.numbelem[l]), indxelemfittasschits[q][l])
                setattr(gmodstat, 'indxelemrefrasscmiss', indxelemrefrasscmiss)
                setattr(gmodstat, 'indxelemfittasscfals', indxelemfittasscfals)
                
                for q in gdat.indxrefr:
                    if gdat.refr.numbelem[q] == 0:
                        continue
                    for l in gmod.indxpopl:
                        # collect the associated reference element parameter for each fitting element 
                        for strgfeat in gdat.refr.namepara.elemonly[q][l]:
                            name = strgfeat + gdat.listnamerefr[q]
                            if strgfeat != 'spec' and strgfeat != 'specplot':
                                refrfeat = getattr(gdat.refr, strgfeat)
                                gmodstat.dictelem[l][name] = np.zeros(gmodstat.numbelem[l])
                                if len(refrfeat[q]) > 0 and len(indxelemrefrasschits[q][l]) > 0:
                                    gmodstat.dictelem[l][name][indxelemfittasschits[q][l]] = refrfeat[q][0, indxelemrefrasschits[q][l]]
                        
                        # collect the error in the associated reference element amplitude
                        if len(indxelemfittasschits[q][l]) > 0:
                            gmodstat.dictelem[l]['aerr' + gdat.listnamerefr[q]] = np.zeros(gmodstat.numbelem[l])
                            fittfeattemp = gmodstat.dictelem[l][gmod.nameparagenrelemampl[l]][indxelemfittasschits[q][l]]
                            refrfeattemp = gdat.refr.dictelem[q][gmod.nameparagenrelemampl[l]][0, indxelemrefrasschits[q][l]]
                            if gdat.booldiag:
                                if not np.isfinite(refrfeattemp).all():
                                    raise Exception('')
                            gmodstat.dictelem[l]['aerr' + gdat.listnamerefr[q]][indxelemfittasschits[q][l]] = 100. * (fittfeattemp - refrfeattemp) / refrfeattemp
                
            if gdat.boolrefeforc and strgmodl == 'fitt':
                for l in gmod.indxpopl:
                    for strgfeat in gmod.namepara.genrelem[l]:
                        if strgfeat in gdat.refr.namepara.elem[gdat.indxrefrforc[l]]:
                            if len(indxelemrefrasschits[gdat.indxrefrforc[l]][l]) == 0:
                                continue
                            refrfeat = getattr(gdat.refr, strgfeat)[gdat.indxrefrforc[l]][0, indxelemrefrasschits[gdat.indxrefrforc[l]][l]]
                            if len(gmodstat.dictelem[l][strgfeat]) == 0:
                                continue
                            lpritotl += -2. * np.sum(1e6 * (gmodstat.dictelem[l][strgfeat][indxelemfittasschits[gdat.indxrefrforc[l]][l]] - refrfeat)**2 / refrfeat**2)

    # other tertiary variables continues
    ## number of degrees of freedom
    chi2doff = sum_squared_residuals_over_variance(cntp['resi'], gdat.varidata) / max(numbdoff, 1)
    if gdat.booldiag:
        if not np.isfinite(cntp['resi']).all():
            raise Exception('')
        if not np.isfinite(numbdoff):
            raise Exception('')
        if not np.isfinite(chi2doff):
            raise Exception('')
    setattr(gmodstat, 'numbdoff', numbdoff)
    setattr(gmodstat, 'chi2doff', chi2doff)
    
    if np.any(gmod.boolelempsfn) and gmod.numbpopl > 0 and hasattr(gmodstat, 'psfn'):
        gmodstat.fwhmpsfn = 2. * retr_psfnwdth(gdat, gmodstat.psfn, 0.5)
            
    if gmod.numbpopl > 0:
        boolelemlght = getattr(gmod, 'boolelemlght', None)
        
        ### derived parameters
        for l in gmod.indxpopl:
            if boolelemlght is not None and l < len(boolelemlght):
                boollghtpopl = boolelemlght[l]
            else:
                boollghtpopl = hasattr(gmod, 'typeelem') and l < len(gmod.typeelem) and str(gmod.typeelem[l]).startswith('lght')

            # luminosity
            if boollghtpopl and 'flux' in gmod.namepara.genrelem[l]:
                for strgfeat in gmod.namepara.genrelem[l]:
                    if strgfeat.startswith('reds') and strgfeat != 'reds':
                        namerefr = strgfeat[-4:]
                        gmodstat.dictelem[l]['lumi' + namerefr] = np.zeros(gmodstat.numbelem[l]) + np.nan
                        gmodstat.dictelem[l]['dlos' + namerefr] = np.zeros(gmodstat.numbelem[l]) + np.nan
                        reds = gmodstat.dictelem[l]['reds' + namerefr]
                        indxgood = np.where(np.isfinite(gmodstat.dictelem[l]['reds' + namerefr]))[0]
                        if indxgood.size > 0:
                            # retr_lumi uses gdat.ergsgevv, so flux/luminosity here are in GeV-based units (as for Fermi-LAT), not generically unit-agnostic.
                            dlos = gdat.adisobjt(reds)
                            gmodstat.dictelem[l]['dlos' + namerefr][indxgood] = dlos
                            lumi = retr_lumi(gdat, gmodstat.dictelem[l]['flux'], dlos, reds)
                            gmodstat.dictelem[l]['lumi' + namerefr][indxgood] = lumi
        
            if gmod.typeelem[l] == 'lghtpntsagnntrue':
                gmodstat.dictelem[l]['reds'] = gdat.redsfromdlosobjt(gmodstat.dictelem[l]['dlos'])
            if gmod.typeelem[l] == 'lghtpntspuls':
                gmodstat.dictelem[l]['mass'] = full([numbelem[l]], 3.)

            if gdat.typeverb > 1:
                print('l')
                print(l)
            if gdat.boolbindspat:
                #### radial and angular coordinates
                if 'xpos' in gmodstat.dictelem[l] and 'ypos' in gmodstat.dictelem[l]:
                    xposarr = np.asarray(gmodstat.dictelem[l]['xpos'])
                    yposarr = np.asarray(gmodstat.dictelem[l]['ypos'])
                    gmodstat.dictelem[l]['xpos'] = xposarr
                    gmodstat.dictelem[l]['ypos'] = yposarr
                    gmodstat.dictelem[l]['gang'] = retr_gang(xposarr, yposarr)
                    gmodstat.dictelem[l]['aang'] = retr_aang(xposarr, yposarr)
                else:
                    gmodstat.dictelem[l]['gang'] = np.zeros(gmodstat.numbelem[l]) + np.nan
                    gmodstat.dictelem[l]['aang'] = np.zeros(gmodstat.numbelem[l]) + np.nan
            
            if boollghtpopl:
                #### number of expected counts
                if gdat.boolbindspat:
                    if 'xpos' in gmodstat.dictelem[l] and 'ypos' in gmodstat.dictelem[l]:
                        gmodstat.dictelem[l]['cnts'] = retr_cntspnts(gdat, [gmodstat.dictelem[l]['xpos'], gmodstat.dictelem[l]['ypos']], gmodstat.dictelem[l]['spec'])
                    else:
                        gmodstat.dictelem[l]['cnts'] = np.zeros(gmodstat.numbelem[l]) + np.nan
                else:
                    gmodstat.dictelem[l]['cnts'] = retr_cntspnts(gdat, [gmodstat.dictelem[l]['elin']], gmodstat.dictelem[l]['spec'])
            
            #### delta log-likelihood
            gmodstat.dictelem[l]['deltllik'] = np.zeros(gmodstat.numbelem[l])
            if not (strgmodl == 'true' and (gdat.checprio or gdat.typedata == 'simu')):
                if gdat.typeverb > 1:
                    print('Calculating log-likelihood differences when removing elements from the model.')
                for k in range(gmodstat.numbelem[l]):
                    
                    # construct gdatmodi
                    gdatmoditemp = None

                    gdatmoditemp = tdpy.gdatstrt()
                    gdatmoditemp.this = tdpy.gdatstrt()
                    gdatmoditemp.next = tdpy.gdatstrt()
                    gdatmoditemp.this.indxpara = tdpy.gdatstrt()
                    gdatmoditemp.next.indxpara = tdpy.gdatstrt()
                    gdatmoditemp.this.indxelemfull = deepcopy(gmodstat.indxelemfull)
                    gdatmoditemp.this.paragenrscalfull = np.copy(gmodstat.paragenrscalfull)
                    gdatmoditemp.this.paragenrunitfull = np.copy(gmodstat.paragenrunitfull)

                    prop_stat(gdat, gdatmoditemp, strgmodl, deth=True, thisindxpopl=l, thisindxelem=k)
                    proc_samp(gdat, gdatmoditemp, 'next', strgmodl)#, boolinit=boolinit)
                    
                    if gdat.booldiag:
                        if not np.isfinite(gmodstat.lliktotl):
                            raise Exception('')
                    
                    gdatobjttemp = retr_gdatobjt(gdat, gdatmoditemp, strgmodl)#, boolinit=boolinit)
                    nextlliktotl = gdatobjttemp.next.lliktotl
                    gmodstat.dictelem[l]['deltllik'][k] = gmodstat.lliktotl - nextlliktotl
                    
                if gdat.typeverb > 1:
                    print('deltllik calculation ended.')
    
    # more derived parameters
    if ((gmod.typeevalpsfn == 'kern' or gmod.typeevalpsfn == 'full')
            and (strgmodl == 'true' or boolinit or gdat.boolmodipsfn)
            and not isinstance(gmodstat.psfnintp, FieldDependentPSF)):
        ### PSF FWHM [rad]
        angl = np.linspace(0., gdat.maxmgangdata, 2000)  # [rad]
        psfn = gmodstat.psfnintp(angl)
        # the first angle below half the central value bounds the half width
        fwhm = 2. * angl[np.argmax(psfn < 0.5 * psfn[:, :1, :], axis=1)]
        setattr(gmodstat, 'fwhm', fwhm)
    
    if gmod.numbpopl > 0 and gmod.boolelemsbrtdfncanyy:
        
        if gmod.numbpopl > 0:
            sbrt['dfnctotl'] = np.zeros_like(gdat.expo)
            sbrt['dfncsubt'] = np.zeros_like(gdat.expo)
            sbrt['dfncsupt'] = np.zeros_like(gdat.expo)
            for l in gmod.indxpopl:
                if gmod.boolcalcerrr[l]:
                    sbrt['dfncfull'] = np.zeros_like(gdat.expo)
                if gmod.boolelemsbrt[l]:
                    for k in range(gmodstat.numbelem[l]):
                        
                        # read normalization from the element dictionary
                        if gmod.boolelemlght[l]:
                            varbamplextd = gmodstat.dictelem[l]['spec'][:, k]
                        if gmod.typeelem[l].startswith('clus'):
                            varbamplextd = gmodstat.dictelem[l]['nobj'][None, k]
                        
                        # calculate imprint on the element surface brightness state variable
                        if gmod.boolelempsfn[l]:
                            sbrttemp = retr_sbrtpnts(gdat, gmodstat.dictelem[l]['xpos'][k], gmodstat.dictelem[l]['ypos'][k], \
                                                                                                    varbamplextd, gmodstat.psfnintp, listindxpixlelem[l][k])
                        indxpixltemp = listindxpixlelem[l][k]

                        if gmod.typeelem[l].startswith('lghtline'):
                            sbrttemp = gmodstat.dictelem[l]['spec'][:, k, None, None]
                        
                        # add it to the state variable depending on the significance
                        sbrt['dfnctotl'][:, indxpixltemp, :] += sbrttemp
                        if gmodstat.dictelem[l]['deltllik'][k] > 35:
                            sbrt['dfncsupt'][:, indxpixltemp, :] += sbrttemp
                        if gmodstat.dictelem[l]['deltllik'][k] < 35:
                            sbrt['dfncsubt'][:, indxpixltemp, :] += sbrttemp
                        
                        # calculate imprint without PSF truncation to calculate approximation errors
                        if gmod.boolcalcerrr[l]:
                            sbrt['dfncfull'][:, :, :] += retr_sbrtpnts(gdat, gmodstat.dictelem[l]['xpos'][k], gmodstat.dictelem[l]['ypos'][k], \
                                                                                                            varbamplextd, gmodstat.psfnintp, gdat.indxpixl)
            
                setattr(gmodstat, 'sbrtdfncsubtpop%d' % l, sbrt['dfncsubt'])
                
    if gmod.numbpopl > 0 and gmod.boolelemsbrtextsbgrdanyy:
        if gdat.booldiag:
            numbtemp = 0
            for l in gmod.indxpopl:
                if gmod.boolelemsbrtextsbgrd[l]:
                    numbtemp += np.sum(gmodstat.numbelem[l])
            if numbtemp > 0 and (sbrtextsbgrd == 0.).all():
                raise Exception('')

        sbrt['bgrdexts'] = sbrtextsbgrd

    #### count maps
    cntp = dict()
    listnamegcomactv = list(getattr(gmod, 'listnamegcom', []))
    if len(listnamegcomactv) == 0:
        listnamegcomactv = ['modl']
    # Compatibility fallback: sparse bookkeeping can drop physical components
    # (e.g., lens) from listnamegcom, which then zeroes frame diagnostics.
    listnamecompat = [name for name in ['lens', 'bgrd', 'extsbgrd', 'dfnc', 'dfncsubt', 'modl'] if name in sbrt]
    listnamecompat += sorted([name for name in sbrt.keys() if name.startswith('hostisf') or name.startswith('back')])
    for name in listnamecompat:
        if name not in listnamegcomactv:
            listnamegcomactv.append(name)

    for name in listnamegcomactv:
        
        if gdat.typeverb > 1:
            print('Computing the count map for %s...' % name)
        
        cntp[name] = retr_cntp(gdat, sbrt[name])
        setattr(gmodstat, 'cntp' + name, cntp[name])
    
    ### spatial averages
    sbrtmean = dict()
    sbrtstdv = dict()
    for name in gmod.listnamegcom:
        sbrtmean[name], sbrtstdv[name] = retr_spatmean(gdat, sbrt[name])
        for b in gdat.indxspatmean:
            setattr(gmodstat, 'sbrt%smea%d' % (name, b), sbrtmean[name][b])
            setattr(gmodstat, 'sbrt%sstd%d' % (name, b), sbrtstdv[name][b])
    
    if gmod.numbpopl > 0:
        if gmod.boolelemsbrtdfncanyy:
            for i in gdat.indxener:
                if 'dark' in gmod.listnamegcom:
                    fracsdenmeandarkdfncsubt = sbrtmean['dfncsubt'][0][0][i] / (sbrtmean['dfncsubt'][0][0][i] + sbrtmean['dark'][0][0][i])
                else:
                    fracsdenmeandarkdfncsubt = 1.
                setattr(gmodstat, 'fracsdenmeandarkdfncsubten%02d' % i, np.array([fracsdenmeandarkdfncsubt]))
            
            if 'dark' in gmod.listnamegcom:
                booldfncsubt = float(np.where(sbrtmean['dfncsubt'][0][0] > sbrtmean['dark'][0][0])[0].any())
            else:
                booldfncsubt = 1.
            setattr(gmodstat, 'booldfncsubt', np.array([booldfncsubt]))

    # find the 1-point function of the count maps of all emission components including the total emission
    if hasattr(gdat, 'blimpara') and hasattr(gdat.blimpara, 'cntpmodl'):
        for name in gmod.listnamegcom:
            namehistcntp = 'histcntp' + name
            for m in gdat.indxdqlt:
                if gdat.numbdqlt > 1:
                    namehistcntp += 'evt%d' % m
                for i in gdat.indxener: 
                    if gdat.numbener > 1:
                        namehistcntp += 'en%02d' % i
                    
                    histcntp = np.histogram(cntp[name][i, :, m], bins=gdat.blimpara.cntpmodl)[0]
                    setattr(gmodstat, namehistcntp, histcntp)
                    
                    if False and i == 0 and m == 0 and (name == 'dfnc' or name == 'dfncsubt'):
                        for strgbins in ['lowr', 'higr']:
                            strgtemp = 'histcntp' + strgbins + name + 'en%02devt%d' % (i, m)
                            if strgbins == 'lowr':
                                setattr(gmod, strgtemp, np.array([float(np.sum(histcntp[:gdat.numbtickcbar-1]))]))
                            else:
                                setattr(gmod, strgtemp, np.array([float(np.sum(histcntp[gdat.numbtickcbar-1:]))]))
                else:
                    histcntp = np.histogram(cntp[name][:, 0, m], bins=gdat.blimpara.cntpmodl)[0]
                    setattr(gmodstat, 'histcntp' + name + 'evt%d' % m, histcntp)

    if gmod.boollens and 'lens' in cntp:
        if strgmodl == 'true':
            s2nr = []
            s2nr = cntp['lens'] / np.sqrt(cntp['modl'])
            setattr(gmodstat, 's2nr', s2nr)
        cntplensgrad = np.empty((gdat.numbener, gdat.numbpixlcart, gdat.numbdqlt, 2))
        for i in gdat.indxener:
            for m in gdat.indxdqlt:
                cntplenstemp = np.zeros(gdat.numbpixlcart)
                cntplenstemp[gdat.indxpixlrofi] = cntp['lens'][i, :, m]
                cntplensgrad[i, :, m, :] = retr_gradmaps(gdat, cntplenstemp) * gdat.sizepixl
        
        cntplensgradmgtd = quadrature_sum(cntplensgrad, axis=3)
        cntplensgrad *= gdat.sizepixl
        indx = np.where(np.fabs(cntplensgrad) > 1. * gdat.sizepixl)
        cntplensgrad[indx] = np.sign(cntplensgrad[indx]) * 1. * gdat.sizepixl
        deflcurr = getattr(gmodstat, 'defl', None)
        if deflcurr is not None:
            deflcurr = np.asarray(deflcurr)
            if deflcurr.ndim == 2 and deflcurr.shape[1] == 2:
                deflmgtd = quadrature_sum(deflcurr, axis=1)
                setattr(gmodstat, 'deflmgtd', deflmgtd)
        setattr(gmodstat, 'cntplensgrad', cntplensgrad)
        setattr(gmodstat, 'cntplensgradmgtd', cntplensgradmgtd)

    if gmod.numbpopl > 0:
        boolelemlght = getattr(gmod, 'boolelemlght', None)
        for l in gmod.indxpopl:
            if boolelemlght is not None and l < len(boolelemlght):
                boollghtpopl = boolelemlght[l]
            else:
                boollghtpopl = hasattr(gmod, 'typeelem') and l < len(gmod.typeelem) and str(gmod.typeelem[l]).startswith('lght')
            if boollghtpopl:
                #### spectra
                if gdat.boolbindspat:
                    sindcolr = [gmodstat.dictelem[l]['sindcolr%04d' % i] for i in gdat.indxenerinde]
                    gmodstat.dictelem[l]['specplot'] = retr_spec(gdat, gmodstat.dictelem[l]['flux'], sind=gmodstat.dictelem[l]['sind'], \
                                                                 curv=gmodstat.dictelem[l]['curv'], expc=gmodstat.dictelem[l]['expc'], \
                                                                 sindcolr=sindcolr, spectype=gmod.spectype[l], plot=True)
                
                if gdat.typedata == 'inpt':
                    if gdat.typeexpr == 'ferm':
                        try:
                            gmodstat.dictelem[l]['sbrt0018'] = gdat.sbrt0018objt(gmodstat.dictelem[l]['ypos'], gmodstat.dictelem[l]['xpos'])
                        except:
                            gmodstat.dictelem[l]['sbrt0018'] = gmodstat.dictelem[l]['ypos'] * 0.

            if gmod.typeelem[l] == 'lens':
                #### distance to the source
                if gmod.boollens and 'xpos' in gmodstat.dictelem[l] and 'ypos' in gmodstat.dictelem[l]:
                    xpossourtemp = getattr(gmodstat, 'xpossour', 0.)
                    ypossourtemp = getattr(gmodstat, 'ypossour', 0.)
                    gmodstat.dictelem[l]['distsour'] = retr_angldist(gdat, gmodstat.dictelem[l]['xpos'],  gmodstat.dictelem[l]['ypos'], xpossourtemp, ypossourtemp)
                
                if getattr(gmod, 'boollenssubh', False) and hasattr(chalcedon_mod, 'retr_deflcutf'):
                    if 'lens' not in cntp:
                        continue
                    reqrkeys = ['xpos', 'ypos', 'defs', 'asca', 'acut']
                    if any(name not in gmodstat.dictelem[l] for name in reqrkeys):
                        continue
                    gmodstat.dictelem[l]['deflprof'] = np.empty((gdat.numbbinspara.anglfull, gmodstat.numbelem[l]))
                    gmodstat.dictelem[l]['mcut'] = np.empty(gmodstat.numbelem[l])
                    gmodstat.dictelem[l]['rele'] = np.empty(gmodstat.numbelem[l])
                    gmodstat.dictelem[l]['reln'] = np.empty(gmodstat.numbelem[l])
                    gmodstat.dictelem[l]['relk'] = np.empty(gmodstat.numbelem[l])
                    gmodstat.dictelem[l]['relf'] = np.empty(gmodstat.numbelem[l])
                    gmodstat.dictelem[l]['reld'] = np.empty(gmodstat.numbelem[l])
                    gmodstat.dictelem[l]['relc'] = np.empty(gmodstat.numbelem[l])
                    gmodstat.dictelem[l]['relm'] = np.empty(gmodstat.numbelem[l])

                    iref = gdat.indxener[0]
                    mref = gdat.indxdqlt[0]
                    cntplensobjt = sp.interpolate.RectBivariateSpline(gdat.bctrpara.yposcart, gdat.bctrpara.xposcart, \
                                                            cntp['lens'][iref, :, mref].reshape((gdat.numbsidecart, gdat.numbsidecart)).T)
                    
                    for k in np.arange(gmodstat.numbelem[l]):
                        
                        asca = gmodstat.dictelem[l]['asca'][k]
                        acut = gmodstat.dictelem[l]['acut'][k]
                        
                        #### deflection profiles
                        gmodstat.dictelem[l]['deflprof'][:, k] = chalcedon_mod.retr_deflcutf(gdat.bctrpara.anglfull, gmodstat.dictelem[l]['defs'][k], asca, acut)
         
                        ### truncated mass 
                        gmodstat.dictelem[l]['mcut'][k] = chalcedon_mod.retr_mcut(gmodstat.dictelem[l]['defs'][k], asca, acut, gmod.adislens, gmod.mdencrit)

                        #### relevance, the dot product with the source flux gradient
                        # Limitation: uses only the first energy and PSF-class bin (cntp['lens'][0, :, 0]); does not weight/combine across multiple bins.
                        gmodstat.dictelem[l]['rele'][k] = retr_rele(gdat, cntp['lens'][0, :, 0], gmodstat.dictelem[l]['xpos'][k], gmodstat.dictelem[l]['ypos'][k], \
                                                                              gmodstat.dictelem[l]['defs'][k], asca, acut, gdat.indxpixl)
                        
                        #gmodstat.dictelem[l]['relf'][k] = retr_rele(gdat, cntp['lens'][0, :, 0], gmodstat.dictelem[l]['xpos'][k], gmodstat.dictelem[l]['ypos'][k], \
                        #                                                 gmodstat.dictelem[l]['defs'][k], asca, acut, gdat.indxpixl, cntpmodl=cntp['modl'][0, :, 0])
                        #
                        #deflelem = chalcedon.retr_defl(gdat.xposgrid, gdat.yposgrid, gdat.indxpixl, gmodstat.dictelem[l]['xpos'][k], \
                        #                                                    gmodstat.dictelem[l]['ypos'][k], gmodstat.dictelem[l]['defs'][k], asca=asca, acut=acut)
                        #yposprim = gdat.yposgrid - deflelem[:, 1]
                        #xposprim = gdat.xposgrid - deflelem[:, 0]
                        #gmodstat.dictelem[l]['relm'][k] = np.mean(abs(cntp['lens'][0, :, 0] - cntplensobjt(yposprim, xposprim, grid=False).flatten()))
                        #
                        #
                        #gmodstat.dictelem[l]['relk'][k] = gmodstat.dictelem[l]['relm'][k] / gmodstat.dictelem[l]['defs'][k] * gdat.sizepixl
                        #gmodstat.dictelem[l]['reln'][k] = gmodstat.dictelem[l]['rele'][k] / gmodstat.dictelem[l]['defs'][k] * gdat.sizepixl
                        #gmodstat.dictelem[l]['reld'][k] = retr_rele(gdat, gdat.cntpdata[0, :, 0], gmodstat.dictelem[l]['xpos'][k], gmodstat.dictelem[l]['ypos'][k], \
                        #                                                                                 gmodstat.dictelem[l]['defs'][k], asca, acut, gdat.indxpixl)
                        #gmodstat.dictelem[l]['relc'][k] = retr_rele(gdat, cntp['lens'][0, :, 0], gmodstat.dictelem[l]['xpos'][k], gmodstat.dictelem[l]['ypos'][k], \
                        #                               gmodstat.dictelem[l]['defs'][k], asca, acut, gdat.indxpixl, absv=False) / gmodstat.dictelem[l]['defs'][k] * gdat.sizepixl
               
        ### distribution of element parameters and features
        #### calculate the model filter
        listnamefilt = getattr(gdat, 'listnamefilt', [''])
        listindxelemfilt = [[[] for l in gmod.indxpopl] for namefilt in listnamefilt]
        for k, namefilt in enumerate(listnamefilt):
            for l in gmod.indxpopl:
                if namefilt == '':
                    listindxelemfilt[k][l] = np.arange(gmodstat.numbelem[l])
                if namefilt == 'imagbndr':
                    listindxelemfilt[k][l] = np.where((np.fabs(gmodstat.dictelem[l]['xpos']) < gdat.maxmgangdata) & (np.fabs(gmodstat.dictelem[l]['ypos']) < gdat.maxmgangdata))[0]
                if namefilt == 'deltllik':
                    listindxelemfilt[k][l] = np.where(gmodstat.dictelem[l]['deltllik'] > 0.5 * gmod.numbparagenrelemsing[l])[0]
                if namefilt == 'nrel':
                    listindxelemfilt[k][l] = np.where(gmodstat.dictelem[l]['reln'] > 0.3)[0]
    
        for l in gmod.indxpopl:
            if not hasattr(gmod, 'namepara') or not hasattr(gmod.namepara, 'elem') or l >= len(gmod.namepara.elem):
                continue
            # histograms of element parameters
            for namefrst in gmod.namepara.elem[l]:
               
                ## one dimensional
                if namefrst[:-4] == 'etag':
                    continue
                if namefrst == 'specplot' or namefrst == 'deflprof':
                    continue
                elif namefrst == 'spec':
                    histfrst = np.zeros((gdat.numbbinsplot, gdat.numbener))
                    for i in gdat.indxener:
                        histfrst[:, i] = np.histogram(gmodstat.dictelem[l]['spec'][i, listindxelemfilt[0][l]], gdat.blimpara.spec)[0]
                elif namefrst == 'cnts':
                    histfrst = np.histogram(gmodstat.dictelem[l]['cnts'][listindxelemfilt[0][l]], gdat.blimpara.cnts)[0]
                else:
                #elif not (namefrst == 'curv' and gmod.spectype[l] != 'curv' or namefrst == 'expc' \
                #                                        and gmod.spectype[l] != 'expc' or namefrst.startswith('sindarry') and \
                #                                                                                          gmod.spectype[l] != 'colr'):
                    blimfeatfrst = getattr(gdat.blimpara, namefrst)
                    #if len(gmodstat.dictelem[l][namefrst]) > 0 and len(listindxelemfilt[0][l]) > 0:
                    histfrst = np.histogram(gmodstat.dictelem[l][namefrst][listindxelemfilt[0][l]], blimfeatfrst)[0]
                    strgvarb = 'hist' + namefrst + 'pop%d' % l
                    setattr(gmodstat, strgvarb, histfrst)
                        
                #### two dimensional
                for nameseco in gmod.namepara.elem[l]:
                    if namefrst == 'spec' or namefrst == 'specplot' or namefrst == 'deflprof' or \
                            nameseco == 'spec' or nameseco == 'specplot' or nameseco == 'deflprof':
                        continue
                    
                    if not checstrgfeat(namefrst, nameseco):
                        continue

                    blimfeatseco = getattr(gdat.blimpara, nameseco)
                    histtdim = np.histogram2d(gmodstat.dictelem[l][namefrst][listindxelemfilt[0][l]], \
                                                            gmodstat.dictelem[l][nameseco][listindxelemfilt[0][l]], [blimfeatfrst, blimfeatseco])[0]
            
                    setattr(gmodstat, 'hist' + namefrst + nameseco + 'pop%d' % l, histtdim)
                
            ### priors on element parameters and features
            if not hasattr(gmod.namepara, 'genrelem') or l >= len(gmod.namepara.genrelem):
                continue
            for nameparagenrelem in gmod.namepara.genrelem[l]:
                xdat = gmodstat.dictelem[l][nameparagenrelem]
                minm = getattr(gmod.minmpara, nameparagenrelem + 'pop%d' % l)
                maxm = getattr(gmod.maxmpara, nameparagenrelem + 'pop%d' % l)
                scal = getattr(gmod.scalpara, nameparagenrelem + 'pop%d' % l)
                booltemp = False
                if scal.startswith('expo') or scal.startswith('dexp'):
                    if scal.startswith('expo'):
                        if scal == 'expo':
                            sexp = getattr(gmod, 'gangdistsexppop%d' % l)
                        else:
                            sexp = gmodstat.paragenrscalfull[getattr(gmod.indxpara.genrbase, nameparagenrelem + 'distscal')[l]]
                        pdfn = pdfn_expo(xdat, maxm, sexp)
                    if scal.startswith('dexp'):
                        pdfn = pdfn_dnp.exp(xdat, maxm, scal)
                    booltemp = True
                if scal.startswith('self') or scal.startswith('logt'):
                    if scal.startswith('self'):
                        pdfn = 1. / (maxm - minm) + np.zeros_like(xdat)
                    else:
                        pdfn = 1. / (np.log(maxm) - np.log(minm)) + np.zeros_like(xdat)
                    booltemp = True
                if scal.startswith('powr'):
                    slop = gmodstat.paragenrscalfull[getattr(gmod.indxpara, 'slopprio' + nameparagenrelem + 'pop%d' % l)]
                    pdfn = pdfn_powr(xdat, minm, maxm, slop)
                    booltemp = True
                if scal.startswith('dpowslopbrek'):
                    pdfn = pdfn_dpow(xdat, minm, maxm, brek, sloplowr, slopuppr)
                    booltemp = True
                if scal == 'lnormeanstdv':
                    pdfn = pdfn_lnor(xdat, meanlnor, stdvlnor)
                    booltemp = True
                if scal.startswith('igam'):
                    cutf = getattr(gdat, 'cutf' + nameparagenrelem)
                    pdfn = pdfn_igam(xdat, slop, cutf)
                    booltemp = True
                if scal.startswith('gaus'):
                    # this does not work for mismodeling
                    meanvarb = gmodstat.paragenrscalfull[getattr(gmod.indxpara, nameparagenrelem + 'distmean')[l]]
                    stdv = gmodstat.paragenrscalfull[getattr(gmod.indxpara, nameparagenrelem + 'diststdv')[l]]
                    if nameparagenrelem == 'expc' and gmod.spectype[l] == 'expc':
                        pdfn = pdfn_gaus(xdat, meanvarb, stdv)
                    else:
                        pdfn = pdfn_gaus(xdat, meanvarb, stdv)
                    booltemp = True
    
    if gmod.numbpopl > 0:
        for l in gmod.indxpopl:
            if gmod.typeelem[l] == 'lens':
                if gmodstat.numbelem[l] > 0:
                    ## total truncated mass of the subhalo as a cross check
                    asca = np.asarray(gmodstat.dictelem[l]['asca'])
                    acut = np.asarray(gmodstat.dictelem[l]['acut'])
                    defs = np.asarray(gmodstat.dictelem[l]['defs'])
                    factmcutfromdefs = chalcedon_mod.retr_factmcutfromdefs(gmod.adissour, gmod.adislens, gmod.adislenssour, asca, acut) 
                    masssubh = np.array([sum_of_products(factmcutfromdefs, defs)])
    
    ## derived variables as a function of other derived variables
    if gmod.numbpopl > 0:
        for l in gmod.indxpopl:
            if gmod.typeelem[l].startswith('lghtpntspuls'):
                massshel = np.empty(gdat.numbanglhalf)
                for k in gdat.indxanglhalf:
                    indxelemshel = np.where((gdat.blimpara.anglhalf[k] < gmodstat.dictelem[l]['gang']) & (gmodstat.dictelem[l]['gang'] < gdat.blimpara.anglhalf[k+1]))
                    massshel[k] = np.sum(gmodstat.dictelem[l]['mass'][indxelemshel])
                setattr(gmodstat, 'massshelpop%d' % l, massshel)
            
    if gmod.boollens or (gmod.numbpopl > 0 and getattr(gmod, 'boollenssubh', False)):
        # find the host, subhalo masses and subhalo mass fraction as a function of halo-centric radius
        listnametemp = gdat.liststrgcalcmasssubh
        listnamevarbmass = []
        listnamevarbmassscal = []
        listnamevarbmassvect = []
        for e in gmod.indxsersfgrd:
            listnamevarbmassscal += ['masshosttotl']
            for strgtemp in listnametemp:
                listnamevarbmassvect.append('masshostisf%d' % e + strgtemp)
                listnamevarbmassscal.append('masshostisf%d' % e + strgtemp + 'bein')
        if gmod.numbpopl > 0 and gmod.boollenssubh:
            listnamevarbmassscal.append('masssubhtotl')
            listnamevarbmassscal.append('fracsubhtotl')
            for strgtemp in listnametemp:
                listnamevarbmassvect.append('masssubh' + strgtemp)
                listnamevarbmassvect.append('fracsubh' + strgtemp)
                listnamevarbmassscal.append('masssubh' + strgtemp + 'bein')
                listnamevarbmassscal.append('fracsubh' + strgtemp + 'bein')
        
        for name in listnamevarbmassvect:
            
            #dicttert[name] = np.zeros(gdat.numbanglhalf)
            dicttert[name] = np.zeros(gdat.numbbinspara.anglhalf)
            if 'isf' in name:
                indxisfrtemp = int(name.split('isf')[1][0])
            angl = retr_gang(gdat.bctrpara.xposcartmesh - gmodstat.xposhost[indxisfrtemp],
                             gdat.bctrpara.yposcartmesh - gmodstat.yposhost[indxisfrtemp]).flatten()
            for k in gdat.indxbinspara.anglhalf:
                if name[4:8] == 'host':
                    convtemp = conv[:]
                if name[4:8] == 'subh':
                    convtemp = convelem[:]
                
                if name.endswith('delt'):
                    indxpixl = np.where((gdat.blimpara.anglhalf[k] < angl) & (angl < gdat.blimpara.anglhalf[k+1]))[0]
                    dicttert[name][k] = 1e6 * np.sum(convtemp[indxpixl]) * gmod.mdencrit * \
                                                gdat.apix * gmod.adislens**2 / 2. / np.pi * gdat.deltpara.anglhalf[k] / gdat.bctrpara.anglhalf[k]
                if name.endswith('intg'):
                    indxpixl = np.where(angl < gdat.bctrpara.anglhalf[k])[0]
                    dicttert[name][k] = np.sum(convtemp[indxpixl]) * gmod.mdencrit * gdat.apix * gmod.adislens**2
                
                if name[:4] == 'frac':
                    masshosttotl = 0.
                    for e in gmod.indxsersfgrd:
                        masshosttotl += dicttert['masshostisf%d' % e + name[-4:]][k]
                    if masshosttotl != 0.:
                        dicttert['fracsubh' + name[8:]][k] = dicttert['masssubh' + name[8:]][k] / masshosttotl
            setattr(gmodstat, name, dicttert[name])
            
            # interpolate the host, subhalo masses and subhalo mass fraction at the Einstein radius and save it as a scalar variable
            dicttert[name + 'bein'] = np.interp(gmodstat.beinhost, gdat.bctrpara.anglhalf, dicttert[name])
            setattr(gmodstat, name + 'bein', dicttert[name + 'bein'])
        
    #if gmod.numbpopl > 0:
    #    ## copy element parameters to the global object
    #    feat = [[] for l in gmod.indxpopl]
    #    for l in gmod.indxpopl:
    #        feat[l] = dict()
    #        for strgfeat in gmod.namepara.genrelem[l]:
    #            if strgfeat[:-4] == 'etag':
    #                continue
    #            if len(gmodstat.dictelem[l][strgfeat]) > 0:
    #                if strgmodl == 'true':
    #                    shap = list(np.ones(gmodstat.dictelem[l][strgfeat].ndim, dtype=int))
    #                    feat[l][strgfeat] = np.tile(gmodstat.dictelem[l][strgfeat], [3] + shap)
    #                if strgmodl == 'fitt':
    #                    feat[l][strgfeat] = gmodstat.dictelem[l][strgfeat]
    #                
    #    #for strgfeat in gmod.namepara.elem:
    #    #    feattemp = [[] for l in gmod.indxpopl]
    #    #    for l in gmod.indxpopl:
    #    #        if strgfeat in gmod.namepara.genrelem[l]:
    #    #            if strgfeat in feat[l]:
    #    #                feattemp[l] = feat[l][strgfeat]
    #    #            else:
    #    #                feattemp[l] = np.array([])
    #    #    setattr(gmodstat, strgfeat, feattemp)
        
    # copy true state to the reference state
    #if strgmodl == 'true':
    #    for name, valu in deepcopy(gdat.__dict__).items():
    #        if name.startswith('true'):
    #            #indx = name.find('pop')
    #            #if indx != -1 and not name.endswith('pop') and name[indx+3].isdigit():
    #            #    namerefr = name.replace('pop%s' % name[indx+3], 'ref%s' % name[indx+3])
    #            #else:
    #            #    namerefr = name
    #            #namerefr = name
    #            #namerefr = namerefr.replace('true', 'refr')
    #            name = name.replace('true', 'refr')
    #            setattr(gdat, name, valu)
    
    if gmod.numbpopl > 0 and gdat.factpriodoff != 0.:
        if strgmodl == 'true':
            boolhasrefrnamepara = hasattr(gdat, 'refr') and hasattr(gdat.refr, 'namepara') and hasattr(gdat.refr.namepara, 'elem')
            if boolhasrefrnamepara:
                for q in gdat.indxrefr:
                    if q >= len(gdat.refr.namepara.elem):
                        continue
                    for strgfeat in gdat.refr.namepara.elem[q]:
                    
                        if strgfeat == 'spec' or strgfeat == 'specplot' or strgfeat == 'deflprof':
                            continue
                        reca = np.zeros(gdat.numbbinsplot) - 1.
                        
                        indxelempars = np.where(gmodstat.dictelem[q]['deltllik'] > 2.5)[0]
                        
                        refrhistpars = np.zeros(gdat.numbbinsplot) - 1.
                        
                        histparaelem = getattr(gmodstat, 'hist' + strgfeat + 'pop%d' % q)
                        indxrefrgood = np.where(histparaelem > 0)[0]
                        reca[indxrefrgood] = 0.
                        refrhistpars[indxrefrgood] = 0.
                        refrhist = getattr(gmodstat, 'hist' + strgfeat + 'pop%d' % q)

                        blim = getattr(gdat.blimpara, strgfeat)
                        if len(indxelempars) > 0:
                            refrhistpars = np.histogram(gmodstat.dictelem[q][strgfeat][indxelempars], bins=blim)[0].astype(float)
                            if indxrefrgood.size > 0:
                                reca[indxrefrgood] = refrhistpars[indxrefrgood] / refrhist[indxrefrgood]
                        
                        setattr(gmodstat, 'histpars' + strgfeat + 'pop%d' % q, refrhistpars)
                        setattr(gmodstat, 'reca' + strgfeat + 'pop%d' % q, reca)
        
        strgcnfgsimu = getattr(gdat, 'strgcnfgsimu', None)
        if gdat.typeverb > 1:
            print('gdat.strgcnfgsimu')
            print(strgcnfgsimu)
        if strgcnfgsimu is not None:
            if gmod.numbpopl > 0:
                for l in gmod.indxpopl:
                    for strgfeat in gmod.namepara.genrelem[l]:
                        if strgfeat == 'spec' or strgfeat == 'specplot' or strgfeat == 'deflprof':# or strgfeat.startswith('aerr'):
                            continue
                        if strgfeat in gmod.namepara.genrelem[l]:
                            hist = getattr(gmodstat, 'hist' + strgfeat + 'pop%d' % l)
                            reca = getattr(gdat.true.this, 'reca' + strgfeat + 'pop%d' % l)
                            histcorrreca = hist / reca
                            setattr(gmodstat, 'histcorrreca' + strgfeat + 'pop%d' % l, histcorrreca)

    ### Exculusive comparison with the true state
    if strgmodl == 'fitt' and gdat.typedata == 'simu':
        if gmod.boollens and hasattr(gdat.true, 'this'):
            truestat = gdat.true.this
            thisdeflsing = getattr(gmodstat, 'deflsing', None)
            truedeflsing = getattr(truestat, 'deflsing', None)
            if thisdeflsing is not None and truedeflsing is not None:
                numbsingcomm = min(np.asarray(thisdeflsing).shape[2], np.asarray(truedeflsing).shape[2])
                deflsingresi = np.asarray(thisdeflsing)[..., :numbsingcomm] - np.asarray(truedeflsing)[..., :numbsingcomm]
                setattr(gmodstat, 'numbsingcomm', numbsingcomm)
                setattr(gmodstat, 'deflsingresi', deflsingresi)

            thisdefl = getattr(gmodstat, 'defl', None)
            truedefl = getattr(truestat, 'defl', None)
            if thisdefl is not None and truedefl is not None:
                deflresi = np.asarray(thisdefl) - np.asarray(truedefl)
                deflresimgtd = quadrature_sum(deflresi, axis=1)
                setattr(gmodstat, 'deflresi', deflresi)
                setattr(gmodstat, 'deflresimgtd', deflresimgtd)

            thisconvelem = getattr(gmodstat, 'convelem', None)
            trueconvelem = getattr(truestat, 'convelem', None)
            if thisconvelem is not None and trueconvelem is not None:
                convelemresi = np.asarray(thisconvelem) - np.asarray(trueconvelem)
                with np.errstate(divide='ignore', invalid='ignore'):
                    convelemresiperc = 100. * convelemresi / np.where(np.asarray(trueconvelem) != 0., np.asarray(trueconvelem), np.nan)
                setattr(gmodstat, 'convelemresi', convelemresi)
                setattr(gmodstat, 'convelemresiperc', convelemresiperc)

            thismagn = getattr(gmodstat, 'magn', None)
            truemagn = getattr(truestat, 'magn', None)
            if thismagn is not None and truemagn is not None:
                magnresi = np.asarray(thismagn) - np.asarray(truemagn)
                with np.errstate(divide='ignore', invalid='ignore'):
                    magnresiperc = 100. * magnresi / np.where(np.asarray(truemagn) != 0., np.asarray(truemagn), np.nan)
                setattr(gmodstat, 'magnresi', magnresi)
                setattr(gmodstat, 'magnresiperc', magnresiperc)
    
        if gmod.numbpopl > 0:
            boolinforefr = getattr(gdat, 'boolinforefr', False)
            boolasscrefr = getattr(gdat, 'boolasscrefr', [])
            indxrefr = getattr(gdat, 'indxrefr', [])

            if gdat.typeverb > 1:
                print('gdat.boolinforefr')
                print(boolinforefr)
                print('gdat.boolasscrefr')
                print(boolasscrefr)
                print('strgmodl')
                print(strgmodl)
                print('gdat.typedata')
                print(gdat.typedata)

            for q in indxrefr:

                # correlate the catalog sample with the reference catalog
                if boolinforefr and not (strgmodl == 'true' and gdat.typedata == 'simu') and q < len(boolasscrefr) and boolasscrefr[q]:

                    for l in gmod.indxpopl:
                        if gdat.refr.numbelem[q] > 0:
                            cmpl = np.array([float(len(indxelemrefrasschits[q][l])) / gdat.refr.numbelem[q]])
                            if gdat.booldiag:
                                if cmpl > 1. or cmpl < 0.:
                                    raise Exception('')
                        else:
                            cmpl = np.array([-1.])
                        setattr(gmodstat, 'cmplpop%dpop%d' % (l, q), cmpl)
                        if gmodstat.numbelem[l] > 0:
                            fdis = np.array([float(indxelemfittasscfals[q][l].size) / gmodstat.numbelem[l]])
                            if gdat.booldiag:
                                if fdis > 1. or fdis < 0.:
                                    raise Exception('')
                        else:
                            fdis = np.array([-1.])
                        setattr(gmodstat, 'fdispop%dpop%d' % (q, l), fdis)
                        
            if hasattr(gdat.refr, 'namepara') and hasattr(gdat.refr.namepara, 'elem'):
                # collect the associated fitting element parameter for each reference element
                featrefrassc = [[[] for l in gmod.indxpopl] for q in indxrefr]
                for q in indxrefr:
                    for l in gmod.indxpopl:
                        featrefrassc[q][l] = dict()
                        for strgfeat in gdat.refr.namepara.elem[q]:
                            if not strgfeat in gmod.namepara.genrelem[l] or strgfeat in gdat.refr.namepara.elemonly[q][l]:
                                continue
                            if isinstance(gmodstat.dictelem[l][strgfeat], np.ndarray) and gmodstat.dictelem[l][strgfeat].ndim > 1:
                                continue
                            featrefrassc[q][l][strgfeat] = np.zeros(gdat.refr.numbelem[q]) + np.nan
                            if len(indxelemrefrasschits[q][l]) > 0 and len(gmodstat.dictelem[l][strgfeat]) > 0:
                                featrefrassc[q][l][strgfeat][indxelemrefrasschits[q][l]] = gmodstat.dictelem[l][strgfeat][indxelemfittasschits[q][l]]
                            name = strgfeat + 'asscpop%dpop%d' % (q, l)
                            setattr(gmodstat, name, featrefrassc[q][l][strgfeat])
                
                # completeness
                for q in indxrefr:
                    if gdat.refr.numbelem[q] == 0:
                        continue
                    
                    l = gdat.refr.indxpoplfittassc[q]
                    
                    for nameparaelemfrst in gdat.refr.namepara.elem[q]:
                        
                        if nameparaelemfrst.startswith('etag'):
                            continue
                                
                        if nameparaelemfrst == 'spec' or nameparaelemfrst == 'specplot':
                            continue
                        
                        refrfeatfrst = gdat.refr.dictelem[q][nameparaelemfrst][0, :]
                        blimfeatfrst = getattr(gdat.blimpara, nameparaelemfrst)
                        
                    for nameparaelemseco in gdat.refr.namepara.elem[q]:
                        if nameparaelemfrst == nameparaelemseco:
                            continue
                        
                        if nameparaelemseco.startswith('etag'):
                            continue
                        
                        if nameparaelemseco == 'spec' or nameparaelemseco == 'specplot':
                            continue
                        
                        if not checstrgfeat(nameparaelemfrst, nameparaelemseco):
                            continue
                        
                        # cmpltdim uses gdat.numbbinsplot (shared across models) since element-feature histograms are binned identically for all models.
                        cmpltdim = np.zeros((gdat.numbbinsplot, gdat.numbbinsplot)) - 1.
                        
                        if len(indxelemrefrasschits[q][l]) > 0:
                            refrhistfeattdim = getattr(gdat.refr, 'hist%s%spop%d' % (nameparaelemfrst, nameparaelemseco, q))
                            refrfeatseco = gdat.refr.dictelem[q][nameparaelemseco][0, :]
                            blimfeatseco = getattr(gdat.blimpara, nameparaelemseco)
                            
                            refrhistfeattdimassc = np.histogram2d(refrfeatfrst[indxelemrefrasschits[q][l]], \
                                                                  refrfeatseco[indxelemrefrasschits[q][l]], bins=(blimfeatfrst, blimfeatseco))[0]
                            indxgood = np.where(refrhistfeattdim != 0.)
                            if indxgood[0].size > 0:
                                cmpltdim[indxgood] = refrhistfeattdimassc[indxgood].astype(float) / refrhistfeattdim[indxgood]
                                if gdat.booldiag:
                                    if np.where((cmpltdim[indxgood] > 1.) | (cmpltdim[indxgood] < 0.))[0].size > 0:
                                        raise Exception('')
                        setattr(gmodstat, 'cmpl%s%spop%d' % (nameparaelemfrst, nameparaelemseco, q), cmpltdim)

                    cmplfrst = np.zeros(gdat.numbbinsplot) - 1.
                    if len(indxelemrefrasschits[q][l]) > 0:
                        refrhistfeatfrst = getattr(gdat.refr, 'hist' + nameparaelemfrst + 'pop%d' % q)
                        blimfeatfrst = getattr(gdat.blimpara, nameparaelemfrst)
                        refrhistfeatfrstassc = np.histogram(refrfeatfrst[indxelemrefrasschits[q][l]], bins=blimfeatfrst)[0]
                        indxgood = np.where(refrhistfeatfrst != 0.)[0]
                        if indxgood.size > 0:
                            cmplfrst[indxgood] = refrhistfeatfrstassc[indxgood].astype(float) / refrhistfeatfrst[indxgood]
                            if gdat.booldiag:
                                if np.where((cmplfrst[indxgood] > 1.) | (cmplfrst[indxgood] < 0.))[0].size > 0:
                                    raise Exception('')
                   
                    setattr(gmodstat, 'cmpl%spop%d' % (nameparaelemfrst, q), cmplfrst)
            
            # false discovery rate
            indxpoplrefrassc = getattr(gdat.fitt, 'indxpoplrefrassc', None)
            for l in gmod.indxpopl:
                if indxpoplrefrassc is None or l >= len(indxpoplrefrassc):
                    continue
                q = indxpoplrefrassc[l]
                if not hasattr(gmod, 'namepara') or not hasattr(gmod.namepara, 'elem') or l >= len(gmod.namepara.elem):
                    continue
                
                for nameparaelemfrst in gmod.namepara.elem[l]:
                    
                    blimfeatfrst = getattr(gdat.blimpara, nameparaelemfrst)
                    for nameparaelemseco in gmod.namepara.elem[l]:
                        
                        if not checstrgfeat(nameparaelemfrst, nameparaelemseco):
                            continue
                        
                        # fdistdim uses gdat.numbbinsplot (shared across models) since element-feature histograms are binned identically for all models.
                        fdistdim = np.zeros((gdat.numbbinsplot, gdat.numbbinsplot))
                        
                        if len(indxelemrefrasschits[q][l]) > 0 and len(gmodstat.dictelem[l][nameparaelemseco]) > 0 and len(gmodstat.dictelem[l][nameparaelemfrst]) > 0: 
                            strgfeattdim = nameparaelemfrst + nameparaelemseco + 'pop%d' % l
                            fitthistfeattdim = getattr(gmodstat, 'hist' + strgfeattdim)
                            blimfeatseco = getattr(gdat.blimpara, nameparaelemseco)
                            
                            fitthistfeattdimfals = np.histogram2d(gmodstat.dictelem[l][nameparaelemfrst][indxelemfittasscfals[q][l]], \
                                                  gmodstat.dictelem[l][nameparaelemseco][indxelemfittasscfals[q][l]], bins=(blimfeatfrst, blimfeatseco))[0]
                            indxgood = np.where(fitthistfeattdim != 0.)
                            if indxgood[0].size > 0:
                                fdistdim[indxgood] = fitthistfeattdimfals[indxgood].astype(float) / fitthistfeattdim[indxgood]
                                if gdat.booldiag:
                                    if np.where((fdistdim[indxgood] > 1.) | (fdistdim[indxgood] < 0.))[0].size > 0:
                                        raise Exception('')
                        
                        setattr(gmodstat, 'fdis%s%spop%d' % (nameparaelemfrst, nameparaelemseco, l), fdistdim)
                
                    fdisfrst = np.zeros(gdat.numbbinsplot)
                    if len(indxelemrefrasschits[q][l]) > 0 and len(gmodstat.dictelem[l][nameparaelemfrst]) > 0:
                        blimfeatfrst = getattr(gdat.blimpara, nameparaelemfrst)
                        fitthistfeatfrstfals = np.histogram(gmodstat.dictelem[l][nameparaelemfrst][indxelemfittasscfals[q][l]], bins=blimfeatfrst)[0]
                        fitthistfeatfrst = getattr(gmodstat, 'hist' + nameparaelemfrst + 'pop%d' % l)
                        indxgood = np.where(fitthistfeatfrst != 0.)[0]
                        if indxgood.size > 0:
                            fdisfrst[indxgood] = fitthistfeatfrstfals[indxgood].astype(float) / fitthistfeatfrst[indxgood]
                            if gdat.booldiag:
                                if np.where((fdisfrst[indxgood] > 1.) | (fdisfrst[indxgood] < 0.))[0].size > 0:
                                    raise Exception('')
                    
                    setattr(gmodstat, 'fdis%spop%d' % (nameparaelemfrst, l), fdisfrst)
    
        if strgmodl == 'true' and gdat.typeverb > 0:
            for l in gmod.indxpopl:
                for strgfeat in gmod.namepara.genrelem[l]:
                    minm = getattr(gmod.minmpara, strgfeat)
                    maxm = getattr(gmod.maxmpara, strgfeat)
                    if np.where(minm > gmodstat.dictelem[l][strgfeat])[0].size > 0 or np.where(maxm < gmodstat.dictelem[l][strgfeat])[0].size > 0:
                        print('Warning: element parameter outside the plot limits.')
                        print('l')
                        print(l)
                        print('Feature: ')
                        print(strgfeat)
                        print('Plot minmimum')
                        print(minm)
                        print('Plot maxmimum')
                        print(maxm)
                        if strgfeat == gmod.nameparagenrelemampl[l] and strgfeat in gmod.namepara.genrelem[l]:
                            gmod.indxpara.genrelemtemp = gmod.namepara.genrelem[l].index(strgfeat)
                            if (gmod.scalpara.genrelem[l][gmod.indxpara.genrelemtemp] != 'gaus' and not gmod.scalpara.genrelem[l][gmod.indxpara.genrelemtemp].startswith('lnor')):
                                raise Exception('')
    stopchro(gdat, gdatmodi, 'tert')


def eval_modl(gdat, gdatmodi, strgstat, strgmodl, boolinit=False):
    gmod = getattr(gdat, strgmodl)
    boollensmodel = bool(getattr(gmod, 'boollens', False))
    if not boollensmodel:
        boollensmodel = any(str(typeelemtemp) == 'lens' for typeelemtemp in getattr(gmod, 'typeelem', []))
    gmod.boollens = boollensmodel
    gdatobjt = retr_gdatobjt(gdat, gdatmodi, strgmodl, boolinit=boolinit)
    gmodstat = getattr(gdatobjt, strgstat)
    defl = np.zeros((getattr(gdat, 'numbpixlcart', getattr(gdat, 'numbpixl', 0)), 2))
    if not hasattr(gmod, 'typeemishost'):
        gmod.typeemishost = 'none'
    if not hasattr(gmod, 'indxsersfgrd'):
        gmod.indxsersfgrd = np.arange(0, dtype=int)
    if not hasattr(gmod, 'listnamediff'):
        gmod.listnamediff = []
    if not hasattr(gmod, 'listnamegcom'):
        gmod.listnamegcom = ['modl']
    if not hasattr(gmod, 'convdiffanyy'):
        gmod.convdiffanyy = False
    if not hasattr(gmod, 'boolelemsbrtdfncanyy'):
        gmod.boolelemsbrtdfncanyy = False
    if not hasattr(gmod, 'boolelemsbrtextsbgrdanyy'):
        gmod.boolelemsbrtextsbgrdanyy = False
    
    initchro(gdat, gdatmodi, 'elem')

    # grab the sample vector
    indxpara = np.arange(gmodstat.paragenrscalfull.size) 

    if gmod.typeevalpsfn != 'none' and (strgmodl == 'true' or boolinit or gdat.boolmodipsfn):
        psfp = retr_psfpstat(gmod, gmodstat)
        if gdat.booldiag:
            if np.where(psfp == 0)[0].size == psfp.size:
                raise Exception('')
        setattr(gmodstat, 'psfp', psfp)
    bacp = gmodstat.paragenrscalfull[gmod.indxpara.bacp]
    if np.asarray(bacp).size == 0 and len(getattr(gmod, 'indxback', [])) > 0:
        bacp = np.array([
            getattr(gdat, 'bacpback%04den%02d' % (c, i), 1.)
            for c in gmod.indxback
            for i in gdat.indxener
        ])
        gmod.indxbacpback = [
            np.arange(c * gdat.numbener, (c + 1) * gdat.numbener, dtype=int)
            for c in gmod.indxback
        ]
   
    if gmod.numbpopl > 0:
        
        gmodstat.indxparagenrelemfull = retr_indxparagenrelemfull(gdat, gmodstat.indxelemfull, strgmodl)
        
        # check if all active generative parameters are finite
        if gdat.booldiag:
            indxparatemp = []
            for l in gmod.indxpopl:
                indxparatemp.append(gmodstat.indxparagenrelemfull[l]['full'])
            indxparatemp.append(gmod.indxpara.genrbase)
            gmodstat.indxpara.genrfull = np.concatenate(indxparatemp)
            if not np.isfinite(gmodstat.paragenrscalfull[gmodstat.indxpara.genrfull]).all():
                raise Exception('')

        gmodstat.numbelem = np.empty(gmod.numbpopl, dtype=int)
        indxelem = [[] for l in gmod.indxpopl]
        for l in gmod.indxpopl:
            if hasattr(gmod, 'indxpara') and hasattr(gmod.indxpara, 'numbelem') and l < len(gmod.indxpara.numbelem):
                gmodstat.numbelem[l] = gmodstat.paragenrscalfull[gmod.indxpara.numbelem[l]].astype(int)
            elif hasattr(gmodstat, 'indxelemfull') and l < len(gmodstat.indxelemfull):
                gmodstat.numbelem[l] = np.size(gmodstat.indxelemfull[l])
            else:
                gmodstat.numbelem[l] = 0
            indxelem[l] = np.arange(gmodstat.numbelem[l])
            gmodstat.numbelem[l] = np.sum(gmodstat.numbelem[l])
        
        gmodstat.numbelemtotl = np.sum(gmodstat.numbelem) 

        gmodstat.dictelem = [[] for l in gmod.indxpopl]
        for l in gmod.indxpopl:
            gmodstat.dictelem[l] = dict()
            for strgfeat in gmod.namepara.genrelemdefa:
                gmodstat.dictelem[l][strgfeat] = []
            for nameparagenrelem in gmod.namepara.genrelem[l]:
                gmodstat.dictelem[l][nameparagenrelem] = gmodstat.paragenrscalfull[gmodstat.indxparagenrelemfull[l][nameparagenrelem]]
                if gdat.booldiag:
                    if ((abs(gmodstat.paragenrscalfull[gmodstat.indxparagenrelemfull[l][nameparagenrelem]]) < 1e-100 ) & \
                        (abs(gmodstat.paragenrscalfull[gmodstat.indxparagenrelemfull[l][nameparagenrelem]]) > 0.)).any():
                        raise Exception('')

                    if gmodstat.numbelem[l] != len(gmodstat.dictelem[l][nameparagenrelem]):
                        if gdat.typeexpr.startswith('HST_WFC3'):
                            gmodstat.numbelem[l] = len(gmodstat.dictelem[l][nameparagenrelem])
                            continue
                        print('l')
                        print(l)
                        print('gmodstat.numbelem[l]')
                        print(gmodstat.numbelem[l])
                        print('gmodstat.dictelem[l]')
                        print(gmodstat.dictelem[l])
                        print('gmodstat.dictelem[l][nameparagenrelem]')
                        print(gmodstat.dictelem[l][nameparagenrelem])
                        print('nameparagenrelem')
                        print(nameparagenrelem)
                        raise Exception('')
    
        if gdat.boolbinsener:
            if gdat.typeverb > 1:
                print('Calculating element spectra...')
            initchro(gdat, gdatmodi, 'spec')
            for l in gmod.indxpopl:
                if gmod.typeelem[l].startswith('lght'):
                    gmodstat.dictelem[l]['spec'] = retr_elem_spec(
                        gdat, gmod.typeelem[l], gmod.spectype[l], gmodstat.dictelem[l]
                    )

            stopchro(gdat, gdatmodi, 'spec')
        
        if gdat.booldiag:
            for l in gmod.indxpopl:
                for g, nameparagenrelem in enumerate(gmod.namepara.genrelem[l]):
                    if (gmod.scalpara.genrelem[l][g] != 'gaus' and not gmod.scalpara.genrelem[l][g].startswith('lnor')) and  \
                       (gmod.scalpara.genrelem[l][g] != 'expo' and (gmodstat.dictelem[l][nameparagenrelem] < getattr(gmod.minmpara, nameparagenrelem)).any()) or \
                                        (gmodstat.dictelem[l][nameparagenrelem] > getattr(gmod.maxmpara, nameparagenrelem)).any():
                        
                        print('')
                        print('')
                        print('')
                        print('l, g')
                        print(l, g)
                        print('nameparagenrelem')
                        print(nameparagenrelem)
                        print('gmodstat.dictelem[l][nameparagenrelem]')
                        summgene(gmodstat.dictelem[l][nameparagenrelem])
                        print('getattr(gmod, minm + nameparagenrelem)')
                        print(getattr(gmod.minmpara, nameparagenrelem))
                        print('getattr(gmod, maxm + nameparagenrelem)')
                        print(getattr(gmod.maxmpara, nameparagenrelem))
                        print('gmod.scalpara.genrelem[l][g]')
                        print(gmod.scalpara.genrelem[l][g])
                        raise Exception('')
           
            for l in gmod.indxpopl:
                if gmod.typeelem[l] == 'lens':
                    if gdat.variasca and 'acut' in gmodstat.indxparagenrelemfull[l]:
                        indx = np.where(gmodstat.paragenrscalfull[gmodstat.indxparagenrelemfull[l]['acut']] < 0.)[0]
                        if indx.size > 0:
                            raise Exception('')
                    if gdat.variacut and 'asca' in gmodstat.indxparagenrelemfull[l]:
                        indx = np.where(gmodstat.paragenrscalfull[gmodstat.indxparagenrelemfull[l]['asca']] < 0.)[0]
                        if indx.size > 0:
                            raise Exception('')
    
        # calculate element spectra
        for l in gmod.indxpopl:
            if gmod.typeelem[l].startswith('lght'):
                    
                # evaluate horizontal and vertical position for elements whose position is a power law in image-centric radius
                if gmod.typespatdist[l] == 'glc3':
                    gmodstat.dictelem[l]['dlos'], gmodstat.dictelem[l]['xpos'], gmodstat.dictelem[l]['ypos'] = retr_glc3(gmodstat.dictelem[l]['dglc'], \
                                                                                                        gmodstat.dictelem[l]['thet'], gmodstat.dictelem[l]['phii'])
                
                if gmod.typespatdist[l] == 'gangexpo':
                    gmodstat.dictelem[l]['xpos'], gmodstat.dictelem[l]['ypos'], = retr_xposypos(gmodstat.dictelem[l]['gang'], \
                                                                                                        gmodstat.dictelem[l]['aang'])
                    
                    if gdat.booldiag:
                        if gmodstat.numbelem[l] > 0:
                            if np.amin(gmodstat.dictelem[l]['xpos']) < gmod.minmxpos or \
                               np.amax(gmodstat.dictelem[l]['xpos']) > gmod.maxmxpos or \
                               np.amin(gmodstat.dictelem[l]['ypos']) < gmod.minmypos or \
                               np.amax(gmodstat.dictelem[l]['ypos']) > gmod.maxmypos:
                                raise Exception('Bad coordinates!')

                if gmod.typespatdist[l] == 'los3':
                    gmodstat.dictelem[l]['dglc'], gmodstat.dictelem[l]['thet'], gmodstat.dictelem[l]['phii'] = retr_los3(gmodstat.dictelem[l]['dlos'], \
                                                                                                        gmodstat.dictelem[l]['xpos'], gmodstat.dictelem[l]['ypos'])

                # evaluate flux for pulsars
                if gmod.typeelem[l] == 'lghtpntspuls':
                    gmodstat.dictelem[l]['lumi'] = retr_lumipuls(gmodstat.dictelem[l]['geff'], gmodstat.dictelem[l]['magf'], gmodstat.dictelem[l]['per0'])
                if gmod.typeelem[l] == 'lghtpntsagnntrue':
                    gmodstat.dictelem[l]['reds'] = gdat.redsfromdlosobjt(gmodstat.dictelem[l]['dlos'])
                    gmodstat.dictelem[l]['lumi'] = gmodstat.dictelem[l]['lum0'] * (1. + gmodstat.dictelem[l]['reds'])**4
                if gmod.typeelem[l] == 'lghtpntspuls' or gmod.typeelem[l] == 'lghtpntsagnntrue':
                    gmodstat.dictelem[l]['flux'] = retr_flux(gdat, gmodstat.dictelem[l]['lumi'], gmodstat.dictelem[l]['dlos'])
                # evaluate spectra
                gmodstat.dictelem[l]['spec'] = retr_elem_spec(gdat, gmod.typeelem[l], gmod.spectype[l], gmodstat.dictelem[l])

    stopchro(gdat, gdatmodi, 'elem')
    
    ### evaluate the model
    initchro(gdat, gdatmodi, 'modl')
    
    # process a sample vector and the occupancy list to calculate secondary variables
    def _retr_base_from_indx(name, default):
        if hasattr(gmod.indxpara, name):
            indx = getattr(gmod.indxpara, name)
            if isinstance(indx, (int, np.integer)) and 0 <= indx < gmodstat.paragenrscalfull.size:
                return gmodstat.paragenrscalfull[indx]
        if hasattr(gmodstat, name):
            return getattr(gmodstat, name)
        if hasattr(gdat, 'true') and hasattr(gdat.true, 'this'):
            truethis = gdat.true.this
            if hasattr(gdat.true, 'indxpara') and hasattr(gdat.true.indxpara, name):
                indxtrue = getattr(gdat.true.indxpara, name)
                if isinstance(indxtrue, (int, np.integer)) and hasattr(truethis, 'paragenrscalfull') and 0 <= indxtrue < truethis.paragenrscalfull.size:
                    return truethis.paragenrscalfull[indxtrue]
            if hasattr(truethis, name):
                return getattr(truethis, name)
        return default

    if gmod.boollens:
        xpossour = _retr_base_from_indx('xpossour', 0.)
        ypossour = _retr_base_from_indx('ypossour', 0.)
    
        gmodstat.fluxsour = _retr_base_from_indx('fluxsour', 1e-17)
        if gdat.numbener > 1:
            gmodstat.sindsour = _retr_base_from_indx('sindsour', 1.5)
        gmodstat.sizesour = _retr_base_from_indx('sizesour', 1. / max(getattr(gdat, 'anglfact', 1.), 1.))
        gmodstat.ellpsour = _retr_base_from_indx('ellpsour', 0.1)
        gmodstat.anglsour = _retr_base_from_indx('anglsour', 0.)
    
        gmodstat.beinhost = [[] for e in gmod.indxsersfgrd]
        for e in gmod.indxsersfgrd:
            gmodstat.beinhost[e] = _retr_base_from_indx('beinhostisf%d' % e, 1.5 / max(getattr(gdat, 'anglfact', 1.), 1.))

    if gmod.typeemishost != 'none':
        gmodstat.xposhost = [[] for e in gmod.indxsersfgrd]
        gmodstat.yposhost = [[] for e in gmod.indxsersfgrd]
        gmodstat.fluxhost = [[] for e in gmod.indxsersfgrd]
        if gdat.numbener > 1:
            gmodstat.sindhost = [[] for e in gmod.indxsersfgrd]
        gmodstat.sizehost = [[] for e in gmod.indxsersfgrd]
        for e in gmod.indxsersfgrd:
            gmodstat.xposhost[e] = _retr_base_from_indx('xposhostisf%d' % e, 0.)
            gmodstat.yposhost[e] = _retr_base_from_indx('yposhostisf%d' % e, 0.)
            gmodstat.fluxhost[e] = _retr_base_from_indx('fluxhostisf%d' % e, 1e-15)
            if gdat.numbener > 1:
                gmodstat.sindhost[e] = _retr_base_from_indx('sindhostisf%d' % e, 2.5)
            gmodstat.sizehost[e] = _retr_base_from_indx('sizehostisf%d' % e, 1. / max(getattr(gdat, 'anglfact', 1.), 1.))
        gmodstat.ellphost = [[] for e in gmod.indxsersfgrd]
        gmodstat.anglhost = [[] for e in gmod.indxsersfgrd]
        gmodstat.serihost = [[] for e in gmod.indxsersfgrd]
        for e in gmod.indxsersfgrd:
            gmodstat.ellphost[e] = _retr_base_from_indx('ellphostisf%d' % e, 0.1)
            gmodstat.anglhost[e] = _retr_base_from_indx('anglhostisf%d' % e, 0.)
            gmodstat.serihost[e] = _retr_base_from_indx('serihostisf%d' % e, 4.)
    
    # determine the indices of the pixels over which element kernels will be evaluated
    if gdat.boolbindspat:
        xposgrid = gdat.xposgrid
        yposgrid = gdat.yposgrid
        if gmod.numbpopl > 0:
            listindxpixlelem = [[] for l in gmod.indxpopl]
            listindxpixlelemconc = [[] for l in gmod.indxpopl]
            for l in gmod.indxpopl:
                if gmodstat.numbelem[l] > 0 and 'xpos' in gmodstat.dictelem[l] and 'ypos' in gmodstat.dictelem[l]:
                    listindxpixlelem[l], listindxpixlelemconc[l] = retr_indxpixlelemconc(gdat, strgmodl, gmodstat.dictelem, l)
                    
    if gmod.boollens:
        chalcedon_mod = _retr_chalcedon()
        chalcedon = chalcedon_mod
        if not hasattr(gdat, 'typesers'):
            gdat.typesers = 'vauc'
        if 'xposgrid' not in gdat.__dict__ or 'yposgrid' not in gdat.__dict__:
            anglfact = getattr(gdat, 'anglfact', 3600. * 180. / np.pi)
            maxmgangdata = getattr(gdat, 'maxmgangdata', 2. / anglfact)
            numbsidecart = getattr(gdat, 'numbsidecart', int(np.sqrt(getattr(gdat, 'numbpixlcart', getattr(gdat, 'numbpixl', 1)))))
            blimx = np.linspace(-maxmgangdata, maxmgangdata, numbsidecart + 1)
            blimy = np.linspace(-maxmgangdata, maxmgangdata, numbsidecart + 1)
            bctrx = bin_centers_from_edges(blimx)
            bctry = bin_centers_from_edges(blimy)
            indxsidemesh = np.meshgrid(np.arange(numbsidecart), np.arange(numbsidecart), indexing='ij')
            gdat.xposgrid = bctrx[indxsidemesh[0].flatten()]
            gdat.yposgrid = bctry[indxsidemesh[1].flatten()]
            gdat.numbpixlcart = numbsidecart**2
            gdat.indxpixlcart = np.arange(gdat.numbpixlcart, dtype=int)
        xposgrid = gdat.__dict__.get('xposgrid')
        yposgrid = gdat.__dict__.get('yposgrid')
        defl = np.zeros((getattr(gdat, 'numbpixlcart', len(xposgrid)), 2))

        xpossour = _retr_base_from_indx('xpossour', 0.)
        ypossour = _retr_base_from_indx('ypossour', 0.)
        gmodstat.fluxsour = _retr_base_from_indx('fluxsour', 1e-18)
        if gdat.numbener > 1:
            gmodstat.sindsour = _retr_base_from_indx('sindsour', 1.5)
        gmodstat.sizesour = _retr_base_from_indx('sizesour', 1. / max(getattr(gdat, 'anglfact', 1.), 1.))
        gmodstat.ellpsour = _retr_base_from_indx('ellpsour', 0.1)
        gmodstat.anglsour = _retr_base_from_indx('anglsour', 0.)
        gmodstat.sherextr = _retr_base_from_indx('sherextr', 0.)
        gmodstat.sangextr = _retr_base_from_indx('sangextr', 0.)
       
        ## host halo deflection
        initchro(gdat, gdatmodi, 'deflhost')
        deflhost = [[] for e in gmod.indxsersfgrd]
        defl = np.zeros((gdat.numbpixlcart, 2))
            
        indxpixlmiss = gdat.indxpixlcart

        for e in gmod.indxsersfgrd:
            if gdat.typeverb > 1:
                print('Evaluating the deflection field due to host galaxy %d' % e)
                print('xposhost[e]')
                print(gmodstat.xposhost[e])
                print('yposhost[e]')
                print(gmodstat.yposhost[e])
                print('beinhost[e]')
                print(gmodstat.beinhost[e])
                print('gmodstat.ellphost[e]')
                print(gmodstat.ellphost[e])
                print('gmodstat.anglhost[e]')
                print(gmodstat.anglhost[e])

            dictchalinpt = {
                'xposhost': gmodstat.xposhost[e],
                'yposhost': gmodstat.yposhost[e],
                'beinhost': gmodstat.beinhost[e],
                'ellphost': gmodstat.ellphost[e],
                'anglhost': gmodstat.anglhost[e],
            }
            deflhost[e] = chalcedon_mod.retr_defl(xposgrid, yposgrid, indxpixlmiss, dictchalinpt)['defltotl']
             
            if gdat.booldiag:
                if not np.isfinite(deflhost[e]).all():
                    print('')
                    print('')
                    print('')
                    print('gdat.xposgrid')
                    summgene(xposgrid)
                    print('gdat.yposgrid')
                    summgene(yposgrid)
                    print('indxpixlmiss')
                    summgene(indxpixlmiss)
                    print('xposhost[e]')
                    print(gmodstat.xposhost[e])
                    print('yposhost[e]')
                    print(gmodstat.yposhost[e])
                    print('beinhost[e]')
                    print(gmodstat.beinhost[e])
                    print('gmodstat.ellphost[e]')
                    print(gmodstat.ellphost[e])
                    print('gmodstat.anglhost[e]')
                    print(gmodstat.anglhost[e])
                    print('deflhost[e]')
                    print(deflhost[e])
                    summgene(deflhost[e])
                    raise Exception('not np.isfinite(deflhost[e]).all()')
        
            if gdat.booldiag:
                indxpixltemp = slice(None)
            
            setattr(gmodstat, 'deflhostisf%d' % e, deflhost[e])
       
            if gdat.typeverb > 1:
                print('deflhost[e]')
                summgene(deflhost[e])
                
            defl += deflhost[e]
            if gdat.typeverb > 1:
                print('After adding the host deflection...')
                print('defl')
                summgene(defl)
        
        stopchro(gdat, gdatmodi, 'deflhost')

        ## external shear
        initchro(gdat, gdatmodi, 'deflextr')
        deflextr = []
        indxpixltemp = gdat.indxpixlcart
        deflextr = chalcedon_mod.retr_deflextr(xposgrid[indxpixltemp], yposgrid[indxpixltemp], gmodstat.sherextr, gmodstat.sangextr)
        defl += deflextr
        if gdat.typeverb > 1:
            print('After adding the external deflection...')
            print('defl')
            summgene(defl)
        stopchro(gdat, gdatmodi, 'deflextr')
    
    field_psf = getattr(gmod, 'field_psf', None)
    if field_psf is not None:
        if not isinstance(field_psf, FieldDependentPSF) or gdat.typepixl != 'cart' or gmod.typeevalpsfn != 'kern':
            raise ValueError('Field-dependent PSFs require a supplied model and Cartesian kernel evaluation')
        if field_psf.output_shape != (gdat.numbener, gdat.numbdqlt):
            raise ValueError('Field-dependent PSF energy and quality dimensions must match the data')
        for name, bounds in zip(('xpos', 'ypos'), field_psf.field_bounds):
            lower = getattr(gmod.minmpara, name)
            upper = getattr(gmod.maxmpara, name)
            if np.any(np.asarray(lower) < bounds[0]) or np.any(np.asarray(upper) > bounds[1]):
                raise ValueError('Field-dependent PSF grid must cover the source position prior')
        indxpsfp = getattr(gmod.indxpara, 'psfp', None)
        if (indxpsfp is not None and np.size(indxpsfp)) or gdat.boolpenalpridiff:
            raise ValueError('Field-dependent PSFs require fixed PSF parameters and no diffuse PSF-width prior')

    # Boolean flag to indicate that the object to convolve the image will be needed
    boolneedpsfnconv = gdat.typepixl == 'cart' and (gmod.typeevalpsfn == 'conv' or gmod.typeevalpsfn == 'full')
    
    ## Boolean flag to indicate that the object to convolve the image will be constructed
    boolcalcpsfnconv = strgmodl == 'true' or boolinit or gdat.boolmodipsfn
    
    # get the convolution object
    if boolneedpsfnconv and boolcalcpsfnconv:
        initchro(gdat, gdatmodi, 'psfnconv')
        if gdat.typeverb > 1:
            print('Evaluating the PSF convolution kernel...')
        psfnconv = [[[] for i in gdat.indxener] for m in gdat.indxdqlt]
        if gdat.typepixl == 'cart':
            
            gmodstat.psfn = retr_psfn(gdat, psfp, gdat.indxener, gdat.blimpara.angl, gmod.typemodlpsfn, strgmodl)
            fwhm = 2. * retr_psfnwdth(gdat, gmodstat.psfn, 0.5)
            for mm, m in enumerate(gdat.indxdqlt):
                for ii, i in enumerate(gdat.indxener):
                    if gmod.typemodlpsfn == 'singgaus':
                        sigm = psfp[i+m*gdat.numbener]
                    else:
                        sigm = _gaussian_sigma_approx(fwhm[i, m])
                    psfnconv[mm][ii] = AiryDisk2DKernel(sigm / gdat.sizepixl)
        
        stopchro(gdat, gdatmodi, 'psfnconv')
    
    if (gmod.typeevalpsfn == 'kern' or gmod.typeevalpsfn == 'full') and gmod.numbpopl > 0:
        if strgmodl == 'true' or boolinit or gdat.boolmodipsfn:
            if field_psf is not None:
                gmodstat.psfnintp = field_psf
            elif gdat.kernevaltype == 'ulip':
                gmodstat.psfnintp = PointSpreadFunction(gdat, psfp, gmod.typemodlpsfn)
                if gdat.booldiag:
                    if not np.isfinite(gmodstat.psfnintp(0.05)).all():
                        raise Exception('')
            elif gdat.kernevaltype == 'bspx':
                if gdat.typepixl != 'cart':
                    raise ValueError('bspx requires Cartesian pixels')
                gmodstat.psfnintp = CubicSubpixelPSF(
                    PointSpreadFunction(gdat, psfp, gmod.typemodlpsfn, use_cubic=False),
                    gdat.xposgrid, gdat.yposgrid, gdat.sizepixl,
                )
            else:
                raise ValueError('Unknown PSF evaluation type: %s' % gdat.kernevaltype)
        else:
            gmodstat.psfnintp = gdat.fitt.this.psfnintp
    
    if gmod.numbpopl > 0:
        typelenspopl = [str(getattr(gmod, 'typeelem', [])[l]) == 'lens' for l in gmod.indxpopl]
        if gmod.boollens and gdat.typeexpr.startswith('HST_WFC3') and gdat.typedata == 'simu' and any(typelenspopl):
            # In sparse compatibility states, missing bookkeeping can disable
            # lens-element deflection updates entirely, freezing cntpmodl while
            # parameters move. Reconstruct the flags directly from typeelem.
            gmod.boolelemdeflsubh = np.array(typelenspopl, dtype=bool)
            gmod.boolelemdeflsubhanyy = bool(np.any(gmod.boolelemdeflsubh))
        boolelemdeflsubhanyy = getattr(gmod, 'boolelemdeflsubhanyy', False)
        if boolelemdeflsubhanyy:
            deflsubh = np.zeros((gdat.numbpixl, 2))
    
        if boolelemdeflsubhanyy:
            initchro(gdat, gdatmodi, 'elemdeflsubh')
            if gdat.typeverb > 1:
                print('Perturbing subhalo deflection field')
            for l in gmod.indxpopl:
                if gmod.typeelem[l] == 'lens':
                    numbelemactv = min(
                        np.size(gmodstat.dictelem[l].get('xpos', [])),
                        np.size(gmodstat.dictelem[l].get('ypos', [])),
                        np.size(gmodstat.dictelem[l].get('defs', [])),
                        np.size(gmodstat.dictelem[l].get('asca', [])),
                        np.size(gmodstat.dictelem[l].get('acut', [])),
                    )
                    for kk in range(numbelemactv):
                        asca = gmodstat.dictelem[l]['asca'][kk]
                        acut = gmodstat.dictelem[l]['acut'][kk]
                        if gmod.typeelemspateval[l] == 'locl':
                            if l < len(listindxpixlelem) and kk < len(listindxpixlelem[l]):
                                indxpixl = listindxpixlelem[l][kk]
                            else:
                                indxpixl = gdat.indxpixl
                        else:
                            indxpixl = gdat.indxpixl
                        deflsubh[indxpixl, :] += chalcedon_mod.retr_defl(xposgrid, yposgrid, indxpixl, \
                                                     gmodstat.dictelem[l]['xpos'][kk], gmodstat.dictelem[l]['ypos'][kk], gmodstat.dictelem[l]['defs'][kk], \
                                                     asca=asca, acut=acut)
            
            setattr(gmodstat, 'deflsubh', deflsubh)
            
            if gdat.booldiag:
                if not np.isfinite(deflsubh).all():
                    raise Exception('Element deflection is not finite.')

            defl += deflsubh
            if gdat.typeverb > 1:
                print('After adding subhalo deflection to the total deflection')
                print('defl')
                summgene(defl)

            stopchro(gdat, gdatmodi, 'elemdeflsubh')

    # evaluate surface brightnesses
    sbrt = dict()
    for name in gmod.listnamediff:
        sbrt[name] = []
    
    ## due to elements
    if gmod.numbpopl > 0:
        if gmod.boolelemsbrtdfncanyy:
            sbrtdfnc = np.zeros_like(gdat.expo)
        if gmod.boolelemsbrtextsbgrdanyy: 
            sbrtextsbgrd = np.zeros_like(gdat.expo)
        
        # element kernel evaluation
        if gmod.boolelemsbrtdfncanyy:
            initchro(gdat, gdatmodi, 'elemsbrtdfnc')
            sbrt['dfnc'] = []
            for l in gmod.indxpopl:
                if gmod.boolelemsbrtdfnc[l]:
                    for k in range(gmodstat.numbelem[l]):
                        if gmod.boolelemlght[l]:
                            varbamplextd = gmodstat.dictelem[l]['spec'][:, k]
                        if gmod.typeelem[l].startswith('clus'):
                            varbamplextd = gmodstat.dictelem[l]['nobj'][None, k]
                        if gmod.typeelem[l] == 'clusvari':
                            sbrtdfnc[0, listindxpixlelem[l][k], 0] += gmodstat.dictelem[l]['nobj'][k] / 2. / np.pi / gmodstat.dictelem[l]['gwdt'][k]**2 * \
                                np.exp(-0.5 * ((gmodstat.dictelem[l]['xpos'][k] - xposgrid[listindxpixlelem[l][k]])**2 + \
                                    (gmodstat.dictelem[l]['ypos'][k] - yposgrid[listindxpixlelem[l][k]])**2) / gmodstat.dictelem[l]['gwdt'][k]**2)
                            
                        if gmod.boolelempsfn[l]:
                            sbrtdfnc[:, listindxpixlelem[l][k], :] += retr_sbrtpnts(gdat, gmodstat.dictelem[l]['xpos'][k], \
                                                             gmodstat.dictelem[l]['ypos'][k], varbamplextd, gmodstat.psfnintp, listindxpixlelem[l][k])
                        
                        if gmod.typeelem[l].startswith('lghtline'):
                            sbrtdfnc[:, 0, 0] += gmodstat.dictelem[l]['spec'][:, k]
                        
            sbrt['dfnc'] = sbrtdfnc
            
            setattr(gmodstat, 'sbrtdfnc', sbrt['dfnc'])
            stopchro(gdat, gdatmodi, 'elemsbrtdfnc')
            
            if gdat.booldiag:
                if not np.isfinite(sbrtdfnc).all():
                    raise Exception('Element delta function brightness not finite.')

                cntppntschec = retr_cntp(gdat, sbrt['dfnc'])
                numbelemtemp = 0
                for l in gmod.indxpopl:
                    if gmod.boolelemsbrtdfnc[l]:
                        numbelemtemp += np.sum(gmodstat.numbelem[l])
                if np.amin(cntppntschec) < -0.1:
                    raise Exception('Point source spectral surface brightness is not positive-definite.')
            
        
        if gmod.boolelemsbrtextsbgrdanyy:
            initchro(gdat, gdatmodi, 'elemsbrtextsbgrd')
            if strgstat == 'this':
                for l in gmod.indxpopl:
                    if gmod.typeelem[l] == 'lghtgausbgrd':
                        for k in range(gmodstat.numbelem[l]):
                            sbrtextsbgrd[:, listindxpixlelem[l][k], :] += gmodstat.dictelem[l]['spec'][:, k, None, None] / \
                                    2. / np.pi / gmodstat.dictelem[l]['gwdt'][k]**2 * \
                                    np.exp(-0.5 * ((gmodstat.dictelem[l]['xpos'][k] - xposgrid[None, listindxpixlelem[l][k], None])**2 + \
                                    (gmodstat.dictelem[l]['ypos'][k] - yposgrid[None, listindxpixlelem[l][k], None])**2) / gmodstat.dictelem[l]['gwdt'][k]**2)
                
                setattr(gmodstat, 'sbrtextsbgrd', sbrtextsbgrd)
            sbrt['extsbgrd'] = []
            sbrt['extsbgrd'] = sbrtextsbgrd
            stopchro(gdat, gdatmodi, 'elemsbrtextsbgrd')
            
            if gdat.booldiag:
                cntppntschec = retr_cntp(gdat, sbrt['extsbgrd'])
                if np.amin(cntppntschec) < -0.1:
                    raise Exception('Point source spectral surface brightness is not positive-definite.')
        
    
    ## lensed surface brightness
    if gmod.boollens:
        
        initchro(gdat, gdatmodi, 'sbrtlens')
        
        if gdat.typeverb > 1:
            print('Evaluating lensed surface brightness...')
        
        if strgstat == 'this' or gmod.numbpopl > 0 and gmod.boolelemsbrtextsbgrdanyy:
            sbrt['bgrd'] = []
        if gmod.numbpopl > 0 and gmod.boolelemsbrtextsbgrdanyy:
            sbrt['bgrdgalx'] = []
        
        if gdat.numbener > 1:
            specsour = retr_spec(gdat, np.array([gmodstat.fluxsour]), sind=np.array([gmodstat.sindsour]))
        else:
            specsour = np.array([gmodstat.fluxsour])
        
        if gmod.numbpopl > 0 and gmod.boolelemsbrtextsbgrdanyy:
        
            if gdat.typeverb > 1:
                print('Interpolating the background emission...')

            sbrt['bgrdgalx'] = retr_sbrtsers(gdat, gdat.xposgrid[indxpixlelem[0]], gdat.yposgrid[indxpixlelem[0]], \
                                                                            xpossour, ypossour, specsour, gmodstat.sizesour, gmodstat.ellpsour, gmodstat.anglsour)
            
            sbrt['bgrd'] = sbrt['bgrdgalx'] + sbrtextsbgrd
        
            sbrt['lens'] = np.empty_like(gdat.cntpdata)
            for ii, i in enumerate(gdat.indxener):
                for mm, m in enumerate(gdat.indxdqlt):
                    sbrtbgrdobjt = sp.interpolate.RectBivariateSpline(gdat.bctrpara.yposcart, gdat.bctrpara.xposcart, \
                                                            sbrt['bgrd'][ii, :, mm].reshape((gdat.numbsidecart, gdat.numbsidecart)).T)
                    
                    yposprim = gdat.yposgrid[indxpixlelem[0]] - defl[indxpixlelem[0], 1]
                    xposprim = gdat.xposgrid[indxpixlelem[0]] - defl[indxpixlelem[0], 0]
                    sbrt['lens'][ii, :, m] = sbrtbgrdobjt(yposprim, xposprim, grid=False).flatten()
        else:
            if gdat.typeverb > 1:
                print('Not interpolating the background emission...')
            
            sbrt['lens'] = retr_sbrtsers(gdat, gdat.xposgrid - defl[gdat.indxpixl, 0], \
                                                   gdat.yposgrid - defl[gdat.indxpixl, 1], \
                                                   xpossour, ypossour, specsour, gmodstat.sizesour, gmodstat.ellpsour, gmodstat.anglsour)
            
            sbrt['bgrd'] = retr_sbrtsers(gdat, gdat.xposgrid, \
                                                   gdat.yposgrid, \
                                                   xpossour, ypossour, specsour, gmodstat.sizesour, gmodstat.ellpsour, gmodstat.anglsour)
            
        setattr(gmodstat, 'sbrtlens', sbrt['lens'])

        if gdat.booldiag:
            if not np.isfinite(sbrt['lens']).all():
                raise Exception('Lensed emission is not finite.')
            if (sbrt['lens'] == 0).all():
                raise Exception('Lensed emission is zero everywhere.')

        stopchro(gdat, gdatmodi, 'sbrtlens')
        
    ## host galaxy
    if gmod.typeemishost != 'none':
        initchro(gdat, gdatmodi, 'sbrthost')

        for e in gmod.indxsersfgrd:
            if gdat.typeverb > 1:
                print('Evaluating the host galaxy surface brightness...')
            
            if gdat.numbener > 1:
                spechost = retr_spec(gdat, np.array([gmodstat.fluxhost[e]]), sind=np.array([gmodstat.sindhost[e]]))
            else:
                spechost = np.array([gmodstat.fluxhost[e]])
            
            sbrt['hostisf%d' % e] = retr_sbrtsers(gdat, gdat.xposgrid, gdat.yposgrid, gmodstat.xposhost[e], \
                                                         gmodstat.yposhost[e], spechost, gmodstat.sizehost[e], gmodstat.ellphost[e], gmodstat.anglhost[e], gmodstat.serihost[e])
            
            setattr(gmodstat, 'sbrthostisf%d' % e, sbrt['hostisf%d' % e])
                
        stopchro(gdat, gdatmodi, 'sbrthost')
    
    ## total model
    initchro(gdat, gdatmodi, 'sbrtmodl')
    if gdat.typeverb > 1:
        print('Summing up the model emission...')
    
    sbrt['modlraww'] = np.zeros((gdat.numbener, gdat.numbpixlcart, gdat.numbdqlt))
    listnamediffactv = list(getattr(gmod, 'listnamediff', []))
    if len(listnamediffactv) == 0:
        # Compatibility fallback for sparse setups where diffuse component bookkeeping is absent.
        listnamediffactv = [name for name in ['lens', 'bgrd', 'extsbgrd'] if name in sbrt]
        listnamediffactv += sorted([name for name in sbrt.keys() if name.startswith('hostisf')])
    for name in listnamediffactv:
        if name.startswith('back'):
            gmod.indxbacktemp = int(name[4:8])
            
            if gdat.typepixl == 'heal' and (gmod.typeevalpsfn == 'full' or gmod.typeevalpsfn == 'conv') and not gmod.boolunifback[gmod.indxbacktemp]:
                sbrttemp = getattr(gmod, 'sbrtbackhealfull')[gmod.indxbacktemp]
            else:
                sbrttemp = gmod.sbrtbacknorm[gmod.indxbacktemp]
           
            boolspecback = False
            if hasattr(gmod, 'boolspecback') and gmod.indxbacktemp < len(gmod.boolspecback):
                boolspecback = bool(gmod.boolspecback[gmod.indxbacktemp])

            indxbacpback = getattr(gmod, 'indxbacpback', None)
            if indxbacpback is not None and gmod.indxbacktemp < len(indxbacpback):
                if boolspecback:
                    sbrt[name] = sbrttemp * bacp[indxbacpback[gmod.indxbacktemp]]
                else:
                    sbrt[name] = sbrttemp * bacp[indxbacpback[gmod.indxbacktemp][gdat.indxener]][:, None, None]
            else:
                # Compatibility fallback when bacp-back indexing metadata is missing.
                if boolspecback:
                    if np.asarray(bacp).size == 0:
                        sbrt[name] = np.zeros_like(sbrttemp)
                    else:
                        indx = min(gmod.indxbacktemp, np.asarray(bacp).size - 1)
                        sbrt[name] = sbrttemp * bacp[indx]
                else:
                    if np.asarray(bacp).size == 0:
                        sbrt[name] = np.zeros_like(sbrttemp)
                    elif np.asarray(bacp).size == gdat.numbener:
                        sbrt[name] = sbrttemp * bacp[gdat.indxener][:, None, None]
                    else:
                        sbrt[name] = sbrttemp * bacp[0]
        elif name not in sbrt:
            continue
        
        sbrt['modlraww'] += sbrt[name]
        
        if gdat.booldiag:
            if np.amax(sbrt[name]) == 0.:
                raise Exception('')

    # convolve the model with the PSF
    if gmod.convdiffanyy and (gmod.typeevalpsfn == 'full' or gmod.typeevalpsfn == 'conv'):
        sbrt['modlconv'] = []
        # Performance note: this branch also runs for isotropic-only background proposals where convolution has no effect.
        if gdat.typeverb > 1:
            print('Convolving the model image with the PSF...') 
        sbrt['modlconv'] = np.zeros((gdat.numbener, gdat.numbpixl, gdat.numbdqlt))
        for ii, i in enumerate(gdat.indxener):
            for mm, m in enumerate(gdat.indxdqlt):
                if gdat.strgcnfg == 'pcat_ferm_igal_simu_test':
                    print('Convolving ii, i, mm, m')
                    print(ii, i, mm, m)
                if gdat.typepixl == 'cart':
                    if gdat.numbpixl == gdat.numbpixlcart:
                        sbrt['modlconv'][ii, :, mm] = convolve_fft(sbrt['modlraww'][ii, :, mm].reshape((gdat.numbsidecart, gdat.numbsidecart)), \
                                                                                                                             psfnconv[mm][ii]).flatten()
                    else:
                        sbrtfull = np.zeros(gdat.numbpixlcart)
                        sbrtfull[gdat.indxpixlrofi] = sbrt['modlraww'][ii, :, mm]
                        sbrtfull = sbrtfull.reshape((gdat.numbsidecart, gdat.numbsidecart))
                        sbrt['modlconv'][ii, :, mm] = convolve_fft(sbrtfull, psfnconv[mm][ii]).flatten()[gdat.indxpixlrofi]
                    indx = np.where(sbrt['modlconv'][ii, :, mm] < 1e-50)
                    sbrt['modlconv'][ii, indx, mm] = 1e-50
                if gdat.typepixl == 'heal':
                    sbrt['modlconv'][ii, :, mm] = hp.smoothing(sbrt['modlraww'][ii, :, mm], fwhm=fwhm[i, m])[gdat.indxpixlrofi]
                    sbrt['modlconv'][ii, :, mm][np.where(sbrt['modlraww'][ii, :, mm] <= 1e-50)] = 1e-50
        
        setattr(gmodstat, 'sbrtmodlconv', sbrt['modlconv'])
        # The copy() is required because sbrt['dfnc'] gets added onto sbrt['modl'] afterward without mutating sbrt['modlconv'].
        sbrt['modl'] = np.copy(sbrt['modlconv'])
    else:
        if gdat.typeverb > 1:
            listreas = []
            if not gmod.convdiffanyy:
                listreas.append('no convolution-eligible diffuse components are active')
            if gmod.typeevalpsfn not in ['conv', 'full']:
                listreas.append('PSF evaluation mode is %s' % gmod.typeevalpsfn)
            if len(listreas) == 0:
                listreas.append('convolution criteria are not met in the current model state')
            print('Skipping PSF convolution of the model because %s.' % '; '.join(listreas))
        sbrt['modl'] = np.copy(sbrt['modlraww'])
    
    ## add PSF-convolved delta functions to the model
    if gmod.numbpopl > 0 and gmod.boolelemsbrtdfncanyy:
        sbrt['modl'] += sbrt['dfnc']
    stopchro(gdat, gdatmodi, 'sbrtmodl')
    
    if gdat.typeverb > 1:
        print('sbrt[modl]')
        summgene(sbrt['modl'])

    return sbrt



def retr_lprielem(gdat, strgmodl, l, g, strgfeat, strgpdfn, paragenrscalfull, dictelem, numbelem):
    
    gmod = getattr(gdat, strgmodl)
    
    if strgpdfn == 'self':
        minmfeat = getattr(gmod.minmpara, strgfeat)
        maxmfeat = getattr(gmod.maxmpara, strgfeat)
        lpri = numbelem[l] * np.log(1. / (maxmfeat - minmfeat))
    if strgpdfn == 'logt':
        lpri = retr_lprilogtdist(gdat, strgmodl, dictelem[l][strgfeat], strgfeat)
    if strgpdfn == 'gaus':
        lpri = retr_lprigausdist(gdat, strgmodl, dictelem[l][strgfeat], strgfeat, paragenrscalfull, l)
    if strgpdfn == 'dexp':
        maxmypos = getattr(gmod, 'maxmypos')
        gmod.indxpara.yposdistscal = getattr(gmod.indxpara, 'yposdistscalpop%d' % l)
        lpri = np.sum(np.log(pdfn_dnp.exp(dictelem[l]['ypos'], maxmypos, paragenrscalfull[gmod.indxpara.yposdistscal]))) 
    if strgpdfn == 'expo':
        maxmgang = getattr(gmod, 'maxmgang')
        gang = retr_gang(dictelem[l]['xpos'], dictelem[l]['ypos'])
        gmod.indxpara.gangdistscal = getattr(gmod.indxpara, 'gangdistscalpop%d' % l)
        lpri = np.sum(np.log(pdfn_expo(gang, maxmgang, paragenrscalfull[gmod.indxpara.gangdistscal]))) 
        lpri = -numbelem[l] * np.log(2. * pi) 
    if strgpdfn == 'tmpl':
        lpri = np.sum(lpdfspatprioobjt(dictelem[l]['ypos'], dictelem[l]['xpos'], grid=False))
    if strgpdfn == 'powr':
        lpri = retr_lpripowrdist(gdat, strgmodl, dictelem[l][strgfeat], strgfeat, paragenrscalfull, l)
    if strgpdfn == 'powrfix':
        exponent = float(gdat.truefluxdistslop)
        if exponent == -1.:
            lpri = retr_lprilogtdist(gdat, strgmodl, dictelem[l][strgfeat], strgfeat)
        else:
            minm = getattr(gmod.minmpara, strgfeat)
            maxm = getattr(gmod.maxmpara, strgfeat)
            lpri = sum_log_density(pdfn_powr(dictelem[l][strgfeat], minm, maxm, -exponent))
    if strgpdfn == 'dpowslopbrek':
        lpri = retr_lpridpowdist(gdat, strgmodl, dictelem[l][strgfeat], strgfeat, paragenrscalfull, l)
    if strgpdfn == 'dsrcexpo':
        lpri += -np.sum(retr_gang(dictelem[l]['xpos'] - xpossour, dictelem[l]['ypos'] - ypossour) / \
                                                                getattr(gmod, 'dsrcdistsexppop%d' % l))
    if strgpdfn == 'tmpl':
        if strgpdfn.endswith('cons'):
            pdfnspatpriotemp = getattr(gmod, 'pdfnspatpriotemp')
            spatdistcons = paragenrscalfull[getattr(gmod.indxpara, 'spatdistcons')]
            lpdfspatprio, lpdfspatprioobjt = retr_spatprio(gdat, pdfnspatpriotemp, spatdistcons)
            lpdfspatpriointp = lpdfspatprioobjt(gdat.bctrpara.yposcart, gdat.bctrpara.xposcart)
            lpdfspatpriointp = lpdfspatpriointp.T
            setattr(gmodstat, 'lpdfspatpriointp', lpdfspatpriointp)
            setattr(gmodstat, 'lpdfspatprioobjt', lpdfspatprioobjt)
        else:
            lpdfspatprioobjt = gmod.lpdfspatprioobjt
    
    return lpri


def checstrgfeat(strgfrst, strgseco):

    numbfrst = len(strgfrst)
    numbseco = len(strgseco)
    numb = min(numbfrst, numbseco)
    if strgfrst[:numb] < strgseco[:numb]:
        booltemp = True
    elif strgfrst[:numb] == strgseco[:numb]:
        if numbfrst >= numbseco:
            booltemp = False
        else:
            booltemp = True
    else:
        booltemp = False

    return booltemp


def retr_pathoutpcnfg(pathbase, strgcnfg):
    pathrun = retr_pathrun(pathbase, strgcnfg)
    pathoutpcnfg = os.path.join(pathrun, 'data', 'outp', strgcnfg) + '/'

    return pathoutpcnfg


def proc_finl(gdat=None, strgcnfg=None, strgpdfn='post', listnamevarbproc=None, forcplot=False):
    
    gdatsimu = None
    if gdat is not None and hasattr(gdat, 'pathbase') and gdat.pathbase is not None:
        pathbase = gdat.pathbase
    else:
        pathbase = get_repository_path()
    pathbase = os.path.normpath(pathbase)
    
    print('Entering final post-processing stage (pdf: %s, meaning %s)...' % (strgpdfn, _explain_runtime_abbrev(strgpdfn)))

    if strgcnfg is None:
        strgcnfg = gdat.strgcnfg
    
    # determine if the final-processing if nominal or tiling
    if isinstance(strgcnfg, list):
        liststrgcnfgmodi = strgcnfg
        strgcnfgfinl = tdpy.retr_strgtimestmp() + strgcnfg[0][15:] + 'tile'
        booltile = True
    else:
        liststrgcnfgmodi = [strgcnfg]
        strgcnfgfinl = strgcnfg
        booltile = False
    
    # determine of the gdatfinl object is available 
    boolgdatfinl = chec_statfile(pathbase, strgcnfgfinl, 'gdatfinlpost')
    boolgdatfinlgood = False
    if boolgdatfinl:
        print('Final state object already exists; loading cached final products instead of rebuilding.')
        pathoutpcnfg = retr_pathoutpcnfg(pathbase, strgcnfgfinl)
        path = pathoutpcnfg + 'gdatfinl' + strgpdfn
        gdatfinl = readfile(path)
        boolgdatfinlgood = True

    if boolgdatfinl and boolgdatfinlgood:
        if gdatfinl.fitt.numbpopl > 0:
            if gdatfinl.typedata == 'inpt':
                if getattr(gdatfinl, 'boolcrex', False) or getattr(gdatfinl, 'boolcrin', False):
                    if gdatfinl.strgcnfgsimu is not None:
                        path = gdatfinl.pathoutpcnfgsimu + 'gdatfinlpost'
                        gdatsimu = readfile(path)
                    
    else:
        
        if booltile:
            gdatfinltile = tdpy.gdatstrt()
        
        indxstrgcnfggood = []
        liststrgtile = []
        liststrgcnfggood = []
        indxtiletemp = 0
        for n, strgcnfgmodi in enumerate(liststrgcnfgmodi):
            
            # read gdatinit
            boolgdatinit = chec_statfile(pathbase, strgcnfgmodi, 'gdatinit')
            if not boolgdatinit:
                if booltile:
                    print('Missing initialization state for tile run "%s"; skipping this tile.' % strgcnfgmodi)
                    continue
                else:
                    print('Missing initialization state for configuration "%s"; cannot continue final processing.' % strgcnfgmodi)
                    return
            
            pathoutpcnfg = retr_pathoutpcnfg(pathbase, strgcnfgmodi)
            path = pathoutpcnfg + 'gdatinit'
            
            gdatinit = readfile(path) 
            if booltile:
                gdatfinltile = gdatinit
                gdatfinl = gdatinit
            else:
                gdatfinl = gdatinit

            pathoutpcnfgmodi = retr_pathoutpcnfg(pathbase, strgcnfgmodi)
            listgdatmodi = []
            for k in gdatinit.indxproc:
                path = pathoutpcnfgmodi + 'gdatmodi%04d' % k + strgpdfn
                listgdatmodi.append(readfile(path))

            if getattr(gdatinit, 'boolcheckconv', False):
                numbsampactl = min(worker.numbsampactl for worker in listgdatmodi)
                numbswepactl = min(worker.cntrswep for worker in listgdatmodi)
                gdatinit.numbsamp = numbsampactl
                gdatinit.indxsamp = np.arange(numbsampactl)
                gdatinit.numbsamptotl = numbsampactl * gdatinit.numbproc
                gdatinit.indxsamptotl = np.arange(gdatinit.numbsamptotl)
                gdatinit.numbswep = numbswepactl
                gdatinit.indxswep = np.arange(numbswepactl)
                gdatinit.numbsweptotl = numbswepactl * gdatinit.numbproc
                gdatinit.boolconv = all(worker.boolconv for worker in listgdatmodi)
                gdatinit.maxmconvrhatcalc = max(worker.maxmconvrhat for worker in listgdatmodi)
                gdatinit.numbsampconveffccalc = min(worker.numbsampconveffc for worker in listgdatmodi)
                # workers can stop at slightly different sweep/sample counts when checking convergence
                # across processes, so truncate every per-worker array to the common minimum length
                for worker in listgdatmodi:
                    for strgvarb in getattr(worker, 'liststrgvarbarrysamp', []):
                        name = 'list' + strgpdfn + strgvarb
                        if hasattr(worker, name):
                            setattr(worker, name, getattr(worker, name)[:numbsampactl])
                    for strgvarb in getattr(worker, 'liststrgvarblistsamp', []):
                        name = 'list' + strgpdfn + strgvarb
                        if hasattr(worker, name):
                            setattr(worker, name, getattr(worker, name)[:numbsampactl])
                    for strgvarb in getattr(gdatinit, 'liststrgvarbarryswep', []):
                        name = 'list' + strgpdfn + strgvarb
                        if hasattr(worker, name):
                            setattr(worker, name, getattr(worker, name)[:numbswepactl])
                    worker.numbsampactl = numbsampactl
                    worker.cntrswep = numbswepactl
            
            # erase
            gdatdictcopy = deepcopy(gdatinit.__dict__)
            for strg, valu in gdatdictcopy.items():
                if strg.startswith('fitt.indxpara.'):
                    delattr(gdatinit, strg)

            if gdatinit.boolsimuonly:
                print('Run is marked simulation-only; final posterior aggregation is not expected for this configuration.')
                return

            # read gdatmodi
            print('Aggregating worker outputs for configuration "%s"...' % strgcnfgmodi)
            boolgdatmodi = chec_statfile(pathbase, strgcnfgmodi, 'gdatmodipost')
            if not boolgdatmodi:
                print('Worker state marker "gdatmodipost" is missing for "%s"; cannot build final summaries.' % strgcnfgmodi)
                return
        
            ## list of other parameters to be flattened
            gdatinit.liststrgvarbarryflat = deepcopy(listgdatmodi[0].liststrgvarbarry)
   
            maxmnumbpara = getattr(gdatinit.fitt, 'maxmnumbpara', None)
            if maxmnumbpara is None:
                maxmnumbpara = getattr(gdatinit.fitt, 'numbparagenr', getattr(gdatinit.fitt, 'numbparagenrbase', 0))
            listparagenrscalfull = np.empty((gdatinit.numbsamptotl, maxmnumbpara))
            
            if booltile:
                gdatfinltile.pathoutpcnfg = retr_pathoutpcnfg(pathbase, strgcnfgfinl)
                numbsamptotlrsmp = gdatinit.numbsamptotl
                indxsamptotlrsmp = np.random.choice(gdatinit.indxsamptotl, size=gdatinit.numbsamptotl, replace=False)
            
            # aggregate samples from the chains
            if gdatinit.typeverb > 0:
                print('Reading gdatmodi objects from all processes...')
                timeinit = gdatinit.functime()
            
            if gdatinit.typeverb > 0:
                timefinl = gdatinit.functime()
                print('Done in %.3g seconds.' % (timefinl - timeinit))
            
            if gdatinit.fitt.numbpopl > 0:
                listindxelemfull = getattr(listgdatmodi[0], 'list' + strgpdfn + 'gmodstat.indxelemfull', [])
                if len(listindxelemfull) == 0:
                    print('Worker outputs contain no sampled elements for this configuration; skipping this aggregation branch.')
                    setattr(gdatfinl, 'list' + strgpdfn + 'gmodstat.indxelemfull', [])
            
            if gdatinit.typeverb > 0:
                print('Accumulating np.arrays...')
                timeinit = gdatinit.functime()
            
            for strgvarb in gdatinit.liststrgvarbarryflat:
                arrays = [
                    getattr(worker, 'list' + strgpdfn + strgvarb)
                    for worker in listgdatmodi
                ]
                first_dimensions = [array.shape[0] for array in arrays]
                common_length = min(first_dimensions)
                trailing_shape = arrays[0].shape[1:]
                if any(array.shape[1:] != trailing_shape for array in arrays):
                    raise ValueError(f'Worker shapes disagree for {strgvarb}')
                temp = np.zeros((common_length, gdatinit.numbproc, *trailing_shape)) - 1
                for k, array in enumerate(arrays):
                    temp[:, k] = array[:common_length]
                setattr(gdatfinl, 'list' + strgpdfn + strgvarb, temp)
            
            if gdatfinl.typeverb > 0:
                timefinl = gdatfinl.functime()
                print('Done in %.3g seconds.' % (timefinl - timeinit))
            
            if gdatfinl.typeverb > 0:
                print('Accumulating lists...')
                timeinit = gdatfinl.functime()
            
            # lists of lists collected at each sample
            for strgvarb in listgdatmodi[0].liststrgvarblistsamp:
                listtemp = [[[] for k in gdatfinl.indxproc] for j in gdatfinl.indxsamp]
                for j in gdatfinl.indxsamp:      
                    for k in gdatfinl.indxproc:
                        listtemp[j][k] = getattr(listgdatmodi[k], 'list' + strgpdfn + strgvarb)[j]
                setattr(gdatfinl, 'list' + strgpdfn + strgvarb, listtemp)
            
            if gdatfinl.typeverb > 0:
                timefinl = gdatfinl.functime()
                print('Done in %.3g seconds.' % (timefinl - timeinit))
            
            if not booltile:
                maxmnumbparafinl = getattr(gdatfinl.fitt, 'maxmnumbpara', None)
                if maxmnumbparafinl is None:
                    maxmnumbparafinl = getattr(gdatfinl.fitt, 'numbparagenr', getattr(gdatfinl.fitt, 'numbparagenrbase', 0))
                boolhastdpymcmc = True
                ## np.maximum likelihood sample 
                gdatfinl.maxmllikproc = np.empty(gdatfinl.numbproc)
                gdatfinl.indxswepmaxmllikproc = np.empty(gdatfinl.numbproc, dtype=int)
                gdatfinl.sampmaxmllikproc = np.empty((gdatfinl.numbproc, maxmnumbparafinl))
                for k in gdatfinl.indxproc:
                    gdatfinl.maxmllikproc[k] = getattr(listgdatmodi[k], 'maxmllikswep', -np.inf)
                    gdatfinl.indxswepmaxmllikproc[k] = getattr(listgdatmodi[k], 'indxswepmaxmllik', -1)
                    sampmaxm = getattr(listgdatmodi[k], 'sampmaxmllik', None)
                    if sampmaxm is None:
                        gdatfinl.sampmaxmllikproc[k, :] = 0.
                    else:
                        gdatfinl.sampmaxmllikproc[k, :] = sampmaxm
            
                listparagenrscalfull = getattr(gdatfinl, 'list' + strgpdfn + 'paragenrscalfull')
                listparagenrunitfull = getattr(gdatfinl, 'list' + strgpdfn + 'paragenrunitfull')

                # Gelman-Rubin test
                if gdatfinl.numbproc > 1 and boolhastdpymcmc:
                    if gdatfinl.typeverb > 0:
                        print('Computing the Gelman-Rubin TS...')
                        timeinit = gdatfinl.functime()
                    gdatfinl.gmrbparagenrscalbase = np.zeros(gdatfinl.fitt.numbparagenrbase)
                    gdatfinl.gmrbstat = np.zeros((gdatfinl.numbener, gdatfinl.numbpixl, gdatfinl.numbdqlt))
                    for k in range(gdatfinl.fitt.numbparagenrbase):
                        gdatfinl.gmrbparagenrscalbase[k] = _PCATMCMCCompat.gmrb_test(listparagenrscalfull[:, :, k])
                    listcntpmodl = getattr(gdatfinl, 'list' + strgpdfn + 'cntpmodl')
                    for i in gdatfinl.indxener:
                        for j in gdatfinl.indxpixl:
                            for m in gdatfinl.indxdqlt:
                                gdatfinl.gmrbstat[i, j, m] = _PCATMCMCCompat.gmrb_test(listcntpmodl[:, :, i, j, m])
                    if gdatfinl.typeverb > 0:
                        timefinl = gdatfinl.functime()
                        print('Done in %.3g seconds.' % (timefinl - timeinit))

                # calculate the autocorrelation of the chains
                if boolhastdpymcmc:
                    if gdatfinl.typeverb > 0:
                        print('Computing the autocorrelation of the chains...')
                        timeinit = gdatfinl.functime()
                    numbatcr = max(1, listparagenrscalfull.shape[0] // 2)
                    gdatfinl.atcrcntp = np.full((gdatfinl.numbproc, gdatfinl.numbener, gdatfinl.numbpixl, gdatfinl.numbdqlt, numbatcr), np.nan)
                    gdatfinl.timeatcrcntp = np.full((gdatfinl.numbproc, gdatfinl.numbener, gdatfinl.numbpixl, gdatfinl.numbdqlt), np.nan)
                    gdatfinl.atcrpara = np.full((gdatfinl.numbproc, maxmnumbparafinl, numbatcr), np.nan)
                    gdatfinl.timeatcrpara = np.full((gdatfinl.numbproc, maxmnumbparafinl), np.nan)
                    for k in gdatfinl.indxproc:
                        atcrparatemp, timeparatemp = _PCATMCMCCompat.retr_timeatcr(listparagenrscalfull[:, k, :], typeverb=gdatfinl.typeverb)
                        atcrparatemp = np.asarray(atcrparatemp)
                        timeparatemp = np.asarray(timeparatemp)
                        if atcrparatemp.ndim == 1:
                            atcrparatemp = atcrparatemp[:, None]
                        if timeparatemp.ndim > 1:
                            timeparatemp = np.mean(timeparatemp, axis=tuple(np.arange(1, timeparatemp.ndim)))
                        if timeparatemp.ndim == 0:
                            timeparatemp = np.full(maxmnumbparafinl, float(timeparatemp))
                        numbparause = min(gdatfinl.atcrpara.shape[1], atcrparatemp.shape[0], timeparatemp.shape[0])
                        numbatcruse = min(gdatfinl.atcrpara.shape[2], atcrparatemp.shape[1])
                        gdatfinl.atcrpara[k, :numbparause, :numbatcruse] = atcrparatemp[:numbparause, :numbatcruse]
                        gdatfinl.timeatcrpara[k, :numbparause] = timeparatemp[:numbparause]
                        listcntpmodl = getattr(gdatfinl, 'list' + strgpdfn + 'cntpmodl')
                        atcrcntptemp, timeatcrcntptemp = _PCATMCMCCompat.retr_timeatcr(listcntpmodl[:, k, :, :, :], typeverb=gdatfinl.typeverb)
                        atcrcntptemp = np.asarray(atcrcntptemp)
                        timeatcrcntptemp = np.asarray(timeatcrcntptemp)
                        if atcrcntptemp.ndim == 3:
                            atcrcntptemp = atcrcntptemp[..., None]
                        numbatcruse = min(gdatfinl.atcrcntp.shape[-1], atcrcntptemp.shape[-1])
                        gdatfinl.atcrcntp[k, ..., :numbatcruse] = atcrcntptemp[..., :numbatcruse]
                        gdatfinl.timeatcrcntp[k, :] = np.broadcast_to(timeatcrcntptemp, gdatfinl.timeatcrcntp[k].shape)
                    if np.any(np.isfinite(gdatfinl.timeatcrcntp)):
                        gdatfinl.timeatcrcntpmaxm = np.nanmax(gdatfinl.timeatcrcntp)
                    else:
                        gdatfinl.timeatcrcntpmaxm = np.nan
                    
                    if gdatfinl.typeverb > 0:
                        timefinl = gdatfinl.functime()
                        print('Done in %.3g seconds.' % (timefinl - timeinit))
                else:
                    gdatfinl.timeatcrcntpmaxm = 0.
                
                setattr(gdatfinl, 'list' + strgpdfn + 'sampproc', np.copy(getattr(gdatfinl, 'list' + strgpdfn + 'paragenrscalfull')))

            # flatten the list chains from different walkers
            for strgvarb in listgdatmodi[0].liststrgvarblistsamp:
                listtemp = []
                listinpt = getattr(gdatfinl, 'list' + strgpdfn + strgvarb)
                for j in gdatfinl.indxsamp:      
                    for k in gdatfinl.indxproc:
                        listtemp.append(listinpt[j][k])
                setattr(gdatfinl, 'list' + strgpdfn + strgvarb, listtemp)
            
            # flatten the np.array chains from different walkers
            for strgvarb in gdatinit.liststrgvarbarryflat:
                inpt = getattr(gdatfinl, 'list' + strgpdfn + strgvarb)
                shap = [inpt.shape[0] * inpt.shape[1]] + list(inpt.shape[2:])
                setattr(gdatfinl, 'list' + strgpdfn + strgvarb, inpt.reshape(shap))
            listparagenrscalfull = getattr(gdatfinl, 'list' + strgpdfn + 'paragenrscalfull')
            listparagenrunitfull = getattr(gdatfinl, 'list' + strgpdfn + 'paragenrunitfull')
        
            if booltile:

                liststrgtile.append(strgcnfgmodi.split('_')[-2][-4:])
                liststrgcnfggood.append(strgcnfgmodi)
                indxstrgcnfggood.append(n)
                indxtiletemp += 1
                
                if len(liststrgtile) == 1:
                    for strgfeat in gdatfinl.refrgmod.namepara.genrelem:
                        refrfeattile = [[] for q in gdatfinl.indxrefr]
                        setattr(gdatfinl, 'refr' + strgfeat, refrfeattile)
                
                    for strgvarb in gdatfinl.liststrgvarbarrysamp:
                        if not strgvarb in [strgvarbhist[0] for strgvarbhist in gdatfinl.liststrgvarbhist]:
                            listvarb = []
                            setattr(gdatfinl, 'list' + strgpdfn + strgvarb, listvarb)
                        else:
                            hist = np.zeros_like(getattr(listgdatmodi[0], 'list' + strgpdfn + strgvarb))
                            setattr(gdatfinl, 'list' + strgpdfn + strgvarb, hist)
                
                    for name, valu in gdatfinl.__dict__.items():
                        if name.startswith('refrhist'):
                            setattr(gdatfinl, name, np.zeros_like(getattr(gdatfinl, name)))
                            
                #for strgfeat in gdatfinl.refrgmod.namepara.genrelem:
                #    refrfeattile = getattr(gdatfinl, 'refr' + strgfeat)
                #    #refrfeat = getattr(gdatfinl, 'refr' + strgfeat)
                #    refrfeat = [[] for q in gdatfinl.indxrefr]
                #    for q in gdatfinl.indxrefr:
                #        if strgfeat in gdatfinl.refrgmod.namepara.genrelem[q]:
                #            refrfeat[q].append(refrfeattile[q])
                
                for strgvarb in gdatfinl.liststrgvarbarrysamp:
                    if strgvarb in [strgvarbhist[0] for strgvarbhist in gdatfinl.liststrgvarbhist]:
                        # Spectral histograms are excluded from cross-tile accumulation; their per-energy-bin shapes are not tile-compatible.
                        if 'spec' in strgvarb:
                            continue
                        hist = getattr(gdatfinl, 'list' + strgpdfn + strgvarb)
                        hist += getattr(gdatfinl, 'list' + strgpdfn + strgvarb)
                    
                for name, valu in gdatfinl.__dict__.items():
                    if name.startswith('refrhist'):
                        hist = getattr(gdatfinl, name)
                        hist += getattr(gdatfinl, name)

                print('Done with the tile number %d, run number %d...' % (indxtiletemp, n))
        
        if booltile:
            gdatfinl.pathplotcnfg = retr_pathplotcnfg(gdatfinl.pathbase, strgcnfgfinl)
            make_fold(gdatfinl)
            indxstrgcnfggood = np.array(indxstrgcnfggood).astype(int)
            numbstrgcnfggood = indxstrgcnfggood.size
            numbtile = numbstrgcnfggood
            print('Found %d tiles with run tags:' % numbstrgcnfggood)
            for indxstrgcnfggoodtemp in indxstrgcnfggood:
                print(strgcnfg[indxstrgcnfggoodtemp])

            # np.concatenate reference elements from different tiles
            #for strgfeat in gdatfinl.refrgmod.namepara.genrelem:
            #    refrfeat = getattr(gdatfinl, 'refr' + strgfeat, refrfeat)
            #    for q in gdatfinl.indxrefr:
            #        if strgfeat in gdatfinl.refrgmod.namepara.genrelem[q]:
            #            refrfeat[q] = np.concatenate(refrfeat[q], axis=1)
            
            for strgvarb in gdatfinl.liststrgvarbarrysamp:
                if not strgvarb in [strgvarbhist[0] for strgvarbhist in gdatfinl.liststrgvarbhist]:
                    listvarb = getattr(gdatfinl, 'list' + strgpdfn + strgvarb)
                    if 'assc' in strgvarb:
                        numbrefrelemtotl = 0
                        for k, varbrsmp in enumerate(listvarb):
                            numbrefrelemtotl += varbrsmp.shape[1]
                        shap = [gdatfinl.numbsamptotl, numbrefrelemtotl]
                        listvarbtemp = np.empty(shap)
                        cntr = 0
                        for k, varb in enumerate(listvarb):
                            listvarbtemp[:, cntr:cntr+varb.shape[1]] = varb
                            cntr += varb.shape[1]
                    else:
                        shap = [gdatfinl.numbsamptotl * numbtile] + list(listvarb[0].shape[1:])
                        listvarbtemp = np.empty(shap)
                        for k, varb in enumerate(listvarb):
                            listvarbtemp[k*gdatfinl.numbsamptotl:(k+1)*gdatfinl.numbsamptotl, ...] = varb
                    setattr(gdatfinl, 'list' + strgpdfn + strgvarb, listvarbtemp)
        else:
            # np.maximum likelihood sample
            if gdatfinl.fitt.numbpopl > 0:
                  listindxelemfull = getattr(gdatfinl, 'list' + strgpdfn + 'indxelemfull', [])
            listllik = getattr(gdatfinl, 'list' + strgpdfn + 'llik')
            listlliktotl = getattr(gdatfinl, 'list' + strgpdfn + 'lliktotl')
            axisllik = tuple(range(1, listllik.ndim))
            indxsamptotlmlik = np.argmax(np.sum(listllik, axis=axisllik))
            
            # copy the np.maximum likelihood sample
            for strgvarb in listgdatmodi[0].liststrgvarbarrysamp:
                setattr(gdatfinl, 'mlik' + strgvarb, getattr(gdatfinl, 'list' + strgpdfn + strgvarb)[indxsamptotlmlik, ...])
            for strgvarb in listgdatmodi[0].liststrgvarblistsamp:
                setattr(gdatfinl, 'mlik' + strgvarb, getattr(gdatfinl, 'list' + strgpdfn + strgvarb)[indxsamptotlmlik])

            gdatfinl.mlikparagenrscalfull = getattr(gdatfinl, 'list' + strgpdfn + 'paragenrscalfull')[indxsamptotlmlik, :]
            indxparagenrbase = getattr(gdatfinl.fitt.indxpara, 'genrbase', np.arange(gdatfinl.fitt.numbparagenrbase, dtype=int))
            gdatfinl.mlikparagenrscalbase = gdatfinl.mlikparagenrscalfull[indxparagenrbase]
            for k, namepara in enumerate(gdatfinl.fitt.namepara.genrbase):
                setattr(gdatfinl, 'mlik' + namepara, gdatfinl.mlikparagenrscalbase[k])

            # add execution times to the chain output
            gdatfinl.timereal = np.zeros(gdatfinl.numbproc)
            gdatfinl.timeproc = np.zeros(gdatfinl.numbproc)
            for k in gdatfinl.indxproc:
                gdatfinl.timereal[k] = listgdatmodi[k].timereal
                gdatfinl.timeproc[k] = listgdatmodi[k].timeproc
            gdatfinl.listanimstate = getattr(listgdatmodi[0], 'listanimstate', [])
        
            # find the np.maximum likelihood and posterior over the chains
            gdatfinl.indxprocmaxmllik = np.argmax(gdatfinl.maxmllikproc)
            #gdatfinl.maxmlliktotl = gdatfinl.maxmllikproc[gdatfinl.indxprocmaxmllik]
            numbparagenrfull = getattr(gdatfinl, 'numbparagenrfull', gdatfinl.numbswep)
            gdatfinl.indxswepmaxmllik = gdatfinl.indxprocmaxmllik * numbparagenrfull + gdatfinl.indxswepmaxmllikproc[gdatfinl.indxprocmaxmllik]
            gdatfinl.sampmaxmllik = gdatfinl.sampmaxmllikproc[gdatfinl.indxprocmaxmllik, :]
                
            if strgpdfn == 'post':
                levipost = retr_levipost(listlliktotl)
                setattr(gdatfinl, strgpdfn + 'levipost', levipost)
            
            if strgpdfn == 'prio':
                leviprio = logmeanexp(listlliktotl)
                setattr(gdatfinl, strgpdfn + 'leviprio', leviprio)
            
        # parse the sample vector
        indxparagenrbase = getattr(gdatfinl.fitt.indxpara, 'genrbase', np.arange(gdatfinl.fitt.numbparagenrbase, dtype=int))
        listparagenrscalbase = listparagenrscalfull[:, indxparagenrbase]
        for k, namepara in enumerate(gdatfinl.fitt.namepara.genrbase):
            setattr(gdatfinl, 'list' + strgpdfn + namepara, listparagenrscalbase[:, k])
        setattr(gdatfinl, 'list' + strgpdfn + 'paragenrscalbase', listparagenrscalbase)

        if strgpdfn == 'post' and gdatfinl.checprio:
            pathoutpcnfg = retr_pathoutpcnfg(pathbase, strgcnfg)
            path = pathoutpcnfg + 'gdatfinlprio'
            try:
                gdatprio = readfile(path)
            except:
                proc_finl(gdat=gdatfinl, strgpdfn='prio', listnamevarbproc=listnamevarbproc, forcplot=forcplot)
        else:
            gdatprio = None
        
        # post process samples
        ## bin element parameters
        if gdatfinl.typeverb > 0:
            print('Binning the probabilistic catalog spatially...')
            timeinit = gdatfinl.functime()
        
        if not booltile:
            if gdatfinl.fitt.numbpopl > 0:
                fittindxpopl = gdatfinl.fitt.indxpopl if hasattr(gdatfinl.fitt, 'indxpopl') else []
                fitttypeelem = gdatfinl.fitt.typeelem if hasattr(gdatfinl.fitt, 'typeelem') else []
                if gdatfinl.boolbindspat:
                    histxposyposelemstkd = [[] for l in fittindxpopl]
                    listxpos = getattr(gdatfinl, 'list' + strgpdfn + 'xpos', None)
                    listypos = getattr(gdatfinl, 'list' + strgpdfn + 'ypos', None)
                    if listxpos is None or listypos is None:
                        print('Skipping spatial binning in final processing because posterior position arrays are unavailable.')
                    else:
                        print('Skipping spatial binning in final processing because required derived metadata is incomplete in this compatibility mode.')
                    setattr(gdatfinl, strgpdfn + 'histxposyposelemstkd', histxposyposelemstkd)

            if gdatfinl.typeverb > 0:
                timefinl = gdatfinl.functime()
                print('Done in %.3g seconds.' % (timefinl - timeinit))

            ## construct a condensed catalog of elements
            if gdatfinl.boolcondcatl and gdatfinl.fitt.numbpopl > 0:
                listindxelemfull = getattr(gdatfinl, 'list' + strgpdfn + 'indxelemfull', [])

                if len(listindxelemfull) > 0:
                    gdatfinl.condcatl_error = None
                    if gdatfinl.typeverb > 0:
                        print('Constructing a condensed catalog...')
                        timeinit = gdatfinl.functime()

                    try:
                        retr_condcatl(
                            gdatfinl,
                            coordinate_names=getattr(gdatfinl, 'condcatl_coordinate_names', ('xpos', 'ypos')),
                            distance_maximum=getattr(gdatfinl, 'condcatl_distance_maximum', None),
                        )
                    except Exception as excp:
                        gdatfinl.condcatl_error = '%s: %s' % (type(excp).__name__, str(excp))
                        print('Warning: skipping condensed-catalog construction due to compatibility error: %s' % str(excp))
                
                    if gdatfinl.typeverb > 0:
                        timefinl = gdatfinl.functime()
                        print('Done in %.3g seconds.' % (timefinl - timeinit))
                else:
                    gdatfinl.condcatl_error = 'No posterior samples are available'
                    print('Skipping condensed catalog construction because no posterior samples are available.')

            # construct lists of samples for each proposal type
            listindxproptype = getattr(gdatfinl, 'list' + strgpdfn + 'indxproptype')
            listboolpropaccp = getattr(gdatfinl, 'list' + strgpdfn + 'boolpropaccp')
            listboolpropfilt = getattr(gdatfinl, 'list' + strgpdfn + 'boolpropfilt')
            if not hasattr(gdatfinl, 'indxproptype') or gdatfinl.indxproptype is None:
                gdatfinl.indxproptype = np.arange(5, dtype=int)
            if not hasattr(gdatfinl, 'nameproptype') or gdatfinl.nameproptype is None:
                gdatfinl.nameproptype = np.array(['prop%02d' % k for k in gdatfinl.indxproptype], dtype=object)
            if not hasattr(gdatfinl, 'lablproptype') or gdatfinl.lablproptype is None:
                gdatfinl.lablproptype = _retr_proposal_type_labels(gdatfinl.nameproptype)
            listindxsamptotlproptotl = []
            listindxsamptotlpropfilt = []
            listindxsamptotlpropaccp = []
            listindxsamptotlpropreje = []
            for n in gdatfinl.indxproptype:
                indxsampproptype = np.where(listindxproptype == gdatfinl.indxproptype[n])[0]
                listindxsamptotlproptotl.append(indxsampproptype)
                listindxsamptotlpropaccp.append(np.intersect1d(indxsampproptype, np.where(listboolpropaccp)[0]))
                listindxsamptotlpropfilt.append(np.intersect1d(indxsampproptype, np.where(listboolpropfilt)[0]))
                listindxsamptotlpropreje.append(np.intersect1d(indxsampproptype, np.where(np.logical_not(listboolpropaccp))[0]))
                if listindxsamptotlproptotl[n].size == 0:
                    accp = 0.
                else:
                    accp = float(listindxsamptotlpropaccp[n].size) / listindxsamptotlproptotl[n].size
                setattr(gdatfinl, 'accp' + gdatfinl.nameproptype[n], accp)

            setattr(gdatfinl, 'list' + strgpdfn + 'indxsamptotlproptotl', listindxsamptotlproptotl)
            setattr(gdatfinl, 'list' + strgpdfn + 'indxsamptotlpropaccp', listindxsamptotlpropaccp)
            setattr(gdatfinl, 'list' + strgpdfn + 'indxsamptotlpropreje', listindxsamptotlpropreje)
       
        if gdatfinl.fitt.numbpopl > 0 and strgpdfn == 'post':
            if gdatfinl.typedata == 'inpt':
                if getattr(gdatfinl, 'boolcrex', False) or getattr(gdatfinl, 'boolcrin', False):
                    if gdatfinl.strgcnfgsimu is not None:
                        path = gdatfinl.pathoutpcnfgsimu + 'gdatfinlpost'
                        gdatsimu = readfile(path)
                    
        # posterior corrections
        if gdatfinl.fitt.numbpopl > 0 and strgpdfn == 'post':

            ## perform corrections
            if gdatfinl.typedata == 'inpt':
                if getattr(gdatfinl, 'boolcrex', False) or getattr(gdatfinl, 'boolcrin', False):

                    for gmod.namepara.genr.elemvarbhist in gdatfinl.liststrgvarbhist:
                        strgvarb = gmod.namepara.genr.elemvarbhist[0]

                        if gmod.namepara.genr.elemvarbhist[1].startswith('aerr') or len(gmod.namepara.genr.elemvarbhist[2]) > 0 and gmod.namepara.genr.elemvarbhist[2].startswith('aerr'):
                            continue
                        if gmod.namepara.genr.elemvarbhist[1] == 'spec' or gmod.namepara.genr.elemvarbhist[1] == 'deflprof' or gmod.namepara.genr.elemvarbhist[1] == 'specplot':
                            continue
                        if len(gmod.namepara.genr.elemvarbhist[2]) > 0 and (gmod.namepara.genr.elemvarbhist[2] == 'spec' or \
                                    gmod.namepara.genr.elemvarbhist[2] == 'deflprof' or gmod.namepara.genr.elemvarbhist[2] == 'specplot'):
                            continue
                        
                        ## internal correction
                        listhist = getattr(gdatfinl, 'list' + strgpdfn + strgvarb)
                        
                        for qq in gdatsimu.indxrefr:
                            l = int(gmod.namepara.genr.elemvarbhist[3][qq].split('pop')[1][0])
                            qq = int(gmod.namepara.genr.elemvarbhist[3][qq].split('pop')[2][0])
                            if gmod.namepara.genr.elemvarbhist[1][-4:] in gdatfinl.listnamerefr and \
                                    (len(gmod.namepara.genr.elemvarbhist[2]) == 0 or gmod.namepara.genr.elemvarbhist[2][-4:] in gdatfinl.listnamerefr):
                                listhistincr = listhist
                            else:
                                if gmod.namepara.genr.elemvarbhist[1][-4:] in gdatfinl.listnamerefr and len(gmod.namepara.genr.elemvarbhist[2]) > 0:
                                    listcmpltrue = np.stack(gdatfinl.numbbinsplot * \
                                                    [getattr(gdatsimu, 'listpostcmpl' + gmod.namepara.genr.elemvarbhist[2] + 'pop%dpop%d' % (l, qq))], 2)
                                    listfdistrue = np.stack(gdatfinl.numbbinsplot * \
                                                    [getattr(gdatsimu, 'listpostfdis' + gmod.namepara.genr.elemvarbhist[2] + 'pop%dpop%d' % (qq, l))], 2)
                                elif len(gmod.namepara.genr.elemvarbhist[2][:-4]) > 0 and gmod.namepara.genr.elemvarbhist[2][-4:] in gdatfinl.listnamerefr:
                                    listcmpltrue = np.stack(gdatfinl.numbbinsplot * \
                                                    [getattr(gdatsimu, 'listpostcmpl' + gmod.namepara.genr.elemvarbhist[1] + 'pop%dpop%d' % (l, qq))], 1)
                                    listfdistrue = np.stack(gdatfinl.numbbinsplot * \
                                                    [getattr(gdatsimu, 'listpostfdis' + gmod.namepara.genr.elemvarbhist[1] + 'pop%dpop%d' % (qq, l))], 1)
                                else:
                                    listcmpltrue = getattr(gdatsimu, 'listpostcmpl' + gmod.namepara.genr.elemvarbhist[3][qq])
                                    listfdistrue = getattr(gdatsimu, 'listpostfdis' + gmod.namepara.genr.elemvarbhist[3][qq])
                                if len(gmod.namepara.genr.elemvarbhist[2]) == 0:
                                    listcmplboot = np.empty((gdatfinl.numbsampboot, gdatfinl.numbbinsplot))
                                    listfdisboot = np.empty((gdatfinl.numbsampboot, gdatfinl.numbbinsplot))
                                    listhistboot = np.empty((gdatfinl.numbsampboot, gdatfinl.numbbinsplot))
                                    for k in gdatfinl.indxbinsplot:
                                        listcmplboot[:, k] = np.random.choice(listcmpltrue[:, k], size=gdatfinl.numbsampboot)
                                        listfdisboot[:, k] = np.random.choice(listfdistrue[:, k], size=gdatfinl.numbsampboot)
                                        listhistboot[:, k] = np.random.choice(listhist[:, k], size=gdatfinl.numbsampboot)
                                else:
                                    listcmplboot = np.empty((gdatfinl.numbsampboot, gdatfinl.numbbinsplot, gdatfinl.numbbinsplot))
                                    listfdisboot = np.empty((gdatfinl.numbsampboot, gdatfinl.numbbinsplot, gdatfinl.numbbinsplot))
                                    listhistboot = np.empty((gdatfinl.numbsampboot, gdatfinl.numbbinsplot, gdatfinl.numbbinsplot))
                                    for a in gdatfinl.indxbinsplot:
                                        for b in gdatfinl.indxbinsplot:
                                            listcmplboot[:, a, b] = np.random.choice(listcmpltrue[:, a, b], size=gdatfinl.numbsampboot)
                                            listfdisboot[:, a, b] = np.random.choice(listfdistrue[:, a, b], size=gdatfinl.numbsampboot)
                                            listhistboot[:, a, b] = np.random.choice(listhist[:, a, b], size=gdatfinl.numbsampboot)
                                indxbadd = np.where(listcmplboot == -1)
                                indxbaddzero = np.where(listcmplboot == 0.)
                                listhistincr = listhistboot / listcmplboot * (1. - listfdisboot)
                                listhistincr[indxbadd] = -1.5
                                listhistincr[indxbaddzero] = 1.5
                            
                            listgdatmodi[0].liststrgchan += ['incr' + gmod.namepara.genr.elemvarbhist[4][qq]]
                            setattr(gdatfinl, 'listpostincr' + gmod.namepara.genr.elemvarbhist[4][qq], listhistincr)
                        
                            ## external correction
                            for q in gdatfinl.indxrefr:
                                nametemp = gmod.namepara.genr.elemvarbhist[1] 
                                if len(gmod.namepara.genr.elemvarbhist[2]) > 0:
                                    nametemp += gmod.namepara.genr.elemvarbhist[2]
                                nametemp += 'pop%dpop%dpop%d' % (q, qq, l)
                                crexhist = getattr(gdatfinl, 'crex' + nametemp)
                                if crexhist is not None:
                                    
                                    listhistexcr = listhistincr * crexhist 
                                    
                                    if crexhist.ndim == 1 and listhistincr.ndim == 3:
                                        raise Exception('')
                                    
                                    listgdatmodi[0].liststrgchan += ['excr' + nametemp]
                                    setattr(gdatfinl, 'listpostexcr' + nametemp, listhistexcr)
                            
        # compute credible intervals
        if gdatfinl.typeverb > 0:
            print('Computing credible intervals...')
            timeinit = gdatfinl.functime()
        liststrgvarbhist = getattr(gdatfinl, 'liststrgvarbhist', [])
       
        for strgchan in _retr_posterior_summary_channels(gdatfinl, listgdatmodi[0], strgpdfn):
            
            if booltile:
                if strgchan in gdatfinl.liststrgvarbarryswep or strgchan in listgdatmodi[0].liststrgvarblistsamp:
                    continue
                if not (strgchan.startswith('hist') or strgchan.startswith('incr') or strgchan.startswith('excr')):
                    continue

            if gdatfinl.fitt.numbpopl > 0 and strgchan in [strgvarbhist[0] for strgvarbhist in liststrgvarbhist]:
                if 'spec' in strgchan:
                    continue
            if strgchan == 'spec':
                continue

            listtemp = getattr(gdatfinl, 'list' + strgpdfn + strgchan)
            
            if isinstance(listtemp, list):
            
                if booltile:
                    continue

                # ensure that transdimensional lists are not included
                if strgchan in gdatfinl.fitt.namepara.genrelemtotl or strgchan == 'indxelemfull':
                    continue

                pctltemp = []
                pmeatemp = []
                meditemp = []
                errrtemp = []
                stdvtemp = []
                numb = len(listtemp[0])
                
                for k in range(numb):
                    if isinstance(listtemp[0][k], list):
                        continue
                    shap = [gdatfinl.numbsamptotl] + list(listtemp[0][k].shape)
                    temp = np.zeros(shap)
                    for n in gdatfinl.indxsamptotl:
                        temp[n, ...] = listtemp[n][k]
                    
                    pctltempsing = tdpy.retr_pctlvarb(temp)
                    pmeatempsing = np.mean(temp, axis=0)
                    meditempsing = pctltempsing[0, ...]
                    errrtempsing = tdpy.retr_errrvarb(pctltempsing)
                    stdvtempsing = np.std(temp)
                    
                    pctltemp.append(pctltempsing)
                    pmeatemp.append(pmeatempsing)
                    meditemp.append(meditempsing)
                    errrtemp.append(errrtempsing)
                    stdvtemp.append(stdvtempsing)
            else:
                # this is needed for finding posterior moments of features of associated reference elements
                if 'asscref' in strgchan:
                    if listtemp.ndim != 2:
                        raise Exception('')
                    pmeatemp = np.zeros(listtemp.shape[1])
                    pctltemp = np.zeros([3] + [listtemp.shape[1]])
                    # 2D shape is validated by the ndim check above.
                    for k in range(listtemp.shape[1]):
                        indxassc = np.where(np.isfinite(listtemp[:, k]))[0]
                        if indxassc.size > 0:
                            pctltemp[:, k] = tdpy.retr_pctlvarb(listtemp[indxassc, k])
                            pmeatemp[k] = np.mean(listtemp[indxassc, k])
                else:
                    pctltemp = tdpy.retr_pctlvarb(listtemp)
                    pmeatemp = np.mean(listtemp, axis=0)
                
                errrtemp = tdpy.retr_errrvarb(pctltemp)
                stdvtemp = np.std(pctltemp, axis=0)
                meditemp = pctltemp[0, ...]
                
                if not hasattr(gdatfinl, 'listnamevarbcpct') or gdatfinl.listnamevarbcpct is None:
                    gdatfinl.listnamevarbcpct = []
                if strgchan in gdatfinl.listnamevarbcpct:
                    cpcttemp = np.empty([gdatfinl.numbsampcpct] + [3] + list(listtemp.shape[1:]))
                    for n in gdatfinl.indxsampcpct:
                        cpcttemp[n, ...] = tdpy.retr_pctlvarb(listtemp[:n+1, ...])
            
            setattr(gdatfinl, 'pctl' + strgpdfn + strgchan, pctltemp)
            setattr(gdatfinl, 'medi' + strgpdfn + strgchan, meditemp)
            setattr(gdatfinl, 'pmea' + strgpdfn + strgchan, pmeatemp)
            setattr(gdatfinl, 'errr' + strgpdfn + strgchan, errrtemp)
            setattr(gdatfinl, 'stdv' + strgpdfn + strgchan, stdvtemp)
            if strgchan in gdatfinl.listnamevarbcpct:
                setattr(gdatfinl, 'cpct' + strgpdfn + strgchan, cpcttemp)
        
        if not booltile:
            pmeaname = 'pmea' + strgpdfn + 'lliktotl'
            stdvname = 'stdv' + strgpdfn + 'lliktotl'
            if hasattr(gdatfinl, pmeaname):
                pmealliktotl = getattr(gdatfinl, pmeaname)
            else:
                pmealliktotl = np.mean(listlliktotl)
                setattr(gdatfinl, pmeaname, pmealliktotl)
            if hasattr(gdatfinl, stdvname):
                stdvlliktotl = getattr(gdatfinl, stdvname)
            else:
                stdvlliktotl = np.std(listlliktotl)
                setattr(gdatfinl, stdvname, stdvlliktotl)
            if stdvlliktotl == 0.:
                stdvlliktotl = 1.
            minmlliktotl = np.amin(listlliktotl)
            maxmlliktotl = np.amax(listlliktotl)
            skewlliktotl = np.mean(((listlliktotl - pmealliktotl) / stdvlliktotl)**3)
            kurtlliktotl = np.mean(((listlliktotl - pmealliktotl) / stdvlliktotl)**4)
            setattr(gdatfinl, 'minm' + strgpdfn + 'lliktotl', minmlliktotl)
            setattr(gdatfinl, 'maxm' + strgpdfn + 'lliktotl', maxmlliktotl)
            setattr(gdatfinl, 'skew' + strgpdfn + 'lliktotl', skewlliktotl)
            setattr(gdatfinl, 'kurt' + strgpdfn + 'lliktotl', kurtlliktotl)

            if strgpdfn == 'post':
                infopost = retr_infofromlevi(pmealliktotl, levipost)
                setattr(gdatfinl, strgpdfn + 'infopost', infopost)
            if strgpdfn == 'post' and gdatfinl.checprio:
                leviprio = getattr(gdatprio, 'prioleviprio')
                infoprio = retr_infofromlevi(pmealliktotl, leviprio)
                setattr(gdatfinl, strgpdfn + 'infoprio', infoprio)
            
            bcom = maxmlliktotl - pmealliktotl
            setattr(gdatfinl, strgpdfn + 'bcom', bcom)
        
        listnametemp = ['lliktotl']
        gmod = gdatfinl.fitt
        if gmod.numbpopl > 0:
            listnametemp += ['lpripena']

        for namevarbscal in listnametemp:
            listtemp = getattr(gdatfinl, 'list' + strgpdfn + namevarbscal)
            minm = np.amin(listtemp)
            maxm = np.amax(listtemp)
            setattr(gdatfinl, 'minm' + namevarbscal, minm)
            setattr(gdatfinl, 'maxm' + namevarbscal, maxm)
            setattr(gdatfinl, 'scal' + namevarbscal, 'self')
            setp_varb(gdat, namevarbscal)
        
        if gdatfinl.checprio:
            fittindxpopl = gdatfinl.fitt.indxpopl if hasattr(gdatfinl.fitt, 'indxpopl') else []
            for strgvarb in gdatfinl.listnamevarbscal:
                setp_pdfnvarb(gdatfinl, strgpdfn, strgvarb, strgvarb)
            for l0 in fittindxpopl:
                for strgfeatfrst in gdatfinl.fitt.namepara.genrelem[l0]:
                    if strgfeatfrst == 'spec' or strgfeatfrst == 'deflprof' or strgfeatfrst == 'specplot':
                        continue
                    setp_pdfnvarb(gdatfinl, strgpdfn, strgfeatfrst, 'hist' + strgfeatfrst + 'pop%d' % l0)
                    for strgfeatseco in gdatfinl.fitt.namepara.genrelem[l0]:
                        if strgfeatseco == 'spec' or strgfeatseco == 'deflprof' or strgfeatseco == 'specplot':
                            continue
                        
                        if not checstrgfeat(strgfeatfrst, strgfeatseco):
                            continue
                                    
                        setp_pdfnvarb(gdatfinl, strgpdfn, strgfeatfrst, 'hist' + strgfeatfrst + strgfeatseco + 'pop%d' % l0, nameseco=strgfeatseco)

            # calculate information gain
            if strgpdfn == 'post':
                for namevarbscal in gdatfinl.listnamevarbscal:
                    setp_info(gdatfinl, gdatprio, namevarbscal, namevarbscal)
                for l0 in fittindxpopl:
                    for strgfeatfrst in gdatfinl.fitt.namepara.genrelem[l0]:
                        if strgfeatfrst == 'spec' or strgfeatfrst == 'deflprof' or strgfeatfrst == 'specplot':
                            continue
                        setp_info(gdatfinl, gdatprio, strgfeatfrst, 'hist' + strgfeatfrst + 'pop%d' % l0)
                        for strgfeatseco in gdatfinl.fitt.namepara.genrelem[l0]:
                            if strgfeatseco == 'spec' or strgfeatseco == 'deflprof' or strgfeatseco == 'specplot':
                                continue
                            
                            if not checstrgfeat(strgfeatfrst, strgfeatseco):
                                continue
                                    
                            setp_info(gdatfinl, gdatprio, strgfeatfrst, 'hist' + strgfeatfrst + strgfeatseco + 'pop%d' % l0, nameseco=strgfeatseco)

        if gdatfinl.typeverb > 0:
            timefinl = gdatfinl.functime()
            print('Done in %.3g seconds.' % (timefinl - timeinit))
        
        # flatten the np.arrays which have been collected at each sweep
        #setattr(gdat, 'list' + strgpdfn + strgpdfntemp + 'flat', getattr(gdat, 'list' + strgpdfn + strgpdfntemp + 'totl').flatten())
        if not booltile:
            # memory usage
            listmemoresi = getattr(gdatfinl, 'list' + strgpdfn + 'memoresi')
            listmemoresi = np.mean(listmemoresi, axis=1).reshape(
                gdatfinl.numbproc, gdatfinl.numbswep
            )
            gdatfinl.meanmemoresi = np.mean(listmemoresi, axis=0)
            gdatfinl.derimemoresi = (gdatfinl.meanmemoresi[-1] - gdatfinl.meanmemoresi[0]) / gdatfinl.numbswep

            if not hasattr(gdatfinl, 'timerealtotl'):
                gdatfinl.timerealtotl = 0.
            else:
                gdatfinl.timerealtotl = time.time() - gdatfinl.timerealtotl
            if not hasattr(gdatfinl, 'timeproctotl'):
                gdatfinl.timeproctotl = 0.
            else:
                gdatfinl.timeproctotl = time.process_time() - gdatfinl.timeproctotl
            gdatfinl.timeproctotlswep = gdatfinl.timeproctotl / gdatfinl.numbswep
            
            if gdatfinl.timeatcrcntpmaxm == 0.:
                gdatfinl.timeprocnorm = 0.
            else:
                gdatfinl.timeprocnorm = gdatfinl.timeproctotlswep / gdatfinl.timeatcrcntpmaxm
   
        # write the final gdat object
        path = gdatfinl.pathoutpcnfg + 'gdatfinl' + strgpdfn

        if gdatfinl.typeverb > 0:
            print('Writing gdatfinl to %s...' % path)
        writfile(gdatfinl, path) 
       
        filestat = open_narr(gdatfinl.pathoutpcnfg + 'stat.txt', 'a')
        filestat.write('gdatfinl%s written.\n' % strgpdfn)
        filestat.close()
   
        if not booltile:
            if gdatfinl.typeverb > 0:
                for k in gdatfinl.indxproc:
                    print('Process %d has been completed in %d real seconds, %d CPU seconds.' % (k, gdatfinl.timereal[k], gdatfinl.timeproc[k]))
                print('Parent process has run in %d real seconds, %d CPU seconds.' % (gdatfinl.timerealtotl, gdatfinl.timeproctotl))
    
    print('Preparing plotting context (paths, folder lists, and compatibility defaults for reconstructed final states)...')
    gdatfinl.strgpdfn = 'post'
    gdatfinl.pathplotcnfg = retr_pathplotcnfg(gdatfinl.pathbase, gdatfinl.strgcnfg)
    if not hasattr(gdatfinl, 'liststrgpdfn') or gdatfinl.liststrgpdfn is None:
        gdatfinl.liststrgpdfn = [strgpdfn]
    if not hasattr(gdatfinl, 'liststrgfoldfram') or gdatfinl.liststrgfoldfram is None:
        gdatfinl.liststrgfoldfram = []
    if not hasattr(gdatfinl, 'liststrgfoldfinl') or gdatfinl.liststrgfoldfinl is None:
        gdatfinl.liststrgfoldfinl = ['diag/', 'lpac/', 'varbscal/', 'cond/']
    if not hasattr(gdatfinl, 'liststrgfoldanim') or gdatfinl.liststrgfoldanim is None:
        gdatfinl.liststrgfoldanim = []
    if not hasattr(gdatfinl, 'liststrgfoldinit') or gdatfinl.liststrgfoldinit is None:
        gdatfinl.liststrgfoldinit = []
    if not hasattr(gdatfinl, 'plotsize'):
        gdatfinl.plotsize = 6.
    if not hasattr(gdatfinl, 'frambndrmodl'):
        gdatfinl.frambndrmodl = 1.
    if not hasattr(gdatfinl, 'frambndrdata'):
        gdatfinl.frambndrdata = 1.
    if not hasattr(gdatfinl, 'alphbndr'):
        gdatfinl.alphbndr = 0.25
    if not hasattr(gdatfinl, 'minmxpos'):
        gdatfinl.minmxpos = -1.
    if not hasattr(gdatfinl, 'maxmxpos'):
        gdatfinl.maxmxpos = 1.
    if not hasattr(gdatfinl, 'minmypos'):
        gdatfinl.minmypos = -1.
    if not hasattr(gdatfinl, 'maxmypos'):
        gdatfinl.maxmypos = 1.
    if not hasattr(gdatfinl, 'anglfact'):
        gdatfinl.anglfact = 1.
    if not hasattr(gdatfinl, 'indxenerplot'):
        gdatfinl.indxenerplot = np.copy(gdatfinl.indxener)
    if not hasattr(gdatfinl, 'indxdqltplot'):
        gdatfinl.indxdqltplot = np.arange(0, dtype=int)
    if not hasattr(gdatfinl, 'boolmakeframcent'):
        gdatfinl.boolmakeframcent = True
    if not hasattr(gdatfinl, 'boolplotelem'):
        gdatfinl.boolplotelem = False
    if not hasattr(gdatfinl, 'indxrefr'):
        gdatfinl.indxrefr = np.arange(0, dtype=int)
    if not hasattr(gdatfinl, 'refr'):
        gdatfinl.refr = tdpy.gdatstrt()
    if not hasattr(gdatfinl.refr, 'colr'):
        gdatfinl.refr.colr = 'r'
    if not hasattr(gdatfinl.refr, 'numbelem'):
        gdatfinl.refr.numbelem = np.array([])
    numbrefr = len(gdatfinl.indxrefr)
    if not hasattr(gdatfinl.refr, 'lablelem') or len(gdatfinl.refr.lablelem) < numbrefr:
        gdatfinl.refr.lablelem = ['True'] * numbrefr
    if not hasattr(gdatfinl.refr, 'colrelem') or len(gdatfinl.refr.colrelem) < numbrefr:
        gdatfinl.refr.colrelem = ['darkgreen'] * numbrefr
    if not hasattr(gdatfinl.refr, 'listmrkr'):
        gdatfinl.refr.listmrkr = []
    if not hasattr(gdatfinl.refr, 'listmrkrhits'):
        gdatfinl.refr.listmrkrhits = []
    if not hasattr(gdatfinl.refr, 'listmrkrmiss') or len(gdatfinl.refr.listmrkrmiss) < numbrefr:
        gdatfinl.refr.listmrkrmiss = ['x'] * numbrefr
    if not hasattr(gdatfinl.refr, 'lablhits') or len(gdatfinl.refr.lablhits) < numbrefr:
        gdatfinl.refr.lablhits = ['Matched truth'] * numbrefr
    if not hasattr(gdatfinl.refr, 'lablmiss') or len(gdatfinl.refr.lablmiss) < numbrefr:
        gdatfinl.refr.lablmiss = ['Missed truth'] * numbrefr
    if not hasattr(gdatfinl, 'true'):
        gdatfinl.true = tdpy.gdatstrt()
    if not hasattr(gdatfinl.true, 'lpritotl'):
        gdatfinl.true.lpritotl = 0.
    if not hasattr(gdatfinl.true, 'lliktotl'):
        gdatfinl.true.lliktotl = 0.
    if not hasattr(gdatfinl, 'minmpara'):
        gdatfinl.minmpara = tdpy.gdatstrt()
    if not hasattr(gdatfinl, 'maxmpara'):
        gdatfinl.maxmpara = tdpy.gdatstrt()
    if not hasattr(gdatfinl, 'limtydathistfeat'):
        gdatfinl.limtydathistfeat = [0.5, 100.]
    listcntpmodlfinl = getattr(gdatfinl, 'list' + strgpdfn + 'cntpmodl', None)
    if listcntpmodlfinl is not None and np.size(listcntpmodlfinl) > 0 and \
            (not hasattr(gdatfinl.minmpara, 'cntpmodl') or not hasattr(gdatfinl.maxmpara, 'cntpmodl')):
        minmcntp = float(np.min(listcntpmodlfinl))
        maxmcntp = float(np.max(listcntpmodlfinl))
        if maxmcntp <= minmcntp:
            maxmcntp = minmcntp + 1.
        gdatfinl.minmpara.cntpmodl = max(minmcntp, 1e-12)
        gdatfinl.maxmpara.cntpmodl = max(maxmcntp, gdatfinl.minmpara.cntpmodl * 10.)
    if not hasattr(gdatfinl.fitt, 'labltotlpara'):
        gdatfinl.fitt.labltotlpara = tdpy.gdatstrt()
    if not hasattr(gdatfinl.fitt.labltotlpara, 'xpospop0'):
        gdatfinl.fitt.labltotlpara.xpospop0 = r'$x$'
    if not hasattr(gdatfinl.fitt.labltotlpara, 'ypospop0'):
        gdatfinl.fitt.labltotlpara.ypospop0 = r'$y$'
    if not hasattr(gdatfinl.fitt, 'namepara'):
        gdatfinl.fitt.namepara = tdpy.gdatstrt()
    if not hasattr(gdatfinl.fitt, 'listnameecomtotl'):
        gdatfinl.fitt.listnameecomtotl = []
    if not hasattr(gdatfinl.fitt, 'boolbfun'):
        gdatfinl.fitt.boolbfun = False
    if not hasattr(gdatfinl.fitt, 'indxback'):
        gdatfinl.fitt.indxback = np.arange(0, dtype=int)
    if not hasattr(gdatfinl.fitt, 'listnamediff'):
        gdatfinl.fitt.listnamediff = []
    if not hasattr(gdatfinl.fitt, 'boolcalcerrr'):
        gdatfinl.fitt.boolcalcerrr = np.array([], dtype=bool)
    if not hasattr(gdatfinl.fitt.namepara, 'scal'):
        gdatfinl.fitt.namepara.scal = []
    if not hasattr(gdatfinl.fitt.namepara, 'genrbase'):
        gdatfinl.fitt.namepara.genrbase = []
    if not hasattr(gdatfinl.fitt.labltotlpara, 'genr'):
        gdatfinl.fitt.labltotlpara.genr = tdpy.gdatstrt()
    elif isinstance(gdatfinl.fitt.labltotlpara.genr, (np.ndarray, list, tuple)):
        gdatfinl.fitt.labltotlpara.genr = tdpy.gdatstrt()
    if not hasattr(gdatfinl.fitt.labltotlpara.genr, 'basetotl'):
        numbbase = getattr(gdatfinl.fitt, 'numbparagenrbase', 0)
        gdatfinl.fitt.labltotlpara.genr.basetotl = ['base%04d' % k for k in range(numbbase)]
    if not hasattr(gdatfinl.fitt, 'corrparagenrscalbase'):
        numbbase = getattr(gdatfinl.fitt, 'numbparagenrbase', 0)
        gdatfinl.fitt.corrparagenrscalbase = np.zeros(numbbase)
    namecntpdata = 'pmea' + strgpdfn + 'cntpdata'
    namecntpmodl = 'pmea' + strgpdfn + 'cntpmodl'
    namecntpresi = 'pmea' + strgpdfn + 'cntpresi'
    _set_posterior_median_count_maps(gdatfinl, strgpdfn)
    if not hasattr(gdatfinl, namecntpresi) and hasattr(gdatfinl, namecntpdata) and hasattr(gdatfinl, namecntpmodl):
        setattr(gdatfinl, namecntpresi, getattr(gdatfinl, namecntpdata) - getattr(gdatfinl, namecntpmodl))
    if not hasattr(gdatfinl, 'indxtermlacp') or gdatfinl.indxtermlacp is None:
        gdatfinl.indxtermlacp = np.arange(0, dtype=int)
    if not hasattr(gdatfinl, 'listnametermlacp') or gdatfinl.listnametermlacp is None:
        gdatfinl.listnametermlacp = []
    if not hasattr(gdatfinl, 'listlabltermlacp') or gdatfinl.listlabltermlacp is None:
        gdatfinl.listlabltermlacp = []
    make_fold(gdatfinl)

    print('Checking whether final post-processing plots already exist for this run...')
    booltemp = chec_statfile(pathbase, strgcnfgfinl, 'plotfinl')
    boolplotready = _has_final_plot_outputs(gdatfinl, strgpdfn)
    if booltemp and boolplotready and not forcplot:
        print('Final plot marker and plot files are present; skipping plot regeneration.')
    else:
        if booltemp and not boolplotready:
            print('Final plot marker exists but no plot files were found; regenerating plots.')
        if forcplot:
            print('Plot regeneration was forced; rebuilding final plots.')

        if strgpdfn == 'post' and gdatfinl.checprio:
            path = pathoutpcnfg + 'gdatfinlprio'
            gdatprio = readfile(path)
        else:
            gdatprio = None

        if (gdatfinl.boolmakeplot and getattr(gdatfinl, 'boolmakeplotfinl' + strgpdfn, True)) or forcplot:
            plot_finl(gdatfinl, gdatprio=gdatprio, strgpdfn=strgpdfn, gdatsimu=gdatsimu, booltile=booltile)
            try:
                _plot_finl_lpdf_fallback(gdatfinl, strgpdfn)
            except Exception as excp:
                print('Warning: could not generate fallback prior/likelihood final plots: %s' % str(excp))
            filestat = open_narr(gdatfinl.pathoutpcnfg + 'stat.txt', 'a')
            filestat.write('plotfinl%s written.\n' % strgpdfn)
            filestat.close()

    _remove_empty_directories(gdatfinl.pathplotcnfg)


def retr_listgdat(liststrgcnfg, typegdat='finlpost'):
   
    listgdat = []
    for strgcnfg in liststrgcnfg:
        pathoutpcnfg = retr_pathoutpcnfg(pathbase, strgcnfg)
        path = pathoutpcnfg + 'gdat%s' % typegdat
        listgdat.append(readfile(path))

    return listgdat


def _has_final_plot_outputs(gdat, strgpdfn):

    pathplotfinl = getattr(gdat, 'path' + strgpdfn + 'finl', None)
    if pathplotfinl is None:
        return False
    pathplotfinl = os.path.normpath(pathplotfinl)
    if not os.path.isdir(pathplotfinl):
        return False
    typefileplot = getattr(gdat, 'typefileplot', 'pdf')
    patt = os.path.join(pathplotfinl, '**', '*.' + typefileplot)
    listfile = glob.glob(patt, recursive=True)
    if len(listfile) == 0:
        return False

    # Treat likelihood/prior summaries as required core finl products.
    for name in ['lliktotl', 'lpritotl']:
        pattcore = os.path.join(pathplotfinl, '**', '*' + name + '*.' + typefileplot)
        if len(glob.glob(pattcore, recursive=True)) == 0:
            return False

    return True


def _plot_finl_lpdf_fallback(gdat, strgpdfn):

    if not hasattr(gdat, 'true') or gdat.true is None:
        gdat.true = tdpy.gdatstrt()
    if not hasattr(gdat, 'refr') or gdat.refr is None:
        gdat.refr = tdpy.gdatstrt()
    if not hasattr(gdat.refr, 'colr'):
        gdat.refr.colr = 'r'

    pathfinl = getattr(gdat, 'path' + strgpdfn + 'finl', None)
    if pathfinl is None:
        return

    _plot_mcmc_log_probabilities(gdat, strgpdfn)
    _plot_mcmc_likelihood_changes(gdat, strgpdfn)
    _plot_mcmc_proposal_likelihood_changes(gdat, strgpdfn)
    _plot_element_likelihood_differences(gdat, strgpdfn)

    for strgpdfntemp in ['lpritotl', 'lliktotl', 'lpostotl']:
        listname = 'list' + strgpdfn + strgpdfntemp
        if not hasattr(gdat, listname):
            continue
        varb = np.asarray(getattr(gdat, listname)).flatten()
        if varb.size == 0:
            continue
        if strgpdfntemp == 'lpritotl':
            labl = r'$\ln P(M)$'
        elif strgpdfntemp == 'lliktotl':
            labl = r'$\ln P(D|M)$'
        else:
            labl = r'$\ln P(M|D)$'
        path = pathfinl + strgpdfntemp
        typefileplot = getattr(gdat, 'typefileplot', 'png')
        _PCATMCMCCompat.plot_hist(path + '_hist', varb, labl, typefileplot=typefileplot)
        listvarbdraw = []
        listlabldraw = []
        listcolrdraw = []
        if hasattr(gdat, 'typedata') and gdat.typedata == 'simu' and hasattr(gdat.true, strgpdfntemp):
            listvarbdraw += [getattr(gdat.true, strgpdfntemp)]
            listlabldraw += ['True model']
            listcolrdraw += [gdat.refr.colr]
        _PCATMCMCCompat.plot_trac(path + '_trac', varb, labl, listvarbdraw=listvarbdraw,
                      listlabldraw=listlabldraw, listcolrdraw=listcolrdraw, typefileplot=typefileplot)


def _has_init_plot_outputs(gdat):

    pathplotinit = getattr(gdat, 'pathinit', None)
    if pathplotinit is None:
        return False
    pathplotinit = os.path.normpath(pathplotinit)
    if not os.path.isdir(pathplotinit):
        return False
    typefileplot = getattr(gdat, 'typefileplot', 'png')
    patt = os.path.join(pathplotinit, '**', '*.' + typefileplot)
    listfile = glob.glob(patt, recursive=True)
    return len(listfile) > 0


def should_make_animation_frames(gdat):
    """Return whether per-sweep frame plots are required for an animation."""
    return bool(getattr(gdat, 'makeanim', False)) and bool(getattr(gdat, 'boolmakeplotfram', False))


def make_fold(gdat):

    gdat.liststrgphas = ['fram', 'finl', 'anim']
        
    for strgpdfn in gdat.liststrgpdfn:
        setattr(gdat, 'path' + strgpdfn, gdat.pathplotcnfg + strgpdfn + '/') 
        path = getattr(gdat, 'path' + strgpdfn)

        for nameseco in ['finl', 'fram', 'anim', 'opti']:
            setattr(gdat, 'path' + strgpdfn + nameseco, path + nameseco + '/')
        
        for nameseco in ['diag', 'lpac', 'varbscal', 'cond']:
            setattr(gdat, 'path' + strgpdfn + 'finl' + nameseco, path + 'finl/' + nameseco + '/')
        
        for n in gdat.indxproptype:
            setattr(gdat, 'path' + strgpdfn + 'finl' + gdat.nameproptype[n], path + 'finl/lpac/' + gdat.nameproptype[n] + '/')

        for namethrd in ['hist', 'trac', 'join', 'cova']:
            setattr(gdat, 'path' + strgpdfn + 'finlvarbscal' + namethrd, path + 'finl/varbscal/' + namethrd + '/')
            
        for strgphas in gdat.liststrgphas + ['init']:
            liststrgfold = getattr(gdat, 'liststrgfold' + strgphas)
            for nameseco in liststrgfold:
                if strgphas == 'init':
                    if nameseco == 'assc' or nameseco.startswith('cmpl') or nameseco.startswith('fdis'):
                        continue
                    setattr(gdat, 'path' + strgphas + nameseco[:-1], gdat.pathplotcnfg + 'init/' + nameseco)
                else:
                    setattr(gdat, 'path' + strgpdfn + strgphas + nameseco[:-1], path + strgphas + '/' + nameseco)
    gdat.pathinfopriopost = gdat.pathplotcnfg + 'info_priopost/'
    # Backward-compatible alias used throughout legacy plotting code.
    gdat.pathinfo = gdat.pathinfopriopost
    
    ## make the directories 
    for attr, valu in gdat.__dict__.items():
        if attr.startswith('path'):
            # Only create optional folders when the run is configured to produce outputs there.
            if attr.startswith('pathinfo') and not getattr(gdat, 'checprio', False):
                continue
            if 'anim' in attr and not getattr(gdat, 'makeanim', False):
                continue
            if attr.startswith('pathinit') and not getattr(gdat, 'boolmakeplotinit', False):
                continue
            if 'fram' in attr and not should_make_animation_frames(gdat):
                continue
            if os.path.basename(os.path.dirname(os.path.normpath(valu))) == 'lpac' or os.path.basename(os.path.normpath(valu)) == 'lpac':
                continue
            if attr.endswith('opti') and not getattr(gdat, 'boolmakeplotopti', False):
                continue
            make_directory(valu)


make_cmap = tdpy.make_cmap
make_cmapdivg = tdpy.make_cmapdivg
retr_xposypos = tdpy.retr_xposypos


def setp_pdfnvarb(gdat, strgpdfn, name, namefull, nameseco=None):
    
    if listvarb.ndim == 1:
        shaptemp = [gdat.numbbinspdfn, 1]
    else:
        shaptemp = [gdat.numbbinspdfn] + list(listvarb.shape[1:])
    pdfn = np.empty(shaptemp)
    if listvarb.ndim == 1:
        binsvarb = getattr(gdat.blimpara, name)
        deltvarb = getattr(gdat, 'delt' + name)
        pdfn[:, 0] = np.histogram(listvarb, bins=blimvarb)[0].astype(float)
        pdfn[:, 0] /= np.sum(pdfn[:, 0])
        pdfn[:, 0] /= deltvarb
    else:
        binsvarb = np.linspace(0, gmod.maxmpara.numbelemtotl, 51)
        
    if listvarb.ndim == 2:
        for k in range(listvarb.shape[1]):
            pdfn[:, k] = np.histogram(listvarb[:, k], bins=blimvarb)[0].astype(float)
            pdfn[:, k] /= np.sum(pdfn[:, k])
        pdfn *= 50.
    if listvarb.ndim == 3:
        for k in range(listvarb.shape[1]):
            for m in range(listvarb.shape[2]):
                pdfn[:, k, m] = np.histogram(listvarb[:, k, m], bins=blimvarb)[0].astype(float)
                pdfn[:, k, m] /= np.sum(pdfn[:, k, m])
        pdfn *= 2500.
    pdfn[np.where(pdfn < 1e-50)[0]] = 1e-50
    
    setattr(gdat, 'pdfn' + strgpdfn + namefull, pdfn)


def setp_info(gdat, gdatprio, name, namefull, nameseco=None, namesecofull=None):
    
    listpost = getattr(gdat, 'listpost' + namefull)
    listprio = getattr(gdatprio, 'listprio' + namefull)
    pdfnpost = getattr(gdat, 'pdfnpost' + namefull)
    pdfnprio = getattr(gdatprio, 'pdfnprio' + namefull)
    if listpost.ndim == 3:
        infodens = np.empty((gdat.numbbinspdfn, listpost.shape[1], listpost.shape[2]))
        info = np.empty((listpost.shape[1], listpost.shape[2]))
        pvks = np.empty((listpost.shape[1], listpost.shape[2]))
    else:
        if listpost.ndim == 1:
            numbtemp = 1
        else:
            numbtemp = listpost.shape[1]
        infodens = np.empty((gdat.numbbinspdfn, numbtemp))
        info = np.empty(numbtemp)
        pvks = np.empty(numbtemp)
    if listpost.ndim == 1:
        listpost = listpost[:, None]
        listprio = listprio[:, None]
        deltvarb = getattr(gdat, 'delt' + name)
    else:
        if listpost.ndim == 2:
            deltvarb = 1. / 50
        else:
            deltvarb = 1. / 50**list2
    
    if listpost.ndim == 1 or listpost.ndim == 2:
        for k in range(listpost.shape[1]):
            infodens[:, k] = retr_infodens(pdfnpost[:, k], pdfnprio[:, k])
            info[k] = np.sum(infodens[:, k] * deltvarb)
            temp, pvks[k] = sp.stats.ks_2samp(listpost[:, k], listprio[:, k])
    if listpost.ndim == 3:
        for k in range(listpost.shape[1]):
            for m in range(listpost.shape[2]):
                infodens[:, k, m] = retr_infodens(pdfnpost[:, k, m], pdfnprio[:, k, m])
                info[k, m] = np.sum(infodens[:, k, m] * deltvarb)
                temp, pvks[k, m] = sp.stats.ks_2samp(listpost[:, k, m], listprio[:, k, m])
    
    setattr(gdat, 'pvks' + namefull, pvks)
    setattr(gdat, 'infodens' + namefull, infodens)
    setattr(gdat, 'info' + namefull, info)


# check the state file
def chec_statfile(pathbase, strgcnfg, strggdat, typeverb=1):

    dictstagelabl = {
        'gdatinit': 'initial run setup state',
        'gdatmodi': 'sampler worker state',
        'gdatfinlpost': 'final post-processing state',
        'gdatfinlprio': 'final prior-processing state',
        'plotfinl': 'final plot generation state',
        'animfinl': 'final animation generation state',
    }
    strgstage = dictstagelabl.get(strggdat, strggdat)
    
    if typeverb > 0:
        print('Checking whether %s has already completed for run "%s"...' % (strgstage, strgcnfg))
    
    pathoutpcnfg = retr_pathoutpcnfg(pathbase, strgcnfg)
    pathstat = pathoutpcnfg + 'stat.txt'
    
    # check the status file
    if not os.path.isfile(pathstat):
        if typeverb > 0:
            print('No run-state file exists yet at %s.' % pathstat)
            print('This usually means the run has not written any completion checkpoints yet.')
        return False

    # check the global object
    filestat = open_narr(pathstat, 'r')
    booltemp = False
    listlinesrch = [strggdat + ' written.\n']
    # Historical runs write post/prio-qualified gdatmodi markers.
    if strggdat == 'gdatmodi':
        listlinesrch += ['gdatmodipost written.\n', 'gdatmodiprio written.\n']
    for line in filestat:
        if line in listlinesrch:
            booltemp = True

    filestat.close()
    if not booltemp:
        if typeverb > 0:
            print('This stage is not marked complete yet in %s.' % pathstat)
        return False
    else:
        if typeverb > 0:
            print('This stage is already marked complete in %s.' % pathstat)
        return True


def retr_los3(dlos, xpos, ypos):

    dglc = np.sqrt(8.5e3**2 + dlos**2 - 2. * dlos * 8.5e3 * np.cos(ypos) * np.cos(xpos))
    thet = np.arccos(np.sin(ypos) * dlos / dglc)
    phii = np.arcsin(np.sqrt(np.cos(ypos)**2 * dlos**2 + 8.5e3**2 - 2 * dlos * np.cos(ypos) * 8.5e3) / dglc)
    
    return dglc, thet, phii


def retr_glc3(dglc, thet, phii):

    xpos = dglc * np.sin(thet) * np.cos(phii)
    ypos = dglc * np.sin(thet) * np.sin(phii)
    zpos = dglc * np.cos(thet)
    dlos = quadrature_components(zpos, xpos, 8.5e3 - ypos)
    xpos = np.arctan2(8.5e3 - ypos, xpos) - np.pi / 2
    ypos = np.arcsin(zpos / dlos)
   
    return dlos, xpos, ypos


def retr_lumipuls(geff, magf, per0):

    # Note: this is bolometric luminosity, whereas dictelem[l]['flux'] is differential (per unit energy); retr_flux()
    # treats it as if it were differential, an approximation adopted for the pulsar population model.
    lumi = 9.6e33 * (geff / 0.2) * (magf / 10**8.5)**2 * (3e-3 / per0)*4

    return lumi


def retr_lumi(gdat, flux, dlos, reds=None):

    lumi = flux * 4. * np.pi * dlos**2 * gdat.prsccmtr**2 / gdat.ergsgevv
    
    # redshift correction
    if reds is not None:
        lumi *= (1. + reds)**2

    return lumi


def retr_flux(gdat, lumi, dlos, reds=None):

    flux = lumi / 4. / np.pi / dlos**2 / gdat.prsccmtr**2 * gdat.ergsgevv
    
    # redshift correction (inverse of retr_lumi's (1. + reds)**2 factor)
    if reds is not None:
        flux /= (1. + reds)**2

    return flux


def retr_per1(per0, magf):

    per1 = 3.3e-20 * (magf / 10**8.5)**2 * (3e-3 / per0)

    return per1


def retr_arryfromlist(listtemp):
    
    shap = [len(listtemp)] + list(listtemp[0].shape)
    arry = np.empty(shap)
    for k in range(len(listtemp)):
        arry[k, ...] = listtemp[k]
    
    return arry


def draw_simulated_counts(expected_counts):
    """Draw once from a valid Poisson expectation, including legitimate zero maps."""

    rate = np.asarray(expected_counts, dtype=float)
    if not np.isfinite(rate).all() or np.any(rate < 0):
        raise ValueError("Simulated count expectations must be finite and nonnegative")
    return np.random.poisson(rate)


def proc_cntpdata(gdat):

    # exclude voxels with vanishing exposure
    ## data counts
    if gdat.typedata == 'inpt':
        gdat.cntpdata = retr_cntp(gdat, gdat.sbrtdata)
    
    # Keep an explicit variance map for Gaussian image likelihoods.
    if getattr(gdat, 'boolvaridatauser', hasattr(gdat, 'varidata')):
        rawvaridata = gdat.varidata
        if np.ma.is_masked(rawvaridata):
            raise ValueError('Explicit varidata must not contain masked values.')
        varidata = np.asarray(rawvaridata)
        if varidata.dtype.kind not in 'iuf':
            raise ValueError('Explicit varidata must be real numeric values.')
        if varidata.shape != gdat.cntpdata.shape:
            raise ValueError('Explicit varidata shape must match cntpdata.')
        varidata = np.asarray(varidata, dtype=float)
        if not np.isfinite(varidata).all() or np.any(varidata <= 0):
            raise ValueError('Explicit varidata must be finite and positive.')
        gdat.varidata = varidata
    else:
        gdat.varidata = np.maximum(gdat.cntpdata, 1.)

    # correct the likelihoods for the constant data dependent factorial
    gdat.llikoffs = -sp.special.gammaln(gdat.cntpdata + 1)

    ## spatial average
    gdat.sbrtdatamean, gdat.sbrtdatastdv = retr_spatmean(gdat, gdat.cntpdata, boolcntp=True)
    
    # data count limits
    minmcntpdata = np.amin(gdat.cntpdata)
    maxmcntpdata = np.amax(gdat.cntpdata)
    minm = minmcntpdata
    maxm = maxmcntpdata
    setp_varb(gdat, 'cntpdata', minm=minm, maxm=maxm, labl=['$C_{D}$', ''], scal='asnh', strgmodl='plot', cmap='Greys')
    
    maxm = maxmcntpdata
    minm = 1e-1 * minmcntpdata
    for strgmodl in gdat.liststrgmodl:
        gmod = getattr(gdat, strgmodl)
        setp_varb(gdat, 'cntpmodl', minm=minm, maxm=maxm, strgmodl=strgmodl, cmap='Greys')
    
    # residual limits
    maxm = np.ceil(maxmcntpdata * 0.1)
    minm = -np.ceil(maxmcntpdata * 0.1)
    setp_varb(gdat, 'cntpresi', minm=minm, maxm=maxm, labl=['$C_{R}$', ''], scal='asnh', strgmodl='plot')

    # 1-point function of the data counts
    for m in gdat.indxdqlt:
        if gdat.numbpixl > 1:
            for i in gdat.indxener: 
                histcntp = np.histogram(gdat.cntpdata[i, :, m], bins=gdat.blimpara.cntpdata)[0]
                setattr(gdat, 'histcntpdataen%02devt%d' % (i, m), histcntp)
        else:
            histcntp = np.histogram(gdat.cntpdata[:, 0, m], bins=gdat.blimpara.cntpdata)[0]
            setattr(gdat, 'histcntpdataevt%d' % m, histcntp)

    # obtain cartesian versions of the maps
    if gdat.typepixl == 'cart':
        ## data counts
        gdat.cntpdatacart = np.zeros((gdat.numbener, gdat.numbpixlcart, gdat.numbdqlt))
        gdat.cntpdatacart[:, gdat.indxpixlrofi, :] = gdat.cntpdata
        gdat.cntpdatacart = gdat.cntpdatacart.reshape((gdat.numbener, gdat.numbsidecart, gdat.numbsidecart, gdat.numbdqlt))
   

def retr_infodens(pdfnpost, pdfnprio):
    
    infodens = pdfnpost * np.log(pdfnpost / pdfnprio)

    return infodens


def retr_llik_unbd(gdat, strgmodl, cntpmodl):
    
    if gdat.liketype == 'pois':
        llik = np.exp(-(xpos - xpossamp)**2) + np.exp(-(yposgrid - ypossamp)**2)
    if gdat.liketype == 'gaus':
        llik = np.exp(-(xpos - xpossamp)**2) + np.exp(-(yposgrid - ypossamp)**2)
    
    return llik


def retr_llik_bind(gdat, strgmodl, cntpmodl):
   
    if gdat.liketype == 'pois':
        llik = poisson_log_likelihood(gdat.cntpdata, cntpmodl)
    if gdat.liketype == 'gaus':
        llik = -0.5 * (gdat.cntpdata - cntpmodl)**2 / gdat.varidata
     
    return llik


def retr_llik_eval(gdat, strgmodl, cntpmodl):
    '''Evaluate a configured likelihood callback or the built-in likelihood.'''

    retr_llik = getattr(gdat, 'retr_llik', None)
    if retr_llik is None:
        return retr_llik_bind(gdat, strgmodl, cntpmodl)
    return np.asarray(retr_llik(gdat, strgmodl, cntpmodl))


def retr_lpostotl(lpritotl, lliktotl, strgpdfn):
    '''Return the log target for prior or posterior sampling.'''

    if strgpdfn == 'prio':
        return lpritotl
    if strgpdfn == 'post':
        return lpritotl + lliktotl
    raise ValueError('Unknown target distribution %s.' % strgpdfn)


def retr_mapsgaus(gdat, xpos, ypos, spec, size, ellp, angl):
    
    rttrmatr = np.array([[np.cos(angl), -np.sin(angl)], [np.sin(angl), np.cos(angl)]])
    icovmatr = np.array([[1. / ((1. - ellp) * size)**2, 0.], [0., 1. / size**2]])

    posi = np.array([xposgrid - xpos, yposgrid - ypos])
    mapsgaus = flux * np.exp(-0.5 * np.sum(posi * tensordot(self.icovmatr, posi, (1,0)), 0)) / size**2 / (1. - ellp)
        
    return mapsgaus


def retr_sbrtsers(gdat, xposgrid, yposgrid, xpos, ypos, spec, size, ellp, angl, seri=np.array([4.])):
   
    xposrttr = (1. - ellp) * (np.cos(angl) * (xposgrid - xpos) - np.sin(angl) * (yposgrid - ypos))
    yposrttr = np.sin(angl) * (xposgrid - xpos) + np.cos(angl) * (yposgrid - ypos) 
    angl = retr_gang(xposrttr, yposrttr)
    
    # interpolate pixel-convolved Sersic surface brightness
    if gdat.typesers == 'intp':

        shapinpt = angl.shape 
        inpt = np.empty(list(shapinpt) + [3])
        inpt[..., 0] = angl
        inpt[..., 1] = size
        inpt[..., 2] = seri
        
        sbrtsers = spec[:, None, None] * sp.interpolate.interpn((gdat.blimpara.xpossers, gdat.blimpara.halfsers, gdat.blimpara.indxsers), gdat.sersprof, inpt)[None, :, None]
    
    # evaluate directly de Vaucouleurs
    if gdat.typesers == 'vauc':
        sbrtsers = spec[:, None, None] * retr_sbrtsersnorm(angl, size)[None, :, None]
    
    return sbrtsers


def retr_sbrtsersnorm(angl, halfsers, indxsers=4.):

    ## this approximation works for 0.5  < indx < 10
    factsers = 1.9992 * indxsers - 0.3271
    
    ## surface brightness profile at the half-light radius for a 1 erg cm^-2 s^-1 A^-1 source
    if indxsers == 4.:
        sbrthalf = 1. / 7.2 / np.pi / halfsers**2
    else:
        sbrthalf = 1. / 2. / np.pi / np.exp(factsers) * factsers**(2 * indxsers) / indxsers / sp.special.gamma(2. * indxsers) / halfsers**2
                
    ## surface brightness profile
    sbrtsers = sbrthalf * np.exp(-factsers * ((angl / halfsers)**(1. / indxsers) - 1.))
    
    return sbrtsers


def copytdgu(varb):
    
    if isinstance(varb, np.ndarray):
        return np.copy(varb)
    else:
        return deepcopy(varb)


def _retr_proposal_sweep_label(sweep, indxproptype, boolpropaccp, lablproptype):
    """Describe the proposal recorded for one zero-based sampler sweep."""
    listindx = np.asarray(indxproptype)
    if listindx.ndim > 1:
        listindx = listindx[:, 0]
    if listindx.size == 0:
        return 'Sweep %d' % (int(sweep) + 1)
    indx = min(max(int(sweep), 0), listindx.size - 1)
    indxpropt = int(listindx[indx])
    listlabl = list(lablproptype)
    if 0 <= indxpropt < len(listlabl):
        labl = str(listlabl[indxpropt])
    else:
        labl = 'Proposal %d' % indxpropt
    listaccp = np.asarray(boolpropaccp)
    if listaccp.ndim > 1:
        listaccp = listaccp[:, 0]
    strgaccp = 'accepted' if indx < listaccp.size and bool(listaccp[indx]) else 'rejected'
    return 'Sweep %d | %s | %s' % (int(sweep) + 1, labl, strgaccp)


def _write_proposal_activity_animation(indxproptype, boolpropaccp, lablproptype, pathout):
    """Animate cumulative proposal attempts and acceptances from a saved chain."""
    from PIL import Image, ImageDraw, ImageFont

    if indxproptype is None or boolpropaccp is None:
        return False
    listindx = np.asarray(indxproptype).reshape(-1).astype(int)
    listaccp = np.asarray(boolpropaccp).reshape(-1).astype(bool)
    numbmove = min(listindx.size, listaccp.size)
    if numbmove < 2:
        return False
    listindx = listindx[:numbmove]
    listaccp = listaccp[:numbmove]
    listlabl = [] if lablproptype is None else list(lablproptype)
    if not listlabl:
        return False
    valid = (listindx >= 0) & (listindx < len(listlabl))
    max_attempted = max(1, int(np.bincount(listindx[valid], minlength=len(listlabl)).max()))

    width = 960
    rowheight = 40
    top = 68
    height = top + rowheight * len(listlabl) + 20
    colors = [(42, 120, 190), (45, 155, 95), (210, 80, 75),
              (210, 155, 45), (135, 90, 175), (30, 150, 155)]
    font = ImageFont.load_default()
    listframe = []
    listindexframe = np.unique(np.linspace(0, numbmove - 1, min(numbmove, 40), dtype=int))
    for index in listindexframe:
        types = listindx[:index + 1]
        valid = (types >= 0) & (types < len(listlabl))
        attempted = np.bincount(types[valid], minlength=len(listlabl))
        accepted = np.bincount(types[valid & listaccp[:index + 1]], minlength=len(listlabl))
        image = Image.new('RGB', (width, height), (255, 255, 255))
        draw = ImageDraw.Draw(image)
        draw.text((14, 12), 'PCAT proposal activity', fill=(20, 20, 20), font=font)
        sweep_width = len(str(numbmove))
        draw.text(
            (14, 34),
            'Sweep %0*d of %0*d' % (sweep_width, index + 1, sweep_width, numbmove),
            fill=(50, 50, 50),
            font=font,
        )
        for indxpropt, labl in enumerate(listlabl):
            ypos = top + indxpropt * rowheight
            count = int(attempted[indxpropt])
            countaccp = int(accepted[indxpropt])
            barwidth = round(460. * count / max_attempted)
            accpwidth = round(460. * countaccp / max_attempted)
            draw.text((14, ypos + 8), str(labl), fill=(30, 30, 30), font=font)
            draw.rectangle((190, ypos + 4, 650, ypos + 28), fill=(232, 235, 239))
            if barwidth > 0:
                draw.rectangle(
                    (190, ypos + 4, 190 + barwidth, ypos + 28),
                    fill=(190, 195, 202),
                )
            if accpwidth > 0:
                draw.rectangle(
                    (190, ypos + 4, 190 + accpwidth, ypos + 28),
                    fill=colors[indxpropt % len(colors)],
                )
            rate = 100. * countaccp / count if count else 0.
            draw.text(
                (670, ypos + 8),
                '%*d/%*d accepted (%5.1f%%)' % (
                    sweep_width, countaccp, sweep_width, count, rate
                ),
                fill=(30, 30, 30),
                font=font,
            )
        listframe.append(image)

    make_directory(os.path.dirname(pathout))
    print('Writing to %s...' % pathout)
    listframe[0].save(pathout, save_all=True, append_images=listframe[1:], duration=200, loop=0)
    return True


def _proposal_model_array(gdat, state):
    """Return a display-ready model prediction for a proposal state."""
    if state is None or not hasattr(state, 'cntpmodl'):
        return None
    values = np.asarray(state.cntpmodl, dtype=float)
    if values.ndim == 3:
        if int(getattr(gdat, 'numbpixl', 0)) == 1 and int(getattr(gdat, 'numbener', 1)) > 1:
            values = values[:, 0, 0]
        else:
            values = values[0, :, 0]
    values = np.squeeze(values)
    if values.ndim == 1:
        numbside = int(getattr(gdat, 'numbsidecart', 0) or 0)
        if numbside > 1 and values.size == numbside ** 2:
            values = values.reshape((numbside, numbside))
    return values


def _proposal_data_array(gdat):
    """Return observed counts in the same display shape as proposal models."""

    values = np.asarray(getattr(gdat, 'cntpdata', np.ones(1)), dtype=float)
    if values.ndim == 3:
        if int(getattr(gdat, 'numbpixl', 0)) == 1 and int(getattr(gdat, 'numbener', 1)) > 1:
            values = values[:, 0, 0]
        else:
            values = values[0, :, 0]
    values = np.squeeze(values)
    if values.ndim == 1:
        numbside = int(getattr(gdat, 'numbsidecart', 0) or 0)
        if numbside > 1 and values.size == numbside ** 2:
            values = values.reshape((numbside, numbside))
    return values


def _align_proposal_model(values, data):
    """Match a proposal prediction to the displayed data shape when possible."""

    if values is None:
        return None
    values = np.asarray(values, dtype=float)
    if values.shape == data.shape:
        return values
    if values.size == data.size:
        return values.reshape(data.shape)
    return None


def _proposal_residual_limit(gdat, data):
    """Return one fixed residual-panel limit for all candidate frames in a run."""
    residual_limit = getattr(gdat, 'proposal_residual_limit', None)
    if residual_limit is not None:
        return float(residual_limit)

    variance = getattr(gdat, 'varidata', None)
    if variance is None:
        variance = np.maximum(data, 1.)
    else:
        variance = np.asarray(variance, dtype=float).squeeze()
        if variance.shape != data.shape:
            if variance.size == data.size:
                variance = variance.reshape(data.shape)
            else:
                variance = np.maximum(data, 1.)
    finite_variance = variance[finite_positive_mask(variance)]
    if finite_variance.size == 0:
        finite_variance = np.maximum(data[np.isfinite(data)], 1.)
    sigma = np.sqrt(finite_variance) if finite_variance.size else np.array([1.])
    finite_data = np.asarray(data)[np.isfinite(data)]
    data_scale = 1.2 * float(np.max(np.abs(finite_data))) if finite_data.size else 1.
    residual_limit = max(1., data_scale, 5. * float(np.percentile(sigma, 99.5)))
    gdat.proposal_residual_limit = residual_limit
    return residual_limit


def _proposal_contour_levels(values):
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    if finite.size < 2 or finite.min() >= finite.max():
        return np.array([])
    return np.linspace(finite.min(), finite.max(), 5)[1:-1]


def _proposal_center(values):
    """Return a model-weighted pixel center or the maximum bin for a series."""

    values = np.asarray(values, dtype=float)
    if values.ndim == 1:
        finite = np.isfinite(values)
        if not finite.any():
            return None
        index = int(np.nanargmax(values))
        return float(index), float(values[index])
    weights = np.where(np.isfinite(values), np.maximum(values, 0.), 0.)
    total = weights.sum()
    if total <= 0.:
        return None
    ycoord, xcoord = np.indices(values.shape)
    return float((xcoord * weights).sum() / total), float((ycoord * weights).sum() / total)


def _draw_proposal_data_panel(axis, data, current_model, candidate_model, valid, data_limit):
    """Show observed data with both model states and their proposed movement."""

    current_color = '#0072B2'
    candidate_color = '#A51C30'
    axis.set_title('Observed data and model states', fontsize=9)
    axis.grid(False)
    if data.ndim == 2:
        axis.imshow(data, origin='lower', cmap='gray_r', vmin=0., vmax=data_limit,
                    interpolation='nearest')
        axis.set_xlabel('Pixel x')
        axis.set_ylabel('Pixel y')
        for model, color in ((current_model, current_color), (candidate_model, candidate_color)):
            if model is not None:
                levels = _proposal_contour_levels(model)
                if levels.size:
                    axis.contour(model, levels=levels, colors=[color], origin='lower', linewidths=1.0)
        current_center = _proposal_center(current_model) if current_model is not None else None
        candidate_center = _proposal_center(candidate_model) if candidate_model is not None else None
        if current_center is not None:
            axis.scatter(*current_center, s=30, marker='o', facecolor=current_color,
                         edgecolor='white', linewidth=0.6, zorder=4)
        if candidate_center is not None:
            axis.scatter(*candidate_center, s=34, marker='X', facecolor=candidate_color,
                         edgecolor='white', linewidth=0.6, zorder=5)
        if current_center is not None and candidate_center is not None:
            axis.annotate('', xy=candidate_center, xytext=current_center,
                          arrowprops=dict(arrowstyle='->', color='black', lw=1.2))
        axis.set_aspect('equal')
    else:
        bins = np.arange(data.size)
        axis.plot(bins, data, color='black', marker='.', markersize=3,
              linestyle='none', label='Observed data')
        for model, color, label in (
            (current_model, current_color, 'Current model'),
            (candidate_model, candidate_color, 'Proposed model'),
        ):
            if model is not None:
                axis.plot(bins, model, color=color, lw=1.2, label=label)
        if current_model is not None and candidate_model is not None:
            current_bin = int(np.nanargmax(current_model))
            candidate_bin = int(np.nanargmax(candidate_model))
            axis.annotate('', xy=(candidate_bin, data_limit * 0.92),
                          xytext=(current_bin, data_limit * 0.92),
                          arrowprops=dict(arrowstyle='->', color='black', lw=1.2))
        axis.set_xlabel('Data bin')
        axis.set_ylabel('Observed counts')
        axis.set_ylim(0., data_limit)

    if data.ndim == 2:
        handles = [
            Line2D([0], [0], color=current_color, lw=1.2, marker='o', label='Current state'),
            Line2D([0], [0], color=candidate_color, lw=1.2, marker='X', label='Proposed state'),
        ]
        if current_model is not None and candidate_model is not None:
            handles.append(Line2D([0], [0], color='black', lw=1.2, marker='>', label='State move'))
        axis.legend(handles=handles, loc='upper right', frameon=True, fancybox=True,
                    framealpha=1.0, fontsize=8)
    else:
        axis.legend(loc='upper right', frameon=True, fancybox=True, framealpha=1.0, fontsize=8)
    if not valid:
        axis.text(0.02, 0.02, 'Proposed state outside prior support',
                  transform=axis.transAxes, ha='left', va='bottom', fontsize=8,
                  color=candidate_color)


def _draw_proposal_residual_panel(
    axis, data, current_model, candidate_model, valid, residual_limit
):
    """Compare current and proposed residuals in a shared panel."""

    current_color = '#0072B2'
    candidate_color = '#A51C30'
    current_residual = data - current_model if current_model is not None else None
    candidate_residual = data - candidate_model if candidate_model is not None else None
    axis.set_title('Residuals (data − model)', fontsize=9)
    axis.grid(False)

    if data.ndim == 2:
        residual = candidate_residual if candidate_residual is not None else current_residual
        if residual is None:
            residual = np.zeros_like(data)
        axis.imshow(residual, origin='lower', cmap='coolwarm',
                    vmin=-residual_limit, vmax=residual_limit,
                    interpolation='nearest')
        for values, color, style in (
            (current_residual, current_color, 'dashed'),
            (candidate_residual, candidate_color, 'solid'),
        ):
            if values is not None:
                levels = _proposal_contour_levels(values)
                if levels.size:
                    axis.contour(values, levels=levels, colors=[color], linestyles=style,
                                 origin='lower', linewidths=0.9)
        axis.set_xlabel('Pixel x')
        axis.set_ylabel('Pixel y')
        axis.set_aspect('equal')
    else:
        bins = np.arange(data.size)
        axis.axhline(0., color='black', lw=0.8, linestyle='dashed')
        if current_residual is not None:
            axis.plot(bins, current_residual, color=current_color, lw=1.0, label='Current residual')
        if candidate_residual is not None:
            axis.plot(bins, candidate_residual, color=candidate_color, lw=1.0,
                      label='Proposed residual')
        axis.set_xlabel('Data bin')
        axis.set_ylabel('Residual counts')
        axis.set_ylim(-residual_limit, residual_limit)
        axis.legend(loc='upper right', frameon=True, fancybox=True, framealpha=1.0, fontsize=8)

    if data.ndim == 2:
        handles = []
        if current_residual is not None:
            handles.append(Line2D([0], [0], color=current_color, lw=1.0, linestyle='dashed',
                                  label='Current residual'))
        if candidate_residual is not None:
            handles.append(Line2D([0], [0], color=candidate_color, lw=1.0,
                                  label='Proposed residual'))
        if handles:
            axis.legend(handles=handles, loc='upper right', frameon=True, fancybox=True,
                        framealpha=1.0, fontsize=8)
    if not valid:
        axis.text(0.02, 0.02, 'Candidate not evaluated', transform=axis.transAxes,
                  ha='left', va='bottom', fontsize=8)


def _write_proposal_candidate_frame(gdat, gdatmodi, accepted, pathout):
    """Plot data with overlaid current/proposed states beside their residuals."""
    current = gdatmodi.this
    candidate = gdatmodi.next
    valid = bool(getattr(current, 'boolpropfilt', False))
    data = _proposal_data_array(gdat)
    finite_data = data[np.isfinite(data)]
    data_limit = max(1., 1.2 * np.percentile(finite_data, 99.5)) if finite_data.size else 1.
    current_model = _align_proposal_model(_proposal_model_array(gdat, current), data)
    candidate_model = _align_proposal_model(_proposal_model_array(gdat, candidate), data) if valid else None
    residual_limit = _proposal_residual_limit(gdat, data)

    figure = plt.figure(figsize=(10.0, 4.8), facecolor='white')
    grid = figure.add_gridspec(1, 2, left=0.10, right=0.98, bottom=0.18, top=0.80, wspace=0.22)
    axis_data = figure.add_subplot(grid[0, 0])
    axis_residual = figure.add_subplot(grid[0, 1])
    _draw_proposal_data_panel(axis_data, data, current_model, candidate_model, valid, data_limit)
    _draw_proposal_residual_panel(
        axis_residual, data, current_model, candidate_model, valid, residual_limit
    )

    proposal_index = int(np.asarray(getattr(current, 'indxproptype', 0)).reshape(-1)[0])
    labels = [str(label) for label in getattr(gdat, 'lablproptype', [])]
    proposal_label = labels[proposal_index] if 0 <= proposal_index < len(labels) else 'Proposal %d' % proposal_index
    if proposal_index == 0:
        subtype = getattr(current, 'strgproposalsubtype', None)
        if subtype:
            proposal_label += ' (%s)' % subtype
    listlabel = list(labels)
    if labels:
        listlabel.extend(
            '%s (%s)' % (labels[0], subtype)
            for subtype in (
                'Gaussian random walk', 'Differential evolution',
                'Student-t(5)', 'Correlated Gaussian block',
            )
        )
    proposal_label = _pad_animation_text(
        proposal_label,
        max([len(label) for label in listlabel] + [len(proposal_label)]),
    )
    acceptance_probability = float(np.asarray(getattr(current, 'accpprob', [0.])).reshape(-1)[0])
    status = 'ACCEPTED' if accepted else 'REJECTED'
    status = _pad_animation_text(status, len('REJECTED'))
    color = '#1B7837' if accepted else '#A51C30'
    sweep = int(gdatmodi.cntrswep) + 1
    sweep_total = max(int(getattr(gdat, 'numbswep', sweep)), sweep)
    sweep = f'{sweep:0{len(str(sweep_total))}d}'
    figure.suptitle(
        'Sweep %s | %s | %s | acceptance probability %.3f' %
        (sweep, proposal_label, status, acceptance_probability),
        color=color,
        fontsize=9,
        fontweight='bold',
        fontfamily='monospace',
        ha='left',
        x=0.04,
        y=0.96,
    )
    current_log_posterior = float(getattr(current, 'lpostotl', np.nan))
    candidate_log_posterior = float(getattr(candidate, 'lpostotl', np.nan)) if valid else np.nan
    summary_values = [
        current_log_posterior,
        candidate_log_posterior,
        float(np.asarray(getattr(current, 'ltrp', [0.])).reshape(-1)[0]),
        float(np.asarray(getattr(current, 'ljcb', [0.])).reshape(-1)[0]),
    ]
    summary_values = [f'{value:.3e}'.rjust(11) for value in summary_values]
    figure.text(
        0.04,
        0.025,
        r'$\log \pi$: %s $\rightarrow$ %s   |   $\log q_r/q_f$: %s   |   $\log|J|$: %s' %
        tuple(summary_values),
        ha='left',
        fontfamily='monospace',
        fontsize=9,
    )
    pathout = os.fspath(pathout)
    make_directory(os.path.dirname(pathout))
    print('Writing to %s...' % pathout)
    tdpy.save_plot(figure, pathout, dpi=160, typeplotback=getattr(gdat, 'typeplotback', None))
    plt.close(figure)
    return pathout


def _replot_animation_frames(gdat, snapshots, strgpdfn):
    """Replay recorded models and catalogs without advancing the sampler."""
    from .plotting import animation_states

    context = deepcopy(gdat)
    context.boolplotelem = False
    context.lablsamp = getattr(context, 'lablsamp', 'Sample')
    recorded_states = animation_states(snapshots)
    histogram_maxima = {}
    for snapshot in recorded_states:
        for population, catalog in enumerate(snapshot.get('dictelem', [])):
            for feature in context.fitt.namepara.genrelem[population]:
                if feature not in catalog or not hasattr(context.blimpara, feature):
                    continue
                bins = getattr(context.blimpara, feature)
                counts = np.histogram(catalog[feature], bins=bins)[0]
                key = (population, feature)
                histogram_maxima[key] = max(histogram_maxima.get(key, 0), int(counts.max()))
    for snapshot in recorded_states:
        worker = tdpy.gdatstrt()
        worker.cntrswep = snapshot['cntrswep']
        worker.this = tdpy.gdatstrt()
        for name, value in snapshot.items():
            setattr(worker.this, name, value)
        context.fitt.this = worker.this
        worker.this.llik = retr_llik_bind(context, 'fitt', snapshot['cntpmodl'])
        for energy in context.indxener:
            for quality in context.indxdqlt:
                if context.numbpixl > 1:
                    for variable in ('cntpdata', 'cntpmodl', 'cntpresi', 'llik'):
                        plot_genemaps(context, worker, 'this', 'fitt', strgpdfn, variable,
                                      energy, quality, strgcbar='llikmaps' if variable == 'llik' else None)
                plot_scatcntp(context, worker, 'this', 'fitt', strgpdfn, quality, indxenerplot=energy)
        for population, catalog in enumerate(snapshot.get('dictelem', [])):
            for feature in context.fitt.namepara.genrelem[population]:
                if feature not in catalog or not hasattr(context.blimpara, feature):
                    continue
                name = 'hist' + feature + 'pop%d' % population
                bins = getattr(context.blimpara, feature)
                setattr(worker.this, name, np.histogram(catalog[feature], bins=bins)[0])
                limits = [0., max(1., 1.05 * histogram_maxima[(population, feature)])]
                plot_gene(context, worker, 'this', 'fitt', strgpdfn, name, 'bctr' + feature,
                          histodim=True, boolhistprio=False, nameinte='histodim/',
                          lablxdat=getattr(context.fitt.labltotlpara, feature + 'pop%d' % population, feature),
                          lablydat='Number of sources', limtxdat=[bins[0], bins[-1]],
                          limtydat=limits, include_artist_limits=True)


def _cleanup_animation_frames(pathfram, frame_paths):
    """Remove assembled frames and their empty directories."""
    for frame_path in frame_paths:
        Path(frame_path).unlink()
    for directory, _, _ in os.walk(pathfram, topdown=False):
        try:
            Path(directory).rmdir()
        except OSError:
            pass


def _animation_matches_frames(animation_path, frame_paths):
    """Require exact decoded RGB frames before reusing an existing GIF."""
    from PIL import Image, ImageChops

    try:
        with Image.open(animation_path) as animation:
            if getattr(animation, 'n_frames', 1) != len(frame_paths):
                return False
            for index, frame_path in enumerate(frame_paths):
                animation.seek(index)
                with Image.open(frame_path) as frame:
                    expected = frame.convert('RGB')
                    actual = animation.convert('RGB')
                    if expected.size != actual.size or ImageChops.difference(expected, actual).getbbox():
                        return False
    except (OSError, EOFError, ValueError):
        return False
    return True


def proc_anim(strgcnfg, pathbase=None, replot=False):

    if pathbase is None:
        pathbase = get_repository_path()
    pathoutpcnfg = retr_pathoutpcnfg(pathbase, strgcnfg)
    
    print('Making animations of frame plots for %s...' % strgcnfg)
    
    path = pathoutpcnfg + 'gdatinit'
    gdat = readfile(path)
    pathfinlpost = pathoutpcnfg + 'gdatfinlpost'
    if os.path.isfile(pathfinlpost + '.p') and os.path.isfile(pathfinlpost + '.h5'):
        gdatfinlpost = readfile(pathfinlpost)
    else:
        gdatfinlpost = None
    for strgpdfn in gdat.liststrgpdfn:
        from PIL import Image

        if replot:
            if strgpdfn != 'post' or gdatfinlpost is None:
                raise ValueError('Frame replay requires a saved posterior state')
            _replot_animation_frames(gdat, gdatfinlpost, strgpdfn)
        pathplotcnfg = retr_pathplotcnfg(pathbase, strgcnfg)
        pathfram = os.path.join(pathplotcnfg, strgpdfn, 'fram')
        pathanim = os.path.join(pathplotcnfg, strgpdfn, 'anim')
        dictpathfram = {}
        for pathroot, _, listfile in os.walk(pathfram):
            for namefile in listfile:
                match = re.match(r'(.+)_swep(\d+)\.%s$' % re.escape(gdat.typefileplot), namefile)
                if match is None:
                    continue
                pathrela = os.path.relpath(pathroot, pathfram)
                key = (pathrela, match.group(1))
                dictpathfram.setdefault(key, []).append((int(match.group(2)), os.path.join(pathroot, namefile)))

        generated_animation = False
        assembled_frames = set()
        proposal_sequence = None
        if strgpdfn == 'post' and gdatfinlpost is not None:
            listsequence = []
            numbburn = int(getattr(gdat, 'numbburn', 0))
            for key, listfram in dictpathfram.items():
                if len(listfram) < 2 or key[1] == 'proposal_candidates':
                    continue
                frames_posterior = [
                    frame for frame in sorted(listfram) if frame[0] >= numbburn
                ]
                if len(frames_posterior) > 1:
                    listsequence.append((key, frames_posterior))
            if listsequence:
                proposal_sequence = max(
                    listsequence,
                    key=lambda item: (
                        'cntpmodl' in item[0][1],
                        'scatcntp' in item[0][1],
                        len(item[1]),
                    ),
                )[1]

        for (pathrela, name), listfram in sorted(dictpathfram.items()):
            if len(listfram) < 2:
                continue
            pathanimextn = pathanim if pathrela == '.' else os.path.join(pathanim, pathrela)
            make_directory(pathanimextn)
            namegiff = prefix_visual_filename(os.path.join(pathanimextn, name + '.gif'))
            if os.path.exists(namegiff) and os.path.getmtime(namegiff) >= max(
                    os.path.getmtime(frame_path) for _, frame_path in listfram):
                if _animation_matches_frames(namegiff, [frame_path for _, frame_path in sorted(listfram)]):
                    generated_animation = True
                    assembled_frames.update(frame_path for _, frame_path in listfram)
                continue
            listimag = []
            for _, pathframtemp in sorted(listfram):
                print('Reading from %s...' % pathframtemp)
                with Image.open(pathframtemp) as imag:
                    listimag.append(imag.convert('RGB'))
            print('Writing to %s...' % namegiff)
            listimag[0].save(namegiff, save_all=True, append_images=listimag[1:], duration=200, loop=0)
            generated_animation = True
            assembled_frames.update(frame_path for _, frame_path in listfram)

        if proposal_sequence is not None and hasattr(gdatfinlpost, 'listpostindxproptype'):
            from PIL import ImageDraw, ImageFont

            listimag = []
            listlabel = [
                _retr_proposal_sweep_label(
                    sweep,
                    gdatfinlpost.listpostindxproptype,
                    getattr(gdatfinlpost, 'listpostboolpropaccp', []),
                    getattr(gdatfinlpost, 'lablproptype', []),
                )
                for sweep, _ in proposal_sequence
            ]
            label_width = max(map(len, listlabel))
            for (sweep, pathframtemp), label in zip(proposal_sequence, listlabel):
                print('Reading from %s...' % pathframtemp)
                with Image.open(pathframtemp) as imag:
                    imag = imag.convert('RGB')
                height = 32
                frame = Image.new('RGB', (imag.width, imag.height + height), (20, 20, 20))
                frame.paste(imag, (0, 0))
                draw = ImageDraw.Draw(frame)
                draw.text(
                    (8, imag.height + 9),
                    _pad_animation_text(label, label_width),
                    fill=(255, 255, 255),
                    font=ImageFont.load_default(),
                )
                listimag.append(frame)
            pathanimproptype = prefix_visual_filename(os.path.join(pathanim, 'proposal_sequence.gif'))
            print('Writing to %s...' % pathanimproptype)
            listimag[0].save(
                pathanimproptype,
                save_all=True,
                append_images=listimag[1:],
                duration=200,
                loop=0,
            )
            generated_animation = True

        if strgpdfn == 'post' and gdatfinlpost is not None and \
                hasattr(gdatfinlpost, 'listpostindxproptype') and \
                hasattr(gdatfinlpost, 'listpostboolpropaccp'):
            lablproptype = getattr(gdatfinlpost, 'lablproptype', None)
            if lablproptype is None:
                nameproptype = getattr(gdatfinlpost, 'nameproptype', None)
                lablproptype = [] if nameproptype is None else _retr_proposal_type_labels(nameproptype)
            generated_animation = _write_proposal_activity_animation(
                gdatfinlpost.listpostindxproptype,
                gdatfinlpost.listpostboolpropaccp,
                lablproptype,
                prefix_visual_filename(os.path.join(pathanim, 'proposal_activity.gif')),
            ) or generated_animation

        if generated_animation:
            _cleanup_animation_frames(pathfram, assembled_frames)
    
    filestat = open_narr(pathoutpcnfg + 'stat.txt', 'a')
    filestat.write('animfinl written.\n')
    filestat.close()
    _remove_empty_directories(retr_pathplotcnfg(pathbase, strgcnfg))
    

def _should_plot_spatial_count_histograms(gdat):
    """Return whether count-per-pixel histograms suit the analysis mode."""

    return getattr(gdat, 'anlytype', None) != 'spec'


def plot_samp(gdat, gdatmodi, strgstat, strgmodl, strgphas, strgpdfn='post', gdatsimu=None, booltile=False):
    
    print('  Plotting sample data (stat: %s, model: %s, phase: %s, pdfn: %s)...' % (strgstat, strgmodl, strgphas, strgpdfn))
    if not hasattr(gdat, 'boolmakeshrtfram'):
        gdat.boolmakeshrtfram = False
    if not hasattr(gdat, 'lablsamp'):
        gdat.lablsamp = 'Sample'
    if not hasattr(gdat, 'lablsampdist'):
        gdat.lablsampdist = 'Posterior'
    gmod = getattr(gdat, strgmodl)
    if not hasattr(gmod, 'lablelemsubs') or gmod.lablelemsubs is None or len(getattr(gmod, 'lablelemsubs', [])) < gmod.numbpopl:
        listlabl = []
        for l in gmod.indxpopl:
            if hasattr(gmod, 'typeelem') and l < len(gmod.typeelem):
                listlabl.append(str(gmod.typeelem[l]))
            else:
                listlabl.append('pop%d' % l)
        gmod.lablelemsubs = listlabl
    if not hasattr(gdat, 'liststrgelemtdimtype') or gdat.liststrgelemtdimtype is None or len(gdat.liststrgelemtdimtype) == 0:
        gdat.liststrgelemtdimtype = ['bind']
    if gmod.numbpopl > 0:
        if not hasattr(gdat, 'liststrgelemtdimvarbinit') or gdat.liststrgelemtdimvarbinit is None:
            gdat.liststrgelemtdimvarbinit = ['hist']
        if not hasattr(gdat, 'liststrgelemtdimvarbfram') or gdat.liststrgelemtdimvarbfram is None:
            gdat.liststrgelemtdimvarbfram = deepcopy(gdat.liststrgelemtdimvarbinit)
            if getattr(gdat, 'boolinforefr', False):
                gdat.liststrgelemtdimvarbfram += ['cmpl', 'fdis']
        if not hasattr(gdat, 'liststrgelemtdimvarbfinl') or gdat.liststrgelemtdimvarbfinl is None:
            gdat.liststrgelemtdimvarbfinl = deepcopy(gdat.liststrgelemtdimvarbfram)
        if not hasattr(gdat, 'liststrgelemtdimvarbanim') or gdat.liststrgelemtdimvarbanim is None:
            gdat.liststrgelemtdimvarbanim = deepcopy(gdat.liststrgelemtdimvarbfram)

        if not hasattr(gmod, 'namepara'):
            gmod.namepara = tdpy.gdatstrt()
        if not hasattr(gmod.namepara, 'genrelem') or gmod.namepara.genrelem is None:
            gmod.namepara.genrelem = [[] for _ in gmod.indxpopl]
        if not hasattr(gmod.namepara, 'derielemodim') or gmod.namepara.derielemodim is None or len(gmod.namepara.derielemodim) < gmod.numbpopl:
            gmod.namepara.derielemodim = [[] for _ in gmod.indxpopl]
        for l in gmod.indxpopl:
            if l >= len(gmod.namepara.derielemodim):
                continue
            if gmod.namepara.derielemodim[l] is None:
                gmod.namepara.derielemodim[l] = []
            if len(gmod.namepara.derielemodim[l]) == 0:
                listfeat = []
                if l < len(gmod.namepara.genrelem):
                    listfeat += [name for name in gmod.namepara.genrelem[l] if name not in ['spec', 'specplot', 'deflprof']]
                # Derived features often used in frame diagnostics.
                listfeat += ['mcut', 'deltllik', 'mass', 'nobj']
                gmod.namepara.derielemodim[l] = list(dict.fromkeys(listfeat))

    if not hasattr(gmod, 'listnameecomtotl'):
        gmod.listnameecomtotl = list(getattr(gmod, 'listnamegcom', []))
    if not hasattr(gdat, 'minmpara'):
        gdat.minmpara = tdpy.gdatstrt()
    if not hasattr(gdat, 'maxmpara'):
        gdat.maxmpara = tdpy.gdatstrt()
    if not hasattr(gdat.minmpara, 'cntpmodl') or not hasattr(gdat.maxmpara, 'cntpmodl'):
        listcntpmodl = getattr(gdat, 'list' + strgpdfn + 'cntpmodl', None)
        if listcntpmodl is not None and np.size(listcntpmodl) > 0:
            minmcntp = float(np.min(listcntpmodl))
            maxmcntp = float(np.max(listcntpmodl))
            if maxmcntp <= minmcntp:
                maxmcntp = minmcntp + 1.
        else:
            minmcntp = 1e-3
            maxmcntp = 1.
        gdat.minmpara.cntpmodl = max(minmcntp, 1e-12)
        gdat.maxmpara.cntpmodl = max(maxmcntp, gdat.minmpara.cntpmodl * 10.)
    gdatobjt = retr_gdatobjt(gdat, gdatmodi, strgmodl)
    if not hasattr(gdatobjt, strgstat):
        setattr(gdatobjt, strgstat, tdpy.gdatstrt())
    gmodstat = getattr(gdatobjt, strgstat)
    
    if not booltile:
    
        if strgstat != 'pdfn':
            numbelem = [[] for l in gmod.indxpopl]
            for l in gmod.indxpopl:
                gmodstat.numbelem[l] = gmodstat.paragenrscalfull[gmod.indxpara.numbelem[l]].astype(int)
    
    if gdatmodi is not None:
        strgswep = '_%09d' % gdatmodi.cntrswep
    else:
        strgswep = ''
    
    if not booltile:
        if gdat.numbpixl > 1:
            print('    Generating map-based plots...')
            for i in gdat.indxener:
                for m in gdat.indxdqlt:
                    if not gdat.boolmakeframcent or gdat.boolmakeframcent and (i == int(gdat.numbener / 2) and m == int(gdat.numbdqlt / 2)):
                        ## data count maps
                        plot_genemaps(gdat, gdatmodi, strgstat, strgmodl, strgpdfn, 'cntpdata', i, m)
                        ## residual count maps
                        plot_genemaps(gdat, gdatmodi, strgstat, strgmodl, strgpdfn, 'cntpresi', i, m)
        
        if gdat.numbpixl > 1:
            if gmod.numbpopl > 0:
                boolelemlens = getattr(gmod, 'boolelemlens', any(['lens' in strg for strg in getattr(gmod, 'typeelem', [])]))
                if boolelemlens:
                    print('    Generating element convergence plots...')
                    plot_genemaps(gdat, gdatmodi, strgstat, strgmodl, strgpdfn, 'convelem', booltdim=True)
        
        if gdat.boolbinsener:
            print('    Generating surface brightness profile plots...')
            for specconvunit in gdat.listspecconvunit:
                if not getattr(gmod, 'boolbfun', False):
                    try:
                        plot_sbrt(gdat, gdatmodi, strgstat, strgmodl, strgpdfn, specconvunit)
                    except Exception as excp:
                        print('Warning: skipping surface-brightness profile plots due to plotting error: %s' % str(excp))
    
            if getattr(gmod, 'boolapplpsfn', False):
                for l in gmod.indxpopl:
                    if hasattr(gmod, 'typeelemspateval') and l < len(gmod.typeelemspateval) and gmod.typeelemspateval[l] == 'locl':
                        plot_psfn(gdat, gdatmodi, strgstat, strgmodl)

    if gmod.numbpopl > 0:
        # element parameter histograms
        if not (strgmodl == 'true' and gdat.typedata == 'inpt'):
            
            limtydat = gdat.limtydathistfeat

            for l in gmod.indxpopl:
                strgindxydat = 'pop%d' % l
                listelemodim = []
                if hasattr(gmod, 'namepara') and hasattr(gmod.namepara, 'genrelem') and l < len(gmod.namepara.genrelem):
                    listelemodim.extend(gmod.namepara.genrelem[l])
                if hasattr(gmod, 'namepara') and hasattr(gmod.namepara, 'derielemodim') and l < len(gmod.namepara.derielemodim):
                    listelemodim.extend(gmod.namepara.derielemodim[l])
                for nameparaelemodim in dict.fromkeys(listelemodim):
                                                                              
                    if gdat.boolmakeshrtfram and strgstat == 'this' and strgmodl == 'fitt':
                        continue
                    indxydat = [l, slice(None)]
                    
                    name = nameparaelemodim
                    namepopl = nameparaelemodim + 'pop%d' % l
                    if not hasattr(gmod.scalpara, namepopl) or not hasattr(gdat.bctrpara, name):
                        continue
                    lablxdat = getattr(gmod.labltotlpara, namepopl, getattr(gmod.labltotlpara, name, name))
                    scalxdat = getattr(gmod.scalpara, namepopl)
                    limtxdat = getattr(gmod.limtpara, namepopl, [getattr(gmod.minmpara, name), getattr(gmod.maxmpara, name)])
                    meanxdat = getattr(gdat.bctrpara, name)
                        
                    if gdat.numbpixl > 1:
                        listydattype = ['totl', 'sden']
                    else:
                        listydattype = ['totl']
                    for ydattype in listydattype:
                        
                        ## plot the surface density of elements
                        if ydattype == 'sden':
                            
                            # plot the surface density of elements only for the amplitude feature
                            if nameparaelemodim != gmod.nameparagenrelemampl:
                                continue
                            
                            if gdat.sdenunit == 'degr':
                                lablydat = r'$\Sigma_{%s}$ [deg$^{-2}$]' % gmod.lablelemsubs[l]
                            if gdat.sdenunit == 'ster':
                                lablydat = r'$\Sigma_{%s}$ [sr$^{-2}$]' % gmod.lablelemsubs[l]
                        
                        ## plot the total number of elements
                        if ydattype == 'totl':
                            lablydat = r'$N_{%s}$' % gmod.lablelemsubs[l]
                    
                        if ydattype == 'totl' and not gdat.strgcnfgsimu is None:
                            listtypehist = ['hist', 'histcorrreca']
                        else:
                            listtypehist = ['hist']
                        
                        boolhistprio = not booltile and gdat.typeexpr != 'fire'
                        for typehist in listtypehist:
                            
                            if typehist == 'histcorrreca':
                                
                                if gmod.numbparaelem == 0 or gdat.factpriodoff == 0.:
                                    continue

                                if nameparaelemodim == 'specplot' or nameparaelemodim == 'spec' or nameparaelemodim == 'deflprof':
                                    continue
                            
                                if not nameparaelemodim in gmod.namepara.genrelem[l]:
                                    continue
                            
                            try:
                                plot_gene(gdat, gdatmodi, strgstat, strgmodl, strgpdfn, 'hist' + nameparaelemodim + 'pop%d' % l, \
                                                  'bctr' + nameparaelemodim, scalydat='logt', lablxdat=lablxdat, \
                                                  lablydat=lablydat, histodim=True, ydattype=ydattype, \
                                                  scalxdat=scalxdat, meanxdat=meanxdat, limtydat=limtydat, \
                                                  limtxdat=limtxdat, boolhistprio=boolhistprio, \
                                                  #indxydat=indxydat, strgindxydat=strgindxydat, \
                                                  nameinte='histodim/', typehist=typehist)
                            except Exception as excp:
                                print('Warning: skipping hist%s pop%d (%s/%s) due to plotting error: %s' % \
                                            (nameparaelemodim, l, ydattype, typehist, str(excp)))
    
    if not booltile:
        if gmod.numbpopl > 0:
            # element parameter correlations
            for l in gmod.indxpopl:
                listderielemodim = []
                if hasattr(gmod, 'namepara') and hasattr(gmod.namepara, 'derielemodim') and l < len(gmod.namepara.derielemodim):
                    listderielemodim = gmod.namepara.derielemodim[l]
                for strgfeat in listderielemodim:
                    if not (strgfeat == 'flux' or strgfeat == 'mass' or strgfeat == 'deltllik' or strgfeat == 'nobj') and \
                                                                                (gdat.boolmakeshrtfram and strgstat == 'this' and strgmodl == 'fitt'):
                        continue
                    for q in gdat.indxrefr:
                        if strgmodl != 'true' and gdat.boolinforefr and gdat.boolasscrefr[q]:
                            if not l in gdat.refrindxpoplassc[q]:
                                continue
                            if gdat.refr.numbelem[q] == 0:
                                continue
                            if not strgfeat in gdat.refr.namepara.elem[q] or strgfeat in gdat.refr.namepara.elemonly[q][l]:
                                continue
                            plot_scatassc(gdat, gdatmodi, strgstat, strgmodl, strgpdfn, q, l, strgfeat)
                            plot_scatassc(gdat, gdatmodi, strgstat, strgmodl, strgpdfn, q, l, strgfeat, plotdiff=True)
                    
        if not (gdat.boolmakeshrtfram and strgstat == 'this' and strgmodl == 'fitt'):
            # plots
            for i in gdat.indxener:
                for m in gdat.indxdqlt:
                    if gmod.numbpopl > 1:
                        if gmod.numbpopl > 0:
                            for l in gmod.indxpopl:
                                plot_genemaps(gdat, gdatmodi, strgstat, strgmodl, strgpdfn, 'cntpdata', i, m, indxpoplplot=l)
        
            ## Histograms across spatial pixels are not meaningful for spectra.
            if _should_plot_spatial_count_histograms(gdat):
                limtxdat = [gdat.minmpara.cntpmodl, gdat.maxmpara.cntpmodl]
                for nameecom in gmod.listnameecomtotl:
                    for m in gdat.indxdqlt:
                        for i in gdat.indxener:
                            name = 'histcntp' + nameecom
                            if gdat.numbener > 1:
                                name += 'en%02d' % (i)
                            if gdat.numbdqlt > 1:
                                name += 'evt%d' % (m)

                            try:
                                plot_gene(gdat, gdatmodi, strgstat, strgmodl, strgpdfn, \
                                                     name, 'bctrcntpdata', scalydat='logt', scalxdat='logt', lablxdat=gdat.lablcnts, histodim=True, \
                                                     lablydat='$N_{pix}$', limtydat=[0.5, gdat.numbener], limtxdat=limtxdat)
                            except Exception as excp:
                                print('Warning: skipping %s plot due to plotting error: %s' % (name, str(excp)))

            
            ## highest amplitude element
            if gmod.numbpopl > 0:
                for q in gdat.indxrefr:
                    # completeness and false discovery rate
                    if strgmodl != 'true' and gdat.boolasscrefr[q]:
                        for strgclas in ['cmpl', 'fdis']:
                            nameinte = strgclas + 'odim/'
                            limtydat = [getattr(gdat, 'minm' + strgclas, 0.), getattr(gdat, 'maxm' + strgclas, 1.)]
                            for l in gmod.indxpopl:
                                if not l in gdat.refrindxpoplassc[q]:
                                    continue
                                if gdat.refr.numbelem[q] == 0 and strgclas == 'cmpl' or gmod.numbparaelem == 0 and strgclas == 'fdis':
                                    continue
                                if strgclas == 'cmpl':
                                    lablydat = getattr(gmod.lablpara, strgclas + 'pop%dpop%d' % (l, q))
                                    strgindxydat = 'pop%dpop%d' % (l, q)
                                else:
                                    lablydat = getattr(gmod.lablpara, strgclas + 'pop%dpop%d' % (q, l))
                                    strgindxydat = 'pop%dpop%d' % (q, l)
                                for strgfeat in gdat.refr.namepara.elem[q]:
                                    if strgfeat == 'etag':
                                        continue
                                    if strgclas == 'fdis' and not strgfeat in gmod.namepara.derielemodim[l]:
                                        continue
                                    if not strgfeat.startswith('spec') and not strgfeat.startswith('defl') \
                                                         and not strgfeat in gdat.refr.namepara.elemonly[q][l] and \
                                                         not (gdat.typedata == 'simu' and (strgfeat.endswith('pars') or strgfeat.endswith('nrel'))):
                                        
                                        plot_gene(gdat, gdatmodi, strgstat, strgmodl, strgpdfn, strgclas + strgfeat + strgindxydat, \
                                                  'bctr' + strgfeat, lablxdat=lablxdat, \
                                                  lablydat=lablydat, \
                                                  #plottype='errr', \
                                                  scalxdat=scalxdat, limtydat=limtydat, limtxdat=limtxdat, \
                                                  omittrue=True, nameinte=nameinte)

            if gmod.numbpopl > 0:
                alph = 0.1
                if strgmodl == 'true':
                    pathtemp = gdat.pathinit
                else:
                    if strgstat == 'this':
                        pathtemp = gdat.pathplotcnfg + strgpdfn + '/fram/'
                    elif strgstat == 'mlik':
                        pathtemp = gdat.pathplotcnfg + strgpdfn + '/finl/'
                    elif strgstat == 'pdfn':
                        pathtemp = gdat.pathplotcnfg + strgpdfn + '/finl/'
                colr = retr_colr(gdat, strgstat, strgmodl)
        
                # transdimensional element parameters projected onto the data axes
                if not (strgstat == 'pdfn' and not gdat.boolcondcatl):
                    for l in gmod.indxpopl:
                        if gmod.typeelem[l] == 'lght':
                            # PS spectra
                            if strgstat == 'pdfn':
                                specplot = [np.empty((gdat.numbenerplot, gdat.numbstkscond))]
                                for r in gdat.indxstkscond:
                                    specplot[0][:, r] = gdat.dictglob['poststkscond'][r]['specplot'][0, :]
                            
                            listxdat = []
                            listplottype = []
                            
                            for k in range(specplot[l].shape[-1]):
                                listxdat.append(gdat.bctrpara.enerplot)
                                listplottype.append('lghtline')
                            
                            for specconvunit in gdat.listspecconvunit:
                                listydat = []
                                
                                for k in range(specplot[l].shape[-1]):
                                    specplottemp = specplot[l]
                                    if strgmodl == 'true':
                                        specplottemp = np.copy(specplottemp[0, :, k])
                                    else:
                                        specplottemp = np.copy(specplottemp[:, k])
                                    if specconvunit[0] == 'en01':
                                        specplottemp *= gdat.bctrpara.enerplot
                                    if specconvunit[0] == 'en02':
                                        specplottemp *= gdat.bctrpara.enerplot**2
                                    if specconvunit[0] == 'en03':
                                        pass
                                    listydat.append(specplottemp)
                                
                                lablydat = getattr(gmod.lablpara, 'flux' + specconvunit[0] + specconvunit[1] + 'totl')
                                strgtemp = specconvunit[0] + specconvunit[1]
                                if specconvunit[0] == 'en03':
                                    strgtemp += specconvunit[2]
                                path = pathtemp + strgstat + 'specpop%d%s%s.%s' % (l,  strgtemp, strgswep, gdat.typefileplot)
                                limtydat = [np.amin(gdat.minmspec), np.amax(gdat.maxmspec)]
                                tdpy.plot_gene(path, listxdat, listydat, scalxdat='logt', scalydat='logt', \
                                                           lablxdat=gdat.lablenertotl, colr=colr, alph=alph, \
                                                           plottype=listplottype, limtxdat=[gdat.minmener, gdat.maxmener], lablydat=lablydat, \
                                                           limtydat=limtydat)
                    
                    if getattr(gmod, 'boollenssubh', False):

                        ## deflection profiles
                        lablxdat = gdat.labltotlpara.gang
                        if strgstat == 'pdfn':
                            deflprof = [np.empty((gdat.numbanglfull, gdat.numbstkscond))]
                            asca = [np.empty(gdat.numbstkscond)]
                            acut = [np.empty(gdat.numbstkscond)]
                            for r in gdat.indxstkscond:
                                deflprof[0][:, r] = gdat.dictglob['poststkscond'][r]['deflprof'][0, :]
                                asca[0][r] = gdat.dictglob['poststkscond'][r]['asca'][0]
                                acut[0][r] = gdat.dictglob['poststkscond'][r]['acut'][0]
                        
                        for l in gmod.indxpopl:
                            if strgmodl == 'true':
                                dictlens = gdat.true.this.dictelem[l]
                            else:
                                dictlens = gmodstat.dictelem[l]
                            if not isinstance(dictlens, dict) or 'deflprof' not in dictlens:
                                continue
                            deflprof = dictlens['deflprof']

                            xdat = gdat.bctrpara.anglfull * gdat.anglfact
                            listydat = []
                            listvlinfrst = []
                            listvlinseco = []
                            
                            if 'deflprof' in gmod.typeelem[l]:

                                if strgmodl == 'true':
                                    deflproftemp = deflprof[l][0, :, k]
                                else:
                                    deflproftemp = deflprof[l][:, k]
                                
                                for k in range(deflprof[l].shape[-1]):
                                    listydat.append(deflproftemp[:, k] * gdat.anglfact)
                                    if strgmodl == 'true':
                                        ascatemp = asca[l][0, k]
                                        acuttemp = acut[l][0, k]
                                    else:
                                        ascatemp = asca[l][k]
                                        acuttemp = acut[l][k]
                                    listvlinfrst.append(ascatemp * gdat.anglfact) 
                                    listvlinseco.append(acuttemp * gdat.anglfact)
                                
                                beinhost = retr_fromgdat(gdat, gdatmodi, strgstat, strgmodl, 'paragenrscalfull', strgpdfn, indxvarb=gmod.indxpara.beinhost)
                                listydat.append(xdat * 0. + gdat.anglfact * beinhost)
                                
                                path = pathtemp + strgstat + 'deflsubhpop%d%s.%s' % (l, strgswep, gdat.typefileplot)
                                limtydat = [1e-3, 1.]
                                limtxdat = [1e-3, 1.]
                                tdpy.plot_gene(path, xdat, listydat, scalxdat='logt', scalydat='logt', \
                                                                    lablxdat=lablxdat, drawdiag=True, limtydat=limtydat, \
                                                                    limtxdat=limtxdat, colr=colr, alph=alph, lablydat=r'$\alpha$ [$^{\prime\prime}$]', \
                                                                    listvlinfrst=listvlinfrst, listvlinseco=listvlinseco)
                        
                if gdat.typedata == 'simu':
                    # pulsar masses
                    for l in gmod.indxpopl:
                        if gmod.typeelem[l] == 'lghtpntspuls':
                            lablxdat = gdat.labltotlpara.gang
                            limtydat = [gdat.minmmassshel, gdat.maxmmassshel]
                            lablydat = gdat.lablmassshel
                            name = 'massshelpop%d' % l
                            plot_gene(gdat, gdatmodi, strgstat, strgmodl, strgpdfn, name, 'bctranglhalf', scalydat='logt', \
                                                                           lablxdat=lablxdat, lablydat=lablydat, limtydat=limtydat)

                    if gmod.boollens:
                        ## radial mass budget
                        lablxdat = gdat.labltotlpara.anglfromhost
                        for strgcalcmasssubh in gdat.liststrgcalcmasssubh:
                            
                            # host mass
                            for e in gmod.indxsersfgrd:
                                strgsersfgrd = 'isf%d' % e
                                
                                limtydat = [gdat.minmmcut, getattr(gdat.maxmpara, 'masshost%s%s' % (strgsersfgrd, strgcalcmasssubh))]
                                lablydat = getattr(gmod.labltotlpara, 'masshost' + strgsersfgrd + strgcalcmasssubh)
                                name = 'masshost%s%s' % (strgsersfgrd, strgcalcmasssubh)
                                try:
                                    plot_gene(gdat, gdatmodi, strgstat, strgmodl, strgpdfn, name, 'bctranglhalf', scalydat='logt', \
                                                                              lablxdat=lablxdat, lablydat=lablydat, limtydat=limtydat)
                                except Exception as excp:
                                    print('Warning: skipping %s plot due to plotting error: %s' % (name, str(excp)))
                            
                                if getattr(gmod, 'boolelemdeflsubhanyy', False):
                                    # subhalo masses
                                    name = 'masssubh%s' % (strgcalcmasssubh)
                                    try:
                                        limtydat = [gdat.minmmcut, getattr(gdat.maxmpara, 'masssubh%s' % strgsersfgrd + strgcalcmasssubh)]
                                        lablydat = getattr(gmod.labltotlpara, 'masssubh%s' % strgsersfgrd + strgcalcmasssubh)
                                        plot_gene(gdat, gdatmodi, strgstat, strgmodl, strgpdfn, name, 'bctranglhalf', scalydat='logt', \
                                                                                  lablxdat=lablxdat, lablydat=lablydat, limtydat=limtydat)
                                    except Exception as excp:
                                        print('Warning: skipping %s plot due to plotting error: %s' % (name, str(excp)))

                                    # subhalo mass fraction
                                    limtydat = [1e-3, 0.1]
                                    name = 'fracsubh%s' % (strgcalcmasssubh)
                                    try:
                                        lablydat = getattr(gmod.labltotlpara, 'fracsubh%s' % strgsersfgrd + strgcalcmasssubh)
                                        plot_gene(gdat, gdatmodi, strgstat, strgmodl, strgpdfn, name, 'bctranglhalf', scalydat='logt', \
                                                                    lablxdat=lablxdat, lablydat=lablydat, limtydat=limtydat)
                                    except Exception as excp:
                                        print('Warning: skipping %s plot due to plotting error: %s' % (name, str(excp)))

                alph = 0.1

                if gdat.boolmodipsfn and gmod.boolelempsfnanyy:
                    ## PSF radial profile
                    for i in gdat.indxener:
                        for m in gdat.indxdqlt:
                            indxydat = [i, slice(None), m]
                            strgindxydat = 'en%02devt%d' % (i, m)
                            lablxdat = gdat.labltotlpara.gang
                            limtydat= np.array([1e-3, 1e3]) * gdat.anglfact**2
                            plot_gene(gdat, gdatmodi, strgstat, strgmodl, strgpdfn, 'psfn', \
                                                            'binsangl', indxydat=indxydat, strgindxydat=strgindxydat, scalydat='logt', \
                                                            lablxdat=lablxdat, lablydat=r'$\mathcal{P}$', limtydat=limtydat)
        
                # internally and externally corrected element parameter histograms
                if gdat.typedata == 'inpt' and strgstat == 'pdfn' and gdat.strgcnfgsimu is not None:
                    limtydat = gdat.limtydathistfeat
                    for l in gmod.indxpopl:
                        strgindxydat = 'pop%d' % l
                        listderielemodim = []
                        if hasattr(gmod, 'namepara') and hasattr(gmod.namepara, 'derielemodim') and l < len(gmod.namepara.derielemodim):
                            listderielemodim = gmod.namepara.derielemodim[l]
                        for strgfeat in listderielemodim:
                            if strgfeat.startswith('aerr') or strgfeat == 'specplot' or strgfeat == 'spec' or strgfeat == 'deflprof':
                                continue
                            lablydat = r'$N_{%s}$' % gmod.lablelemsubs[l]
                            for namecorr in ['incr', 'excr']:
                                nameinte = namecorr + 'odim/'
                                for qq in gdatsimu.indxrefr:
                                    if namecorr == 'excr':
                                        if not strgfeat in gmod.namepara.extrelem[l]:
                                            continue
                                        q = gdat.listnamerefr.index(strgfeat[-4:])
                                        if getattr(gdat, 'crex' + strgfeat + 'pop%dpop%dpop%d' % (q, qq, l)) is None:
                                            continue
                                        name = namecorr + strgfeat + 'pop%dpop%dpop%d' % (q, qq, l)
                                        plot_gene(gdat, gdatmodi, strgstat, strgmodl, strgpdfn, name, 'bctr' + strgfeat, scalydat='logt', lablxdat=lablxdat, \
                                                          lablydat=lablydat, histodim=True, ydattype='totl', \
                                                          scalxdat=scalxdat, limtydat=limtydat, limtxdat=limtxdat, \
                                                          nameinte=nameinte)
               
                                    else:
                                        if strgfeat in gmod.namepara.extrelem[l]:
                                            continue
                                        name = namecorr + strgfeat + 'pop%dpop%d' % (qq, l)
                                        plot_gene(gdat, gdatmodi, strgstat, strgmodl, strgpdfn, name, 'bctr' + strgfeat, scalydat='logt', lablxdat=lablxdat, \
                                                      lablydat=lablydat, histodim=True, ydattype='totl', \
                                                      scalxdat=scalxdat, limtydat=limtydat, limtxdat=limtxdat, \
                                                      nameinte=nameinte)


    if not (gdat.boolmakeshrtfram and strgstat == 'this' and strgmodl == 'fitt'):
        if gmod.numbpopl > 0:
            # element parameter correlations
            liststrgelemtdimvarb = getattr(gdat, 'liststrgelemtdimvarb' + strgphas, [])
            for strgelemtdimtype in getattr(gdat, 'liststrgelemtdimtype', []):
                for strgelemtdimvarb in liststrgelemtdimvarb:
                    if strgelemtdimvarb.startswith('cmpl'):
                        continue
                    for l0 in gmod.indxpopl:
                        for strgfrst in gmod.namepara.genrelem[l0]:
                            
                            if strgfrst.startswith('spec') or strgfrst == 'specplot' or strgfrst == 'deflprof':
                                continue

                            for strgseco in gmod.namepara.genrelem[l0]:
                                
                                if strgseco.startswith('spec') or strgseco == 'specplot' or strgseco == 'deflprof':
                                    continue
                                
                                if not checstrgfeat(strgfrst, strgseco):
                                    continue
                                    
                                if strgelemtdimvarb.startswith('hist'):
                                    
                                    strgtotl = strgelemtdimvarb + strgfrst + strgseco + 'pop%d' % l0
                                    try:
                                        plot_elemtdim(gdat, gdatmodi, strgstat, strgmodl, strgelemtdimtype, strgelemtdimvarb, \
                                                                                   l0, strgfrst + 'pop%d' % l0, \
                                                                                       strgseco + 'pop%d' % l0, \
                                                                                       strgtotl, strgpdfn=strgpdfn)
                                    except Exception as excp:
                                        print('Warning: skipping %s correlation plot due to plotting error: %s' % (strgtotl, str(excp)))
                                else:
                                    if booltile:
                                        continue

                                    if strgfrst.startswith('aerr') or strgseco.startswith('aerr'):
                                        continue
                                    if strgelemtdimvarb.startswith('fdis'):
                                        for q in gdat.indxrefr:
                                            strgtotl = strgelemtdimvarb + strgfrst + strgseco + 'pop%dpop%d' % (q, l0)
                                            try:
                                                plot_elemtdim(gdat, gdatmodi, strgstat, strgmodl, strgelemtdimtype, strgelemtdimvarb, \
                                                                                                l0, strgfrst, strgseco, strgtotl, strgpdfn=strgpdfn)
                                            except Exception as excp:
                                                print('Warning: skipping %s correlation plot due to plotting error: %s' % (strgtotl, str(excp)))
                                    elif strgelemtdimvarb.startswith('excr') or strgelemtdimvarb.startswith('incr'):
                                        for qq in gdatsimu.indxrefr:
                                            if strgelemtdimvarb.startswith('excr'):
                                                for q in gdat.indxrefr:
                                                    if getattr(gdat, 'crex' + strgfrst + strgseco + 'pop%dpop%dpop%d' % (q, qq, l0)) is None:
                                                        continue
                                                    strgtotl = strgelemtdimvarb + strgfrst + strgseco + 'pop%dpop%dpop%d' % (q, qq, l0)
                                                    try:
                                                        plot_elemtdim(gdat, gdatmodi, strgstat, strgmodl, strgelemtdimtype, strgelemtdimvarb, \
                                                                                                    l0, strgfrst, strgseco, strgtotl, strgpdfn=strgpdfn)
                                                    except Exception as excp:
                                                        print('Warning: skipping %s correlation plot due to plotting error: %s' % (strgtotl, str(excp)))
                                            else:
                                                if strgfrst[-4:] in gdat.listnamerefr and strgseco[-4:] in gdat.listnamerefr:
                                                    continue
                                                strgtotl = strgelemtdimvarb + strgfrst + strgseco + 'pop%dpop%d' % (qq, l0)
                                                try:
                                                    plot_elemtdim(gdat, gdatmodi, strgstat, strgmodl, strgelemtdimtype, strgelemtdimvarb, \
                                                                                                l0, strgfrst, strgseco, strgtotl, strgpdfn=strgpdfn)
                                                except Exception as excp:
                                                    print('Warning: skipping %s correlation plot due to plotting error: %s' % (strgtotl, str(excp)))
        
            numbelemtotlmaxm = getattr(getattr(gmod, 'maxmpara', tdpy.gdatstrt()), 'numbelemtotl', 0)
            if not (gdat.typedata == 'simu' and numbelemtotlmaxm == 0):
                

                for q in gdat.indxrefr:
                    
                    if strgphas == 'init' and gdat.typedata == 'simu':
                        continue

                    if booltile:
                        continue
                    if not (hasattr(gdat, 'refr') and hasattr(gdat.refr, 'namepara') and hasattr(gdat.refr.namepara, 'elem') and hasattr(gdat.refr.namepara, 'elemonly')):
                        continue
                    for l0 in gmod.indxpopl:
                        for refrstrgfrst in gdat.refr.namepara.elem[q]:
                            if refrstrgfrst == 'spec' or refrstrgfrst == 'specplot' or refrstrgfrst == 'deflprof' or refrstrgfrst == 'etag':
                                continue
                            if refrstrgfrst in gdat.refr.namepara.elemonly[q][l0]:
                                continue
                            for refrstrgseco in gdat.refr.namepara.elem[q]:
                                if refrstrgseco in gdat.refr.namepara.elemonly[q][l0]:
                                    continue
                                if refrstrgseco == 'spec' or refrstrgseco == 'specplot' or refrstrgseco == 'deflprof' or refrstrgseco == 'etag':
                                    continue
                                
                                if not checstrgfeat(refrstrgfrst, refrstrgseco):
                                    continue
                                        
                                if refrstrgfrst.startswith('aerr') or refrstrgseco.startswith('aerr') or refrstrgfrst == 'specplot' or refrstrgseco == 'specplot':
                                    continue
                                
                                strgtotl = 'cmpl' + refrstrgfrst + refrstrgseco + 'pop%dpop%d' % (l0, q)
                                try:
                                    plot_elemtdim(gdat, gdatmodi, strgstat, strgmodl, 'bind', 'cmpl', \
                                                            q, refrstrgfrst + 'pop%d' % l0, refrstrgseco + 'pop%d' % l0, strgtotl, strgpdfn=strgpdfn)
                                except Exception as excp:
                                    print('Warning: skipping %s correlation plot due to plotting error: %s' % (strgtotl, str(excp)))
            
    if not booltile:
        if not (gdat.boolmakeshrtfram and strgstat == 'this' and strgmodl == 'fitt'):
            # data and model count scatter
            for m in gdat.indxdqltplot:
                if gdat.numbpixl > 1:
                    for i in gdat.indxener:
                        plot_scatcntp(gdat, gdatmodi, strgstat, strgmodl, strgpdfn, m, indxenerplot=i)
                else:
                    plot_scatcntp(gdat, gdatmodi, strgstat, strgmodl, strgpdfn, m)

            ## spatial priors
            if gdat.numbpixl > 1:
                if gmod.numbpopl > 0:
                    for l in gmod.indxpopl:
                        listgenrelemmodu = []
                        liststrgpdfnmodu = []
                        if hasattr(gmod, 'namepara') and hasattr(gmod.namepara, 'genrelemmodu') and l < len(gmod.namepara.genrelemmodu):
                            listgenrelemmodu = gmod.namepara.genrelemmodu[l]
                        if hasattr(gmod, 'liststrgpdfnmodu') and l < len(gmod.liststrgpdfnmodu):
                            liststrgpdfnmodu = gmod.liststrgpdfnmodu[l]
                        for strgfeat, strgpdfn in zip(listgenrelemmodu, liststrgpdfnmodu):
                            if strgpdfn == 'tmplreln':
                                plot_genemaps(gdat, gdatmodi, 'fitt', strgpdfn, 'lpdfspatpriointp', booltdim=True)
                            if strgpdfn == 'tmplgaum':
                                plot_genemaps(gdat, gdatmodi, strgstat, strgmodl, strgpdfn, 'lpdfspatpriointp', booltdim=True)
            
            # model count maps
            ## backgrounds
            if gdat.numbpixl > 1:
                for i in gdat.indxener:
                    for m in gdat.indxdqlt:
                        for c in gmod.indxback:
                            if getattr(gmod, 'boolbfun', False):
                                continue
                            listboolunifback = getattr(gmod, 'boolunifback', [])
                            if c < len(listboolunifback) and not listboolunifback[c]:
                                plot_genemaps(gdat, gdatmodi, strgstat, strgmodl, strgpdfn, 'cntpback%04d' % c, i, m, strgcbar='cntpdata')
                
                ## count error
                if strgmodl != 'true':
                    if gmod.numbpopl > 0:
                        for l in gmod.indxpopl:
                            listboolcalcerrr = getattr(gmod, 'boolcalcerrr', [])
                            if l < len(listboolcalcerrr) and listboolcalcerrr[l]:
                                for i in gdat.indxener:
                                    plot_genemaps(gdat, gdatmodi, strgstat, strgmodl, strgpdfn, 'cntperrr', i, -1, strgcbar='cntpresi')
                
                ## diffuse components 
                for i in gdat.indxener:
                    for k, name in enumerate(getattr(gmod, 'listnamediff', [])):
                        plot_genemaps(gdat, gdatmodi, strgstat, strgmodl, strgpdfn, 'cntp%s' % (name), i, strgcbar='cntpdata')
            
                ## model count maps
                for i in gdat.indxener:
                    for m in gdat.indxdqlt:
                        plot_genemaps(gdat, gdatmodi, strgstat, strgmodl, strgpdfn, 'cntpmodl', i, m, strgcbar='cntpdata')
            
                # likelihood
                if strgmodl != 'true':
                    for i in gdat.indxener:
                        for m in gdat.indxdqlt:
                            plot_genemaps(gdat, gdatmodi, strgstat, strgmodl, strgpdfn, 'llik', i, m, strgcbar='llikmaps')
                
                if gmod.boollens:
                    ## lensing signal to noise
                    if strgmodl == 'true':
                        for i in gdat.indxener:
                            plot_genemaps(gdat, gdatmodi, strgstat, strgmodl, strgpdfn, 's2nr', i, -1)
                    plot_genemaps(gdat, gdatmodi, strgstat, strgmodl, strgpdfn, 'magn', booltdim=True)
                    plot_genemaps(gdat, gdatmodi, strgstat, strgmodl, strgpdfn, 'conv', booltdim=True)
                    for i in gdat.indxener:
                        plot_genemaps(gdat, gdatmodi, strgstat, strgmodl, strgpdfn, 'cntplens', i, strgcbar='cntpdata', booltdim=True)
                        plot_genemaps(gdat, gdatmodi, strgstat, strgmodl, strgpdfn, 'cntplensgradmgtd', i, strgcbar='cntpdata', booltdim=True)
            
            if gdat.boolpenalpridiff:
                for i in gdat.indxener:
                    for m in gdat.indxdqlt:
                        plot_gene(gdat, gdatmodi, strgstat, strgmodl, strgpdfn, \
                                                'psecodimdatapntsen%02devt%d' % (i, m), 'bctrmpolodim', lablxdat='$l$', lablydat='$P_{resi}(l)$', \
                                                                                                                 limtydat=[1e-2, 2.], scalxdat='logt', scalydat='logt')
                        plot_gene(gdat, gdatmodi, strgstat, strgmodl, strgpdfn, 'psecodimdatapntsprioen%02devt%d' % (i, m), 'bctrmpolodim', lablxdat='$l$', \
                                                                                           lablydat='$P_{prio}(l)$', limtydat=[1e-2, 2.], scalxdat='logt', scalydat='logt')
                
            if gmod.boollens:
                indxydat = [slice(None)]
                strgindxydat = ''
                try:
                    plot_gene(gdat, gdatmodi, strgstat, strgmodl, strgpdfn, 'convpsecodim', 'bctrwvecodim', lablxdat='$k$ [1/kpc]', lablydat='$P(k)$', limtydat=[1e-1, 1e2], \
                                                                              scalxdat='logt', scalydat='logt', indxydat=indxydat, strgindxydat=strgindxydat)
                    plot_gene(gdat, gdatmodi, strgstat, strgmodl, strgpdfn, 'histdefl', 'bctrdefl', \
                                                                            scal='self', lablxdat=r'$\alpha$ [arcsec]', lablydat=r'$N_{pix}$', \
                                                                                     strgindxydat=strgindxydat, indxydat=indxydat, histodim=True)
                except Exception as excp:
                    print('Warning: skipping lens deflection diagnostic 1D plots for this frame: %s' % str(excp))
            if gmod.numbpopl > 0 and getattr(gmod, 'boolelemdeflsubhanyy', False):
                indxydat = [slice(None)]
                strgindxydat = ''
                try:
                    plot_gene(gdat, gdatmodi, strgstat, strgmodl, strgpdfn, 'convpsecelemodim', 'bctrwvecodim', lablxdat='$k$ [1/kpc]', lablydat='$P_{sub}(k)$', \
                                           strgindxydat=strgindxydat, indxydat=indxydat, limtydat=[1e-5, 1e-1], scalxdat='logt', scalydat='logt')
                    plot_gene(gdat, gdatmodi, strgstat, strgmodl, strgpdfn, 'histdeflsubh', 'bctrdeflsubh', scal='self', lablxdat=r'$\alpha$ [arcsec]', \
                                           strgindxydat=strgindxydat, indxydat=indxydat, lablydat=r'$N_{pix}$', histodim=True)
                except Exception as excp:
                    print('Warning: skipping subhalo-deflection diagnostic 1D plots for this frame: %s' % str(excp))
            
            if gmod.boollens:
                for i in gdat.indxener:
                    plot_genemaps(gdat, gdatmodi, strgstat, strgmodl, strgpdfn, 'cntpbgrd', i, -1, strgcbar='cntpdata')
                    if gmod.numbpopl > 0 and gmod.boolelemsbrtextsbgrdanyy:
                        plot_genemaps(gdat, gdatmodi, strgstat, strgmodl, strgpdfn, 'cntpbgrdgalx', i, -1, strgcbar='cntpdata')
                        plot_genemaps(gdat, gdatmodi, strgstat, strgmodl, strgpdfn, 'cntpbgrdexts', i, -1, strgcbar='cntpdata')
                
                # gradient of the lens emission
                for i in gdat.indxener:
                    for m in gdat.indxdqlt:
                        try:
                            plot_defl(gdat, gdatmodi, strgstat, strgmodl, strgpdfn, 'cntplensgrad', indxenerplot=i, indxdqltplot=m)
                        except Exception as excp:
                            print('Warning: skipping cntplensgrad deflection plot for this frame: %s' % str(excp))
                
        if not (gdat.boolmakeshrtfram and strgstat == 'this' and strgmodl == 'fitt'):
            if gmod.boollens:
                # overall deflection field
                try:
                    plot_defl(gdat, gdatmodi, strgstat, strgmodl, strgpdfn, multfact=0.1)
                except Exception as excp:
                    print('Warning: skipping overall deflection plot for this frame: %s' % str(excp))
                
                # deflection field due to individual lenses
                for k in range(gmod.numbdeflsingplot):  
                    if k == 0:
                        multfact = 0.1
                    elif k == 1:
                        multfact = 1.
                    elif k >= 2:
                        multfact = 10.
                    try:
                        plot_defl(gdat, gdatmodi, strgstat, strgmodl, strgpdfn, indxdefl=k, multfact=multfact)
                    except Exception as excp:
                        print('Warning: skipping deflection plot for lens %d in this frame: %s' % (k, str(excp)))
                
                # residual deflection field
                if strgmodl == 'fitt' and gdat.typedata == 'simu':
                    try:
                        plot_defl(gdat, gdatmodi, strgstat, strgmodl, strgpdfn, nameparagenrelem='resi', multfact=100.)
                    except Exception as excp:
                        print('Warning: skipping residual deflection plot for this frame: %s' % str(excp))
                    if strgstat != 'pdfn':
                        numbsingcomm = int(getattr(getattr(gdatmodi, strgstat), 'numbsingcomm', 0))
                        for k in range(numbsingcomm):
                            try:
                                plot_defl(gdat, gdatmodi, strgstat, strgmodl, strgpdfn, nameparagenrelem='resi', indxdefl=k, multfact=100.)
                            except Exception as excp:
                                print('Warning: skipping residual deflection plot for lens %d in this frame: %s' % (k, str(excp)))
                    
                    if gdat.numbpixl > 1:
                        if gmod.numbpopl > 0:
                            plot_genemaps(gdat, gdatmodi, strgstat, strgmodl, strgpdfn, 'convelemresi', booltdim=True)
                            plot_genemaps(gdat, gdatmodi, strgstat, strgmodl, strgpdfn, 'convelemresiperc', booltdim=True)
                        plot_genemaps(gdat, gdatmodi, strgstat, strgmodl, strgpdfn, 'magnresi', booltdim=True)
                        plot_genemaps(gdat, gdatmodi, strgstat, strgmodl, strgpdfn, 'magnresiperc', booltdim=True)
    

def delete_strgcnfg(strgcnfg, pathbase=None):
    if pathbase is None:
        pathbase = get_repository_path()
    pathrun = retr_pathrun(pathbase, strgcnfg)
    print('Writing to %s...' % pathrun)
    shutil.rmtree(pathrun, ignore_errors=True)


def plot_infopvks(gdat, gdatprio, name, namefull, nameseco=None):
    
    pvks = getattr(gdat, 'pvks' + namefull)

    info = getattr(gdat, 'info' + namefull)

    path = gdat.pathinfo + 'info' + namefull

    if nameseco is not None:
       
        indxpoplfrst = int(namefull[-1])
        
        # information gain
        figr, axis = plt.subplots(figsize=(gdat.plotsize, gdat.plotsize))
        imag = axis.pcolor(varbfrst, varbseco, info, cmap='Greys')
        plt.colorbar(imag)
        plot_sigmcont(gdat.fitt, '', axis, name, indxpoplfrst, strgseco=nameseco)
        if scalfrst == 'logt':
            axis.set_xscale('log')
        if scalseco == 'logt':
            axis.set_yscale('log')
        axis.set_xlabel(getattr(gdat.labltotlpara, name))
        axis.set_ylabel(getattr(gdat.labltotlpara, nameseco))
        axis.set_xlim(limtfrst)
        axis.set_ylim(limtseco)
        plt.tight_layout()
        print('Writing to %s...' % path)
        plt.savefig(path)
        plt.close(figr)

        # KS test p value
        pathpvkstdim = gdat.pathinfo + 'pvks' + namefull
        figr, axis = plt.subplots(figsize=(gdat.plotsize, gdat.plotsize))
        imag = axis.pcolor(varbfrst, varbseco, pvks, cmap='Greys')
        plt.colorbar(imag)
        plot_sigmcont(gdat.fitt, '', axis, name, indxpoplfrst, strgseco=nameseco)
        if scalfrst == 'logt':
            axis.set_xscale('log')
        if scalseco == 'logt':
            axis.set_yscale('log')
        axis.set_xlabel(getattr(gdat.labltotlpara, name))
        axis.set_ylabel(getattr(gdat.labltotlpara, nameseco))
        axis.set_xlim(limtfrst)
        axis.set_ylim(limtseco)
        plt.tight_layout()
        print('Writing to %s...' % pathpvkstdim)
        plt.savefig(pathpvkstdim)
        plt.close(figr)

    elif name != namefull:
        
        lablydat = '$D_{KL}$'
        lablxdat = getattr(gmod.lablpara, name + 'totl')
        xdat = getattr(gdat, 'bctr' + name)
        ydat = getattr(gdat, 'info' + namefull)
        _PCATMCMCCompat.plot_plot(path, xdat, ydat, lablxdat, lablydat, scal)
        
        ydat = getattr(gdat, 'pvks' + namefull)
        pathpvks = gdat.pathinfo + 'pvks' + namefull
        _PCATMCMCCompat.plot_plot(pathpvks, xdat, ydat, lablxdat, '$p_{KS}$', scal)
        
    else:
        # horizontal axis
        xdat = getattr(gdat, 'bctr' + name)
        lablxdat = getattr(gmod.lablpara, name + 'totl')
        
        # scaling
        scal = getattr(gdat, 'scal' + name) 
        
        # common title
        titl = r'$D_{KL} = %.3g$, KS = %.3g $\sigma$' % (info, pvks)

        # DKL density
        pathdinf = gdat.pathinfo + 'dinf' + namefull
        ydat = getattr(gdat, 'infodens' + namefull)
        lablydat = r'$\rho_{D_{KL}}$'
        _PCATMCMCCompat.plot_plot(pathdinf, xdat, ydat, lablxdat, lablydat, scal, titl=titl)
        
        # prior and posterior PDFs
        pathpdfn = gdat.pathinfo + 'pdfn' + namefull
        lablydat = r'$P$'
        ydat = [getattr(gdat, 'pdfnpost' + namefull), getattr(gdatprio, 'pdfnprio' + namefull)]
        legd = ['$P$(%s|$D$)' % lablxdat, '$P$(%s)' % lablxdat]
        _PCATMCMCCompat.plot_plot(pathpdfn, xdat, ydat, lablxdat, lablydat, scal, colr=['k', 'k'], linestyl=['-', '--'], legd=legd, titl=titl)


def _plot_scalar_parameter(gdat, strgpdfn, name, values, label, **kwargs):
    run_tag = getattr(gdat, 'strgcnfg', None)
    typefileplot = getattr(gdat, 'typefileplot', 'png')
    for kind, plot in [('trac', _PCATMCMCCompat.plot_trac), ('hist', _PCATMCMCCompat.plot_hist)]:
        filename = '_'.join(str(part) for part in (name, strgpdfn, kind, run_tag) if part)
        directory = getattr(gdat, 'path' + strgpdfn + 'finlvarbscal' + kind)
        plot(os.path.join(directory, filename), values, label, typefileplot=typefileplot, **kwargs)


def plot_finl(gdat=None, gdatprio=None, strgcnfg=None, strgpdfn='post', gdatsimu=None, booltile=None):
    
    if gdat.typeverb > 0:
        print('Entering final plotting stage (pdf: %s).' % strgpdfn)
        print('Producing post-processing plots and diagnostics...')

    timetotlinit = gdat.functime()
    
    gdat.strgbest = 'ML'
    gmod = gdat.fitt
    boolhastdpymcmc = True
    if not hasattr(gmod, 'namepara'):
        gmod.namepara = tdpy.gdatstrt()
    if not hasattr(gmod.namepara, 'scal'):
        gmod.namepara.scal = []
    if not hasattr(gmod, 'labltotlpara'):
        gmod.labltotlpara = tdpy.gdatstrt()
    if not hasattr(gmod.labltotlpara, 'genr'):
        gmod.labltotlpara.genr = tdpy.gdatstrt()
    if not hasattr(gmod.labltotlpara.genr, 'basetotl'):
        numbbase = getattr(gmod, 'numbparagenrbase', 0)
        gmod.labltotlpara.genr.basetotl = ['base%04d' % k for k in range(numbbase)]
    
    if not booltile and boolhastdpymcmc:
        if not hasattr(gdat, 'indxproptype') or gdat.indxproptype is None:
            gdat.indxproptype = np.arange(5, dtype=int)
        if not hasattr(gdat, 'nameproptype') or gdat.nameproptype is None:
            gdat.nameproptype = np.array(['prop%02d' % k for k in gdat.indxproptype], dtype=object)
        if not hasattr(gdat, 'numbproptype') or gdat.numbproptype is None:
            gdat.numbproptype = len(gdat.indxproptype)
        # Older cached final-state files may not contain autocorrelation diagnostics.
        if not hasattr(gdat, 'atcrpara') or not hasattr(gdat, 'timeatcrpara'):
            listparaflat = getattr(gdat, 'list' + strgpdfn + 'paragenrscalfull', None)
            if listparaflat is not None and np.size(listparaflat) > 0:
                numbpara = listparaflat.shape[1]
                gdat.atcrpara = np.full((1, numbpara, 1), np.nan)
                gdat.timeatcrpara = np.full((1, numbpara), np.nan)
            else:
                gdat.atcrpara = np.full((1, 1, 1), np.nan)
                gdat.timeatcrpara = np.full((1, 1), np.nan)
        if not hasattr(gdat, 'atcrcntp') or not hasattr(gdat, 'timeatcrcntp'):
            shapcntp = (1, gdat.numbener, gdat.numbpixl, gdat.numbdqlt)
            gdat.atcrcntp = np.full(shapcntp + (1,), np.nan)
            gdat.timeatcrcntp = np.full(shapcntp, np.nan)

        # terms in the log-acceptance probability
        listindxsamptotlproptotl = getattr(gdat, 'list' + strgpdfn + 'indxsamptotlproptotl')
        listindxsamptotlpropaccp = getattr(gdat, 'list' + strgpdfn + 'indxsamptotlpropaccp')
        listindxsamptotlpropreje = getattr(gdat, 'list' + strgpdfn + 'indxsamptotlpropreje')
        for n in gdat.indxproptype:
            pathfinlprop = getattr(gdat, 'path' + strgpdfn + 'finl%s' % gdat.nameproptype[n])
            for k in gdat.indxtermlacp:
                varb = getattr(gdat, 'list' + strgpdfn + gdat.listnametermlacp[k])
                labl = gdat.listlabltermlacp[k]
                
                if listindxsamptotlproptotl[n].size > 0 and (varb[listindxsamptotlproptotl[n]] != 0.).any():
                    make_directory(pathfinlprop)
                    path = pathfinlprop + gdat.listnametermlacp[k] + 'totl'
                    _PCATMCMCCompat.plot_trac(path, varb[listindxsamptotlproptotl[n]], labl, titl=gdat.nameproptype[n] + ', Total')
                
                if listindxsamptotlpropaccp[n].size > 0 and (varb[listindxsamptotlpropaccp[n]] != 0.).any():
                    make_directory(pathfinlprop)
                    path = pathfinlprop + gdat.listnametermlacp[k] + 'accp'
                    _PCATMCMCCompat.plot_trac(path, varb[listindxsamptotlpropaccp[n]], labl, titl=gdat.nameproptype[n] + ', Accepted')
                
                if listindxsamptotlpropreje[n].size > 0 and (varb[listindxsamptotlpropreje[n]] != 0.).any():
                    make_directory(pathfinlprop)
                    path = pathfinlprop + gdat.listnametermlacp[k] + 'reje'
                    _PCATMCMCCompat.plot_trac(path, varb[listindxsamptotlpropreje[n]], labl, titl=gdat.nameproptype[n] + ', Rejected')
            
        if gdat.checprio and strgpdfn == 'post' and not booltile:
            # this works only for scalar variables -- needs to be generalized to all variables
            if gdatprio is None:
                pathoutpcnfg = retr_pathoutpcnfg(pathbase, strgcnfg)
                path = pathoutpcnfg + 'gdatfinlprio'
                gdatprio = readfile(path)

            for namevarbscal in gmod.namepara.scal:
                plot_infopvks(gdat, gdatprio, namevarbscal, namevarbscal)
            for l in gmod.indxpopl:
                for strgfeatfrst in gmod.namepara.genrelem[l]:
                    if strgfeatfrst == 'spec' or strgfeatfrst == 'deflprof' or strgfeatfrst == 'specplot':
                        continue
                    plot_infopvks(gdat, gdatprio, strgfeatfrst, 'hist' + strgfeatfrst + 'pop%d' % l)
                    for strgfeatseco in gmod.namepara.genrelem[l]:
                        if strgfeatseco == 'spec' or strgfeatseco == 'deflprof' or strgfeatseco == 'specplot':
                            continue
                        
                        if not checstrgfeat(strgfeatfrst, strgfeatseco):
                            continue
                                        
                        plot_infopvks(gdat, gdatprio, strgfeatfrst, 'hist' + strgfeatfrst + strgfeatseco + 'pop%d' % l, nameseco=strgfeatseco)
        
        listparagenrscalfull = getattr(gdat, 'list' + strgpdfn + 'paragenrscalfull')
        listparagenrscalfull = getattr(gdat, 'list' + strgpdfn + 'paragenrscalfull')
        listparagenrscalbase = getattr(gdat, 'list' + strgpdfn + 'paragenrscalbase')
    
        listboolpropfilt = getattr(gdat, 'list' + strgpdfn + 'boolpropfilt')
        listmemoresi = getattr(gdat, 'list' + strgpdfn + 'memoresi')
        listindxproptype = getattr(gdat, 'list' + strgpdfn + 'indxproptype')
        listsampproc = getattr(gdat, 'list' + strgpdfn + 'sampproc')
    
        # Gelman-Rubin test
        pathdiag = getattr(gdat, 'path' + strgpdfn + 'finldiag')
        if gdat.numbproc > 1:
            if np.isfinite(gdat.gmrbstat).all():
                if gdat.typeverb > 0:
                    print('Gelman-Rubin TS...')
        
                figr, axis = plt.subplots(figsize=(gdat.plotsize, gdat.plotsize))
                minm = min(np.amin(gdat.gmrbstat), np.amin(gdat.gmrbparagenrscalbase))
                maxm = max(np.amax(gdat.gmrbstat), np.amax(gdat.gmrbparagenrscalbase))
                blim = np.linspace(minm, maxm, 40)
                axis.hist(gdat.gmrbstat.flatten(), bins=blim, label='Data proj.')
                axis.hist(gdat.gmrbparagenrscalbase, bins=blim, label='Fixed dim.')
                axis.set_xlabel('PSRF')
                axis.set_ylabel('$N_{stat}$')
                plt.tight_layout()
                path = pathdiag + 'gmrbhist.%s' % gdat.typefileplot
                print('Writing to %s...' % path)
                figr.savefig(path)
                plt.close(figr)
                
                figr, axis = plt.subplots(figsize=(gdat.plotsize, gdat.plotsize))
                axis.plot(np.arange(gdat.gmrbparagenrscalbase.size), gdat.gmrbparagenrscalbase)
                axis.set_xticks(np.arange(gdat.gmrbparagenrscalbase.size))
                axis.set_xticklabels(np.asarray(gmod.namepara.genrbase)[:gdat.gmrbparagenrscalbase.size], rotation=90)
                axis.set_ylabel('PSRF')
                plt.tight_layout()
                path = pathdiag + 'gmrbparagenrscalbase.%s' % gdat.typefileplot
                print('Writing to %s...' % path)
                figr.savefig(path)
                plt.close(figr)
                
                for i in gdat.indxener if gdat.numbpixlfull > 1 else []:
                    for m in gdat.indxdqlt:
                        maps = gdat.gmrbstat[i, :, m]
                        path = pathdiag + 'gmrbdataen%02devt%d.%s' % (i, m, gdat.typefileplot)
                        tdpy.plot_maps(path, maps, indxpixlrofi=gdat.indxpixlrofi, numbpixl=gdat.numbpixlfull, typepixl=gdat.typepixl, \
                                                                   minmxpos=gdat.anglfact*gdat.minmxpos, maxmxpos=gdat.anglfact*gdat.maxmxpos, \
                                                                   minmypos=gdat.anglfact*gdat.minmypos, maxmypos=gdat.anglfact*gdat.maxmypos)
            else:
                print('Inappropriate Gelman-Rubin test statistics encountered.')
    
        # plot autocorrelation
        if gdat.typeverb > 0:
            print('Autocorrelation...')
        if hasattr(gdat, 'atcrcntp') and hasattr(gdat, 'timeatcrcntp') and np.size(gdat.atcrcntp) > 0 and np.size(gdat.timeatcrcntp) > 0:
            atcrplot, timeatcrplot = _retr_representative_atcr(gdat.atcrcntp, gdat.timeatcrcntp)
            if atcrplot is not None:
                _PCATMCMCCompat.plot_atcr(pathdiag, atcrplot, timeatcrplot, strgextn='cntp')
            else:
                print('Skipping count-map autocorrelation plot because no finite unmasked result is available.')
        else:
            print('Skipping count-map autocorrelation plot because autocorrelation arrays are empty.')
        if gmod.numbpopl > 0 and hasattr(gdat, 'list' + strgpdfn + 'lpostotl'):
            listlpostotl = np.asarray(getattr(gdat, 'list' + strgpdfn + 'lpostotl'))
            atcrplot, timeatcrplot = _PCATMCMCCompat.retr_timeatcr(listlpostotl, typeverb=gdat.typeverb)
            atcrplot, timeatcrplot = _retr_representative_atcr(atcrplot, timeatcrplot)
            if atcrplot is not None:
                _PCATMCMCCompat.plot_atcr(pathdiag, atcrplot, timeatcrplot, strgextn='lpostotl')
            else:
                print('Skipping log-posterior autocorrelation plot because no finite unmasked result is available.')
        elif hasattr(gdat, 'atcrpara') and hasattr(gdat, 'timeatcrpara') and np.size(gdat.atcrpara) > 0 and np.size(gdat.timeatcrpara) > 0 and gdat.atcrpara.shape[1] > 0 and gdat.timeatcrpara.shape[1] > 0:
            atcrplot, timeatcrplot = _retr_representative_atcr(gdat.atcrpara, gdat.timeatcrpara)
            if atcrplot is not None:
                _PCATMCMCCompat.plot_atcr(pathdiag, atcrplot, timeatcrplot, strgextn='para')
            else:
                print('Skipping parameter autocorrelation plot because no finite unmasked result is available.')
            print('Autocorrelation times:')
            if isinstance(gmod.namepara, (list, tuple, np.ndarray)):
                listnameparaatcr = list(gmod.namepara)
            else:
                listnameparaatcr = list(getattr(gmod.namepara, 'genrbase', []))
                if len(listnameparaatcr) == 0:
                    numbparaatcr = gdat.atcrpara.shape[1]
                    listnameparaatcr = ['para%04d' % k for k in range(numbparaatcr)]
            for k, namepara in enumerate(listnameparaatcr):
                if k >= gdat.timeatcrpara.shape[1]:
                    break
                print('%s %g' % (namepara, np.mean(gdat.timeatcrpara[:, k])))
        else:
            print('Skipping parameter autocorrelation plot because autocorrelation arrays are empty.')
        
        # plot proposal efficiency
        if gdat.typeverb > 0:
            print('Acceptance ratio...')
        numbtimemcmc = 20
        binstimemcmc = np.linspace(0., gdat.numbswep, numbtimemcmc)
        numbtick = 2
        sizefigrydat = 1.8 * gdat.numbproptype
        figr, axgr = plt.subplots(gdat.numbproptype, 1, figsize=(12., sizefigrydat), sharex='all')
        if gdat.numbproptype == 1:
            axgr = [axgr]
        for n, axis in enumerate(axgr):
            axis.hist(listindxsamptotlproptotl[n], bins=binstimemcmc, histtype='step', color='k', label='Attempted', linewidth=1.5)
            axis.hist(listindxsamptotlpropaccp[n], bins=binstimemcmc, histtype='step', color='tab:green', label='Accepted', linewidth=1.5)
            axis.set_ylabel(gdat.lablproptype[n])
            if n == 0:
                axis.legend(loc='upper right', framealpha=1., fancybox=True)
            if n == gdat.numbproptype - 1:
                axis.set_xlabel('Sweep index across chains')
        plt.tight_layout()
        path = pathdiag + 'accpratiproptype.%s' % gdat.typefileplot
        print('Writing to %s...' % path)
        figr.savefig(path)
        plt.close(figr)
   
        if gdat.typeverb > 0:
            print('Proposal execution times...')
        
    # posterior versions of the frame plots
    strgstatplot = 'pdfn'
    plot_samp(gdat, None, strgstatplot, 'fitt', 'finl', strgpdfn=strgpdfn, gdatsimu=gdatsimu, booltile=booltile)
   
    if booltile:
        return

    if gmod.numbpopl > 0:
        if gdat.typeverb > 0:
            print('A mosaic of samples...')
    
        ## mosaic of images of posterior catalogs
        if gdat.numbpixl > 1:
            plot_mosa(gdat, strgpdfn)
    
    ## randomly selected trandimensional parameters
    if gmod.numbpopl > 0:
        if gdat.typeverb > 0:
            print('Transdimensional parameters...')
        if not hasattr(gmod, 'indxsamptrap') or np.size(gmod.indxsamptrap) == 0:
            listindxelemfull = getattr(gdat, 'list' + strgpdfn + 'indxelemfull', [])
            gmod.indxsamptrap = _retr_persistent_element_parameter_indices(gmod, listindxelemfull)
        if not hasattr(gmod, 'indxsamptrap') or np.size(gmod.indxsamptrap) == 0:
            print('Skipping transdimensional-parameter plots because indxsamptrap is unavailable.')
        else:
    
            # choose the parameters based on persistence
            stdvlistsamptran = np.std(listparagenrscalfull[:, gmod.indxsamptrap], axis=0)
            indxtrapgood = np.where(stdvlistsamptran > 0.)[0]
            numbtrapplot = min(3, indxtrapgood.size)
            if numbtrapplot > 0:
                numbtrapplot = min(4, indxtrapgood.size)
                indxtrapplot = gmod.indxsamptrap[indxtrapgood][:numbtrapplot]
                listlabltrap = [_retr_parameter_label(gmod, index) for index in indxtrapplot]

                path = getattr(gdat, 'path' + strgpdfn + 'finlvarbscaljoin')
                listtruetrap = [_retr_true_parameter_value(gdat, gmod.namepara.genr[index])
                                for index in indxtrapplot]
                _PCATMCMCCompat.plot_grid(path, 'joint_persistent_line_parameters',
                                    listparagenrscalfull[:, indxtrapplot], listlabltrap,
                                    truepara=listtruetrap)

                for index in gmod.indxsamptrap[indxtrapgood]:
                    name = str(gmod.namepara.genr[index])
                    label = _retr_parameter_label(gmod, index)
                    values = listparagenrscalfull[:, index]
                    scale = str(gmod.scalpara.genr[index])
                    maximum_likelihood = gdat.mlikparagenrscalfull[index]
                    truepara = _retr_true_parameter_value(gdat, name)
                    _plot_scalar_parameter(gdat, strgpdfn, name, values, label,
                                           truepara=truepara, scalpara=scale,
                                           listvarbdraw=[maximum_likelihood])
    
    if gdat.typeverb > 0:
        print('Scalar variables...')
    # scalar variables
    ## trace and marginal distribution of each parameter
    listnamescal = list(gmod.namepara.scal)
    for indxname, name in enumerate(listnamescal):
        namereqr = ['scal' + name, 'list' + strgpdfn + name, 'mlik' + name]
        if not all(hasattr(gdat, nametemp) for nametemp in namereqr):
            continue
        
        if gdat.typeverb > 0:
            print('Working on %s...' % name)
        scal = getattr(gdat, 'scal' + name) 
        truepara = _retr_true_parameter_value(gdat, name)
        if truepara is None:
            truepara = getattr(gdat, 'corr' + name, None)
        labltotl = getattr(gmod.labltotlpara, name, name)
        
        listvarb = getattr(gdat, 'list' + strgpdfn + name)
        if listvarb.ndim != 1:
            if listvarb.shape[1] == 1:
                listvarb = listvarb[:, 0]
            else:
                raise Exception('')
        
        mlik = getattr(gdat, 'mlik' + name)
        _plot_scalar_parameter(gdat, strgpdfn, name, listvarb, labltotl, truepara=truepara,
                       scalpara=scal, listvarbdraw=[mlik], listlabldraw=[''], listcolrdraw=['r'])
       
        for nameseco in listnamescal[indxname + 1:]:
            namereqrseco = ['scal' + nameseco, 'list' + strgpdfn + nameseco, 'mlik' + nameseco]
            if not all(hasattr(gdat, nametemp) for nametemp in namereqrseco):
                continue
            
            if gdat.typeverb > 0:
                print('Working on correlation of %s with %s...' % (name, nameseco))
            
            pathjoin = getattr(gdat, 'path' + strgpdfn + 'finlvarbscaljoin')
            trueparaseco = _retr_true_parameter_value(gdat, nameseco)
            if trueparaseco is None:
                trueparaseco = getattr(gdat, 'corr' + nameseco, None)
            listvarbseco = np.asarray(getattr(gdat, 'list' + strgpdfn + nameseco))
            mlikseco = getattr(gdat, 'mlik' + nameseco)
            scalseco = getattr(gdat, 'scal' + nameseco)
            labltotlseco = getattr(gmod.labltotlpara, nameseco, nameseco)
            
            if listvarbseco.ndim != 1:
                if listvarbseco.shape[1] == 1:
                    listvarbseco = listvarbseco[:, 0]
                else:
                    raise Exception('')
                
            listjoin = np.vstack((listvarb, listvarbseco)).T
    
            _PCATMCMCCompat.plot_grid(pathjoin, name + nameseco, listjoin, [labltotl, labltotlseco], scalpara=[scal, scalseco], truepara=[truepara, trueparaseco], \
                                                                                                join=True, listvarbdraw=[np.array([mlik, mlikseco])])

    if gdat.typeverb > 0:
        print('Fixed dimensional parameter covariance...')
    
    ### covariance
    ## overall
    path = getattr(gdat, 'path' + strgpdfn + 'finlvarbscalcova')
    truepara = [_retr_true_parameter_value(gdat, name) for name in gmod.namepara.genrbase]
    mlikpara = gdat.mlikparagenrscalbase
    _PCATMCMCCompat.plot_grid(path, 'paragenrscalbase', listparagenrscalbase, gmod.labltotlpara.genr.basetotl, truepara=truepara, listvarbdraw=[mlikpara])
    
    # stacked posteiors binned in position and flux
    if gmod.numbpopl > 0 and gdat.numbpixl > 1:
        liststrgbins = ['quad', 'full']
        listnameelemsign = getattr(getattr(gmod, 'namepara', tdpy.gdatstrt()), 'elemsign', [])
        for l in gmod.indxpopl:
            plot_histxposyposelemstkd(gdat, strgpdfn, l, 'cumu')
            for strgbins in liststrgbins:
                if l < len(listnameelemsign):
                    plot_histxposyposelemstkd(gdat, strgpdfn, l, strgbins, listnameelemsign[l])

    if gdat.typeverb > 0:
        print('Prior and likelihood...')

    if not hasattr(gdat, 'true') or gdat.true is None:
        gdat.true = tdpy.gdatstrt()
    if not hasattr(gdat.true, 'lpritotl'):
        gdat.true.lpritotl = 0.
    if not hasattr(gdat.true, 'lliktotl'):
        gdat.true.lliktotl = 0.
    if not hasattr(gdat, 'refr'):
        gdat.refr = tdpy.gdatstrt()
    if not hasattr(gdat.refr, 'colr'):
        gdat.refr.colr = 'r'
    
    for strgpdfntemp in ['lpritotl', 'lliktotl']:

        if strgpdfntemp == 'lpritotl':
            labltemp = r'\ln P(M)'
        if strgpdfntemp == 'lliktotl':
            labltemp = r'\ln P(D|M)'
        if strgpdfntemp == 'lpostotl':
            labltemp = r'\ln P(M|D)'
        labl = r'$%s$' % labltemp

        path = getattr(gdat, 'path' + strgpdfn + 'finl') + strgpdfntemp
        
        varb = getattr(gdat, 'list' + strgpdfn + strgpdfntemp)
        _PCATMCMCCompat.plot_hist(path + '_hist', varb, labl)
    
    # plot resident memory
    figr, axis = plt.subplots(figsize=(2 * gdat.plotsize, gdat.plotsize))
    memory_by_chain = np.mean(listmemoresi, axis=1).reshape(
        gdat.numbproc, gdat.numbswep
    )
    memory_by_sweep = np.mean(memory_by_chain, axis=0)
    if np.any(finite_positive_mask(memory_by_sweep)):
        axis.plot(gdat.indxswep, memory_by_sweep / float(2**30))
    else:
        axis.text(0.5, 0.5, 'Memory measurements unavailable', ha='center', va='center', transform=axis.transAxes)
    axis.set_ylabel('Resident memory [GiB]')
    axis.set_xlabel('Sweep index')
    plt.tight_layout()
    path = pathdiag + 'memoresi.%s' % gdat.typefileplot
    print('Writing to %s...' % path)
    figr.savefig(path)
    plt.close(figr)

    timetotlfinl = gdat.functime()
    if gdat.typeverb > 0:
        print('Plots and animations are produced in %.3g seconds.' % (timetotlfinl - timetotlinit))


def plot_sbrt(gdat, gdatmodi, strgstat, strgmodl, strgpdfn, specconvunit):
    
    gmod = getattr(gdat, strgmodl)
    gdatobjt = retr_gdatobjt(gdat, gdatmodi, strgmodl)
    gmodstat = getattr(gdatobjt, strgstat)
    
    for b, namespatmean in enumerate(gdat.listnamespatmean):
        
        figr, axis = plt.subplots(figsize=(gdat.plotsize, gdat.plotsize))
        
        # plot reference spectra
        if gdat.listprefsbrtlabltotl is not None:
            for k in range(len(gdat.listprefsbrtlabltotl)):
                if gdat.listprefsbrttype[k] == 'shad':
                    factenerrefr = [[] for a in range(3)]
                    for a in range(3):
                        factenerrefr[a] = retr_factener(specconvunit[0], gdat.listprefsbrtener[k][a])
                    axis.plot(gdat.listprefsbrtener[k][0], gdat.listprefsbrtsbrt[k][0] * factenerrefr[0], color='m', label=gdat.listprefsbrtlabltotl[k])
                    enerpoly = np.empty(gdat.listprefsbrtener[k][1].size + gdat.listprefsbrtener[k][2].size)
                    enerpoly[:gdat.listprefsbrtener[k][1].size] = gdat.listprefsbrtener[k][1]
                    enerpoly[gdat.listprefsbrtener[k][1].size:] = gdat.listprefsbrtener[k][2][::-1]
                    sbrtpoly = np.empty(gdat.listprefsbrtener[k][1].size + gdat.listprefsbrtener[k][2].size)
                    sbrtpoly[:gdat.listprefsbrtener[k][1].size] = gdat.listprefsbrtsbrt[k][1] * factenerrefr[1]
                    sbrtpoly[gdat.listprefsbrtener[k][1].size:] = gdat.listprefsbrtsbrt[k][2][::-1] * factenerrefr[2][::-1]
                    axis.fill(enerpoly, sbrtpoly, color='m', alpha=0.5)
                else:
                    factenerrefr = retr_factener(specconvunit[0], gdat.listprefsbrtener[k][1])
                    axis.errorbar(gdat.listprefsbrtener[k][1], gdat.listprefsbrtsbrt[k][1] * factenerrefr, label=gdat.listprefsbrtlabltotl[k], color='m')
        
        if strgmodl == 'true':
            liststrgmodl = [strgmodl]
            listgdatobjt = [gdat]
        if strgmodl == 'fitt' and (strgstat == 'this' or strgstat == 'pdfn'):
            if gdat.typedata == 'simu':
                liststrgmodl = [strgmodl, 'true']
                listgdatobjt = [gdatobjt, gdat]
            else:
                liststrgmodl = [strgmodl]
                listgdatobjt = [gdatobjt]
        numbstrgstattemp = len(liststrgmodl)
        for a in range(numbstrgstattemp):
            
            indxploteleminit = []
            indxplotelemendd = []
                
            # number of transdimensional elements to be overplotted
            numbelemtemp = 0
            
            if gdat.numbpixl == 1 and strgstat != 'pdfn':
                if liststrgmodl[a] == 'fitt':
                    numbelem = [[] for l in gmod.indxpopl]
                    for l in gmod.indxpopl:
                        gmodstat.numbelem[l] = gmodstat.paragenrscalfull[gmod.indxpara.numbelem[l]].astype(int)
                        numbelemtemp += np.sum(gmodstat.numbelem[l])
                else:
                    for q in gdat.indxrefr:
                        numbelemtemp += np.sum(gdat.refr.numbelem[q])
                
            numbplot = gdat.numblablsbrtspec + numbelemtemp
            listydat = np.zeros((numbplot, gdat.numbener))
            listyerr = np.zeros((2, numbplot, gdat.numbener))
            
            cntr = 0
            cntrdata = cntr

            ## data
            listydat[cntr, :] = gdat.sbrtdatamean[b]
            listyerr[:, cntr, :] = gdat.sbrtdatastdv[b]
            cntr += 1
            
            for c in gmod.indxback:
                listydat[cntr, :] = retr_fromgdat(gdat, gdatmodi, strgstat, liststrgmodl[a], 'sbrtback%04dmea%d' % (c, b), strgpdfn)
                if strgstat == 'pdfn':
                    listyerr[:, cntr, :] = retr_fromgdat(gdat, gdatmodi, strgstat, liststrgmodl[a], 'sbrtback%04dmea%d' % (c, b), strgpdfn, strgmome='errr')
                cntr += 1
            
            if gmod.numbpopl > 0 and gmod.boolelemsbrtdfncanyy and not (liststrgmodl[a] == 'true' and gdat.refr.numbelemtotl == 0):
                listydat[cntr, :] = retr_fromgdat(gdat, gdatmodi, strgstat, liststrgmodl[a], 'sbrtdfncmea%d' % (b), strgpdfn)
                if strgstat == 'pdfn':
                    listyerr[:, cntr, :] = retr_fromgdat(gdat, gdatmodi, strgstat, liststrgmodl[a], 'sbrtdfncmea%d' % (b), strgpdfn, strgmome='errr')
                cntr += 1
            
                listydat[cntr, :] = retr_fromgdat(gdat, gdatmodi, strgstat, liststrgmodl[a], 'sbrtdfncsubtmea%d' % (b), strgpdfn)
                if strgstat == 'pdfn':
                    listyerr[:, cntr, :] = retr_fromgdat(gdat, gdatmodi, strgstat, liststrgmodl[a], 'sbrtdfncsubtmea%d' % (b), strgpdfn, strgmome='errr')
                cntr += 1
            
            if gmod.typeemishost != 'none':
                for e in gmod.indxsersfgrd:
                    listydat[cntr, :] = retr_fromgdat(gdat, gdatmodi, strgstat, liststrgmodl[a], 'sbrthostisf%dmea%d' % (e, b), strgpdfn)
                    if strgstat == 'pdfn':
                        listyerr[:, cntr, :] = retr_fromgdat(gdat, gdatmodi, strgstat, liststrgmodl[a], \
                                                                        'sbrthostisf%dmea%d' % (e, b), strgpdfn, strgmome='errr')
                    cntr += 1
            
            if gmod.boollens:
                listydat[cntr, :] = retr_fromgdat(gdat, gdatmodi, strgstat, liststrgmodl[a], 'sbrtlensmea%d' % (b), strgpdfn)
                if strgstat == 'pdfn':
                    listyerr[:, cntr, :] = retr_fromgdat(gdat, gdatmodi, strgstat, liststrgmodl[a], 'sbrtlensmea%d' % (b), strgpdfn, strgmome='errr')
                cntr += 1
            
            if gdat.numbpixl == 1 and strgstat != 'pdfn':
                cntrline = cntr
                indxploteleminit.append(cntr)
                for l in gmod.indxpopl:
                    if liststrgmodl[a] == 'true':
                        for k in range(gmod.numbelem[l]):
                            listydat[cntr, :] = getattr(listgdatobjt[a], liststrgmodl[a] + 'spec')[l][0, :, k]
                            
                            if cntr == cntrline:
                                listlablsbrtspec = listlablsbrtspec[:cntr] + ['Lines'] + listlablsbrtspec[cntr:]
                            else:
                                listlablsbrtspec = listlablsbrtspec[:cntr] + [None] + listlablsbrtspec[cntr:]
                            
                            cntr += 1
                            if k == gmod.numbelem[l] - 1:
                                indxplotelemendd.append(k)
                    else:   
                        for k in range(gmodstat.numbelem[l]):
                            listydat[cntr, :] = getattr(listgdatobjt[a], strgstat + 'spec')[l][:, k]
                            
                            if cntr == cntrline:
                                listlablsbrtspec = listlablsbrtspec[:cntr] + ['Lines'] + listlablsbrtspec[cntr:]
                            else:
                                listlablsbrtspec = listlablsbrtspec[:cntr] + [None] + listlablsbrtspec[cntr:]
                
                            cntr += 1
                            if k == gmodstat.numbelem[l] - 1:
                                indxplotelemendd.append(k)
            ## total model
            if gdat.numblablsbrt > 1:
                listydat[cntr, :] = retr_fromgdat(gdat, gdatmodi, strgstat, liststrgmodl[a], 'sbrtmodlmea%d' % (b), strgpdfn)
                if strgstat == 'pdfn':
                    listyerr[:, cntr, :] = retr_fromgdat(gdat, gdatmodi, strgstat, liststrgmodl[a], 'sbrtmodlmea%d' % (b), strgpdfn, strgmome='errr')
                cntr += 1
           
            if liststrgmodl[a] == 'true':
                listyerr = np.zeros((2, numbplot, gdat.numbener))
            
            # plot energy spectra of the data, background model components and total background
            if gdat.numbener > 1:
                
                listmrkr = ['o', '>', 's', 'h', '*', 'p', 'x']
                for k in range(100):
                    listmrkr.append('x')

                # determine the energy scaling factor
                if specconvunit[0] == 'en00':
                    factener = 1.
                if specconvunit[0] == 'en01':
                    factener = gdat.bctrpara.ener
                if specconvunit[0] == 'en02':
                    factener = gdat.bctrpara.ener**2
                if specconvunit[0] == 'en03':
                    factener = 1.
                    #
                    #
                    #yerr = np.trapz(yerr, gdat.bctrpara.ener)


                xdat = gdat.bctrpara.ener
                cntr = 0
                
                for k in range(listydat.shape[0]):
                    mrkr = listmrkr[cntr]
                    if k == cntrdata:
                        colr = 'black'
                        alph = 1.
                        linestyl = '-'
                    else:
                        colr = retr_colr(gdat, strgstat, liststrgmodl[a])
                        linestyl = '--'
                        alph = 0.5
                   
                    ydat = np.copy(listydat[k, :])
                    yerr = np.copy(listyerr[:, k, :])
                    
                    ydat *= factener
                    yerr *= factener
                    
                    if k == cntrdata and a > 0:
                        continue
                    
                    if liststrgmodl[a] == 'fitt':
                        labl = listlablsbrtspec[k]
                    else:
                        labl = None
                    
                    temp, listcaps, temp = axis.errorbar(xdat, ydat, yerr=yerr, color=colr, marker=mrkr, ls=linestyl, markersize=10, alpha=alph, label=labl)
                    for caps in listcaps:
                        caps.set_markeredgewidth(1)

                    if gdat.numbpixl == 1 and strgstat != 'pdfn':
                        if cntr != cntrline or k in indxplotelemendd:
                            cntr += 1
                    else:
                        cntr += 1

        if gdat.numbener > 1:
            axis.set_xlim([np.amin(gdat.blimpara.ener), np.amax(gdat.blimpara.ener)])
            
            if gdat.typeexpr == 'chan':
                factminm = 1e-1
                factmaxm = 1e2
            elif gdat.typeexpr == 'ferm':
                factminm = 1e1
                factmaxm = 1e-1
            else:
                factminm = 1e-4
                factmaxm = 1e0
            minmydat = factminm * gdat.factylimtbrt[0] * np.amax(listydat[cntrdata, :] * factener)
            maxmydat = factmaxm * gdat.factylimtbrt[1] * np.amax(listydat[cntrdata, :] * factener)
            limtydat = [minmydat, maxmydat]
            axis.set_ylim(limtydat)
            axis.set_yscale('log')
            axis.set_xlabel(gdat.lablenertotl)
            axis.set_xscale('log')
            labl = getattr(gmod.lablpara, 'sbrt' + specconvunit[0] + specconvunit[1] + 'stertotl')
            axis.set_ylabel(labl)
            make_legd(axis, numbcols=2)
            
            plt.tight_layout()
            path = retr_plotpath(gdat, gdatmodi, strgpdfn, strgstat, strgmodl, 'sdenmean%s%s%s' % (namespatmean, specconvunit[0], specconvunit[1]))
            print('Writing to %s...' % path)
            figr.savefig(path)
            plt.close(figr)
        

def retr_factener(strgconvunit, ener):
    
    if strgconvunit == 'en00':
        factener = np.ones_like(ener)
    
    if strgconvunit == 'en01':
        factener = ener
    
    if strgconvunit == 'en02':
        factener = ener**2
    
    if strgconvunit == 'en03':
        factener = np.ones_like(ener)
    
    return factener


def plot_pdfntotlflux():

    minm = 1e-9
    maxm = 10e-9
    numbvarb = 90
    numbparagenrfull = 100000
    numbbins = 40
    alph = 0.5
    
    binssing = np.linspace(minm, maxm, numbvarb + 1)
    meansing = bin_centers_from_edges(binssing)
    deltsing = binssing[1:] - binssing[:-1]
    
    binsdoub = np.linspace(2. * minm, 2. * maxm, 2 * numbvarb)
    meandoub = bin_centers_from_edges(binsdoub)
    deltdoub = binsdoub[1:] - binsdoub[:-1]
    
    blim = np.linspace(minm, 2. * maxm, 2 * numbvarb + 1)
    
    arry = np.empty((2, numbparagenrfull))
    
    minmslop = 1.5
    maxmslop = 3.
    numbslop = 4
    sloparry = np.linspace(minmslop, maxmslop, numbslop)
    for n in range(numbslop):
        slop = sloparry[n]
        for k in range(2):
            arry[k, :] = (np.random.rand(numbparagenrfull) * (maxm**(1. - slop) - minm**(1. - slop)) + minm**(1. - slop))**(1. / (1. - slop))
        
        totl = np.sum(arry, 0)
        
        powrprob = (1. - slop) / (maxm**(1. - slop) - minm**(1. - slop)) * meansing**(-slop)
        
        convprob = convolve(powrprob, powrprob) * deltdoub[0]
        
        indxdoub = np.where(meandoub <= maxm)[0]
        convprobpoly = polyval(polyfit(meandoub[indxdoub], convprob[indxdoub], 8), meandoub[indxdoub])
        
        figr, axis = plt.subplots()
        axis.hist(arry[k, :], blim=blim, alpha=alph, label='$f_1$ (Sampled)', color='b')
        axis.hist(totl, blim=blim, alpha=alph, label='$f_0$ (Sampled)', color='g')
        axis.plot(meansing, powrprob * numbparagenrfull * deltsing, label='$f_1$ (Analytic)', color='b')
        axis.plot(meandoub, convprob * numbparagenrfull * deltdoub[0], label='$f_0$ (Numerically convolved)', color='g')
        
        axis.plot(meandoub[indxdoub], convprobpoly * numbparagenrfull * deltdoub[indxdoub], label='$f_0$ (Fit)', color='r')
    
        axis.set_ylim([0.5, numbsamp])
        axis.set_xlabel('$f$')
        axis.set_xlim([np.amin(bins), np.amax(bins)])
        axis.set_xscale('log')
        axis.set_yscale('log')
        axis.set_ylabel('$N_{samp}$')
        make_legd(axis)
        plt.tight_layout()
        pathfold = str(get_visuals_path() / 'powrpdfn') + os.sep
        path = pathfold + 'powrpdfn%04d.%s' % (n, gdat.typefileplot)
        print('Writing to %s...' % path)
        figr.savefig(path)
        plt.close(figr)
        

def savefigr(gdat, gdatmodi, figr, path):
    
    #if gdatmodi is not None and gdat.numbproc > 1:
    #    gdatmodi.lock.acquire()
    #    print 'Process %d acquiring the lock...' % gdatmodi.indxprocwork 
    
    path = prefix_visual_filename(path)
    pathfold = os.path.dirname(path)
    if pathfold != '':
        os.makedirs(pathfold, exist_ok=True)
    plt.savefig(path)
    
    #if gdatmodi is not None and gdat.numbproc > 1:
    #    gdatmodi.lock.release()
    #    print 'Process %d releasing the lock...' % gdatmodi.indxprocwork 
        

def plot_elemtdim(gdat, gdatmodi, strgstat, strgmodl, strgelemtdimtype, strgelemtdimvarb, indxpoplfrst, strgfrst, \
                                                                                            strgseco, strgtotl, strgmome='pmea', strgpdfn='post'):
    
    gmod = getattr(gdat, strgmodl)
    
    sizelarg = 10
    sizesmll = 1
    
    if strgstat == 'pdfn':
        lablmome = getattr(gdat, 'labl' + strgmome)
    
    figr, axis = plt.subplots(figsize=(gdat.plotsize, gdat.plotsize))

    if strgmodl == 'fitt':
        colrtemp = gmod.colrelem[indxpoplfrst]
        if strgstat == 'pdfn':
            labl = gdat.lablsampdist + ' ' + lablmome
            if strgelemtdimtype == 'bind':
                varb = getattr(gdat, strgmome + strgpdfn + strgtotl)
                varbfrst = gdat.blimpara.strgfrst
                varbseco = getattr(gdat.blimpara, strgseco)
                if strgtotl.startswith('hist') or strgtotl.startswith('exr') or strgtotl.startswith('incr') or np.amax(varb) <= 0.:
                    normtdim = None
                else:
                    normtdim = mpl.colors.LogNorm(0.5, vmax=np.amax(varb))
                imag = axis.pcolor(varbfrst, varbseco, varb.T, cmap='Blues', label=labl, norm=normtdim)
                make_cbar(gdat, axis, imag)
                
            else:
                if gdat.boolcondcatl:
                    varbfrst = np.zeros(gdat.numbprvlhigh)
                    varbseco = np.zeros(gdat.numbprvlhigh)
                    cntr = 0
                    for r in gdat.indxstkscond:
                        if r in gdat.indxprvlhigh:
                            varbfrst[cntr] = gdat.dictglob['poststkscond'][r][strgfrst][indxpoplfrst]
                            varbseco[cntr] = gdat.dictglob['poststkscond'][r][strgseco][indxpoplfrst]
                            cntr += 1
                    axis.scatter(varbfrst, varbseco, alpha=gdat.alphelem, color=colrtemp, label=gdat.lablparagenrscalfull)
        
        if strgstat == 'this' or strgstat == 'mlik':
            if strgelemtdimtype == 'bind':
                nameattr = strgstat + strgtotl
                if not hasattr(gdatmodi, nameattr):
                    plt.close(figr)
                    return
                meanfrst = getattr(gdat.blimpara, strgfrst)
                meanseco = getattr(gdat.blimpara, strgseco)
                hist = getattr(gdatmodi, nameattr)
                if strgtotl.startswith('hist') or strgtotl.startswith('exr') or strgtotl.startswith('incr') or np.amax(hist) <= 0.:
                    normtdim = None
                else:
                    normtdim = mpl.colors.LogNorm(0.5, vmax=np.amax(hist))
                imag = axis.pcolor(meanfrst, meanseco, hist.T, cmap='Blues', label=gdat.lablparagenrscalfull, alpha=gdat.alphhist, norm=normtdim)
            else:
                if not hasattr(gdatmodi, 'this') or not hasattr(gdatmodi.this, strgfrst) or not hasattr(gdatmodi.this, strgseco):
                    plt.close(figr)
                    return
                varbfrst = getattr(gdatmodi.this, strgfrst)[indxpoplfrst]
                varbseco = getattr(gdatmodi.this, strgseco)[indxpoplfrst]
                if len(varbfrst) == 0 or len(varbseco) == 0:
                    varbfrst = np.array([limtfrst[0] * 0.1])
                    varbseco = np.array([limtseco[0] * 0.1])
                axis.scatter(varbfrst, varbseco, alpha=gdat.alphelem, color=colrtemp, label=gdat.lablparagenrscalfull)
    
    # reference elements
    if strgfrst[-4:] in gdat.listnamerefr:
        strgfrsttemp = strgfrst[-4:]
    else:
        strgfrsttemp = strgfrst
    if strgseco[-4:] in gdat.listnamerefr:
        strgsecotemp = strgseco[-4:]
    else:
        strgsecotemp = strgseco
    if hasattr(gdat.refr, strgfrsttemp) and hasattr(gdat.refr, strgsecotemp):
        for q in gdat.indxrefr:
            if strgfrsttemp in gdat.refr.namepara.elem[q] and strgsecotemp in gdat.refr.namepara.elem[q]:
                refrvarbfrst = getattr(gdat.refr, strgfrsttemp)[q]
                refrvarbseco = getattr(gdat.refr, strgsecotemp)[q]
                if len(refrvarbfrst) == 0 or len(refrvarbseco) == 0:
                    refrvarbfrst = np.array([limtfrst[0] * 0.1])
                    refrvarbseco = np.array([limtseco[0] * 0.1])
                axis.scatter(refrvarbfrst, refrvarbseco, alpha=gdat.alphelem, color=gdat.refr.colrelem[q], label=gdat.refr.lablelem[q], s=sizelarg)

    plot_sigmcont(gdat, strgmodl, axis, strgfrst, indxpoplfrst, strgseco=strgseco)
    
    scalfrst = getattr(gmod.scalpara, strgfrst)
    scalseco = getattr(gmod.scalpara, strgseco)

    if scalfrst == 'logt':
        axis.set_xscale('log')
    if scalseco == 'logt':
        axis.set_yscale('log')
    
    axis.set_xlabel(getattr(gmod.labltotlpara, strgfrst))
    axis.set_ylabel(getattr(gmod.labltotlpara, strgseco))
    axis.set_xlim(getattr(gmod.limtpara, strgfrst))
    axis.set_ylim(getattr(gmod.limtpara, strgseco))
    
    make_legd(axis)

    plt.tight_layout()
    if strgstat == 'pdfn':
        strgmometemp = strgmome
    else:
        strgmometemp = ''
    
    nameinte = strgelemtdimvarb + 'tdim/'
    path = retr_plotpath(gdat, gdatmodi, strgpdfn, strgstat, strgmodl, '%s%s' % (strgmometemp, strgtotl), nameinte=nameinte)
    print('    Writing to %s...' % path)
    
    savefigr(gdat, gdatmodi, figr, path)
    plt.close(figr)
    

def plot_sigmcont(gdat, strgmodl, axis, strgfrst, indxpoplfrst, strgseco=None):
    
    if strgfrst == 'deltllik' or strgseco == 'deltllik':
        for pval in gdat.pvalcont:
            if strgfrst == 'deltllik':
                deltlliksigm = scipy.stats.chi2.ppf(1. - pval, gmod.numbparagenrelemsing[indxpoplfrst])
                axis.axvline(deltlliksigm, ls='--', color='black', alpha=0.2) 
            if strgseco == 'deltllik':
                deltlliksigm = scipy.stats.chi2.ppf(1. - pval, gmod.numbparagenrelemsing[indxpoplfrst])
                axis.axhline(deltlliksigm, ls='--', color='black', alpha=0.2) 
    
    print('  Sample plotting completed.')

def plot_gene(gdat, gdatmodi, strgstat, strgmodl, strgpdfn, strgydat, strgxdat, typehist='hist', \
                     indxrefrplot=None, indxydat=None, strgindxydat=None, indxxdat=None, strgindxxdat=None, plottype='none', \
                     meanxdat=None, \
                     scal=None, scalxdat=None, scalydat=None, limtxdat=None, limtydat=None, omittrue=False, nameinte='', \
                     lablxdat='', lablydat='', histodim=False, offslegd=None, booltdim=False, ydattype='totl', boolhistprio=True, \
                     include_artist_limits=False):
   
    gmod = getattr(gdat, strgmodl)
    gmodstat = getattr(gmod, strgstat)

    if strgydat[-8:-5] == 'pop':
        boolelem = True
    else:
        boolelem = False

    if scal is None:
        if scalxdat is None:
            scalxdat = 'linr'
        if scalydat is None:
            scalydat = 'linr'
    else:
        scalxdat = scal
        scalydat = scal

    if histodim:
        figrsize = (gdat.plotsize, 0.8 * gdat.plotsize)
    else:
        figrsize = (gdat.plotsize, gdat.plotsize)

    figr, axis = plt.subplots(figsize=(gdat.plotsize, gdat.plotsize))

    def _norm_ndindex(indx):
        if isinstance(indx, list):
            return tuple(indx)
        return indx
    
    if booltdim:
        xdat = retr_fromgdat(gdat, gdatmodi, strgstat, strgmodl, strgxdat, strgpdfn)
        ydat = retr_fromgdat(gdat, gdatmodi, strgstat, strgmodl, strgydat, strgpdfn)
    else:
        xdat = getattr(gdat.bctrpara, strgxdat[4:])
        if typehist == 'histcorrreca':
            ydat = retr_fromgdat(gdat, gdatmodi, strgstat, strgmodl, 'histcorrreca' + strgydat[4:], strgpdfn)
        else:
            ydat = retr_fromgdat(gdat, gdatmodi, strgstat, strgmodl, strgydat, strgpdfn)
    
    indxxdatnorm = _norm_ndindex(indxxdat)
    indxydatnorm = _norm_ndindex(indxydat)
    if indxxdatnorm is not None:
        xdat = xdat[indxxdatnorm]
    if indxydatnorm is not None:
        ydat = ydat[indxydatnorm]
    
    xerr = np.zeros((2, xdat.size))
    
    if booltdim:
        axis.scatter(xdat, ydat, alpha=gdat.alphelem, color=colr, label=gdat.lablparagenrscalfull)
    else:
        if histodim:
            binsxdat = getattr(gdat.blimpara, strgxdat[4:])
            deltxdat = np.diff(binsxdat)
            xdattemp = bin_centers_from_edges(binsxdat)
   
    if strgmodl == 'fitt':
        if boolelem:
            if strgydat.startswith('cmpl'):
                labl = gmod.lablelem[int(strgydat[-5])]
                colr = gmod.colrelem[int(strgydat[-5])]
            else:
                labl = gmod.lablelem[int(strgydat[-1])]
                colr = gmod.colrelem[int(strgydat[-1])]
        else:
            labl = getattr(gmod, 'labl', strgmodl)
            colr = getattr(gmod, 'colr', 'k')

        if isinstance(colr, np.ndarray):
            if colr.size > 0:
                colr = colr.flatten()[0]
            else:
                colr = 'k'
        if isinstance(colr, list):
            if len(colr) > 0:
                colr = colr[0]
            else:
                colr = 'k'
        
        if strgstat == 'pdfn':
            if typehist == 'histcorrreca':
                yerr = retr_fromgdat(gdat, gdatmodi, strgstat, strgmodl, 'histcorrreca' + strgydat[4:], strgpdfn, strgmome='errr')
            else:
                yerr = retr_fromgdat(gdat, gdatmodi, strgstat, strgmodl, strgydat, strgpdfn, strgmome='errr')
            if indxydatnorm is not None:
                if isinstance(indxydatnorm, tuple):
                    yerr = yerr[(slice(None),) + indxydatnorm]
                else:
                    yerr = yerr[(slice(None), indxydatnorm)]
            
            # label
            if strgydat.startswith('hist'):
                ##  element distribution
                labl = gdat.lablsampdist
            else:
                ##  other
                labl = gdat.lablsampdist
            
            # draw points
            indxerrr = np.where((yerr[0, :] > 0.) | (yerr[1, :] > 0.))[0]
            if indxerrr.size > 0:
                labltemp = None
            else:
                labltemp = labl
            temp, listcaps, temp = axis.errorbar(xdat, ydat, yerr=yerr, xerr=xerr, label=labl, \
                                                                                       marker='o', ls='', markersize=5, color=colr, lw=1, capsize=5)

            # draw error-bar caps 
            if indxerrr.size > 0:
                temp, listcaps, temp = axis.errorbar(xdat[indxerrr], ydat[indxerrr], yerr=yerr[:, indxerrr], xerr=xerr[:, indxerrr], \
                                                                                      marker='o', ls='', markersize=5, color=colr, lw=1, capsize=5)
                for caps in listcaps:
                    caps.set_markeredgewidth(1)

        elif strgstat == 'this' or strgstat == 'mlik':
            
            if strgstat == 'this':
                labl = gdat.lablsamp
            else:
                labl = gdat.lablmlik

            if histodim:
                axis.bar(xdattemp, ydat, deltxdat, label=gdat.lablparagenrscalfull, alpha=0.5, linewidth=1, edgecolor=colr)
            else:
                if plottype == 'errr':
                    yerr = retr_fromgdat(gdat, gdatmodi, strgstat, strgmodl, strgydat, strgpdfn, strgmome='errr')

                    if indxydatnorm is not None:
                        if isinstance(indxydatnorm, tuple):
                            yerr = yerr[(slice(None),) + indxydatnorm]
                        else:
                            yerr = yerr[(slice(None), indxydatnorm)]
                    temp, listcaps, temp = axis.errorbar(xdat, ydat, yerr=yerr, xerr=xerr, \
                                            marker='o', ls='', markersize=5, label=labl, lw=1, capsize=5, color=colr)
                    for caps in listcaps:
                        caps.set_markeredgewidth(1)
                else:
                    axis.plot(xdat, ydat, label=gdat.lablparagenrscalfull, alpha=0.5, color=colr)
    
    # reference histogram
    if not omittrue:
        for q in gdat.indxrefr:
            
            if boolelem:
                if strgydat[-12:-8] in gdat.listnamerefr:
                    name = 'refr' + strgydat[:-12] + 'pop%d' % q + strgydat[-4:]
                else:
                    name = 'refr' + strgydat[:-8] + 'pop%d' % q + strgydat[-4:]
            else:
                name = 'refr' + strgydat
            
            if not hasattr(gdat, name):
                continue
            
            ydattemp = getattr(gdat, name)
            
            ydat = ydattemp
            if indxydatnorm is not None:
                ydat = ydat[indxydatnorm]
            
            if strgydat[-8:-5] == 'pop':
                labl = gdat.refr.lablelem[q]
                colr = gdat.refr.colrelem[q]
            else:
                labl = gdat.refr.labl
                colr = gdat.refr.colr
    
            if histodim:
                axis.bar(xdattemp, ydat, deltxdat, color=colr, label=labl, alpha=gdat.alphhist, linewidth=1, edgecolor=colr)
            else:
                axis.plot(xdat, ydat, color=colr, label=labl, alpha=gdat.alphline)
                           
            if histodim and typehist == 'histcorrreca':
                reca = getattr(gdat.true, 'reca' + strgydat[4:])
                axis.plot(xdattemp, 10. * reca, color='purple', label='PTFN', alpha=gdat.alphline)

            if not boolelem:
                break
    
    # external reference histogram
    if histodim and strgydat == 'histfluxpop0':
        try:
            if gdat.listprefhistfluxlabl is not None:
                for k in range(len(gdat.listprefhistfluxlabl)):
                    if gdat.listprefhistfluxtype[k] == 'shad':
                        axis.plot(gdat.listprefhistfluxflux[k][0], gdat.listprefhistfluxhist[k][0], color='m', label=gdat.listprefhistfluxlabl[k])
                        enerpoly = np.empty(gdat.listprefhistfluxflux[k][1].size + gdat.listprefhistfluxflux[k][2].size)
                        enerpoly[:gdat.listprefhistfluxflux[k][1].size] = gdat.listprefhistfluxflux[k][1]
                        enerpoly[gdat.listprefhistfluxflux[k][1].size:] = gdat.listprefhistfluxflux[k][2][::-1]
                        sbrtpoly = np.empty(gdat.listprefhistfluxflux[k][1].size + gdat.listprefhistfluxflux[k][2].size)
                        sbrtpoly[:gdat.listprefhistfluxflux[k][1].size] = gdat.listprefhistfluxhist[k][1]
                        sbrtpoly[gdat.listprefhistfluxflux[k][1].size:] = gdat.listprefhistfluxhist[k][2][::-1]
                        axis.fill(enerpoly, sbrtpoly, color='m', alpha=0.5)
                    else:
                        axis.errorbar(gdat.listprefhistfluxflux[k], gdat.listprefhistfluxhist[k], label=gdat.listprefhistfluxlabl[k], color='m')
        except:
            pass

    if strgydat.startswith('histcntp'):
        ydattemp = getattr(gmodstat, strgydat)
        axis.bar(xdattemp, ydattemp, deltxdat, color='black', label='Data', alpha=gdat.alphhist, linewidth=1, edgecolor='black')
                
    # axis scales
    if scalxdat == 'logt':
        axis.set_xscale('log')
    if scalydat == 'logt':
        if np.where(ydat > 0.)[0].size > 0:
            axis.set_yscale('log')
    
    # axis labels
    axis.set_xlabel(lablxdat)
    axis.set_ylabel(lablydat)

    # superimpose prior on the feature
    ptch = None
    line = None

    if strgydat.startswith('hist') and strgydat != 'histdefl' and strgydat != 'histdeflelem' and boolhistprio:
        if strgydat[-8:-5] == 'pop':
            strgtemp = strgydat[4:-8]
            if strgtemp in gmod.namepara.genrelem[int(strgydat[-5])]:
                xdatprio = getattr(gmod, strgxdat + 'prio')
                if gdat.typedata == 'simu' and not omittrue:
                    for q in gdat.indxrefr:
                        if gdat.refr.numbelem[q] == 0:
                            continue
                        if strgtemp in gmod.namepara.genrelem[q]:
                            truexdatprio = getattr(gdat.true, strgxdat + 'prio')
                            trueydatsupr = getattr(gdat.true, strgydat + 'prio')
                            trueydatsupr = retr_fromgdat(gdat, gdatmodi, strgstat, 'true', strgydat + 'prio', strgpdfn)
                            axis.plot(truexdatprio, trueydatsupr, ls='-', alpha=gdat.alphline, color=gdat.refr.colrelem[q])

                if strgmodl != 'true':
                    ydatsupr = retr_fromgdat(gdat, gdatmodi, strgstat, 'fitt', strgydat + 'prio', strgpdfn)
                    if strgstat == 'pdfn':
                        yerrsupr = retr_fromgdat(gdat, gdatmodi, strgstat, 'fitt', strgydat + 'prio', strgpdfn, strgmome='errr')
                        labl = gdat.lablsampdist + ' hyper-distribution'
                        ptch, line = tdpy.plot_braz(axis, xdatprio, ydatsupr, yerr=yerrsupr, lcol='lightgrey', dcol='grey', labltotl=labltotl)
                    else:
                        axis.plot(xdatprio, ydatsupr, ls='--', alpha=gdat.alphline, color=gmod.colrelem[int(strgydat[-5])])
   
    for name, valu in gdat.refr.__dict__.items():
        if name[8:12] == 'hist' and name[12:16] == strgydat[4:] and name[16:19] == 'pop' and int(name[-1]) == indxpopltemp:
            colr = getattr(gdat, name + 'colr')
            linestyl = getattr(gdat, name + 'linestyl')
            axis.plot(valu[0, :], valu[1, :], ls=linestyl, color=colr)

    if strgydat.startswith('hist') and strgydat[4:-8] == 'deltllik':
        plot_sigmcont(gdat, strgmodl, axis, strgxdat[4:], int(strgydat[-1]))
   
    if indxydat is not None:
        strgydat += strgindxydat
    
    if indxxdat is not None:
        strgxdat += strgindxxdat
    
    if limtxdat is not None:
        axis.set_xlim(limtxdat)
    else:
        axis.set_xlim([np.amin(xdat), np.amax(xdat)])
    if limtydat is not None:
        lower, upper = limtydat
        if include_artist_limits:
            data_lower, data_upper = axis.dataLim.intervaly
            if np.isfinite(data_lower) and np.isfinite(data_upper):
                lower = min(lower, 1.05 * data_lower)
                upper = max(upper, 1.05 * data_upper)
        axis.set_ylim([lower, upper])
    else:
        axis.set_ylim([np.amin(ydat), np.amax(ydat)])
    
    if ydattype != 'totl':
        strgydat += ydattype

    if strgxdat in ('bctrxpos', 'bctrypos'):
        from matplotlib.ticker import FuncFormatter, MaxNLocator

        angle_factor = getattr(gdat, 'anglfact', 1.)
        axis.xaxis.set_major_locator(MaxNLocator(nbins=5))
        axis.xaxis.set_major_formatter(FuncFormatter(lambda value, position: '%.2g' % (value * angle_factor)))
    
    #print('Legend failed when')
    #print('strgstat')
    #print(strgstat)
    #print('strgmodl')
    #print(strgmodl)
    #print('strgydat')
    #print(strgydat)
    #raise Exception('')
    
    make_legd(axis, offs=offslegd, ptch=ptch, line=line)

    plt.tight_layout()
    if typehist == 'histcorrreca':
        path = retr_plotpath(gdat, gdatmodi, strgpdfn, strgstat, strgmodl, 'histcorrreca' + strgydat[4:], nameinte=nameinte)
    else:
        path = retr_plotpath(gdat, gdatmodi, strgpdfn, strgstat, strgmodl, strgydat, nameinte=nameinte)
    print('    Writing to %s...' % path)
    savefigr(gdat, gdatmodi, figr, path)
    plt.close(figr)


def plot_scatassc(gdat, gdatmodi, strgstat, strgmodl, strgpdfn, q, l, strgfeat, plotdiff=False):
    
    if plotdiff:
        figrsize = (gdat.plotsize, 0.7 * gdat.plotsize)
    else:
        figrsize = (gdat.plotsize, gdat.plotsize)
    figr, axis = plt.subplots(1, 1, figsize=figrsize)
    
    # prepare data to be plotted
    xdat = np.copy(getattr(gdat.refr, strgfeat)[q][0, :])
    xerr = tdpy.retr_errrvarb(getattr(gdat.refr, strgfeat)[q])
   
    ydat = retr_fromgdat(gdat, gdatmodi, strgstat, strgmodl, strgfeat + 'asscpop%dpop%d' % (q, l), strgpdfn)
    
    yerr = np.zeros((2, ydat.size))
    if strgstat == 'pdfn':
        yerr = retr_fromgdat(gdat, gdatmodi, strgstat, strgmodl, strgfeat + 'asscpop%dpop%d' % (q, l), strgpdfn, strgmome='errr')
    
    if plotdiff:
        ydat = 100. * (ydat - xdat) / xdat
    
    # handle the case when there is a single reference element
    if yerr.ndim == 1:
        ydat = np.array([ydat])
        yerr = yerr[:, None]
    
    # plot all associations
    if plotdiff:
        indx = np.where(ydat > -100.)[0]
    else:
        indx = np.where(ydat > 0.)[0]
    if indx.size > 0:
        axis.errorbar(xdat[indx], ydat[indx], ls='', yerr=yerr[:, indx], xerr=xerr[:, indx], lw=1, marker='o', markersize=5, color='black')
    
    if plotdiff:
        axis.axhline(0., ls='--', alpha=gdat.alphline, color='black')
    else:
        axis.plot(binsplot, binsplot, ls='--', alpha=gdat.alphline, color='black')
    
    lablxdat = getattr(gmod.lablpara, strgfeat + 'refr')
    lablydat = getattr(gmod.lablpara, strgfeat + 'paragenrscalfull')
    axis.set_xlabel(lablxdat)
    axis.set_ylabel(lablydat)
    boollogtxaxi = False
    boollogtyaxi = False
    if indx.size > 0 and scal == 'logt':
        if not plotdiff:
            axis.set_yscale('log')
            boollogtyaxi = True
        axis.set_xscale('log')
        boollogtaxis = True
   
    if plotdiff:
        limtydat = np.array([-100., 100.])
    else:
        limtydat = np.array([minmplot, maxmplot])
    limtxdat = [minmplot, maxmplot]
    
    # overplot text
    if 'etag' in gdat.refr.namepara.elem[q]:
        for k in range(indx.size):
            if boollogtxaxi:
                sizexoff = 0.01 * xdat[indx[k]]
            else:
                sizexoff = 0.01 * (limtxdat[1] - limtxdat[0])
            if boollogtyaxi:
                sizeyoff = 0.01 * ydat[indx[k]]
            else:
                sizeyoff = 0.01 * (limtydat[1] - limtydat[0])
            axis.text(xdat[indx[k]] + sizexoff, ydat[indx[k]] + sizeyoff, gdat.refretag[q][indx[k]], verticalalignment='center', horizontalalignment='center', \
                                                                                                                                                        color='red', fontsize=1)

    axis.set_ylim(limtydat)
    axis.set_xlim(limtxdat)
   
    plt.tight_layout()
    if plotdiff:
        strgtype = 'diff'
    else:
        strgtype = ''
    path = retr_plotpath(gdat, gdatmodi, strgpdfn, strgstat, strgmodl, 'scatassc' + strgfeat + '%spop%dpop%d' % (strgtype, q, l), nameinte='assc')
    savefigr(gdat, gdatmodi, figr, path)
    plt.close(figr)


def plot_scatcntp(gdat, gdatmodi, strgstat, strgmodl, strgpdfn, indxdqltplot, indxenerplot=None):
    
    gmod = getattr(gdat, strgmodl)
    
    if indxenerplot is None:
        xdat = gdat.cntpdata[:, :, indxdqltplot].flatten()
        nameplot = 'scatcntpevt%d' % (indxdqltplot)
        if strgstat == 'pdfn':
            indxvarb = [slice(None), slice(None), indxdqltplot]
    else:
        xdat = gdat.cntpdata[indxenerplot, :, indxdqltplot]
        nameplot = 'scatcntpen%02devt%d' % (indxenerplot, indxdqltplot)
        if strgstat == 'pdfn':
            indxvarb = [indxenerplot, slice(None), indxdqltplot]
    try:
        ydat = retr_fromgdat(gdat, gdatmodi, strgstat, strgmodl, 'cntpmodl', strgpdfn)
        if indxenerplot is None:
            ydat = ydat[:, :, indxdqltplot].flatten()
        else:
            ydat = ydat[indxenerplot, :, indxdqltplot]
        if strgstat == 'pdfn':
            yerr = retr_fromgdat(gdat, gdatmodi, strgstat, strgmodl, 'cntpmodl', strgpdfn, strgmome='errr', indxvarb=indxvarb)
    except AttributeError as excp:
        print('Warning: skipping count scatter plot due to unavailable model product: %s' % str(excp))
        return

    figr, axis = plt.subplots(figsize=(gdat.plotsize, gdat.plotsize))
    colr = gmod.colr

    if indxenerplot is None and gdat.numbpixl == 1 and gdat.numbener > 1:
        xener = np.asarray(gdat.bctrpara.ener)
        profiles = getattr(gmod, 'spectype', ())
        time_series = profiles is not None and len(profiles) > 0 and all(
            profile in FLARE_PROFILE_PARAMETERS or profile in ROTATING_SPOT_PARAMETERS
            for profile in profiles
        )
        if time_series:
            lablxaxi = 'Time'
        elif gdat.typeexpr == 'fire':
            xener = 1e-6 * xener
            lablxaxi = r'$1 / \lambda$ [$\mu$m$^{-1}$]'
        else:
            lablxaxi = '$%s$ [%s]' % (gdat.lablener, gdat.strgenerunit)
        cntpdata = gdat.cntpdata[:, 0, indxdqltplot]
        cntpmodl = ydat.reshape(gdat.numbener)
        colrmodl = 'tab:blue'
        axis.plot(xener, cntpdata, marker='.', linestyle='none', color='black', label='Data')
        if strgstat == 'pdfn':
            yerr = np.asarray(yerr).reshape(-1, gdat.numbener)
            if yerr.shape[0] == 1:
                yerr = yerr[0]
            axis.errorbar(xener, cntpmodl, yerr=yerr, marker='o', \
                          markersize=3, color=colrmodl, capsize=3, label='Model')
        else:
            axis.plot(xener, cntpmodl, lw=1.8, color=colrmodl, label='Model')

        enerfact = 1e-6 if gdat.typeexpr == 'fire' and not time_series else 1.
        limtener = (np.amin(xener), np.amax(xener))
        if gdat.typedata == 'simu' and hasattr(gdat, 'refr') and hasattr(gdat.refr, 'dictelem'):
            boollabl = True
            for l in gmod.indxpopl:
                if gmod.typeelem[l].startswith('lghtline') and 'elin' in gdat.refr.dictelem[l]:
                    for elin in np.asarray(gdat.refr.dictelem[l]['elin']).reshape(-1):
                        # reference arrays can be padded beyond the true catalog size
                        if not limtener[0] <= elin * enerfact <= limtener[1]:
                            continue
                        axis.axvline(elin * enerfact, color='tab:green', ls='--', alpha=0.9, \
                                     label='True line' if boollabl else None)
                        boollabl = False

        if gdatmodi is not None and hasattr(gdatmodi, strgstat):
            gmodstat = getattr(gdatmodi, strgstat)
            if hasattr(gmodstat, 'dictelem'):
                boollabl = True
                for l in gmod.indxpopl:
                    if gmod.typeelem[l].startswith('lghtline') and 'elin' in gmodstat.dictelem[l]:
                        for elin in np.atleast_1d(gmodstat.dictelem[l]['elin']):
                            axis.axvline(elin * enerfact, color='tab:orange', ls=':', lw=1.5, alpha=0.9, \
                                         label='Fitted line' if boollabl else None)
                            boollabl = False
        axis.set_xlabel(lablxaxi)
        axis.set_ylabel('Counts per time bin' if time_series else 'Counts per spectral bin')
        if strgstat == 'this' and gdatmodi is not None and hasattr(gdatmodi, 'cntrswep'):
            from .plotting import animation_phase_label
            axis.set_title(
                animation_phase_label(
                    dict(cntrswep=gdatmodi.cntrswep,
                         boolburn=gdatmodi.cntrswep < gdat.numbburn),
                    maximum_sweeps=gdat.numbswep,
                ),
                loc='left',
            )
        # fixed, data-based limits keep animation frames comparable from the prior draw onward
        rangdata = np.ptp(cntpdata)
        axis.set_ylim(min(0., np.amin(cntpdata)) - 0.03 * rangdata, np.amax(cntpdata) + 0.12 * rangdata)
        axis.set_xlim(limtener[0] - 0.02 * np.ptp(xener), limtener[1] + 0.02 * np.ptp(xener))
        make_legd(axis)
        plt.tight_layout()
        path = retr_plotpath(gdat, gdatmodi, strgpdfn, strgstat, strgmodl, nameplot)
        savefigr(gdat, gdatmodi, figr, path)
        plt.close(figr)
        return

    if strgstat == 'pdfn':
        axis.errorbar(xdat, ydat, yerr=yerr, marker='o', ls='', markersize=5, color=gmod.colr, capsize=5)
    else:
        axis.plot(xdat, ydat, marker='o', ls='', markersize=5, color=gmod.colr)
    if hasattr(gdat.blimpara, 'cntpdata'):
        gdat.limtcntpdata = [gdat.blimpara.cntpdata[0], gdat.blimpara.cntpdata[-1]]
    else:
        cntpplot = np.concatenate((np.ravel(xdat), np.ravel(ydat)))
        cntpplot = cntpplot[finite_positive_mask(cntpplot)]
        if cntpplot.size > 0:
            gdat.limtcntpdata = [0.8 * np.amin(cntpplot), 1.2 * np.amax(cntpplot)]
        else:
            gdat.limtcntpdata = [1e-3, 1.]
        if gdat.limtcntpdata[0] == gdat.limtcntpdata[1]:
            gdat.limtcntpdata = [0.8 * gdat.limtcntpdata[0], 1.2 * gdat.limtcntpdata[1]]
    axis.set_xlim(gdat.limtcntpdata)
    axis.set_ylim(gdat.limtcntpdata)
    axis.set_ylabel('$k^{modl}$')
    axis.set_xlabel('$k^{data}$')
    axis.set_xscale('log')
    axis.set_yscale('log')
    plt.tight_layout()

    path = retr_plotpath(gdat, gdatmodi, strgpdfn, strgstat, strgmodl, nameplot)
    savefigr(gdat, gdatmodi, figr, path)
    plt.close(figr)
    
    
def plot_indxprox(gdat):

    numbbins = 40
    numbfluxprox = len(gdat.indxpixlprox)
    blim = np.empty((gdat.numbprox, numbbins + 1))
    indxpixlproxsize = np.empty((numbfluxprox, gdat.numbpixlfull))
    for h in gdat.indxprox:
        for j in gdat.indxpixlfull:
            indxpixlproxsize[h, j] = gdat.indxpixlprox[h][j].size
        bins[h, :] = np.logspace(np.log10(np.amin(indxpixlproxsize[h, :])), np.log10(np.amax(indxpixlproxsize[h, :])), numbbins + 1)
    
    figr, axis = plt.subplots(figsize=(gdat.plotsize, gdat.plotsize))
    for h in gdat.indxprox:
        axis.hist(indxpixlproxsize[h, :], blim=blim[h, :], log=True, label='Flux bin %d' % h, alpha=gdat.alphhist)
    axis.set_xscale('log')
    axis.axvline(gdat.numbpixlfull, label='ROI', ls='--')
    axis.set_xlabel('Number of pixels')
    axis.set_ylabel("Number of tables")
    make_legd(axis)
    plt.tight_layout()
    figr.savefig(gdat.pathplotcnfg + 'init/indxprox.%s' % gdat.typefileplot)
    plt.close()
    
    
def plot_psfn_type():
    
    devi = np.linspace(0., 5., 100)
    y = np.zeros((x.size, 5))

    figr, axis = plt.subplots(figsize=(gdat.plotsize, gdat.plotsize))
    singgaus = retr_singgaus(devi, 0.25)
    axis.plot(devi, singgaus, label='Single Gaussian')

    singking = retr_singking(devi, 0.25, 10.)
    axis.plot(devi, singking, label='Single King')

    doubgaus = retr_doubgaus(devi, 0.1, 0.25, 1.)
    axis.plot(devi, doubgaus, label='Double Gaussian')

    gausking = retr_gausking(devi, 0.1, 0.25, 1., 10.)
    axis.plot(devi, gausking, label='Gaussian + King')

    doubking = retr_doubking(devi, 0.1, 0.25, 10., 1., 5.)
    axis.plot(devi, doubking, label='Double King')

    make_legd(axis)
    axis.set_xscale('log')
    axis.set_yscale('log')
    axis.set_ylim([1e-3, None])
    
    
def plot_evidtest():
    
    minmgain = -1.
    maxmgain = 5.
    minmdevi = 0.
    maxmdevi = 5.
    gain = np.linspace(minmgain, maxmgain, 100)
    devi = np.linspace(minmdevi, maxmdevi, 100)

    evid = np.log(np.sqrt(1. + np.exp(2. * gain[None, :])) * np.exp(-devi[:, None]**2 / 2. / (1. + 1. / np.exp(2. * gain[None, :]))))
    
    figr, axis = plt.subplots(figsize=(gdat.plotsize, gdat.plotsize))
    figr.suptitle('Log-Bayesian Evidence For Lower-Dimension Model', fontsize=18)
    imag = axis.imshow(evid, extent=[minmgain, maxmgain, minmdevi, maxmdevi], cmap='winter', origin='lower')
    cset1 = plt.contourf(gain, devi, evid, cmap='winter')
    axis.set_xlabel('Information gain')
    axis.set_ylabel('Goodness of fit')
    plt.colorbar(imag, ax=axis, fraction=0.03)

    plt.tight_layout()
    figr.savefig(gdat.pathplotcnfg + 'evidtest.%s' % gdat.typefileplot)
    plt.close(figr)
    
    
def plot_histxposyposelemstkd(gdat, strgpdfn, indxpoplplot, strgbins, strgfeat=None):
    
    if strgfeat is not None:
        numbparaplot = gdat.numbbinsplot
    else:
        numbparaplot = 1

    if strgbins == 'cumu':
        numbrows = 1
        numbcols = 1
    else:
        numbcols = 2
        if strgbins == 'full':
            numbrows = numbparaplot / 2
        else:
            numbrows = 2
    
    histxposyposelemstkd = getattr(gdat, strgpdfn + 'histxposyposelemstkd')
    histxposyposelemstkdpopl = np.asarray(histxposyposelemstkd[indxpoplplot])
    if histxposyposelemstkdpopl.size == 0:
        print('Skipping stacked spatial histogram plot because histogram array is empty.')
        return

    figr, axgr = plt.subplots(numbrows, numbcols, figsize=(numbcols * gdat.plotsize, numbrows * gdat.plotsize), sharex='all', sharey='all')
    if numbrows == 1:
        axgr = [axgr]            
    for a, axrw in enumerate(axgr):
        if numbcols == 1:
            axrw = [axrw]
        for b, axis in enumerate(axrw):
            if strgfeat is not None:
                h = a * 2 + b
                if strgbins == 'full':
                    indxlowr = h
                    indxuppr = h + 1
                elif strgbins == 'cumu':
                    indxlowr = 0
                    indxuppr = numbparaplot
                else:
                    if h < 3:
                        indxlowr = 2 * h
                        indxuppr = 2 * (h + 1)
                    else:
                        indxlowr = 2 * h
                        indxuppr = numbparaplot
                histtemp = np.asarray(histxposyposelemstkdpopl)
                while histtemp.ndim > 3:
                    histtemp = np.sum(histtemp, axis=-1)
                if histtemp.ndim < 3:
                    continue
                temp = np.sum(histtemp[:, :, indxlowr:indxuppr], 2).T
            else:
                temp = np.asarray(histxposyposelemstkdpopl)
                while temp.ndim > 2:
                    temp = np.sum(temp, axis=-1)
                temp = temp.T
                
            if np.where(temp > 0.)[0].size > 0:
                imag = axis.imshow(temp, interpolation='nearest', origin='lower', cmap='BuPu', \
                                                            extent=gdat.exttrofi, norm=mpl.colors.LogNorm(vmin=0.5, vmax=None))
            else:
                imag = axis.imshow(temp, interpolation='nearest', origin='lower', cmap='BuPu', extent=gdat.exttrofi)
                
            if strgfeat is not None:
                blim = getattr(gdat.blimpara, strgfeat)
            
            # superimpose reference elements
            for q in gdat.indxrefr:
                if gdat.refr.numbelem[q] == 0:
                    continue
                reframpl = getattr(gdat.refr, gdat.refr.nameparagenrelemampl[q])
                if strgfeat in gdat.refr.namepara.elem[q]:
                    refrfeat = getattr(gdat.refr, strgfeat)[q]
                    if len(refrfeat) > 0:
                        indxelem = np.where((bins[indxlowr] < refrfeat[0, :]) & (refrfeat[0, :] < bins[indxuppr]))[0]
                    else:
                        indxelem = np.array([])
                else:
                    indxelem = np.arange(gdat.refr.numbelem[q])
                mrkrsize = retr_mrkrsize(gdat, strgmodl, reframpl[q][0, indxelem], gdat.refr.nameparagenrelemampl[q])

                if indxelem.size > 0:
                    axis.scatter(gdat.anglfact * gdat.refr.dictelem[q]['xpos'][0, indxelem], gdat.anglfact * gdat.refr.dictelem[q]['ypos'][0, indxelem], \
                                                s=mrkrsize, alpha=gdat.alphelem, marker=gdat.refrlistmrkrhits[q], lw=2, color=gdat.refr.colrelem[q])

            if a == numbrows - 1:
                axis.set_xlabel(gdat.lablxpostotl)
            else:
                axis.set_xticklabels([])
            if b == 0:
                axis.set_ylabel(gdat.lablypostotl)
            else:
                axis.set_yticklabels([])

            draw_frambndr(gdat, axis)
            
            if strgbins != 'cumu':
                titl = tdpy.mexp(bins[indxlowr]) + ' < $%s$ < ' % lablfeat + tdpy.mexp(bins[indxuppr])
                axis.set_title(titl)
    
    if strgfeat is not None:
        lablfeattotl = getattr(gmod.lablpara, strgfeat + 'totl')
        plt.figtext(0.5, 0.95, '%s' % lablfeattotl, ha='center', va='center')
    axiscomm = figr.add_axes([0.87, 0.2, 0.02, 0.6])
    cbar = figr.colorbar(imag, cax=axiscomm)

    plt.subplots_adjust()
    #plt.subplots_adjust(left=0.18, top=.9, right=0.82, bottom=0.15, hspace=0.08, wspace=0.08)
    if strgbins == 'cumu':
        strgtemp = ''
    else:
        strgtemp = strgfeat
    path = getattr(gdat, 'path' + strgpdfn + 'finl') + 'histxposyposelemstkd%s%spop%d' % (strgbins, strgtemp, indxpoplplot) + '.%s' % gdat.typefileplot
    figr.savefig(path)
    plt.close(figr)
       
    
def plot_king(gdat):

    angl = rad2deg(gdat.blimpara.angl)

    figr, axgr = plt.subplots(1, 2, figsize=(2 * gdat.plotsize, gdat.plotsize))
    figr.suptitle('King Function', fontsize=20)
    for k, axis in enumerate(axgr):
        if k == 0:
            sigmlist = [0.25]
            gammlist = [1.01, 2.5, 10.]
        else:
            sigmlist = [0.1, 0.25, 1.]
            gammlist = [2.]
        for sigm in sigmlist:
            for gamm in gammlist:
                axis.plot(angl, retr_singking(angl, sigm, gamm), label=r'$\sigma = %.4g, \gamma = %.3g$' % (sigm, gamm))
        make_legd(axis)
        axis.set_yscale('log')
        axis.set_xlabel(gdat.labltotlpara.gang)
        axis.set_xlabel(r'$\mathcal{K}$')
        
    plt.tight_layout()
    figr.savefig(gdat.pathplotcnfg + 'king.%s' % gdat.typefileplot)
    plt.close(figr)
    
   
def plot_intr(gdat):
    
    if gdat.typeverb > 0:
        print('Making PCAT introductory plots...')

    #plot_grap(plottype='meta', typeverb=1)
    plot_grap(plottype='lght0000', typeverb=1)
    #plot_grap(plottype='lght0001', typeverb=1)
    #plot_grap(plottype='lght0002', typeverb=1)
    #plot_grap(plottype='lght0003', typeverb=1)
    #plot_grap(plottype='lens0000', typeverb=1)
    plot_grap(plottype='lens0001', typeverb=1)
    
    with plt.xkcd():

        from matplotlib import patheffects
        mpl.rcParams['path.effects'] = [patheffects.withStroke(linewidth=0)]

        figr, axis = plt.subplots(figsize=(2 * gdat.plotsize, gdat.plotsize))

        catl = np.arange(80)
        probcatl = pss.pmf(catl, 30.) + 0.5 * pss.pmf(catl, 60.)
        axis.plot(catl, probcatl)
        axis.set_xticks([10, 30, 60])
        axis.set_xticklabels(["Crackpot's Catalog", "Best-fit catalog", "Not-so-best-fit catalog"])
        axis.set_yticks([])
        text = axis.set_title("Exploring the catalog space with Probabilistic cataloging")
        text.set_position([.5, 1.05])
        axis.set_xlabel('Catalog index')
        axis.set_ylabel("Probability")
        
        axis.tick_params(axis='x', colors='#B6E954')
        axis.tick_params(axis='y', colors='#B6E954')
        axis.spines['bottom'].set_color('#B6E954')
        axis.spines['top'].set_color('#B6E954') 
        axis.spines['right'].set_color('#B6E954')
        axis.spines['left'].set_color('#B6E954')
        axis.yaxis.label.set_color('#B6E954')
        axis.xaxis.label.set_color('#B6E954')
        axis.title.set_color('#B6E954')

        axis.set_axis_bgcolor('black')
        figr.set_facecolor('black')
        plt.tight_layout()
        figr.savefig(gdat.pathvisu + 'talkintr.%s' % gdat.typefileplot, facecolor=figr.get_facecolor())
        plt.close()  
        
        
def plot_psfn(gdat, gdatmodi, strgstat, strgmodl):

    gmod = getattr(gdat, strgmodl)
    gdatobjt = retr_gdatobjt(gdat, gdatmodi, strgmodl)
    gmodstat = getattr(gdatobjt, strgstat)
    
    figr, axis = plt.subplots(figsize=(gdat.plotsize, gdat.plotsize))
    for i in gdat.indxener:
        for m in gdat.indxdqlt:
            for k in range(gdat.numbprox + 1):
                if k == 0 or k == gdat.numbprox:
                    alph = 1.
                    colr = 'b'
                    if k == 0:
                        labl = 'Dimmest PS'
                    else:
                        labl = 'Brightest PS'
                else:
                    alph = 0.2
                    labl = None
                    colr = 'black'
                axis.plot(gdat.blimpara.angl * gdat.anglfact, gdat.blimpara.prox[k] * gmodstat.psfn[i, :, m], label=labl, color=colr, alpha=alph)
                axis.set_xlim([np.amin(gdat.blimpara.angl) * gdat.anglfact, np.amax(gdat.blimpara.angl) * gdat.anglfact])
                if k > 0:
                    axis.axvline(gdat.anglfact * gdat.maxmangleval[k-1], ls='--', alpha=alph, color=colr)
            axis.set_yscale('log')
            axis.set_xlabel(gdat.labltotlpara.gang)
            axis.set_ylabel(gdat.lablsbrttotl)
            
            limt = gdat.specfraceval * np.amax(gdat.blimpara.prox[0] * gmodstat.psfn[i, :, m])

            if limt != 0.:
                axis.axhline(limt, color='red', ls=':', label='Flux floor')
            
            make_legd(axis)

            plt.tight_layout()
            name = 'psfn'
            if gdat.numbener > 1:
                name += 'en%02d' % i
            if gdat.numbdqlt > 1:
                name += 'evt%d' % m
            figr.savefig(gdat.pathinit + name + '.%s' % gdat.typefileplot)
            plt.close(figr)


def plot_mosa(gdat, strgpdfn):

    # empty global object
    gdatmodi = tdpy.gdatstrt()
    gdatmodi.this = tdpy.gdatstrt()
    gmod = getattr(gdat, 'fitt', gdat)
    
    listparagenrscalfull = getattr(gdat, 'list' + strgpdfn + 'paragenrscalfull')
    listparagenrunitfull = getattr(gdat, 'list' + strgpdfn + 'paragenrunitfull')

    numbrows = 3
    numbcols = 2
    numbsampmosa = numbrows * numbcols
    if numbsampmosa <= gdat.numbsamptotl:
        indxsampmosa = np.random.choice(gdat.indxsamptotl, size=numbsampmosa, replace=False)
        for l in gmod.indxpopl:
            for i in gdat.indxener:
                for m in gdat.indxdqltplot:
                    
                    figr, axgr = plt.subplots(numbrows, numbcols, figsize=(numbcols * gdat.plotsize, numbrows * gdat.plotsize))
                    for a, axrw in enumerate(axgr):
                        for b, axis in enumerate(axrw):
                            
                            n = indxsampmosa[numbcols*a+b]
                            gdatmodi.this.paragenrscalfull = listparagenrscalfull[n, :].flatten()
                            gdatmodi.this.paragenrunitfull = listparagenrunitfull[n, :].flatten()
                            if gmod.numbpopl > 0:
                                gdatmodi.this.indxelemfull = getattr(gdat, 'list' + strgpdfn + 'indxelemfull')[n]
                                proc_samp(gdat, gdatmodi, 'this', 'fitt')

                            if a == numbrows - 1:
                                axis.set_xlabel(getattr(gdat, 'lablxpostotl', '$x$'))
                            else:
                                axis.set_xticklabels([])
                            if b == 0:
                                axis.set_ylabel(getattr(gdat, 'lablypostotl', '$y$'))
                            else:
                                axis.set_yticklabels([])
                            
                            imag = retr_imag(gdat, axis, gdat.cntpdata, '', 'fitt', 'cntpdata', i, m)
                            supr_fram(gdat, gdatmodi, 'this', 'fitt', axis, l)
                    
                    if gdat.boolbinsener:
                        plt.figtext(0.5, 0.93, gdat.strgener[i], ha='center', va='center')
                    axiscomm = figr.add_axes([0.92, 0.1, 0.02, 0.8])
                    cbar = figr.colorbar(imag, cax=axiscomm)
                    valutickmajr = getattr(getattr(gdat, 'valutickmajrpara', None), 'cntpdata', None)
                    labltickmajr = getattr(getattr(gdat, 'labltickmajrpara', None), 'cntpdata', None)
                    if valutickmajr is not None:
                        cbar.set_ticks(valutickmajr)
                    if labltickmajr is not None and valutickmajr is not None:
                        cbar.set_ticklabels(labltickmajr)
                    plt.subplots_adjust()
                    #plt.subplots_adjust(left=0.1, top=.91, hspace=0.03, wspace=0.1, bottom=0.09)
                    if l == 1:
                        strg = ''
                    else:
                        strg = 'pop%d' % l
                    pathfinl = getattr(gdat, 'path' + strgpdfn + 'finl')
                    if m is None:
                        path = pathfinl + 'mosa' + strg + 'en%02dA.%s' % (gdat.indxenerincl[i], gdat.typefileplot)
                    else:
                        path = pathfinl + 'mosa' + strg + 'en%02ddqlt%d.%s' % (gdat.indxenerincl[i], gdat.indxdqltincl[m], gdat.typefileplot)
                    figr.savefig(path)
                    plt.close(figr)
    else:
        if gdat.typeverb > 0:
            print('Skipping the mosaic plot...')


def plot_grap(plottype, typeverb=0):
        
    import networkx as nx

    figr, axis = plt.subplots(figsize=(6, 6))

    grap = nx.DiGraph()
    if plottype == 'meta':
        listcolr = ['black', 'olive', 'black', 'olive', 'olive', 'black', 'olive', 'magenta']


    if plottype == 'lens0001':
        listcolr = ['olive', 'olive', 'black', 'magenta', 'magenta', 'magenta', 'magenta', 'magenta', 'olive', 'olive', 'olive', 'olive', 'olive', \
                                                                                                                                        r'black', 'olive', 'black']

    if plottype == 'lght0000':
        listcolr = [r'olive', r'black', r'magenta', r'magenta', 'magenta', r'magenta', r'olive', r'olive', r'black', r'olive', r'olive', r'black', r'olive']
    



    if plottype == 'lght0001':
        listcolr = ['black', 'olive', 'black', 'olive', 'olive', 'black', 'olive', 'olive', 'olive', 'magenta', 'magenta', 'magenta', 'magenta', 'black']

    if plottype == 'lght0002':
        listcolr = ['black', 'olive', 'black', 'olive', 'olive', 'black', 'olive', 'olive', 'olive', 'olive', 'magenta', \
                                                                                                    'magenta', 'magenta', 'magenta', 'magenta', 'black']
    if plottype == 'lght0003':
        listcolr = ['black', 'black', 'black', 'olive', 'black', 'olive', 'olive', 'black', 'olive', \
                                                                                                    'olive', 'olive', 'magenta', 'magenta', 'magenta', 'magenta']
    
    if plottype == 'lens0000':
        listcolr = ['olive', 'black', 'black', 'olive', 'olive', 'olive', 'olive', 'black', 'olive', 'magenta', 'magenta', 'magenta']


    if plottype.startswith('meta'):
        grap.add_edges_from([ \
                             ('meanelem', 'numbelem'), \
                             ('modl','data'), \
                             ('psfp', 'modl'), \
                             ('feat','modl'), \
                             ('numbelem','feat'), \
                             ('amplslop', 'ampl'), \
                            ])
    
    if plottype.startswith('lght') or plottype.startswith('lens'):
        grap.add_edges_from([ \
                             ('meanelem', 'numbelem'), \
                             ('modl','data'), \
                             ('psfp', 'modl'), \
                             ('bacp', 'modl'), \
                             ('xpos','modl'), \
                             ('ypos','modl'), \
                             ('numbelem','xpos'), \
                             ('numbelem','ypos'), \
                            ])
    
    if plottype.startswith('lght'):
        grap.add_edges_from([ \
                             ('amplslop', 'ampl'), \
                             ('ampl', 'modl'), \
                             ('numbelem','ampl'), \
                             ('numbelem', 'sind'), \
                             ('sind','modl'), \
                            ])
    
    if plottype.startswith('lens'):
        grap.add_edges_from([ \
                             ('lenp', 'modl'), \
                             ('defsslop', 'defs'), \
                             ('defs', 'modl'), \
                             ('numbelem','defs'), \
                            ])
    
    if plottype == 'lens0001':
        grap.add_edges_from([ \
                             ('asca', 'modl'), \
                             ('numbelem','asca'), \
                             ('acut', 'modl'), \
                             ('numbelem','acut'), \
                            ])
    
    if plottype == 'lght0001' or plottype == 'lght0002':
        grap.add_edges_from([ \
                             ('sinddistmean', 'sind'), \
                            ])
    
    if plottype == 'lght0002':
        grap.add_edges_from([ \
                             ('numbelem', 'expc'), \
                             ('expc', 'modl'), \
                            ])
    
    if plottype == 'lght0003':
        grap.add_edges_from([ \
                             ('spatdistcons', 'xpos'), \
                             ('spatdistcons', 'ypos'), \
                            ])
        
    labl = {}
    if plottype.startswith('lens'):
        nameelem = r'\rm{sub}'
    else:
        nameelem = r'\rm{pts}'
    if plottype.startswith('lght') and (plottype == 'lght0001' or plottype == 'lght0002'):
        labl['numbelem'] = r'$\vec{N}_{%s}$' % nameelem
        labl['meanelem'] = r'$\vec{\mu}_{%s}$' % nameelem
    else:
        labl['numbelem'] = '$N_{%s}$' % nameelem
        labl['meanelem'] = r'$\mu_{%s}$' % nameelem
    
    if plottype.startswith('lght'):
        if plottype == 'lght0000' or plottype == 'lght0003':
            labl['amplslop'] = r'$\alpha$'
        else:
            labl['amplslop'] = r'$\vec{\alpha}$'
    if plottype.startswith('lens'):
        labl['defsslop'] = r'$\beta$'
    
    if plottype == 'lght0001' or plottype == 'lght0002':
        labl['sinddistmean'] = r'$\vec{\beta}$'
    
    if plottype == 'lght0003':
        labl['spatdistcons'] = r'$\gamma$'
    if plottype.startswith('lens'):
        labl['lenp'] = r'$\vec{\chi}$'
    labl['psfp'] = r'$\vec{\eta}$'
    labl['bacp'] = r'$\vec{A}$'
    labl['xpos'] = r'$\vec{\theta_1}$'
    labl['ypos'] = r'$\vec{\theta_2}$'
    if plottype.startswith('meta'):
        labl['feat'] = r'$\vec{\xi}$'
    else:
        if plottype.startswith('lght'):
            labl['sind'] = r'$\vec{s}$'
            labl['ampl'] = r'$\vec{f}$'
        else:
            labl['defs'] = r'$\vec{\alpha_{\rm{s}}}$'
    if plottype == 'lens0001':
        labl['asca'] = r'$\vec{\theta_{\rm{s}}}$'
        labl['acut'] = r'$\vec{\theta_{\rm{c}}}$'
        
    if plottype == 'lght0002':
        labl['expc'] = r'$\vec{E_{\rm{c}}}$'
    labl['modl'] = r'$M_D$'
    labl['data'] = r'$D$'
    
    posi = nx.circular_layout(grap)
    posi['sinddistmean'] = np.array([0.4, 0.15])
    if plottype == 'lght0003':
        posi['spatdistcons'] = np.array([-0.2, 0.15])
    if plottype.startswith('lght'):
        posi['numbelem'] = np.array([0., 0.075])
        posi['meanelem'] = np.array([0., 0.15])
        posi['amplslop'] = np.array([0.2, 0.15])
    if plottype.startswith('lens'):
        posi['numbelem'] = np.array([-0.1, 0.075])
        posi['meanelem'] = np.array([-0.1, 0.15])
        posi['defsslop'] = np.array([0.1, 0.15])
    
    if plottype.startswith('lght'):
        if plottype == 'lght0002':
            posi['psfp'] = np.array([0.7, -0.0])
            posi['bacp'] = np.array([0.9, -0.0])
        else:
            posi['psfp'] = np.array([0.5, -0.0])
            posi['bacp'] = np.array([0.7, -0.0])
    if plottype == 'lens0000':
        posi['psfp'] = np.array([0.3, -0.0])
        posi['bacp'] = np.array([0.5, -0.0])
        posi['lenp'] = np.array([0.7, -0.0])
    if plottype == 'lens0001':
        posi['psfp'] = np.array([0.7, -0.0])
        posi['bacp'] = np.array([0.9, -0.0])
        posi['lenp'] = np.array([1.1, -0.0])
    posi['xpos'] = np.array([-0.3, -0.0])
    posi['ypos'] = np.array([-0.1, -0.0])
    if plottype.startswith('lght'):
        posi['ampl'] = np.array([0.1, -0.0])
        posi['sind'] = np.array([0.3, -0.0])
    if plottype == 'lght0002':
        posi['expc'] = np.array([0.5, -0.0])

    if plottype.startswith('lens'):
        posi['defs'] = np.array([0.1, -0.0])
    if plottype == 'lens0001':
        posi['asca'] = np.array([0.3, -0.0])
        posi['acut'] = np.array([0.5, -0.0])
    posi['modl'] = np.array([0., -0.075])
    posi['data'] = np.array([0., -0.15])
   
    if typeverb > 0:
        numb = max(len(grap.edges()), len(listcolr))
        for k in range(numb):
            print('%15s %15s %15s' % (grap.edges()[k][0], grap.edges()[k][1], listcolr[k]))

    size = 1000
    nx.draw(grap, posi, labels=labl, ax=axis, edgelist=[], nodelist=[])
    nx.draw_networkx_edges(grap, posi, ax=axis, labels=labl, edge_color=listcolr)
    nx.draw_networkx_nodes(grap, posi, ax=axis, labels=labl, nodelist=['modl', 'data'], node_color='grey', node_size=size)
    nx.draw_networkx_nodes(grap, posi, ax=axis, labels=labl, nodelist=['numbelem'], node_color='b', node_size=size)
    if plottype.startswith('lght'):
        nx.draw_networkx_nodes(grap, posi, ax=axis, labels=labl, nodelist=['meanelem', 'amplslop'], node_color='r', node_size=size)
        nx.draw_networkx_nodes(grap, posi, ax=axis, labels=labl, nodelist=['xpos', 'ypos', 'ampl', 'sind'], node_color='g', node_size=size)
    if plottype == 'lght0001' or plottype == 'lght0002':
        nx.draw_networkx_nodes(grap, posi, ax=axis, labels=labl, nodelist=['sinddistmean'], node_color='r', node_size=size)
    if plottype == 'lght0002':
        nx.draw_networkx_nodes(grap, posi, ax=axis, labels=labl, nodelist=['expc'], node_color='g', node_size=size)
    if plottype == 'lght0003':
        nx.draw_networkx_nodes(grap, posi, ax=axis, labels=labl, nodelist=['spatdistcons'], node_color='r', node_size=size)
    nx.draw_networkx_nodes(grap, posi, ax=axis, labels=labl, nodelist=['psfp', 'bacp'], node_color='y', node_size=size)
    if plottype.startswith('lens'):
        nx.draw_networkx_nodes(grap, posi, ax=axis, labels=labl, nodelist=['meanelem', 'defsslop'], node_color='r', node_size=size)
        nx.draw_networkx_nodes(grap, posi, ax=axis, labels=labl, nodelist=['lenp'], node_color='y', node_size=size)
    if plottype == 'lens0000':
        nx.draw_networkx_nodes(grap, posi, ax=axis, labels=labl, nodelist=['xpos', 'ypos', 'defs'], node_color='g', node_size=size)
    if plottype == 'lens0001':
        nx.draw_networkx_nodes(grap, posi, ax=axis, labels=labl, nodelist=['xpos', 'ypos', 'defs', 'asca', 'acut'], node_color='g', node_size=size)
    
    pathplot = pathbase + 'visuals/'
    plt.tight_layout()
    figr.savefig(pathplot + 'grap%s.%s' % (plottype, gdat.typefileplot))
    plt.close(figr)


def plot_3fgl_thrs(gdat):

    path = pathbase + '/detthresh_P7v15source_4years_PL22.fits'
    fluxthrs = astropy.io.fits.getdata(path, 0)

    yposfgl3 = np.linspace(-90., 90., 481)
    xposfgl3 = np.linspace(-180., 180., 960)

    yposexpo = np.linspace(-90., 90., 400)
    xposexpo = np.linspace(-180., 180., 800)

    #fluxthrs = interp2d(xposfgl3, yposfgl3, fluxthrs)(xposexpo, yposexpo)
    fluxthrs = griddata([xposfgl3, yposfgl3], fluxthrs, [gdat.xposheal])

    cntsthrs = fluxthrs * gdat.expo

    jypos = np.where(abs(yposexpo) < 10.)[0]
    jxpos = np.where(abs(xposexpo) < 10.)[0]
    extent = [-10, 10, -10, 10]
    
    figr, axis = plt.subplots(figsize=(gdat.plotsize, gdat.plotsize))
    axis.set_xlabel(gdat.lablxpostotl)
    axis.set_ylabel(gdat.lablypostotl)

    imag = plt.imshow(fluxthrs[np.amin(jypos):np.amax(jypos)+1, np.amin(jlghprofi):np.amax(jlghprofi)+1], origin='lower', cmap='Reds', extent=gdat.exttrofi)
    plt.colorbar(imag, fraction=0.05)
    plt.tight_layout()
    figr.savefig(gdat.pathplotcnfg + 'thrs.%s' % gdat.typefileplot)
    plt.close(figr)
    

def plot_init(gdat):
    if getattr(gdat, '_plot_init_completed', False):
        return
    
    print('Making initial plots (init = initial diagnostics; intr = intermediate diagnostics)...')

    if not hasattr(gdat, 'plotsize'):
        gdat.plotsize = 6.
    if not hasattr(gdat, 'typefileplot'):
        gdat.typefileplot = 'png'
    if not hasattr(gdat, 'pathplotcnfg') or gdat.pathplotcnfg is None:
        gdat.pathplotcnfg = retr_pathplotcnfg(gdat.pathbase, gdat.strgcnfg)
    if not hasattr(gdat, 'pathinit') or gdat.pathinit is None:
        gdat.pathinit = gdat.pathplotcnfg + 'init/'
    if not hasattr(gdat, 'pathinitintr') or gdat.pathinitintr is None:
        gdat.pathinitintr = gdat.pathinit + 'intr/'
    make_directory(gdat.pathinit)
    make_directory(gdat.pathinitintr)

    gmod = gdat.fitt

    # make initial plots
    if gdat.boolmakeplot:
        
        if gmod.numbpopl > 0 and hasattr(gmod, 'typeelemspateval') and hasattr(gmod, 'maxmpara') and hasattr(gmod.maxmpara, 'numbelem'):
            try:
                numbpoplplot = min(len(gmod.typeelemspateval), len(gmod.maxmpara.numbelem))
                for l in range(numbpoplplot):
                    if (gmod.typeelemspateval[l] == 'locl' and gmod.maxmpara.numbelem[l] > 0) and gdat.numbpixl > 1:
                        plot_indxprox(gdat)
            except Exception:
                pass

    # Always emit core initialization maps for mock/simulated workflows so the
    # init/ folder contains the expected diagnostic products.
    if gdat.numbpixl > 1 and gdat.typepixl == 'cart' and hasattr(gdat, 'numbsidecart'):
        for i in gdat.indxener:
            for m in gdat.indxdqlt:
                mapsdata = gdat.cntpdata[i, :, m].reshape((gdat.numbsidecart, gdat.numbsidecart))

                figr, axis = plt.subplots(figsize=(gdat.plotsize, gdat.plotsize))
                imag = axis.imshow(mapsdata, origin='lower', cmap='Greys')
                plt.colorbar(imag, ax=axis)
                axis.set_title('Data counts')
                axis.set_xlabel('x')
                axis.set_ylabel('y')
                path = gdat.pathinit + 'datacountsen%02devt%d.%s' % (i, m, gdat.typefileplot)
                plt.tight_layout()
                savefigr(gdat, None, figr, path)
                plt.close(figr)

                cntpmodlinit = getattr(getattr(gdat, 'fitt', tdpy.gdatstrt()), 'this', tdpy.gdatstrt())
                cntpmodlinit = getattr(cntpmodlinit, 'cntpmodl', None)
                if cntpmodlinit is not None:
                    mapsmodl = cntpmodlinit[i, :, m].reshape((gdat.numbsidecart, gdat.numbsidecart))
                    mapsresi = mapsdata - mapsmodl

                    figr, axis = plt.subplots(figsize=(gdat.plotsize, gdat.plotsize))
                    imag = axis.imshow(mapsmodl, origin='lower', cmap='Greys')
                    plt.colorbar(imag, ax=axis)
                    axis.set_title('Initial model counts')
                    axis.set_xlabel('x')
                    axis.set_ylabel('y')
                    path = gdat.pathinit + 'cntpmodlen%02devt%d.%s' % (i, m, gdat.typefileplot)
                    plt.tight_layout()
                    savefigr(gdat, None, figr, path)
                    plt.close(figr)

                    figr, axis = plt.subplots(figsize=(gdat.plotsize, gdat.plotsize))
                    imag = axis.imshow(mapsresi, origin='lower', cmap='RdBu_r')
                    plt.colorbar(imag, ax=axis)
                    axis.set_title('Initial residual counts')
                    axis.set_xlabel('x')
                    axis.set_ylabel('y')
                    path = gdat.pathinit + 'cntpresien%02devt%d.%s' % (i, m, gdat.typefileplot)
                    plt.tight_layout()
                    savefigr(gdat, None, figr, path)
                    plt.close(figr)
        
    for i in gdat.indxener:
        for m in gdat.indxdqlt:
            if gdat.typedata == 'simu' and gmod.boollens:
                if not hasattr(gmod, 'cntpmodlraww'):
                    if hasattr(gmod, 'cntpdata'):
                        gmod.cntpmodlraww = gmod.cntpdata
                    elif hasattr(gdat, 'cntpdata'):
                        gmod.cntpmodlraww = gdat.cntpdata
                figr, axis, path = init_figr(gdat, None, 'post', 'cntpmodlraww', 'this', 'true', i, m, -1)
                imag = retr_imag(gdat, axis, gmod.cntpmodlraww, 'this', 'true', 'cntpdata', i, m, booltdim=True)
                make_cbar(gdat, axis, imag, 0, tick=gdat.valutickmajrpara.cntpdata, labltotl=gdat.lablcntpdata)
                plt.tight_layout()
                figr.savefig(path)
                plt.close(figr)

    if gdat.boolcorrexpo:
        gdat.lablnumbpixl = r'$N_{\rm{pix}}$'
        gdat.limtexpo = [gdat.minmpara.expo, gdat.maxmpara.expo]
        if gdat.boolbinsener:
            path = gdat.pathinit + 'expototlmean.%s' % gdat.typefileplot
            tdpy.plot_gene(path, gdat.bctrpara.ener, gdat.expototlmean, scalxdat='logt', scalydat='logt', lablxdat=gdat.lablenertotl, \
                                                                                            lablydat=gdat.lablexpototl, limtydat=gdat.limtexpo)
        
        for m in gdat.indxdqlt:
            for i in gdat.indxener:
                figr, axis = plt.subplots(figsize=(gdat.plotsize, gdat.plotsize))
                axis.hist(gdat.expo[i, :, m], gdat.blimpara.expo)
                axis.set_xlabel(gdat.labltotlpara.expo)
                axis.set_ylabel(gdat.labltotlpara.numbpixl)
                axis.set_xscale('log')
                axis.set_yscale('log')
                plt.tight_layout()
                name = 'histexpo'
                if gdat.numbener > 1:
                    name += 'en%02d' % i
                if gdat.numbdqlt > 1:
                    name += 'evt%d' % m
                path = gdat.pathinit + name + '.%s' % gdat.typefileplot
                figr.savefig(path)
                plt.close(figr)
            
        if gdat.numbpixl > 1:
            for i in gdat.indxener:
                for m in gdat.indxdqlt:
                    figr, axis, path = init_figr(gdat, None, 'post', 'expo', '', '', i, m, -1)
                    imag = retr_imag(gdat, axis, gdat.expo, None, None, 'expo', i, m)
                    make_cbar(gdat, axis, imag, i)
                    plt.tight_layout()
                    figr.savefig(path)
                    plt.close(figr)

    gdat._plot_init_completed = True
                

def plot_defl(gdat, gdatmodi, strgstat, strgmodl, strgpdfn, \
                                        strgvarb='defl', nameparagenrelem='', indxdefl=None, indxpoplplot=-1, multfact=1., indxenerplot=None, indxdqltplot=None):

    if indxdefl is not None:
        strgvarb += 'sing'
    strgvarb = strgvarb + nameparagenrelem
    
    defl = retr_fromgdat(gdat, gdatmodi, strgstat, strgmodl, strgvarb, strgpdfn)
    
    defl *= multfact
   
    if indxenerplot is not None:
        defl = defl[indxenerplot, :, indxdqltplot, ...]

    defl = np.asarray(defl)
    numbpixlcart = int(gdat.numbsidecart * gdat.numbsidecart)
    if defl.ndim == 3 and defl.shape[0] == numbpixlcart and defl.shape[1] == 2:
        # Pixel-major vector field with an extra component axis, e.g.
        # (numpixl, 2, nlens). Select a requested component or average over it.
        if indxdefl is not None:
            indxdefluse = int(indxdefl)
            if indxdefluse < 0:
                indxdefluse = 0
            if indxdefluse >= defl.shape[2]:
                indxdefluse = defl.shape[2] - 1
            defl = defl[:, :, indxdefluse]
        else:
            defl = np.mean(defl, axis=2)
        defl = defl.reshape((gdat.numbsidecart, gdat.numbsidecart, 2))
    elif defl.ndim == 3 and defl.shape[0] == 2 and defl.shape[1] == numbpixlcart:
        # Component-major field, optionally with an extra trailing axis.
        if indxdefl is not None and defl.shape[2] > 1:
            indxdefluse = int(indxdefl)
            if indxdefluse < 0:
                indxdefluse = 0
            if indxdefluse >= defl.shape[2]:
                indxdefluse = defl.shape[2] - 1
            defl = defl[:, :, indxdefluse]
        else:
            defl = np.mean(defl, axis=2)
        defl = np.moveaxis(defl, 0, -1).reshape((gdat.numbsidecart, gdat.numbsidecart, 2))
    elif defl.size == 2 * numbpixlcart:
        defl = defl.reshape((gdat.numbsidecart, gdat.numbsidecart, 2))
    elif defl.size == numbpixlcart:
        defl = defl.reshape((gdat.numbsidecart, gdat.numbsidecart, 1))
        defl = np.concatenate((defl, np.zeros_like(defl)), axis=2)
    elif defl.ndim == 3 and defl.shape[0] == gdat.numbsidecart and defl.shape[1] == gdat.numbsidecart and defl.shape[2] == 2:
        pass
    else:
        raise ValueError('Unexpected deflection array shape %s for plot_defl.' % (str(defl.shape),))

    if indxdefl is not None:
        indxdefluse = int(indxdefl)
        if indxdefluse < 0:
            indxdefluse = 0
        if indxdefluse >= defl.shape[2]:
            indxdefluse = defl.shape[2] - 1
        deflsing = defl[:, :, indxdefluse]
        strgvarb += '%04d' % indxdefl
        # Keep quiver plotting path unchanged by rebuilding a 2-component field.
        defl = np.stack((deflsing, np.zeros_like(deflsing)), axis=2)

    figr, axis, path = init_figr(gdat, gdatmodi, strgpdfn, strgvarb, strgstat, strgmodl, indxenerplot, indxdqltplot, indxpoplplot)
    if gdat.boolplotelem:
        make_legdmaps(gdat, strgstat, strgmodl, axis)
    draw_frambndr(gdat, axis)
  
    deflxpos = defl[:, :, 0]
    deflypos = defl[:, :, 1]
    fact = 4
    ptch = axis.quiver(gdat.anglfact * gdat.xposgridcart[::fact, ::fact], gdat.anglfact * gdat.yposgridcart[::fact, ::fact], \
                       gdat.anglfact * deflxpos[::fact, ::fact], gdat.anglfact * deflypos[::fact, ::fact], scale_units='xy', angles='xy', scale=1)
    supr_fram(gdat, gdatmodi, strgstat, strgmodl, axis)
    plt.subplots_adjust(left=0.2, bottom=0.15, top=0.75, right=0.85)
    plt.subplots_adjust()
    savefigr(gdat, gdatmodi, figr, path)
    plt.close(figr)
    

def plot_genemaps(gdat, gdatmodi, strgstat, strgmodl, strgpdfn, strgvarb, indxenerplot=None, indxdqltplot=-1, strgcbar=None, \
                                                                booltdim=False, indxpoplplot=-1, strgmome='pmea'):
    
    gmod = getattr(gdat, strgmodl)
    strgmome = _retr_count_map_summary(strgstat, strgvarb, strgmome)
    if strgmodl == 'fitt' and strgstat == 'pdfn' and strgvarb in ('cntpmodl', 'cntpresi'):
        if not hasattr(gdat, 'medi' + strgpdfn + strgvarb):
            _set_posterior_median_count_maps(gdat, strgpdfn)
    
    if strgcbar is None:
        strgcbar = 'cntpdata' if strgvarb == 'cntpmodl' else strgvarb
  
    # construct the string for the map
    if strgvarb == 'cntpdata':
        strgplot = strgvarb
    else:
        if strgstat == 'post':
            strgtemp = strgmome + strgpdfn
        else:
            strgtemp = ''
        strgplot = strgtemp + strgvarb
    
    try:
        maps = retr_fromgdat(gdat, gdatmodi, strgstat, strgmodl, strgvarb, strgpdfn, strgmome=strgmome)
    except AttributeError as excp:
        print('Warning: skipping %s map due to unavailable model product: %s' % (strgvarb, str(excp)))
        return
    maps = np.asarray(maps)

    figr, axis, path = init_figr(gdat, gdatmodi, strgpdfn, strgplot, strgstat, strgmodl, indxenerplot, indxdqltplot, indxpoplplot)

    if strgstat == 'this' and gdatmodi is not None and hasattr(gdatmodi, 'cntrswep'):
        from .plotting import animation_phase_label

        axis.set_title(animation_phase_label(dict(cntrswep=gdatmodi.cntrswep,
                                                  boolburn=gdatmodi.cntrswep < gdat.numbburn)))

    if strgstat == 'this' and strgvarb == 'conv' and maps.size > 0 and np.all(np.abs(maps) == 0.):
        def _retr_defl_map(name):
            try:
                temp = np.asarray(retr_fromgdat(gdat, gdatmodi, strgstat, strgmodl, name, strgpdfn))
            except Exception:
                return None
            temp = np.squeeze(temp)
            if temp.ndim > 2:
                temp = np.mean(temp, axis=tuple(range(temp.ndim - 2)))
            if temp.shape == (gdat.numbpixlcart, 2):
                return temp
            return None

        defltemp = _retr_defl_map('defl')
        boolrebuild = defltemp is None or np.all(np.abs(defltemp) == 0.)
        if boolrebuild:
            deflreco = np.zeros((gdat.numbpixlcart, 2))
            for e in getattr(gmod, 'indxsersfgrd', []):
                hostmap = _retr_defl_map('deflhostisf%d' % e)
                if hostmap is not None:
                    deflreco += hostmap
            deflextrmap = _retr_defl_map('deflextr')
            if deflextrmap is not None:
                deflreco += deflextrmap
            deflsubhmap = _retr_defl_map('deflsubh')
            if deflsubhmap is not None:
                deflreco += deflsubhmap
            defltemp = deflreco
        if defltemp is not None and np.any(np.abs(defltemp) > 0.):
            convtemp = retr_conv(gdat, defltemp)
            maps = np.asarray(convtemp)[None, :, None]

    if maps.ndim > 3:
        maps = np.squeeze(maps)
        if maps.ndim > 2:
            maps = np.mean(maps, axis=tuple(range(2, maps.ndim)))
    
    imag = retr_imag(gdat, axis, maps, strgstat, strgmodl, strgcbar, indxenerplot, indxdqltplot, booltdim=booltdim)
    
    # make a color bar
    make_cbar(gdat, axis, imag, strgcbar)
    
    # make legend
    if gdat.boolplotelem:
        make_legdmaps(gdat, strgstat, strgmodl, axis)
    
    # superimpose the markers
    if gdat.boolplotelem:
        supr_fram(gdat, gdatmodi, strgstat, strgmodl, axis, indxpoplplot)

    plt.tight_layout()
    savefigr(gdat, gdatmodi, figr, path)
    plt.close(figr)


def defn_tdim(gdat):
    
    # two dimensional
    gdat.fitt.listelemmrkr = ['+', '_', '3']
    if gdat.typedata == 'simu':
        gdat.true.listmrkrhits = ['x', '|', '4']
        gdat.true.listmrkrmiss = ['s', 'o', 'p']
        gdat.true.listlablmiss = ['s', 'o', 'p']
        
    # number of grids
    gdat.numbgrid = 1
    gdat.indxgrid = np.arange(gdat.numbgrid)

    if gdat.typepixl == 'heal' and gdat.boolforccart:
        raise Exception('Cartesian forcing can only used with cart typepixl')


def init( \
         
         dictglob, \

         # dictionary defining the model to sample from
         #dictmodl=None, \
    
         #dicttrue=None, \

         # miscelleneaous
         ## type of PDF to sample from
         strgpdfn='post', \
        
         # diagnostics
         ## Boolean to turn on diagnostic mode
         booldiag=True, \
         ## squeeze exposure to check the low sample limit         
         boolsqzeexpo=False, \
         ### explode exposure to check the large sample limit         
         boolexplexpo=False, \
         ## squeeze proposal scale to check the acceptance ratio
         boolsqzeprop=False, \
         ## explode proposal scale to check the acceptance ratio
         boolexplprop=False, \
         ## factor by which to thin down the data
         factthin=None, \
    
         ## file type of the plot
         typefileplot='png', \
         
         # name of the element feature used for selection
         listnamefeatsele=None, \
         
         # number of processors
         numbproc=None, \
         
         refrlabltotl=None, \
         refrlablpopl=None, \
         fittlablpopl=None, \
    
         # sampling
         ## Boolean flag to make burn-in tempered
         boolburntmpr=False, \
         ## fraction of burn-in over which the likelihood temperature rises to one
         factburntmpr=0.75, \
         ## number of sweeps
         numbswep=100000, \
         ## number of samples
         numbsamp=None, \
         ## number of initial sweeps to be burned
         numbburn=None, \
         ## dynamically stop chains after repeated convergence checks
         boolcheckconv=True, \
         ## minimum retained samples before checking convergence
         numbsampconvmin=500, \
         ## retained samples between convergence checks
         numbsampconvcheck=250, \
         ## minimum effective sample size for every convergence observable
         numbsampconveffc=200., \
         ## maximum split-chain R-hat for every convergence observable
         maxmconvrhat=1.01, \
         ## consecutive successful checks required before stopping
         numbconvpass=2, \
         ## proposal scale for FIRE element parameters in transformed coordinates
         stdvpropelemfire=1e-4, \
         ## adapt within-model proposal scales during burn-in
         booladaptstdp=True, \
            
         # number of samples for Bootstrap
         numbsampboot=None, \

         # output
         ## Boolean flag to make condensed catalog of elements
         boolcondcatl=True, \

         # plotting
         numbswepplot=None, \
         ## number of chain-0 states recorded from the initial prior draw through burn-in and sampling
         numbframanim=None, \
         
         # random state
         ## seed for numpy random number generator
         typeseed=0, \
         ## Boolean flag to re-seed each chain separately
         boolseedchan=True, \
         ## optional deterministic seed for sampling element parameters
         typeseedelem=None, \
         
         # plotting
         # Boolean flag to force the posterior towards the reference
         boolrefeforc=False, \
         # index of the reference catalog towards which the posterior will be forced
         indxrefrforc=None, \

         # model
         ## number of spatial dimensions
         numbspatdims=2, \
         
         # initialization
         ## initialization type
         inittype=None, \
        
         # prior
         priotype='logt', \
         
         # saving and recovering the state of the sampler
         # Boolean flag to save the state of the MCMC
         boolsavestat=False, \
         namesavestat=None, \
         # recover the state from a previous run
         namerecostat=None, \
         forcsavestat=False, \
         namestattrue=None, \
        
         # user defined function to plot
         plot_func=None, \

         # proposals
         ## Boolean flag to turn on proposals on element parameters
         boolpropcomp=True, \
         boolpropcova=True, \
         propwithsing=True, \
         # type of covariance estimation
         typeopti='none', \
         
         # user-defined likelihood function
         retr_llik=None, \


         # arguments common among sample() and wrappers
         
         # modes of operation
         ## perform an additional run sampling from the prior
         checprio=False, \

         # name of the configuration
         strgcnfg=None, \
        
         # elements
         ## reference element catalog
         ## Boolean flag to associate elements to those in reference element catalogs
         boolasscrefr=None, \
         
         # data
         ## type of data
         ### 'simu': simulated data
         ### 'inpt': input data
         ### 'real': real data retrieved from databases
         typedata=None, \
         
         # type of verbosity
         ## -1: absolutely no text
         ##  0: no text output except critical warnings
         ##  1: minimal description of the execution
         ##  2: detailed description of the execution
         typeverb=1, \

         ## base path where visuals and data will be written
         pathbase=None, \
        
         ## transdimensional proposal probabilities
         probtran=None, \
         probspmr=None, \
         # when proposing from the covariance, fracproprand should be very small!
         fracproprand=0., \
         # standard deviation of the Gaussian from which the angular splitting will be drawn for splits and merges
         radispmr=None, \
         
         # factor by which to multiply the prior for each additional degree of freedom in the model
         factpriodoff=None, \

        ):
    
    def _require_attr(root, path, context):
        """Return nested attribute or raise a clear initialization error."""
        obje = root
        objename = 'gdat'
        for part in path.split('.'):
            if not hasattr(obje, part):
                raise RuntimeError("Missing required attribute %s.%s while %s." % (objename, part, context))
            obje = getattr(obje, part)
            objename += '.' + part
        return obje

    def _require_nonempty(name, valu, context):
        if valu is None:
            raise RuntimeError("Required value %s is None while %s." % (name, context))
        if isinstance(valu, (list, tuple, np.ndarray)) and len(valu) == 0:
            raise RuntimeError("Required value %s is empty while %s." % (name, context))

    # preliminary setup
    # construct the global object 
    gdat = tdpy.gdatstrt()
    
    for attr, valu in locals().items():
        if '__' not in attr and attr != 'gdat' and not attr.startswith('_') and (not callable(valu) or attr in ['plot_func', 'retr_llik']):
            setattr(gdat, attr, valu)

    # Apply caller-provided configuration dictionary before setup.
    if gdat.dictglob is None:
        gdat.dictglob = {}
    if not isinstance(gdat.dictglob, dict):
        raise TypeError('dictglob must be a dictionary of initialization overrides.')
    for attr, valu in gdat.dictglob.items():
        setattr(gdat, attr, valu)
    gdat.condcatl_coordinate_names = _validate_condcatl_configuration(
        getattr(gdat, 'condcatl_coordinate_names', ('xpos', 'ypos')),
        getattr(gdat, 'condcatl_distance_maximum', None),
    )
    if 'condcatl_coordinate_names' in gdat.dictglob:
        gdat.dictglob['condcatl_coordinate_names'] = gdat.condcatl_coordinate_names
    gdat.boolvaridatauser = (
        getattr(gdat, 'boolvaridatauser', False)
        or gdat.dictglob.get('varidata') is not None
    )

    # Fill in the core runtime defaults before any model-setup helper accesses
    # them. Lightweight demo runs and compatibility wrappers rely on these
    # attributes being present even when the user passes a minimal config.
    if not hasattr(gdat, 'typeexpr'):
        gdat.typeexpr = 'gmix'
    if not hasattr(gdat, 'typedata'):
        gdat.typedata = 'simu'
    if not hasattr(gdat, 'anlytype'):
        gdat.anlytype = None
    if not hasattr(gdat, 'listspecconvunit') and gdat.typeexpr == 'chan':
        gdat.listspecconvunit = [['en00', 'kevv'], ['en02', 'kevv'], ['en02', 'ergs'],
                                 ['en03', 'ergs', '0520', 0.5, 2.]]
    if not hasattr(gdat, 'typepixl'):
        gdat.typepixl = 'cart'
    if not hasattr(gdat, 'numbpixl'):
        gdat.numbpixl = 1
    if not hasattr(gdat, 'numbpixlfull') or gdat.numbpixlfull is None:
        gdat.numbpixlfull = max(int(getattr(gdat, 'numbpixl', 1)), 1)
    if not hasattr(gdat, 'numbpixlcart'):
        gdat.numbpixlcart = gdat.numbpixl
    if not hasattr(gdat, 'numbsidecart'):
        gdat.numbsidecart = 1
    if not hasattr(gdat, 'numbsidepntsprob'):
        gdat.numbsidepntsprob = 100
    if not hasattr(gdat, 'indxpixlfull'):
        gdat.indxpixlfull = np.arange(int(getattr(gdat, 'numbpixlfull', max(int(getattr(gdat, 'numbpixl', 1)), 1))), dtype=int)
    if not hasattr(gdat, 'blimpara'):
        gdat.blimpara = tdpy.gdatstrt()
    if not hasattr(gdat, 'bctrpara'):
        gdat.bctrpara = tdpy.gdatstrt()
    if not hasattr(gdat, 'apix'):
        gdat.apix = 1.
    if not hasattr(gdat, 'numbdqlt'):
        gdat.numbdqlt = 1
    if not hasattr(gdat, 'numbdqltfull'):
        gdat.numbdqltfull = gdat.numbdqlt
    if not hasattr(gdat, 'indxdqlt'):
        gdat.indxdqlt = np.arange(gdat.numbdqlt, dtype=int)
    if not hasattr(gdat, 'indxdqltfull'):
        gdat.indxdqltfull = np.arange(gdat.numbdqlt, dtype=int)
    if not hasattr(gdat, 'indxdqltincl'):
        gdat.indxdqltincl = np.arange(gdat.numbdqlt, dtype=int)
    if not hasattr(gdat, 'boolcorrexpo'):
        gdat.boolcorrexpo = False
    if not hasattr(gdat, 'boolmodipsfn'):
        gdat.boolmodipsfn = False
    if not hasattr(gdat, 'boolbindspat'):
        gdat.boolbindspat = False
    if not hasattr(gdat, 'boolbinddqlt'):
        gdat.boolbinddqlt = False
    if not hasattr(gdat, 'boolbinsener'):
        gdat.boolbinsener = False if gdat.typeexpr == 'gmix' else True
    if not hasattr(gdat, 'booldiag'):
        gdat.booldiag = True
    if not hasattr(gdat, 'boolinfe'):
        gdat.boolinfe = True
    if not hasattr(gdat, 'boolpenalpridiff'):
        gdat.boolpenalpridiff = False
    if not hasattr(gdat, 'boolsimuonly'):
        gdat.boolsimuonly = False
    if not hasattr(gdat, 'boolmakeplot'):
        gdat.boolmakeplot = True
    if not hasattr(gdat, 'boolmakeplotinit'):
        gdat.boolmakeplotinit = True
    if not hasattr(gdat, 'boolmakeplotfram'):
        gdat.boolmakeplotfram = True
    if not hasattr(gdat, 'makeanim'):
        gdat.makeanim = False
    if not hasattr(gdat, 'boolmakeanimprop'):
        gdat.boolmakeanimprop = False
    if gdat.boolmakeanimprop:
        gdat.makeanim = True
    if not hasattr(gdat, 'boolmakeplotfinlprio'):
        gdat.boolmakeplotfinlprio = True
    if not hasattr(gdat, 'boolmakeplotfinlpost'):
        gdat.boolmakeplotfinlpost = True
    if not hasattr(gdat, 'boolmakeplotintr'):
        gdat.boolmakeplotintr = False
    if not hasattr(gdat, 'boolmakeplotopti'):
        gdat.boolmakeplotopti = False
    if not hasattr(gdat, 'listmask'):
        gdat.listmask = None
    if not hasattr(gdat, 'typemaskexpo'):
        gdat.typemaskexpo = 'ignr'
    if not hasattr(gdat, 'liketype'):
        gdat.liketype = 'pois'
    if not hasattr(gdat, 'anglfact'):
        if gdat.typeexpr == 'ferm':
            gdat.anglfact = 180. / np.pi
        elif gdat.typeexpr == 'tess':
            gdat.anglfact = 60 * 180. / np.pi
        elif gdat.typeexpr == 'sdss' or gdat.typeexpr == 'chan' or gdat.typeexpr.startswith('HST'):
            gdat.anglfact = arcseconds_per_radian()
        else:
            gdat.anglfact = 1.
    if not hasattr(gdat, 'numbpixlfull') or gdat.numbpixlfull is None:
        gdat.numbpixlfull = max(int(getattr(gdat, 'numbpixl', 1)), 1)
    if not hasattr(gdat, 'boolbindspat') or gdat.boolbindspat is None:
        gdat.boolbindspat = gdat.numbpixlfull != 1
    if not hasattr(gdat, 'maxmgangdata') or gdat.maxmgangdata is None:
        if gdat.typeexpr == 'chan':
            gdat.maxmgangdata = 0.492 / gdat.anglfact * max(int(getattr(gdat, 'numbsidecart', 1) / 2), 1)
        elif gdat.typeexpr == 'ferm':
            gdat.maxmgangdata = 15. / gdat.anglfact
        elif gdat.typeexpr == 'tess':
            gdat.maxmgangdata = 20. / gdat.anglfact
        elif gdat.typeexpr.startswith('HST_WFC3'):
            gdat.maxmgangdata = 2. / gdat.anglfact
        elif gdat.typeexpr == 'gmix':
            gdat.maxmgangdata = 1. / gdat.anglfact
        else:
            gdat.maxmgangdata = 1. / gdat.anglfact
    if not hasattr(gdat, 'numbener') or gdat.numbener is None:
        gdat.numbener = 1
    if not hasattr(gdat, 'numbenerfull'):
        gdat.numbenerfull = gdat.numbener
    if not hasattr(gdat, 'indxener') or gdat.indxener is None:
        gdat.indxener = np.arange(gdat.numbener, dtype=int)
    if gdat.boolbinsener:
        if not hasattr(gdat, 'indxenerpivt'):
            gdat.indxenerpivt = 0
        if not hasattr(gdat, 'indxenerinde'):
            gdat.indxenerinde = np.setdiff1d(gdat.indxener, gdat.indxenerpivt)
    if not hasattr(gdat, 'indxenerincl'):
        gdat.indxenerincl = np.arange(gdat.numbener, dtype=int)
    if not hasattr(gdat, 'indxenerfull'):
        gdat.indxenerfull = np.arange(gdat.numbener, dtype=int)
    if not hasattr(gdat, 'listmask'):
        gdat.listmask = None
    if not hasattr(gdat, 'typemaskexpo'):
        gdat.typemaskexpo = 'zero'
    if not hasattr(gdat, 'expo'):
        gdat.expo = np.ones((gdat.numbener, gdat.numbpixl, gdat.numbdqlt))
    if gdat.typedata == 'inpt' and not hasattr(gdat, 'cntpdata') and hasattr(gdat, 'sbrtdata'):
        # observed counts from the input surface brightness and exposure
        gdat.cntpdata = retr_cntp(gdat, gdat.sbrtdata)
    if not hasattr(gdat, 'cntpdata'):
        gdat.cntpdata = np.ones((gdat.numbener, gdat.numbpixl, gdat.numbdqlt))
    if not hasattr(gdat, 'varidata'):
        gdat.varidata = np.ones((gdat.numbener, gdat.numbpixl, gdat.numbdqlt))
    if not hasattr(gdat, 'numbdata'):
        gdat.numbdata = gdat.cntpdata.size
    
    # check inputs
    if gdat.numbburn is not None and gdat.numbburn > gdat.numbswep:
        raise Exception('Bad number of burn-in sweeps.')
    
    if gdat.factthin is not None and (gdat.factthin > gdat.numbswep - gdat.numbburn or gdat.factthin < 1):
        raise Exception('Bad thinning factor.')

    # setup_pcat expects model namespaces and parameter containers to exist.
    if not hasattr(gdat, 'typedata') or gdat.typedata is None:
        gdat.typedata = 'simu'
    gdat.liststrgmodl = ['fitt']
    if gdat.typedata == 'simu':
        gdat.liststrgmodl = ['true', 'fitt']
    gdat.liststrgfeatpara = ['minm', 'maxm', 'scal', 'lablroot', 'lablunit', 'labl', 'labltotl', 'name', 'mean', 'stdv', \
                             'limt', 'numbbins', 'blim', 'delt', 'indxbins', 'cmap', 'bctr', 'tick', 'valutickmajr', 'indx', \
                             'labltickmajr', 'valutickminr', 'labltickminr']

    for strgstat in ['this', 'next']:
        if not hasattr(gdat, strgstat):
            setattr(gdat, strgstat, tdpy.gdatstrt())

    for strgfeatpara in gdat.liststrgfeatpara:
        if not hasattr(gdat, strgfeatpara + 'para'):
            setattr(gdat, strgfeatpara + 'para', tdpy.gdatstrt())

    for strgmodl in gdat.liststrgmodl + ['refr']:
        if not hasattr(gdat, strgmodl):
            setattr(gdat, strgmodl, tdpy.gdatstrt())
        gmod = getattr(gdat, strgmodl)
        if not hasattr(gmod, 'indxpopl'):
            gmod.indxpopl = np.arange(0)
        if not hasattr(gmod, 'namepara'):
            gmod.namepara = tdpy.gdatstrt()
        if not hasattr(gmod, 'listnameback') or gmod.listnameback is None:
            gmod.listnameback = list(getattr(gdat, 'listnameback', ['isot']))
        if strgmodl in gdat.liststrgmodl and hasattr(gdat, 'typeelem') and gdat.typeelem is not None and 'typeelem' not in gmod.__dict__:
            gmod.typeelem = list(gdat.typeelem)
            gmod.indxpopl = np.arange(len(gmod.typeelem), dtype=int)
            gmod.numbpopl = int(len(gmod.typeelem))
        for strgfeatpara in gdat.liststrgfeatpara:
            if not hasattr(gmod, strgfeatpara + 'para'):
                setattr(gmod, strgfeatpara + 'para', tdpy.gdatstrt())

    for strgmodl in gdat.liststrgmodl:
        dictmodl = getattr(gdat, 'dict' + strgmodl, None)
        if dictmodl is not None:
            gmod = getattr(gdat, strgmodl)
            for name, valu in dictmodl.items():
                setattr(gmod, name, valu)

    # Initialize the experimental defaults before model setup. Downstream
    # helpers assume these attributes already exist when they configure
    # populations, axes, and plotting geometry.
    if not hasattr(gdat, 'typeexpr'):
        gdat.typeexpr = 'gmix'
    if not hasattr(gdat, 'typedata'):
        gdat.typedata = 'simu'
    if not hasattr(gdat, 'typepixl'):
        gdat.typepixl = 'cart'
    if not hasattr(gdat, 'numbpixl'):
        gdat.numbpixl = 1
    if not hasattr(gdat, 'numbpixlcart'):
        gdat.numbpixlcart = gdat.numbpixl
    if not hasattr(gdat, 'numbsidecart'):
        gdat.numbsidecart = 1
    if not hasattr(gdat, 'apix'):
        gdat.apix = 1.
    if not hasattr(gdat, 'numbdqlt'):
        gdat.numbdqlt = 1
    if not hasattr(gdat, 'indxdqlt'):
        gdat.indxdqlt = np.arange(gdat.numbdqlt, dtype=int)
    if not hasattr(gdat, 'anglfact'):
        if gdat.typeexpr == 'ferm':
            gdat.anglfact = 180. / np.pi
        elif gdat.typeexpr == 'tess':
            gdat.anglfact = 60 * 180. / np.pi
        elif gdat.typeexpr == 'sdss' or gdat.typeexpr == 'chan' or gdat.typeexpr.startswith('HST'):
            gdat.anglfact = arcseconds_per_radian()
        else:
            gdat.anglfact = 1.
    if not hasattr(gdat, 'strgexprname'):
        if gdat.typeexpr == 'chan':
            gdat.strgexprname = 'Chandra'
        elif gdat.typeexpr == 'ferm':
            gdat.strgexprname = 'Fermi-LAT'
        elif gdat.typeexpr.startswith('HST_WFC3'):
            gdat.strgexprname = 'HST'
        elif gdat.typeexpr == 'gmix':
            gdat.strgexprname = 'TGAS-RAVE'
        else:
            gdat.strgexprname = ''
    if not hasattr(gdat, 'lablgangunit') or gdat.lablgangunit is None:
        if gdat.typeexpr == 'ferm':
            gdat.lablgangunit = '$^o$'
        elif gdat.typeexpr == 'gmix':
            gdat.lablgangunit = ''
        elif gdat.typeexpr == 'sdss' or gdat.typeexpr == 'chan' or gdat.typeexpr.startswith('HST'):
            gdat.lablgangunit = r'$^{\prime\prime}$'
        else:
            gdat.lablgangunit = ''
    if not hasattr(gdat, 'lablxpos') or gdat.lablxpos is None:
        gdat.lablxpos = r'L_{z}' if gdat.typeexpr == 'gmix' else r'\theta_1'
    if not hasattr(gdat, 'lablypos') or gdat.lablypos is None:
        gdat.lablypos = r'E_k' if gdat.typeexpr == 'gmix' else r'\theta_2'
    if not hasattr(gdat, 'lablflux') or gdat.lablflux is None:
        gdat.lablflux = 'f'
    if not hasattr(gdat, 'lablfluxunit') or gdat.lablfluxunit is None:
        gdat.lablfluxunit = ''
    if not hasattr(gdat, 'strgenerunit') or gdat.strgenerunit is None:
        gdat.strgenerunit = ''

    if gdat.strgcnfg is None:
        gdat.strgcnfg = '%d' % gdat.numbswep

    setup_pcat(gdat)

    typeelemglob = list(getattr(gdat, 'typeelem', [])) if hasattr(gdat, 'typeelem') else []
    for strgmodl in getattr(gdat, 'liststrgmodl', []):
        gmod = getattr(gdat, strgmodl)
        if ('typeelem' not in gmod.__dict__ or len(getattr(gmod, 'typeelem', [])) == 0) and typeelemglob:
            gmod.typeelem = list(typeelemglob)
        if 'indxpopl' not in gmod.__dict__ or len(np.asarray(getattr(gmod, 'indxpopl', np.array([], dtype=int)))) == 0:
            gmod.indxpopl = np.arange(len(getattr(gmod, 'typeelem', [])), dtype=int)
        gmod.numbpopl = int(len(getattr(gmod, 'indxpopl', [])))
        setp_modlemis_init(gdat, strgmodl=strgmodl)
    setp_modlemis_finl(gdat, strgmodl='fitt')
    _configure_proposal_types(gdat, gdat.fitt)

    gdat.strgswep = '%d' % (gdat.numbswep)
    
    if gdat.typeverb > 0:
        if gdat.boolburntmpr:
            print('Warning: Tempered burn-in.')
    
    ## time stamp
    gdat.strgtimestmp = tdpy.retr_strgtimestmp()
    
    gdat.strgvers = 'v0.3'
    if gdat.typeverb > 0:
        print('PCAT %s started at %s.' % (gdat.strgvers, gdat.strgtimestmp))
        print('Configuration %s' % gdat.strgcnfg)
    
    if gdat.typeverb > 0:
        print('Initializing core PCAT runtime structures (paths, constants, sweep counters, and run metadata)...')
    
    # string describing the number of sweeps
    gdat.strgnumbswep = '%d' % gdat.numbswep
    
    # output paths
    gdat.pathoutpcnfg = retr_pathoutpcnfg(gdat.pathbase, gdat.strgcnfg)

    # physical constants
    gdat.prsccmtr = rounded_parsec_cm()  # [cm / pc]
    gdat.ergsgevv = 624.151
        
    gdat.listnamepdir = ['forw', 'reve']
    gdat.listlablpdir = ['f', 'r']
        
    # start the timer
    gdat.timerealtotl = time.time()
   
    # list of parameter types
    ## 'genr': generative parameters
    ## 'deri': derived parameters
    gdat.liststrgtypepara = ['genr', 'deri']
    
    # list of parameter groups
    ## 'base': base parameters
    ## 'elem': element parameters
    gdat.liststrggroppara = ['base', 'elem', 'full']
    # Initialize models and ensure all critical attributes exist
    if gdat.typeverb > 0:
        print('Preparing model namespaces and required attributes (fitt/true/refr parameter containers and defaults)...')
    
    # Ensure critical gdat attributes exist
    if not hasattr(gdat, 'typeexpr'):
        gdat.typeexpr = 'gmix'  # Default experiment type
    if not hasattr(gdat, 'typedata'):
        gdat.typedata = 'simu'  # Default to simulated data
    if not hasattr(gdat, 'initpsfp'):
        gdat.initpsfp = None  # Initial PSF parameters
    if not hasattr(gdat, 'initpsfprefr'):
        gdat.initpsfprefr = False  # Reference PSF flag
    if not hasattr(gdat, 'numbpixl'):
        gdat.numbpixl = 1  # Default number of pixels
    if not hasattr(gdat, 'numbpixlcart'):
        gdat.numbpixlcart = gdat.numbpixl
    if not hasattr(gdat, 'numbsidecart'):
        gdat.numbsidecart = 1
    if not hasattr(gdat, 'apix'):
        gdat.apix = 1.
    if not hasattr(gdat, 'indxpixl'):
        gdat.indxpixl = np.arange(gdat.numbpixl, dtype=int)
    if not hasattr(gdat, 'indxpixlrofi'):
        gdat.indxpixlrofi = np.arange(gdat.numbpixl, dtype=int)
    if not hasattr(gdat, 'numbdqlt'):
        gdat.numbdqlt = 1
    if not hasattr(gdat, 'indxdqlt'):
        gdat.indxdqlt = np.arange(gdat.numbdqlt, dtype=int)
    if not hasattr(gdat, 'boolcorrexpo'):
        gdat.boolcorrexpo = False
    if not hasattr(gdat, 'boolmodipsfn'):
        gdat.boolmodipsfn = False  # PSF modification flag
    if not hasattr(gdat, 'typepixl'):
        gdat.typepixl = 'cart'  # Pixel type
    if not hasattr(gdat, 'boolbindspat'):
        gdat.boolbindspat = False  # Spatial binding flag
    if not hasattr(gdat, 'blimpara'):
        gdat.blimpara = tdpy.gdatstrt()
    if not hasattr(gdat, 'bctrpara'):
        gdat.bctrpara = tdpy.gdatstrt()
    if not hasattr(gdat, 'boolbinsener'):
        gdat.boolbinsener = False  # Energy binning flag
    if not hasattr(gdat, 'enerdiff'):
        gdat.enerdiff = False
    if not hasattr(gdat, 'booldiag'):
        gdat.booldiag = True  # Diagnostic flag
    if not hasattr(gdat, 'boolpenalpridiff'):
        gdat.boolpenalpridiff = False
    if not hasattr(gdat, 'liketype'):
        gdat.liketype = 'pois'
    
    gdat.liststrgmodl = ['fitt']  # fitt model is always created
    if hasattr(gdat, 'typedata') and gdat.typedata == 'simu':
        gdat.liststrgmodl = ['true', 'fitt']
    
    gdat.liststrgfeatpara = ['minm', 'maxm', 'scal', 'lablroot', 'lablunit', 'labl', 'labltotl', 'name', 'mean', 'stdv', \
                             'limt', 'numbbins', 'blim', 'delt', 'indxbins', 'cmap', 'bctr', 'tick', 'valutickmajr', 'indx', \
                             'labltickmajr', 'valutickminr', 'labltickminr']

    # Ensure energy indexing exists even for minimal dictglob-only test configurations.
    if not hasattr(gdat, 'numbener') or gdat.numbener is None:
        gdat.numbener = 1
    if not hasattr(gdat, 'indxener') or gdat.indxener is None:
        gdat.indxener = np.arange(gdat.numbener, dtype=int)
    if gdat.boolbinsener:
        if not hasattr(gdat, 'indxenerpivt'):
            gdat.indxenerpivt = 0
        if not hasattr(gdat, 'indxenerinde'):
            gdat.indxenerinde = np.setdiff1d(gdat.indxener, gdat.indxenerpivt)
    if not hasattr(gdat, 'expo'):
        gdat.expo = np.ones((gdat.numbener, gdat.numbpixl, gdat.numbdqlt))
    if gdat.typedata == 'inpt' and not hasattr(gdat, 'cntpdata') and hasattr(gdat, 'sbrtdata'):
        # observed counts from the input surface brightness and exposure
        gdat.cntpdata = retr_cntp(gdat, gdat.sbrtdata)
    if not hasattr(gdat, 'cntpdata'):
        gdat.cntpdata = np.ones((gdat.numbener, gdat.numbpixl, gdat.numbdqlt))
    if not hasattr(gdat, 'indxspatmean'):
        gdat.indxspatmean = np.array([0], dtype=int)
    if not hasattr(gdat, 'listnamespatmean'):
        gdat.listnamespatmean = ['all']
    if not hasattr(gdat, 'listindxcubespatmean'):
        gdat.listindxcubespatmean = [np.meshgrid(gdat.indxener, gdat.indxpixl, gdat.indxdqlt, indexing='ij')]
    if not hasattr(gdat, 'varidata'):
        gdat.varidata = np.ones((gdat.numbener, gdat.numbpixl, gdat.numbdqlt))
    if not hasattr(gdat, 'numbdata'):
        gdat.numbdata = gdat.cntpdata.size
    
    # Create or update models with required attributes
    for strgmodl in gdat.liststrgmodl + ['refr']:
        if not hasattr(gdat, strgmodl):
            setattr(gdat, strgmodl, tdpy.gdatstrt())
        gmod = getattr(gdat, strgmodl)
        
        # Ensure all critical attributes exist
        if not hasattr(gmod, 'indxpopl'):
            gmod.indxpopl = np.arange(0)
        if not hasattr(gmod, 'numbpopl'):
            gmod.numbpopl = 0
        if not hasattr(gmod, 'numbparagenr'):
            gmod.numbparagenr = 0
        if not hasattr(gmod, 'numbparagenrbase'):
            gmod.numbparagenrbase = 0
        if not hasattr(gmod, 'typeexpr'):
            gmod.typeexpr = 'gmix'
        if not hasattr(gmod, 'numbpixl'):
            gmod.numbpixl = 1
        if not hasattr(gmod, 'typeevalpsfn'):
            gmod.typeevalpsfn = 'none'
        if not hasattr(gmod, 'typemodltran'):
            gmod.typemodltran = 'none'
        if not hasattr(gmod, 'typeelem'):
            gmod.typeelem = []
        
        # Create nested parameter structures
        if not hasattr(gmod, 'indxpara'):
            gmod.indxpara = tdpy.gdatstrt()
            gmod.indxpara.genrbase = np.arange(0)
            gmod.indxpara.bacp = np.arange(0)
        if not hasattr(gmod.indxpara, 'genrbase'):
            gmod.indxpara.genrbase = np.arange(0)
        if not hasattr(gmod.indxpara, 'bacp'):
            gmod.indxpara.bacp = np.arange(0)
        if not hasattr(gmod.indxpara, 'numbelem'):
            gmod.indxpara.numbelem = np.arange(gmod.numbpopl, dtype=int)
        if not hasattr(gmod.indxpara, 'genrbasescal'):
            gmod.indxpara.genrbasescal = {scaltype: np.arange(0, dtype=int) for scaltype in gdat.listscaltype}
        
        if not hasattr(gmod, 'namepara'):
            gmod.namepara = tdpy.gdatstrt()
            gmod.namepara.genrbase = []
            gmod.namepara.genrelem = [[] for _ in range(gmod.numbpopl)]
        elif not hasattr(gmod.namepara, 'genrelem') or len(getattr(gmod.namepara, 'genrelem', [])) != gmod.numbpopl:
            gmod.namepara.genrelem = [[] for _ in range(gmod.numbpopl)]
        if not hasattr(gmod.namepara, 'elem') or len(getattr(gmod.namepara, 'elem', [])) != gmod.numbpopl:
            gmod.namepara.elem = [[] for _ in range(gmod.numbpopl)]
        if not hasattr(gmod.namepara, 'elemflat'):
            gmod.namepara.elemflat = []
        if not hasattr(gmod.namepara, 'genrelemdefa'):
            gmod.namepara.genrelemdefa = []
        if not hasattr(gmod, 'numbparagenrelemsing') or len(getattr(gmod, 'numbparagenrelemsing', [])) != gmod.numbpopl:
            gmod.numbparagenrelemsing = np.zeros(gmod.numbpopl, dtype=int)
        if not hasattr(gmod, 'numbparagenrelemcuml') or len(getattr(gmod, 'numbparagenrelemcuml', [])) != gmod.numbpopl:
            gmod.numbparagenrelemcuml = np.zeros(gmod.numbpopl, dtype=int)
        if not hasattr(gmod, 'indxparagenrelemsing') or len(getattr(gmod, 'indxparagenrelemsing', [])) != gmod.numbpopl:
            gmod.indxparagenrelemsing = [np.array([], dtype=int) for _ in range(gmod.numbpopl)]
        if not hasattr(gdat, 'variasca'):
            gdat.variasca = True
        if not hasattr(gdat, 'variacut'):
            gdat.variacut = True
        if not hasattr(gdat, 'frambndrmodl'):
            gdat.frambndrmodl = 0.
        if not hasattr(gdat, 'frambndrdata'):
            gdat.frambndrdata = 0.
        if not hasattr(gdat, 'alphbndr'):
            gdat.alphbndr = 0.4
        
        if not hasattr(gmod, 'labltotlpara'):
            gmod.labltotlpara = tdpy.gdatstrt()
            gmod.labltotlpara.genrbase = []
        
        if not hasattr(gmod, 'maxmpara'):
            gmod.maxmpara = tdpy.gdatstrt()
            gmod.maxmpara.numbelem = []
        
        # Create 'this' and 'next' state namespaces
        if not hasattr(gmod, 'this'):
            gmod.this = tdpy.gdatstrt()
        if not hasattr(gmod, 'next'):
            gmod.next = tdpy.gdatstrt()
        
        # Create feature parameter objects if they don't exist
        for strgfeatpara in gdat.liststrgfeatpara:
            if not hasattr(gmod, strgfeatpara + 'para'):
                setattr(gmod, strgfeatpara + 'para', tdpy.gdatstrt())
    
    if gdat.typeverb > 0:
        print('Inspecting persisted run-state markers to determine whether to resume or initialize a fresh run...')
    booltemp = chec_statfile(gdat.pathbase, gdat.strgcnfg, 'gdatmodi', typeverb=0)
    if booltemp:
        if gdat.typeverb > 0:
            print('Found existing worker-state marker "gdatmodi" for "%s".' % gdat.strgcnfg)
            print('Skipping sampler re-initialization and reusing persisted chain products for downstream stages.')
        try:
            pathgdatinit = gdat.pathoutpcnfg + 'gdatinit'
            gdatinit = readfile(pathgdatinit)
            if getattr(gdatinit, 'boolmakeplot', False) and getattr(gdatinit, 'boolmakeplotinit', False):
                if not _has_init_plot_outputs(gdatinit):
                    print('Initialization plot files are missing; regenerating init/ diagnostics from cached gdatinit state.')
                    if not hasattr(gdatinit, 'pathplotcnfg') or gdatinit.pathplotcnfg is None:
                        gdatinit.pathplotcnfg = retr_pathplotcnfg(gdatinit.pathbase, gdatinit.strgcnfg)
                    if not hasattr(gdatinit, 'pathinit') or gdatinit.pathinit is None:
                        gdatinit.pathinit = gdatinit.pathplotcnfg + 'init/'
                    if not hasattr(gdatinit, 'pathinitintr') or gdatinit.pathinitintr is None:
                        gdatinit.pathinitintr = gdatinit.pathinit + 'intr/'
                    make_directory(gdatinit.pathinit)
                    make_directory(gdatinit.pathinitintr)
                    plot_init(gdatinit)
        except Exception as excp:
            print('Warning: could not regenerate init/ plots from cached state: %s' % str(excp))
    else:
        if gdat.typeverb > 0:
            print('No completed worker-state marker was found; starting a fresh initialization and sampling setup.')
            print('Creating output directory structure and writing the run-argument manifest...')
    
        # create output folder for the run
        make_directory(gdat.pathoutpcnfg)

        # write the list of arguments to the canonical run-argument manifest
        fram = inspect.currentframe()
        listargs, temp, temp, listargsvals = inspect.getargvalues(fram)
        fileargs = open_narr(gdat.pathoutpcnfg + 'cmndargs.txt', 'w')
        fileargs.write('PCAT call arguments\n')
        for args in listargs:
            fileargs.write('%s = %s\n' % (args, listargsvals[args]))
        fileargs.close()
        
        gdat.refr = tdpy.gdatstrt()
        
        for strgstat in ['this', 'next']:
            setattr(gdat, strgstat, tdpy.gdatstrt())
        
        ## number of processes
        gdat.strgproc = os.uname()[1]
        if gdat.numbproc is None:
            gdat.numbproc = 1
    
        ## number of burned sweeps
        if gdat.numbburn is None:
            if gdat.typeverb > 1:
                print('gdat.numbswep')
                print(gdat.numbswep)
            gdat.numbburn = int(gdat.numbswep / 10)
            if gdat.typeverb > 1:
                print('gdat.numbburn')
                print(gdat.numbburn)
    
        # burn-in
        if not 0. < gdat.factburntmpr <= 1.:
            raise ValueError('factburntmpr must be in (0, 1].')
        gdat.numbburntmpr = int(np.ceil(gdat.factburntmpr * gdat.numbburn))
        
        if gdat.boolsqzeprop:
            gdat.stdp[:]= 1e-100
        
        if gdat.boolexplprop:
            gdat.stdp[:] = 1e100

        if (gdat.boolsqzeprop or gdat.boolexplprop) and gdat.typeopti == 'hess':
            raise Exception('')

        if gdat.typeverb > 0:
            print('Configuring sampling parameters...')
        
        ## factor by which to thin the sweeps to get samples
        if gdat.factthin is not None and gdat.numbsamp is not None:
            raise Exception('Both factthin and numbparagenrfull cannot be provided at the same time.')
        elif gdat.factthin is None and gdat.numbsamp is None:
            gdat.factthin = int(np.ceil(1e-3 * (gdat.numbswep - gdat.numbburn)))
            gdat.numbsamp = int((gdat.numbswep - gdat.numbburn) / gdat.factthin)
        elif gdat.numbsamp is not None:
            gdat.factthin = int((gdat.numbswep - gdat.numbburn) / gdat.numbsamp)
        elif gdat.factthin is not None:
            gdat.numbsamp = int((gdat.numbswep - gdat.numbburn) / gdat.factthin)
        if not isinstance(gdat.numbsamp, int) or not isinstance(gdat.factthin, int) or \
                                        not isinstance(gdat.numbburn, int) or not isinstance(gdat.numbswep, int):
            print('gdat.numbsamp')
            print(gdat.numbsamp)
            print('gdat.factthin')
            print(gdat.factthin)
            print('gdat.numbburn')
            print(gdat.numbburn)
            print('gdat.numbswep')
            print(gdat.numbswep)
            raise Exception('Number of samples is not an integer.')

        # samples to be saved
        gdat.indxsamp = np.arange(gdat.numbsamp)
        
        # samples to be saved from all chains
        gdat.numbsamptotl = gdat.numbsamp * gdat.numbproc
        gdat.indxsamptotl = np.arange(gdat.numbsamptotl)
        gdat.numbsweptotl = gdat.numbswep * gdat.numbproc
        
        if gdat.typeverb > 0:
            if gdat.factthin == 1:
                print('%d samples will be taken, discarding the first %d.' % (gdat.numbswep, gdat.numbburn))
            else:
                print('%d samples will be taken, discarding the first %d. The chain will be thinned by a factor of %d.' % \
                                                                                                        (gdat.numbswep, gdat.numbburn, gdat.factthin))
            print('The resulting chain will contain %d samples per chain and %d samples in total.' % (gdat.numbsamp, gdat.numbsamptotl))

        if gdat.factpriodoff is None:
            gdat.factpriodoff = 1.
        
        try:
            setp_varb(gdat, 'lliktotl', labl=['$L$', ''], strgmodl='fitt')
        except AttributeError as excp:
            print('Note: Could not set up lliktotl variable during initialization: %s' % str(excp))
        
        if gdat.strgpdfn == 'prio':
            gdat.lablsampdist = 'Prior'
        if gdat.strgpdfn == 'post':
            gdat.lablsampdist = 'Posterior'

        if gdat.numbswepplot is None:
            gdat.numbswepplot = 50000
   
        gdat.numbplotfram = gdat.numbswep / gdat.numbswepplot

        if gdat.checprio:
            gdat.liststrgpdfn = ['prio', 'post']
        else:
            gdat.liststrgpdfn = ['post']

        # initialization type
        if gdat.inittype is None:
            gdat.inittype = 'rand'

        narr_task('Setting up data models and structures.', gdat=gdat, phase='before', major=True)
        if gdat.typeverb > 0:
            print('Setting up data models and structures...')

        # process index
        gdat.indxproc = np.arange(gdat.numbproc)

        setp_indxswepsave(gdat)
        
        if gdat.typeopti == 'hess':
            pathopti = gdat.pathoutpcnfg + 'opti.h5'
            if os.path.exists(pathopti):
                thisfile = open_h5_narr(pathopti, 'r')
                if thisfile['stdp'][()].size == gdat.stdp.size:
                    if gdat.typeverb > 0:
                        print('Recovering the proposal scale from the previous run...')
                    gdat.stdp = thisfile['stdp'][()]
                thisfile.close()

        # turn off relevant proposal types
        gdat.numbprop = 5
        gdat.indxprop = np.arange(gdat.numbprop)
        
        _require_nonempty('gdat.indxener', _require_attr(gdat, 'indxener', 'building proposal scales'), 'building proposal scales')
        typeelemfitt = _require_attr(gdat, 'fitt.typeelem', 'building proposal scales')
        if gdat.fitt.numbpopl > 0:
            _require_nonempty('gdat.fitt.typeelem', typeelemfitt, 'building proposal scales')
            if len(typeelemfitt) < gdat.fitt.numbpopl:
                raise RuntimeError('gdat.fitt.typeelem length is inconsistent with gdat.fitt.numbpopl while building proposal scales.')
        _require_attr(gdat, 'fitt.indxpara.genrbasescal', 'building proposal scales')
        if 'namepara' not in gdat.fitt.__dict__:
            gdat.fitt.namepara = tdpy.gdatstrt()
        if 'genrbase' not in gdat.fitt.namepara.__dict__:
            gdat.fitt.namepara.genrbase = []
        if 'labltotlpara' not in gdat.fitt.__dict__:
            gdat.fitt.labltotlpara = tdpy.gdatstrt()
        if 'genrbase' not in gdat.fitt.labltotlpara.__dict__:
            gdat.fitt.labltotlpara.genrbase = []
        if hasattr(gdat.fitt.indxpara, 'genrbase'):
            genrbase = np.asarray(gdat.fitt.indxpara.genrbase).astype(int)
            boolbaddgenrbase = genrbase.size != int(getattr(gdat.fitt, 'numbparagenrbase', genrbase.size))
            if not boolbaddgenrbase and hasattr(gdat.fitt, 'numbparagenr'):
                boolbaddgenrbase = (genrbase < 0).any() or (genrbase >= int(gdat.fitt.numbparagenr)).any() or (np.unique(genrbase).size != genrbase.size)
            if boolbaddgenrbase:
                gdat.fitt.indxpara.genrbase = np.arange(getattr(gdat.fitt, 'numbparagenrbase', genrbase.size), dtype=int)
                if hasattr(gdat.fitt, 'numbpopl'):
                    gdat.fitt.indxpara.genrbasepert = gdat.fitt.indxpara.genrbase[gdat.fitt.numbpopl:]
                if hasattr(gdat.fitt.namepara, 'genrbase'):
                    listnamebase = list(np.asarray(gdat.fitt.namepara.genrbase).astype(object))
                    for k, namebase in enumerate(listnamebase):
                        if k < gdat.fitt.indxpara.genrbase.size:
                            setattr(gdat.fitt.indxpara, str(namebase), int(gdat.fitt.indxpara.genrbase[k]))
        numbpoplslot = 0
        if gdat.fitt.numbpopl > 0:
            numbpoplslot = int(np.max(gdat.fitt.indxpopl)) + 1
        if not hasattr(gdat.fitt.namepara, 'genrelem') or len(getattr(gdat.fitt.namepara, 'genrelem', [])) != numbpoplslot:
            gdat.fitt.namepara.genrelem = [[] for _ in range(numbpoplslot)]
        nameparagenrbase = list(gdat.fitt.namepara.__dict__.get('genrbase', []))
        labltotlgenrbase = list(gdat.fitt.labltotlpara.__dict__.get('genrbase', []))
        gdat.numbstdp = gdat.fitt.numbparagenrbase - gdat.fitt.numbpopl
        cntr = 0
        genrelemfitt = getattr(gdat.fitt.namepara, 'genrelem', [])
        for l in gdat.fitt.indxpopl:
            if l < 0 or l >= len(genrelemfitt):
                continue
            for nameparagenrelem in genrelemfitt[l]:
                #setattr(gdat.fitt.indxpara.genrelemkind, nameparagenrelem + 'pop%d' % l, gdat.numbstdp)
                cntr += 1
        gdat.numbstdp += cntr
        
        gdat.lablstdp = np.copy(np.array(labltotlgenrbase[gdat.fitt.numbpopl:]))
        
        if gdat.numbstdp > 0:
            try:
                gdat.namestdp = np.copy(np.array(nameparagenrbase[gdat.fitt.numbpopl:]))
                for l in gdat.fitt.indxpopl:
                    if l < 0 or l >= len(genrelemfitt):
                        continue
                    for nameparagenrelem in genrelemfitt[l]:
                        gdat.lablstdp = np.append(gdat.lablstdp, getattr(gdat.fitt.labltotlpara, nameparagenrelem, nameparagenrelem))
                        gdat.namestdp = np.append(gdat.namestdp, nameparagenrelem + 'pop%d' % l)
            except AttributeError as excp:
                print('Note: Could not set proposal names: %s' % str(excp))
                gdat.namestdp = np.array([])
        else:
            # Ensure namestdp exists even if numbstdp is 0
            if not hasattr(gdat, 'namestdp'):
                gdat.namestdp = np.array([])
        
        # Ensure both attributes exist before type conversion
        if not hasattr(gdat, 'namestdp'):
            gdat.namestdp = np.array([])
        if not hasattr(gdat, 'lablstdp'):
            gdat.lablstdp = np.array([])
        
        gdat.namestdp = gdat.namestdp.astype(object)
        gdat.lablstdp = list(gdat.lablstdp)
        gdat.indxstdp = np.arange(gdat.numbstdp)
        gdat.indxstdpprop = gdat.indxstdp
        
        # proposal scale indices for each parameter
        try:
            gdat.indxstdppara = np.zeros(gdat.fitt.numbparagenr, dtype=int) - 1
            if gdat.fitt.numbparagenrbase > gdat.fitt.numbpopl:
                gdat.indxstdppara[gdat.fitt.numbpopl:gdat.fitt.numbparagenrbase] = \
                    gdat.fitt.indxpara.genrbase[gdat.fitt.numbpopl:] - gdat.fitt.numbpopl

            try:
                indxelemfull = [list(range(gdat.fitt.maxmpara.numbelem[l])) for l in gdat.fitt.indxpopl]
                gdat.fitt.this.indxparagenrfullelem = retr_indxparagenrelemfull(gdat, indxelemfull, 'fitt')
                cntr = 0
                if gdat.fitt.numbpopl > 0:
                    for l in gdat.fitt.indxpopl:
                        for k, nameparagenrelem in enumerate(gdat.fitt.namepara.genrelem[l]):
                            for indx in gdat.fitt.this.indxparagenrfullelem[l][nameparagenrelem]:
                                gdat.indxstdppara[indx] = cntr + gdat.fitt.numbparagenrbase - gdat.fitt.numbpopl
                            cntr += 1
            except (AttributeError, KeyError, IndexError, NameError, TypeError) as excp:
                print('Note: Element proposal index reconstruction incomplete; continuing with base-parameter mapping: %s' % str(excp))

            # for the fitting model, define proposal type indices
            for name, valu in gdat.fitt.indxpara.__dict__.items():
                if name.startswith('numbelem') or name == 'dist':
                    continue
                if not isinstance(valu, int):
                    continue
                if valu < 0 or valu >= gdat.indxstdppara.size:
                    continue
                indxstdp = gdat.indxstdppara[valu]
                setattr(gdat, 'indxstdp' + name, indxstdp)
        except (AttributeError, KeyError, IndexError, NameError, TypeError) as excp:
            print('Note: Could not set proposal scale indices (model not fully configured): %s' % str(excp))
        if not hasattr(gdat, 'indxstdppara'):
            gdat.indxstdppara = np.zeros(getattr(gdat.fitt, 'numbparagenr', 0), dtype=int) - 1
    
        gdat.fitt = gdat.fitt
        # proposal scale
        boollens_check = bool(getattr(gdat.fitt, 'boollens', False))
        gdat.stdp = (1e-4 if boollens_check else 1e-2) + np.zeros(gdat.numbstdp)

        def _set_stdp_by_name(nameindxpara, valu):
            if not hasattr(gdat.fitt.indxpara, nameindxpara):
                return
            indxpara = getattr(gdat.fitt.indxpara, nameindxpara)
            if not isinstance(indxpara, int) or indxpara < 0 or indxpara >= gdat.indxstdppara.size:
                return
            indxstdp = gdat.indxstdppara[indxpara]
            if isinstance(indxstdp, np.ndarray):
                return
            if indxstdp < 0 or indxstdp >= gdat.stdp.size:
                return
            gdat.stdp[indxstdp] = valu

        def _set_stdp_by_attr(nameindxstdp, valu):
            if not hasattr(gdat, nameindxstdp):
                return
            indxstdp = getattr(gdat, nameindxstdp)
            if not isinstance(indxstdp, (int, np.integer)):
                return
            if indxstdp < 0 or indxstdp >= gdat.stdp.size:
                return
            gdat.stdp[indxstdp] = valu

        # Generic defaults used across several experiment types.
        _set_stdp_by_name('bacpback0000en00', 2e-2)

        if boollens_check:
            _set_stdp_by_name('sigcen00evt0', 3e-2)
            _set_stdp_by_name('bacpback0000en00', 1e-1)
            if getattr(gdat.fitt, 'boollens', False):
                _set_stdp_by_name('xpossour', 1e-3)
                _set_stdp_by_name('ypossour', 1e-3)
                _set_stdp_by_name('fluxsour', 1e-2)
                if gdat.numbener > 1:
                    _set_stdp_by_name('sindsour', 1e-3)
                _set_stdp_by_name('sizesour', 1e-1)
                _set_stdp_by_name('ellpsour', 1e-1)
                _set_stdp_by_name('anglsour', 1e-1)
                _set_stdp_by_name('beinhostisf0', 1e-3)
                _set_stdp_by_name('sherextr', 1e-1)
                _set_stdp_by_name('sangextr', 3e-2)
            if getattr(gdat.fitt, 'typeemishost', 'none') != 'none':
                _set_stdp_by_name('xposhostisf0', 3e-4)
                _set_stdp_by_name('yposhostisf0', 3e-4)
                _set_stdp_by_name('fluxhostisf0', 1e-3)
                if gdat.numbener > 1:
                    _set_stdp_by_name('sindhostisf0', 1e-3)
                _set_stdp_by_name('sizehostisf0', 3e-3)
                _set_stdp_by_name('ellphostisf0', 1e-2)
                _set_stdp_by_name('anglhostisf0', 1e-2)
                _set_stdp_by_name('serihostisf0', 1e-2)
        else:
            if gdat.typeexpr == 'ferm':
                _set_stdp_by_name('meanelem', 4e-2)
                _set_stdp_by_name('sloppriofluxpop0', 1e-1)
                _set_stdp_by_name('brekpriofluxpop0', 1e-1)
                _set_stdp_by_name('sloplowrpriofluxpop0', 1e-1)
                _set_stdp_by_name('slopupprpriofluxpop0', 1e-1)
                _set_stdp_by_name('bacpback0000en00', 5e-3)
                _set_stdp_by_name('bacpback0000en01', 1e-2)
                _set_stdp_by_name('bacpback0000en02', 3e-2)
                _set_stdp_by_attr('indxstdppop0flux', 8e-2)
                _set_stdp_by_attr('indxstdppop0sindcolr0001', 8e-2)
                _set_stdp_by_attr('indxstdppop0sindcolr0002', 2e-1)

            if gdat.typeexpr == 'chan':
                _set_stdp_by_name('meanelem', 2e-1)
                _set_stdp_by_name('sloppriofluxpop0', 2e-1)
                _set_stdp_by_name('psfp', 4e-1)
                _set_stdp_by_name('bacpback0000en00', 2e-2)
                _set_stdp_by_name('bacpback0000en01', 3e-2)
                _set_stdp_by_name('bacpback0000en02', 2e-2)
                _set_stdp_by_name('bacpback0000en03', 2e-2)
                _set_stdp_by_name('bacpback0000en04', 1e-2)
                _set_stdp_by_attr('indxstdppop0sind', 2e-1)
                _set_stdp_by_attr('indxstdppop0flux', 2e-1)

            if gdat.typeexpr == 'gmix':
                _set_stdp_by_name('meanelem', 2e-1)
                _set_stdp_by_name('slopprionobjpop0', 3e-1)
                _set_stdp_by_name('gwdtsloppop0', 3e-1)
                _set_stdp_by_name('psfp', 4e-1)
                _set_stdp_by_attr('indxstdppop0gwdt', 5e-1)

            if gdat.typeexpr == 'fire':
                numbstdpbase = gdat.fitt.numbparagenrbase - gdat.fitt.numbpopl
                stdvpropelemfire = np.asarray(gdat.stdvpropelemfire, dtype=float)
                if stdvpropelemfire.size not in [1, gdat.stdp[numbstdpbase:].size]:
                    raise ValueError('stdvpropelemfire must be scalar or provide one scale per FIRE element parameter.')
                gdat.stdp[numbstdpbase:] = stdvpropelemfire

            if gdat.typeexpr == 'gener':
                stdvpropbase = np.asarray(gdat.stdvpropbase, dtype=float)
                if stdvpropbase.shape != gdat.stdp.shape:
                    raise ValueError('stdvpropbase must provide one unit-space scale per parameter.')
                gdat.stdp[:] = stdvpropbase
        
        if (gdat.stdp > 1e100).any():
            raise Exception('')
            
        if (gdat.stdp == 0).any():
            raise Exception('')
            
        if gdat.stdp.size != gdat.numbstdp or gdat.indxstdp.size != gdat.stdp.size:
            print('gdat.stdp')
            summgene(gdat.stdp)
            print('gdat.numbstdp')
            print(gdat.numbstdp)
            print('gdat.indxstdp')
            print(gdat.indxstdp)
            raise Exception('')








        ## initialization
        gdat.fitt.this = tdpy.gdatstrt()
        gdat.fitt.this.indxpara = tdpy.gdatstrt()
        gdat.fitt.next = tdpy.gdatstrt()
        _require_attr(gdat, 'fitt.indxpara.genrbasescal', 'initializing sampler state')
        typeelemfitt = _require_attr(gdat, 'fitt.typeelem', 'initializing sampler state')
        if gdat.fitt.numbpopl > 0:
            _require_nonempty('gdat.fitt.typeelem', typeelemfitt, 'initializing sampler state')
            if len(typeelemfitt) < gdat.fitt.numbpopl:
                raise RuntimeError('gdat.fitt.typeelem length is inconsistent with gdat.fitt.numbpopl while initializing sampler state.')
        _require_nonempty('gdat.indxener', _require_attr(gdat, 'indxener', 'initializing sampler state'), 'initializing sampler state')

        if gdat.typedata == 'simu' and not gdat.typeexpr.startswith('HST_WFC3'):
            truenumbelem = np.array([
                int(getattr(
                    gdat,
                    'truenumbelempop%d' % l,
                    gdat.true.numbelem[l] if l < len(gdat.true.numbelem) else 2,
                ))
                for l in gdat.true.indxpopl
            ], dtype=int)
            setp_paragenrscalbase(gdat, strgmodl='true')
            gdat.true.numbelem = truenumbelem
            gdat.true.this = tdpy.gdatstrt()
            gdat.true.next = tdpy.gdatstrt()
            gdat.true.this.indxpara = tdpy.gdatstrt()
            if gdat.typeseedelem is None:
                trueunit = np.random.rand(gdat.true.numbparagenr)
            else:
                trueunit = np.random.RandomState(gdat.typeseedelem).rand(gdat.true.numbparagenr)
            gdat.true.this.paragenrunitfull = trueunit
            gdat.true.this.paragenrscalfull = np.zeros(gdat.true.numbparagenr)
            gdat.true.this.numbelempopl = np.asarray(gdat.true.numbelem, dtype=int)
            gdat.true.this.indxelemfull = [list(range(numbelem)) for numbelem in gdat.true.this.numbelempopl]
            gdat.true.this.indxparagenrelemfull = retr_indxparagenrelemfull(
                gdat, gdat.true.this.indxelemfull, 'true'
            ) if gdat.true.numbpopl > 0 else None
            gdat.true.this.paragenrscalfull = icdf_paragenrscalfull(
                gdat, 'true', gdat.true.this.paragenrunitfull, gdat.true.this.indxparagenrelemfull
            )
            proc_samp(gdat, None, 'this', 'true', boolinit=True)

            for name, value in gdat.true.this.__dict__.items():
                if name == 'dictelem':
                    value = [
                        {
                            parameter: np.stack((values, np.zeros_like(values), np.zeros_like(values)))
                            for parameter, values in population.items()
                        }
                        for population in value
                    ]
                setattr(gdat.refr, name, value)
            for name in [
                'lablelem', 'colrelem', 'listmrkrmiss', 'listmrkrhits', 'lablmiss', 'lablhits',
                'nameparagenrelemampl',
            ]:
                if hasattr(gdat.true, name):
                    setattr(gdat.refr, name, deepcopy(getattr(gdat.true, name)))
            gdat.refr.numbelem = np.asarray(gdat.true.numbelem, dtype=int)
            if not hasattr(gdat.refr, 'lablelem'):
                gdat.refr.lablelem = ['True'] * gdat.numbrefr
            if not hasattr(gdat.refr, 'lablhits'):
                gdat.refr.lablhits = ['Matched truth'] * gdat.numbrefr
            if not hasattr(gdat.refr, 'lablmiss'):
                gdat.refr.lablmiss = ['Missed truth'] * gdat.numbrefr
            gdat.refr.namepara = deepcopy(gdat.true.namepara)
            gdat.refr.namepara.elemonly = [
                [[] for _ in gdat.true.indxpopl] for _ in gdat.indxrefr
            ]
            for parameter in gdat.true.namepara.genrelem[0]:
                setattr(gdat, 'refr' + parameter, [population[parameter] for population in gdat.refr.dictelem])
            gdat.refr.indxpoplfittassc = np.asarray(gdat.fitt.indxpopl, dtype=int)
            gdat.fitt.indxpoplrefrassc = np.asarray(gdat.fitt.indxpopl, dtype=int)
            if gdat.true.numbpopl > 0 and 'elin' in gdat.refr.dictelem[0]:
                gdat.refrelin = [gdat.refr.dictelem[0]['elin']]
                if gdat.anglassc is None:
                    gdat.anglassc = 2. * median_spacing(gdat.bctrpara.ener) / np.median(gdat.bctrpara.ener)

            init_stat(gdat)

        if gdat.typeexpr.startswith('HST_WFC3') and gdat.typedata == 'simu' and hasattr(gdat, 'fitt') and getattr(gdat.fitt, 'numbpopl', 0) > 0:
            if not hasattr(gdat.fitt.this, 'paragenrscalfull'):
                init_stat(gdat)
            if not hasattr(gdat.fitt.this, 'indxelemfull') or len(getattr(gdat.fitt.this, 'indxelemfull', [])) != gdat.fitt.numbpopl:
                gdat.fitt.this.indxelemfull = [[] for _ in gdat.fitt.indxpopl]
            for l in gdat.fitt.indxpopl:
                if l >= len(getattr(gdat.fitt, 'typeelem', [])) or gdat.fitt.typeelem[l] != 'lens':
                    continue
                if l >= len(getattr(gdat.fitt.indxpara, 'numbelem', [])):
                    continue
                indxnumbelem = int(gdat.fitt.indxpara.numbelem[l])
                if indxnumbelem < 0 or indxnumbelem >= gdat.fitt.this.paragenrscalfull.size:
                    continue
                numbeleminit = int(np.rint(gdat.fitt.this.paragenrscalfull[indxnumbelem]))
                if numbeleminit < 1:
                    numbeleminit = 1
                    if hasattr(gdat, 'true') and hasattr(gdat.true, 'this') and hasattr(gdat.true.this, 'numbelem') and l < len(gdat.true.this.numbelem):
                        numbeleminit = max(1, int(np.rint(gdat.true.this.numbelem[l])))
                    gdat.fitt.this.paragenrscalfull[indxnumbelem] = float(numbeleminit)
                    if hasattr(gdat.fitt.this, 'paragenrunitfull') and indxnumbelem < gdat.fitt.this.paragenrunitfull.size:
                        gdat.fitt.this.paragenrunitfull[indxnumbelem] = float(numbeleminit)
                if l < len(gdat.fitt.this.indxelemfull):
                    gdat.fitt.this.indxelemfull[l] = list(np.arange(numbeleminit, dtype=int))

            try:
                gdat.fitt.this.indxparagenrelemfull = retr_indxparagenrelemfull(gdat, gdat.fitt.this.indxelemfull, 'fitt')
            except Exception:
                pass

            if hasattr(gdat.fitt.this, 'indxparagenrelemfull'):
                for l in gdat.fitt.indxpopl:
                    if l >= len(getattr(gdat.fitt, 'typeelem', [])) or gdat.fitt.typeelem[l] != 'lens':
                        continue
                    if l >= len(gdat.fitt.this.indxparagenrelemfull):
                        continue
                    for nameparagenrelem in getattr(gdat.fitt.namepara, 'genrelem', [[]])[l]:
                        if nameparagenrelem not in gdat.fitt.this.indxparagenrelemfull[l]:
                            continue
                        indxarr = np.atleast_1d(gdat.fitt.this.indxparagenrelemfull[l][nameparagenrelem]).astype(int)
                        for indxelempara in indxarr:
                            if indxelempara < 0 or indxelempara >= gdat.fitt.this.paragenrscalfull.size:
                                continue
                            valu = gdat.fitt.this.paragenrscalfull[indxelempara]
                            if np.isfinite(valu) and not (np.abs(valu) < 1e-100 and np.abs(valu) > 0.):
                                continue
                            if nameparagenrelem in ['xpos', 'ypos']:
                                valudflt = 0.
                            elif nameparagenrelem == 'defs':
                                valudflt = 1.
                            elif nameparagenrelem in ['asca', 'acut']:
                                valudflt = 1.
                            else:
                                valuminm = getattr(gdat.fitt.minmpara, nameparagenrelem, -1.)
                                valumaxm = getattr(gdat.fitt.maxmpara, nameparagenrelem, 1.)
                                valudflt = 0.5 * (valuminm + valumaxm)
                            gdat.fitt.this.paragenrscalfull[indxelempara] = float(valudflt)
                            if hasattr(gdat.fitt.this, 'paragenrunitfull') and indxelempara < gdat.fitt.this.paragenrunitfull.size:
                                gdat.fitt.this.paragenrunitfull[indxelempara] = 0.5
        
        if not hasattr(gdat.fitt.this, 'paragenrunitfull'):
            init_stat(gdat)

        # process the parameter vector
        proc_samp(gdat, None, 'this', 'fitt', boolinit=True)
    
        gdat.numbbinspdfn = 50
        
        # scalar variable setup continued
        for strgbins in ['lowr', 'higr']:
            for strgecom in ['dfnc', 'dfncsubt']:
                setattr(gdat, 'scalhistcntp' + strgbins + strgecom + 'en00evt0', 'self')
                setattr(gdat, 'minmhistcntp' + strgbins + strgecom + 'en00evt0', 0.)
                setattr(gdat, 'maxmhistcntp' + strgbins + strgecom + 'en00evt0', gdat.numbpixl)
                setattr(gdat, 'facthistcntp' + strgbins + strgecom + 'en00evt0', 1.)
        for i in gdat.indxener:
            setattr(gdat, 'scalfracsdenmeandarkdfncsubten%02d' % i, 'self')
            setattr(gdat, 'minmfracsdenmeandarkdfncsubten%02d' % i, 0.)
            setattr(gdat, 'maxmfracsdenmeandarkdfncsubten%02d' % i, 1.)
            setattr(gdat, 'factfracsdenmeandarkdfncsubten%02d' % i, 1.)
        
        gdat.fitt.scalbooldfncsubt = 'self'
        gdat.minmbooldfncsubt = -0.5
        gdat.maxmbooldfncsubt = 1.5
        gdat.factbooldfncsubt = 1.

        #sys.stdout = logg(gdat)
        #gdat.log.close()

        # Ensure init-plot paths exist even for minimal/mock configurations
        # where folder scaffolding may be incomplete.
        if not hasattr(gdat, 'pathplotcnfg') or gdat.pathplotcnfg is None:
            gdat.pathplotcnfg = retr_pathplotcnfg(gdat.pathbase, gdat.strgcnfg)
        if not hasattr(gdat, 'pathinit') or gdat.pathinit is None:
            gdat.pathinit = gdat.pathplotcnfg + 'init/'
        if not hasattr(gdat, 'pathinitintr') or gdat.pathinitintr is None:
            gdat.pathinitintr = gdat.pathinit + 'intr/'
        make_directory(gdat.pathinit)
        make_directory(gdat.pathinitintr)

        # initial plots
        try:
            if gdat.boolmakeplot and gdat.boolmakeplotinit:
                plot_init(gdat)
            elif gdat.typeexpr.startswith('HST_WFC3') and gdat.typedata == 'simu':
                # HST diagnostics should still emit init plots even if the
                # general plot gate was not activated by the caller.
                plot_init(gdat)
        except AttributeError as excp:
            print('Warning: initial plotting was skipped because required attributes were missing: %s' % str(excp))

        if getattr(gdat, 'boolsimuonly', False):
            if gdat.typeverb > 0:
                print('Simulation-only mode is enabled: data generation is complete and sampling/finalization will not run.')
            narr_task('Simulation-only run completed.', gdat=gdat, phase='after', major=True)
            return gdat.strgcnfg

        if gdat.typeverb > 0:
            sizetotl = 0.
            for root, dirs, listfile in os.walk(gdat.pathoutp):
                for thisfile in listfile:
                    sizetotl += os.path.getsize(root + '/' + thisfile) / 2**30
            if sizetotl > 10.:
                print('Warning: PCAT data path size is %d GB' % sizetotl)

        try:
            if gdat.typedata == 'inpt':
            
                ## rotate element coordinates to the ROI center
                if gdat.typepixl == 'heal' and (gdat.xposcntr != 0. or gdat.yposcntr != 0.):
                    for q in gdat.indxrefr:
                        for l in gdat.fitt.indxpopl:
                            rttr = hp.rotator.Rotator(rot=[rad2deg(gdat.xposcntr), rad2deg(gdat.yposcntr), 0.], deg=True, eulertype='ZYX')
                            gdat.refr.dictelem[q]['ypos'][0, :], gdat.refrxpos[0, :] = rttr(pi / 2. - gdat.refrypos[0, :], gdat.refrxpos[0, :])
                            gdat.refr.dictelem[q]['ypos'][0, :] = pi / 2. - gdat.refrypos[0, :]

                ## assign zero to nonspecified uncertainties for the reference element features
                for q in gdat.indxrefr:
                    for strgfeat in gdat.refr.namepara.elem[q]:
                        if strgfeat == 'gang' or strgfeat == 'aang':
                            continue
                        if strgfeat == 'etag':
                            continue
                        refrfeat = getattr(gdat.refr, strgfeat)
                        if refrfeat[q].ndim == 1:
                            refrfeat[q] = np.tile(refrfeat[q], (3, 1)) 
        except (AttributeError, KeyError, IndexError, TypeError):
            pass
            
        try:
            print('gdat.liketype')
            print(gdat.liketype)

            print('Data settings')
            print('gdat.numbener')
            print(gdat.numbener)
            print('gdat.numbdqlt')
            print(gdat.numbdqlt)

            print('Model settings')
            print('gdat.fitt.numbpopl')
            print(gdat.fitt.numbpopl)
            print('gdat.fitt.numbparagenrbase')
            print(gdat.fitt.numbparagenrbase)
        except (AttributeError, KeyError):
            pass
        
        try:
            for strgdat in gdat.liststrgdat:
                for l in gdat.fitt.indxpopl:
                    for strgfeat, strgpdfn in zip(gdat.fitt.namepara.genrelemmodu[l], gdat.fitt.liststrgpdfnmodu[l]):
                        if strgpdfn == 'tmpl':
                            if gdat.xposprio is None or gdat.yposprio is None:
                                gdat.xposprio = np.concatenate((gdat.fitt.xpos))
                                gdat.yposprio = np.concatenate((gdat.fitt.ypos))
                            gdat.numbspatprio = gdat.xposprio.size
            
                            # spatial template for the catalog prior
                            gdat.pdfnspatpriotemp = np.zeros((gdat.numbsidecart + 1, gdat.numbsidecart + 1))
                            for k in range(gdat.numbspatprio):
                                gdat.pdfnspatpriotemp[:] += 1. / standard_gaussian_integral(use_numpy=True) / gdat.stdvspatprio * \
                                                                    exp(-0.5 * (gdat.blimpara.xposcartmesh - gdat.xposprio[k])**2 / gdat.stdvspatprio**2) * \
                                                                    exp(-0.5 * (gdat.blimpara.yposcartmesh - gdat.yposprio[k])**2 / gdat.stdvspatprio**2)
                        gdat.pdfnspatpriotemp /= np.amax(gdat.pdfnspatpriotemp)
        except (AttributeError, KeyError, IndexError, TypeError):
            pass
        
        try:
            if gdat.typedata == 'inpt':

                # rotate reference elements to the spatial coordinate system of PCAT
                # Limitation: only the central reference-element positions are rotated; positional uncertainty bands are left unrotated.

                if gdat.typeverb > 0:
                    print('Rotating the reference elements...')
                for q in gdat.indxrefr:
                    # Limitation: a single WCS file (gdat.listpathwcss[0]) is used for all reference catalogs, regardless of q.
                    if len(gdat.listpathwcss) > 0:
                        _narrate_io(gdat.listpathwcss[0], 'r')
                        listhdun = ap.io.fits.open(gdat.listpathwcss[0])
                        wcso = ap.wcs.WCS(listhdun[0].header)
                        skycobjt = ap.coordinates.SkyCoord("galactic", l=gdat.refr.dictelem[q]['xpos'][0, :] * 180. / pi, \
                                                                    b=gdat.refr.dictelem[q]['ypos'][0, :] * 180. / pi, unit='deg')
                    rasc = skycobjt.fk5.ra.degree
                    decl = skycobjt.fk5.dec.degree
                    xpos, ypos = wcso.wcs_world2pix(rasc, decl, 0)
                    xpos -= gdat.numbpixlxposshft + gdat.numbsidecarthalf
                    ypos -= gdat.numbpixlyposshft + gdat.numbsidecarthalf
                    xpos *= gdat.sizepixl
                    ypos *= gdat.sizepixl
                    gdat.refr.dictelem[q]['xpos'][0, :] = ypos
                    gdat.refr.dictelem[q]['ypos'][0, :] = xpos

            ## preprocess reference element features
            for q in gdat.indxrefr:
                # Limitation: gang/aang are derived only from the central position (index 0) and replicated across all 3 rows,
                # so no positional uncertainty is propagated into these derived features.
                gdat.refrgang[q] = np.zeros((3, gdat.refr.dictelem[q]['xpos'].shape[1]))
                gdat.refraang[q] = np.zeros((3, gdat.refr.dictelem[q]['xpos'].shape[1]))
                gdat.refrgang[q][:, :] = retr_gang(gdat.refr.dictelem[q]['xpos'][0, :], gdat.refr.dictelem[q]['ypos'][0, :])[None, :]
                gdat.refraang[q][:, :] = retr_aang(gdat.refr.dictelem[q]['xpos'][0, :], gdat.refr.dictelem[q]['ypos'][0, :])[None, :]

            # save all reference element features
            for strgfeat in gdat.refr.namepara.elem.totl:
                refrfeattotl = [[] for q in gdat.indxrefr]
                for q in gdat.indxrefr:
                    for strgfeat in gdat.refr.namepara.elem[q]:
                        refrfeat = getattr(gdat.refr, strgfeat)
                        for l in gdat.fitt.indxpopl:
                            if len(refrfeat[q]) > 0:
                                refrfeattotl[q] = refrfeat[q]
                setattr(gdat.refr, strgfeat + 'totl', refrfeattotl)
            
            # find the reference elements inside the ROI
            gdat.indxrefrpntsrofi = [[] for q in gdat.indxrefr]
            for q in gdat.indxrefr:
                gdat.indxrefrpntsrofi[q] = np.where((np.fabs(gdat.refr.dictelem[q]['xpos'][0, :]) < gdat.maxmgangdata) & \
                                                                        (np.fabs(gdat.refr.dictelem[q]['ypos'][0, :]) < gdat.maxmgangdata))[0]
            for strgfeat in gdat.refr.namepara.elem.totl:
                refrfeat = getattr(gdat.refr, strgfeat)
                refrfeatrofi = [[] for q in gdat.indxrefr]
                for q in gdat.indxrefr:
                    if len(refrfeat[q]) > 0:
                        refrfeatrofi[q] = refrfeat[q][..., gdat.indxrefrpntsrofi[q]]
                setattr(gdat.refr, strgfeat, refrfeatrofi)
            
            # Note: gdat.refr.numbelem is (re)defined here after ROI filtering; an earlier definition (before filtering) is
            # needed upstream for strgfeat definitions and is intentionally overwritten with the post-filter counts here.
            gdat.refr.numbelem = [[] for q in gdat.indxrefr]
            gdat.refr.numbelemtotl = 0
            for q in gdat.indxrefr:
                gdat.refr.numbelem[q] = gdat.refr.dictelem[q]['xpos'].shape[1]
                gdat.refr.numbelem[q] = np.sum(gdat.refr.numbelem[q])
                gdat.refr.numbelemtotl += np.sum(gdat.refr.numbelem[q]) 
            
            ## check that all reference element features are finite
            for q in gdat.indxrefr:
                for strgfeat in gdat.refr.namepara.elem[q]:
                    if strgfeat == 'etag':
                        continue
                    refrfeat = getattr(gdat.refr, strgfeat)
                    if len(refrfeat[q]) > 0:
                        indxbadd = np.where(np.logical_not(np.isfinite(refrfeat[q])))
                        if indxbadd[0].size > 0:
                            refrfeat[q][indxbadd] = 0.
                            if gdat.typeverb > 0:
                                print('Warning: Provided reference element feature is not finite. Defaulting to 0...')
                        
                        if refrfeat[q].size == 0:
                            print('Warning! A reference element feature has length zero!')
                            print('strgfeat')
                            print(strgfeat)
                        else:
                            if np.amin(refrfeat[q]) == 0. and np.amax(refrfeat[q]) == 0.:
                                print('Warning! A reference element feature is all np.zeros!')
                                raise Exception('')
            
            ## element feature indices ordered with respect to the amplitude variable
            refrfeatsort = [[] for q in gdat.indxrefr]
            if not (gdat.typedata == 'simu' and gdat.fitt.numbparaelem == 0):
                for q in gdat.indxrefr:
                    refrparagenrscalelemampl = getattr(gdat.refr, gdat.refr.nameparagenrelemampl[q])
                    if len(refrparagenrscalelemampl[q]) > 0:
                        indxelem = np.argsort(refrparagenrscalelemampl[q][0, :])[::-1]
                        for strgfeat in gdat.refr.namepara.elem[q]:
                            refrfeat = getattr(gdat.refr, strgfeat)
                            if len(refrfeat[q]) > 0:
                                refrfeatsort[q] = refrfeat[q][..., indxelem]
                setattr(gdat.refr, strgfeat, refrfeatsort)
            
            # bin reference element features
            for q in gdat.indxrefr:
                for strgfeatfrst in gdat.refr.namepara.elem[q]:
                    if strgfeatfrst.startswith('etag'):
                        continue
                    refrfeatfrst = getattr(gdat.refr, strgfeatfrst)
                    if len(refrfeatfrst[q]) > 0:
                        blimfeatfrst = getattr(gdat.blimpara, strgfeatfrst)
                        hist = np.histogram(refrfeatfrst[q][0, :], blimfeatfrst)[0]
                        setattr(gdat.refr, 'hist' + strgfeatfrst + 'pop%d' % q, hist)
                        for strgfeatseco in gdat.refr.namepara.elem[q]:
                            if strgfeatseco.startswith('etag'):
                                continue
                            refrfeatseco = getattr(gdat.refr, strgfeatseco)
                            
                            strgfeattdim = strgfeatfrst + strgfeatseco + 'pop%d' % q
                            
                            if not checstrgfeat(strgfeatfrst, strgfeatseco):
                                continue
                            
                            if len(refrfeatseco[q]) > 0:
                                blimfeatseco = getattr(gdat.blimpara, strgfeatseco)
                                hist = np.histogram2d(refrfeatfrst[q][0, :], refrfeatseco[q][0, :], bins=(blimfeatfrst, blimfeatseco))[0]
                                setattr(gdat.refr, 'hist' + strgfeattdim, hist)
        except (AttributeError, KeyError, IndexError, TypeError):
            pass
            
        try:
            if gdat.fitt.numbpopl > 0:
                # plot settings
                ## upper limit of histograms
                if gdat.limtydathistfeat is None:
                    gdat.limtydathistfeat = histogram_frame_limits(
                        gdat.refr.numbelemtotl, gdat.fitt.maxmpara.numbelemtotl
                    )

            # initial plots
            if gdat.boolmakeplot and gdat.boolmakeplotinit:
                # problem-specific plots
                if gdat.boolmakeplotintr:
                    plot_intr(gdat)
                    #plot_pert()
                    #plot_king(gdat)
                    plot_func(gdat)
                    #plot_3fgl_thrs(gdat)
                    #if gdat.typeexpr == 'ferm':
                    #    plot_fgl3(gdat)
        except (AttributeError, KeyError, IndexError, TypeError):
            pass
        
        # find the pixels at which data count maps have local maxima
        try:
            if gdat.typepixl == 'cart':
                for i in gdat.indxener:
                    for m in gdat.indxdqlt:
                        gdat.indxxdatmaxm, gdat.indxydatmaxm = tdpy.retr_indximagmaxm(gdat.cntpdatacart[i, :, m])
        except (AttributeError, KeyError, IndexError):
            pass
    
        try:
            if gdat.liketype == 'pois' and getattr(gdat, 'retr_llik', None) is None:
                if not gdat.boolsqzeexpo and np.amax(gdat.cntpdata) < 1.:
                    raise Exception('Data counts per pixel is less than 1.')
                if (np.fabs(gdat.cntpdata - np.round(gdat.cntpdata)) > 1e-3).any():
                    raise Exception('Data are not integer counts.')
                if np.amin(gdat.cntpdata) < 0.:
                    raise Exception('Data counts are negative.')
        except (AttributeError, KeyError, IndexError):
            pass
    
        # list of variables for which the posterior is collected at each proposal
        try:
            gdat.liststrgvarbarryswep = ['memoresi', 'accpprob', 'accplprb', 'boolpropfilt', 'boolpropaccp', 'indxproptype', 'amplpert', 'facttmpr', 'deltllikprop']
            for namechro in gdat.listnamechro:
                gdat.liststrgvarbarryswep += ['chro' + namechro]
            gdat.liststrgvarbarryswep += ['ltrp']
            probtran = getattr(gdat, 'probtran', 0.)
            if probtran is None:
                probtran = 0.
            if probtran > 0.:
                for l in gdat.fitt.indxpopl:
                    gdat.liststrgvarbarryswep += ['auxiparapop%d' % l]
            gdat.liststrgvarbarryswep += ['ljcb']
        except (AttributeError, KeyError, IndexError):
            pass
    
        # write the numpy RNG state to file
        try:
            with open_narr(gdat.pathoutpcnfg + 'stat.p', 'wb') as thisfile:
                dump_pickle(np.random.get_state(), thisfile)
        except (AttributeError, KeyError, IndexError):
            pass
        
        # process lock for simultaneous plotting
        manager = mp.Manager()
        lock = manager.Lock()
        # shared state for cross-worker dynamic convergence checking (numbproc > 1)
        convshare = None
        if getattr(gdat, 'boolcheckconv', False) and gdat.numbproc > 1:
            convshare = {'chains': manager.dict(), 'boolstop': manager.Value('i', 0)}

        if gdat.typeexpr.startswith('HST_WFC3') and gdat.typedata == 'simu':
            if not hasattr(gdat, 'true'):
                gdat.true = tdpy.gdatstrt()
            if not hasattr(gdat.true, 'numbpopl') or gdat.true.numbpopl == 0:
                # Recover a minimally valid true model for HST lens simulations.
                gdat.true.indxpopl = np.arange(1, dtype=int)
                gdat.true.numbpopl = 1
                gdat.true.typeelem = ['lens']
                setp_modlemis_init(gdat, strgmodl='true')
                setp_modlemis_finl(gdat, strgmodl='true')

            if hasattr(gdat, 'fitt') and hasattr(gdat.fitt, 'indxpara') and not hasattr(gdat.true, 'indxpara'):
                # Mirror fitted-model parameter/index bookkeeping for true-model simulation.
                for name in [
                    'indxpara', 'namepara', 'scalpara', 'minmpara', 'maxmpara', 'labltotlpara',
                    'numbparagenr', 'numbparagenrbase', 'numbparagenrelem', 'numbparagenrelempopl',
                    'numbparagenrelemsing', 'numbparagenrelemcuml', 'indxparagenrelemsing', 'nameparagenrelemampl',
                    'typemodltran', 'typeevalpsfn', 'boollens', 'boollenssubh', 'boolemishost', 'typeemishost',
                    'indxsersfgrd', 'indxback', 'listnameback', 'typespatdist', 'typeprioflux', 'typeelemspateval'
                ]:
                    if hasattr(gdat.fitt, name) and not hasattr(gdat.true, name):
                        setattr(gdat.true, name, deepcopy(getattr(gdat.fitt, name)))

            if hasattr(gdat, 'true') and getattr(gdat.true, 'numbpopl', 0) > 0:
                # Honor explicit true element-count inputs when provided.
                for l in gdat.true.indxpopl:
                    name = 'numbelempop%d' % l
                    nametrue = 'true' + name
                    if hasattr(gdat, nametrue):
                        if not hasattr(gdat.true, 'this'):
                            gdat.true.this = tdpy.gdatstrt()
                        setattr(gdat.true.this, name, int(getattr(gdat, nametrue)))

                if hasattr(gdat, 'fitt') and hasattr(gdat.fitt, 'this') and hasattr(gdat.fitt.this, 'paragenrunitfull') and hasattr(gdat.true, 'numbparagenr') and not hasattr(gdat.true, 'this'):
                    gdat.true.this = tdpy.gdatstrt()
                if hasattr(gdat, 'fitt') and hasattr(gdat.fitt, 'this') and hasattr(gdat.fitt.this, 'paragenrunitfull') and hasattr(gdat.true, 'this') and not hasattr(gdat.true.this, 'paragenrunitfull'):
                    gdat.true.this.paragenrunitfull = np.copy(gdat.fitt.this.paragenrunitfull)
                if hasattr(gdat, 'fitt') and hasattr(gdat.fitt, 'this') and hasattr(gdat.fitt.this, 'paragenrscalfull') and hasattr(gdat.true, 'this') and not hasattr(gdat.true.this, 'paragenrscalfull'):
                    gdat.true.this.paragenrscalfull = np.copy(gdat.fitt.this.paragenrscalfull)
                if hasattr(gdat.true, 'indxpara') and hasattr(gdat.true, 'this') and not hasattr(gdat.true.this, 'indxpara'):
                    gdat.true.this.indxpara = deepcopy(gdat.true.indxpara)

                if hasattr(gdat.true, 'indxpara') and not hasattr(gdat.true.indxpara, 'xpossour'):
                    # Rebuild missing HST lens/source base parameters for the true model.
                    anglfact = getattr(gdat, 'anglfact', 3600. * 180. / np.pi)
                    if not hasattr(gdat.true, 'indxsersfgrd') or len(getattr(gdat.true, 'indxsersfgrd', [])) == 0:
                        gdat.true.indxsersfgrd = np.arange(1, dtype=int)
                    if not hasattr(gdat, 'stdvhostsour'):
                        gdat.stdvhostsour = 0.04 / max(anglfact, 1.)
                    truenumbelem = int(getattr(gdat, 'truenumbelempop0', 25))
                    setp_varb(gdat, 'numbelem', minm=0, maxm=max(3, truenumbelem + 5), scal='drct', valu=truenumbelem, popl=0, strgmodl='true', strgstat='this')
                    setp_varb(gdat, 'xpossour', valu=0.22 / anglfact, mean=0., stdv=gdat.stdvhostsour, strgmodl='true', strgstat='this')
                    setp_varb(gdat, 'ypossour', valu=-0.14 / anglfact, mean=0., stdv=gdat.stdvhostsour, strgmodl='true', strgstat='this')
                    setp_varb(gdat, 'sherextr', limt=[0., 0.1], strgmodl='true', strgstat='this')
                    setp_varb(gdat, 'anglsour', limt=[0., np.pi], strgmodl='true', strgstat='this')
                    setp_varb(gdat, 'sangextr', limt=[0., np.pi], strgmodl='true', strgstat='this')
                    setp_varb(gdat, 'sizesour', limt=[0.1 / anglfact, 2. / anglfact], strgmodl='true', strgstat='this')
                    setp_varb(gdat, 'ellpsour', limt=[0., 0.5], strgmodl='true', strgstat='this')
                    setp_varb(gdat, 'sizesour', valu=0.28 / anglfact, limt=[0.1 / anglfact, 2. / anglfact], strgmodl='true', strgstat='this')
                    setp_varb(gdat, 'ellpsour', valu=0.22, limt=[0., 0.5], strgmodl='true', strgstat='this')
                    setp_varb(gdat, 'anglsour', valu=1.1, limt=[0., np.pi], strgmodl='true', strgstat='this')
                    setp_varb(gdat, 'fluxsour', valu=3e-17, limt=np.array([1e-22, 5e-17]), strgmodl='true', strgstat='this')
                    setp_varb(gdat, 'sindsour', valu=1.2, limt=np.array([0., 4.]), strgmodl='true', strgstat='this')
                    for e in gdat.true.indxsersfgrd:
                        setp_varb(gdat, 'xposhost', valu=0., mean=0., stdv=gdat.stdvhostsour, strgmodl='true', isfr=e, strgstat='this')
                        setp_varb(gdat, 'yposhost', valu=0., mean=0., stdv=gdat.stdvhostsour, strgmodl='true', isfr=e, strgstat='this')
                        setp_varb(gdat, 'fluxhost', valu=8e-16, limt=np.array([1e-20, 2e-15]), strgmodl='true', isfr=e, strgstat='this')
                        setp_varb(gdat, 'sizehost', valu=1. / anglfact, limt=[0.1 / anglfact, 4. / anglfact], strgmodl='true', isfr=e, strgstat='this')
                        setp_varb(gdat, 'beinhost', valu=1.5 / anglfact, limt=[0.5 / anglfact, 2. / anglfact], strgmodl='true', isfr=e, strgstat='this')
                        setp_varb(gdat, 'ellphost', limt=[0., 0.5], strgmodl='true', isfr=e, strgstat='this')
                        setp_varb(gdat, 'anglhost', limt=[0., np.pi], strgmodl='true', isfr=e, strgstat='this')
                        setp_varb(gdat, 'serihost', valu=4., limt=[1., 8.], strgmodl='true', isfr=e, strgstat='this')

                    # Fallback: rebuild missing index bookkeeping directly for eval_modl/proc_samp.
                    if not hasattr(gdat.true, 'this'):
                        gdat.true.this = tdpy.gdatstrt()
                    parascale = np.asarray(getattr(gdat.true.this, 'paragenrscalfull', np.array([])), dtype=float)
                    paraunit = np.asarray(getattr(gdat.true.this, 'paragenrunitfull', np.array([])), dtype=float)
                    if paraunit.size != parascale.size:
                        paraunit = np.zeros(parascale.size)

                    genrbase = list(np.asarray(getattr(gdat.true.indxpara, 'genrbase', np.array([], dtype=int)), dtype=int))

                    def _ensure_base(name, default):
                        nonlocal parascale, paraunit, genrbase
                        if hasattr(gdat.true.indxpara, name):
                            return int(getattr(gdat.true.indxpara, name))
                        idx = int(parascale.size)
                        setattr(gdat.true.indxpara, name, idx)
                        parascale = np.append(parascale, float(default))
                        paraunit = np.append(paraunit, 0.)
                        genrbase.append(idx)
                        return idx

                    _ensure_base('xpossour', getattr(gdat.true.this, 'xpossour', 0.22 / anglfact))
                    _ensure_base('ypossour', getattr(gdat.true.this, 'ypossour', -0.14 / anglfact))
                    _ensure_base('fluxsour', getattr(gdat.true.this, 'fluxsour', 3e-17))
                    _ensure_base('sindsour', getattr(gdat.true.this, 'sindsour', 1.2))
                    _ensure_base('sizesour', getattr(gdat.true.this, 'sizesour', 0.28 / anglfact))
                    _ensure_base('ellpsour', getattr(gdat.true.this, 'ellpsour', 0.22))
                    _ensure_base('anglsour', getattr(gdat.true.this, 'anglsour', 1.1))
                    _ensure_base('sherextr', getattr(gdat.true.this, 'sherextr', 0.02))
                    _ensure_base('sangextr', getattr(gdat.true.this, 'sangextr', 0.))
                    _ensure_base('xposhostisf0', getattr(gdat.true.this, 'xposhostisf0', 0.))
                    _ensure_base('yposhostisf0', getattr(gdat.true.this, 'yposhostisf0', 0.))
                    _ensure_base('fluxhostisf0', getattr(gdat.true.this, 'fluxhostisf0', 8e-16))
                    _ensure_base('sizehostisf0', getattr(gdat.true.this, 'sizehostisf0', 1. / anglfact))
                    _ensure_base('ellphostisf0', getattr(gdat.true.this, 'ellphostisf0', 0.1))
                    _ensure_base('anglhostisf0', getattr(gdat.true.this, 'anglhostisf0', 0.))
                    _ensure_base('serihostisf0', getattr(gdat.true.this, 'serihostisf0', 4.))
                    _ensure_base('beinhostisf0', getattr(gdat.true.this, 'beinhostisf0', 1.5 / anglfact))
                    if getattr(gdat.true, 'numbpopl', 0) > 0:
                        numbindx = _ensure_base('numbelempop0', truenumbelem)
                        gdat.true.indxpara.numbelem = np.array([numbindx], dtype=int)

                    gdat.true.indxpara.genrbase = np.array(genrbase, dtype=int)
                    gdat.true.indxpara.genrbasepert = np.array(genrbase, dtype=int)
                    gdat.true.indxpara.genr = np.array(genrbase, dtype=int)
                    gdat.true.this.paragenrscalfull = parascale
                    gdat.true.this.paragenrunitfull = paraunit
                    gdat.true.numbparagenrbase = len(genrbase)
                    gdat.true.numbparagenr = parascale.size

                if hasattr(gdat.true, 'numbparagenr') and hasattr(gdat.true, 'this'):
                    numbparagenrtrue = int(getattr(gdat.true, 'numbparagenr', 0))
                    if numbparagenrtrue > 0 and (not hasattr(gdat.true.this, 'paragenrunitfull') or np.asarray(gdat.true.this.paragenrunitfull).size != numbparagenrtrue):
                        gdat.true.this.paragenrunitfull = np.zeros(numbparagenrtrue)
                    if numbparagenrtrue > 0 and (not hasattr(gdat.true.this, 'paragenrscalfull') or np.asarray(gdat.true.this.paragenrscalfull).size != numbparagenrtrue):
                        gdat.true.this.paragenrscalfull = np.zeros(numbparagenrtrue)
                if not hasattr(gdat, 'maxmgangdata'):
                    gdat.maxmgangdata = 2. / anglfact
                if not hasattr(gdat, 'numbsidecart'):
                    gdat.numbsidecart = int(np.sqrt(getattr(gdat, 'numbpixlcart', getattr(gdat, 'numbpixl', 1))))
                if not hasattr(gdat, 'numbpixlcart'):
                    gdat.numbpixlcart = gdat.numbsidecart**2
                if not hasattr(gdat, 'indxpixlcart'):
                    gdat.__dict__['indxpixlcart'] = np.arange(getattr(gdat, 'numbpixlcart', getattr(gdat, 'numbpixl', 0)), dtype=int)
                if not hasattr(gdat, 'sizepixl'):
                    gdat.sizepixl = 2. * gdat.maxmgangdata / max(gdat.numbsidecart, 1)
                if not hasattr(gdat, 'apix'):
                    gdat.apix = gdat.sizepixl**2
                if not hasattr(gdat, 'xposgrid') or not hasattr(gdat, 'yposgrid'):
                    blimx = np.linspace(-gdat.maxmgangdata, gdat.maxmgangdata, gdat.numbsidecart + 1)
                    blimy = np.linspace(-gdat.maxmgangdata, gdat.maxmgangdata, gdat.numbsidecart + 1)
                    bctrx = bin_centers_from_edges(blimx)
                    bctry = bin_centers_from_edges(blimy)
                    indxsidemesh = np.meshgrid(np.arange(gdat.numbsidecart), np.arange(gdat.numbsidecart), indexing='ij')
                    xposgrid = bctrx[indxsidemesh[0].flatten()]
                    yposgrid = bctry[indxsidemesh[1].flatten()]
                    gdat.__dict__['xposgrid'] = xposgrid
                    gdat.__dict__['yposgrid'] = yposgrid
                    gdat.__dict__['xposgridfull'] = np.copy(xposgrid)
                    gdat.__dict__['yposgridfull'] = np.copy(yposgrid)
                    gdat.__dict__['shapcart'] = (gdat.numbsidecart, gdat.numbsidecart)
                    gdat.__dict__['xposgridcart'] = xposgrid.reshape(gdat.shapcart)
                    gdat.__dict__['yposgridcart'] = yposgrid.reshape(gdat.shapcart)
                if not hasattr(gdat, 'indxpixl'):
                    gdat.indxpixl = np.arange(gdat.numbpixlcart, dtype=int)
                if not hasattr(gdat, 'indxpixlrofi'):
                    gdat.indxpixlrofi = np.arange(gdat.numbpixlcart, dtype=int)

                # If cntpdata is still a flat placeholder, generate true counts through the native model path.
                cntpdata = np.asarray(getattr(gdat, 'cntpdata', np.array([])))
                if cntpdata.size == 0 or (cntpdata.size > 0 and np.std(cntpdata) == 0. and np.all(cntpdata == 1.)):
                    proc_samp(gdat, None, 'this', 'true', boolinit=True)

        if not getattr(gdat, 'boolsimuonly', False) and gdat.fitt.numbparagenrbase == 0 and gdat.fitt.numbpopl == 0:
            if gdat.typeexpr.startswith('HST_WFC3'):
                # Recover a minimal non-empty fit model for HST lens runs.
                gdat.fitt.indxpopl = np.arange(1, dtype=int)
                gdat.fitt.typeelem = ['lens']
                setp_modlemis_init(gdat, strgmodl='fitt')
                setp_modlemis_finl(gdat, strgmodl='fitt')
            if gdat.fitt.numbparagenrbase == 0 and gdat.fitt.numbpopl == 0:
                raise RuntimeError('No fitting parameters configured; cannot run MCMC. Provide a non-empty fitting model.')
        if gdat.boolcondcatl and gdat.condcatl_coordinate_names != ('xpos', 'ypos'):
            for population in gdat.fitt.indxpopl:
                number = len(gdat.fitt.this.indxelemfull[population])
                if number:
                    catalog = gdat.fitt.this.dictelem[population]
                    for name in gdat.condcatl_coordinate_names:
                        if name not in catalog or np.shape(catalog[name]) != (number,):
                            raise ValueError('Condensation coordinate %r is unavailable in population %d.' % (name, population))
        if hasattr(gdat, '_fixed_initial_by_chain'):
            values = np.asarray(gdat._fixed_initial_by_chain)
            if (gdat.typeexpr != 'gener' or gdat.fitt.numbpopl != 0
                    or values.shape != (gdat.numbproc, gdat.fitt.numbparagenrbase)
                    or values.dtype.kind not in 'iuf' or not np.isfinite(values).all()):
                raise ValueError('Chain initial values must match the worker and parameter counts.')
            unit_values = np.array([[cdfn_paragenrscalbase(gdat, 'fitt', value, index)
                                     for index, value in enumerate(row)] for row in values])
            if not np.isfinite(unit_values).all() or np.any((unit_values <= 0.) | (unit_values >= 1.)):
                raise ValueError('Chain initial values must map strictly inside the prior support.')
            gdat._fixed_initial_unit_by_chain = unit_values
        
        if gdat.typeverb > 0:
            print('Writing the global state to the disc before spawning workers...')
        if gdat.typedata == 'simu' and gdat.typeexpr.startswith('HST_WFC3') and hasattr(gdat, 'cntpdata') and \
                        hasattr(gdat, 'fitt') and hasattr(gdat.fitt, 'this') and hasattr(gdat.fitt.this, 'cntpmodl'):
            meancntpmodlinit = float(np.mean(gdat.fitt.this.cntpmodl)) if np.size(gdat.fitt.this.cntpmodl) > 0 else 0.
            meancntpdatainit = float(np.mean(gdat.cntpdata)) if np.size(gdat.cntpdata) > 0 else 0.
            if np.isfinite(meancntpmodlinit) and np.isfinite(meancntpdatainit) and \
                            meancntpmodlinit > 0. and meancntpdatainit > 0. and meancntpmodlinit < 0.05 * meancntpdatainit:
                factrsclinit = meancntpdatainit / meancntpmodlinit
                gdat.fitt.this.cntpmodl *= factrsclinit
                if hasattr(gdat.fitt.this, 'cntpbgrd'):
                    gdat.fitt.this.cntpbgrd *= factrsclinit
                if hasattr(gdat.fitt.this, 'cntplens'):
                    gdat.fitt.this.cntplens *= factrsclinit
                if hasattr(gdat.fitt.this, 'cntpresi'):
                    gdat.fitt.this.cntpresi = gdat.cntpdata - gdat.fitt.this.cntpmodl
                if gdat.typeverb > -1:
                    print('Warning: rescaled saved initial fitted HST count maps by %.3g to match data scale.' % factrsclinit)
        narr_task('Writing mandatory initialization state to disk.', gdat=gdat, phase='during', major=True)
        setp_propelemdata(gdat)
        _retr_stateproposalcallbacks(gdat)
        path = gdat.pathoutpcnfg + 'gdatinit'
        try:
            writfile(gdat, path)
        except (AttributeError, TypeError) as excp:
            raise RuntimeError('Failed to write mandatory sampler state file gdatinit. Resolve model configuration issues before continuing.') from excp
        try:
            gdat.filestat = open_narr(gdat.pathoutpcnfg + 'stat.txt', 'w')
            gdat.filestat.write('gdatinit written.\n')
            gdat.filestat.close()
        except (AttributeError, KeyError, IOError):
            pass

        if gdat.typeexpr.startswith('HST_WFC3') and gdat.typedata == 'simu':
            try:
                plot_init(gdat)
            except Exception as excp:
                print('Warning: plot_init failed during HST simulation initialization; continuing to sampling. Details: %s' % str(excp))
            if getattr(gdat, 'boolsimuonly', False):
                if gdat.typeverb > 0:
                    print('Simulation-only mode is enabled: data generation is complete and sampling/finalization will not run.')
                narr_task('Simulation-only run completed.', gdat=gdat, phase='after', major=True)
                return gdat.strgcnfg
        
        # perform an initial run, sampling from the prior
        try:
            if gdat.checprio:
                
                if gdat.typeverb > 0:
                    print('Sampling from the prior...')
                narr_task('Starting prior sampling.', gdat=gdat, phase='before', major=True)
            
                ## perform sampling
                worksamp(gdat, lock, strgpdfn='prio', convshare=convshare)
                
                ## post process the samples
                proc_finl(gdat=gdat, strgpdfn='prio')
                narr_task('Completed prior sampling.', gdat=gdat, phase='after', major=True)
            
            if gdat.typeverb > 0:
                print('Sampling from the posterior...')
            narr_task('Starting posterior sampling.', gdat=gdat, phase='before', major=True)
            
            # run the sampler
            worksamp(gdat, lock, convshare=convshare)
            narr_task('Completed posterior sampling.', gdat=gdat, phase='after', major=True)
        
        except (AttributeError, KeyError, IndexError, TypeError) as excp:
            raise RuntimeError('Sampling failed due to incomplete or inconsistent model configuration.') from excp
    
    # post process the samples
    proc_finl(gdat=gdat)
    
    # make animations
    try:
        if gdat.makeanim and gdat.numbplotfram > 1:
            proc_anim(gdat.strgcnfg, pathbase=gdat.pathbase)
    except (AttributeError, KeyError):
        pass

    try:
        if gdat.typeverb > 0:
            print('The output is at ' + gdat.pathoutpcnfg)
            try:
                if gdat.boolmakeplot:
                    print('The plots are at ' + gdat.pathplotcnfg)
            except AttributeError:
                pass
            print('PCAT has run successfully. Returning to the OS...')

    except (AttributeError, KeyError):
        pass

    if hasattr(gdat, 'pathplotcnfg'):
        _remove_empty_directories(gdat.pathplotcnfg)
    
    print('PCAT initialization completed successfully.')
    return gdat
def _sample_generic(**kwargs):
    """Register fixed base parameters, then execute the standard PCAT pipeline."""
    parameter_names = list(kwargs.pop('parameter_names'))
    prior_types = np.asarray(kwargs.pop('prior_types'), dtype=object)
    prior_minima = np.asarray(kwargs.pop('prior_minima'), dtype=float)
    prior_maxima = np.asarray(kwargs.pop('prior_maxima'), dtype=float)
    parameter_count = len(parameter_names)
    if len(set(parameter_names)) != parameter_count:
        raise ValueError('Generic PCAT parameter names must be unique.')
    for name, values in (
        ('prior_types', prior_types),
        ('prior_minima', prior_minima),
        ('prior_maxima', prior_maxima),
    ):
        if values.shape != (parameter_count,):
            raise ValueError('%s must have one entry per parameter.' % name)
    if not np.all(np.isin(prior_types, ['self', 'gaus'])):
        raise ValueError("Generic PCAT priors must use 'self' or 'gaus' scaling.")

    prior_means = np.asarray(kwargs.pop('prior_means', np.zeros(parameter_count)), dtype=float)
    prior_stdvs = np.asarray(kwargs.pop('prior_stdvs', np.ones(parameter_count)), dtype=float)
    proposal_scales = np.asarray(kwargs.pop('proposal_scales', np.full(parameter_count, 0.05)), dtype=float)
    proposal_correlation = np.asarray(
        kwargs.pop('proposal_correlation', np.eye(parameter_count)), dtype=float
    )
    proposal_blocks = tuple(
        tuple(int(index) for index in block)
        for block in kwargs.pop('proposal_blocks', ())
    )
    initial_values = kwargs.pop('initial_values', None)
    for name, values in (
        ('prior_means', prior_means),
        ('prior_stdvs', prior_stdvs),
        ('proposal_scales', proposal_scales),
    ):
        if values.shape != (parameter_count,):
            raise ValueError('%s must have one entry per parameter.' % name)
    if initial_values is not None:
        initial_values = np.asarray(initial_values, dtype=float)
        if initial_values.shape != (parameter_count,):
            raise ValueError('initial_values must have one entry per parameter.')
        for name, value in zip(parameter_names, initial_values):
            kwargs['init' + name] = float(value)
    if proposal_correlation.shape != (parameter_count, parameter_count):
        raise ValueError('proposal_correlation must be square with one row per parameter.')
    if not np.allclose(proposal_correlation, proposal_correlation.T):
        raise ValueError('proposal_correlation must be symmetric.')
    np.linalg.cholesky(proposal_correlation)
    if any(
        len(block) < 2
        or len(set(block)) != len(block)
        or min(block) < 0
        or max(block) >= parameter_count
        for block in proposal_blocks
    ):
        raise ValueError('proposal_blocks must contain unique valid parameter indices.')

    indxpara = tdpy.gdatstrt()
    indxpara.bacp = np.array([], dtype=int)
    indxpara.numbelem = np.array([], dtype=int)
    for index, name in enumerate(parameter_names):
        setattr(indxpara, name, index)
    dictfitt = {
        'indxpopl': np.array([], dtype=int),
        'typeelem': [],
        'indxpara': indxpara,
    }
    for feature, values in (
        ('minm', prior_minima),
        ('maxm', prior_maxima),
        ('scal', prior_types),
        ('mean', prior_means),
        ('stdv', prior_stdvs),
        ('lablroot', np.asarray(parameter_names, dtype=object)),
        ('lablunit', np.full(parameter_count, '', dtype=object)),
        ('labl', np.asarray(parameter_names, dtype=object)),
        ('labltotl', np.asarray(parameter_names, dtype=object)),
        ('name', np.asarray(parameter_names, dtype=object)),
    ):
        container = tdpy.gdatstrt()
        for name, value in zip(parameter_names, values):
            setattr(container, name, value)
        dictfitt[feature + 'para'] = container

    kwargs.update({
        'typeexpr': 'gener',
        'typedata': 'inpt',
        'dictfitt': dictfitt,
        'stdvpropbase': proposal_scales,
        'proposal_correlation': proposal_correlation,
        'proposal_blocks': proposal_blocks,
        'probtran': 0.,
        'probspmr': 0.,
        'boolcondcatl': False,
        'boolbinsener': False,
        'numbener': 1,
        'numbpixl': 1,
        'numbdqlt': 1,
        'numbdata': 1,
        'sbrtdata': np.zeros((1, 1, 1)),
        'cntpdata': np.ones((1, 1, 1)),
        'expo': np.ones((1, 1, 1)),
    })
    for name in (
        'boolmakeplot',
        'boolmakeplotinit',
        'boolmakeplotfram',
        'boolmakeplotfinlprio',
        'boolmakeplotfinlpost',
        'makeanim',
        'boolmakeanimprop',
    ):
        kwargs.setdefault(name, False)
    gdat = init(kwargs)
    return readfile(gdat.pathoutpcnfg + 'gdatfinlpost')


def sample(typeplotback=None, **kwargs):
    """Run PCAT with a scoped white or dark plotting background."""
    if typeplotback is None:
        typeplotback = 'dark' if tdpy.plot_background_colors()[0] == 'black' else 'white'
    with tdpy.plot_style(typeplotback):
        return _sample_with_plot_style(typeplotback=typeplotback, **kwargs)


def _sample_with_plot_style(**kwargs):
    typeexpr = kwargs.get('typeexpr')
    if typeexpr == 'gener':
        result = _sample_generic(**kwargs)
    elif isinstance(typeexpr, str) and (typeexpr in ['chan', 'ferm', 'fire', 'gmix', 'sdss'] or typeexpr.startswith('HST_WFC3')):
        gdat = init_image(**kwargs)
        result = init(gdat.__dict__)
    else:
        result = init(kwargs)
    if (getattr(result, 'boolmakeplot', False)
            and getattr(result, 'boolmakeplotfinlpost', False)
            and hasattr(result, 'listpostparagenrscalbase')):
        from .plotting import plot_posterior_convergence, plot_sampler_overview

        output_root = retr_pathplotcnfg(
            kwargs.get('pathbase') or result.pathbase,
            kwargs.get('strgcnfg') or result.strgcnfg,
        )
        plot_posterior_convergence(
            result, Path(output_root) / 'post' / 'convergence',
            typefileplot=getattr(result, 'typefileplot', 'png'),
        )
        plot_sampler_overview(
            result, Path(output_root) / 'post' / 'operation',
            typefileplot=getattr(result, 'typefileplot', 'png'),
        )
    return result


def retr_dictpcatinpt():
    
    dictpcatinpt = dict()
    dictpcatinpt['dicttrue'] = dict()
    dictpcatinpt['dictfitt'] = dict()
    dictpcatinpt['dictfitt']['maxmpara'] = tdpy.gdatstrt()
    dictpcatinpt['dicttrue']['maxmpara'] = tdpy.gdatstrt()
    
    return dictpcatinpt


def sample_parallel( \
             dictpcatinptvari, \
             listlablcnfg, \
             forcneww=False, \
             forcprev=False, \
             strgpara=False, \
             
             # input dictionary to PCAT
             dictpcatinpt=None, \
            
             # Boolean flag to execute the runs in parallel
             boolexecpara=True, \
             
             strgcnfgextnexec=None, \
             listnamevarbcomp=[], \
             listscalvarbcomp=[], \
             listlablvarbcomp=[], \
             listtypevarbcomp=[], \
             listpdfnvarbcomp=[], \
             listgdatvarbcomp=[], \
             
             # parameter name, axis label, tick values and scaling of the input variable changed across PCAT runs
             namexaxivari=None, \
             lablxaxivari=None, \
             tickxaxivari=None, \
             scalxaxivari=None, \
             
            ):

    typeverbnarr = 1
    if dictpcatinpt is not None and 'typeverb' in dictpcatinpt:
        typeverbnarr = dictpcatinpt['typeverb']
    else:
        for dicttemp in dictpcatinptvari.values():
            if isinstance(dicttemp, dict) and 'typeverb' in dicttemp:
                typeverbnarr = dicttemp['typeverb']
                break

    narr_task('Starting array-mode batch execution.', phase='before', major=True, typeverb=typeverbnarr)
    if typeverbnarr > 0:
        print('Running PCAT in array mode...')
    
    numbiter = len(dictpcatinptvari)
    indxiter = np.arange(numbiter) 
    
    pathbase = os.path.normpath(get_repository_path())
    
    cntrcomp = 0
    
    if boolexecpara:
        cntrproc = 0

    liststrgcnfg = []
    listpridchld = []
    listnamecnfgextn = list(dictpcatinptvari.keys())
    if typeverbnarr > 1:
        print('listnamecnfgextn')
        print(listnamecnfgextn)
    for k, strgcnfgextn in enumerate(listnamecnfgextn):
        narr_task('Preparing configuration %d/%d (%s).' % (k + 1, len(listnamecnfgextn), strgcnfgextn), phase='during', typeverb=typeverbnarr)
        
        if strgcnfgextnexec is not None:
            if strgcnfgextn != strgcnfgextnexec:
                continue
        
        strgcnfg = inspect.stack()[1][3] + '_' + strgcnfgextn
        
        if dictpcatinpt is None:
            dictvarbtemp = dict()
        else:
            dictvarbtemp = deepcopy(dictpcatinpt)
        
        for strgvarb, valu in dictpcatinptvari[strgcnfgextn].items():
            dictvarbtemp[strgvarb] = valu
        dictvarbtemp['strgcnfg'] = strgcnfg
        
        liststrgcnfgprev = retr_liststrgcnfgprev(strgcnfg, pathbase)
        cntrcomp += 1

        if (not forcneww and strgcnfgextnexec is None or forcprev and strgcnfgextnexec is not None) and len(liststrgcnfgprev) > 0:
            if typeverbnarr > 0:
                print('Found at least one previous run with the configuration %s' % strgcnfg)
                print('Reusing the most recent completed run instead of launching a new execution for this configuration.')
            liststrgcnfg.append(liststrgcnfgprev[-1])
        else:
            if len(liststrgcnfgprev) > 0:
                if typeverbnarr > 0:
                    print('Found at least one previous run. But, repeating the run anways...')
            else:
                if typeverbnarr > 1:
                    print('Did not find any previous run.')
            if boolexecpara and strgcnfgextnexec is None:
                cntrproc += 1
                prid = os.fork()
                if prid > 0:
                    listpridchld.append(prid)
                else:
                    narr_task('Launching child execution for %s.' % strgcnfgextn, phase='before', major=True, typeverb=typeverbnarr)
                    if typeverbnarr > 1:
                        print('Forking a child process to run the configuration extension...')
                    strgcnfg = sample(**dictvarbtemp)
                    narr_task('Completed child execution for %s.' % strgcnfgextn, phase='after', major=True, typeverb=typeverbnarr)
                    os._exit(0)
            else:
                narr_task('Running configuration %s in current process.' % strgcnfgextn, phase='before', major=True, typeverb=typeverbnarr)
                if typeverbnarr > 1:
                    print('Calling the main PCAT function without forking a child...')
                liststrgcnfg.append(sample(**dictvarbtemp))
                narr_task('Completed configuration %s.' % strgcnfgextn, phase='after', major=True, typeverb=typeverbnarr)
    
    if boolexecpara and strgcnfgextnexec is None:
        for prid in listpridchld:
            os.waitpid(prid, 0)
        if cntrproc > 0:
            if typeverbnarr > 0:
                print('Exiting before comparion plots because of parallel execution...')
            return
    
    if cntrcomp == 0:
        if typeverbnarr > 0:
            print('Found no runs...')

    if dictpcatinpt is not None and dictpcatinpt.get('boolsimuonly', False):
        if typeverbnarr > 0:
            print('Simulation-only mode is enabled; skipping final-processing and comparison plots.')
        return

    if typeverbnarr > 0:
        print('Final-processing run outputs...')
    for strgcnfg in liststrgcnfg:
        narr_task('Final-processing %s.' % strgcnfg, phase='during', major=True, typeverb=typeverbnarr)
        if typeverbnarr > 1:
            print('strgcnfg')
            print(strgcnfg)
        proc_finl(strgcnfg=strgcnfg, strgpdfn='post')
        proc_anim(strgcnfg)
    
    strgtimestmp = tdpy.retr_strgtimestmp()
    
    if strgcnfgextnexec is not None or namexaxivari is None: 
        return
    
    if typeverbnarr > 0:
        print('Making plots to compare the output of different PCAT runs...')
    narr_task('Building comparison plots across runs.', phase='before', major=True, typeverb=typeverbnarr)
     
    if 'boolsimuonly' in dictvarb and dictvarb['boolsimuonly']:
        listgdat = retr_listgdat(liststrgcnfg, typegdat='init')
    else:
        listgdat = retr_listgdat(liststrgcnfg)
    
    numbgdat = len(listgdat)

    for namevarbscal in listgdat[0].listnamevarbscal:
        booltemp = True
        for k in range(1, numbgdat - 1):
            if not namevarbscal in listgdat[k].listnamevarbscal:
                booltemp = False
        if booltemp:
            if namevarbscal in listnamevarbcomp:
                raise Exception('')
            listnamevarbcomp += [namevarbscal]
            listscalvarbcomp += [getattr(listgdat[0], 'scal' + namevarbscal)]
            listlablvarbcomp += [getattr(listgdat[0], 'labl' + namevarbscal + 'totl')]
            listtypevarbcomp += ['pctl']
            listpdfnvarbcomp += ['post']
            listgdatvarbcomp += ['post']
    
    # add others to the variable list
    listnamevarbcomp += ['lliktotl', 'lliktotl', 'infopost', 'bcom', 'lliktotl', 'lliktotl', 'lliktotl', 'levipost']
    listscalvarbcomp += ['self', 'self', 'self', 'self', 'self', 'self', 'self', 'self']
    listlablvarbcomp += [r'$\ln P(D|M_{min})$', r'$\ln P(D|M_{max})$', r'$D_{KL}$', r'$\eta_B$', r'$\sigma_{P(D|M)}$', r'$\gamma_{P(D|M)}$', \
                                                                                                                    r'$\kappa_{P(D|M)}$', r'$\ln P_H(D)$']
    listtypevarbcomp += ['minm', 'maxm', '', '', 'stdv', 'skew', 'kurt', '']
    listpdfnvarbcomp += ['post', 'post', 'post', 'post', 'post', 'post', 'post', 'post']
    listgdatvarbcomp += ['post', 'post', 'post', 'post', 'post', 'post', 'post', 'post']
    
    arrytemp = np.array([len(listnamevarbcomp), len(listscalvarbcomp), len(listlablvarbcomp), len(listtypevarbcomp), len(listpdfnvarbcomp), len(listgdatvarbcomp)])
    if (arrytemp - np.mean(arrytemp) != 0.).all():
        raise Exception('')

    # add log-evidence to the variable list, if prior is also sampled
    booltemp = True
    for k in range(numbgdat):
        if not listgdat[k].checprio:
            booltemp = False
    
    if booltemp:
        listgdatprio = retr_listgdat(liststrgcnfg, typegdat='finlprio')
        
        listnamevarbcomp += ['leviprio']
        listscalvarbcomp += ['self']
        listlablvarbcomp += [r'$\ln P_{pr}(D)$']
        listtypevarbcomp += ['']
        listpdfnvarbcomp += ['prio']
        listgdatvarbcomp += ['prio']
    
    # time stamp
    strgtimestmp = tdpy.retr_strgtimestmp()
    
    dictoutp = dict()
    liststrgvarbtotl = []
    for (typevarbcomp, pdfnvarbcomp, namevarbcomp) in zip(listtypevarbcomp, listpdfnvarbcomp, listnamevarbcomp):
        strgtemp = typevarbcomp + pdfnvarbcomp + namevarbcomp
        liststrgvarbtotl.append(strgtemp)
        dictoutp[strgtemp] = [[] for k in range(numbiter)]
    
    for k in indxiter:
        for a, strgvarbtotl in enumerate(liststrgvarbtotl):
            if listgdatvarbcomp[a] == 'prio':
                gdattemp = listgdatprio[k]
            else:
                gdattemp = listgdat[k]
            dictoutp[strgvarbtotl][k] = getattr(gdattemp, strgvarbtotl)

    pathvisuinsp = '%s/visu/%s_%s/' % (gdat.pathbase, strgtimestmp, inspect.stack()[1][3])
    make_directory(pathvisuinsp)
    cmnd = 'gs -dBATCH -dNOPAUSE -q -sDEVICE=pdfwrite -sOutputFile=%smrgd.%s' % (pathvisuinsp, gdat.typefileplot)
    for strgvarbtotl, varboutp in dictoutp.items():
        
        figr, axis = plt.subplots(figsize=(6, 6))
        ydat = np.empty(numbiter)
        yerr = np.zeros((2, numbiter))
            
        indxlist = liststrgvarbtotl.index(strgvarbtotl)
        
        if listscalvarbcomp is None:
            scalyaxi = getattr(listgdat[0], 'scal' + listnamevarbcomp[indxlist])
        else:
            scalyaxi = listscalvarbcomp[indxlist]
        
        lablyaxi = listlablvarbcomp[indxlist]
        
        if listtypevarbcomp[indxlist] == 'pctl':
            trueyaxi = getattr(listgdat[0], 'true' + listnamevarbcomp[indxlist])
        else:
            trueyaxi = getattr(listgdat[0], 'true' + listtypevarbcomp[indxlist] + listnamevarbcomp[indxlist])
        
        for k in indxiter:
            
            if isinstance(varboutp[k], list) or isinstance(varboutp[k], np.ndarray) and varboutp[k].ndim > 2:
                raise Exception('')
            elif isinstance(varboutp[k], float):
                ydat[k] = varboutp[k]
            else:
                if listtypevarbcomp[indxlist] != 'pctl':
                    yerr[:, k] = 0.
                if varboutp[k].ndim == 2:
                    if varboutp[k].shape[1] != 1:
                        raise Exception('varboutp format is wrong.')
                    varboutp[k] = varboutp[k][:, 0]
                    if listtypevarbcomp[indxlist] == 'pctl':
                        yerr[:, k] = getattr(listgdat[k], 'errr' + listpdfnvarbcomp[indxlist] + listnamevarbcomp[indxlist])[:, 0]
                else:
                    if listtypevarbcomp[indxlist] == 'pctl':
                        yerr[:, k] = getattr(listgdat[k], 'errr' + listpdfnvarbcomp[indxlist] + listnamevarbcomp[indxlist])
                ydat[k] = varboutp[k][0]
        
        axis.errorbar(indxiter+1., ydat, yerr=yerr, color='b', ls='', markersize=15, marker='o', lw=3)
        indxstrgcnfgyerr = np.where((yerr[0, :] > 0.) | (yerr[1, :] > 0.))[0]
        if indxstrgcnfgyerr.size > 0:
            temp, listcaps, temp = axis.errorbar(indxiter[indxstrgcnfgyerr]+1., ydat[indxstrgcnfgyerr], yerr=yerr[:, indxstrgcnfgyerr], \
                                                                                color='b', ls='', capsize=15, markersize=15, marker='o', lw=3)
            for caps in listcaps:
                caps.set_markeredgewidth(3)
        
        if trueyaxi is not None:
            axis.axhline(trueyaxi, ls='--', color='g')
        
        if lablxaxivari is None:
            lablxaxivari = getattr(listgdat[0], 'labl' + namexaxivari + 'totl')
        
        if scalxaxivari is None:
            scalxaxivari = getattr(listgdat[0], 'scal' + namexaxivari)
        
        axis.set_xlabel(lablxaxivari)
        axis.set_xticks(indxiter+1.)
        axis.set_xticklabels(tickxaxivari)
        
        axis.set_ylabel(lablyaxi)
        if scalyaxi == 'logt':
            axis.set_yscale('log')
        plt.tight_layout()
        
        pathfull = '%s%s_%s_%s.%s' % (pathvisuinsp, strgtimestmp, inspect.stack()[1][3], liststrgvarbtotl[indxlist], gdat.typefileplot)
        if typeverbnarr > 1:
            print('Writing to %s...' % pathfull)
        plt.savefig(pathfull)
        plt.close(figr)
    
        cmnd += ' %s' % pathfull

    if typeverbnarr > 1:
        print(cmnd)
    os.system(cmnd)

    if typeverbnarr > 0:
        print('Making animations...')
    for strgcnfg in liststrgcnfg:
        narr_task('Generating animation for %s.' % strgcnfg, phase='during', typeverb=typeverbnarr)
        if typeverbnarr > 1:
            print('Working on %s...' % strgcnfg)
        proc_anim(strgcnfg=strgcnfg)
    
    if typeverbnarr > 0:
        print('Compiling run plots...')
    cmnd = 'python comp_strgcnfg.py'
    for strgcnfg in liststrgcnfg: 
        cmnd += ' %s' % strgcnfg
    os.system(cmnd)

    narr_task('Finished array-mode batch execution.', phase='after', major=True, typeverb=typeverbnarr)

    return liststrgcnfg


class logg(object):
    
    def __init__(self, gdat):
        self.terminal = sys.stdout
        gdat.pathstdo = gdat.pathoutpcnfg + 'stdo.txt'
        self.log = open_narr(gdat.pathstdo, 'a')
        pathlink = gdat.pathplotcnfg + 'stdo.txt'
        make_symlink(gdat.pathstdo, pathlink)
    
    def write(self, strg):
        if retr_boolverb():
            self.terminal.write(strg)
        self.log.write(strg)  

    def flush(self):
        pass


def worktrac(pathoutpcnfg, lock, strgpdfn, indxprocwork, convshare=None):
	
    try:
        return work(pathoutpcnfg, lock, strgpdfn, indxprocwork, convshare=convshare)
    except:
        raise Exception("".join(traceback.format_exception(*sys.exc_info())))


def opti_hess(gdat, gdatmodi):
    
    gmod = gdat.fitt

    if gmod.numbpopl > 0:
        cntr = 0
        for l in gmod.indxpopl:
            for k, nameparagenrelem in enumerate(gmod.namepara.genrelem[l]):
                gdatmodi.indxparastdp[gmod.numbparagenrbase-gmod.numbpopl+cntr] = np.concatenate(gdatmodi.this.indxparagenrelemfull[nameparagenrelem])
                cntr += 1
    
    if gmod.numbpopl > 0:
        gdatmodi.next.indxelemfull = gdatmodi.this.indxelemfull
        gdatmodi.next.indxparagenrelemfull = gdatmodi.this.indxparagenrelemfull
    else:
        gdatmodi.next.indxparagenrelemfull = None

    gdatmodi.stdpmatr = np.zeros((gdat.numbstdp, gdat.numbstdp)) 
    gdatmodi.hess = np.zeros((gdat.numbstdp, gdat.numbstdp)) 
    deltlpos = np.zeros((3, 3))
    diffpara = np.empty(gdat.numbstdp)
    for k, indxparatemp in enumerate(gdatmodi.indxparastdp):
        if len(indxparatemp) == 0:
            diffpara[k] = 0.
        else:
            diffpara[k] = min(min(np.amin(gdatmodi.this.paragenrunitfull[indxparatemp]) * 0.9, np.amin(1. - gdatmodi.this.paragenrunitfull[indxparatemp]) * 0.9), 1e-5)

    #gdatmodi.this.sampunitsave = np.copy(gdatmodi.this.paragenrunitfull)
    
    #if gmod.numbpopl > 0:
    #    gdatmodi.dictmodi = [[] for l in gmod.indxpopl]
    #    for l in gmod.indxpopl:
    #        gdatmodi.dictmodi[l] = dict()
    #        gdatmodi.dictmodi[l][gmod.nameparagenrelemampl[l] + 'indv'] = gdatmodi.this.paragenrscalfull[gdatmodi.this.indxparagenrelemfull[gmod.nameparagenrelemampl[l]][l]]
    #        for nameparagenrelem in gmod.namepara.genrelem[l]:
    #            gdatmodi.dictmodi[l]['stdv' + nameparagenrelem + 'indv'] = gdatmodi.this.paragenrscalfull[gdatmodi.this.indxparagenrelemfull[l][nameparagenrelem]]
    #if gmod.numbpopl > 0:
    #    gdatmodi.this.indxparagenrelemfullconc = np.concatenate([gdatmodi.this.indxparagenrelemfull[l]['full'] for l in gmod.indxpopl])
    #if gdat.boolpropcomp:
    #    indxsamptranprop = gdatmodi.this.indxparagenrelemfullconc
    #else:
    #    indxsamptranprop = []
    deltlpos[1, 1] = gdatmodi.this.lliktotl
    for indxstdpfrst in gdat.indxstdpprop:
        for indxstdpseco in gdat.indxstdpprop:
            
            if indxstdpfrst > indxstdpseco:
                continue
            
            if indxstdpfrst == indxstdpseco:
                
                #if gmod.numbpopl > 0:
                #    if k in gdatmodi.this.indxparagenrelemfullconc:
                #        indxtrapmoditemp = k - gmod.numbpara.genr.base
                #        indxpoplmoditemp = np.array([np.amin(np.where(indxtrapmoditemp // gmod.numbparagenrelemcumr == 0))])
                #        numbparapoplinittemp = indxtrapmoditemp - gmod.numbparagenrelemcuml[indxpoplmoditemp[0]]
                #        indxelemmoditemp = [numbparapoplinittemp // gmod.numbparagenrelemsing[indxpoplmoditemp[0]]]
                #        gmod.indxpara.genrelemmoditemp = numbparapoplinittemp % gmod.numbparagenrelemsing[indxpoplmoditemp[0]]
                #        nameparagenrelem = gmod.namepara.genrelem[indxpoplmoditemp[0]][gmod.indxpara.genrelemmoditemp] 
                #        indxsampampltemp = k - gmod.indxpara.genrelemmoditemp + gmod.indxpara.genrelemampl[indxpoplmoditemp[0]]
                #        #amplfact = gdatmodi.this.paragenrscalfull[indxsampampltemp] / getattr(gdat, 'minm' + gmod.nameparagenrelemampl[indxpoplmoditemp[0]])
                #        stdv = 1. / np.sqrt(gdatmodi.hess[indxstdpfrst, indxstdpseco])
                #        gdatmodi.stdpmatr[indxstdpfrst, indxstdpseco] += stdv
                #        gdatmodi.dictmodi[indxpoplmoditemp[0]]['stdv' + nameparagenrelem + 'indv'][indxelemmoditemp[0]] = stdv
                #        gdatmodi.dictmodi[indxpoplmoditemp[0]][gmod.nameparagenrelemampl[indxpoplmoditemp[0]] + 'indv'][indxelemmoditemp[0]] = \
                #                                                                                             gdatmodi.this.paragenrscalfull[indxsampampltemp]
                
                if len(gdatmodi.indxparastdp[indxstdpseco]) == 0:
                    continue
                
                for a in range(2):
                    gdatmodi.next.paragenrunitfull = np.copy(gdatmodi.this.paragenrunitfull)
                    if a == 0:
                        gdatmodi.next.paragenrunitfull[gdatmodi.indxparastdp[indxstdpseco]] -= diffpara[indxstdpseco]
                    if a == 1:
                        gdatmodi.next.paragenrunitfull[gdatmodi.indxparastdp[indxstdpseco]] += diffpara[indxstdpseco]
                    
                    gdatmodi.next.paragenrscalfull = icdf_paragenrscalfull(gdat, 'fitt', gdatmodi.next.paragenrunitfull, gdatmodi.next.indxparagenrelemfull)
                    
                    proc_samp(gdat, gdatmodi, 'next', 'fitt')
                    if a == 0:
                        deltlpos[0, 1] = gdatmodi.next.lliktotl
                    if a == 1:
                        deltlpos[2, 1] = gdatmodi.next.lliktotl
                
                gdatmodi.hess[indxstdpfrst, indxstdpseco] = 1. / 4. / diffpara[indxstdpseco]**2 * np.fabs(deltlpos[0, 1] + \
                                                                                                        deltlpos[2, 1] - 2. * deltlpos[1, 1])
            else:
                # Limitation: cross-group (indxstdpfrst != indxstdpseco) Hessian estimation is not computed; skip.
                continue

            if not np.isfinite(gdatmodi.hess[indxstdpfrst, indxstdpseco]):
                raise Exception('')
            if gdat.booldiag and not np.isfinite(gdatmodi.next.paragenrscalfull).all():
                raise Exception('')
            if gdatmodi.hess[indxstdpfrst, indxstdpseco] == 0.:
                raise Exception('')

    gdatmodi.hess[np.where(gdatmodi.hess == 0)] = 10.

    numbdoffefff = gmod.numbparagenrbase
    if gmod.numbpopl > 0:
        numbdoffefff += gmod.numbparagenrelempopl * 10
    gdatmodi.stdpmatr = uncertainty_from_inverse_variance(gdatmodi.hess) / np.sqrt(numbdoffefff)
    
    if (gdatmodi.stdpmatr == 0).any():
        raise Exception('')
    
    gdatmodi.stdp = gdatmodi.stdpmatr[gdat.indxstdp, gdat.indxstdp]
    

def worksamp(gdat, lock, strgpdfn='post', convshare=None): 
    narr_task('Preparing sampler workers.', gdat=gdat, phase='before', major=True)

    if not hasattr(gdat, 'pathplotcnfg') or gdat.pathplotcnfg is None:
        gdat.pathplotcnfg = retr_pathplotcnfg(gdat.pathbase, gdat.strgcnfg)
    make_directory(gdat.pathplotcnfg)
    
    pathorig = gdat.pathoutpcnfg + 'stat.txt'
    pathlink = gdat.pathplotcnfg + 'stat.txt'
    make_symlink(pathorig, pathlink)
    
    if gdat.numbproc == 1:
        narr_task('Running a single sampler worker.', gdat=gdat, phase='during', major=True)
        worktrac(gdat.pathoutpcnfg, lock, strgpdfn, 0, convshare=convshare)
    else:
        if gdat.typeverb > 0:
            print('Forking the sampler...')
        narr_task('Running %d sampler workers in parallel.' % gdat.numbproc, gdat=gdat, phase='during', major=True)

        # process pool
        pool = mp.Pool(gdat.numbproc)
        
        # spawn the processes
        workpart = functools.partial(worktrac, gdat.pathoutpcnfg, lock, strgpdfn, convshare=convshare)
        pool.map(workpart, gdat.indxproc)

        pool.close()
        pool.join()
    
    gdat.filestat = open_narr(gdat.pathoutpcnfg + 'stat.txt', 'a')
    gdat.filestat.write('gdatmodi%s written.\n' % strgpdfn)
    gdat.filestat.close()
    narr_task('Sampler workers completed and state written.', gdat=gdat, phase='after', major=True)


def work(pathoutpcnfg, lock, strgpdfn, indxprocwork, convshare=None):
    
    print('Worker #%d' % indxprocwork)
    
    # read the initial global object, gdatinit
    path = pathoutpcnfg + 'gdatinit'
    gdat = readfile(path) 
    gdat.strgpdfn = strgpdfn
    narr_task('Worker #%d loaded initial state.' % indxprocwork, gdat=gdat, phase='after', major=False)
    if not hasattr(gdat, 'listnamechro') or gdat.listnamechro is None:
        gdat.listnamechro = ['totl', 'prop', 'diag', 'save', 'plot', 'proc', 'elem', 'modl', 'llik', 'sbrtmodl']
    if not hasattr(gdat, 'indxproptype') or gdat.indxproptype is None:
        gdat.indxproptype = np.arange(5, dtype=int)
    if not hasattr(gdat, 'nameproptype') or gdat.nameproptype is None:
        gdat.nameproptype = np.array(['prop%02d' % k for k in gdat.indxproptype], dtype=object)
    if not hasattr(gdat, 'lablproptype') or gdat.lablproptype is None:
        gdat.lablproptype = np.copy(gdat.nameproptype)
    
    gmod = gdat.fitt
    if not hasattr(gmod, 'scalpara'):
        gmod.scalpara = tdpy.gdatstrt()
    if not hasattr(gmod.scalpara, 'genrbase') or gmod.scalpara.genrbase is None:
        gmod.scalpara.genrbase = ['self' for _ in range(getattr(gmod, 'numbparagenrbase', 0))]
    
    # define time functions
    timereal = time.time()
    timeproc = time.process_time()
    
    # re-seed the random number generator for this chain
    if gdat.boolseedchan:
        if gdat.typeseed == 'rand':
            np.random.seed()
        else:
            np.random.seed(int(gdat.typeseed) + indxprocwork)

    # construct a global object for the walker
    gdatmodi = tdpy.gdatstrt()
    gdatmodi.this = tdpy.gdatstrt()
    gdatmodi.next = tdpy.gdatstrt()
    gdatmodi.this.indxpara = tdpy.gdatstrt()
    gdatmodi.next.indxpara = tdpy.gdatstrt()
    gdatmodi.indxprocwork = indxprocwork
    
    gdatmodi.this = gdat.fitt.this
    if hasattr(gdat, '_fixed_initial_by_chain'):
        gdatmodi.this.paragenrscalfull = gdat._fixed_initial_by_chain[indxprocwork].copy()
        gdatmodi.this.paragenrunitfull = gdat._fixed_initial_unit_by_chain[indxprocwork].copy()

    # path of gdatmodi
    gdatmodi.pathgdatmodi = gdat.pathoutpcnfg + 'gdatmodi%04d' % gdatmodi.indxprocwork + gdat.strgpdfn
    
    print('Determining the parameter indices of the fitting model with only the floating parameters...')

    gdatmodi.booldone = False
    gdatmodi.lock = lock
    gdatmodi.indxprocwork = indxprocwork
    
    # find the list of variables for which the posterior will be calculated
    if not getattr(gdat, 'boolsimuonly', False):
        
        if gdat.typeverb > 1:
            print('gdatmodi.this.paragenrunitfull')
            print(gdatmodi.this.paragenrunitfull)
            show_paragenrscalfull(gdat, gdatmodi)
        proc_samp(gdat, gdatmodi, 'this', 'fitt')
        
        if 'logprob' not in gdat.liststrgvarbarryswep:
            gdat.liststrgvarbarryswep.append('logprob')
        gdatmodi.this.logprob = np.array([gdatmodi.this.lliktotl, gdatmodi.this.lpritotl,
                                        gdatmodi.this.lliktotl + gdatmodi.this.lpritotl], dtype=float).reshape(3)
        if 'deltllikprop' not in gdat.liststrgvarbarryswep:
            gdat.liststrgvarbarryswep.append('deltllikprop')
        gdatmodi.this.deltllikprop = np.array([np.nan])
        gdat.liststrgvarbarrysamp = []
        gdat.liststrgvarblistsamp = []
        for strg, valu in gdatmodi.this.__dict__.items():
            if not strg in gdat.liststrgvarbarryswep:
                if isinstance(valu, np.ndarray) or isinstance(valu, float):
                    gdat.liststrgvarbarrysamp.append(strg)
                elif isinstance(valu, list) and strg != 'indxparagenrfullelem' and strg != 'psfnconv' and \
                                                                     strg != 'trueindxelemasscmiss' and strg != 'trueindxelemasschits':
                    gdat.liststrgvarblistsamp.append(strg)
        if gdat.typeverb == 2:
            print('gdat.liststrgvarbarrysamp')
            print(gdat.liststrgvarbarrysamp)
            print('gdat.liststrgvarblistsamp')
            print(gdat.liststrgvarblistsamp)
        
        gdat.liststrgvarblistswep = []
        if gdat.typeverb == 2:
            print('gdat.liststrgvarblistswep')
            print(gdat.liststrgvarblistswep)

        gdat.liststrgvarblist = gdat.liststrgvarblistsamp + gdat.liststrgvarblistswep

        listnamescal = []
        if hasattr(gmod, 'namepara') and hasattr(gmod.namepara, 'scal') and gmod.namepara.scal is not None:
            listnamescal = list(gmod.namepara.scal)
        gdatmodi.liststrgchan = gdat.liststrgvarbarryswep + ['paragenrscalbase'] + listnamescal
        
        if gdat.typeverb == 2:
            print('gdatmodi.liststrgchan')
            print(gdatmodi.liststrgchan)
    
    gdat.liststrgvarbarry = gdat.liststrgvarbarrysamp + gdat.liststrgvarbarryswep
    gdatmodi.liststrgvarbarrysamp = deepcopy(gdat.liststrgvarbarrysamp)
    gdatmodi.liststrgvarbarry = deepcopy(gdat.liststrgvarbarry)
    gdatmodi.liststrgvarbarryswep = deepcopy(gdat.liststrgvarbarryswep)
    gdatmodi.liststrgvarblistsamp = deepcopy(gdat.liststrgvarblistsamp)
    gdatmodi.liststrgvarblistswep = deepcopy(gdat.liststrgvarblistswep)
    gdatmodi.liststrgvarblist = deepcopy(gdat.liststrgvarblist)
    
    ## sample index
    gdatmodi.cntrswep = 0
   
    if gdat.booldiag:
        if gdat.indxswepsave.size != gdat.numbsamp:
            raise Exception('Inappropriate number of samples.')

    # initialize the worker sampler
    
    # definitions required for the initial sample
    gdatmodi.this.boolpropfilt = True
    gdatmodi.this.boolpropaccp = True
    
    # dummy definitions required for logs
    gdatmodi.this.indxproptype = np.zeros(1, dtype=int)
    for l in gmod.indxpopl:
        if l < len(gmod.numbparagenrelemsing):
            numbparagenrelemsing = gmod.numbparagenrelemsing[l]
        else:
            numbparagenrelemsing = 0
        setattr(gdatmodi.this, 'auxiparapop%d' % l, np.zeros(numbparagenrelemsing))
    gdatmodi.this.lpri = np.zeros(gmod.numblpri)
    gdatmodi.this.lpau = np.zeros(1)
    gdatmodi.this.ltrp = np.zeros(1)
    gdatmodi.this.ljcb = np.zeros(1)
    gdatmodi.this.accpprob = np.zeros(1)
    gdatmodi.this.accplprb = np.array([-np.inf])
    gdatmodi.this.memoresi = np.zeros(1)
    gdatmodi.this.amplpert = np.zeros(1)
    gdatmodi.this.facttmpr = 1.
    
    # make sure the first sample derived variables are generated on gdatmodi
    proc_samp(gdat, gdatmodi, 'this', 'fitt')
    
    # log the initial state
    if False and gdat.typeverb > 1:
        tdpy.show_memo(gdatmodi, 'gdatmodi')
    
    for k, name in enumerate(gdat.listnamechro):
        setattr(gdatmodi.this, 'chro' + name, 0.)
    
    gdatmodi.stdp = np.copy(gdat.stdp)
    
    # indices of parameters corresping to each proposal scale
    gdatmodi.indxparastdp = [[] for k in gdat.indxstdp]
    for k in gmod.indxpara.genrbase:
        if k < gmod.numbpopl:
            continue
        gdatmodi.indxparastdp[k-gmod.numbpopl] = [k]
    
    workdict = {}
    listanimstate = []
    # list of variable names with type numpy array
    for strgvarb in gdat.liststrgvarbarry:
        valu = getattr(gdatmodi.this, strgvarb)
        if strgvarb in gdat.liststrgvarbarryswep:
            if isinstance(valu, dict):
                shap = [gdat.numbswep, len(valu.keys())]
            elif isinstance(valu, float) or isinstance(valu, bool):
                shap = [gdat.numbswep, 1]
            else:
                shap = [gdat.numbswep] + list(valu.shape)
        else:
            if isinstance(valu, float) or isinstance(valu, bool):
                shap = [gdat.numbsamp, 1]
            else:
                shap = [gdat.numbsamp] + list(valu.shape)
        workdict['list' + gdat.strgpdfn + strgvarb] = np.zeros(shap)
   
    # list of variable names with type list
    for strgvarb in gdat.liststrgvarblist:
        workdict['list' + gdat.strgpdfn + strgvarb] = []
    
    ## saved state of the sample index used for logging progress status
    gdatmodi.percswepsave = -1
   
    # store the initial sample as the best fit sample
    gdatmodi.maxmllikswep = np.sum(gdatmodi.this.llik)
    gdatmodi.indxswepmaxmllik = -1 
    
    # 'temp' something is wrong with this 
    #gdatmodi.sampmaxmllik = np.copy(gdatmodi.this.paragenrscalfull)
    
    if gdat.typeverb > 0:
        print('Sampling...')
        print('gdat.stdp')
        for k in gdat.indxstdp:
            if hasattr(gdat, 'namestdp') and len(gdat.namestdp) > k:
                namestdptemp = gdat.namestdp[k]
            else:
                namestdptemp = 'stdp%04d' % k
            print('%04d %s %g' % (k, namestdptemp, gdat.stdp[k]))
    narr_task('Worker #%d entering sampling loop.' % indxprocwork, gdat=gdat, phase='before', major=True)

    gdatmodi.this.stdp = np.copy(gdat.stdp)
    gdatmodi.cntraccpzero = 0
    gdatmodi.cntraccpzerototl = 0

    gdatmodi.optidone = False 
    gdatmodi.boolconv = False
    gdatmodi.numbconvpass = 0
    gdatmodi.maxmconvrhat = np.inf
    gdatmodi.numbsampconveffc = 0.
    gdatmodi.numbsampactl = 0
    gdatmodi.boolstopconv = False
    gdatmodi.numbpropstdp = np.zeros(gdat.numbstdp, dtype=int)
    burn_count = 0
    burn_mean = None
    if gdat.boolmakeplot and gdat.numbburn >= 2 and gmod.numbparagenrbase > 0:
        burn_mean = np.zeros(gmod.numbparagenrbase)
        burn_sum_products = np.zeros((gmod.numbparagenrbase, gmod.numbparagenrbase))
    
    while gdatmodi.cntrswep < gdat.numbswep:
        if gdat.numbswep > 0 and gdatmodi.cntrswep % max(1, gdat.numbswep // 10) == 0:
            perc = int(100. * gdatmodi.cntrswep / float(gdat.numbswep))
            narr_task('Worker #%d progress: %d%% (%d/%d sweeps).' % (indxprocwork, perc, gdatmodi.cntrswep, gdat.numbswep), gdat=gdat, phase='during', major=True)
        
        initchro(gdat, gdatmodi, 'totl')
        
        # Boolean flag to indicate burn-in phase
        gdatmodi.boolburn = gdatmodi.cntrswep < gdat.numbburn
        
        # Fixed operator-precedence bug: parenthesize so the Hessian re-optimization runs every (numbstdp * 4) sweeps, as intended.
        if gdat.typeopti == 'hess' and gdatmodi.cntrswep % (gdat.numbstdp * 4) == 0 and gdatmodi.cntrswep < gdat.numbburn:
            if gdat.typeverb > 0:
                print('Optimizing proposal scale...')
            opti_hess(gdat, gdatmodi)
            
            if (gdatmodi.stdpmatr[gdat.indxstdp, gdat.indxstdp] < 0.5).all():
                gdatmodi.optidone = True
           
        if gdat.typeopti == 'hess' and gdatmodi.cntrswep == gdat.numbburn:
            path = gdat.pathoutpcnfg + 'opti.h5'
            covariance = np.diag(np.square(gdatmodi.stdp))
            if gdat.typeverb > 0:
                print('Writing the estimated covariance matrix to %s...' % path)
            thisfile = open_h5_narr(path, 'w')
            thisfile.create_dataset('stdp', data=gdatmodi.stdp)
            thisfile.create_dataset('proposal_covariance', data=covariance)
            thisfile.close()
            
            if gdat.boolmakeplot:
                from .plotting import plot_proposal_covariance

                pathopti = os.path.join(gdat.pathplotcnfg, gdat.strgpdfn, 'opti') + os.sep
                make_directory(pathopti)
                covariance_path = pathopti + 'proposal_covariance%d' % gdatmodi.indxprocwork
                plot_proposal_covariance(gdatmodi.stdp, covariance_path,
                                         typefileplot=gdat.typefileplot)
                
                xdat = gdat.indxstdp
                ydat = gdatmodi.stdp
                
                path = pathopti + 'stdv%d.%s' % (gdatmodi.indxprocwork, gdat.typefileplot)
                tdpy.plot_gene(path, xdat, ydat, scalydat='logt', \
                                lablxdat='$i_{stdp}$', lablydat=r'$\sigma$', plottype='hist', limtydat=[np.amin(ydat) / 2., 2. * np.amax(ydat)])
                
                # plot uncertainties of element parameters as a function of amplitude parameter
                if gmod.numbpopl > 0:
                    for l in gmod.indxpopl:
                        for nameparagenrelem in gmod.namepara.genrelem[l]:
                            path = pathopti + 'stdv' + nameparagenrelem + 'pop%d.%s' % (l, gdat.typefileplot)
                            xdat = [gdatmodi.dictmodi[l][gmod.nameparagenrelemampl[l] + 'indv'], meanplot]
                            
                            if nameparagenrelem == gmod.nameparagenrelemampl[l]:
                                ydat = [gdatmodi.dictmodi[l]['stdv' + nameparagenrelem + 'indv'], \
                                                                gdatmodi.stdp[getattr(gdat, 'indxstdp' + nameparagenrelem)] / (meanplot / minm)**2.]
                            else:
                                ydat = [gdatmodi.dictmodi[l]['stdv' + nameparagenrelem + 'indv'], \
                                                                gdatmodi.stdp[getattr(gdat, 'indxstdp' + nameparagenrelem)] / (meanplot / minm)**0.5]
                            lablxdat = getattr(gmod.lablpara, gmod.nameparagenrelemampl[l] + 'totl')
                            scalxdat = getattr(gdat, 'scal' + gmod.nameparagenrelemampl[l] + 'plot')
                            limtxdat = np.array(getattr(gdat, 'limt' + gmod.nameparagenrelemampl[l]))
                            tdpy.plot_gene(path, xdat, ydat, scalxdat=scalxdat, scalydat='logt', lablxdat=lablxdat, limtxdat=limtxdat, \
                                                             lablydat=r'$\sigma_{%s}$' % getattr(gmod.lablpara, nameparagenrelem), plottype=['scat', 'lghtline'])
                            #tdpy.plot_gene(path, xdat, ydat, scalxdat=scalxdat, scalydat='logt', lablxdat=lablxdat, limtxdat=limtxdat, \
                            #                                 lablydat=r'$\sigma_{%s}$%s' % (getattr(gmod.lablpara, nameparagenrelem), \
                            #                                 getattr(gmod.lablpara, nameparagenrelem + 'unit')), plottype=['scat', 'lghtline'])
                            
                            tdpy.plot_gene(path, xdat, ydat, scalxdat=scalxdat, scalydat='logt', lablxdat=lablxdat, limtxdat=limtxdat, \
                                                             lablydat=r'$\sigma_{%s}$' % getattr(gmod.lablpara, nameparagenrelem), plottype=['scat', 'lghtline'])


        if gdat.typeverb > 1:
            print('-' * 10)
            print('Sweep %d' % gdatmodi.cntrswep)

        # decide whether to make a frame
        boolmakeplotfram = getattr(gdat, 'boolmakeplotfram', False)
        if getattr(gdat, 'numbframanim', None):
            thismakefram = gdat.boolanim[gdatmodi.cntrswep] and gdatmodi.indxprocwork == 0 \
                                and boolmakeplotfram and gdat.boolmakeplot
        else:
            thismakefram = (gdatmodi.cntrswep % gdat.numbswepplot == 0) and \
                                                gdatmodi.indxprocwork == int(float(gdatmodi.cntrswep) / gdat.numbswep * gdat.numbproc) \
                            and boolmakeplotfram and gdat.boolmakeplot
        boolrecoanim = gdatmodi.indxprocwork == 0 and gdat.boolanim[gdatmodi.cntrswep]
        
        # decide whether to make a log
        boollogg = False
        if gdat.typeverb > 0:
            gdatmodi.this.percswep = 5 * int(20. * gdatmodi.cntrswep / gdat.numbswep) 
            if gdatmodi.this.percswep > gdatmodi.percswepsave or thismakefram:
                gdatmodi.percswepsave = gdatmodi.this.percswep
                minmswepintv = max(0, gdatmodi.cntrswep - 1000)
                maxmswepintv = gdatmodi.cntrswep + 1
                if maxmswepintv > minmswepintv:
                    boollogg = True
        
        # propose the next sample
        if gdat.typeverb > 1:        
            print('-----')
            print('thislliktotl')
            print(gdatmodi.this.lliktotl)
            print('thislpostotl')
            print(gdatmodi.this.lpostotl)
            print('Proposing...')
        
        gdatmodi.this.facttmpr = _retr_burn_inverse_temperature(
            gdatmodi.cntrswep,
            gdat.numbburn,
            tempered_fraction=gdat.factburntmpr,
            enabled=gdat.boolburntmpr,
        )
        
        # Performance note: re-allocates one small array per population every sweep; could be cached across sweeps if profiling shows it matters.
        for l in gmod.indxpopl:
            if l < len(gmod.numbparagenrelemsing):
                numbparagenrelemsing = gmod.numbparagenrelemsing[l]
            else:
                numbparagenrelemsing = 0
            setattr(gdatmodi.this, 'auxiparapop%d' % l, np.empty(numbparagenrelemsing))

        if gdat.typeverb > 1:
            show_paragenrscalfull(gdat, gdatmodi)
        
        # make a proposal
        initchro(gdat, gdatmodi, 'prop')
        gdatmodi.this.indxstdpprop = np.array([], dtype=int)
        prop_stat(gdat, gdatmodi, 'fitt')
        stopchro(gdat, gdatmodi, 'prop')

        if gdat.booldiag:
        
            for k in gmod.indxpara.genrbase:
                if gmod.scalpara.genrbase[k] == 'logt' and gdatmodi.this.paragenrscalfull[k] < 0.:
                    raise Exception('')

            if not np.isfinite(gdatmodi.next.paragenrscalfull).all():
                raise Exception('')
        
        if gdat.typeverb > 1:
            show_paragenrscalfull(gdat, gdatmodi, strgstat='next')
    
        if (thismakefram or gdat.boolsave[gdatmodi.cntrswep] or boollogg):
            # preprocess the current sample to calculate variables that are not updated
            proc_samp(gdat, gdatmodi, 'this', 'fitt')
        
        # diagnostics
        if gdat.booldiag:
            
            initchro(gdat, gdatmodi, 'diag')
            
            indxsampbadd = np.where((gdatmodi.this.paragenrunitfull[gmod.numbpopl:] > 1.) | (gdatmodi.this.paragenrunitfull[gmod.numbpopl:] < 0.))[0] + 1
            if indxsampbadd.size > 0:
                raise Exception('Unit sample vector went outside [0,1].')
            
            if not np.isfinite(gdatmodi.this.lliktotl):
                raise Exception('Log-likelihood is infinite!')
    
            #indxsampclos = np.where((gdatmodi.this.paragenrscalfull < 0.01) & (gdatmodi.this.paragenrscalfull % 1. != 0.))[0]
            #indxsampclos = list(indxsampclos)
            #for indxparagenrfulltemp in indxsampclos:
            #    for l in gmod.indxpopl:
            #        if not indxparagenrfulltemp in gdatmodi.this.indxparagenrelemfull[l]['full']:
            #            indxsampclos.remove(indxparagenrfulltemp)
            #indxsampclos = np.array(indxsampclos)
            #if indxsampclos.size > 0:
            #    print 'Warning! State is too close to 0!'
            #    print gmod.namepara[indxsampclos]

            #indxsampclos = np.where((gdatmodi.this.paragenrscalfull > 0.99) & (gdatmodi.this.paragenrscalfull % 1. != 0.))[0]
            #indxsampclos = list(indxsampclos)
            #for indxparagenrfulltemp in indxsampclos:
            #    for l in gmod.indxpopl:
            #        if not indxparagenrfulltemp in gdatmodi.this.indxparagenrelemfull[l]['full']:
            #            indxsampclos.remove(indxparagenrfulltemp)
            #indxsampclos = np.array(indxsampclos)
            #if indxsampclos.size > 0:
            #    print 'Warning! State is too close to 1!'
            #    print gmod.namepara[indxsampclos]

            if gdatmodi.cntrswep == 0:
                gdatmodi.this.lliktotlprev = gdatmodi.this.lliktotl
            
            lliktotldiff = gdatmodi.this.lliktotl - gdatmodi.this.lliktotlprev

            if gdatmodi.this.lliktotl - gdatmodi.this.lliktotlprev < -10.:
                if gdat.typeverb > 0:
                    print('Warning: large loglikelihood drop encountered; continuing compatibility run.')
            gdatmodi.this.lliktotlprev = gdatmodi.this.lliktotl
       
            for strgstat in ['this', 'next']:
                for strgvarb in ['paragenrscalfull', 'paragenrunitfull']:
                    varb = getattr(getattr(gdatmodi, strgstat), strgvarb)
                    if not np.isfinite(varb).all():
                        raise Exception('Sample vector is not finite.')
            
            if gmod.numbpopl > 0:
                if gmod.boolelemsbrtdfncanyy:
                    thissbrtdfnc = getattr(gdatmodi.this, 'sbrtdfnc')
                    frac = np.amin(thissbrtdfnc) / np.mean(thissbrtdfnc)
                    cntppntschec = retr_cntp(gdat, thissbrtdfnc)
                    if np.amin(cntppntschec) < -0.1 and frac < -1e-3:
                        raise Exception('thissbrtdfnc went negative by %.3g percent.' % (100. * frac))
                    
            # check the population index
            invalid_model = ~np.isfinite(gdatmodi.this.cntpmodl) | (gdatmodi.this.cntpmodl <= 0.)
            if invalid_model.any():
                raise FloatingPointError(
                    'Current flux model has non-positive or non-finite entries; refusing to alter the inference state.'
                )

            if gmod.numbpopl > 0:
                for l in gmod.indxpopl:
                    if l >= len(gmod.indxpara.numbelem) or l >= len(gdatmodi.this.indxelemfull):
                        continue
                    numbelemindx = int(gmod.indxpara.numbelem[l])
                    numbelemlist = len(gdatmodi.this.indxelemfull[l])
                    if numbelemindx < 0 or numbelemindx >= gdatmodi.this.paragenrscalfull.size:
                        continue
                    if gdatmodi.this.paragenrscalfull[numbelemindx] != numbelemlist:
                        if gdat.typeverb > 0:
                            print('Warning: reconciling inconsistent element count for population %d (%s -> %s).' % \
                                  (l, str(gdatmodi.this.paragenrscalfull[numbelemindx]), str(numbelemlist)))
                        gdatmodi.this.paragenrscalfull[numbelemindx] = numbelemlist
                    
                    for k, nameparagenrelem in enumerate(gmod.namepara.genrelem[l]):
                        if gmod.scalpara.genrelem[l][k] == 'gaus' or gmod.scalpara.genrelem[l][k] == 'igam' \
                                                                                            or gmod.scalpara.genrelem[l][k] == 'expo':
                            continue
                        comp = gdatmodi.this.paragenrscalfull[gdatmodi.this.indxparagenrelemfull[l][nameparagenrelem]]
                        minm = getattr(gdat.fitt.minmpara, nameparagenrelem)
                        maxm = getattr(gdat.fitt.maxmpara, nameparagenrelem)
                        indxtemp = np.where((comp < minm) | (comp > maxm))[0]
                        if indxtemp.size > 0:
                            raise Exception('A component of an element went outside the prior range.')
        
            stopchro(gdat, gdatmodi, 'diag')
    
        # determine the acceptance probability
        if gdatmodi.this.boolpropfilt:
            
            initchro(gdat, gdatmodi, 'proc')
            proc_samp(gdat, gdatmodi, 'next', 'fitt')
            stopchro(gdat, gdatmodi, 'proc')

            gdatmodi.this.deltllikprop[0] = gdatmodi.next.lliktotl - gdatmodi.this.lliktotl
            calc_probprop(gdat, gdatmodi)
            
            if gdat.booldiag:
                if not gdatmodi.this.indxproptype > 2 and gdatmodi.this.ljcb != 0.:
                    raise Exception('log Jacobian can only be be nonzero when a split or merge is proposed.')
                if gdatmodi.this.indxproptype in (0, 5) and gdatmodi.this.ltrp != 0.:
                    raise Exception('log ratio proposal probability can only be be nonzero when a birth, death, split, or merge is proposed.')
           
            # evaluate the acceptance probability
            gdatmodi.this.deltlpostotl = gdatmodi.next.lpostotl - gdatmodi.this.lpostotl
            deltlpostotltemp = _retr_tempered_log_target_difference(
                gdatmodi.this,
                gdatmodi.next,
                gdatmodi.this.facttmpr,
                target=gdat.strgpdfn,
            )
            gdatmodi.this.accplprb = deltlpostotltemp - gdatmodi.this.lpau + gdatmodi.this.ltrp + gdatmodi.this.ljcb
            gdatmodi.this.accpprob[0] = np.exp(np.minimum(gdatmodi.this.accplprb, 0.))
            if not np.isfinite(gdatmodi.this.accpprob[0]):
                gdatmodi.this.accpprob[0] = 0.

            if gdat.typeverb > 1:
                print('gdatmodi.this.lpritotl')
                print(gdatmodi.this.lpritotl)
                print('gdatmodi.next.lpritotl')
                print(gdatmodi.next.lpritotl)
                print('gdatmodi.this.lliktotl')
                print(gdatmodi.this.lliktotl)
                print('gdatmodi.next.lliktotl')
                print(gdatmodi.next.lliktotl)
                print('gdatmodi.this.lpostotl')
                print(gdatmodi.this.lpostotl)
                print('gdatmodi.next.lpostotl')
                print(gdatmodi.next.lpostotl)
                
                print('gdatmodi.this.deltlpostotl')
                print(gdatmodi.this.deltlpostotl)
                print('gdatmodi.this.lpau')
                print(gdatmodi.this.lpau)
                print('gdatmodi.this.ltrp')
                print(gdatmodi.this.ltrp)
                print('gdatmodi.this.ljcb')
                print(gdatmodi.this.ljcb)
            
                print('gdatmodi.this.accplprb')
                print(gdatmodi.this.accplprb)
        else:
            gdatmodi.this.deltllikprop[0] = np.nan
            gdatmodi.this.accplprb = -np.inf
            gdatmodi.this.accpprob[0] = 0.
    
        # accept or reject the proposal
        booltemp = _accept_proposal(gdatmodi.this.accpprob[0])

        if gdat.boolmakeanimprop and gdatmodi.indxprocwork == 0:
            pathproposal = os.path.join(
                gdat.pathplotcnfg,
                gdat.strgpdfn,
                'fram',
                'proposal_candidates_swep%09d.png' % gdatmodi.cntrswep,
            )
            _write_proposal_candidate_frame(gdat, gdatmodi, booltemp, pathproposal)

        if gdat.booladaptstdp and gdatmodi.boolburn and gdatmodi.this.indxproptype == 0:
            for indxstdp in gdatmodi.this.indxstdpprop:
                if gdat.typeexpr == 'fire' and indxstdp < gmod.numbparagenrbase - gmod.numbpopl:
                    continue
                gdatmodi.numbpropstdp[indxstdp] += 1
                target = 0.234 if gdatmodi.this.indxstdpprop.size > 1 else 0.44
                gdatmodi.stdp[indxstdp] = _retr_adapted_proposal_scale(
                    gdatmodi.stdp[indxstdp], booltemp, gdatmodi.numbpropstdp[indxstdp], target=target)

        if gdat.booldiag:
            if gdatmodi.this.indxproptype == 0:
                if gdat.boolsqzeprop and not booltemp:
                    raise Exception('')

        if booltemp:
            if gdat.typeverb > 1:
                print('Accepted.')
            
            # update the current state
            updt_stat(gdat, gdatmodi)

            # check if the accepted sample has maximal likelihood
            if gdatmodi.this.lliktotl > gdatmodi.maxmllikswep:
                gdatmodi.maxmllikswep = gdatmodi.this.lliktotl
                gdatmodi.indxswepmaxmllik = gdatmodi.cntrswep
                gdatmodi.sampmaxmllik = np.copy(gdatmodi.this.paragenrscalfull)
            
            # register the sample as accepted
            gdatmodi.this.boolpropaccp = True

        # reject the sample
        else:

            if gdat.typeverb > 1:
                print('Rejected.')

            gdatmodi.this.boolpropaccp = False

        # refresh derived quantities from the finalized state before
        # recording outputs for this sweep.
        if (thismakefram or gdat.boolsave[gdatmodi.cntrswep] or boollogg or boolrecoanim):
            initchro(gdat, gdatmodi, 'proc')
            proc_samp(gdat, gdatmodi, 'this', 'fitt')
            stopchro(gdat, gdatmodi, 'proc')

        if boolrecoanim:
            listanimstate.append(retr_animstate(gdat, gdatmodi))

        # save the sample
        if gdat.boolsave[gdatmodi.cntrswep]:

            initchro(gdat, gdatmodi, 'save')

            if gdat.boolsavestat:

                if gdat.namesavestat is not None:
                    strgcnfg = gdat.namesavestat
                else:
                    strgcnfg = gdat.strgcnfg
                path = gdat.pathoutp + 'stat_' + strgcnfg + '.h5'

                booltemp = False
                if os.path.isfile(path) and gdatmodi.indxprocwork == 0:
                    thisfilechec = open_h5_narr(path, 'r')
                    if thisfilechec['lliktotl'][...] > gdatmodi.this.lliktotl:
                        if gdat.typeverb > 0:
                            print('Not saving the state to %s because loglikelihood is lower...' % path)
                            print('Likelihood in the file:')
                            print(thisfilechec['lliktotl'][...])
                    else:
                        booltemp = True
                    thisfilechec.close()
                else:
                    booltemp = True
                if gdat.forcsavestat:
                    booltemp = True
                if booltemp:
                    if gdatmodi.indxprocwork > 0:
                        continue
                    if gdat.typeverb > 0:
                        print('Saving the state to %s...' % path)

                    thisfile = open_h5_narr(path, 'w')
                    thisfile.create_dataset('lliktotl', data=gdatmodi.this.lliktotl)
                    for k, nameparagenrbase in enumerate(gmod.namepara.genrbase):
                        valu = gdatmodi.this.paragenrscalfull[gmod.indxpara.genrbase[k]]
                        thisfile.create_dataset(nameparagenrbase, data=valu)
                    if gmod.numbpopl > 0:
                        for l in gmod.indxpopl:
                            for nameparagenrelem in gmod.namepara.genrelem[l]:
                                comp = gdatmodi.this.paragenrscalfull[gdatmodi.this.indxparagenrelemfull[l][nameparagenrelem]]
                                for k in np.arange(comp.size):
                                    name = nameparagenrelem + 'pop%d%04d' % (l, k)
                                    thisfile.create_dataset(name, data=comp[k])
                    thisfile.close()

            indxsampsave = gdat.indxsampsave[gdatmodi.cntrswep]

            # fill the sample lists
            for strgvarb in gdat.liststrgvarbarrysamp:
                valu = getattr(gdatmodi.this, strgvarb)
                workdict['list' + gdat.strgpdfn + strgvarb][indxsampsave, ...] = valu
            for strgvarb in gdat.liststrgvarblistsamp:
                workdict['list' + gdat.strgpdfn + strgvarb].append(deepcopy(getattr(gdatmodi.this, strgvarb)))
            stopchro(gdat, gdatmodi, 'save')

            gdatmodi.numbsampactl = indxsampsave + 1
            if gdat.boolcheckconv and gdatmodi.numbsampactl >= gdat.numbsampconvmin and \
                    (gdatmodi.numbsampactl - gdat.numbsampconvmin) % gdat.numbsampconvcheck == 0:
                listlpost = workdict['list' + gdat.strgpdfn + 'lpostotl'][:gdatmodi.numbsampactl]
                listnumbelem = workdict['list' + gdat.strgpdfn + 'numbelem'][:gdatmodi.numbsampactl]
                listindxelemfull = workdict['list' + gdat.strgpdfn + 'indxelemfull']
                indxparapersist = _retr_persistent_element_parameter_indices(gmod, listindxelemfull)
                if gmod.numbpopl == 0:
                    listpara = workdict['list' + gdat.strgpdfn + 'paragenrscalfull'][:gdatmodi.numbsampactl]
                    listparameter = listpara[:, gmod.indxpara.genrbase]
                elif indxparapersist.size > 0:
                    listpara = workdict['list' + gdat.strgpdfn + 'paragenrscalfull'][:gdatmodi.numbsampactl]
                    listparameter = listpara[:, indxparapersist]
                else:
                    listcntpmodl = workdict['list' + gdat.strgpdfn + 'cntpmodl'][:gdatmodi.numbsampactl]
                    listparameter = listcntpmodl.reshape(gdatmodi.numbsampactl, -1)
                listconv = np.column_stack((listlpost.reshape(gdatmodi.numbsampactl, -1),
                                            listnumbelem.reshape(gdatmodi.numbsampactl, -1), listparameter))
                if convshare is None:
                    boolconv, maxmrhat, minmess = _retr_chain_convergence(
                        listconv, maxmrhat=gdat.maxmconvrhat, minmess=gdat.numbsampconveffc)
                    boolcheck = True
                else:
                    # publish this worker's chain and check convergence across all workers once every worker has reported in
                    boolcheck = False
                    boolconv, maxmrhat, minmess = False, np.inf, 0.
                    try:
                        convshare['chains'][indxprocwork] = listconv
                        listchains = [convshare['chains'][k] for k in range(gdat.numbproc) if k in convshare['chains']]
                        if len(listchains) == gdat.numbproc:
                            boolconv, maxmrhat, minmess = _retr_multichain_convergence(
                                listchains, maxmrhat=gdat.maxmconvrhat, minmess=gdat.numbsampconveffc)
                            boolcheck = True
                    except Exception as excp:
                        if gdat.typeverb > 0:
                            print('Warning: cross-worker convergence check failed, continuing to sample. Details: %s' % str(excp))
                if boolcheck:
                    gdatmodi.maxmconvrhat = maxmrhat
                    gdatmodi.numbsampconveffc = minmess
                    gdatmodi.numbconvpass = gdatmodi.numbconvpass + 1 if boolconv else 0
                    if gdat.typeverb > 0:
                        print('Convergence check at %d samples: R-hat %.4f, minimum ESS %.1f, pass %d/%d.' %
                              (gdatmodi.numbsampactl, maxmrhat, minmess, gdatmodi.numbconvpass, gdat.numbconvpass))
                    if gdatmodi.numbconvpass >= gdat.numbconvpass:
                        gdatmodi.boolconv = True
                        gdatmodi.boolstopconv = True
                        if convshare is not None:
                            try:
                                convshare['boolstop'].value = 1
                            except Exception:
                                pass

        # plot the current sample
        if thismakefram:

            initchro(gdat, gdatmodi, 'plot')

            writfile(gdatmodi, gdatmodi.pathgdatmodi)

            if gdat.typeverb > 0:
                print('Process %d is in queue for making a frame.' % gdatmodi.indxprocwork)

            if gdat.numbproc > 1:
                gdatmodi.lock.acquire()

            if gdat.typeverb > 0:
                print('Process %d started making a frame.' % gdatmodi.indxprocwork)

            # plotting must not consume the sampler's random draws, or chains would depend on cached figures
            staterand = np.random.get_state()
            try:
                plot_samp(gdat, gdatmodi, 'this', 'fitt', 'fram')
            except Exception as excp:
                print('Warning: skipping frame plotting for this sample due to plotting error: %s' % str(excp))
            np.random.set_state(staterand)

            if gdat.typeverb > 0:
                print('Process %d finished making a frame.' % gdatmodi.indxprocwork)

            if gdat.numbproc > 1:
                gdatmodi.lock.release()

            stopchro(gdat, gdatmodi, 'plot')
            
        # save the execution time for the sweep before it is persisted below
        stopchro(gdat, gdatmodi, 'totl')

        if burn_mean is not None and gdatmodi.boolburn:
            burn_values = gdatmodi.this.paragenrunitfull[gmod.indxpara.genrbase]
            burn_count, burn_mean, burn_sum_products = _update_burn_covariance(
                burn_count, burn_mean, burn_sum_products, burn_values,
            )
            if burn_count == gdat.numbburn:
                covariance = (burn_sum_products + burn_sum_products.T) / (2. * (burn_count - 1))
                pathopti = os.path.join(gdat.pathplotcnfg, gdat.strgpdfn, 'opti')
                make_directory(pathopti)
                output_path = os.path.join(pathopti, 'burn_in_sample_covariance%d' % indxprocwork)
                staterand = np.random.get_state()
                try:
                    _plot_burn_in_covariance(covariance, gmod.namepara.genrbase, output_path, gdat.typefileplot)
                finally:
                    np.random.set_state(staterand)
        
        ## variables to be saved for each sweep
        gdatmodi.this.logprob = np.array([gdatmodi.this.lliktotl, gdatmodi.this.lpritotl,
                                        gdatmodi.this.lliktotl + gdatmodi.this.lpritotl], dtype=float).reshape(3)
        for strg in gdat.liststrgvarbarryswep:
            workdict['list' + gdat.strgpdfn + strg][gdatmodi.cntrswep, ...] = getattr(gdatmodi.this, strg)
        
        workdict['list' + gdat.strgpdfn + 'accpprob'][gdatmodi.cntrswep, 0] = gdatmodi.this.accpprob[0]
        
        # log the progress
        if boollogg:
            
            print('--------------')
            print('Sweep number %d' % gdatmodi.cntrswep)
            print('%3d%% completed.' % gdatmodi.this.percswep)
            print('%30s %50s %10s' % ('Prop', 'Accp rate', 'Scale'))
            
            indxswepintv = np.arange(minmswepintv, maxmswepintv)
            for k in gdat.indxproptype:
                indxswepprop = indxswepintv[np.where(workdict['list' + gdat.strgpdfn + 'indxproptype'][indxswepintv, 0] == k)]
                boolproptype = workdict['list' + gdat.strgpdfn + 'indxproptype'][indxswepintv, 0] == k
                boolaccp = workdict['list' + gdat.strgpdfn + 'boolpropaccp'][indxswepintv, 0] == 1
                numbaccp = np.where(boolaccp & boolproptype)[0].size
                numbtotl = np.where(boolproptype)[0].size
                if numbtotl > 0:
                    percaccp = 100. * numbaccp / float(numbtotl)
                else:
                    percaccp = 0.
                if k in gdat.indxstdp:
                    strgstdp = '%.3g' % gdat.stdp[k]
                else:
                    strgstdp = ''
                print('%30s %50s' % (gdat.lablproptype[k], 'acceptance rate: %3d%% (%5d out of %5d)' % (percaccp, numbaccp, numbtotl)))
                
            if gdat.boolburntmpr and gdatmodi.cntrswep < gdat.numbburntmpr:
                print('Tempered burn-in')
                print('gdatmodi.this.facttmpr')
                print(gdatmodi.this.facttmpr)
            
            numbpara = gmod.numbparagenrbase
            if gmod.numbpopl > 0:
                for l in gmod.indxpopl:
                    numbpara += gdatmodi.this.indxparagenrelemfull[l]['full'].size
            if gmod.numbpopl > 0:
                print('Number of elements:')
                for l in gmod.indxpopl:
                    print(gdatmodi.this.paragenrscalfull[gmod.indxpara.numbelem[l]].astype(int))
            print('Current number of parameters:')
            print(numbpara)
            # the degrees of freedom are only computed by the built-in likelihood path
            if hasattr(gdatmodi.this, 'numbdoff'):
                print('Degrees of freedom: %d' % gdatmodi.this.numbdoff)
            for attr, valu in gdatmodi.__dict__.items():
                if isinstance(valu, np.ndarray):
                    if 8 * valu.size * gdat.numbsamptotl > 1e9:
                        print('Warning! %s has total length %d and size %s' % (attr, valu.size * gdat.numbsamptotl, \
                                                                                        tdpy.retr_strgmemo(8 * valu.size * gdat.numbsamptotl)))
            if gmod.numbpopl > 0:
                if gmod.typemodltran == 'pois':
                    print('Mean number of elements:')
                    print(gdatmodi.this.paragenrscalfull[gmod.indxpara.meanelem])
                for l in gmod.indxpopl:
                    if gmod.nameparagenrelemampl[l] == 'flux' and gmod.typeprioflux[l] == 'powr' or gmod.nameparagenrelemampl[l] != 'flux':
                        indxparagenrbase = getattr(gmod.indxpara, 'slopprio' + gmod.nameparagenrelemampl[l] + 'pop%d' % l, None)
                        if indxparagenrbase is not None:
                            print('Log-slope of the amplitude parameter distribution, population %d:' % l)
                            print(gdatmodi.this.paragenrscalfull[indxparagenrbase])
                    else:
                        print('Flux distribution break:')
                        print(gdatmodi.this.paragenrscalfull[getattr(gmod.indxpara, 'brek' + gmod.nameparagenrelemampl[l] + 'pop%d' % l)])
                        print('Flux distribution lower slope:')
                        print(gdatmodi.this.paragenrscalfull[getattr(gmod.indxpara, 'sloplowr' + gmod.nameparagenrelemampl[l] + 'pop%d' % l)])
                        print('Flux distribution upper slope:')
                        print(gdatmodi.this.paragenrscalfull[getattr(gmod.indxpara, 'slopuppr' + gmod.nameparagenrelemampl[l] + 'pop%d' % l)])
            print('Backgrounds')
            print(gdatmodi.this.paragenrscalfull[gmod.indxpara.bacp])
            if gmod.numbpopl > 0:
                print('Log-prior penalization term: ')
                print(gdatmodi.this.lpripena)
                print('Completeness')
                for q in gdat.indxrefr:
                    if gdat.refr.numbelem[q] == 0:
                        continue
                    l = gdat.refr.indxpoplfittassc[q]
                    print('Reference Population %d, Fitting Population %d' % (q, l))
                    #print('Total:')
                    #print(getattr(gdatmodi.this, 'cmpl' + namevarb))
                    significance = getattr(gdat.refr.namepara, 'elemsign', ())
                    if q < len(significance):
                        name = 'cmpl' + significance[q] + 'pop%d' % q
                        if hasattr(gdatmodi.this, name):
                            print('Binned in significance feature:')
                            print(getattr(gdatmodi.this, name))
                print('False discovery rate')
                for l in gmod.indxpopl:
                    if gdat.fitt.this.numbelem[l] == 0:
                        continue
                    q = gdat.fitt.indxpoplrefrassc[l]
                    print('Fitting population %d, Reference Population %d' % (l, q))
                    #print('Total:')
                    #print(getattr(gdatmodi.this, 'fdis' + namevarb))
                    significance = getattr(gdat.fitt.namepara, 'elemsign', ())
                    if l < len(significance):
                        name = 'fdis' + significance[l] + 'pop%d' % l
                        if hasattr(gdatmodi.this, name):
                            print('Binned in significance feature:')
                            print(getattr(gdatmodi.this, name))
    
            print('gdatmodi.this.lliktotl')
            print(gdatmodi.this.lliktotl)
            if hasattr(gdatmodi.this, 'chi2doff'):
                print('Chi2 per degree of freedom')
                print(gdatmodi.this.chi2doff)
        
        if boollogg:
            print('Chronometers: ')
            for k, name in enumerate(gdat.listnamechro):
                #for name, valu in gdat.indxchro.items():
                    #if valu == k:
                thischro = getattr(gdatmodi.this, 'chro' + name)
                print('%s: %.3g msec' % (name, thischro * 1e3))
                booltemp = False
                for l in gmod.indxpopl:
                    if gmod.typeelemspateval[l] == 'locl' and gmod.maxmpara.numbelem[l] > 0:
                        booltemp = True
                if name == 'llik' and gdat.numbpixl > 1 and gmod.numbpopl > 0 and booltemp:
                    print('%.3g per pixel' % (thischro * 1e3 / np.amin(gdat.numbpixlprox)))
            print 

        if gdat.typeverb > 1:
            print('')
            print('')
            print('')
            print('')
            print('')
            print('')
            print('')
            print('')
            print('')
            print('')
            print('')
            print('')
        
        # update the sweep counter
        gdatmodi.cntrswep += 1
        if gdatmodi.boolstopconv:
            break
        if convshare is not None and gdatmodi.cntrswep % 20 == 0:
            try:
                if convshare['boolstop'].value:
                    gdatmodi.boolconv = True
                    gdatmodi.boolstopconv = True
                    break
            except Exception:
                pass
        
    for strgvarb in gdat.liststrgvarbarry + gdat.liststrgvarblistsamp:
        valu = workdict['list' + gdat.strgpdfn + strgvarb]
        if strgvarb in gdat.liststrgvarbarryswep:
            valu = valu[:gdatmodi.cntrswep]
        elif strgvarb in gdat.liststrgvarbarrysamp:
            valu = valu[:gdatmodi.numbsampactl]
        setattr(gdatmodi, 'list' + gdat.strgpdfn + strgvarb, valu)
    gdatmodi.listanimstate = listanimstate

    gdatmodi.timereal = time.time() - timereal
    gdatmodi.timeproc = time.process_time() - timeproc
    
    delattr(gdatmodi, 'lock')
    
    gdatmodi.booldone = True
    narr_task('Worker #%d sampling complete. Writing state file.' % indxprocwork, gdat=gdat, phase='after', major=True)

    writfile(gdatmodi, gdatmodi.pathgdatmodi) 

