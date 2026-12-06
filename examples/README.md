# PCAT example figures

These notebooks show PCAT at work on point-source images, Gaussian mixtures, strong lenses, diffuse emission, and Voigt spectral lines. Open one and run its cells to compare the data, model, residuals, and posterior samples directly. The matching Python scripts are there for command-line runs and tests. The Fermi-LAT filter and manual batch-command notebooks are text-only, so they have no figure gallery.

Each maintained publication notebook runs PCAT, reloads the finalized object, and plots posterior results alongside model views. Synthetic analogs do not reproduce the papers' numerical results.

Sampler runs write a `pcat_proposal_activity.gif` with cumulative attempt and acceptance counts for each move type. Runs with model frames also write a `pcat_proposal_sequence.gif` that labels each frame with its proposal and acceptance status.

Set `makeanim=True` to save retained chain states after burn-in at the configured plotting cadence in `pcat_proposal_sequence.gif`. Set `boolmakeanimprop=True` to also record every worker-zero proposal, including rejected candidates, before the accept/reject decision. Candidate frames compare current and proposed models and residuals, and label the move and acceptance terms. PCAT assembles them into `pcat_proposal_candidates.gif` under `visuals/post/anim/`. Candidate frames must be recorded during sampling and cannot be reconstructed from the final posterior alone.

The `proposal_state_animation/` example runs 120 sweeps of a simulated Voigt-line catalog, mixing Gaussian, DE-MC, and Student-t within-model proposals with birth, death, split, merge, and jump moves. It displays both GIFs, reports counts to confirm that every move type ran, and compares split/merge acceptance probabilities for the same proposals with and without the Jacobian.

Run it from the repository root:

```bash
python examples/proposal_state_animation/proposal_state_animation.py --numbswep 120
```

## Publication coverage

| Publication | PCAT application | Example | Scope |
| --- | --- | --- | --- |
| Daylan et al. (2017), [10.3847/1538-4357/aa679e](https://doi.org/10.3847/1538-4357/aa679e) | Fermi-LAT point-source populations | `daylan+2017_fermi_point_sources/` | Scaled synthetic analog |
| Portillo et al. (2017), [10.3847/1538-3881/aa8565](https://doi.org/10.3847/1538-3881/aa8565) | Crowded SDSS M2 field | `portillo+2017_crowded_sdss_m2/` | Scaled synthetic analog |
| Daylan et al. (2018), [10.3847/1538-4357/aaaa1e](https://doi.org/10.3847/1538-4357/aaaa1e) | Strong-lens subhalo catalogs | `daylan+2018_strong_lens_subhalos/` | Scaled synthetic analog |
| Feder et al. (2020), [10.3847/1538-3881/ab74cf](https://doi.org/10.3847/1538-3881/ab74cf) | Multiband SDSS deblending | `feder+2020_multiband_sdss_deblending/` | Scaled synthetic analog |
| Butler et al. (2022), [10.3847/1538-4357/ac6c04](https://doi.org/10.3847/1538-4357/ac6c04) | SPIRE CIB, cirrus, and rSZ separation | `butler+2022_spire_sz_component_separation/` | Scaled synthetic analog |
| Feder et al. (2023), [10.3847/1538-3881/ace69b](https://doi.org/10.3847/1538-3881/ace69b) | SPIRE point-plus-diffuse inference | `feder+2023_point_diffuse_spire/` | Scaled synthetic analog |
| Hall et al. (2026), [10.3847/1538-4357/ae1e7a](https://doi.org/10.3847/1538-4357/ae1e7a) | Herschel DSFG multiplicity | `hall+2026_herschel_dsfg_multiplicity/` | Scaled synthetic analog |

The table labels these publication-linked examples as scaled synthetic analogs. Individual READMEs describe each example's inputs and sampling settings.

## Layout

- `gaussian_mixture_catalog/`: transdimensional inference of a compact Gaussian mixture
- `chandra_point_source_catalog/`: simulated Chandra-style point-source inference, including fixed- and floating-PSF fits of a single star and a source-centered stacking comparison with a fixed Gaussian PSF
- `daylan+2017_fermi_point_sources/`: a 300-source synthetic analog of the mock analysis in the 2017 paper
- `daylan+2018_strong_lens_subhalos/`: a simulated HST strong-lens catalog and one-subhalo comparison inspired by the 2018 paper
- `portillo+2017_crowded_sdss_m2/`: a scaled crowded-field SDSS catalog analysis inspired by Portillo et al. (2017)
- `feder+2020_multiband_sdss_deblending/`: five-band SDSS probabilistic deblending inspired by Feder et al. (2020)
- `butler+2022_spire_sz_component_separation/`: point-source and diffuse-template separation inspired by Butler et al. (2022)
- `feder+2023_point_diffuse_spire/`: three-band point-plus-diffuse inference inspired by Feder et al. (2023)
- `hall+2026_herschel_dsfg_multiplicity/`: crowded three-band source multiplicity inspired by Hall et al. (2026)
- `simulated_hst_strong_lens/`: catalog inference in a simulated Hubble Space Telescope lens image
- `roman_strong_lens_perturber_catalog/`: a seeded Roman strong-lens benchmark and its generated figures
- `mejiro_roman_strong_lens/`: PCAT inference of a Mejiro-simulated Roman F129 lens, a PSF-mismatch comparison, and an opt-in fit of one same-plane TNFW subhalo
- `mejiro_time_delay_cosmography/`: a synthetic Mejiro `LensedSupernova` delay model with a PCAT posterior for $H_0$ under a fixed lens potential
- `mismodeling_flare_catalog/`: correct and misspecified fits of the same flare light curves, with residual and posterior-predictive chi-squared shape comparisons beyond the per-bin chi-squared value
- `simulated_rubin_cluster_lens/`: a synthetic Rubin-like cluster-scale lens fitted with PCAT's Poisson image sampler
- `rubin_dp1_confirmed_strong_lenses/`: an RSP-only workflow that crossmatches confirmed SIMBAD lens systems to real Rubin DP1 imaging, retrieves all catalog-footprint matches, plots every lens-band cutout in a complete collage and per-system multiband figures, runs demonstration PCAT fits, and compares all fitted Einstein radii in one posterior summary figure
- `catalog_association_completeness_purity/`: source completeness and target-catalog purity/false-discovery rate across matching radii, using Pergamon where all its metrics are defined; empty-denominator fractions are undefined. The notebook and CLI use UTC-tagged figure names. Both comparisons reject existing paths before simulation and exclusively create each output. Density figures, arrays, and metadata are written separately, so a later collision or write failure can leave an incomplete set.
- `image_forward_model/`: deterministic Gaussian-PSF forward modeling of an explicitly simulated two-source image with `pcat.image.forward_model_image`
- `voigt_spectral_line_catalog/`: nominal and high-signal Voigt-profile line detection in simulated spectra
- `fire_quasar_spectrum/`: exploratory variable-component fit to a published Magellan/FIRE quasar spectrum, with a single short chain and no instrumental line-spread model
- `jwst_miri_ngc7027_line_catalog/`: transdimensional emission-line catalog of the planetary nebula NGC 7027 from a real JWST MIRI MRS spectrum
- `variable_number_stellar_flares/`: transdimensional catalog of a variable number of stellar flares in a simulated photometric time series
- `transit_timing_variations/`: fixed-dimensional posterior sampling of simulated transit times with PCAT's likelihood and Ephesos's forward model
- `proposal_profiling/`: per-sweep execution time, acceptance, and runtime share for all six proposal types, plus pipeline-phase timings on the simulated Voigt spectrum
- `neural_proposal_efficiency/`: point-source images with independent source-count probabilities and mixture-versus-diffusion source-flux comparisons
- `proposal_state_animation/`: retained states, every Voigt-line proposal, and a split/merge Jacobian acceptance comparison
- `burn_in_strategies/`: fixed, adaptive, likelihood-tempered, and Student-t within-model proposals on correlated and bimodal simulated targets
- `kl_divergence_gaussian/`: PCAT's posterior-to-prior forward KL estimate on a conjugate Gaussian target, checked against its analytic value
- `sampler_comparison_emcee_dynesty/`: PCAT, emcee, and dynesty on one simulated sinusoid posterior
- `population_grid/`: corner, histogram, and pair plots of two simulated sample populations
- `fermi_lat_pg1553_event_filter/`: a Fermi Large Area Telescope event-filter configuration for PG 1553+113

## Source-plane clumps

The [synthetic strong-lens notebook](simulated_hst_strong_lens/simulated_hst_strong_lens.ipynb)
also has an opt-in source-plane example. It lenses two Gaussian light clumps
through a fixed singular isothermal sphere, draws a Poisson image, and samples
the number, positions, and unlensed fluxes of source clumps with PCAT. The
lens, circular PSF, and clump width are fixed. Separate image and sampler seeds
allow repeated chains on the same simulated image. The notebook uses a
data-guided birth suggestion whose selection density is included in PCAT's
acceptance calculation. Four 30,000-step guided chains changed retained count
34, 50, 48, and 56 times. Their retained two-source fractions range from 0.820
to 0.992, and the unsplit count R-hat is 1.043. This count-only comparison does
not establish convergence of positions, fluxes, or the full catalog posterior.
The image is synthetic, not an HST observation.

## Point-source flux floors

The [Chandra-style notebook](chandra_point_source_catalog/chandra_point_source_catalog.ipynb) includes an opt-in synthetic 9-by-9 image with two sources of 20 and 70 counts. PCAT samples their number, positions, fluxes, and a constant background with fitted source-flux floors of 5 and 40 counts. The figure compares source-count and background distributions for the same image and reports how often the retained source count changed. Each run saves its simulated inputs, sampled catalogs, count traces, and settings under the example's `data/` directory. Set `sampler_seed` independently of `seed` to compare chains on the same simulated image. The default runs one chain per floor; compare independent chains and parameter traces to assess convergence.

The same notebook includes an opt-in broken-power-law population example. The synthetic source count is drawn from a Poisson distribution with an expected count of 100. PCAT samples the lower- and upper-flux slopes and expected source count from a complete catalog with known exact fluxes and a fixed break. This catalog-level example samples counts rather than pixel data. Compare independent chains and parameter traces to assess convergence.

[Feder (2016)](https://doi.org/10.5281/zenodo.571972) describes a related collaboration with Tansu Daylan using PCAT on Chandra Deep Field-South data, including a preliminary fit to a central 1-square-arcminute region of the 7 Ms survey. The notebook here uses synthetic data and does not reproduce that observed-data analysis.

The [7 Ms survey products](https://doi.org/10.5281/zenodo.8021940) from Luo et al. (2017) include separate 0.5&ndash;7 keV sky, background, and exposure images. The sky image is a 3,400-by-3,400 count map. The accompanying survey README notes that the 7 Ms and 4 Ms products use different astrometric reference frames, with offsets of ~0.2 arcsec. Comparing the maps therefore requires registration as well as consistent energy bands and instrument-response treatment. The synthetic notebook has not yet fitted these observations.

In the 7 Ms full-band products, the exposure map is in cm<sup>2</sup> s. Its WCS differs from the sky-image WCS by ~0.0029 arcsec at the four image corners and much less at the center, as evaluated with Astropy. These five positions do not establish registration over the full field.

The survey team also provides a [2 Ms 0.5&ndash;8 keV sky image](https://personal.science.psu.edu/wnb3/cdfs/luo2008-chandra-catalog/CDFS-2Ms-0p5to8-asca-im-bin1.fits.gz). Two identical downloads passed gzip validation. Astropy and CFITSIO `fitsverify` both report a valid data checksum but an invalid primary-header checksum. The header needs verification against a trusted source before using this file for analysis.

## Emission lines of NGC 7027 in a JWST MIRI spectrum

The input is the public level-3 JWST Mid-Infrared Instrument (MIRI) Medium Resolution Spectrometer (MRS) spectrum of the planetary nebula NGC 7027 from program 1523 (channel 1 short, file `jw01523-o001_t002_miri_ch1-short_x1d.fits`), which the script downloads from MAST. PCAT fits 5.30 to 5.535 &mu;m, 294 wavelength bins, with a variable number (0 to 25) of Voigt emission lines on top of a continuum template. The template is a running median of the spectrum with lines iteratively masked. PCAT's likelihood is Poisson, so each bin's flux density is converted to effective counts whose Poisson variance equals the pipeline uncertainty plus a 1% floor for calibration and fringe residuals.

The chain shown has 19 (+1/&minus;2) lines. Six lines appear in every sampled catalog: [Fe II] 5.340 &mu;m, H<sub>2</sub> 0&ndash;0 S(7) 5.511 &mu;m, and unidentified lines at 5.380, 5.449, 5.459, and 5.525 &mu;m. A line at 5.374 &mu;m appears in 45% of catalogs. H<sub>2</sub> S(7) carries 1.1 &times; 10<sup>&minus;15</sup> W m<sup>&minus;2</sup> and [Fe II] 7 &times; 10<sup>&minus;17</sup> W m<sup>&minus;2</sup>. The remaining lines are faint and sit where the fixed continuum template departs from the data, especially at the window edges, so they absorb continuum structure. The continuum amplitude is not sampled. The sampler does not fully mix between line configurations. Independent 200,000-sweep chains settle at 14 to 19 lines, differ by up to 150 in log-likelihood, and differ by 10 to 30% in bright-line fluxes. Within-chain flux uncertainties are therefore underestimated, and the H<sub>2</sub> residual reaches &minus;9&sigma; in this chain. A run takes 200,000 sweeps and 5 to 7 min on one core.

![NGC 7027 spectrum and PCAT model](jwst_miri_ngc7027_line_catalog/visuals/jwst_miri_ngc7027_spectrum_fit_20260930_112851.png)

![Posterior line catalog samples](jwst_miri_ngc7027_line_catalog/visuals/jwst_miri_ngc7027_line_catalog_samples_20260930_112851.png)

![Posterior of the number of lines](jwst_miri_ngc7027_line_catalog/visuals/jwst_miri_ngc7027_line_count_posterior_20260930_112851.png)

## Variable number of stellar flares

The example accepts `--output-root`, `--run-name`, and `--chains`. New runs use
timestamped names and preserve earlier posteriors. The default remains 12 chains.
Use `--skip-sampling --run-name NAME` to read an existing run without rewriting
the simulated input files.

The data are simulated: a quiescent star observed at a TESS-like 2 minute cadence for 1 day, with 3 to 6 injected fast-rise, exponential-decay (FRED) flares (`tdpy.retr_lcurmodl_flarsing`) at random peak times, amplitudes, and rise/decay time scales, and Poisson counts drawn around the expected count rate. PCAT reuses its one-dimensional element machinery for this time series. Time plays the role of the energy axis, and each flare is a native FRED component with a peak amplitude and independent rise and decay time scales on top of a fixed, flat quiescent baseline.

The inference model therefore represents the injected asymmetry directly. The catalog posterior jointly constrains the number of flares, their peak times and excess counts, and their separate rise and decay scales.

Install the optional example dependencies and run the 4,000-sweep-per-chain smoke check from the repository root with:

```bash
python -m pip install -e '.[examples]'
python examples/variable_number_stellar_flares/variable_number_stellar_flares.py --smoke
```

Omit `--smoke` for the default 100,000-sweep run. Sampling replaces the example's generated output state. Use `--skip-sampling` to rebuild figures from the existing posterior instead.

![Simulated light curve and PCAT model](variable_number_stellar_flares/visuals/variable_number_stellar_flares_light_curve_fit_20261001_181148.png)

![Posterior flare catalog samples](variable_number_stellar_flares/visuals/variable_number_stellar_flares_catalog_samples_20261001_181148.png)

![Posterior of the number of flares](variable_number_stellar_flares/visuals/variable_number_stellar_flares_count_posterior_20261001_181148.png)

## Variable-number exoplanet radial velocities

This controlled simulation contains 120 irregular observations spanning six
years, with seasonal gaps and two spectrographs that have different velocity
zero points. Three Keplerian planets are injected with periods 5.77, 42.1, and
410 days and semi-amplitudes 12, 4, and 2.5 m/s. The reported uncertainty is
1.5 m/s, with 2 m/s of additional white stellar jitter. PCAT samples catalogs
with zero to five planets. Instrument offsets are marginalized analytically,
and jitter is marginalized on a 24-point log grid. The periodogram-weighted
birth and jump proposals include their Hastings correction.

Run the 100,000-sweep demonstration or the 1,000-sweep pipeline check from the
repository root:

```bash
python examples/variable_number_exoplanets_radial_velocity/variable_number_exoplanets_radial_velocity.py --numbswep 100000
python examples/variable_number_exoplanets_radial_velocity/variable_number_exoplanets_radial_velocity.py --smoke
```

In the recorded 100,000-sweep run, the injected three-planet model receives 92%
posterior probability. The 1,000-sweep option checks that the pipeline runs.

![Posterior probability for the number of planets](variable_number_exoplanets_radial_velocity/visuals/variable_number_exoplanets_rv_count_posterior_20261001_182239.png)

![Phase-folded posterior radial velocities](variable_number_exoplanets_radial_velocity/visuals/variable_number_exoplanets_rv_phase_folded_20261001_182239.png)

![Planet signals across posterior catalogs](variable_number_exoplanets_radial_velocity/visuals/variable_number_exoplanets_rv_catalog_samples_20261001_182239.png)

## Proposal profiling

PCAT stores the wall-clock time and proposal type of every sweep, as well as a breakdown of that time into internal pipeline phases. The maintained [profiling script](proposal_profiling/proposal_profiling.py) enables within-model, birth, death, split, merge, and jump moves and reports total sampler wall time, per-sweep timing, acceptance, and runtime share. In one 20,000-sweep, one-process run on the simulated Voigt spectrum, the recorded sweep time summed to 25.4 s (1.27 ms per sweep). Median sweep times were 0.36 ms for within-model, 0.46 ms for birth, 0.40 ms for death, 0.47 ms for split, 0.61 ms for merge, and 0.55 ms for jump proposals. Their respective shares of recorded sweep time were 25.7%, 0.9%, 42.4%, 0.3%, 21.0%, and 9.6%. These timings are specific to this run and machine.

Run the profile from the repository root with:

```bash
python examples/proposal_profiling/proposal_profiling.py --numbswep 20000
```

New sampling runs receive timestamped names and preserve earlier posteriors.
Use `--run-name` to choose a name and `--output-root` to keep a comparison's
chains and figures together in another directory. Existing run directories are
protected against overwriting. Use `--skip-sampling --run-name NAME` to
regenerate figures and the timing table from a named chain. Without a run name,
`--skip-sampling` reads the original example chain, including its older directory layout.

Most of the mean sweep time goes to bookkeeping around proposals (process, propose, parse, and save the state), not model evaluation, spectrum calculation, and likelihood together (0.075 ms per sweep in this run). A separate tertiary bookkeeping step that runs after each sweep, outside the recorded sweep total, costs 2.59 ms on average, about twice the mean sweep time, and remains a clear target for future speedups.

![Time per sweep by proposal type](proposal_profiling/visuals/proposal_time_per_sweep_20261023_090909.png)

![Acceptance and cost by proposal type](proposal_profiling/visuals/proposal_acceptance_and_cost_20261108_233426.png)

![Time breakdown by internal pipeline phase](proposal_profiling/visuals/proposal_time_breakdown_by_phase_20261023_090955.png)

## Neural proposal efficiency

The current testbed is point-source detection in simulated images. Run
`python examples/neural_proposal_efficiency/point_source_detection.py` for
source-count recovery with two known candidate positions, or
`python examples/neural_proposal_efficiency/neural_posterior_diffusion.py`
for source-flux uncertainties with two specified sources. The first experiment
compares prior-based and network-based source selection against numerical
integration. With two chains of 20,000 iterations, the largest count-probability
distance in three images was 0.027 for the network and 0.019 for prior selection.
The separate 20-image flux experiment gave median distribution errors of 0.11
for the mixture and 0.33 for diffusion. Both experiments assume known source
positions; the first compares count probabilities and the second compares flux
distributions.

The [exposure-count comparison](neural_proposal_efficiency/exposure_count_comparison.ipynb)
uses four paired synthetic scenes to plot known-location precision, recall,
source-count R-hat, and wall time as independent exposures accumulate. The plots
summarize the selected short chains; longer runs and realistic survey scenes are
needed to assess convergence and survey performance.

### Historical RV results

The following records describe earlier RV runs and their statistical readers.
They are retained as history, not the current testbed. The default command-line
entry point now runs the point-source experiment. Earlier RV results cannot be
used as point-source measurements.

The benchmark trains a conditional neural density on simulated radial-velocity
systems, then compares prior, existing data-informed, and neural births on
disjoint held-out two-planet scenes, with two independent chains per method and
scene. Its fixed input uses 128 logarithmically spaced trial periods and stores
the log periodogram improvement, unit-scaled amplitude, and sine/cosine phase
at each period. Prior-redraw jumps are disabled to isolate birth/death proposal
densities. Paired runs use the same likelihood, priors, count model,
initialization seeds, and sweep budget. The output reports count-chain R-hat,
catalog-count-posterior total variation, count and log-likelihood effective
sample size (ESS), ESS per likelihood call and per second, training-amortized
ESS per second, birth/death acceptance, training time, and bootstrap
intervals across validation scenes. The pre-specified efficiency check combines
chain mixing, posterior agreement, and efficiency ratios. Acceptance rates are
reported as sampler diagnostics. The script marks a gain supported only when
the lower 95% paired
bootstrap bounds for both count and log-likelihood ESS per call exceed 1, all
count and log-likelihood R-hat values are at most 1.1, median count-posterior
total variation is at most 0.1, and the lower 95% paired bootstrap bound for
training-amortized count ESS per second exceeds 1 against each baseline.

The available 12,000-sweep pilots each used one held-out scene and two chains
per method. With a 5% uniform proposal component, neural count ESS per call
was 0.48 times the prior value, count R-hat was 1.37, and count-posterior
total variation from the prior was 0.43. With a 50% uniform component, these
values were 0.93, 1.23, and 0.13. The neural log-likelihood ESS-per-call ratio
was 0.77 and log-likelihood R-hat was 3.75. Both pilots failed the stated
efficiency criteria. Each used one held-out scene, so its bootstrap interval
describes resampling within that scene; estimating variation across scenes
requires more held-out systems.

Both pilots used the data-only callback. State-conditioned results are reported
in the separate runs below.

A separate 400-sweep state-conditioned smoke run used one held-out scene and
two chains. Its count-posterior total-variation distances were 0.32 from the
prior baseline and 0.75 from the data-informed baseline. This run checks
execution for one scene; the three-scene comparison below evaluates performance.

For the current point-source comparison, provide a fresh run ID:

```bash
python examples/neural_proposal_efficiency/point_source_detection.py \
	--run-id point_source_comparison_v1
```

The run stores its conditioning mode, training dimensions, seeds, environment,
and per-chain traces in the result JSON. Use the three-scene results below for
the efficiency comparison.

One completed three-scene, 12,000-sweep-per-chain state-conditioned run gave
count ESS per likelihood call ratios of 0.029 versus prior (95% scene-bootstrap
interval 0.029 to 0.60) and 1.20 versus data-informed (0.11 to 1.53). Median
count-posterior total variation was 0.44 and 0.57 against those baselines. The
neural log-likelihood R-hat values were 1.35, 1.00, and 2.32, with two scenes
above 1.1. The pre-specified efficiency check failed for this training setup.
Other training and proposal settings require their own held-out comparisons.

The experimental ``--state-feature-mode residual`` option recomputes the
periodogram after subtracting the current catalog model. A one-scene smoke run
confirms execution. Compare this feature mode with both baselines across
multiple held-out scenes to evaluate performance.

![State-conditioned neural benchmark on three held-out scenes](neural_proposal_efficiency/visuals/state_conditioned_3scene_12k_20261018_v1_efficiency_20261019_042707.png)

Constant count traces, including traces shorter than four samples, receive zero
ESS. Missing, masked, or nonfinite samples raise an error. Assess mixing from
full catalog traces and parameter-specific diagnostics. Efficiency ratios and
bootstrap intervals are undefined for a zero-ESS baseline, including zero
divided by zero. Zero neural ESS against a positive baseline gives a ratio of
zero. Existing saved results are preserved.
Bootstrap comparisons must be one-dimensional and use a positive integer
resampling budget. Empty, masked, or nonfinite comparisons produce an undefined
interval without resampling, filling values, or dropping scenes. Valid finite
inputs retain their seeded intervals exactly.
Count R-hat is `NaN` when all chains stay at the same count and infinite when
constant chains stay at different counts. The efficiency comparison requires
finite per-scene R-hat values for both methods.
The gain predicate also requires fully available, aligned one-dimensional
evidence for the same validation scenes and ordered two-bound confidence
intervals. Masked, empty, scalar, matrix, or mismatched evidence and malformed
intervals cannot support a gain claim. Values are not filled or silently dropped,
and the existing gain, mixing, and posterior-agreement thresholds are unchanged.
ESS and R-hat share a full-trace check for missing or nonfinite samples. R-hat
validates before aligning unequal chain lengths, so unavailable prefix samples
cannot disappear during alignment. Valid unequal-length inputs still use the
final samples up to the shortest chain's length. No missing values are filled.
The reported median count R-hat includes every validation scene. If any scene's
value is undefined, that aggregate remains `NaN`. Undefined scenes are not
silently removed, and an all-undefined collection produces no median warning.
Each chain must supply a positive integral likelihood-call count and a finite
positive elapsed time. Training overhead must be finite and nonnegative, with
absent overhead treated as zero. Invalid costs raise `ValueError` before
aggregation. Call counts are summed as Python integers without truncation.
The benchmark's ESS estimator caps its output at the retained sample count.
Each supplied count or log-likelihood ESS must therefore be a finite real
scalar between zero and its own trace length. Invalid metadata raises
`ValueError` before aggregation. Values are neither clipped nor recomputed,
and valid fractional or zero ESS values are retained.
Per-chain birth and death acceptance rates must also be finite real scalars in
`[0, 1]`. Invalid or masked rates raise `ValueError` before averaging. Valid
zero and unit acceptance rates retain their existing equal-chain means, without
clipping or changing the underlying proposal counts.
Saved acceptance flags are checked before Boolean conversion. Proposal IDs
must be finite nonnegative integers, acceptance values must be binary zero/one,
and the flattened traces must have matching lengths. Invalid HDF5 metadata
raises `ValueError`. Other nonnegative proposal IDs remain available for future
move types, and a move with no recorded attempts retains its existing zero rate.
Posterior count and log-likelihood traces must be nonempty and have matching
flattened lengths. Raw count values must be finite integers in the supported
planet-count range before integer conversion. Log-likelihood samples must be
finite real numbers. Invalid traces raise `ValueError` before ESS or posterior
probabilities are computed, without truncating counts, clipping, or rewriting
the HDF5 file.
Count-posterior summaries retain equal weights for each chain, including chains
with unequal retained lengths. Each input distribution must cover every
supported count with finite real probabilities in `[0, 1]` and sum to one within
its floating-point rounding tolerance. Invalid or masked distributions raise
`ValueError` before averaging. Probabilities are not filled, clipped, or
renormalized.

Run the current three-image comparison from the repository root with:

```bash
python examples/neural_proposal_efficiency/neural_proposal_efficiency.py
```

Use `--smoke` to check the complete training-and-sampling path quickly. Its
two short chains per proposal method check execution. They do not establish
convergence or performance.

Choose a fresh `--run-id` for each comparison. Existing checkpoints, results,
efficiency figures, or configured chain outputs raise `FileExistsError` before training
starts, preserving those artifacts. Use one process for each run ID.

## PCAT, emcee, and dynesty

The simulated dataset contains 40 epochs over 30 d of a 5 m/s sinusoid with a 3.7 d period and 2 m/s noise. The three samplers share the likelihood and uniform priors on amplitude (0 to 15 m/s), period (2 to 6 d), and phase (0 to 2&pi;). PCAT (60,000 sweeps, adaptive proposal scales) and dynesty (500 live points) place all samples in the true period mode and agree on the marginal posteriors, e.g. period 3.722 &plusmn; 0.023 d. emcee (16 walkers, 4,000 steps, initialized across the prior) places 12% of its samples in secondary period modes, so its effective sample size (ESS) is not meaningful. dynesty is the most efficient on this fixed-dimensional problem, with 900 effective samples per second against 35 for PCAT, and it also returns the log-evidence, &minus;23.7 &plusmn; 0.3. PCAT evaluates the likelihood 2.6 times per sweep in this mode. Its distinct capability is transdimensional sampling, where neither emcee nor dynesty can change the number of model components within one run.

![Marginal posteriors](sampler_comparison_emcee_dynesty/visuals/sampler_comparison_marginal_posteriors_20260930_095005.png)

![Sampling efficiency](sampler_comparison_emcee_dynesty/visuals/sampler_comparison_efficiency_20260930_095005.png)

The same script also compares transdimensional model selection on 60 simulated
radial-velocity epochs containing two planets. PCAT samples zero through three
planets in one run. dynesty requires a separate evidence calculation for each
planet count, and emcee cannot vary the number of planets. The count posterior,
two-planet periods, likelihood-call total, and runtime show both the agreement
and cost of these different approaches.

Run both experiments from the repository root:

```bash
python examples/sampler_comparison_emcee_dynesty/sampler_comparison_emcee_dynesty.py --part both
```

![Posterior probability for the number of planets](sampler_comparison_emcee_dynesty/visuals/sampler_comparison_planet_count_posterior_20260930_153530.png)

![Likelihood-call and runtime comparison](sampler_comparison_emcee_dynesty/visuals/sampler_comparison_planet_count_cost_20260930_153530.png)

![Two-planet period posteriors](sampler_comparison_emcee_dynesty/visuals/sampler_comparison_two_planet_periods_20260930_153531.png)

## Running

From the repository root:

```bash
cd /path/to/pcat
python examples/run_all_examples.py
```

The aggregate script replaces cached figure outputs for the included analyses except the Voigt run, which gets a new directory. It evaluates the image analyses, the Roman strong-lens benchmark, the two utility examples, and the reduced Voigt configuration. The output includes posterior plots and animations.

Run either Voigt configuration at its full sampling depth with:

```bash
python examples/voigt_spectral_line_catalog/voigt_spectral_line_catalog.py --configuration nomi
python examples/voigt_spectral_line_catalog/voigt_spectral_line_catalog.py --configuration s2nrhigh
```

Each Voigt run reserves a distinct timestamped directory under `pcat_runs/` and
leaves previous states and frames untouched. An explicit `--run-name` must name
a directory that does not already exist. These runs still store figures under
the run directory rather than directly in the example's `visuals/` directory.

Install the optional example dependencies from the repository root:

```bash
python -m pip install -e '.[examples]'
```

The JWST example downloads its real MIRI spectrum from MAST on first run, so it needs network access:

```bash
python examples/jwst_miri_ngc7027_line_catalog/jwst_miri_ngc7027_line_catalog.py
```
