Capabilities
============

PCAT applies one posterior-sampling and output pipeline to inference within a
model and inference over a metamodel. A run can use simulated data or supplied
data, and its model can contain a fixed set of parameters, a variable number of
elements, or both.

Functionality overview
----------------------

Maintained workflows include:

* **Arbitrary likelihoods.** User callbacks with fixed-dimensional scalar or
  correlated proposals. The ``typeexpr="gener"`` example is described below.
* **Unified Poisson imaging likelihood.** For count images, one Poisson
  likelihood scores the predicted pixel map. Its element populations can
  contain point sources, lens deflectors, lensed source components, foreground
  light, or other extended emission, with backgrounds, exposure, and the PSF
  in the same image model. Point-source catalogs and strong-lens reconstructions
  are applications of this shared imaging likelihood, not separate likelihood
  families.
* **Unbinned Gaussian-mixture likelihood.** The
  ``unbinned_gaussian_mixture`` example uses
  :func:`pcat.fixed.sample_fixed_chains <pcat.sampling.sample_fixed_chains>` with a callback that scores individual
  event coordinates directly, without spatial bins. It fits two fixed Gaussian
  components. The native ``typeexpr="gmix"`` workflow is the distinct binned
  Poisson count-map model.
* **Spectral and time-series likelihoods.** Variable-count spectral lines with
  eight intrinsic profile choices, instrument line-spread convolution, four
  flare profiles, Keplerian radial-velocity models, and a fixed-dimensional
  transit-timing likelihood.
* **Transdimensional catalog postprocessing.** Every transdimensional model
  produces catalog samples. The main pipeline attempts to condense supported
  spatial elements across those samples by default. For other coordinates,
  pass ``condcatl_coordinate_names=("elin",)`` and a positive
  ``condcatl_distance_maximum`` in the coordinate's units to ``sample``.
  The feature names must provide one value per element in each population being
  condensed. PCAT checks non-default coordinates against populated initial
  catalogs before sampling. Populations initially empty cannot be checked then.
  Retained catalogs with zero elements produce an empty condensed catalog.
  The pipeline skips condensation when posterior samples are unavailable or
  when construction encounters a compatibility error. External-catalog matching
  can use the condensed product. Set ``boolcondcatl=False`` to skip condensation.

Inference and proposal engine
-----------------------------

PCAT supports fixed-dimensional parameters and populations of exchangeable
elements. Within-model proposals update parameters already in the state. Birth
and death proposals change the catalog size, while supported element models can
also use split and merge proposals. Multiple independent workers can sample a
configuration, and :func:`pcat.sampling.sample_parallel` can execute related
configurations for matched comparisons.

See :doc:`sampling` for the proposal acceptance ratio, move-selection settings,
proposal-scale adaptation, burn-in, and automatic convergence monitoring.

Parameters are sampled in unit-prior coordinates and transformed to their
physical priors. Fixed-dimensional runs can mix single-parameter updates with
correlated block proposals. Catalog runs can include population
hyperparameters, spatial priors, spectral models, backgrounds, exposure,
point-spread functions, and instrument-specific response settings.

User-supplied likelihoods
-------------------------

``typeexpr="gener"`` runs inference within one parameterized model using an
arbitrary user-supplied log-likelihood function. The callback receives the run
state, the model name, and the current parameter values, and returns one scalar
log likelihood:

.. code-block:: python

   import numpy as np

   from pcat.main import sample

   def log_likelihood(gdat, strgmodl, values):
       residual = values - np.array([1.0, 2.0])
       return -0.5 * residual @ residual

   result = sample(
       typeexpr="gener",
       retr_llik=log_likelihood,
       parameter_names=("x", "y"),
       prior_types=("self", "self"),
       prior_minima=(-5.0, -5.0),
       prior_maxima=(5.0, 5.0),
       proposal_scales=(0.05, 0.05),
       pathbase="analysis/custom_likelihood",
       strgcnfg="custom_likelihood",
   )

The callback supplies only the log likelihood. PCAT applies the configured
priors through its unit-coordinate transforms and provides proposal,
acceptance, persistence, convergence, and final-processing machinery. Generic
runs currently use within-model proposals. They do not activate birth, death,
split, or merge proposals.

Poisson image likelihood
------------------------

Point sources, extended emission, foreground light, and gravitational lenses
are alternative model components within the same image-data likelihood. The
catalog may contain one or several supported element populations. The
likelihood family remains unchanged. With the default ``boolcondcatl=True``, final
processing attempts to create a condensed catalog from supported sampled
elements before optional association with a reference catalog. Missing posterior
samples or a compatibility error can leave the condensed product unavailable.
Retained catalogs with zero elements instead produce an empty condensed catalog.

Point-source and extended emission
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The ``lghtpnts`` element represents a point source with inferred position and
flux. PCAT forward-models an image from a catalog of these elements, including
the configured point-spread function and background, and infers the catalog
size and source parameters jointly. This supports crowded-field and
photon-count analyses in which detections, memberships, and blends are
uncertain.

For a Gaussian image likelihood, callers may supply ``varidata`` with the same
shape as the processed data. PCAT validates that the variance map is real,
finite, positive, and unmasked, then uses it in the native Gaussian likelihood.
When no map is supplied, the existing data-derived default is retained.

For deterministic Gaussian-PSF image formation outside the sampler,
:func:`pcat.image.forward_model_image` convolves a two-dimensional scene,
normalizes the kernel, and adds a uniform background. It returns the intrinsic
scene, PSF kernel, and predicted image for inspection or a user-defined
likelihood.

The compact Chandra-style example is directly runnable:

.. code-block:: bash

   python examples/chandra_point_source_catalog/chandra_point_source_catalog.py

The :doc:`getting_started` page gives its configuration, while the
``daylan+2017_fermi_point_sources`` example demonstrates a larger synthetic point-source catalog.
See :doc:`likelihoods` for image geometry, backgrounds, extended-source
components, lensing options, exposure, and PSF modes.

Lenses and lensed emission
~~~~~~~~~~~~~~~~~~~~~~~~~~

The ``lens`` element supports strong-lensing image models. PCAT jointly models
the lens mass parameters, foreground lens-galaxy emission, source-plane
emission, its lensed image, point-spread-function convolution, and image
residuals. A transdimensional lens population can represent uncertain
additional deflectors or substructure while fixed parameters describe the
macro lens and emission components.

Run the Hubble Space Telescope Wide Field Camera 3 demonstration with:

.. code-block:: bash

   python examples/simulated_hst_strong_lens/simulated_hst_strong_lens.py

The ``roman_strong_lens_perturber_catalog`` example provides a seeded population benchmark for
catalog-level perturber detection. These examples use simulations and validate
the pipeline. They are not measurements or performance forecasts for observed
systems.

Spectral and time-series catalogs
---------------------------------

Spectral-line elements use the same transdimensional catalog machinery along a
spectral axis. PCAT infers the number of lines together with line locations,
amplitudes, and profile parameters. Gaussian, Lorentzian, Voigt, pseudo-Voigt,
sinc-squared, skew-Gaussian, top-hat, and configured energy-dispersion profiles
are available. A Gaussian line-spread function at constant resolving power or
a measured tabulated kernel can convolve the intrinsic profiles while
preserving line flux. The maintained ``lghtlinevoig``
configuration models Voigt-profile emission lines in simulated spectral data
and in the public JWST MIRI spectrum of NGC 7027. The observed-spectrum example
uses measured flux uncertainties and a stated error floor to construct the
effective Poisson counts consumed by PCAT.

Run the nominal line-detection analysis with:

.. code-block:: bash

   python examples/voigt_spectral_line_catalog/voigt_spectral_line_catalog.py --configuration nomi

This example compares catalogs containing different numbers of lines. Its
short modes are pipeline checks, while scientific analyses require adequate
sampling, convergence assessment, and problem-specific prior validation.

The same one-dimensional machinery supports binned time-series catalogs.
Gaussian, instantaneous-rise exponential-decay, fast-rise exponential-decay
(FRED), and Davenport empirical flare templates have profile-specific sampled
parameters. The ``variable_number_stellar_flares`` example fits native FRED
components with independent rise and decay times to simulated FRED flares. The
``variable_number_stellar_spots`` example fits a transdimensional catalog of
periodic Gaussian spot dips to simulated stellar photometry. It samples the
number, phase, depth, and width of spots for a fixed rotation period. The
``variable_number_exoplanets_radial_velocity`` example instead uses dedicated
Keplerian elements, a radial-velocity likelihood, analytically marginalized
instrument offsets, and numerically marginalized stellar jitter for a simulated
two-instrument data set.

See :doc:`likelihoods` for the available spectral profiles, response settings,
line parameters, and input options.

Shared inference products
-------------------------

All supported likelihood and model families use PCAT's persisted run state and
final-processing pipeline. Depending on the configuration, products include posterior samples,
model-count probabilities, catalog summaries, associations, convergence and
proposal diagnostics, posterior-predictive models, residuals, static figures,
and animations. See :doc:`outputs` for the file layout and interpretation
requirements.

Catalog summaries and diagnostics
---------------------------------

Every transdimensional run samples catalogs whose element labels can vary
between states. With ``boolcondcatl=True``, PCAT condenses those samples into a
persistent posterior catalog before associating inferred elements with a
reference catalog or evaluating completeness and false-discovery summaries.
Automatic condensation clusters elements by ``xpos`` and ``ypos``. For a retained
catalog state, ``pcat.main.retr_condcatl`` also accepts explicit one- or
two-coordinate matching through ``coordinate_names`` and ``distance_maximum``.
For example, ``coordinate_names=('center',), distance_maximum=0.1`` matches a
one-dimensional feature named ``center`` within 0.1 of its input units. The
tolerance must be finite and positive. Distinct populations stay separate, and
summaries retain each feature's median, 16th and 84th percentiles, and the
fraction of posterior draws containing the associated element.
Candidate groups must appear in at least 5% of draws; multiple nearby elements
in one draw count once toward that threshold.

Nonspatial matching is opt-in. The caller supplies coordinates, units, and a
finite positive tolerance suited to the feature. Periodic coordinates use
ordinary distance without wrapping across the boundary. The result groups by
the supplied coordinates and assigns no physical source identities.
The public :func:`pcat.associate_catalogs` utility performs coordinate-and-value
matching for external catalogs. :func:`pcat.posterior_convergence` reports
Gelman-Rubin statistics and effective sample sizes from a completed state.
For fixed-dimensional posterior samples with normalized bounded or Gaussian
priors, :func:`pcat.diagnostics.estimate_evidence` provides a defensive
importance-sampling evidence estimate and its effective sample size.

Persistence, plotting, and reproducibility
------------------------------------------

Every full run can persist its initialized, worker, and final state as paired
pickle and HDF5 files. Final processing aggregates workers and creates model,
residual, parameter, catalog, association, and convergence products. The
plotting API creates one- and two-parameter posterior projections, while the
animation API assembles chain frames into GIF files. See :doc:`outputs` for the
directory layout and :doc:`api` for the callable interfaces.