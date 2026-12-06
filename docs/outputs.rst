Outputs and plots
=======================

Directory layout
----------------

A run with project root ``pathbase`` and tag ``strgcnfg`` writes files in this layout.

.. code-block:: text

   pathbase/
   `-- pcat_runs/
       `-- strgcnfg/
           |-- data/
           |   `-- outp/
           |       `-- strgcnfg/
           |           |-- cmndargs.txt
           |           |-- stat.txt
           |           |-- gdatinit.p
           |           |-- gdatinit.h5
           |           |-- gdatmodi0000post.p
           |           |-- gdatmodi0000post.h5
           |           |-- gdatfinlpost.p
           |           `-- gdatfinlpost.h5
           `-- visuals/
               |-- init/
               `-- post/
                   |-- fram/
                   |-- finl/
                   |-- convergence/
                   |-- operation/
                   `-- anim/

Each run is a self-contained child of ``pathbase/pcat_runs``. PCAT also accepts
``pathbase`` values that already identify either ``pcat_runs`` or the run root
without repeating either directory.

State files
-----------

``gdatinit`` stores initialized configuration and model metadata.
``gdatmodi####post`` stores worker-chain products. ``gdatfinlpost`` stores the
aggregated posterior state and derived summaries. PCAT splits each state between
a pickle file and an HDF5 companion, and :func:`pcat.main.readfile` reconstructs
the object from the extension-free path shown below.

.. code-block:: python

   from pathlib import Path

   from pcat.main import readfile

   project_root = Path("examples")
   run_root = project_root / "pcat_runs" / "gaussian_mixture_catalog"
   state = readfile(
       str(run_root / "data" / "outp" / "gaussian_mixture_catalog" / "gdatfinlpost")
   )
   retained_sample_count = state.numbsamp

Completion markers
------------------

``stat.txt`` is append-only and records completed stages. A fully processed run
normally contains ``gdatfinlpost written.``, ``plotfinlpost written.``, and,
when animations are enabled, ``animfinl written.``. Validate the corresponding
files as well as the markers before treating a run as complete.

Visual products
---------------

``init`` contains simulated data, reference models, and initial-state figures.
``post/fram`` contains snapshots across the chain. ``post/finl`` contains final
posterior summaries and their plots. ``post/anim`` contains GIFs assembled from
frame plots. When proposal metadata is present, it also contains
``pcat_proposal_activity.gif`` with cumulative attempts and acceptances and
``pcat_proposal_sequence.gif`` with proposal labels on saved chain-state frames.
With ``boolmakeanimprop=True``, ``post/fram`` also contains one
``proposal_candidates_swep#########.png`` per sweep of worker zero and
``post/anim/pcat_proposal_candidates.gif`` contains all of those attempted states,
including rejected candidates. Candidate frames are not posterior samples.
Empty optional directories are removed at successful completion.

Final model and residual maps
-----------------------------

PCAT's final ``pdfncntpmodl`` map shows the pixelwise median of the retained
model images. Its ``pdfncntpresi`` map shows observed data minus that median
model. These summaries preserve every energy, spatial-pixel, and data-quality
channel and do not depend on the PSF family, likelihood, or target.
Final aggregation includes saved model and residual arrays among the summary
channels. Direct map plotting also reconstructs missing median maps from
retained model images in older cached states. Runs without retained model
images cannot reconstruct these products.

``post/finl/mcmc_log_probabilities.png`` (or ``.pdf``) plots log likelihood,
log prior, and unnormalized log posterior against MCMC sweep index. Each chain
has its own curve, and a vertical dashed line marks ``numbburn`` in every
panel. New runs store these three values at every sweep, including burn-in,
in ``listpostlogprob`` with columns likelihood, prior, and posterior.
The posterior column is the untempered sum of log likelihood and log prior.
Older runs with recorded animation snapshots use those sparse chain-1 states
and label the figure accordingly. No missing burn-in history is invented.
Probability histograms use separate ``*_hist`` filenames.

With plotting enabled and at least two burn-in sweeps, each chain writes
``post/opti/burn_in_sample_covariance<chain>.png`` (or ``.pdf``) at the
burn-in boundary. It is the sample covariance of the base parameters in unit
coordinates, including their off-diagonal terms. Burn-in states can be
nonstationary, so this matrix is neither a posterior covariance estimate nor
the Hessian-derived proposal covariance.

``post/finl/mcmc_likelihood_changes.png`` (or ``.pdf``) shows the change in
log likelihood between consecutive recorded states in each chain and a
histogram of finite changes. Zero changes are retained, including those from
rejected proposals. This step-to-step quantity differs from an element's
``deltllik``, which compares the model with and without that element.

New runs also save candidate-minus-current log likelihoods for each evaluated
proposal in ``listpostdeltllikprop``. With final plotting enabled,
``post/finl/mcmc_proposal_likelihood_changes.png`` (or ``.pdf``) shows their
trace and histogram, coloring accepted and rejected proposals separately.
Both use a symmetric logarithmic scale with a linear region of one nat, so
small changes and large rejected excursions can be seen together.
Proposals filtered before evaluation have a missing value; nonfinite evaluated
differences are excluded and counted on the plot. Older saved states without
these values cannot show rejected candidate likelihoods. A zero change can
occur for a likelihood-invariant proposal, and a large accepted decrease can
be offset by prior or proposal terms, so neither is rejected by a fixed
likelihood-only threshold. When recorded acceptance probabilities and log
ratios are present, the plot checks their consistency and rejects an accepted
proposal with zero recorded probability or an undefined evaluated ratio. Each
available history is also validated independently when the other is absent.
When retained likelihood histories are available, consecutive finite states
are checked against accepted proposal changes and unchanged rejected states,
allowing for floating-point rounding. Nonfinite comparisons are skipped.

When every retained catalog stores ``deltllik``,
``post/finl/element_likelihood_differences.png`` (or ``.pdf``) plots each
finite element value at its retained sweep and a pooled histogram. Points at
different sweeps do not imply an association between individual elements.
Stored element counts are checked when available. Missing values do not become
zero, and nonfinite values are excluded with their count shown on the figure.

Sampler-frame residual animations continue to show data minus each frame's
model. They show chain evolution, while the final residual map summarizes
the retained samples. Use ``proc_anim(strgcnfg, pathbase=project_root)`` to
assemble GIFs from a run's saved frames without rerunning sampling.

Condensed catalogs and association
----------------------------------

Transdimensional runs always retain the sampled catalogs in
``listpostdictelem``, ``listpostindxelemfull``, and related final-state arrays.
With ``boolcondcatl=True`` and supported two-dimensional spatial elements,
final processing attempts to group samples by ``xpos`` and ``ypos`` into a
condensed catalog. Retained catalogs with zero elements produce an empty summary.
Construction is skipped when posterior samples are unavailable or a compatibility
error occurs. ``dictglob["liststkscond"]`` stores the grouped samples,
``dictglob["poststkscond"]`` stores their median and 16th/84th percentiles, and
``prvl`` stores the prevalence of each condensed element across retained
catalogs. Reference-catalog association and completeness products use this
post-sampling representation. They are not likelihood terms.

The default condensation coordinates are spatial. For spectral lines, stellar
flares, or Keplerian radial-velocity elements, pass one or two suitable feature
names with ``condcatl_coordinate_names`` and a positive tolerance in their input
units with ``condcatl_distance_maximum``. The lower-level ``retr_condcatl``
function also accepts these choices. Set ``boolcondcatl=False`` to skip
automatic condensation explicitly, as the lightweight demo defaults do.
Active coordinate values must be finite, unmasked real scalars. The lower-level
function raises ``ValueError`` for invalid coordinates rather than silently
omitting those elements. Automatic final processing still catches construction
errors and can leave the condensed product unavailable.

Convergence and interpretation
------------------------------

Inspect effective sample sizes, split-chain or multi-chain convergence metrics,
proposal acceptance, likelihood traces, model-count transitions, and posterior
predictive residuals. A completed process is not necessarily a converged or
scientifically adequate inference. Transdimensional parameters also require
population-level or association-aware summaries because raw element labels are
not persistent.

The final state stores per-sweep proposal IDs, accept/reject flags, and
acceptance probabilities, together with acceptance fractions by proposal type.
It also stores the per-sweep inverse likelihood temperature in
``listpostfacttmpr``. This value is one for ordinary sampling and after tempered
burn-in reaches the posterior target.
Read acceptance fractions alongside chain movement and convergence measures.
Maximizing acceptance alone can still leave the chain exploring poorly. See
:doc:`sampling` for move-specific acceptance terms, tunable settings, burn-in,
and stopping rules.

When final plots are enabled, ``post/convergence`` holds the convergence
figures from :func:`pcat.plotting.plot_posterior_convergence`, while
``post/operation`` holds the sampler-activity views from
:func:`pcat.plotting.plot_sampler_overview`. These include the proposal ledger,
acceptance-term decomposition, compute budget, catalog trace, and, for
one-dimensional data, the posterior-predictive check. The :doc:`gallery` shows
examples of each.

Animation output
----------------

After building a model-specific ``configuration``, enable both retained-state
and proposal-candidate animations. ``makeanim`` assembles the retained-state
GIF from saved chain frames at ``numbswepplot`` cadence. ``boolmakeanimprop``
records one current-versus-candidate frame per sweep on worker zero before each
proposal is accepted or rejected. Enabling it also enables ``makeanim``.
Candidate recording must be
enabled during sampling because the proposed states cannot be recovered from
the final posterior alone.

.. code-block:: python

   from pcat import sampling

   configuration.update(
       boolmakeplotfram=True,
       makeanim=True,
       boolmakeanimprop=True,
   )
   result = sampling.sample(**configuration)

After a completed, converged run, ``pcat_proposal_sequence.gif`` contains the saved
retained states from sweeps at or after ``numbburn``. It visualizes the
post-burn-in chain, whose states remain correlated.
``pcat_proposal_candidates.gif`` contains every recorded worker-zero proposal,
including rejected candidates and burn-in transitions. Both files are written
under ``<run>/visuals/post/anim/``. The maintained
``examples/proposal_state_animation/`` run enables both and displays both GIFs.

If the GIFs are absent but the run still has ``gdatinit``, ``gdatfinlpost``,
and its saved frame images, call :func:`pcat.main.proc_anim` with the run tag
and project root to assemble them again.

.. code-block:: python

    from pcat.main import proc_anim

    proc_anim(configuration["strgcnfg"], pathbase=configuration["pathbase"])

When ``listanimstate`` snapshots were recorded, pass ``replot=True`` to redraw
the data, model, residual, likelihood, count-scatter, and catalog-histogram
frames before assembling GIFs. Replay uses the recorded models and catalogs
without advancing the sampler. Catalog overlays are omitted during replay.
Existing GIFs are rebuilt whenever their source frames are newer.
For a newer existing GIF, source frames are removed only when every decoded GIF
frame matches the corresponding source image exactly in RGB. A mismatch,
unreadable GIF, or lossy palette conversion leaves the source frames in place.

Reproducibility checklist
-------------------------

For reproducible comparisons, keep these details with each run.

* PCAT and TDpy revisions and the Python environment.
* Command-line arguments from ``cmndargs.txt`` and all random seeds.
* Input filenames, versions, selections, units, and checksums.
* ``gdatfinlpost.p`` and its matching ``gdatfinlpost.h5`` companion.
* The retained sample count, convergence thresholds, and measured convergence statistics.
* Proposal acceptance and model-count transition summaries.
* Posterior-predictive data, model, and residual plots.
* Whether the run used observations, simulated inputs, or the smoke-test configuration.

Do not compare serialized states copied without their HDF5 companions. Avoid
overwriting a completed run with a different configuration under the same run
tag. Use a new ``strgcnfg`` for a separate run. Remove cached data and visuals
only when you intend to replace that run.