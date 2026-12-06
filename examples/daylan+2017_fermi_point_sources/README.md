# Daylan et al. 2017 point-source mock analysis

This synthetic analysis follows the mock-run setup in Daylan, Portillo, and Finkbeiner
([2017](https://doi.org/10.3847/1538-4357/aa679e)),
ApJ 839, 4. It samples a 300-source population with flux-distribution slope
$-1.8$ in a $40^\circ\times40^\circ$ field around the North Galactic Pole,
using the three energy bins and two conversion classes from that analysis. PCAT jointly
samples source catalogs and produces mock count maps, a posterior flux
distribution, and the posterior source-count distribution.

Run the full synthetic configuration with:

```bash
python 'examples/daylan+2017_fermi_point_sources/daylan+2017_fermi_point_sources.py' --fresh
```

This uses 100 by 100 pixels, 1,000,000 sweeps, and 10,000 retained samples.
The notebook uses the same 300-source population and analysis structure with
48 by 48 pixels, 10,000 sweeps, and 1,000 retained samples:

```bash
python 'examples/daylan+2017_fermi_point_sources/daylan+2017_fermi_point_sources.py' --quick --fresh
```

Use `--typefileplot pdf` for PDF output. A smaller 40-source pipeline check is
available with:

```bash
python 'examples/daylan+2017_fermi_point_sources/daylan+2017_fermi_point_sources.py' --smoke --fresh
```

The published analysis used Pass 7 exposure from weeks 9--217 and the Fermi diffuse template.
Those inputs and the exact source realization are not included here. This
example uses constant exposure and a deterministic spatial template, so its
posterior values are not measurements from Fermi-LAT and are not expected to
match the published results. The probabilistic catalog is available
from [Harvard Dataverse, DOI 10.7910/DVN/WTVSWG](https://doi.org/10.7910/DVN/WTVSWG).
Reproducing the real-data figures requires the Pass 7 inputs and analysis
templates, which are not included here. The quick run is intended for
visualization rather than convergence claims.

Every new execution uses a timestamped run name and preserves earlier caches.
The retained `--fresh` option also preserves previous results. Source-display
frames receive unique timestamps, a fixed scale spanning the actual summed
count range, and a manifest containing the frame hashes and count-cube hash.
They sum all three energy bins and both event classes. Their legend stays
outside the image, and stage labels use padded monospaced text.

The current README collage uses a saved 40-source worker-0 sequence with 24
frames, 10,000 sweeps, and 1,000 retained catalogs. The projected counts span
77 to 1,583 per pixel. The frame manifest records hashes for the paired initial
and worker state files and explicitly identifies the absent merged final state.
That historical run recorded a slope of $-1.8$ but actually drew source fluxes
from a log-uniform distribution. The replay preserves those original draws and
does not establish convergence. New runs use the configured $-1.8$ slope.

The notebook runs PCAT, loads that run's finalized posterior and injected
catalog, then creates figure-style comparisons from the actual samples. Its
three figures follow the data/model/residual, source-flux distribution, and
source-count summaries in Figures 5, 7, and 11 of Daylan et al. (2017). They use synthetic
data and do not reproduce the published numerical results.
New notebook figures are saved directly under `visuals/` with their run name in
each filename so that they do not overwrite the historical images below.
The retained figures below predate the slope fix and should not be used as
evidence that a $-1.8$ population was injected.

![Mock counts, a posterior catalog draw, and residual](visuals/fermi_mock_figure5_style.png)

![Injected and posterior source-flux distributions](visuals/fermi_mock_figure7_style.png)

![Posterior distribution of the number of sources](visuals/fermi_mock_figure11_style.png)