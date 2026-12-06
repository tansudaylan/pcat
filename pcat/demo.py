"""Shared orchestration for lightweight PCAT pipeline demonstrations."""

from __future__ import annotations

import argparse

from tdpy.cli import add_smoke_argument
from tdpy.verbosity import print

import os
import importlib.util
from itertools import count
import runpy
import sys
from pathlib import Path

import matplotlib as mpl

from tdpy.plotting import configure_plot_style
from tdpy.serialization import sha256_bytes
from tdpy.statistics import count_residual, has_nonpositive_adjacent_difference
from .paths import prefix_visual_filename

from . import main as pcat_main


_EXAMPLE_LOAD_IDS = count()


DEMO_DEFAULTS = {
    "typedata": "simu",
    "typepixl": "cart",
    "boolbindspat": True,
    "booldiag": False,
    "typeverb": 0,
    "numbswep": 100,
    "numbsamp": 20,
    "numbswepplot": 10,
    "probtran": 0.7,
    "probspmr": 0.4,
    "boolcondcatl": False,
    "boolmakeplot": True,
    "boolmakeplotinit": True,
    "boolmakeplotfram": True,
    "boolmakeplotfinlpost": True,
    "makeanim": True,
    "typefileplot": "png",
}


def run_pipeline_demo(output_root: Path, **configuration: object) -> None:
    """Run a lightweight simulated pipeline with shared plotting defaults."""

    mpl.rcParams["text.usetex"] = False
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    os.environ["PCAT_PATH"] = str(output_root)
    sample_configuration = {**DEMO_DEFAULTS, **configuration, "pathbase": str(output_root)}
    pcat_main.sample(**sample_configuration)
    print(f"PCAT wrote outputs under {output_root}")


def write_time_series_fits(input_directory: Path, bin_edges, observed_counts, baseline_counts):
    """Write a count series and return its (bins, 1, 1) baseline template.

    Baselines may be scalar, one value per bin, or already broadcastable to
    the template shape. Time edges use the caller's time units.
    """
    import numpy as np
    from tdpy.numerics import has_masked_or_complex_values
    from tdpy.serialization import write_fits

    if any(has_masked_or_complex_values(value) for value in (bin_edges, observed_counts, baseline_counts)):
        raise ValueError("time-series inputs must be unmasked and real")
    bin_edges = np.asarray(bin_edges, dtype=float)
    observed_counts = np.asarray(observed_counts, dtype=float)
    if (bin_edges.ndim != 1 or observed_counts.ndim != 1
            or bin_edges.size != observed_counts.size + 1
            or not np.isfinite(bin_edges).all() or has_nonpositive_adjacent_difference(bin_edges)):
        raise ValueError("bin edges must be finite, strictly increasing, and bracket every count")
    if not np.isfinite(observed_counts).all():
        raise ValueError("observed counts must be finite")

    baseline = np.asarray(baseline_counts, dtype=float)
    if baseline.ndim == 1 and baseline.size == observed_counts.size:
        baseline = baseline[:, None, None]
    try:
        baseline = np.broadcast_to(baseline, (observed_counts.size, 1, 1)).copy()
    except ValueError as error:
        raise ValueError("baseline counts must provide a scalar or one value per bin") from error
    if not np.isfinite(baseline).all():
        raise ValueError("baseline counts must be finite")

    input_directory = Path(input_directory)
    input_directory.mkdir(parents=True, exist_ok=True)
    exposure = 1.0 / np.diff(bin_edges)  # [inverse time unit]
    for name, values in (
        ("sbrt.fits", observed_counts[:, None, None, None]),
        ("expo.fits", exposure[:, None, None]),
    ):
        path = input_directory / name
        write_fits(path, values, overwrite=True)
    return baseline


def configure_example_style(typeplotback: str = "white") -> str:
    """Apply the shared light or dark theme and return its foreground color."""
    colrfore = configure_plot_style(typeplotback)
    mpl.rcParams.update({
        "font.size": 10,
        "text.usetex": False,
        "legend.fancybox": True,
    })
    return colrfore


def save_example_figure(figure, example_root: Path, name: str, typefileplot: str) -> Path:
    """Save and close a PCAT example figure under its standard visuals directory."""
    if typefileplot not in {"png", "pdf"}:
        raise ValueError("typefileplot must be 'png' or 'pdf'")
    import matplotlib.pyplot as plt

    path = prefix_visual_filename(Path(example_root) / "visuals" / f"{name}.{typefileplot}")
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Writing to {path}...")
    figure.savefig(path, dpi=300 if typefileplot == "png" else None, bbox_inches="tight")
    plt.close(figure)
    return path


def run_example_script(relative_path: str, *arguments: str) -> None:
    """Run a repository example from a notebook without leaking CLI arguments."""
    script = Path(__file__).resolve().parents[1] / "examples" / relative_path
    print(f"Reading from {script}...")
    previous_arguments = sys.argv
    try:
        sys.argv = [str(script), *arguments]
        runpy.run_path(str(script), run_name="__main__")
    finally:
        sys.argv = previous_arguments


def run_example_cli(run_example, *, description: str | None = None) -> None:
    """Run an example with the shared ``--smoke`` command-line option."""
    parser = argparse.ArgumentParser(description=description)
    add_smoke_argument(parser)
    arguments = parser.parse_args()
    run_example(smoke=arguments.smoke)


def load_example_namespace(relative_path: str) -> dict[str, object]:
    """Return live example globals without running its command-line entry point."""
    script = Path(__file__).resolve().parents[1] / "examples" / relative_path
    print(f"Reading from {script}...")
    name = f"pcat_example_{sha256_bytes(relative_path.encode())[:16]}_{next(_EXAMPLE_LOAD_IDS)}"
    specification = importlib.util.spec_from_file_location(name, script)
    if specification is None or specification.loader is None:
        raise ImportError(f"Unable to load PCAT example {relative_path}")
    module = importlib.util.module_from_spec(specification)
    previous = sys.modules.get(name)
    sys.modules[name] = module
    try:
        specification.loader.exec_module(module)
    except BaseException:
        if previous is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = previous
        raise
    return vars(module)


def load_example_posterior(relative_path: str, *, output_root: Path | None = None) -> object:
    """Load a finalized PCAT posterior by its extensionless example-relative path."""
    relative = Path(relative_path)
    example_directory = Path(__file__).resolve().parents[1] / "examples"
    path = example_directory / relative
    if len(relative.parts) >= 5 and relative.parts[1:3] == ("data", "outp"):
        root = Path(output_root) if output_root is not None else example_directory / relative.parts[0]
        native_root = Path(pcat_main.retr_pathrun(root, relative.parts[3]))
        suffix = Path(*relative.parts[1:])
        native_present = native_root.exists() or native_root.is_symlink()
        path = native_root / suffix if native_present else root / suffix
    print(f"Reading from {path}...")
    return pcat_main.readfile(str(path))


def display_example_visuals(relative_directory: str, *patterns: str) -> None:
    """Show one saved figure per requested scientific product in a notebook."""
    from IPython.display import Image, display

    example_root = Path(__file__).resolve().parents[1] / "examples" / relative_directory
    listpathdisplay = set()
    for pattern in patterns:
        matches = sorted(example_root.glob(pattern))
        if not matches:
            raise FileNotFoundError(f"No example figure matches {example_root / pattern}")
        figure_path = matches[-1]
        print(f"Reading from {figure_path}...")
        display(Image(filename=str(figure_path)))
        listpathdisplay.add(figure_path)

    listrootvisual = {example_root / "visuals"}
    listrootvisual.update(example_root.glob("*/visuals"))
    listrootvisual.update(example_root.glob("pcat_runs/*/visuals"))
    for pathvisual in sorted(listrootvisual):
        for name in ("proposal_activity.gif", "proposal_sequence.gif", "proposal_candidates.gif"):
            figure_path = pathvisual / "post" / "anim" / name
            prefixed_path = figure_path.with_name("pcat_" + name)
            if prefixed_path.is_file():
                figure_path = prefixed_path
            if not figure_path.is_file() or figure_path in listpathdisplay:
                continue
            print(f"Reading from {figure_path}...")
            display(Image(filename=str(figure_path)))


def display_posterior_maps(
    posterior: object,
    relative_directory: str,
    filename_prefix: str,
    channels: tuple[int, ...] | None = None,
) -> list[Path]:
    """Plot observed counts, posterior median models, and residuals from a state."""
    import matplotlib.pyplot as plt
    import numpy as np
    from IPython.display import display

    counts = np.asarray(posterior.cntpdata, dtype=float)
    models = np.asarray(posterior.listpostcntpmodl, dtype=float)
    grid_shape = tuple(int(size) for size in posterior.shapcart)
    if counts.ndim != 3 or models.ndim != 4 or models.shape[1:] != counts.shape:
        raise ValueError("posterior count arrays must have shapes (channels, pixels, classes) and (samples, channels, pixels, classes)")
    if len(grid_shape) != 2 or int(np.prod(grid_shape)) != counts.shape[1]:
        raise ValueError("posterior.shapcart must describe the flattened pixel axis")
    if channels is None:
        channels = tuple(np.unique(np.linspace(0, counts.shape[0] - 1, min(3, counts.shape[0])).astype(int)))
    if not channels or any(index < 0 or index >= counts.shape[0] for index in channels):
        raise ValueError("channels must select at least one available image channel")

    example_root = Path(__file__).resolve().parents[1] / "examples" / relative_directory
    visuals_path = example_root / "visuals"
    visuals_path.mkdir(parents=True, exist_ok=True)
    output_paths = []
    for channel in channels:
        data_map = np.sum(counts[channel], axis=-1).reshape(grid_shape)
        model_map = np.median(np.sum(models[:, channel], axis=-1), axis=0).reshape(grid_shape)
        residual_map = count_residual(data_map, model_map)
        stretch_scale = max(float(np.median(data_map[data_map > 0.0])) if np.any(data_map > 0.0) else 1.0, 1.0)
        stretch_maximum = np.arcsinh(max(float(data_map.max()), float(model_map.max())) / stretch_scale)
        figure, axes = plt.subplots(1, 3, figsize=(10.0, 3.3), constrained_layout=True)
        for axis, image, title in zip(
            axes[:2], (data_map, model_map), ("Observed counts", "Posterior median model")
        ):
            artist = axis.imshow(
                np.arcsinh(image / stretch_scale), origin="lower", cmap="magma",
                vmin=0.0, vmax=max(stretch_maximum, np.finfo(float).eps),
            )
            axis.set_title(title)
            axis.set_xlabel("Pixel [pixel]")
            axis.set_ylabel("Pixel [pixel]")
            figure.colorbar(artist, ax=axis, label=f"arcsinh(counts / {stretch_scale:.2g})")
        artist = axes[2].imshow(
            residual_map, origin="lower", cmap="coolwarm", vmin=-5.0, vmax=5.0
        )
        axes[2].set_title("Posterior residual")
        axes[2].set_xlabel("Pixel [pixel]")
        axes[2].set_ylabel("Pixel [pixel]")
        figure.colorbar(artist, ax=axes[2], label="Residual [model standard deviations]")
        output_path = visuals_path / f"{filename_prefix}_channel{channel:02d}.png"
        print(f"Writing to {output_path}...")
        figure.savefig(output_path, dpi=300, bbox_inches="tight")
        display(figure)
        plt.close(figure)
        output_paths.append(output_path)
    return output_paths


def display_posterior_diagnostics(
    posterior: object,
    relative_directory: str,
    filename_prefix: str,
    parameter_name: str | None = None,
) -> Path:
    """Show catalog-size, likelihood, and pooled component-parameter posteriors."""
    import matplotlib.pyplot as plt
    import numpy as np
    from IPython.display import display

    count_samples = np.asarray(posterior.listpostnumbelem, dtype=float)
    if count_samples.ndim == 1:
        number_elements = count_samples
    else:
        number_elements = np.nansum(
            count_samples.reshape(count_samples.shape[0], -1), axis=1
        )
    number_elements = np.rint(number_elements).astype(int)
    log_likelihood = np.asarray(posterior.listpostlliktotl, dtype=float)
    if log_likelihood.ndim > 1:
        log_likelihood = np.nanmean(
            log_likelihood.reshape(log_likelihood.shape[0], -1), axis=1
        )
    if number_elements.size == 0 or log_likelihood.size != number_elements.size:
        raise ValueError(
            "posterior count and likelihood arrays must have matching samples"
        )

    catalogs = posterior.listpostdictelem
    if len(catalogs) != number_elements.size:
        raise ValueError("posterior catalog draws must match the count and likelihood samples")
    available_names = {
        name
        for sample in catalogs
        for population in sample
        for name in population
    }
    if parameter_name is None:
        parameter_name = next(
            (name for name in ("flux", "defs", "mass", "xpos", "ypos") if name in available_names),
            None,
        )
    parameter_values = []
    if parameter_name is not None:
        for sample in catalogs:
            for population in sample:
                if parameter_name in population:
                    values = np.asarray(population[parameter_name], dtype=float).reshape(-1)
                    parameter_values.extend(values[np.isfinite(values)])

    figure, axes = plt.subplots(2, 2, figsize=(10.0, 7.0), constrained_layout=True)
    sample_indices = np.arange(number_elements.size)
    axes[0, 0].step(sample_indices, number_elements, where="mid", color="C0")
    axes[0, 0].set(
        title="Catalog size by retained draw",
        xlabel="Retained draw",
        ylabel="Components",
    )
    unique_counts, count_frequencies = np.unique(number_elements, return_counts=True)
    axes[0, 1].bar(
        unique_counts,
        count_frequencies / count_frequencies.sum(),
        width=0.8,
        color="C0",
    )
    axes[0, 1].set(
        title="Posterior catalog-size probability",
        xlabel="Components",
        ylabel="Probability",
    )
    axes[1, 0].plot(sample_indices, log_likelihood, color="C1", linewidth=0.8)
    axes[1, 0].set(
        title="Log-likelihood by retained draw",
        xlabel="Retained draw",
        ylabel="Log likelihood",
    )
    if parameter_values:
        parameter_values = np.asarray(parameter_values)
        bins = "auto"
        if np.all(parameter_values > 0.0) and parameter_values.min() < parameter_values.max():
            bin_count = min(31, max(6, int(np.sqrt(parameter_values.size)) + 1))
            bins = np.geomspace(parameter_values.min(), parameter_values.max(), bin_count)
        axes[1, 1].hist(parameter_values, bins=bins, color="C2", alpha=0.8)
        axes[1, 1].set(
            title=f"Pooled component draws: {parameter_name}",
            xlabel=parameter_name,
            ylabel="Draws",
        )
        if np.all(parameter_values > 0.0):
            axes[1, 1].set_xscale("log")
    else:
        axes[1, 1].set_visible(False)
    for axis in axes.flat:
        axis.grid(False)

    example_root = Path(__file__).resolve().parents[1] / "examples" / relative_directory
    output_path = example_root / "visuals" / f"{filename_prefix}_posterior_diagnostics.png"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Writing to {output_path}...")
    figure.savefig(output_path, dpi=300, bbox_inches="tight")
    display(figure)
    plt.close(figure)
    return output_path