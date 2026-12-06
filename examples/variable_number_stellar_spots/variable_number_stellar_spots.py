#!/usr/bin/env python3
"""Fit an unknown number of rotating starspots to simulated photometry."""

from tdpy.verbosity import print

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from tdpy.grids import unit_interval_midpoints
from tdpy.numerics import arithmetic_midpoint
from tdpy.paths import utc_microsecond_timestamp
from tdpy.serialization import file_sha256

from pcat import sampling
from pcat.demo import write_time_series_fits
from pcat.main import retr_pathrun
from pcat.paths import prefix_visual_filename
from pcat.plotting import animation_phase_labels, animation_states
from pcat.time_series import evaluate_rotating_spot_profile, template_birth_proposal_from_counts


EXAMPLE_PATH = Path(__file__).resolve().parent
RUN_NAME = EXAMPLE_PATH.name
PATH_INPT = EXAMPLE_PATH / "data" / "inpt"
TIME_OFFSET_DAYS = 1.0  # [day]
DURATION_DAYS = 25.6  # [day]
CADENCE_DAYS = 0.1  # [day]
ROTATION_PERIOD_DAYS = 3.2  # [day], fixed for this illustration
BASELINE_COUNTS = 20000.0  # [counts per cadence bin]
INJECTED_SPOTS = {
    "depth_counts": np.array([2100.0, 1650.0, 1400.0]),
    "phase_epoch_days": np.array([0.28, 1.35, 2.42]),
    "fwhm_days": np.array([0.16, 0.22, 0.18]),
}
LIMITS = {
    # a minimum depth above half the deepest spot keeps one spot from being fit as two overlapping halves
    "flux": (1100.0, 3250.0),  # [counts per cadence bin]
    "elin": (0.05, ROTATION_PERIOD_DAYS - 0.05),  # [day]
    "fwhm": (0.10, 0.28),  # [day]
}
NUMBER_CHAINS = 8


def simulate_light_curve(seed=12):
    """Return time edges [day], centers [day], counts, and injected mean counts."""

    random = np.random.default_rng(seed)
    numb_bins = int(round(DURATION_DAYS / CADENCE_DAYS))
    edges = TIME_OFFSET_DAYS + np.arange(numb_bins + 1) * CADENCE_DAYS
    time_days = arithmetic_midpoint(edges[1:], edges[:-1])
    spot_model = evaluate_rotating_spot_profile(
        time_days,
        INJECTED_SPOTS["depth_counts"],
        INJECTED_SPOTS["phase_epoch_days"],
        INJECTED_SPOTS["fwhm_days"],
        period_days=ROTATION_PERIOD_DAYS,
        reference_time_days=TIME_OFFSET_DAYS,
    )
    expected_counts = BASELINE_COUNTS + spot_model.sum(axis=1)
    observed_counts = random.poisson(expected_counts).astype(float)
    return edges, time_days, observed_counts, expected_counts


def build_birth_proposal(time_days, observed_counts):
    """Return a matched-filter spot birth density on PCAT's log-uniform epoch grid."""

    minimum, maximum = LIMITS["elin"]  # [day]
    unit = unit_interval_midpoints(400)
    epochs = minimum * (maximum / minimum) ** unit  # [day]
    templates = evaluate_rotating_spot_profile(
        time_days, np.ones_like(epochs), epochs, np.full(epochs.size, 0.18),
        period_days=ROTATION_PERIOD_DAYS, reference_time_days=TIME_OFFSET_DAYS,
    ).T
    return template_birth_proposal_from_counts(
        observed_counts, BASELINE_COUNTS, templates,
        *LIMITS["flux"], index_position=1, index_flux=0, number_parameters=3,
    )


def run_pcat(edges, baseline_template, number_sweeps, proposal, *, run_path=None):
    """Fit a zero-to-five-spot catalog with a shared known rotation period."""

    run_path = Path(retr_pathrun(EXAMPLE_PATH if run_path is None else run_path, RUN_NAME))
    cached_output = run_path / "data" / "outp" / RUN_NAME
    if cached_output.exists() or cached_output.is_symlink():
        raise FileExistsError(f"Refusing to overwrite spot-chain output: {cached_output}")
    return sampling.sample(
        typeexpr="fire",
        typedata="inpt",
        strgexprsbrt="sbrt.fits",
        typeexpo="file",
        strgexpo="expo.fits",
        binsenerfull=edges,
        spectype=["spotrot"],
        spatdisttype=["line"],
        typeelem=["lghtlinevoig"],
        dictfitt={
            "typeelem": ["lghtlinevoig"],
            "spectype": ["spotrot"],
            "sbrtbacknorm": [baseline_template],
            "listnamediff": ["back0000"],
        },
        spot_period_days=ROTATION_PERIOD_DAYS,
        spot_reference_time_days=TIME_OFFSET_DAYS,
        fittminmnumbelempop0=0,
        fittmaxmnumbelempop0=5,
        limtparaelem=LIMITS,
        stdvpropelemfire=[0.02, 0.02, 0.05],
        booladaptstdp=True,
        # a prior draw starts far from the data, so the likelihood is annealed during burn-in
        boolburntmpr=True,
        factburntmpr=0.8,
        anlytype="spec",
        maxmgangdata=1e-4,
        inittype="rand",
        typeseed=17,
        numbproc=NUMBER_CHAINS,
        probtran=0.5,
        probspmr=0.3,
        probjump=0.3,
        radispmr=0.15,  # [day]
        numbswep=number_sweeps,
        numbburn=number_sweeps // 2,
        numbsamp=min(max(number_sweeps // 40, 16), 2000),
        numbswepplot=max(number_sweeps // 20, 1),
        numbframanim=24,
        **proposal,
        boolmakeplot=True,
        boolmakeplotinit=False,
        boolmakeplotfram=True,
        makeanim=True,
        booldiag=False,
        typeverb=0,
        pathbase=str(run_path),
        strgcnfg=RUN_NAME,
    )


def read_posterior(run_path=None):
    """Load the final PCAT chain state from this example's run directory."""

    from pcat.main import readfile

    run_path = Path(retr_pathrun(EXAMPLE_PATH if run_path is None else run_path, RUN_NAME))
    path = run_path / "data" / "outp" / RUN_NAME / "gdatfinlpost"
    return readfile(str(path))


def render_spot_posterior_frames(time_days, observed_counts, posterior):
    """Render spot fits from the initial prior draw through burn-in to posterior samples."""

    snapshots = animation_states(posterior, require_nonzero_catalog=True)
    models = np.array([np.asarray(snapshot["cntpmodl"], dtype=float)[:, 0, 0] for snapshot in snapshots])
    hours = (time_days - TIME_OFFSET_DAYS) * 24.0  # [hour]
    span = float(np.ptp(observed_counts))
    limits = (float(min(observed_counts.min(), models.min())) - 0.08 * span,
              float(max(observed_counts.max(), models.max())) + 0.25 * span)
    residual_limit = max(5.0 * np.sqrt(np.median(observed_counts)),
                         1.3 * float(np.max(np.abs(observed_counts - models))))
    output_directory = EXAMPLE_PATH / "visuals"
    tag = utc_microsecond_timestamp()
    output_paths = [prefix_visual_filename(output_directory / f"stellar_spot_photometry_{tag}_swep{snapshot['cntrswep']:09d}.png")
                    for snapshot in snapshots]
    manifest = EXAMPLE_PATH / "data" / f"stellar_spot_frames_{tag}.json"
    if len(set(output_paths)) != len(output_paths) or any(path.exists() or path.is_symlink() for path in [*output_paths, manifest]):
        raise FileExistsError("Refusing to overwrite spot animation frames or manifest")
    output_directory.mkdir(parents=True, exist_ok=True)
    phase_labels = animation_phase_labels(snapshots)
    count_width = len(str(max(int(np.ravel(snapshot["numbelem"])[0]) for snapshot in snapshots)))
    for snapshot, model, phase_label, path in zip(snapshots, models, phase_labels, output_paths):
        spot_count = int(np.ravel(snapshot["numbelem"])[0])
        figure, axes = plt.subplots(
            2, 1, figsize=(7.0, 4.5), sharex=True,
            gridspec_kw={"height_ratios": (3.0, 1.0)},
        )
        axes[0].scatter(hours, observed_counts, s=7, color="#60686B", alpha=0.65,
                        linewidths=0, label="Simulated photometry")
        axes[0].plot(hours, model, color="#A51C30", lw=1.5,
                 label=f"PCAT model, {spot_count:{count_width}d} spots")
        axes[0].set(xlim=(hours[0], hours[-1]), ylim=limits,
                ylabel="Counts per 0.1 day bin")
        axes[0].set_title(phase_label, loc="left", fontfamily="monospace")
        axes[0].legend(loc="upper right", fontsize=8, frameon=True,
                   fancybox=True, framealpha=1.0, ncol=2, prop={"family": "monospace", "size": 8})
        axes[1].axhline(0.0, color="black", lw=0.8, linestyle="dashed")
        axes[1].scatter(hours, observed_counts - model, s=6, color="#0072B2",
                        alpha=0.7, linewidths=0)
        axes[1].set(xlim=(hours[0], hours[-1]), ylim=(-residual_limit, residual_limit),
                    xlabel="Time [hour]", ylabel="Residual [counts]")
        for axis in axes:
            axis.grid(False)
        figure.subplots_adjust(hspace=0.06)
        print(f"Writing to {path}...")
        figure.savefig(path, dpi=180, bbox_inches="tight")
        plt.close(figure)
    record = {"native_frame_paths": [path.name for path in output_paths],
              "native_frame_sha256": {path.name: file_sha256(path) for path in output_paths}}
    manifest.parent.mkdir(parents=True, exist_ok=True)
    print(f"Writing to {manifest}...")
    with manifest.open("x", encoding="utf-8") as stream:
        json.dump(record, stream, indent=2)
        stream.write("\n")
    return output_paths


def run_example(number_sweeps=100000, seed=12):
    """Simulate rotating dark spots and fit a variable-size spot catalog."""

    run_path = EXAMPLE_PATH / "data" / "spot_runs" / utc_microsecond_timestamp() / RUN_NAME
    run_path.mkdir(parents=True, exist_ok=False)
    edges, time_days, observed_counts, _ = simulate_light_curve(seed)
    template = write_time_series_fits(run_path / "data" / "inpt", edges, observed_counts, BASELINE_COUNTS)
    run_pcat(edges, template, number_sweeps, build_birth_proposal(time_days, observed_counts), run_path=run_path)
    posterior = read_posterior(run_path)
    frames = render_spot_posterior_frames(time_days, observed_counts, posterior)
    return {"frames": frames, "posterior": posterior, "run_path": run_path}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--numbswep", type=int, default=100000)
    parser.add_argument("--smoke", action="store_true")
    arguments = parser.parse_args()
    run_example(4000 if arguments.smoke else arguments.numbswep)


if __name__ == "__main__":
    main()