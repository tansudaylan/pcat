"""Fit a simulated transit-timing-variation time series with PCAT."""

from tdpy.verbosity import print

from pathlib import Path
import json
from tdpy.paths import utc_microsecond_timestamp
from tdpy.serialization import file_sha256
from tdpy.time_units import minutes_per_day

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from pcat.fixed import sample_fixed_chains
from pcat.demo import run_example_cli
from pcat.paths import prefix_visual_filename
from pcat.plotting import animation_phase_labels, animation_states
from pcat.time_series import make_transit_time_likelihood


ROOT = Path(__file__).resolve().parent
MINUTES_PER_DAY = minutes_per_day()  # [minute day^-1]
TT_VARIATION_PERIOD = 12.0  # [transit epochs]
TRUE_EPOCH = 0.2  # [day]
TRUE_PERIOD = 3.0  # [day]


def predict_transit_times(parameters, transit_epoch):
    """Use Ephesos to predict a linear ephemeris plus sinusoidal TTVs."""

    from ephesos.models import evaluate_sinusoidal_transit_times

    epoch_time, period_days, amplitude_days, phase = parameters
    return evaluate_sinusoidal_transit_times(
        transit_epoch,
        epoch_time_days=epoch_time,
        orbital_period_days=period_days,
        ttv_period_epochs=TT_VARIATION_PERIOD,
        ttv_amplitude_days=amplitude_days,
        ttv_phase_radians=phase,
    )


def simulate_transits():
    """Return individual observed epochs and noisy, simulated mid-transit times."""
    transit_epoch = np.arange(24)
    truth = (TRUE_EPOCH, TRUE_PERIOD, 4.0 / MINUTES_PER_DAY, 0.3)
    stdv_days = np.full(transit_epoch.size, 1.0 / MINUTES_PER_DAY)  # [day]
    times = predict_transit_times(truth, transit_epoch)
    times += np.random.default_rng(73).normal(0.0, stdv_days)
    return transit_epoch, times, stdv_days


timing_likelihood = make_transit_time_likelihood(predict_transit_times)


def render_ttv_posterior_frames(data, snapshots, run_tag):
    """Plot the measured-minus-linear timing series and PCAT models from the prior draw onward."""
    from ephesos.models import evaluate_linear_transit_times

    transit_epoch, observed_times, errors = data
    linear = evaluate_linear_transit_times(transit_epoch, TRUE_EPOCH, TRUE_PERIOD, preserve_input=True)  # [day]
    measured_minutes = (observed_times - linear) * MINUTES_PER_DAY  # [minute]
    curves = [(predict_transit_times(snapshot["paragenrscalfull"][:4], transit_epoch) - linear) * MINUTES_PER_DAY
              for snapshot in snapshots]
    maximum_minutes = 1.6 * max(np.max(np.abs(measured_minutes) + errors * MINUTES_PER_DAY),
                                np.max(np.abs(curves)))  # [minute]
    output = ROOT / "visuals"
    output.mkdir(parents=True, exist_ok=True)
    paths = []
    phase_labels = animation_phase_labels(snapshots)
    for snapshot, curve, phase_label in zip(snapshots, curves, phase_labels):
        figure, axis = plt.subplots(figsize=(5.8, 4.3), facecolor="white")
        axis.errorbar(transit_epoch, measured_minutes, yerr=errors * MINUTES_PER_DAY,
                      fmt="o", markersize=3.5, color="#465561", label="Simulated transit times")
        axis.plot(transit_epoch, curve, color="#B34735", lw=2, label="PCAT timing model")
        axis.set(xlim=(-1, transit_epoch[-1] + 1), ylim=(-maximum_minutes, maximum_minutes),
                 xlabel="Transit epoch", ylabel="Observed - linear transit time [minute]")
        axis.set_title(phase_label, loc="left", fontfamily="monospace")
        axis.grid(False)
        axis.legend(loc="upper right", framealpha=1, facecolor="white")
        path = output / f"ttv_posterior_{run_tag}_swep{snapshot['cntrswep']:09d}.png"
        path = prefix_visual_filename(path)
        print(f"Writing to {path}...")
        figure.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
        plt.close(figure)
        paths.append(path)
    return paths


def run_example(smoke: bool = False):
    """Fit simulated transit times with PCAT and return evolving model figures."""
    run_tag = utc_microsecond_timestamp()
    manifest_path = ROOT / "data" / f"ttv_posterior_frames_{run_tag}.json"
    if manifest_path.exists() or manifest_path.is_symlink():
        raise FileExistsError(f"Refusing to overwrite TTV frame manifest: {manifest_path}")
    data = simulate_transits()
    sample_count, burn_count = (200, 100) if smoke else (2000, 1000)
    chain, _, state = sample_fixed_chains(
        data, timing_likelihood, None,
        ("epoch", "orbital_period", "ttv_amplitude", "ttv_phase"), ("self",) * 4,
        np.array([0.19, 2.9997, 0.0, -np.pi]),
        np.array([0.21, 3.0003, 10.0 / MINUTES_PER_DAY, np.pi]),
        None, None, None,
        4, sample_count, burn_count,
        pathbase=str(ROOT), typeverb=0, boolmakeplot=False,
        boolmakeplotinit=False, boolmakeplotfram=False, makeanim=False,
        numbframanim=24, return_state=True,
    )
    posterior_path = ROOT / "data" / f"ttv_posterior_{run_tag}.npz"
    posterior_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Writing to {posterior_path}...")
    np.savez_compressed(posterior_path, transit_epoch=data[0], observed_times=data[1],
                        timing_errors=data[2], chain=chain)
    paths = render_ttv_posterior_frames(
        data,
        animation_states(state),
        run_tag,
    )
    if paths:
        from PIL import Image
        animation_path = prefix_visual_filename(ROOT / "visuals" / f"ttv_posterior_{run_tag}.gif")
        images = []
        for path in paths:
            with Image.open(path) as image:
                images.append(image.convert("RGB"))
        print(f"Writing to {animation_path}...")
        images[0].save(animation_path, save_all=True, append_images=images[1:], duration=200, loop=0)
    if len(paths) >= 2:
        record = {"native_frame_paths": [path.name for path in paths],
                  "native_frame_sha256": {path.name: file_sha256(path) for path in paths}}
        print(f"Writing to {manifest_path}...")
        with manifest_path.open('x', encoding='utf-8') as stream:
            json.dump(record, stream, indent=2)
            stream.write('\n')
    return data, chain, paths


def main():
    run_example_cli(run_example, description=__doc__)


if __name__ == "__main__":
    main()