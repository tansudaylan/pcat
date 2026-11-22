"""Run a small PCAT fit to the public HST image of SDSS J0946+1006."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.wcs import WCS
import astropy.units as u


PROPOSAL_ROOT = Path(__file__).resolve().parent
REPOSITORY_ROOT = PROPOSAL_ROOT.parents[3]
for source_path in ("pcat", "tdpy", "chalcedon"):
    sys.path.insert(0, str(REPOSITORY_ROOT / source_path))

from pcat.main import sample


DATA_PATH = PROPOSAL_ROOT / "data/hst_sdssj0946+1006/ia1l83pnq_flt.fits"
OUTPUT_ROOT = PROPOSAL_ROOT / "data/pcat_runs"
RUN_NAME = "hst_sdssj0946_f160w_outer_ring_nohost_20261114"
FIGURE_PATH = PROPOSAL_ROOT / "figures/hst_sdssj0946_f160w_pcat.png"
SUMMARY_PATH = PROPOSAL_ROOT / "data/hst_sdssj0946+1006/pcat_run_summary.json"
NUMBER_SIDE = 32
MODEL_PIXEL_SCALE = 0.13  # [arcsec pixel^-1], native PCAT WFC3/IR scale
NUMBER_SWEEPS = 600
NUMBER_BURN = 200
NUMBER_SAMPLES = 400


def sha256_file(file_path: Path) -> str:
    digest = hashlib.sha256()
    with file_path.open("rb") as file_object:
        for block in iter(lambda: file_object.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def prepare_cutout() -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    if not DATA_PATH.is_file():
        raise FileNotFoundError(f"HST input is missing: {DATA_PATH}")
    print(f"Reading from {DATA_PATH}...")
    with fits.open(DATA_PATH, memmap=False) as hdus:
        header = hdus[0].header
        if (header.get("TARGNAME", "").strip() != "SDSSJ0946+1006"
                or header.get("FILTER") != "F160W"):
            raise ValueError("The FITS file is not the expected SDSS J0946+1006 F160W exposure")
        exposure_time = float(header["EXPTIME"])  # [s]
        science_rate = np.asarray(hdus["SCI"].data, dtype=float)  # [electron s^-1 pixel^-1]
        error_rate = np.asarray(hdus["ERR"].data, dtype=float)  # [electron s^-1 pixel^-1]
        quality = np.asarray(hdus["DQ"].data)
        image_wcs = WCS(hdus["SCI"].header)
        target = SkyCoord(header["RA_TARG"] * u.deg, header["DEC_TARG"] * u.deg)
        center_x, center_y = image_wcs.world_to_pixel(target)
        center_x = int(round(float(center_x)))
        center_y = int(round(float(center_y)))
        half_side = NUMBER_SIDE // 2
        row_start, row_stop = center_y - half_side, center_y + half_side
        col_start, col_stop = center_x - half_side, center_x + half_side
        if min(row_start, col_start) < 0 or max(row_stop, col_stop) > science_rate.shape[0]:
            raise ValueError("The target-centered crop extends beyond the calibrated exposure")
        image = science_rate[row_start:row_stop, col_start:col_stop] * exposure_time
        sigma = error_rate[row_start:row_stop, col_start:col_stop] * exposure_time
        bad_pixels = quality[row_start:row_stop, col_start:col_stop] != 0
        bad_pixels |= ~np.isfinite(image) | ~np.isfinite(sigma) | (sigma <= 0.0)
        variance = sigma**2  # [electron^2 pixel^-2]
        variance[bad_pixels] = np.nan
        cd_matrix = np.asarray([
            [hdus["SCI"].header["CD1_1"], hdus["SCI"].header["CD1_2"]],
            [hdus["SCI"].header["CD2_1"], hdus["SCI"].header["CD2_2"]],
        ])
        pixel_scale = float(np.sqrt(abs(np.linalg.det(cd_matrix))) * 3600.0)  # [arcsec pixel^-1]

    coordinate = np.arange(NUMBER_SIDE) - (NUMBER_SIDE - 1) / 2.0
    x_grid, y_grid = np.meshgrid(coordinate * pixel_scale, coordinate * pixel_scale)
    radius = np.hypot(x_grid, y_grid)  # [arcsec]
    bad_pixels |= (radius < 0.55) | (radius > 1.8)
    variance[bad_pixels] = np.nan
    valid = np.isfinite(variance)
    if np.count_nonzero(valid) < 300:
        raise ValueError("Too few valid pixels remain in the selected Einstein-ring annulus")
    return image, variance, bad_pixels, pixel_scale, exposure_time


def hst_gaussian_log_likelihood(gdat, strgmodl: str, model_counts: np.ndarray) -> np.ndarray:
    """Use the calibrated FLT uncertainty while retaining negative sky fluctuations."""
    observed = np.asarray(gdat.cntpdata, dtype=float)
    model = np.asarray(model_counts, dtype=float)
    variance = np.asarray(gdat.hst_variance, dtype=float)
    valid = np.isfinite(observed) & np.isfinite(model) & np.isfinite(variance) & (variance > 0.0)
    if not np.any(valid):
        raise ValueError("The HST cutout contains no valid likelihood pixels")
    residual = observed[valid] - model[valid]
    log_likelihood = -0.5 * np.sum(residual**2 / variance[valid] + np.log(2.0 * np.pi * variance[valid]))
    return np.asarray([log_likelihood])


def save_fit_figure(
    observed: np.ndarray,
    variance: np.ndarray,
    bad_pixels: np.ndarray,
    model: np.ndarray,
    pixel_scale: float,
    exposure_time: float,
) -> None:
    observed_rate = observed / exposure_time  # [electron s^-1 pixel^-1]
    model_rate = model / exposure_time  # [electron s^-1 pixel^-1]
    sigma_rate = np.sqrt(variance) / exposure_time  # [electron s^-1 pixel^-1]
    residual = (observed_rate - model_rate) / sigma_rate
    residual[bad_pixels] = np.nan
    displayed_observed = np.ma.array(observed_rate, mask=bad_pixels)
    displayed_model = np.ma.array(model_rate, mask=bad_pixels)
    color_map = plt.get_cmap("gray").copy()
    color_map.set_bad("lightgray")
    low, high = np.nanpercentile(observed_rate[~bad_pixels], [1.0, 99.7])
    extent = (
        -NUMBER_SIDE * pixel_scale / 2.0,
        NUMBER_SIDE * pixel_scale / 2.0,
        -NUMBER_SIDE * pixel_scale / 2.0,
        NUMBER_SIDE * pixel_scale / 2.0,
    )
    figure, axes = plt.subplots(1, 3, figsize=(12.0, 4.1), constrained_layout=True)
    for axis, image, title in zip(
        axes[:2], (displayed_observed, displayed_model), ("HST observation", "PCAT median model")
    ):
        artist = axis.imshow(
            image, origin="lower", extent=extent, cmap=color_map,
            vmin=low, vmax=high, interpolation="nearest",
        )
        axis.set_title(title)
        axis.set_xlabel("Offset [arcsec]")
        axis.set_ylabel("Offset [arcsec]")
        axis.grid(False)
        figure.colorbar(artist, ax=axis, label=r"Count rate [e$^{-}$ s$^{-1}$ pixel$^{-1}$]")
    residual_image = axes[2].imshow(
        residual, origin="lower", extent=extent, cmap="coolwarm",
        vmin=-5.0, vmax=5.0, interpolation="nearest",
    )
    axes[2].set_title("Standardized residual")
    axes[2].set_xlabel("Offset [arcsec]")
    axes[2].set_ylabel("Offset [arcsec]")
    axes[2].grid(False)
    figure.colorbar(residual_image, ax=axes[2], label=r"Residual [$\sigma$]")
    FIGURE_PATH.parent.mkdir(parents=True, exist_ok=True)
    print(f"Writing to {FIGURE_PATH}...")
    figure.savefig(FIGURE_PATH, dpi=300, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    image, variance, bad_pixels, pixel_scale, exposure_time = prepare_cutout()
    run_directory = OUTPUT_ROOT / RUN_NAME
    if run_directory.exists():
        raise FileExistsError(f"Refusing to overwrite existing PCAT output: {run_directory}")
    input_directory = run_directory / "data/inpt"
    input_directory.mkdir(parents=True, exist_ok=True)
    input_path = input_directory / "sbrt.fits"
    brightness = image / (exposure_time * MODEL_PIXEL_SCALE**2)  # [electron s^-1 arcsec^-2]
    print(f"Writing to {input_path}...")
    fits.PrimaryHDU(brightness[None, :, :, None]).writeto(input_path, overwrite=False)
    likelihood_variance = variance.reshape(1, -1, 1)  # [electron^2 pixel^-2]
    half_width = NUMBER_SIDE * MODEL_PIXEL_SCALE / 2.0  # [arcsec]
    configuration = {
        "typeexpr": "HST_WFC3_IR",
        "typeelem": ["lens"],
        "typedata": "inpt",
        "strgexprsbrt": "sbrt.fits",
        "typeexpo": "cons",
        "strgexpo": exposure_time,
        "numbsidecart": NUMBER_SIDE,
        "numbpixl": NUMBER_SIDE**2,
        "numbpixlcart": NUMBER_SIDE**2,
        "maxmgangdata": half_width,
        "retr_llik": hst_gaussian_log_likelihood,
        "dictglob": {"hst_variance": likelihood_variance},
        "dictfitt": {
            "typeemishost": "none",
            "boollenshost": False,
            "boolemishost": False,
            "indxsersfgrd": [],
        },
        "strgcnfg": RUN_NAME,
        "pathbase": str(OUTPUT_ROOT),
        "inittype": "rand",
        "truenumbelempop0": 0,
        "numbelempop0": 0,
        "fittminmnumbelempop0": 0,
        "fittmaxmnumbelempop0": 0,
        "numbswep": NUMBER_SWEEPS,
        "numbburn": NUMBER_BURN,
        "numbsamp": NUMBER_SAMPLES,
        "numbswepplot": 100,
        "probtran": 0.0,
        "probspmr": 0.0,
        "boolmakeplot": False,
        "boolmakeplotinit": False,
        "boolmakeplotfram": False,
        "boolmakeplotfinlpost": False,
        "makeanim": False,
        "typeseed": 20261114,
        "typeverb": 0,
    }
    print(f"Writing to {run_directory}...")
    posterior = sample(**configuration)
    models = np.asarray(posterior.listpostcntpmodl, dtype=float)
    if models.ndim != 4 or models.shape[0] == 0:
        raise ValueError("PCAT did not retain lens-image model maps")
    model = np.median(models, axis=0).reshape(NUMBER_SIDE, NUMBER_SIDE)
    save_fit_figure(image, variance, bad_pixels, model, pixel_scale, exposure_time)
    summary = {
        "target": "SDSS J0946+1006",
        "program": "HST GO-11202",
        "dataset": "ia1l83pnq_flt.fits",
        "filter": "F160W",
        "detector_exposure_s": exposure_time,
        "cutout_shape": list(image.shape),
        "measured_pixel_scale_arcsec_per_pixel": pixel_scale,
        "model_pixel_scale_arcsec_per_pixel": MODEL_PIXEL_SCALE,
        "excluded_pixel_fraction": float(np.mean(bad_pixels)),
        "input_sha256": sha256_file(DATA_PATH),
        "likelihood": "independent-pixel Gaussian using the calibrated ERR plane",
        "model": "native PCAT single-source HST lens model fitted only at radii 0.55-1.8 arcsec; no subhalos fitted",
        "sweeps": NUMBER_SWEEPS,
        "burn_sweeps": NUMBER_BURN,
        "retained_model_maps": int(models.shape[0]),
        "interpretation": "pipeline demonstration only; the foreground core, inner ring, and other pixels are excluded; no convergence or subhalo constraint claimed",
    }
    SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    print(f"Writing to {SUMMARY_PATH}...")
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Figure: {FIGURE_PATH}")


if __name__ == "__main__":
    main()