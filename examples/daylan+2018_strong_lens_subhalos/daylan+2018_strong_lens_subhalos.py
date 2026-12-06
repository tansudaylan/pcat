#!/usr/bin/env python3
"""Run PCAT on a Daylan et al. (2018)-inspired mock strong lens."""

from __future__ import annotations

from tdpy.verbosity import print

import argparse
from datetime import datetime, timezone
from tdpy.cli import add_plot_arguments, add_smoke_argument
import sys
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

OUTPUT_ROOT = Path(__file__).resolve().parent


def build_configuration(one_subhalo: bool = False, smoke: bool = False,
                        typefileplot: str = "png") -> dict[str, object]:
    """Set up the simulated UVIS lens and variable- or fixed-size catalog fit."""
    number_subhalos = 3 if smoke else 25
    return {
        "typeexpr": "HST_WFC3_UVIS",
        "typeelem": ["lens"],
        "numbsidecart": 40 if smoke else 100,
        "truenumbelempop0": number_subhalos,
        "fittminmnumbelempop0": 1,
        "fittmaxmnumbelempop0": 1 if one_subhalo else (4 if smoke else 100),
        "numbelempop0": 1 if one_subhalo else (2 if smoke else 25),
        "inittype": "refr",
        "typeseed": 2018,
        "typeseedelem": 25,
        "numbswep": 200 if smoke else 20_000,
        "numbsamp": 40 if smoke else 1_000,
        "numbswepplot": 10 if smoke else 2_000,
        "boolmakeplotfinlpost": True,
        "makeanim": True,
        "probtran": 0.7,
        "probspmr": 0.0 if one_subhalo else 0.5,
        "strgcnfg": "daylan2018_one_subhalo" if one_subhalo else "daylan2018_catalog",
        "typefileplot": typefileplot,
    }


def run_reproduction(one_subhalo: bool = False, smoke: bool = False,
                     typefileplot: str = "png", fresh: bool = False) -> None:
    """Generate PCAT image, model, residual, and catalog figures."""
    from pcat.demo import run_pipeline_demo

    configuration = build_configuration(one_subhalo, smoke, typefileplot)
    output_root = OUTPUT_ROOT / str(configuration["strgcnfg"])
    if fresh and (output_root.exists() or output_root.is_symlink()):
        if output_root.is_symlink() or not output_root.is_dir():
            raise ValueError(f"Existing output must be a directory: {output_root}")
        history = OUTPUT_ROOT / "data" / "run_history"
        archive = history / f"{datetime.now(timezone.utc):%Y%m%d_%H%M%S}_{uuid4().hex}"
        archive.mkdir(parents=True, exist_ok=False)
        destination = archive / output_root.name
        print(f"Reading from {output_root}...")
        print(f"Writing to {destination}...")
        output_root.rename(destination)
    covariance_dir = output_root / "visuals/post/finl/varbscal/cova"
    print(f"Writing to {covariance_dir}...")
    covariance_dir.mkdir(parents=True, exist_ok=True)
    run_pipeline_demo(
        output_root,
        **configuration,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_smoke_argument(parser, help="Run a short pipeline check.")
    parser.add_argument("--fresh", action="store_true", help="Archive the previous output before a fresh run.")
    parser.add_argument("--one-subhalo", action="store_true", help="Fit one subhalo instead of a variable catalog.")
    add_plot_arguments(parser)
    arguments = parser.parse_args()
    run_reproduction(
        arguments.one_subhalo,
        arguments.smoke,
        arguments.typefileplot,
        arguments.fresh,
    )


if __name__ == "__main__":
    main()