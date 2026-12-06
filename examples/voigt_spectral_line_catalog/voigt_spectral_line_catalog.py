#!/usr/bin/env python3
"""Configure PCAT detection of simulated spectral sources with Voigt profiles."""

import argparse
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import numpy as np

from pcat import sampling
from pcat.spectral import LINE_PROFILE_PARAMETERS, gaussian_lsf_kernel, spectral_profile_parameters
from tdpy.angles import arcseconds_to_radians
from tdpy.verbosity import print

SPECTRAL_EXAMPLE_PROFILES = tuple(profile for profile in LINE_PROFILE_PARAMETERS if profile != "edis")


def build_configurations(spectral_profile="voig", lsftype="none",
                         lsfresolvingpower=3000.0, lsfkernel_sigma=1.0, edisintp=None):
    """Return simulated spectral configurations for a selected line and LSF profile."""
    if spectral_profile == "edis" and edisintp is None:
        raise ValueError("The 'edis' profile requires an instrument response callable via edisintp")
    parameter_scales = {
        "flux": 5.0e-4, "elin": 5.0e-4, "sigm": 2.0e-3, "gamm": 2.0e-3,
        "frac": 2.0e-2, "skew": 2.0e-2,
    }
    parameter_bounds = {"flux": (0.2, 10.0)}
    if "frac" in spectral_profile_parameters(spectral_profile):
        parameter_bounds["frac"] = (0.0, 1.0)
    if "skew" in spectral_profile_parameters(spectral_profile):
        parameter_bounds["skew"] = (-10.0, 10.0)
    common = {
        "typeexpr": "fire",
        "spectype": [spectral_profile],
        "lsftype": lsftype,
        "dictfitt": {"typeelem": ["lghtlinevoig"], "spectype": [spectral_profile]},
        "strgexpo": 1.0e4,
        "spatdisttype": ["line"],
        "typeelem": ["lghtlinevoig"],
        "boolmakeplotinit": True,
        "maxmgangdata": arcseconds_to_radians(100.0),  # [rad]
        "numbsidecart": 1,
        "anlytype": "spec",
        "numbelempop0reg0": 20,
        "probtran": 0.7,
        "probspmr": 0.4,
        "typeseed": 0,
        "typeseedelem": 17,
        "inittype": "rand",
        "numbproc": 4,
        "numbframanim": 24,
        "numbswep": 200000,
        "numbburn": 60000,
        "numbsamp": 20000,
        "numbswepplot": 10000,
        "makeanim": True,
        "boolcheckconv": True,
        "numbsampconvmin": 3000,
        "numbsampconvcheck": 500,
        "numbsampconveffc": 500.0,
        "maxmconvrhat": 1.01,
        "numbconvpass": 2,
        "stdvpropelemfire": [parameter_scales[name] for name in spectral_profile_parameters(spectral_profile)],
        # a flux floor above half the fainter line keeps one line from being fit as two partial lines
        "limtparaelem": parameter_bounds,
        "booladaptstdp": True,
        "boolburntmpr": True,
        "factburntmpr": 0.8,
    }
    if spectral_profile == "edis":
        common["edisintp"] = edisintp
    names = ["nomi", "s2nrhigh"]
    variations = {name: {} for name in names}
    variations["s2nrhigh"]["strgexpo"] = 1.0e5
    if lsftype == "gaus":
        common["lsfresolvingpower"] = lsfresolvingpower
    elif lsftype == "tabu":
        common["lsfkernel"] = gaussian_lsf_kernel(lsfkernel_sigma)
    elif lsftype != "none":
        raise ValueError("lsftype must be 'none', 'gaus', or 'tabu'")
    return common, variations, names


def run_voigt_profile_detection(configuration="nomi", smoke=False, spectral_profile="voig",
                                lsftype="none", lsfresolvingpower=3000.0,
                                lsfkernel_sigma=1.0, edisintp=None, *, run_name=None):
    """Run a simulated line-catalog fit with the selected profile and instrument LSF."""
    common, variations, _ = build_configurations(
        spectral_profile, lsftype, lsfresolvingpower, lsfkernel_sigma, edisintp,
    )
    common.update(variations[configuration])
    run_prefix = f"voigt_{configuration}"
    if spectral_profile != "voig" or lsftype != "none":
        run_prefix += f"_{spectral_profile}_{lsftype}"
    if run_name is None:
        run_name = f"{run_prefix}_{datetime.now(timezone.utc):%Y%m%d_%H%M%S}_{uuid4().hex[:8]}"
    if not isinstance(run_name, str) or Path(run_name).name != run_name or run_name in ('', '.', '..'):
        raise ValueError('run_name must be a nonempty directory name')
    common.update(
        strgcnfg=run_name,
        pathbase=str(Path(__file__).parent),
        truenumbelempop0=2,
        fittminmnumbelempop0=1,
        fittmaxmnumbelempop0=4,
        dicttrue={"typeelem": ["lghtlinevoig"], "spectype": ["voig"]},
        dictfitt={"typeelem": ["lghtlinevoig"], "spectype": [spectral_profile]},
    )
    if smoke:
        common.update(
            numbswep=120000,
            numbburn=60000,
            numbsamp=4000,
            boolcheckconv=False,
            numbswepplot=10000,
            boolmakeplotfram=True,
            boolmakeplotfinlpost=True,
            makeanim=True,
            booldiag=False,
            typeverb=0,
        )
    run_root = Path(__file__).parent / "pcat_runs" / common["strgcnfg"]
    run_root.mkdir(parents=True, exist_ok=False)
    print(f"Writing to {run_root}...")
    return sampling.sample(**common)


def run_background_only_spectrum(output_directory, *, seed=0):
    """Fit a reproducible synthetic null spectrum; do not call concurrently in threads."""
    from pcat.main import readfile, retr_pathrun

    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)) or not 0 <= seed < 2**32:
        raise ValueError('seed must be an integer in the NumPy seed range')
    output_directory = Path(output_directory)
    output_directory.mkdir(parents=True, exist_ok=False)
    model = {"typeelem": ["lghtlinevoig"], "spectype": ["voig"],
             "sbrtbacknorm": [np.full((16, 1, 1), 1000.)], "listnamediff": ["back0000"]}
    fitted_model = {"typeelem": ["lghtlinevoig"], "spectype": ["voig"],
                    "sbrtbacknorm": [np.full((16, 1, 1), 1000.)], "listnamediff": ["back0000"]}
    random_state = np.random.get_state()
    try:
        np.random.seed(int(seed))
        sampling.sample(
            typeexpr="fire", spectype=["voig"], strgexpo=1.0e5, spatdisttype=["line"],
            typeelem=["lghtlinevoig"], maxmgangdata=arcseconds_to_radians(100.0), numbsidecart=1,
            binsenerfull=np.linspace(1.8e5, 1.82e5, 17),
            anlytype="spec", probtran=0.7, probspmr=0.0, typeseed=int(seed), inittype="refr",
            truenumbelempop0=0, fittminmnumbelempop0=0, fittmaxmnumbelempop0=3,
            dicttrue=model, dictfitt=fitted_model,
            condcatl_coordinate_names=("elin",), condcatl_distance_maximum=0.1,
            numbswep=1000, numbburn=300, numbsamp=400, boolmakeplot=False, boolmakeplotinit=False,
            makeanim=False, booldiag=False, typeverb=0, pathbase=str(output_directory), strgcnfg="null_spectral_lines",
        )
    finally:
        np.random.set_state(random_state)
    return readfile(str(Path(retr_pathrun(str(output_directory), "null_spectral_lines")) / "data" / "outp"
                        / "null_spectral_lines" / "gdatfinlpost"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--configuration", choices=("nomi", "s2nrhigh"), default="nomi")
    parser.add_argument("--profile", choices=SPECTRAL_EXAMPLE_PROFILES, default="voig",
                        help="Intrinsic line profile; response-dependent edis is configured via Python.")
    parser.add_argument("--lsftype", choices=("none", "gaus", "tabu"), default="none")
    parser.add_argument("--lsf-resolving-power", type=float, default=3000.0)
    parser.add_argument("--lsf-kernel-sigma", type=float, default=1.0)
    parser.add_argument("--run-name", help="Use a new, previously unused run directory name.")
    parser.add_argument(
        "--smoke", action="store_true", help="Run a short visualization smoke test."
    )
    arguments = parser.parse_args()
    run_voigt_profile_detection(
        arguments.configuration,
        smoke=arguments.smoke,
        spectral_profile=arguments.profile,
        lsftype=arguments.lsftype,
        lsfresolvingpower=arguments.lsf_resolving_power,
        lsfkernel_sigma=arguments.lsf_kernel_sigma,
        run_name=arguments.run_name,
    )


if __name__ == "__main__":
    main()
