#!/usr/bin/env python
"""Run all PCAT example scripts and generate figure outputs in each example folder."""

from __future__ import annotations

from tdpy.verbosity import print
from tdpy.paths import utc_random_run_tag

import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from PIL import Image

ROOT = Path(__file__).resolve().parent

PIPELINE_EXAMPLES = [
    (
        ROOT / "gaussian_mixture_catalog" / "gaussian_mixture_catalog.py",
        (),
        ROOT / "gaussian_mixture_catalog" / "gaussian_mixture_catalog",
        "gaussian_mixture_catalog",
        True,
        True,
    ),
    (
        ROOT / "chandra_point_source_catalog" / "chandra_point_source_catalog.py",
        (),
        ROOT / "chandra_point_source_catalog" / "chandra_point_source_catalog",
        "chandra_point_source_catalog",
        True,
        True,
    ),
    (
        ROOT / "daylan+2017_fermi_point_sources" / "daylan+2017_fermi_point_sources.py",
        ("--smoke",),
        ROOT / "daylan+2017_fermi_point_sources" / "pcat_runs" / "daylan2017_mock",
        "daylan2017_mock",
        True,
        True,
    ),
    (
        ROOT / "daylan+2018_strong_lens_subhalos" / "daylan+2018_strong_lens_subhalos.py",
        ("--smoke", "--fresh"),
        ROOT / "daylan+2018_strong_lens_subhalos" / "daylan2018_catalog",
        "daylan2018_catalog",
        True,
        True,
    ),
    (
        ROOT / "simulated_hst_strong_lens" / "simulated_hst_strong_lens.py",
        (),
        ROOT / "simulated_hst_strong_lens",
        "simulated_hst_strong_lens",
        True,
        True,
    ),
    (
        ROOT / "portillo+2017_crowded_sdss_m2" / "portillo+2017_crowded_sdss_m2.py",
        (),
        ROOT / "portillo+2017_crowded_sdss_m2" / "pcat_runs" / "portillo2017_sdss_m2",
        "portillo2017_sdss_m2",
        True,
        True,
    ),
    (
        ROOT / "feder+2020_multiband_sdss_deblending" / "feder+2020_multiband_sdss_deblending.py",
        (),
        ROOT / "feder+2020_multiband_sdss_deblending" / "pcat_runs" / "feder2020_multiband_sdss",
        "feder2020_multiband_sdss",
        True,
        True,
    ),
    (
        ROOT / "butler+2022_spire_sz_component_separation" / "butler+2022_spire_sz_component_separation.py",
        (),
        ROOT / "butler+2022_spire_sz_component_separation" / "pcat_runs" / "butler2022_spire_sz",
        "butler2022_spire_sz",
        True,
        True,
    ),
    (
        ROOT / "feder+2023_point_diffuse_spire" / "feder+2023_point_diffuse_spire.py",
        (),
        ROOT / "feder+2023_point_diffuse_spire" / "pcat_runs" / "feder2023_point_diffuse_spire",
        "feder2023_point_diffuse_spire",
        True,
        True,
    ),
    (
        ROOT / "hall+2026_herschel_dsfg_multiplicity" / "hall+2026_herschel_dsfg_multiplicity.py",
        (),
        ROOT / "hall+2026_herschel_dsfg_multiplicity" / "pcat_runs" / "hall2026_dsfg_multiplicity",
        "hall2026_dsfg_multiplicity",
        True,
        True,
    ),
    (
        ROOT / "variable_number_stellar_flares" / "variable_number_stellar_flares.py",
        (),
        ROOT / "variable_number_stellar_flares",
        "variable_number_stellar_flares",
        False,
        True,
    ),
    (
        ROOT / "variable_number_stellar_spots" / "variable_number_stellar_spots.py",
        (),
        ROOT / "variable_number_stellar_spots",
        "variable_number_stellar_spots",
        False,
        True,
    ),
    (
        ROOT / "voigt_spectral_line_catalog" / "voigt_spectral_line_catalog.py",
        ("--smoke",),
        ROOT / "voigt_spectral_line_catalog" / "pcat_runs" / "voigt_nomi",
        "voigt_nomi",
        False,
        True,
    ),
    (
        ROOT / "proposal_state_animation" / "proposal_state_animation.py",
        (),
        ROOT / "proposal_state_animation",
        "proposal_state_animation",
        False,
        True,
    ),
]

COLLAGE_EXAMPLES = (
    (ROOT / "unbinned_gaussian_mixture" / "unbinned_gaussian_mixture.py", ()),
    (ROOT / "roman_strong_lens_perturber_catalog" / "roman_strong_lens_perturber_catalog.py",
     ("--posterior-frames",)),
    (ROOT / "variable_number_exoplanets_radial_velocity" / "variable_number_exoplanets_radial_velocity.py",
     ()),
    (ROOT / "transit_timing_variations" / "transit_timing_variations.py", ()),
    (ROOT / "jwst_miri_ngc7027_line_catalog" / "jwst_miri_ngc7027_line_catalog.py",
     ("--numbswep", "400")),
)

UTILITY_EXAMPLES = [
    (
        ROOT / "image_forward_model" / "image_forward_model.py",
        ROOT / "image_forward_model" / "visuals" / "pcat_image_forward_model.png",
    ),
    (
        ROOT / "catalog_association_completeness_purity" / "catalog_association_completeness_purity.py",
        ROOT / "catalog_association_completeness_purity" / "visuals" / "pcat_catalog_association_completeness_purity.png",
    ),
    (
        ROOT / "roman_strong_lens_perturber_catalog" / "roman_strong_lens_perturber_catalog.py",
        ROOT / "roman_strong_lens_perturber_catalog" / "visuals" / "pcat_roman_strong_lens_perturber_catalog.png",
    ),
    (
        ROOT / "proposal_profiling" / "proposal_profiling.py",
        ROOT / "proposal_profiling" / "visuals" / "pcat_proposal_time_per_sweep.png",
    ),
    (
        ROOT / "sampler_comparison_emcee_dynesty" / "sampler_comparison_emcee_dynesty.py",
        ROOT / "sampler_comparison_emcee_dynesty" / "visuals" / "pcat_sampler_comparison_efficiency.png",
    ),
    (
        ROOT / "burn_in_strategies" / "burn_in_strategies.py",
        ROOT / "burn_in_strategies" / "visuals" / "pcat_burn_in_performance_comparison.png",
    ),
    (
        ROOT / "kl_divergence_gaussian" / "kl_divergence_gaussian.py",
        ROOT / "kl_divergence_gaussian" / "visuals" / "pcat_kl_divergence_gaussian.png",
    ),
    (
        ROOT / "mejiro_roman_strong_lens" / "mejiro_roman_strong_lens.py",
        ROOT / "mejiro_roman_strong_lens" / "visuals" / "pcat_mejiro_roman_lens_image_fit.png",
    ),
    (
        ROOT / "mismodeling_flare_catalog" / "mismodeling_flare_catalog.py",
        ROOT / "mismodeling_flare_catalog" / "visuals" / "pcat_mismodeling_catalog_size.png",
    ),
]


def verify_pipeline_outputs(
    output_root: Path, run_name: str, require_initial: bool = True, require_multiframe: bool = True
) -> None:
    """Require static posterior products and at least one genuine animation."""
    visual_root = output_root / "visuals"
    phases = {
        "posterior frames": list((visual_root / "post" / "fram").rglob("*.png")),
        "final plots": list((visual_root / "post" / "finl").rglob("*.png")),
        "animations": list((visual_root / "post" / "anim").rglob("*.gif")),
    }
    if require_initial:
        phases["initial plots"] = list((visual_root / "init").rglob("*.png"))
    missing = [name for name, paths in phases.items() if not paths]
    if missing:
        raise RuntimeError(f"{run_name} did not produce: {', '.join(missing)}")
    if len(phases["posterior frames"]) < 2:
        raise RuntimeError(f"{run_name} produced fewer than two posterior frames")
    proposal_animation = visual_root / "post" / "anim" / "pcat_proposal_activity.gif"
    if not proposal_animation.is_file():
        raise RuntimeError(f"{run_name} did not produce proposal activity animation")
    print(f"Reading from {proposal_animation}...")
    with Image.open(proposal_animation) as animation:
        if animation.n_frames < 2:
            raise RuntimeError(f"{run_name} proposal activity animation has fewer than two frames")
    if require_multiframe:
        for animation_path in phases["animations"]:
            print(f"Reading from {animation_path}...")
            with Image.open(animation_path) as animation:
                if animation.n_frames > 1:
                    break
        else:
            raise RuntimeError(f"{run_name} did not produce a multi-frame animation")


def run_script(script: Path, arguments: tuple[str, ...] = ()) -> None:
    """Execute an example in an isolated interpreter."""
    print(f"\n=== Running {script.relative_to(ROOT)} ===")
    subprocess.run([sys.executable, str(script), *arguments], cwd=ROOT.parent, check=True)


def main() -> None:
    repo_root = ROOT.parent
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    from pcat.plotting import make_posterior_animation_collage

    collage_path = ROOT / f"pcat_posterior_samples_{utc_random_run_tag()}.gif"
    fixed_outputs = [collage_path]
    for script, arguments, output_root, run_name, _, _ in PIPELINE_EXAMPLES:
        if script.name != 'voigt_spectral_line_catalog.py':
            fixed_outputs.extend((output_root / "data" / "outp" / run_name, output_root / "visuals"))
            if '--fresh' in arguments:
                fixed_outputs.append(output_root)
    fixed_outputs.extend(output_path for script, output_path in UTILITY_EXAMPLES
                         if script.name != 'mejiro_roman_strong_lens.py')
    for output_path in fixed_outputs:
        if output_path.exists() or output_path.is_symlink():
            raise FileExistsError(f"Refusing to overwrite existing example output: {output_path}")

    for script, arguments, output_root, run_name, require_initial, require_multiframe in PIPELINE_EXAMPLES:
        if script.name == 'voigt_spectral_line_catalog.py':
            run_name = f'{run_name}_{datetime.now(timezone.utc):%Y%m%d_%H%M%S}_{uuid4().hex[:8]}'
            output_root = output_root.parent / run_name
            arguments = (*arguments, '--run-name', run_name)
        run_script(script, arguments)
        verify_pipeline_outputs(
            output_root,
            run_name,
            require_initial=require_initial,
            require_multiframe=require_multiframe,
        )

    for script, arguments in COLLAGE_EXAMPLES:
        run_script(script, arguments)

    with TemporaryDirectory(prefix='pcat-collage-', dir=ROOT) as temporary_directory:
        temporary_path = Path(temporary_directory) / collage_path.name
        make_posterior_animation_collage(output_path=temporary_path, examples_root=ROOT)
        print(f"Writing to {collage_path}...")
        os.link(temporary_path, collage_path)

    for script, output_path in UTILITY_EXAMPLES:
        if script.name == 'mejiro_roman_strong_lens.py':
            pattern = 'mejiro_roman_lens_*/pcat_mejiro_roman_lens_image_fit_*.png'
            previous = set(output_path.parent.glob(pattern))
            run_script(script)
            generated = {path for path in output_path.parent.glob(pattern) if path.is_file()} - previous
            if not generated:
                raise RuntimeError(f"{script.name} did not produce a new Mejiro image fit")
            continue
        run_script(script)
        if not output_path.is_file():
            raise RuntimeError(f"{script.name} did not produce {output_path}")


if __name__ == "__main__":
    main()
