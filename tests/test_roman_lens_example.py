import importlib.util
from pathlib import Path

import matplotlib.image as mpimg
import matplotlib.pyplot as plt


EXAMPLE_SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "examples"
    / "roman_strong_lens_perturber_catalog"
    / "roman_strong_lens_perturber_catalog.py"
)
SPECIFICATION = importlib.util.spec_from_file_location(
    "pcat_roman_strong_lens_perturber_catalog", EXAMPLE_SCRIPT
)
example = importlib.util.module_from_spec(SPECIFICATION)
SPECIFICATION.loader.exec_module(example)


def test_roman_strong_lens_perturber_catalog_example_runs_pipeline(tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("TDPY_VERBOSITY", "1")
    monkeypatch.setitem(plt.rcParams, 'text.usetex', False)
    output_path = tmp_path / "pcat_roman_strong_lens_perturber_catalog.png"

    summary = example.run_example(output_path, number_lenses=20)

    print(f"Reading from {output_path}...")
    image = mpimg.imread(output_path)
    assert image.shape[0] > 100
    assert image.shape[1] > 100
    assert image[..., :3].min() < 0.8
    assert summary["number_lenses"] == 20
    assert summary["number_injected"] == 10
    output = capsys.readouterr().out
    assert f"Reading from {output_path}..." in output
    assert f"Writing to {output_path}..." in output
