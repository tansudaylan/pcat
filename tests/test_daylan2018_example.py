import importlib.util
from pathlib import Path

import pytest


EXAMPLE_SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "examples" / "daylan+2018_strong_lens_subhalos"
    / "daylan+2018_strong_lens_subhalos.py"
)
specification = importlib.util.spec_from_file_location("daylan2018_example", EXAMPLE_SCRIPT)
example = importlib.util.module_from_spec(specification)
specification.loader.exec_module(example)


def test_lens_configurations_share_the_mock_and_change_catalog_prior(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(example, "OUTPUT_ROOT", tmp_path)
    monkeypatch.setattr("pcat.demo.run_pipeline_demo", lambda root, **cfg: calls.append((root, cfg)))

    example.run_reproduction(smoke=True)
    example.run_reproduction(one_subhalo=True, smoke=True, typefileplot="pdf")

    catalog_root, catalog = calls[0]
    fixed_root, fixed = calls[1]
    assert catalog_root != fixed_root
    assert catalog["typeexpr"] == "HST_WFC3_UVIS"
    assert catalog["typeelem"] == ["lens"]
    assert catalog["truenumbelempop0"] == fixed["truenumbelempop0"] == 3
    assert catalog["typeseed"] == fixed["typeseed"]
    assert catalog["fittmaxmnumbelempop0"] > 1
    assert fixed["fittminmnumbelempop0"] == fixed["fittmaxmnumbelempop0"] == 1
    assert fixed["typefileplot"] == "pdf"
    assert (fixed_root / "visuals/post/finl/varbscal/cova").is_dir()


def test_fresh_run_archives_existing_outputs(monkeypatch, tmp_path):
    monkeypatch.setattr(example, "OUTPUT_ROOT", tmp_path)
    monkeypatch.setattr("pcat.demo.run_pipeline_demo", lambda root, **cfg: None)
    output = tmp_path / "daylan2018_catalog"
    old_file = output / "data" / "posterior.bin"
    old_file.parent.mkdir(parents=True)
    old_file.write_bytes(b"previous posterior")

    example.run_reproduction(smoke=True, fresh=True)

    archived = list((tmp_path / "data" / "run_history").glob("*/daylan2018_catalog/data/posterior.bin"))
    assert len(archived) == 1
    assert archived[0].read_bytes() == b"previous posterior"
    assert (output / "visuals/post/finl/varbscal/cova").is_dir()


def test_repeated_fresh_runs_keep_distinct_archives(monkeypatch, tmp_path):
    monkeypatch.setattr(example, "OUTPUT_ROOT", tmp_path)
    monkeypatch.setattr("pcat.demo.run_pipeline_demo", lambda root, **cfg: None)
    output = tmp_path / "daylan2018_catalog"
    output.mkdir()
    (output / "result").write_bytes(b"first")
    example.run_reproduction(smoke=True, fresh=True)
    (output / "result").write_bytes(b"second")
    example.run_reproduction(smoke=True, fresh=True)
    archived = list((tmp_path / "data" / "run_history").glob("*/daylan2018_catalog/result"))
    assert len(archived) == 2
    assert {item.read_bytes() for item in archived} == {b"first", b"second"}


def test_fresh_run_preserves_old_output_if_sampler_fails(monkeypatch, tmp_path):
    monkeypatch.setattr(example, "OUTPUT_ROOT", tmp_path)
    output = tmp_path / "daylan2018_catalog"
    output.mkdir()
    (output / "result").write_bytes(b"previous")

    def fail_sampler(root, **configuration):
        raise RuntimeError("sampling failed")

    monkeypatch.setattr("pcat.demo.run_pipeline_demo", fail_sampler)
    with pytest.raises(RuntimeError, match="sampling failed"):
        example.run_reproduction(smoke=True, fresh=True)
    archived = list((tmp_path / "data" / "run_history").glob("*/daylan2018_catalog/result"))
    assert len(archived) == 1
    assert archived[0].read_bytes() == b"previous"


@pytest.mark.parametrize("existing", ["file", "symlink", "broken_symlink"])
def test_fresh_run_rejects_non_directory_output(monkeypatch, tmp_path, existing):
    monkeypatch.setattr(example, "OUTPUT_ROOT", tmp_path)
    monkeypatch.setattr("pcat.demo.run_pipeline_demo", lambda root, **cfg: pytest.fail("sampler ran"))
    output = tmp_path / "daylan2018_catalog"
    if existing == "file":
        output.write_bytes(b"existing file")
    else:
        destination = tmp_path / "target"
        if existing == "symlink":
            destination.mkdir()
        output.symlink_to(destination, target_is_directory=True)
    with pytest.raises(ValueError, match="must be a directory"):
        example.run_reproduction(smoke=True, fresh=True)
    assert output.is_symlink() if existing != "file" else output.read_bytes() == b"existing file"
    assert not (tmp_path / "data" / "run_history").exists()