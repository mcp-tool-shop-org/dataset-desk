"""Exercise real record, scan, review, and drafter boundaries without model downloads."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from PIL import Image
import pytest

from dataset_desk import desk, description_gate
from dataset_desk.assets import project_asset, sha256_file
from dataset_desk.errors import DeskError
from dataset_desk.siblings import SiblingIndex


@pytest.mark.parametrize("value", ["../other.png", "C:/outside.png", "/outside.png", "C:relative.png"])
def test_record_boundaries(tmp_path, value):
    project = tmp_path / "project"
    (project / "records").mkdir(parents=True)
    row = {"asset_path": value}
    (project / "records" / "image.json").write_text(json.dumps(row))
    with pytest.raises(DeskError):
        desk.enumerate_project_images(str(project), include_record_assets=True)
    with pytest.raises(DeskError):
        description_gate.draft_flagged_records(str(project), {"flagged": [row]}, object())
    result = subprocess.run([sys.executable, "-m", "dataset_desk", "scan", "--project", str(project),
                             "--out", str(tmp_path / "out")], capture_output=True, text=True, timeout=15)
    assert result.returncode == 1 and "INPUT_BAD_ARGUMENT" in result.stderr, result.stderr


def test_links_are_refused(tmp_path):
    folder = tmp_path / "images"
    folder.mkdir()
    link = tmp_path / "alias"
    link.symlink_to(folder, target_is_directory=True)
    with pytest.raises(DeskError):
        project_asset(str(tmp_path), "alias/file.png")


def test_digest_reuse_and_change(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    project = tmp_path / "project"
    folder = project / "outputs" / "wave"
    folder.mkdir(parents=True)
    path = folder / "frame.png"
    from PIL.PngImagePlugin import PngInfo

    metadata = PngInfo()
    metadata.add_text("prompt", json.dumps({"1": {"class_type": "CLIPTextEncode", "inputs": {"text": "gold"}}}))
    Image.new("RGB", (32, 32), "gold").save(path, pnginfo=metadata)
    path.with_suffix(".txt").write_text("caption")
    sidecar_items, _ = desk.scan(str(project), out=str(tmp_path / "reports"), sidecars=True)
    assert sidecar_items[0].record["prompt"] == "gold"
    items, _ = desk.scan(str(project), out=str(tmp_path / "reports"))
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    assert items[0].sha256 == digest
    assert desk._collect_folder_image_shas(str(project)) == {digest}
    assert sha256_file(str(path)) == digest
    assert (tmp_path / "cache" / "dataset-desk" / "digests.sqlite").is_file()
    Image.new("RGB", (64, 64), "navy").save(path)
    assert sha256_file(str(path)) != digest
    monkeypatch.setenv("XDG_CACHE_HOME", str(path))
    assert sha256_file(str(path)) == hashlib.sha256(path.read_bytes()).hexdigest()


def test_sibling_ranking_and_cached_results():
    names = ["a/target", "a/missing", "a/z", "a/y", "b/other"]
    pool = [{"asset_path": p, "dhash": "0"} for p in names]
    index = SiblingIndex(pool, {p: [1.0, 0.0] for p in names if p != "a/missing"})
    chosen = index.select("a/target")
    assert chosen == ["a/y", "a/z", "a/missing"]
    chosen.clear()
    assert len(index.select("a/target")) == 3
    assert index.select("a/target", k_min=4)[-1] == "b/other"
    assert index.select("b/other")[0] == "a/target"


def test_release_order_and_pins():
    source = Path(".github/workflows/release.yml").read_text(encoding="utf-8")
    for line in source.splitlines():
        if "uses:" in line:
            pin = line.split("@")[1].split()[0]
            assert len(pin) == 40 and int(pin, 16)
    assert "GH_REPO: ${{ github.repository }}" in source
    assert "skip-existing: true" in source
    steps = ["uv run pytest", "uv run pip-audit --strict", "cosign sign-blob", "attest-build-provenance",
             "gh release upload", "needs: [build, sign]", "pypa/gh-action-pypi-publish", "gh release edit"]
    positions = [source.index(step) for step in steps]
    assert positions == sorted(positions)
