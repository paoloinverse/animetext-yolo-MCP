"""Weights that are on disk get used, whatever paperwork the cache is missing.

Reported from a real run: OCR loaded from cache while detection refused with `HF_AUTH_REQUIRED` in
the same process, and the terminal showed why -- the Hub *listing* came first (`tree/main?recursive`),
which is how imgutils populates a cache. Such a cache holds the snapshot symlink and all 80 MB of
content, and none of the revision metadata `hf_hub_download` consults, so even `local_files_only`
reports a miss, the next attempt reaches the network, and the gated repo answers 401 for a file that
is sitting right there. Detection's seam now asks the filesystem first, the way `--doctor` does.

The Hub is faked in one direction only: these tests pass when it is NOT contacted.
"""

from __future__ import annotations

import os
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = "deepghs/AnimeText_yolo"
SHA = "a180c191bfdb9f0e31b57e7de567e7b6bac50f84"


class HubWasCalled(Exception):
    """Raised by the fake when the code goes online where it should not have needed to."""


@pytest.fixture()
def cache(tmp_path, monkeypatch):
    """A Hub cache as imgutils writes one: content and symlinks, no refs/, no metadata."""
    root = tmp_path / "hub"
    repo = root / f"models--{REPO.replace('/', '--')}"
    blob_dir = root / "blobs" / "ef"
    blob_dir.mkdir(parents=True)
    blob = blob_dir / ("ef" + "0" * 62)
    blob.write_bytes(b"\x00" * (3 << 20))                 # above the weight-file floor

    snap = repo / "snapshots" / SHA / "yolo12m_animetext"
    snap.mkdir(parents=True)
    os.symlink(os.path.relpath(blob, snap), snap / "model.onnx")
    (snap / "threshold.json").write_text('{"threshold": 0.7}', encoding="utf-8")   # tiny on purpose
    assert not (repo / "refs").exists()                    # the whole point of the fixture

    monkeypatch.setenv("HF_HUB_CACHE", str(root))
    for var in ("HF_TOKEN", "HUGGINGFACE_HUB_TOKEN", "HF_HOME"):
        monkeypatch.delenv(var, raising=False)

    calls: list[dict] = []

    def fake(**kwargs):
        calls.append(kwargs)
        raise HubWasCalled(kwargs.get("filename", "?"))

    module = types.ModuleType("huggingface_hub")
    module.hf_hub_download = fake
    monkeypatch.setitem(sys.modules, "huggingface_hub", module)
    return SimpleNamespace(root=root, repo=repo, snap=snap, calls=calls, blob=blob)


def _download(repo_id: str, filename: str, token=None):
    from animetext_studio.engines.detection import _hf_download
    return _hf_download(repo_id, filename, token=token)


def test_model_onnx_without_revision_metadata_is_served_from_disk(cache):
    """The reported failure: bytes on disk, no refs/, no token -- and the answer is the file."""
    path = Path(_download(REPO, "yolo12m_animetext/model.onnx"))
    assert path.is_file() and path.stat().st_size > (1 << 20)
    assert cache.calls == [], "the hub was contacted for a file that was already here"


def test_the_snapshot_name_is_kept_not_the_anonymous_blob(cache):
    """A loader may read the filename; the snapshot entry says `model.onnx`, the blob does not."""
    assert Path(_download(REPO, "yolo12m_animetext/model.onnx")).name == "model.onnx"


def test_a_small_sidecar_is_not_rejected_for_being_small(cache):
    """The weight-file floor belongs to weights: a 19-byte threshold.json is complete."""
    body = Path(_download(REPO, "yolo12m_animetext/threshold.json")).read_text(encoding="utf-8")
    assert body.startswith('{"threshold"')
    assert cache.calls == []


def test_a_git_lfs_pointer_is_never_handed_over(cache):
    """The other half of the rule: bytes are not enough, they have to be the file.

    A pointer-shaped `model.onnx` must fall through to the hub -- where a refusal at least names the
    credential -- rather than be opened and produce an onnxruntime protobuf error.
    """
    bad = cache.repo / "snapshots" / ("f" * 40) / "yolo12m_animetext"
    bad.mkdir(parents=True)
    (bad / "model.onnx").write_bytes(
        b"version https://git-lfs.github.com/spec/v1\noid sha256:aa\nsize 80709725\n")
    (cache.snap / "model.onnx").unlink()                 # leave only the pointer as a candidate
    with pytest.raises(HubWasCalled):
        _download(REPO, "yolo12m_animetext/model.onnx")


def test_an_absent_file_still_goes_to_the_hub(cache):
    """Every first run is this case; refusing offline there would break installation."""
    with pytest.raises(HubWasCalled):
        _download(REPO, "yolo12l_animetext/model.onnx")
