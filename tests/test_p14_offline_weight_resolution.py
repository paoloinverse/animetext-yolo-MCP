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


# -- the seam that actually failed in v0.2.5 ------------------------------------------------------
#
# Finding the file was only half of it. `load()` resolved the cached path, then called imgutils'
# `_open_model(model_name)` with a bare NAME, and the name sent imgutils to its OWN downloader:
# `HEAD …/resolve/main/yolo12m_animetext/model.onnx` -> 401. So `--doctor` correctly reported the
# weights as ready while the engine still failed. `_retry_via_hub` had always registered the path in
# imgutils' `override_files` first; `load()` was the path that forgot.

def _cache_only_engine(monkeypatch, tmp_path, yolo):
    """A `DetectionEngine` for a cache-only install: no bundle, no token, and a Hub that raises."""
    import threading, sys, types
    from pathlib import Path
    from animetext_studio.engines.detection import DetectionEngine

    cache = tmp_path / "hub"
    snap = cache / "models--deepghs--AnimeText_yolo" / "snapshots" / SHA / "yolo12m_animetext"
    snap.mkdir(parents=True)
    (snap / "model.onnx").write_bytes(b"\x00" * (3 << 20))

    monkeypatch.setenv("HF_HUB_CACHE", str(cache))
    for var in ("HF_HOME", "HF_TOKEN", "HUGGINGFACE_HUB_TOKEN"):
        monkeypatch.delenv(var, raising=False)

    def boom(**kwargs):
        raise HubWasCalled(kwargs.get("filename", "?"))

    hub = types.ModuleType("huggingface_hub")
    hub.hf_hub_download = boom
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)

    engine = DetectionEngine.__new__(DetectionEngine)          # no network, no real backend setup
    engine._lock = threading.RLock()
    engine._loaded = set()
    engine._state = None
    engine._detail = ""
    engine._store = types.SimpleNamespace(detection_file=lambda n, f: None, offline=False)
    engine._repo_id = REPO
    engine._token = lambda: None
    engine._ensure_yolo = lambda: yolo
    engine._measure_room = lambda path: None
    engine._note_session_providers = lambda *a, **k: None
    return engine, Path(snap / "model.onnx")


def _fake_imgutils():
    """`_open_model(name)` honours `override_files` and otherwise resolves the name itself."""
    import types

    table: dict = {}

    def open_model(name):
        if (str(name), "model.onnx") in table:
            return object()
        raise RuntimeError("imgutils resolved the model name against the Hub itself")

    return types.SimpleNamespace(_open_model=open_model, override_files=table)


def test_load_tells_imgutils_which_file_to_open(monkeypatch, tmp_path):
    engine, weights = _cache_only_engine(monkeypatch, tmp_path, _fake_imgutils())
    engine.load("yolo12m_animetext")                            # would raise HubWasCalled otherwise
    assert "yolo12m_animetext" in engine._loaded                # loaded, with the Hub never called


def test_the_resolved_path_is_registered_before_the_session_opens(monkeypatch, tmp_path):
    yolo = _fake_imgutils()
    engine, weights = _cache_only_engine(monkeypatch, tmp_path, yolo)
    engine.load("yolo12m_animetext")
    assert yolo.override_files[("yolo12m_animetext", "model.onnx")] == weights


def test_an_unregistered_path_reproduces_the_401_shape(monkeypatch, tmp_path):
    """The same engine with the registration removed fails the way the report says it did.

    Without this the suite would pass for the wrong reason: a cached file is only useful if imgutils
    is told to open it rather than resolve the name.
    """
    from animetext_studio.engines.detection import DetectionEngine

    yolo = _fake_imgutils()
    engine, _weights = _cache_only_engine(monkeypatch, tmp_path, yolo)
    monkeypatch.setattr(DetectionEngine, "_register_local", staticmethod(lambda *a, **k: None))
    with pytest.raises(Exception) as excinfo:
        engine.load("yolo12m_animetext")
    assert "open session" in str(excinfo.value) or "Hub itself" in str(excinfo.value.__cause__ or "")
