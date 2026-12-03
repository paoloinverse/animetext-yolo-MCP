"""The doctor's answer to "would this run without a network?" — per engine, from the disk.

That question cost two debugging rounds because nothing in the app answered it: a gated repo answers
401 for weights that are on disk whenever a seam trusts the hub's metadata over the bytes, and the
resulting error could not distinguish "get a token" from "copy the files". These tests fabricate each
state — bundle, cache-only-with-no-metadata, absent with and without a token, offline mode — and assert
which source is named and which severity it earns.

The cache fixtures are deliberately *missing* `refs/`: that is the shape imgutils' own downloader
leaves behind, and the whole reason the check reads the tree instead of asking huggingface_hub.
"""

from __future__ import annotations

import os

import pytest

from animetext_studio.core import doctor
from animetext_studio.core.config import AppConfig
from animetext_studio.core.model_store import ModelStore
from animetext_studio.core.types import DETECTION_REPO, ErrorCode, OCR_REPO

VARIANT = "yolo12m_animetext"


def _ctx(tmp_path, *, offline=False, token=None):
    cfg = AppConfig.default()
    cfg.detection.model = VARIANT
    store = ModelStore(tmp_path / "bundle", offline=offline)
    return doctor.Context(config=cfg, probes=doctor.Probes(), store=store, hf_token=token)


def _empty_cache(tmp_path, monkeypatch):
    root = tmp_path / "hub"
    root.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("HF_HUB_CACHE", str(root))
    for var in ("HF_HOME", "HF_TOKEN", "HUGGINGFACE_HUB_TOKEN"):
        monkeypatch.delenv(var, raising=False)
    return root


def _put_in_cache(root, repo_id, filename, *, size=3 << 20, revision="a" * 40, sha_dir=None):
    """Write a file the way a downloader does it: blob + snapshot symlink, no refs/, no metadata."""
    from pathlib import Path
    repo = root / f"models--{repo_id.replace('/', '--')}"
    blob_dir = root / "blobs" / "00"
    blob_dir.mkdir(parents=True, exist_ok=True)
    body = b"\x00" * size if filename.endswith(".onnx") or filename.endswith(".safetensors") else b'{"threshold": 0.7}'
    blob = blob_dir / (f"{len(body):x}" + "-" + filename.replace("/", "_"))
    blob.write_bytes(body)
    snap = repo / "snapshots" / (sha_dir or revision) / (os.path.dirname(filename) or "")
    snap.mkdir(parents=True, exist_ok=True)
    link = snap / os.path.basename(filename)
    if not link.exists():
        os.symlink(os.path.relpath(blob, snap), link)
    return link


def _finding(findings, name):
    return next(f for f in findings if f.check == name)


# -- detection --------------------------------------------------------------------------------

def test_complete_bundle_is_named_as_the_source(tmp_path, monkeypatch):
    _empty_cache(tmp_path, monkeypatch)
    ctx = _ctx(tmp_path)
    weights = ctx.store.detection_variant_dir(VARIANT) / "model.onnx"
    weights.parent.mkdir(parents=True, exist_ok=True)
    weights.write_bytes(b"\x00" * (3 << 20))

    f = _finding(doctor.check_offline_run(ctx), "weights run")
    assert f.severity == doctor.OK and "bundle" in f.detail and "no token" in f.detail
    assert f.data["source"] == "bundle"


def test_cache_only_install_with_no_metadata_still_counts_as_offline_ready(tmp_path, monkeypatch):
    """The reported situation: bytes in the Hub cache, no refs/, nothing bundled."""
    root = _empty_cache(tmp_path, monkeypatch)
    ctx = _ctx(tmp_path)
    assert not ctx.store.exists                          # a cache-only install (`exists` is a property)
    _put_in_cache(root, DETECTION_REPO, f"{VARIANT}/model.onnx")

    f = _finding(doctor.check_offline_run(ctx), "weights run")
    assert f.severity == doctor.OK, f.detail
    assert "Hub cache" in f.detail and "no socket" in f.detail
    assert f.data["source"] == "hub-cache" and f.data["bytes"] > (1 << 20)


def test_absent_and_no_token_says_which_repair_it_is(tmp_path, monkeypatch):
    """A token or a copy: the doctor must name one, because the 401 could not."""
    _empty_cache(tmp_path, monkeypatch)
    f = _finding(doctor.check_offline_run(_ctx(tmp_path)), "weights run")
    assert f.severity == doctor.WARN
    assert f.code is ErrorCode.HF_AUTH_REQUIRED
    assert "hf_" in (f.hint or "") and "fetch_models.py" in (f.hint or "")


def test_absent_with_a_token_is_ok_because_it_can_actually_fetch(tmp_path, monkeypatch):
    _empty_cache(tmp_path, monkeypatch)
    f = _finding(doctor.check_offline_run(_ctx(tmp_path, token="hf_fictional")), "weights run")
    assert f.severity == doctor.OK and "a token is held" in f.detail


def test_offline_mode_with_nothing_on_disk_is_a_failure_not_a_warning(tmp_path, monkeypatch):
    """`paths.offline` forbids fetching, so an absent file means the door is shut."""
    _empty_cache(tmp_path, monkeypatch)
    f = _finding(doctor.check_offline_run(_ctx(tmp_path, offline=True)), "weights run")
    assert f.severity == doctor.FAIL and f.code is ErrorCode.MODEL_NOT_FOUND
    assert "paths.offline" in f.detail


# -- ocr ---------------------------------------------------------------------------------------

def test_ocr_is_checked_against_its_pinned_revision_not_any_commit(tmp_path, monkeypatch):
    """A cache holding another commit of the same repo is not this model."""
    root = _empty_cache(tmp_path, monkeypatch)
    ctx = _ctx(tmp_path)
    for name in ("model.safetensors", "config.json"):
        _put_in_cache(root, OCR_REPO, name, sha_dir="d" * 40)      # a different commit entirely

    f = _finding(doctor.check_offline_run(ctx), "ocr run")
    assert "fetch" in f.detail.lower(), f.detail
    assert "different commit" in f.detail, f.detail          # named as the reason, not just "missing"


def test_ocr_from_the_bundle_needs_no_cache_at_all(tmp_path, monkeypatch):
    _empty_cache(tmp_path, monkeypatch)
    ctx = _ctx(tmp_path)
    snap = ctx.store.ocr_dir()
    snap.mkdir(parents=True, exist_ok=True)
    # `has_ocr_snapshot` means the whole documented snapshot, so write the list it asks for.
    wanted = ModelStore(tmp_path / "other").missing_ocr_files() or ["config.json", "model.safetensors"]
    for name in wanted:
        (snap / name).write_bytes(b"\x00" * 512)

    f = _finding(doctor.check_offline_run(ctx), "ocr run")
    assert f.severity == doctor.OK and "bundle" in f.detail


def test_ocr_at_the_pinned_revision_is_offline_ready(tmp_path, monkeypatch):
    """The positive case for the pin: same repo, right commit -> this model is here."""
    from animetext_studio.core.types import OCR_REVISION
    root = _empty_cache(tmp_path, monkeypatch)
    ctx = _ctx(tmp_path)
    for name in ("model.safetensors", "config.json"):
        _put_in_cache(root, OCR_REPO, name, sha_dir=OCR_REVISION)

    f = _finding(doctor.check_offline_run(ctx), "ocr run")
    assert f.severity == doctor.OK and OCR_REVISION[:12] in f.detail, f.detail
