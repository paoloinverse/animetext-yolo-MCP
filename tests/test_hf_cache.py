"""The cache is inspected on disk, because huggingface_hub's belief survives a failed download.

An operator's machine held 44 KB where 80 MB belonged: refs and a snapshot directory, no bytes.
Everything that asked the library was told the model was present. These tests fabricate each shape
that can result from a refused or interrupted download and check what we say about it, and what a
repair removes. (Decision D111.)
"""
import os
from pathlib import Path

import pytest

from animetext_studio.core import hf_cache as hfc

REPO = "deepghs/AnimeText_yolo"
NAME = "yolo12m_animetext/model.onnx"


@pytest.fixture
def cache(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path))
    root = tmp_path / "models--deepghs--AnimeText_yolo"
    (root / "refs").mkdir(parents=True)
    (root / "refs" / "main").write_text("a180c191bfdb9f0e31b57e7de567e7b6bac50f84")
    snap = root / "snapshots" / "a180c191bfdb9f0e31b57e7de567e7b6bac50f84" / "yolo12m_animetext"
    snap.mkdir(parents=True)
    (root / "blobs").mkdir()
    return {"root": root, "snap": snap, "blobs": root / "blobs"}


def link_onto(cache, blob, size_label="etag123"):
    """Point a snapshot entry at a blob, the way huggingface_hub does.

    Its links are relative paths computed against the link's own directory, so a file nested in a
    subdirectory needs more ``..`` than a file at the top. Hardcoding two of them would test the
    fixture rather than the reader.
    """
    link = cache["snap"] / "model.onnx"
    blob_path = cache["blobs"] / size_label
    os.symlink(os.path.relpath(blob_path, link.parent), link)
    if blob is not None:
        blob_path.write_bytes(blob)
    return link


class TestReadingTheDiskNotTheLibrary:
    def test_real_bytes_read_as_complete(self, cache):
        link_onto(cache, b"\x00" * (hfc.MIN_MODEL_BYTES + 10))
        state = hfc.inspect_file(REPO, NAME)
        assert state.state == hfc.COMPLETE and state.usable
        assert f"{hfc.MIN_MODEL_BYTES + 10:,}" in state.describe()

    def test_a_dangling_symlink_is_stale_metadata_not_a_model(self, cache):
        """Their exact state: a snapshot entry whose blob is simply not there."""
        link_onto(cache, None)
        state = hfc.inspect_file(REPO, NAME)
        assert state.state == hfc.STALE
        assert "no bytes are there" in state.describe()

    def test_an_lfs_pointer_is_called_one(self, cache):
        link_onto(cache, b"version https://git-lfs.github.com/spec/v1\noid sha256:a\nsize 80709725\n")
        state = hfc.inspect_file(REPO, NAME)
        assert state.state == hfc.STALE and state.pointer
        assert "Git LFS pointer" in state.describe()

    def test_a_partial_download_is_reported_as_resumable(self, cache):
        # Named by the blob's etag, as huggingface_hub names them - not by the filename.
        (cache["blobs"] / "etag123.deadbeef.incomplete").write_bytes(b"\x00" * 5000)
        state = hfc.inspect_file(REPO, NAME)
        assert state.state == hfc.PARTIAL
        assert 5000 in [size for _, size in state.incomplete + state.repo_incomplete]
        assert "waiting to be finished" in state.describe()

    def test_a_partial_is_attributed_when_the_etag_is_known(self, cache):
        link_onto(cache, None)                     # gives us the etag: etag123
        (cache["blobs"] / "etag123.cafe.incomplete").write_bytes(b"\x00" * 700)
        (cache["blobs"] / "other999.beef.incomplete").write_bytes(b"\x00" * 10)
        state = hfc.inspect_file(REPO, NAME)
        assert [s for _, s in state.incomplete] == [700]     # only this file's own partial

    def test_a_no_exist_marker_alone_is_a_belief_not_a_fact(self, cache):
        marker = cache["root"] / ".no_exist" / "a180c191bfdb9f0e31b57e7de567e7b6bac50f84"
        (marker / "yolo12m_animetext").mkdir(parents=True)   # markers mirror the filename path
        (marker / "yolo12m_animetext" / "model.onnx").write_text("")
        state = hfc.inspect_file(REPO, NAME)
        assert state.state == hfc.STALE and state.markers

    def test_a_repo_never_heard_of_is_absent_not_broken(self, tmp_path, monkeypatch):
        monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path))
        assert hfc.inspect_file(REPO, NAME).state == hfc.ABSENT

    def test_the_library_being_happy_changes_nothing(self, cache, monkeypatch):
        """The point of the module: our verdict comes from the disk, not from huggingface_hub."""
        import huggingface_hub
        monkeypatch.setattr(huggingface_hub, "try_to_load_from_cache",
                            lambda *a, **k: str(cache["blobs"] / "etag123"))
        link_onto(cache, None)                       # nothing behind the link
        assert hfc.inspect_file(REPO, NAME).state == hfc.STALE


class TestRepair:
    def test_stale_metadata_is_removed_so_a_retry_starts_clean(self, cache):
        link = link_onto(cache, b"version https://git-lfs.github.com/spec/v1\n")
        blob = cache["blobs"] / "etag123"
        removed = hfc.clean_stale([hfc.inspect_file(REPO, NAME)], apply=True)
        assert link in removed and blob in removed
        assert not link.is_symlink() and not blob.exists()
        assert hfc.inspect_file(REPO, NAME).state == hfc.ABSENT   # a retry now really downloads

    def test_a_dry_run_removes_nothing(self, cache):
        link = link_onto(cache, None)
        hfc.clean_stale([hfc.inspect_file(REPO, NAME)], apply=False)
        assert link.is_symlink()

    def test_complete_weights_are_never_touched(self, cache):
        link = link_onto(cache, b"\x00" * (hfc.MIN_MODEL_BYTES + 1))
        blob = cache["blobs"] / "etag123"
        assert hfc.clean_stale([hfc.inspect_file(REPO, NAME)], apply=True) == []
        assert link.is_symlink() and blob.exists()

    def test_a_partial_is_offered_not_deleted(self, cache):
        part = cache["blobs"] / "etag123.cafe.incomplete"
        part.write_bytes(b"\x00" * 4096)
        state = hfc.inspect_file(REPO, NAME)
        assert state.state == hfc.PARTIAL
        hfc.clean_stale([state], apply=True)
        assert part.exists(), "a half-downloaded model is worth finishing, not discarding"
