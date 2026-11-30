"""The startup gate: the disk is the source of truth, and the retry happens once.

Nothing here talks to the network. ``weights_gate._download`` is the single place
the module asks for bytes and every test replaces it, which is also how the tests
say "the library reported success" and "the disk says otherwise" independently --
the disagreement that started this whole round.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from animetext_studio.core import hf_cache, weights_gate

REPO = "deepghs/AnimeText_yolo"
VARIANT = "yolo12m_animetext"
NAME = f"{VARIANT}/model.onnx"

COMPLETE = 2 * 1024 * 1024          # over the 1 MiB floor, cheap to write


class _Store:
    """Just enough ModelStore: a root for MANIFEST.json and a vendored variant dir."""

    def __init__(self, root: Path) -> None:
        self.root = root

    def detection_variant_dir(self, variant: str) -> Path:
        return self.root / f"deepghs--AnimeText_yolo--{variant}"


@pytest.fixture()
def cache(monkeypatch, tmp_path):
    """A cache the tests write by hand, and a hub that is always reachable."""
    root = tmp_path / "hub"
    root.mkdir()
    monkeypatch.setenv("HF_HUB_CACHE", str(root))
    monkeypatch.setattr(hf_cache, "hub_reachable", lambda: True)
    return root


def _put(cache: Path, revision: str, name: str, size: int, *,
         incomplete: bool = False) -> Path:
    """Create a file the way the Hub library would: blob, symlink, ref."""
    blob = cache / "blobs" / f"{name.replace('/', '_')}-etag"
    blob.parent.mkdir(parents=True, exist_ok=True)
    blob.write_bytes(b"\0" * size)
    link = cache / f"models--deepghs--AnimeText_yolo" / "snapshots" / revision / name
    link.parent.mkdir(parents=True, exist_ok=True)
    if link.is_symlink() or link.exists():
        link.unlink()
    Path(f"../../blobs/{blob.name}").as_posix()
    link.symlink_to(Path("..", "..", "blobs", blob.name).as_posix())
    if incomplete:
        part = blob.parent / f"{blob.name}.abcdef.incomplete"
        part.write_bytes(b"\0" * (size // 3))
    (cache / "models--deepghs--AnimeText_yolo" / "refs").mkdir(parents=True,
                                                               exist_ok=True)
    (cache / "models--deepghs--AnimeText_yolo" / "refs" / "main").write_text(revision)
    return link


def _calls(monkeypatch, body):
    """Replace the one network call with ``body``, recording how it was asked."""
    seen: list[dict] = []

    def fake(repo_id, filename, token, cache_dir, progress, local_dir=None):
        seen.append({"repo_id": repo_id, "filename": filename, "token": token,
                     "cache_dir": cache_dir, "local_dir": local_dir})
        return body(repo_id, filename, cache_dir, local_dir)

    monkeypatch.setattr(weights_gate, "_download", fake)
    return seen


def test_complete_weights_are_left_alone(cache, monkeypatch):
    _put(cache, "rev1", NAME, COMPLETE)
    seen = _calls(monkeypatch, lambda *a, **k: None)
    report = weights_gate.ensure_weights([VARIANT], offline=False, fetch=True,
                                         token="hf_test")
    assert report.ok and report.summary() == "ready"
    assert report.attempted == [] and seen == []
    assert report.variants_state(VARIANT) == weights_gate.READY


def test_stale_metadata_is_cleaned_before_anything_else(cache):
    """The 44 KB state, in one assertion: belief gone, verdict ``absent``."""
    repo = cache / "models--deepghs--AnimeText_yolo"
    dangling = repo / "snapshots" / "rev1" / NAME
    dangling.parent.mkdir(parents=True)
    dangling.symlink_to("../../blobs/never-written")
    (repo / "refs").mkdir(parents=True, exist_ok=True)   # the fixture wrote refs/main blind
    (repo / "refs" / "main").write_text("rev1")

    report = weights_gate.ensure_weights([VARIANT], offline=False, fetch=False)
    assert not report.ok
    assert len(report.cleaned) == 1
    assert not dangling.exists() and not dangling.is_symlink()
    verdict = report.files[0]
    assert (verdict.state, verdict.where) == (hf_cache.ABSENT, "nowhere")


def test_a_refusing_backend_is_still_believed_by_the_library(cache, monkeypatch):
    """The test that would have caught the original bug.

    ``try_to_load_from_cache`` returns the dangling path; the gate reads the disk
    and disagrees. Patching the library's opinion to anything at all changes
    nothing here, because the gate never asks it.
    """
    link = _put(cache, "rev1", NAME, 0)          # blob exists, holds nothing
    monkeypatch.setattr("huggingface_hub.try_to_load_from_cache",
                        lambda *a, **k: str(link))
    report = weights_gate.ensure_weights([VARIANT], offline=False, fetch=False)
    assert not report.ok
    assert report.files[0].state == hf_cache.STALE
    assert not link.exists(), "the belief was what got removed, not the bytes"


def test_no_token_means_no_attempt_and_says_so(cache, monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.setattr("animetext_studio.core.hf_token.find_token",
                        lambda *a, **k: (None, None))
    seen = _calls(monkeypatch, lambda *a, **k: None)
    report = weights_gate.ensure_weights([VARIANT], offline=False, fetch=True)
    assert report.token is None and report.needs_token == [NAME]
    assert report.attempted == [] and seen == []
    assert "token" in report.human_lines()[0] or report.summary() == "needs-token"
    assert weights_gate.gui_action_for(report)[1] == "token"


def test_offline_is_asked_of_the_network_not_of_the_cache(cache, monkeypatch):
    """A machine with working networking is not told to fetch nothing.

    An empty cache is not evidence of being offline, and treating it as such was
    the bug that made a working machine report the weights as unreachable.
    """
    seen = _calls(monkeypatch, lambda *a, **k: None)
    report = weights_gate.ensure_weights([VARIANT], fetch=True, token="hf_test")
    assert report.offline is False
    assert report.needs_network == [] and seen, "it should have tried"
    monkeypatch.setattr(hf_cache, "hub_reachable", lambda: False)
    report = weights_gate.ensure_weights([VARIANT], fetch=True, token="hf_test")
    assert report.offline is True
    assert report.needs_network == [NAME]
    assert weights_gate.gui_action_for(report) is None


def test_a_download_is_believed_only_after_it_is_on_disk(cache, monkeypatch):
    def honest(repo_id, filename, cache_dir, local_dir):
        return _put(Path(cache_dir), "rev2", filename, COMPLETE)

    seen = _calls(monkeypatch, honest)
    report = weights_gate.ensure_weights([VARIANT], offline=False, fetch=True,
                                         token="hf_test")
    assert report.ok and report.attempted == [NAME]
    assert report.files[0].action == "fetched"
    assert report.files[0].state == hf_cache.COMPLETE
    assert seen[0]["token"] == "hf_test" and seen[0]["cache_dir"] == cache


def test_a_download_reported_successfully_and_lying_is_reported(cache, monkeypatch):
    """The failure the operator lived through: metadata appears, bytes do not."""
    def liar(repo_id, filename, cache_dir, local_dir):
        return _put(Path(cache_dir), "rev2", filename, 8 * 1024, incomplete=True)

    _calls(monkeypatch, liar)
    report = weights_gate.ensure_weights([VARIANT], offline=False, fetch=True,
                                         token="hf_test")
    assert not report.ok and report.failed
    assert "reported success" in report.failed[0]
    assert report.files[0].state == hf_cache.PARTIAL
    assert any(".incomplete" in p.name for p in cache.rglob("*.incomplete")), \
        "the part that did arrive is still there to resume from"


def test_a_refused_token_is_named_as_a_refused_token(cache, monkeypatch):
    class GatedRepoError(Exception):
        response = type("R", (), {"status_code": 403})()

    def boom(*a, **k):
        raise GatedRepoError("You are trying to access a gated repo.")

    _calls(monkeypatch, boom)
    report = weights_gate.ensure_weights([VARIANT], offline=False, fetch=True,
                                         token="hf_wrongkind")
    assert report.denied == [NAME]
    text = " ".join(report.human_lines())
    assert "refused" in text and "hf_wrongkind" in text


def test_a_partial_is_offered_not_deleted(cache, monkeypatch):
    _put(cache, "rev1", NAME, COMPLETE, incomplete=True)
    seen = _calls(monkeypatch, lambda *a, **k: None)
    report = weights_gate.ensure_weights([VARIANT], offline=False, fetch=True,
                                         token="hf_test", finish_partial=False)
    assert report.partial == [NAME] and report.attempted == [] and seen == []
    assert weights_gate.gui_action_for(report)[0] == "finish the download"

    parts = list(cache.rglob("*.incomplete"))
    report = weights_gate.ensure_weights([VARIANT], offline=False, fetch=True,
                                         token="hf_test", finish_partial=True)
    assert report.attempted == [NAME] and len(parts) == len(list(cache.rglob("*.incomplete")))
    assert report.files[0].action == "resumed"


def test_expected_size_beats_a_plausible_file(cache, monkeypatch, tmp_path):
    """A 1 MiB stub used to pass. A manifest says how big the file is."""
    _put(cache, "rev1", NAME, 1024 * 1024)
    (tmp_path / "MANIFEST.json").write_text(
        '{"files": {"' + NAME + '": {"size": ' + str(COMPLETE) + "}}}",
        encoding="utf-8")
    assert weights_gate.expected_sizes([VARIANT], _Store(tmp_path)) == {NAME: COMPLETE}
    seen = _calls(monkeypatch, lambda *a, **k: None)
    report = weights_gate.ensure_weights([VARIANT], store=_Store(tmp_path),
                                         offline=False, fetch=False)
    assert not report.ok and "expected" in " ".join(report.human_lines())
    assert seen == [], "asked for a read, so only told"


def test_bundle_first_and_a_stub_bundle_is_not_fetched_over(cache, monkeypatch, tmp_path):
    store = _Store(tmp_path)
    good = store.detection_variant_dir(VARIANT)
    good.mkdir(parents=True)
    (good / "model.onnx").write_bytes(b"\0" * COMPLETE)
    seen = _calls(monkeypatch, lambda *a, **k: None)
    report = weights_gate.ensure_weights([VARIANT], store=store, offline=False,
                                         fetch=True, token="hf_test")
    assert report.ok and report.files[0].where == "bundle" and seen == []

    # Now make the vendored copy a pointer, and check the gate does not quietly
    # paper over it: the backend would open the vendored file regardless of what
    # else is in the cache, so the operator has to be told where to look.
    (good / "model.onnx").write_text(
        "version https://git-lfs.github.com/spec/v1\noid sha256:" + "0" * 64 + "\n")
    report = weights_gate.ensure_weights([VARIANT], store=store, offline=False,
                                         fetch=True, token="hf_test")
    assert not report.ok and report.broken_bundle == [NAME]
    assert "vendored" in " ".join(report.human_lines())


def test_local_dir_is_used_instead_of_the_cache(cache, monkeypatch, tmp_path):
    models = tmp_path / "models"

    def to_local(repo_id, filename, cache_dir, local_dir):
        assert local_dir == models and cache_dir is None
        dest = Path(local_dir) / REPO.replace("/", "--") / filename
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"\0" * COMPLETE)
        return dest

    seen = _calls(monkeypatch, to_local)
    report = weights_gate.ensure_weights([VARIANT], offline=False, fetch=True,
                                         token="hf_test", local_dir=models)
    assert report.ok, report.human_lines()
    assert seen[0]["local_dir"] == models and seen[0]["cache_dir"] is None


def test_report_is_short_and_names_the_next_step(cache, monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.setattr("animetext_studio.core.hf_token.find_token",
                        lambda *a, **k: (None, None))
    report = weights_gate.ensure_weights([VARIANT], offline=False, fetch=False)
    lines = weights_gate.screen_lines(report)
    assert lines[0].startswith("1 of 1 variants cannot run a job")
    assert any("token" in line for line in lines)
    assert report.as_dict()["summary"] == "needs-token"
