"""P11 — the credential round: a token from the wrong website, and what the app says about it.

Found by the operator running the published repository: a GitHub fine-grained PAT
(`github_pat_…`, made at github.com/settings/personal-access-tokens) was pasted into
`--hf-token`, and huggingface.co answered 401 — eight times, over most of a minute, with no
message anywhere. Three separate faults are held here:

* **D106** nothing in the app said what kind of token it wanted, so "token" meant "the token I
  already had";
* **D107** a refusal on the imgutils path is retried by that library and never reaches our error
  handling, so the user watched HTTP logs instead of reading a sentence;
* **D108** a token typed into the panel after startup updated the engine but not the backend
  object the engine had already built — a token that was set, reported as set, and not used.

No test here uses a real credential of any kind, and none touches the network: the pre-flight is
tested against a stand-in HTTP session that answers 401, 200, or not at all.
"""
from __future__ import annotations

import io
import json
import os
import sys
from contextlib import redirect_stderr, redirect_stdout

import pytest

from animetext_studio.__main__ import main
from animetext_studio.core import model_store
from animetext_studio.core.model_store import (
    GITHUB_TOKEN_URL, HF_TOKEN_URL, describe_hf_token,
)
from animetext_studio.core.types import ErrorCode, StudioError
from animetext_studio.engines import detection as det

#: The real discovery, for the one test that wants it back: a developer's own $HF_TOKEN or
#: ./HF_token.txt must not decide what these tests assert, and must not be read by them either.
_REAL_DISCOVER = model_store.discover_hf_token

#: Every fake below carries dashes on purpose. A real token is one unbroken run of
#: alphanumerics, and `test_p8_qa.py::test_no_secret_travels_in_the_tree` fails the suite on
#: anything in the tree that matches a live credential — including a fake one. These have to read
#: as fake to a machine as well as to a person.
GITHUB = "github_pat_NOT-A-TOKEN-00000000"
GITHUB_SHORT = "ghp_NOT-A-TOKEN-0000"
HF_SHAPED = "hf_NOT-A-TOKEN-0000000000"
LEGACY = "0123456789abcdef" * 3          # a plausible token with no prefix at all


# ---------------------------------------------------------------------------
# D106 — naming the credential
# ---------------------------------------------------------------------------

class TestTokenShape:
    @pytest.mark.parametrize("token", ["", None, "   "])
    def test_absent_is_not_a_complaint(self, token):
        """No token is normal: $HF_TOKEN and a token file are both first-class sources."""
        assert describe_hf_token(token) == {"kind": "absent", "usable": True, "message": ""}

    @pytest.mark.parametrize("token", ["hf_abc", "api_org_abc", "api_abc"])
    def test_the_hugging_face_forms_are_accepted(self, token):
        assert describe_hf_token(token)["kind"] == "huggingface"
        assert describe_hf_token(token)["usable"] is True

    @pytest.mark.parametrize("token", [
        GITHUB, GITHUB_SHORT, "gho_x", "ghu_x", "ghs_x", "ghr_x",
        "GITHUB_PAT_x",                                   # case is not a defence
    ])
    def test_githubs_own_prefixes_are_refused(self, token):
        shape = describe_hf_token(token)
        assert shape["kind"] == "github" and shape["usable"] is False

    def test_unknown_is_a_warning_not_a_refusal(self):
        """Legacy HF tokens carry no prefix; our guess is not worth stopping a run over."""
        shape = describe_hf_token(LEGACY)
        assert shape["kind"] == "unknown" and shape["usable"] is True
        assert shape["message"]

    def test_every_message_tells_you_what_the_right_thing_is(self):
        """The point of the guard is the advice, not the refusal."""
        for token in (GITHUB, LEGACY):
            message = describe_hf_token(token)["message"]
            assert "hf_" in message, message
            assert HF_TOKEN_URL in message, message
            assert "huggingface.co/deepghs/AnimeText_yolo" in message, message
        assert GITHUB_TOKEN_URL in describe_hf_token(GITHUB)["message"]

    @pytest.mark.parametrize("token", [GITHUB, GITHUB_SHORT, LEGACY, HF_SHAPED])
    def test_no_message_ever_contains_the_token(self, token):
        assert token not in describe_hf_token(token)["message"]


# ---------------------------------------------------------------------------
# D106 — the doors
# ---------------------------------------------------------------------------

class TestCliRefusesBeforeDispatch:
    def run(self, argv):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = main(argv)
        return code, out.getvalue(), err.getvalue()

    def test_a_github_token_stops_the_command(self):
        code, out, err = self.run(["--hf-token", GITHUB, "--model-status"])
        assert code == 2, (code, err)
        assert out == "", "the refused command still did its work"
        payload = json.loads(err)
        assert payload["error"]["code"] == "INVALID_ARGUMENT"
        assert "GitHub token" in payload["error"]["message"]
        assert HF_TOKEN_URL in payload["error"]["message"]

    def test_the_short_github_prefix_is_refused_too(self):
        code, _, err = self.run(["--hf-token", GITHUB_SHORT, "--model-status"])
        assert code == 2 and "GitHub token" in err

    def test_an_unfamiliar_token_warns_and_carries_on(self):
        code, out, err = self.run(["--hf-token", LEGACY, "--model-status"])
        assert code == 0, err
        assert err.startswith("warning:")
        assert json.loads(out)                     # the command really ran

    def test_a_token_shaped_token_is_silent(self):
        code, _, err = self.run(["--hf-token", HF_SHAPED, "--model-status"])
        assert code == 0 and err == ""

    def test_no_token_is_silent(self):
        code, _, err = self.run(["--model-status"])
        assert code == 0 and "warning" not in err


# ---------------------------------------------------------------------------
# D107 — one request, answered in our code where it can be said out loud
# ---------------------------------------------------------------------------

class FakeResponse:
    def __init__(self, status):
        self.status_code = status


class FakeSession:
    """Counts requests, answers with a fixed status or raises."""

    def __init__(self, status=None, error=None):
        self.status, self.error, self.calls = status, error, 0

    def head(self, url, headers=None, follow_redirects=False, timeout=None):
        self.calls += 1
        if self.error is not None:
            raise self.error
        return FakeResponse(self.status)


@pytest.fixture(autouse=True)
def quiet_environment(monkeypatch):
    """No cached verdicts, and no token this machine happens to have lying around."""
    det._preflight.clear()
    monkeypatch.delenv("HF_TOKEN", raising=False)
    quiet = lambda explicit=None: (explicit or None)          # noqa: E731
    monkeypatch.setattr(det, "discover_hf_token", quiet)
    monkeypatch.setattr(model_store, "discover_hf_token", quiet)
    yield
    det._preflight.clear()


@pytest.fixture
def hub(monkeypatch):
    """Install a stand-in Hub session; returns a factory that sets the answer."""
    holder = {}

    def install(status=None, error=None):
        session = FakeSession(status, error)
        holder["session"] = session
        import huggingface_hub
        monkeypatch.setattr(huggingface_hub, "get_session", lambda: session)
        return session

    return install


class TestPreflight:
    def test_a_refusal_raises_once_and_says_what_a_token_is(self, hub):
        session = hub(status=401)
        with pytest.raises(StudioError) as caught:
            det._preflight_hub("deepghs/AnimeText_yolo", "yolo12m_animetext/model.onnx",
                               HF_SHAPED)
        error = caught.value
        assert error.code is ErrorCode.HF_AUTH_REQUIRED
        assert "gated" in error.message and "hf_" in error.message
        assert HF_TOKEN_URL in error.message
        assert any(HF_TOKEN_URL in step for step in error.details["steps"])

    def test_a_github_token_reaching_the_hub_is_named_as_one(self, hub):
        hub(status=401)
        with pytest.raises(StudioError) as caught:
            det._preflight_hub("deepghs/AnimeText_yolo", "yolo12m_animetext/model.onnx", GITHUB)
        assert "GitHub token" in caught.value.message

    def test_no_token_says_no_token_was_in_use(self, hub):
        """'this token was refused' is a false sentence when there is no token to refuse."""
        hub(status=401)
        with pytest.raises(StudioError) as caught:
            det._preflight_hub("deepghs/AnimeText_yolo", "yolo12m_animetext/model.onnx", None)
        message = caught.value.message
        assert "No token was in use" in message
        assert "refused this token" not in message

    def test_the_answer_is_remembered_so_the_question_is_asked_once(self, hub):
        session = hub(status=403)
        for _ in range(4):
            with pytest.raises(StudioError):
                det._preflight_hub("deepghs/AnimeText_yolo", "yolo12m_animetext/model.onnx",
                                   HF_SHAPED)
        assert session.calls == 1, "the point of the pre-flight is one request, not four"

    def test_access_granted_costs_one_request_and_then_nothing(self, hub):
        session = hub(status=200)
        for _ in range(3):
            det._preflight_hub("deepghs/AnimeText_yolo", "yolo12m_animetext/model.onnx",
                               HF_SHAPED)
        assert session.calls == 1

    def test_a_network_problem_is_not_a_refusal(self, hub):
        """The pre-flight must never itself be the reason something failed."""
        session = hub(error=OSError("no route to host"))
        assert det._preflight_hub("deepghs/AnimeText_yolo", "x/model.onnx", HF_SHAPED) is None
        assert det._preflight == {}, "a failed question is not an answer"
        assert session.calls == 1

    def test_a_missing_file_is_an_access_answer(self, hub):
        """404 says the door opened and the room is empty: not an auth fault."""
        hub(status=404)
        assert det._preflight_hub("deepghs/AnimeText_yolo", "nope/model.onnx", HF_SHAPED) is None

    def test_a_different_token_is_a_different_question(self, hub):
        session = hub(status=200)
        det._preflight_hub("deepghs/AnimeText_yolo", "yolo12m_animetext/model.onnx", HF_SHAPED)
        det._preflight_hub("deepghs/AnimeText_yolo", "yolo12m_animetext/model.onnx",
                           "hf_OTHER-NOT-A-TOKEN")
        assert session.calls == 2

    def test_no_token_value_is_a_cache_key(self, hub):
        hub(status=200)
        det._preflight_hub("deepghs/AnimeText_yolo", "yolo12m_animetext/model.onnx", HF_SHAPED)
        assert HF_SHAPED not in json.dumps(list(det._preflight.keys()))
        assert all(HF_SHAPED not in str(v) for v in det._preflight.values())

    def test_offline_never_asks(self, hub, monkeypatch):
        session = hub(status=200)
        backend = type("B", (), {"bundled": type("S", (), {"offline": True})(),
                                 "repo_id": "deepghs/AnimeText_yolo", "_hf_token": HF_SHAPED})()
        det._ask_before_download(backend, "yolo12m_animetext", "model.onnx")
        assert session.calls == 0


# ---------------------------------------------------------------------------
# D108 — a token typed after the backend exists has to reach the backend
# ---------------------------------------------------------------------------

class TestTokenReachesTheLiveBackend:
    def test_set_hf_token_updates_a_backend_already_built(self):
        engine = det.DetectionEngine(offline=True)
        engine._yolo = type("Backend", (), {"_hf_token": None})()
        assert engine.set_hf_token(HF_SHAPED) is True
        assert engine._yolo._hf_token == HF_SHAPED, (
            "the engine held the token while the object that reads the Hub held None")

    def test_clearing_reaches_it_too(self):
        engine = det.DetectionEngine(offline=True, hf_token=HF_SHAPED)
        engine._yolo = type("Backend", (), {"_hf_token": HF_SHAPED})()
        engine.set_hf_token("")
        assert engine._yolo._hf_token is None

    def test_a_backend_without_the_field_is_survivable(self):
        engine = det.DetectionEngine(offline=True)
        engine._yolo = object()                      # a stand-in with no such attribute
        assert engine.set_hf_token(HF_SHAPED) is True

    def test_the_backend_is_built_with_the_discovered_token(self, monkeypatch):
        """$HF_TOKEN is as much the user's credential as a value typed in the panel."""
        monkeypatch.setattr(det, "discover_hf_token", _REAL_DISCOVER)
        monkeypatch.setenv("HF_TOKEN", "hf_FROM-ENV-NOT-A-TOKEN")
        engine = det.DetectionEngine(offline=True)
        built = {}
        monkeypatch.setattr(det, "_bundled_yolo_class", lambda: _RecordingBackend(built))
        engine._ensure_yolo()
        assert built["hf_token"] == "hf_FROM-ENV-NOT-A-TOKEN"


class _RecordingBackend:
    """Stands in for the imgutils class: records what it was constructed with."""

    def __init__(self, sink):
        self._sink = sink

    def __call__(self, repo_id, hf_token=None):
        self._sink["repo_id"], self._sink["hf_token"] = repo_id, hf_token
        return self

    def _init_bundled(self, store, listing_timeout=None):
        self.store = store


# ---------------------------------------------------------------------------
# D106 — the window
# ---------------------------------------------------------------------------

qt = pytest.importorskip("PySide6", reason="PySide6 not installed (pip install [gui])")

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication                                # noqa: E402
from animetext_studio.core.config import AppConfig                        # noqa: E402
from animetext_studio.core.jobs import JobManager                         # noqa: E402
from animetext_studio.core.pipeline import Pipeline, engines_from_config  # noqa: E402
from animetext_studio.gui.main_window import MainWindow                   # noqa: E402


def make_window(qtbot):
    config = AppConfig.default()
    engines = engines_from_config(config, mock=True)
    window = MainWindow(JobManager(Pipeline(engines.detection, engines.ocr, config)),
                        config, mock=True)
    qtbot.addWidget(window)
    window.show()
    QApplication.processEvents()
    return window


class TestPanel:
    def test_typing_a_github_token_says_so_before_the_button(self, qtbot):
        window = make_window(qtbot)
        panel = window.panel
        assert panel.hf_token_hint.isHidden()
        panel.hf_token_edit.setText(GITHUB)
        assert not panel.hf_token_hint.isHidden()
        hint = panel.hf_token_hint.text()
        assert hint.startswith("[!]") and "GitHub token" in hint and "hf_" in hint
        assert GITHUB not in hint, "the field is masked; the hint must not unmask it"

    def test_a_token_shaped_value_leaves_the_hint_empty(self, qtbot):
        window = make_window(qtbot)
        window.panel.hf_token_edit.setText(HF_SHAPED)
        assert window.panel.hf_token_hint.isHidden()

    def test_the_engines_never_hold_a_refused_credential(self, qtbot):
        window = make_window(qtbot)
        assert window.apply_hf_token(GITHUB) is False
        assert window._manager.detection.hf_token != GITHUB
        assert "GitHub token" in window.status_label.text()

    def test_a_real_token_still_applies(self, qtbot):
        window = make_window(qtbot)
        assert window.apply_hf_token(HF_SHAPED) is True
        assert window._manager.detection.hf_token == HF_SHAPED

    def test_an_unfamiliar_token_applies_with_the_warning(self, qtbot):
        window = make_window(qtbot)
        assert window.apply_hf_token(LEGACY) is True
        assert "[!]" in window.status_label.text()

    def test_clearing_still_clears(self, qtbot):
        window = make_window(qtbot)
        window.apply_hf_token(HF_SHAPED)
        assert window.apply_hf_token("") is True
        assert window._manager.detection.hf_token is None

    def test_the_field_says_which_site_the_token_comes_from(self, qtbot):
        window = make_window(qtbot)
        tip = window.panel.hf_token_edit.toolTip()
        assert "hf_" in tip and "GitHub" in tip and HF_TOKEN_URL in tip
