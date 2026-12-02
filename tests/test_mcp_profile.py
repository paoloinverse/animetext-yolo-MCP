"""The simple profile: what a session is shown, and what no session may write.

Two guarantees, tested separately because they fail differently. The *surface* (which tools are
registered) is about agent confusion: an MCP client that sees twenty-one tools starts reading
`list_models` and `warm_engines` as its homework. The *privileged paths* are security, and they
hold in BOTH profiles — a wide surface must still not be a way to hand this box a token.
"""

from __future__ import annotations

import pytest

from animetext_studio.core.config import AppConfig
from animetext_studio.core.types import ErrorCode, StudioError
from animetext_studio.mcp.tools import SIMPLE_TOOLS, _refuse_privileged, register_tools


class RecordingServer:
    """Stand-in for `MCPServer`: records what got registered, when asked to register it."""

    def __init__(self) -> None:
        self.names: list[str] = []

    def tool(self, *args, **kwargs):
        name = kwargs.get("name") or (args[0] if args else None)
        self.names.append(name)
        return lambda fn: fn


class StubService:
    """Enough of `StudioService` for registration, which only reads `config.mcp.profile`.

    A real one needs an AppManager and (for the GUI) a window; none of that is involved in
    deciding which tools get registered, so standing it up here would test the fixture.
    """

    def __init__(self, profile: str) -> None:
        self.config = AppConfig()
        self.config.mcp.profile = profile


def _service(profile: str) -> StubService:
    return StubService(profile)


def test_absent_profile_is_the_full_surface():
    """Built in-process (GUI bridge, catalog, tests) — everything stays registered.

    The profile belongs to a session across a socket, and only `StudioServer.start()` passes
    one. A server built without saying which profile must not quietly hand the local window
    eight tools and no way to draw: that is how you get an app that cannot show its canvas.
    """
    server = RecordingServer()
    assert register_tools(server, _service("simple")) == []      # config says simple, caller says nothing
    assert len(server.names) == 21


def test_simple_profile_registers_exactly_the_eight_tools():
    """What a started server does with `mcp.profile = "simple"` (it passes the value through)."""
    from animetext_studio.mcp.tools import _profile_of
    assert _profile_of(_service("simple")) == "simple"           # the config really is the source
    server = RecordingServer()
    hidden = register_tools(server, _service("simple"), profile="simple")
    assert set(server.names) == SIMPLE_TOOLS
    assert len(hidden) == 13 and not set(hidden) & SIMPLE_TOOLS


def test_full_profile_registers_everything_and_withholds_nothing():
    server = RecordingServer()
    assert register_tools(server, _service("full"), profile="full") == []
    assert len(server.names) == 21


@pytest.mark.parametrize("patch", [
    {"weights": {"hf_token": "hf_realtoken"}},          # nested, the obvious form
    {"weights.hf_token": "hf_realtoken"},               # dotted, equally valid and equally refused
    {"mcp": {"auth_token": "bearer"}},
    {"mcp": {"profile": "full", "port": 9001}},         # widening its own surface, inside a real patch
    {"detection": {"score_threshold": 0.4}, "weights": {"hf_token": "x"}},   # buried in valid keys
])
def test_privileged_paths_are_refused_whatever_the_shape(patch):
    with pytest.raises(StudioError) as excinfo:
        _refuse_privileged(patch, source="set_config")
    assert excinfo.value.code is ErrorCode.INVALID_CONFIG
    details = excinfo.value.details
    assert details["refused"] and details["where"]            # says which key AND where it belongs
    assert "transcript" in details["reason"]                  # and why: it would be logged by the agent


@pytest.mark.parametrize("patch", [
    {"detection": {"score_threshold": 0.4}},
    {"mcp": {"port": 9001}},                                  # port is privileged at *start*, not here
    {"gui": {"overlay_visible": True}, "ocr": {"batch_size": 8}},
])
def test_ordinary_config_still_flows(patch):
    _refuse_privileged(patch, source="set_config")
