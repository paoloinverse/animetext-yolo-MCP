"""Where the Hugging Face token comes from, whether it works, and where it is kept.

The gated ``deepghs/AnimeText_yolo`` weights answer an unauthenticated request with
``401`` and the app's only honest signal is an ``OSError`` from imgutils naming neither
the repository nor the reason. This module answers three questions the rest of the app
then reports in plain words:

* **do we have one?** — ``$ANIMETEXT_HF_TOKEN``, ``$HF_TOKEN``, ``$HUGGING_FACE_TOKEN``,
  a CLI/config value, a local token file (``model_store.discover_token_file``), or the
  file ``huggingface-cli login`` writes;
* **does it work?** — ``probe()`` asks the Hub for the gated repo's head. No token is
  required to ask, so an *accepted* answer separates "the token is valid, something else
  is broken" from "the token is not valid for this repo" — which is otherwise guesswork;
* **where is it kept?** — ``store()`` writes ``<cache>/animetext-token`` (next to the
  weights it unlocks), mode ``0600``. The HF home is not used: it is outside our cache
  directory, invisible to the GUI's Forget button, and a file in ``~/.cache`` is not
  obviously ours to create.

Two rules:

1. **The value is never returned, printed or stored in a verdict.** A probe yields a
   :class:`TokenProbe` (source, length, HTTP status) and the gate keeps only a boolean.
2. **Our own guard is lifted only with a token we have.** ``hf_hub_download`` refuses a
   gated repo when ``HF_HUB_OFFLINE`` is set. The app sets that variable as a *policy*
   for a job; a gate run with a token is not that job, so ``hub_env()`` lifts the flag
   for the duration of the attempt and restores it exactly — and refuses to download
   without a token at all, which is the only way to stop a 401 writing metadata over a
   directory we have just cleaned.
"""
from __future__ import annotations

import os
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional

from . import hf_cache
from .model_store import (
    TOKEN_FILE_ENV, discover_token_file, read_token_file, token_search_roots,
)

__all__ = [
    "TOKEN_FILE_NAME", "STORED_FILE_ENV", "TokenProbe", "candidate_sources",
    "find_token", "is_store_path", "probe", "remembered_token", "forget",
    "store", "hub_env",
]

#: File name written by ``store()`` inside the weights cache directory.
TOKEN_FILE_NAME = "animetext-token"
#: Set it to an empty string to stop the app reading the file ``store()`` wrote.
STORED_FILE_ENV = "ANIMETEXT_STORED_TOKEN"

_STORED_HEADER = "# animetext-studio: read by core/hf_token.py. Delete this file to forget."


class _HubError(Exception):
    def __init__(self, status: Optional[int]):
        super().__init__(f"hub said {status}")
        self.status = status


def stored_path(cache_dir: Path | str | None = None) -> Path:
    """Where this app keeps the token it was asked to remember."""
    return Path(hf_cache.cache_root(cache_dir)) / TOKEN_FILE_NAME


def candidate_sources(cache_dir: Path | str | None = None) -> list[tuple[str, str]]:
    """Every place a token may live, best first, as ``(source, path-or-env-name)``."""
    out: list[tuple[str, str]] = [(f"env var {TOKEN_FILE_ENV}", TOKEN_FILE_ENV),
                                  ("env var HF_TOKEN", "HF_TOKEN"),
                                  ("env var HUGGING_FACE_TOKEN", "HUGGING_FACE_TOKEN")]
    if os.environ.get(STORED_FILE_ENV, "1").strip():
        out.append(("remembered by this app", str(stored_path(cache_dir))))
    out.append(("local token file", str(discover_token_file() or "")))
    # Where ``huggingface-cli login`` writes: HF_TOKEN_PATH, else HF_HOME/token.
    # Asked of huggingface_hub itself, because guessing this path is how one ends up
    # blind to a token that is sitting right there.
    login = os.environ.get("HF_TOKEN_PATH")
    if not login:
        try:
            from huggingface_hub import constants as _c
            login = str(getattr(_c, "HF_TOKEN_PATH", "")) or None
        except Exception:  # pragma: no cover - hub always present in practice
            login = None
    out.append(("huggingface-cli login", login or str(hf_cache.hf_home() / "token")))
    return out


def _from_source(source: str, where: str) -> Optional[str]:
    if source.startswith("env var "):
        return os.environ.get(where)
    path = Path(where)
    return read_token_file(path) if path.is_file() else None


def find_token(explicit: Optional[str] = None, *, cache_dir: Path | str | None = None,
               allow_stored: bool = True) -> tuple[Optional[str], str]:
    """First usable token and the name of the source it came from. Never raises."""
    if explicit and str(explicit).strip():
        return str(explicit).strip(), "the value given on the command line"
    for source, where in candidate_sources(cache_dir):
        if not where:
            continue
        if source == "remembered by this app" and not allow_stored:
            continue
        value = _from_source(source, where)
        if value:
            return value, source
    return None, "nowhere"


def is_store_path(path: Path | str) -> bool:
    """True for a file this module wrote — so a keyring or a person's own token file is
    never something ``forget()`` deletes."""
    p = Path(path)
    if p.name != TOKEN_FILE_NAME:
        return False
    try:
        return p.read_text(encoding="utf-8", errors="ignore").startswith(_STORED_HEADER)
    except OSError:
        return False


def store(token: str, cache_dir: Path | str | None = None) -> Path:
    """Write the token next to the weights it unlocks, readable only by this user."""
    if not token or not token.strip():
        raise ValueError("store() refuses an empty token")
    path = stored_path(cache_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"{_STORED_HEADER}\n{token.strip()}\n", encoding="utf-8")
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass
    return path


def forget(cache_dir: Path | str | None = None) -> list[Path]:
    """Delete the file ``store()`` wrote, and clear the env vars this app set.

    Returns the paths actually removed. Other token sources — the shell, a keyring file
    a person created themselves — are left alone: this is the answer to "I used a token
    here by mistake", not a way to destroy someone's credentials.
    """
    removed: list[Path] = []
    path = stored_path(cache_dir)
    if path.is_file() and is_store_path(path):
        try:
            path.unlink()
            removed.append(path)
        except OSError:
            pass
    for name in (TOKEN_FILE_ENV, "HF_TOKEN", "HUGGING_FACE_TOKEN"):
        os.environ.pop(name, None)
    return removed


def remembered_token(cache_dir: Path | str | None = None) -> Optional[str]:
    path = stored_path(cache_dir)
    return read_token_file(path) if path.is_file() and is_store_path(path) else None


@dataclass(frozen=True)
class TokenProbe:
    """What a live test found. Deliberately contains no token."""

    ok: Optional[bool]        # None = the test itself could not be completed
    source: str = "nowhere"
    length: int = 0
    status: Optional[int] = None
    detail: str = ""
    url: str = ""

    def describe(self) -> str:
        where = f" ({self.source})" if self.source != "nowhere" else ""
        if self.ok is True:
            return f"the token{where} was accepted by huggingface.co"
        if self.ok is False:
            return f"the token{where} was refused by huggingface.co (HTTP {self.status})"
        return f"could not ask huggingface.co about the token{where}: {self.detail}"


def probe(token: Optional[str] = None, *, repo_id: str, timeout: float = 6.0,
          cache_dir: Path | str | None = None,
          transport=None) -> TokenProbe:
    """Ask the Hub for a gated repo's head.

    The request succeeds with the token (accepted), comes back ``401``/``403`` (not this
    token), or does not complete at all — the last case returns ``ok=None``, because
    "no network" is not evidence about a credential and must not be reported as one.
    """
    value, source = find_token(token, cache_dir=cache_dir)
    info = TokenProbe(ok=None, source=source, length=len(value or ""),
                      url=f"https://huggingface.co/api/models/{repo_id}")
    if not value:
        return TokenProbe(ok=False, source="nowhere", status=None,
                          detail="no token to test: none in the environment, no token file, "
                                 "nothing remembered")
    if transport is not None:
        status, detail = transport(value)
    else:
        request = urllib.request.Request(
            info.url, headers={"Authorization": f"Bearer {value}",
                               "User-Agent": "animetext-studio/weights"})
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                status, detail = int(response.getcode()), ""
        except urllib.error.HTTPError as exc:
            status, detail = int(exc.code), f"HTTP {exc.code}"
        except _HubError as exc:
            status, detail = exc.status, f"HTTP {exc.status}"
        except Exception as exc:  # socket, TLS, DNS, proxy
            return TokenProbe(ok=None, source=source, length=len(value),
                              detail=f"{type(exc).__name__}: {exc}", url=info.url)
    if status in (401, 403):
        return TokenProbe(ok=False, source=source, length=len(value), status=status,
                          detail=detail, url=info.url)
    if status is None:
        return TokenProbe(ok=None, source=source, length=len(value), detail=detail,
                          url=info.url)
    return TokenProbe(ok=True, source=source, length=len(value), status=status, url=info.url)


class hub_env:
    """Enter with a token in hand; leave with the environment exactly as it was.

    ``HF_HUB_OFFLINE`` is set by this app as a per-job policy, and it makes
    ``hf_hub_download`` refuse to fetch anything. With a token and an explicit
    instruction to fetch, that policy is the only thing standing in the way, so it is
    lifted for the attempt. Without a token the flag stays up: an offline refusal beats
    a 401, and a 401 is what leaves a machine believing it has a model it does not have.

    The token itself is exported too (P17.1): ``transformers`` and ``huggingface_hub``
    read ``HF_TOKEN`` / ``HUGGING_FACE_TOKEN`` from the environment and nowhere else,
    so a token that reached the weights gate but not the job was a credential the
    operator had given and the download path could not see. Both names are saved and
    restored, so a job cannot leak a token into the next one.
    """

    __slots__ = ("_saved", "_token")

    def __init__(self, token: Optional[str] = None):
        self._saved: list[tuple[str, Optional[str]]] = []
        self._token = (token or "").strip()

    def __enter__(self) -> "hub_env":
        for name in ("HF_TOKEN", "HUGGING_FACE_TOKEN", "HF_HUB_OFFLINE",
                     "HF_HUB_DISABLE_TELEMETRY", "HF_HUB_ENABLE_HF_TRANSFER"):
            self._saved.append((name, os.environ.get(name)))
        if self._token:
            os.environ["HF_TOKEN"] = self._token
            os.environ["HUGGING_FACE_TOKEN"] = self._token
            os.environ["HF_HUB_OFFLINE"] = "0"
        os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
        os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"
        return self

    def __exit__(self, *_exc) -> bool:
        for name, value in reversed(self._saved):
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
        return False
