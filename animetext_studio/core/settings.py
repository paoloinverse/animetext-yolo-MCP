"""Remembered settings: close the window, open it again, the answers are still there.

The config document stays the authority. This module is only the GUI's memory of what the
operator last answered, so a session that took some trouble to get the thresholds, the device
and the results folder right does not have to do it again tomorrow. It is the one place the
application writes configuration on its own initiative, so it is written to the user's own
configuration directory (`$XDG_CONFIG_HOME/animetext-studio/settings.json`, else
`~/.config/...`), never beside the code and never into a repository.

Three rules keep it from becoming a second source of truth:

* it never wins over an explicit `--config` or a CLI flag — `resolve_config` layers it between
  the built-in defaults and everything deliberately handed to the process;
* a secret is never written. The bearer token is stored as the `<redacted>` sentinel this
  project already uses for shareable config exports, so the remembered file is safe to attach
  to a bug report and cannot turn into a literal token on the way back in;
* a file it cannot make sense of is not an error. An unreadable or unparseable settings file
  means "start from the defaults and say so in the report", because a remembered folder is
  never a reason for the window not to open.

`ANIMETEXT_SETTINGS_PATH` points it somewhere else (a portable install beside the code, or a
temp folder in the test suite); `ANIMETEXT_NO_SETTINGS=1` turns the whole mechanism off, which
is what a harness that wants a reproducible door should do.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Optional

from .config import REDACTED, SECRET_CONFIG_PATHS, redacted_config_dict, strip_redacted

__all__ = ["SETTINGS_ENV", "DISABLE_ENV", "APP_DIR_NAME", "SETTINGS_NAME",
           "settings_path", "load_settings", "save_settings", "forget_settings",
           "settings_enabled"]

SETTINGS_ENV = "ANIMETEXT_SETTINGS_PATH"
DISABLE_ENV = "ANIMETEXT_NO_SETTINGS"
APP_DIR_NAME = "animetext-studio"
SETTINGS_NAME = "settings.json"

#: Sections worth remembering. `paths.last_image_dir` is the point of the whole exercise;
#: `paths.hf_cache_dir`/`models_dir`/`weights_local` are machine choices that outlive a run.
REMEMBERED_SECTIONS: tuple[str, ...] = ("detection", "ocr", "pipeline", "gui", "mcp",
                                        "paths", "hf", "results")


def settings_enabled() -> bool:
    return os.environ.get(DISABLE_ENV, "").strip().lower() not in ("1", "true", "yes")


def settings_path() -> Path:
    """Where the remembered settings live (the parent need not exist yet)."""

    override = os.environ.get(SETTINGS_ENV, "").strip()
    if override:
        return Path(override).expanduser()
    base = os.environ.get("XDG_CONFIG_HOME", "").strip()
    root = Path(base).expanduser() if base else Path.home() / ".config"
    return root / APP_DIR_NAME / SETTINGS_NAME


def load_settings(path: Optional[Path] = None) -> tuple[dict[str, Any], Optional[str]]:
    """`(settings, problem)`: the remembered document, and what went wrong if it didn't.

    Both halves are honest about absence: no file is `(None, None)` — nothing to report — while
    a file that exists and cannot be used reports the reason, because silently forgetting your
    own settings is indistinguishable from never having had them.
    """

    if not settings_enabled():
        return None, None
    target = Path(path) if path is not None else settings_path()
    try:
        if not target.is_file():
            return None, None
        data = json.loads(target.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None, None
    except json.JSONDecodeError as exc:
        return None, f"{target} is not valid JSON ({exc}); starting from the defaults"
    except OSError as exc:
        return None, f"{target} could not be read ({exc}); starting from the defaults"
    if not isinstance(data, dict):
        return None, f"{target} does not hold a settings object; starting from the defaults"
    body = data.get("settings") if isinstance(data.get("settings"), dict) else data
    cleaned, _kept = strip_redacted({k: v for k, v in body.items()
                                     if k in REMEMBERED_SECTIONS and isinstance(v, dict)})
    return (cleaned or None), None


def save_settings(config: Any, path: Optional[Path] = None) -> Optional[Path]:
    """Remember this config. Returns the file written, or None when nothing was written.

    The document is the redacted form, so `mcp.auth_token` is stored as the sentinel and a real
    token never reaches the disk here.
    """

    if not settings_enabled():
        return None
    data, _redacted = redacted_config_dict(config)
    body = {section: data.get(section) for section in REMEMBERED_SECTIONS
            if isinstance(data.get(section), dict)}
    document = {"app": APP_DIR_NAME, "kind": "settings", "settings": body,
                "secret_paths_redacted": list(SECRET_CONFIG_PATHS)}
    target = Path(path) if path is not None else settings_path()
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(document, indent=2, ensure_ascii=False) + "\n",
                          encoding="utf-8")
    except OSError:
        return None                                  # a remembered setting is never a failure
    return target


def forget_settings(path: Optional[Path] = None) -> bool:
    """Delete the remembered settings (--forget-settings, and the test suite)."""

    target = Path(path) if path is not None else settings_path()
    try:
        target.unlink()
        return True
    except OSError:
        return False
