"""Bind addresses: what a server may listen on, and what this machine offers (P10.2).

Two small questions, kept in one Qt-free module so the control panel, the tests and any future
doctor check answer them the same way:

* **Is this string a thing a socket can bind to?** The GUI has to say so before it hands the
  value to uvicorn, because a half-typed address otherwise arrives as a bind failure with a
  port number in the message and no hint about what was actually wrong.
* **Which addresses does this machine have?** For the common case the operator named — two
  machines on a direct link — the interesting value is not `127.0.0.1` but the interface
  address, and typing it from `ip addr` is exactly the friction this exists to remove.

Nothing here opens a listening socket, sends a packet, or touches the network: the address
discovery asks the routing table (a UDP socket that is never written to) and gives up quietly.
"""
from __future__ import annotations

import ipaddress
import re
import socket

__all__ = ["BIND_SUGGESTIONS", "is_bind_host", "local_bind_addresses", "suggest_bind_hosts"]

#: The addresses worth offering before anything is discovered: loopback (the default, and the
#: safe answer) and the wildcard binds (every interface — which is what a second machine needs).
BIND_SUGGESTIONS: tuple[str, ...] = ("127.0.0.1", "localhost", "::1", "0.0.0.0")

#: A DNS name a socket will accept: letters, digits, dots, hyphens, no scheme, no port, no slash.
_HOSTNAME_RE = re.compile(r"^[A-Za-z0-9]([A-Za-z0-9.-]{0,253}[A-Za-z0-9])?$")
#: Four dotted numbers are an IPv4 literal or nothing: `1.2.3.400` is a typo, not a host name,
#: and accepting it would only move the complaint to the bind call a few minutes later.
_DOTTED_QUADS = re.compile(r"^\d{1,3}(\.\d{1,3}){3}$")


def is_bind_host(text: Any) -> bool:
    """True when `text` is a bare address a server can bind to.

    Rejects the three things people paste: a URL (`http://127.0.0.1:8765/mcp`), an
    address-with-port (`127.0.0.1:8765`) and anything with whitespace in it. IPv4, IPv6 (with or
    without the `[...]` form) and hostnames are accepted.
    """
    value = str(text or "").strip()
    if not value or any(char.isspace() for char in value):
        return False
    if "://" in value or "/" in value:
        return False
    if value.startswith("[") and value.endswith("]"):
        value = value[1:-1]                    # the bracketed IPv6 form a URL would use
    elif value.count(":") == 1:
        return False                           # host:port — the port has its own field
    try:
        ipaddress.ip_address(value)
        return True
    except ValueError:
        pass
    if _DOTTED_QUADS.fullmatch(value):
        return False
    return bool(_HOSTNAME_RE.fullmatch(value))


def local_bind_addresses() -> list[str]:
    """This machine's non-loopback IPv4 addresses, best effort, never raising.

    `connect()` on a UDP socket consults the routing table without sending anything, which is
    how the *preferred* source address is found on a box with several interfaces. It answers
    "" or throws when there is no route, and both are treated as "nothing to offer".
    """
    found: list[str] = []
    probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        probe.connect(("10.255.255.255", 1))            # no packet leaves the host
        address = str(probe.getsockname()[0])
        if address and not address.startswith("127."):
            found.append(address)
    except OSError:
        pass
    finally:
        probe.close()
    return found


def suggest_bind_hosts() -> list[str]:
    """The dropdown's contents: the fixed suggestions, then this machine's own addresses."""
    out = list(BIND_SUGGESTIONS)
    for address in local_bind_addresses():
        if address not in out:
            out.append(address)
    return out
