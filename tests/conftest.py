"""Global pytest fixtures, including outbound network socket blocking."""

from __future__ import annotations

import ipaddress
import socket
from collections.abc import Callable, Iterator

import pytest


class NetworkBlockedError(RuntimeError):
    """Raised when a test attempts an outbound connection to a non-local address."""


def _is_allowed_address(family: int, address: object) -> bool:
    if family == socket.AF_UNIX:
        return True
    if family not in (socket.AF_INET, socket.AF_INET6):
        return False
    if not isinstance(address, tuple) or len(address) < 1 or not isinstance(address[0], str):
        return False

    host = address[0].strip().lower().split("%", 1)[0]
    if host == "localhost" or host.endswith(".localhost"):
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


@pytest.fixture(autouse=True, scope="session")
def block_outbound_network() -> Iterator[None]:
    """Block all non-localhost, non-Unix outbound socket connections during tests."""
    orig_connect: Callable[[socket.socket, tuple[object, ...] | str | bytes], None] = socket.socket.connect
    orig_connect_ex: Callable[[socket.socket, tuple[object, ...] | str | bytes], int] = socket.socket.connect_ex
    orig_sendto = socket.socket.sendto

    def guarded_connect(self: socket.socket, address: tuple[object, ...] | str | bytes) -> None:
        if not _is_allowed_address(self.family, address):
            raise NetworkBlockedError(f"Outbound network connection blocked in tests: {address!r}")
        orig_connect(self, address)

    def guarded_connect_ex(self: socket.socket, address: tuple[object, ...] | str | bytes) -> int:
        if not _is_allowed_address(self.family, address):
            raise NetworkBlockedError(f"Outbound network connection blocked in tests: {address!r}")
        return orig_connect_ex(self, address)

    def guarded_sendto(
        self: socket.socket,
        data: bytes,
        address: tuple[object, ...] | str | bytes,
    ) -> int:
        if not _is_allowed_address(self.family, address):
            raise NetworkBlockedError(f"Outbound UDP send blocked in tests: {address!r}")
        return orig_sendto(self, data, address)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(socket.socket, "connect", guarded_connect)
        mp.setattr(socket.socket, "connect_ex", guarded_connect_ex)
        mp.setattr(socket.socket, "sendto", guarded_sendto)
        yield
