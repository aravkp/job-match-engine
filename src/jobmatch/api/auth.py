"""API key generation, SHA-256 hashing, Bearer/cookie auth, and admin key verification."""

from __future__ import annotations

import hashlib
import hmac
import ipaddress
import secrets
from dataclasses import dataclass
from datetime import datetime
from typing import Annotated
from uuid import UUID

from fastapi import Depends, Request, Response
from psycopg import Connection
from psycopg.rows import TupleRow
from psycopg_pool import ConnectionPool

from jobmatch.api.errors import ApiError
from jobmatch.api.limits import RateLimitDecision
from jobmatch.api.runtime import AppRuntime, get_pool, get_runtime
from jobmatch.db.sql import get_query

SESSION_COOKIE_NAME = "jm_api_key"
_LOCALHOST_HOSTS: frozenset[str] = frozenset({"localhost", "127.0.0.1", "::1"})


@dataclass(frozen=True)
class AuthenticatedUser:
    """Authenticated user account resolved from an API key hash."""

    user_id: UUID
    is_adult: bool
    agent_enabled: bool
    consent_version: str
    consent_at: datetime
    created_at: datetime
    last_active_at: datetime


def generate_api_key() -> str:
    """Generate a high-entropy (256-bit) random user API key."""
    return f"jm_{secrets.token_urlsafe(32)}"


def hash_api_key(api_key: str) -> bytes:
    """Return the 32-byte SHA-256 digest stored in users.key_hash."""
    return hashlib.sha256(api_key.encode("utf-8")).digest()


def is_localhost_host(host: str | None) -> bool:
    """Return True if the HTTP Host header refers to localhost or a loopback address."""
    if not host:
        return False
    cleaned = host.strip()
    if cleaned.startswith("["):
        end = cleaned.find("]")
        hostname = cleaned[1:end].lower() if end != -1 else cleaned.lower()
    else:
        hostname = cleaned.split(":", 1)[0].lower()
    return hostname in _LOCALHOST_HOSTS or hostname.endswith(".localhost")


def should_use_secure_cookie(request: Request) -> bool:
    """Set Secure on cookies everywhere except plain HTTP on localhost."""
    forwarded_proto = request.headers.get("x-forwarded-proto", "").split(",", 1)[0].strip().lower()
    scheme = forwarded_proto or request.url.scheme.lower()
    if scheme == "https":
        return True
    host = request.headers.get("host") or request.url.hostname
    return not is_localhost_host(host)


def set_auth_cookie(response: Response, request: Request, api_key: str) -> None:
    """Attach the session cookie with HttpOnly, SameSite=Lax, and Secure (except on localhost)."""
    response.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=api_key,
        httponly=True,
        samesite="lax",
        secure=should_use_secure_cookie(request),
        path="/",
    )


def _extract_bearer_token(header_value: str) -> str | None:
    parts = header_value.strip().split(None, 1)
    if len(parts) != 2 or parts[0].lower() != "bearer":
        return None
    token = parts[1].strip()
    return token if token else None


def extract_user_token(request: Request) -> str:
    """Extract the user API key from Authorization: Bearer or the session cookie."""
    auth_header = request.headers.get("authorization")
    if auth_header is not None:
        token = _extract_bearer_token(auth_header)
        if token is None:
            raise ApiError(
                status_code=401,
                code="invalid_auth_header",
                message="Authorization header must use 'Bearer <key>'.",
            )
        return token

    cookie_token = request.cookies.get(SESSION_COOKIE_NAME)
    if cookie_token is not None and cookie_token.strip():
        return cookie_token.strip()

    raise ApiError(
        status_code=401,
        code="unauthorized",
        message="Authentication required.",
    )


def _as_uuid(value: object, field: str) -> UUID:
    if isinstance(value, UUID):
        return value
    if isinstance(value, str):
        return UUID(value)
    raise TypeError(f"Expected UUID for {field}, got {type(value).__name__}")


def _as_datetime(value: object, field: str) -> datetime:
    if isinstance(value, datetime):
        return value
    raise TypeError(f"Expected datetime for {field}, got {type(value).__name__}")


def _as_bool(value: object, field: str) -> bool:
    if isinstance(value, bool):
        return value
    raise TypeError(f"Expected bool for {field}, got {type(value).__name__}")


def _authenticate_key_hash(conn: Connection[TupleRow], key_hash: bytes) -> AuthenticatedUser | None:
    row = conn.execute(
        get_query("get_user_by_key_hash", "api.sql"),
        {"key_hash": key_hash},
    ).fetchone()
    if row is None:
        return None
    return AuthenticatedUser(
        user_id=_as_uuid(row[0], "users.id"),
        is_adult=_as_bool(row[1], "users.is_adult"),
        agent_enabled=_as_bool(row[2], "users.agent_enabled"),
        consent_version=str(row[3]),
        consent_at=_as_datetime(row[4], "users.consent_at"),
        created_at=_as_datetime(row[5], "users.created_at"),
        last_active_at=_as_datetime(row[6], "users.last_active_at"),
    )


def authenticate_key_token(
    pool: ConnectionPool[Connection[TupleRow]],
    api_key: str,
    *,
    now: datetime,
) -> AuthenticatedUser | None:
    """Validate `api_key` against users.key_hash and touch last_active_at if valid."""
    key_hash = hash_api_key(api_key)
    with pool.connection() as conn, conn.transaction():
        user = _authenticate_key_hash(conn, key_hash)
        if user is None:
            return None
        conn.execute(
            get_query("touch_user_last_active", "api.sql"),
            {"user_id": user.user_id, "now": now},
        )
    return user


def _apply_rate_limit(response: Response, decision: RateLimitDecision, *, message: str) -> None:
    if not decision.allowed:
        raise ApiError(
            status_code=429,
            code="rate_limited",
            message=message,
            headers={
                "Retry-After": str(decision.retry_after_seconds),
                "X-RateLimit-Limit": str(decision.limit),
                "X-RateLimit-Remaining": "0",
            },
        )

    response.headers["X-RateLimit-Limit"] = str(decision.limit)
    response.headers["X-RateLimit-Remaining"] = str(decision.remaining)


def _enforce_rate_limit(
    response: Response,
    runtime: AppRuntime,
    user: AuthenticatedUser,
) -> None:
    decision = runtime.rate_limiter.check_and_record(f"user:{user.user_id}")
    _apply_rate_limit(response, decision, message="Rate limit exceeded. Try again later.")


def _visitor_network(request: Request) -> str:
    """Return the visitor's address, with IPv6 cut to its /64 (one household or phone holds a whole /64).

    The last X-Forwarded-For entry is the one our own proxy wrote; earlier ones can be made up by the client.
    """
    forwarded = request.headers.getlist("x-forwarded-for")
    candidate = forwarded[-1].rsplit(",", 1)[-1].strip() if forwarded else ""
    if not candidate and request.client is not None:
        candidate = request.client.host
    try:
        address = ipaddress.ip_address(candidate)
    except ValueError:
        return "unknown"
    if isinstance(address, ipaddress.IPv6Address):
        if address.ipv4_mapped is not None:
            return str(address.ipv4_mapped)
        return str(ipaddress.ip_network((int(address), 64), strict=False))
    return str(address)


def enforce_anonymous_rate_limit(request: Request, response: Response, runtime: AppRuntime) -> None:
    """Rate limit a visitor without an account. Only a salted hash of the address is held, in memory."""
    digest = hmac.new(runtime.anonymous_key_salt, _visitor_network(request).encode("utf-8"), hashlib.sha256)
    decision = runtime.anonymous_rate_limiter.check_and_record(digest.hexdigest())
    _apply_rate_limit(
        response,
        decision,
        message="Too many requests from your network. Wait a minute, then try again.",
    )


def require_authenticated_user(
    request: Request,
    response: Response,
    runtime: Annotated[AppRuntime, Depends(get_runtime)],
    pool: Annotated[ConnectionPool[Connection[TupleRow]], Depends(get_pool)],
) -> AuthenticatedUser:
    """Authenticate the caller via Bearer token or cookie and enforce per-key rate limits."""
    token = extract_user_token(request)
    user = authenticate_key_token(pool, token, now=runtime.clock())
    if user is None:
        raise ApiError(
            status_code=401,
            code="invalid_api_key",
            message="Invalid API key.",
        )
    _enforce_rate_limit(response, runtime, user)
    return user


def try_authenticated_user(
    request: Request,
    response: Response,
    runtime: AppRuntime,
    *,
    enforce_rate_limit: bool = True,
) -> AuthenticatedUser | None:
    """Best-effort authentication for web pages; returns None when missing, invalid, or DB absent."""
    if runtime.pool is None:
        return None
    try:
        token = extract_user_token(request)
    except ApiError:
        return None
    user = authenticate_key_token(runtime.pool, token, now=runtime.clock())
    if user is None:
        return None
    if enforce_rate_limit:
        _enforce_rate_limit(response, runtime, user)
    return user


def _extract_admin_token(request: Request) -> str | None:
    x_admin_key = request.headers.get("x-admin-key")
    if x_admin_key is not None and x_admin_key.strip():
        return x_admin_key.strip()
    auth_header = request.headers.get("authorization")
    if auth_header is not None:
        return _extract_bearer_token(auth_header)
    return None


def require_admin_key(
    request: Request,
    runtime: Annotated[AppRuntime, Depends(get_runtime)],
) -> None:
    """Verify ADMIN_API_KEY via X-Admin-Key or Authorization: Bearer using constant-time comparison."""
    configured = runtime.config.settings.admin_api_key
    expected = configured.get_secret_value().strip() if configured is not None else ""
    if not expected:
        raise ApiError(
            status_code=401,
            code="admin_unauthorized",
            message="Admin API key is required.",
        )

    provided = _extract_admin_token(request)
    if not provided or not hmac.compare_digest(provided.encode("utf-8"), expected.encode("utf-8")):
        raise ApiError(
            status_code=401,
            code="admin_unauthorized",
            message="Invalid or missing admin API key.",
        )
