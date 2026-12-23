import logging
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Annotated

import jwt
from fastapi import Depends
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from app.auth.exceptions import BearerTokenInvalidError, BearerTokenScopeError
from app.auth.queries import get_active_jwt_key
from app.config import settings
from app.database.table import async_db_session

logger = logging.getLogger(__name__)

REQUIRED_CLAIMS = ["iss", "aud", "sub", "exp", "iat"]
# Asymmetric only: an HMAC algorithm would let anyone holding the public key sign tokens.
ALLOWED_ALGORITHMS = frozenset({"EdDSA", "ES256"})

bearer_scheme = HTTPBearer(auto_error=False)


@dataclass(frozen=True)
class TrustedKey:
    """A trusted signing key and its policy, detached from the DB session."""

    kid: str
    issuer: str
    algorithm: str
    public_key: str
    allowed_scopes: frozenset[str]
    max_token_lifetime_seconds: int


@dataclass(frozen=True)
class VerifiedToken:
    """The parts of a verified JWT that endpoints use."""

    subject: str
    issuer: str
    kid: str
    scopes: frozenset[str]


_key_cache: dict[str, tuple[float, TrustedKey]] = {}


def clear_key_cache() -> None:
    """Forgets every cached key, so the next lookup reads the DB."""
    _key_cache.clear()


async def load_trusted_key(kid: str) -> TrustedKey | None:
    """Returns the active trusted key for `kid`, cached per worker for `jwt_key_cache_seconds`.

    Opens its own session on the primary, so a newly added or revoked key isn't delayed by replica lag.
    Unknown kids aren't cached.
    """
    cached = _key_cache.get(kid)
    if cached and cached[0] > time.monotonic():
        return cached[1]
    async with async_db_session() as db_session:
        row = await get_active_jwt_key(db_session, kid)
        key = (
            TrustedKey(
                kid=row.kid,
                issuer=row.issuer,
                algorithm=row.algorithm,
                public_key=row.public_key,
                allowed_scopes=frozenset(row.allowed_scopes or []),
                max_token_lifetime_seconds=row.max_token_lifetime_seconds,
            )
            if row
            else None
        )
    if key is None:
        _key_cache.pop(kid, None)
        return None
    _key_cache[kid] = (time.monotonic() + settings.jwt_key_cache_seconds, key)
    return key


async def verify_jwt(token: str) -> VerifiedToken:
    """Verifies a bearer JWT against the trusted key its header names.

    Args:
        token: The encoded JWT.

    Returns:
        The token's subject, issuer, kid and effective scopes (its scope claim intersected with the key's
        allowed scopes).

    Raises:
        BearerTokenInvalidError: The token is malformed, expired, too long-lived, or not signed by an active key
            for its issuer and the configured audience.
    """
    try:
        header = jwt.get_unverified_header(token)
    except jwt.PyJWTError as e:
        raise BearerTokenInvalidError() from e
    kid = header.get("kid")
    if not isinstance(kid, str) or not kid:
        raise BearerTokenInvalidError()
    # A NUL or lone surrogate would make the key lookup raise, before the signature is checked.
    if not kid.isascii() or not kid.isprintable():
        raise BearerTokenInvalidError()
    key = await load_trusted_key(kid)
    if key is None:
        logger.info("Bearer token with unknown or inactive kid %s", kid)
        raise BearerTokenInvalidError()
    if key.algorithm not in ALLOWED_ALGORITHMS:
        logger.error("Trusted key %s has disallowed algorithm %s", kid, key.algorithm)
        raise BearerTokenInvalidError()
    try:
        claims = jwt.decode(
            token,
            key.public_key,
            algorithms=[key.algorithm],
            audience=settings.jwt_audience,
            issuer=key.issuer,
            leeway=settings.jwt_leeway_seconds,
            options={"require": REQUIRED_CLAIMS},
        )
    except jwt.PyJWTError as e:
        logger.info("Bearer token for kid %s rejected: %s", kid, type(e).__name__)
        raise BearerTokenInvalidError() from e
    if claims["exp"] - claims["iat"] > key.max_token_lifetime_seconds:
        logger.info("Bearer token for kid %s exceeds the key's maximum lifetime", kid)
        raise BearerTokenInvalidError()
    scope_claim = claims.get("scope", "")
    token_scopes = frozenset(scope_claim.split()) if isinstance(scope_claim, str) else frozenset()
    return VerifiedToken(
        subject=str(claims["sub"]),
        issuer=key.issuer,
        kid=kid,
        scopes=token_scopes & key.allowed_scopes,
    )


def require_scope(scope: str) -> Callable[..., Awaitable[VerifiedToken]]:
    """Returns a dependency that verifies the `Authorization: Bearer` JWT and requires `scope`.

    Args:
        scope: The scope the endpoint needs, e.g. "analytics:read".

    Returns:
        A FastAPI dependency returning the verified token.
    """

    async def dependency(
        credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer_scheme)],
    ) -> VerifiedToken:
        if credentials is None or credentials.scheme.lower() != "bearer":
            raise BearerTokenInvalidError()
        verified = await verify_jwt(credentials.credentials)
        if scope not in verified.scopes:
            logger.info("Bearer token for kid %s lacks scope %s", verified.kid, scope)
            raise BearerTokenScopeError()
        return verified

    return dependency
