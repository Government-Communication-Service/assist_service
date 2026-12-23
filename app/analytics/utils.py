import base64
import hashlib
import hmac
import json
from datetime import UTC, datetime
from functools import lru_cache

from cryptography.fernet import Fernet, InvalidToken
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

from app.analytics.exceptions import AnalyticsNotConfiguredError, InvalidCursorError
from app.config import settings


def require_analytics_configured() -> None:
    """Raises AnalyticsNotConfiguredError unless the analytics secret key is set."""
    if settings.analytics_secret_key is None:
        raise AnalyticsNotConfiguredError()


@lru_cache(maxsize=8)
def _derive_key(secret: str, purpose: str) -> bytes:
    """Derives an independent 32-byte key for `purpose` from the analytics secret (HKDF-SHA256)."""
    return HKDF(algorithm=hashes.SHA256(), length=32, salt=None, info=f"assist-analytics:{purpose}".encode()).derive(
        secret.encode()
    )


def _subkey(purpose: str) -> bytes:
    return _derive_key(settings.analytics_secret_key.get_secret_value(), purpose)


def pseudonym(domain: str, internal_id: int | None) -> str | None:
    """Returns the keyed pseudonym for a row ID, or None for a null foreign key.

    Args:
        domain: The table the ID belongs to, so foreign keys and the IDs they reference match.
        internal_id: The internal integer ID.

    Returns:
        32 hex characters of HMAC-SHA256 over "domain:id".
    """
    if internal_id is None:
        return None
    return hmac.new(_subkey("pseudonym"), f"{domain}:{internal_id}".encode(), hashlib.sha256).hexdigest()[:32]


def _fernet() -> Fernet:
    return Fernet(base64.urlsafe_b64encode(_subkey("cursor")))


def encode_cursor(entity: str, timestamp: datetime, internal_id: int) -> str:
    """Encrypts a paging position, so the internal ID can't be read from it."""
    payload = json.dumps({"e": entity, "t": timestamp.isoformat(), "i": internal_id})
    return _fernet().encrypt(payload.encode()).decode()


def decode_cursor(entity: str, cursor: str) -> tuple[datetime, int]:
    """Decrypts a cursor made by `encode_cursor` for the same entity.

    Raises:
        InvalidCursorError: The cursor is tampered, made with another key, or for another entity.
    """
    try:
        payload = json.loads(_fernet().decrypt(cursor.encode()))
        if payload["e"] != entity:
            raise InvalidCursorError()
        return datetime.fromisoformat(payload["t"]), int(payload["i"])
    except (InvalidToken, ValueError, KeyError, TypeError) as e:
        raise InvalidCursorError() from e


def to_db_time(value: datetime) -> datetime:
    """Converts a request timestamp to the DB's naive UTC; naive input is taken as UTC."""
    return value.astimezone(UTC).replace(tzinfo=None) if value.tzinfo else value


def _normalise(raw: str | None) -> str:
    return " ".join((raw or "").split()).lower()


def grade_band(raw: str | None) -> str | None:
    """Maps a profile grade to its band, or None when unmapped."""
    return settings.analytics_grade_bands.get(_normalise(raw))


def nation(raw: str | None) -> str | None:
    """Maps a profile region to its nation, or None when unmapped."""
    return settings.analytics_nations.get(_normalise(raw))
