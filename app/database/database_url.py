import logging
import ssl

from app.certs import RDS_CA_BUNDLE_PATH
from app.config import settings

logger = logging.getLogger(__name__)


def database_url() -> str:
    pw = settings.postgres_password.get_secret_value()
    logger.debug("Using sync database url")
    url = f"postgresql+psycopg2://{settings.postgres_user}:{pw}@{settings.postgres_host}:{settings.postgres_port}/{settings.postgres_db}"
    if settings.postgres_verify_ssl:
        return f"{url}?sslmode=verify-full&sslrootcert={RDS_CA_BUNDLE_PATH}"
    return url


def async_database_url(host: str | None = None) -> str:
    """Returns the asyncpg URL for `host`, or for `postgres_host` when it's None."""
    pw = settings.postgres_password.get_secret_value()
    logger.debug("Using async database url")
    resolved_host = host or settings.postgres_host
    return f"postgresql+asyncpg://{settings.postgres_user}:{pw}@{resolved_host}:{settings.postgres_port}/{settings.postgres_db}"


def async_connect_args() -> dict[str, ssl.SSLContext]:
    """Returns asyncpg connect arguments.

    Returns:
        A TLS context that verifies the server against the RDS CA bundle when
        postgres_verify_ssl is set, otherwise nothing (the driver's default).
    """
    if not settings.postgres_verify_ssl:
        return {}
    return {"ssl": ssl.create_default_context(cafile=RDS_CA_BUNDLE_PATH)}
