from sqlalchemy import func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.database.models import JwtTrustedKey


async def get_active_jwt_key(db_session: AsyncSession, kid: str) -> JwtTrustedKey | None:
    """Returns the live trusted key with this kid whose not_before has passed, or None."""
    stmt = select(JwtTrustedKey).where(
        JwtTrustedKey.kid == kid,
        JwtTrustedKey.deleted_at.is_(None),
        or_(JwtTrustedKey.not_before.is_(None), JwtTrustedKey.not_before <= func.now()),
    )
    return (await db_session.execute(stmt)).scalar_one_or_none()
