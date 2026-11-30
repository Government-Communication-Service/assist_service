from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import load_only

from app.database.models import Message


async def get_chat_history(db_session: AsyncSession, chat_id: int, compacted_up_to: int | None) -> list[Message]:
    """Return a chat's live messages, oldest first.

    Args:
        compacted_up_to: The compaction cut point. Messages up to it are replaced by the summary,
            so only id, role and content are loaded for them; reading any other column raises.
    """
    live = select(Message).where(Message.chat_id == chat_id, Message.deleted_at.is_(None))
    if compacted_up_to is None:
        return list(await db_session.scalars(live.order_by(Message.created_at)))
    compacted = await db_session.scalars(
        live.where(Message.id <= compacted_up_to)
        .options(load_only(Message.id, Message.role, Message.content, raiseload=True))
        .order_by(Message.created_at)
    )
    recent = await db_session.scalars(live.where(Message.id > compacted_up_to).order_by(Message.created_at))
    return [*compacted, *recent]
