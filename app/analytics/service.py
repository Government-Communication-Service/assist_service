from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from sqlalchemy import RowMapping
from sqlalchemy.ext.asyncio import AsyncSession

from app.analytics import queries
from app.analytics.exceptions import CursorAndSinceError
from app.analytics.utils import decode_cursor, encode_cursor, grade_band, nation, pseudonym, to_db_time
from app.config import settings

EPOCH = datetime(1970, 1, 1)


def _user_profile(row: dict[str, Any]) -> dict[str, Any]:
    """Replaces the raw grade and region with their bands."""
    banded = {key: value for key, value in row.items() if key not in ("grade", "region")}
    return banded | {
        "grade_band": grade_band(row["grade"]),
        "nation": nation(row["region"]),
        "bands_version": settings.analytics_bands_version,
    }


@dataclass(frozen=True)
class ExportEntity:
    """How one entity is queried and which of its columns become pseudonyms (column -> domain)."""

    query: Callable[[], queries.ExportQuery]
    pseudonyms: dict[str, str]
    transform: Callable[[dict[str, Any]], dict[str, Any]] | None = field(default=None)
    margin_setting: str = "analytics_safety_margin_seconds"


ENTITIES: dict[str, ExportEntity] = {
    "users": ExportEntity(queries.users_query, {"id": "user"}, _user_profile),
    "chats": ExportEntity(queries.chats_query, {"id": "chat", "user_id": "user", "project_id": "project"}),
    "chat-classifications": ExportEntity(
        queries.chat_classifications_query, {"id": "chat_classification_mapping", "chat_id": "chat"}
    ),
    "messages": ExportEntity(
        queries.messages_query,
        {"id": "message", "chat_id": "chat", "parent_message_id": "message"},
        margin_setting="analytics_message_safety_margin_seconds",
    ),
    "tool-calls": ExportEntity(
        queries.tool_calls_query,
        {"id": "tool_call", "message_id": "message", "llm_internal_response_id": "llm_internal_response"},
    ),
    "llm-calls": ExportEntity(
        queries.llm_calls_query, {"id": "llm_internal_response", "chat_id": "chat", "message_id": "message"}
    ),
    "document-uploads": ExportEntity(
        queries.document_uploads_query,
        {"id": "document_user_mapping", "document_id": "document", "user_id": "user"},
    ),
    "models": ExportEntity(queries.models_query, {}),
}


def _export_row(entity: ExportEntity, row: RowMapping) -> dict[str, Any]:
    exported = {
        key: pseudonym(entity.pseudonyms[key], value) if key in entity.pseudonyms else value
        for key, value in row.items()
        if not key.startswith("_page_")
    }
    return entity.transform(exported) if entity.transform else exported


async def export_page(
    db_session: AsyncSession,
    entity_name: str,
    since: datetime | None,
    cursor: str | None,
    limit: int,
) -> dict[str, Any]:
    """Reads one page of an entity in (timestamp, id) order, with pseudonymous IDs.

    Args:
        db_session: A read-only replica session.
        entity_name: A key of ENTITIES.
        since: Start from rows at or after this time. Mutually exclusive with `cursor`.
        cursor: Continue after the position a previous page returned.
        limit: Maximum rows in the page.

    Returns:
        A dict matching AnalyticsPage. next_cursor is always set; on an empty page it repeats the start.

    Raises:
        CursorAndSinceError: Both `since` and `cursor` were sent.
        InvalidCursorError: The cursor is invalid or for another entity.
    """
    if since is not None and cursor is not None:
        raise CursorAndSinceError()
    entity = ENTITIES[entity_name]
    if cursor is not None:
        after = decode_cursor(entity_name, cursor)
    else:
        after = (to_db_time(since) if since else EPOCH, 0)

    cutoff = await queries.get_cutoff(db_session, getattr(settings, entity.margin_setting))
    fetched = await queries.fetch_page(db_session, entity.query(), after, cutoff, limit)
    page = fetched[:limit]
    last = (page[-1]["_page_ts"], page[-1]["_page_id"]) if page else after
    return {
        "entity": entity_name,
        "observed_until": cutoff,
        "next_cursor": encode_cursor(entity_name, *last),
        "has_more": len(fetched) > limit,
        "rows": [_export_row(entity, row) for row in page],
    }
