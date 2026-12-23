from datetime import datetime
from typing import Annotated

from fastapi import APIRouter, Depends, Query

from app.analytics import service
from app.analytics.schemas import (
    AnalyticsPage,
    ChatClassificationRow,
    ChatRow,
    DocumentUploadRow,
    LlmCallRow,
    MessageRow,
    ModelRow,
    ToolCallRow,
    UserRow,
)
from app.analytics.utils import require_analytics_configured
from app.api.endpoints import ENDPOINTS
from app.auth.jwt import require_scope
from app.config import settings
from app.database.replica import ReplicaDbSession

router = APIRouter(dependencies=[Depends(require_scope("analytics:read")), Depends(require_analytics_configured)])

Since = Annotated[
    datetime | None,
    Query(description="Start a pull from rows at or after this time. Naive times are UTC."),
]
Cursor = Annotated[str | None, Query(description="Continue a pull from a previous page's next_cursor.")]
Limit = Annotated[int, Query(ge=1, le=settings.analytics_page_limit_max)]


@router.get(ENDPOINTS.ANALYTICS_USERS, response_model=AnalyticsPage[UserRow])
async def export_users(
    db_session: ReplicaDbSession,
    since: Since = None,
    cursor: Cursor = None,
    limit: Limit = settings.analytics_page_limit_default,
) -> AnalyticsPage[UserRow]:
    """Users with their banded profile, paged on updated_at."""
    return AnalyticsPage[UserRow](**await service.export_page(db_session, "users", since, cursor, limit))


@router.get(ENDPOINTS.ANALYTICS_CHATS, response_model=AnalyticsPage[ChatRow])
async def export_chats(
    db_session: ReplicaDbSession,
    since: Since = None,
    cursor: Cursor = None,
    limit: Limit = settings.analytics_page_limit_default,
) -> AnalyticsPage[ChatRow]:
    """Chats, deleted ones included, paged on created_at. Re-read from the start to pick up changed project_id."""
    return AnalyticsPage[ChatRow](**await service.export_page(db_session, "chats", since, cursor, limit))


@router.get(ENDPOINTS.ANALYTICS_CHAT_CLASSIFICATIONS, response_model=AnalyticsPage[ChatClassificationRow])
async def export_chat_classifications(
    db_session: ReplicaDbSession,
    since: Since = None,
    cursor: Cursor = None,
    limit: Limit = settings.analytics_page_limit_default,
) -> AnalyticsPage[ChatClassificationRow]:
    """Chat classification events, paged on updated_at."""
    return AnalyticsPage[ChatClassificationRow](
        **await service.export_page(db_session, "chat-classifications", since, cursor, limit)
    )


@router.get(ENDPOINTS.ANALYTICS_MESSAGES, response_model=AnalyticsPage[MessageRow])
async def export_messages(
    db_session: ReplicaDbSession,
    since: Since = None,
    cursor: Cursor = None,
    limit: Limit = settings.analytics_page_limit_default,
) -> AnalyticsPage[MessageRow]:
    """Messages without content, paged on created_at. Insert-only: later changes aren't re-sent.

    Messages from the last hour are withheld until their turn is certain to have finished.
    """
    return AnalyticsPage[MessageRow](**await service.export_page(db_session, "messages", since, cursor, limit))


@router.get(ENDPOINTS.ANALYTICS_TOOL_CALLS, response_model=AnalyticsPage[ToolCallRow])
async def export_tool_calls(
    db_session: ReplicaDbSession,
    since: Since = None,
    cursor: Cursor = None,
    limit: Limit = settings.analytics_page_limit_default,
) -> AnalyticsPage[ToolCallRow]:
    """Tool calls without arguments, paged on created_at."""
    return AnalyticsPage[ToolCallRow](**await service.export_page(db_session, "tool-calls", since, cursor, limit))


@router.get(ENDPOINTS.ANALYTICS_LLM_CALLS, response_model=AnalyticsPage[LlmCallRow])
async def export_llm_calls(
    db_session: ReplicaDbSession,
    since: Since = None,
    cursor: Cursor = None,
    limit: Limit = settings.analytics_page_limit_default,
) -> AnalyticsPage[LlmCallRow]:
    """Every logged model call with tokens and cost, paged on created_at."""
    return AnalyticsPage[LlmCallRow](**await service.export_page(db_session, "llm-calls", since, cursor, limit))


@router.get(ENDPOINTS.ANALYTICS_DOCUMENT_UPLOADS, response_model=AnalyticsPage[DocumentUploadRow])
async def export_document_uploads(
    db_session: ReplicaDbSession,
    since: Since = None,
    cursor: Cursor = None,
    limit: Limit = settings.analytics_page_limit_default,
) -> AnalyticsPage[DocumentUploadRow]:
    """Document uploads by user, paged on created_at."""
    return AnalyticsPage[DocumentUploadRow](
        **await service.export_page(db_session, "document-uploads", since, cursor, limit)
    )


@router.get(ENDPOINTS.ANALYTICS_MODELS, response_model=AnalyticsPage[ModelRow])
async def export_models(
    db_session: ReplicaDbSession,
    since: Since = None,
    cursor: Cursor = None,
    limit: Limit = settings.analytics_page_limit_default,
) -> AnalyticsPage[ModelRow]:
    """Models and prices, paged on updated_at. IDs are internal, since models aren't personal data."""
    return AnalyticsPage[ModelRow](**await service.export_page(db_session, "models", since, cursor, limit))
