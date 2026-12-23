from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime

from sqlalchemy import Column, RowMapping, Select, case, func, select, text, tuple_
from sqlalchemy.ext.asyncio import AsyncSession

from app.database.models import (
    LLM,
    Chat,
    ChatClassificationMapping,
    Document,
    DocumentUserMapping,
    LlmInternalResponse,
    Message,
    ToolCall,
    User,
)


@dataclass(frozen=True)
class ExportQuery:
    """The columns an entity exports and the (timestamp, id) pair it pages on."""

    stmt: Select
    ts_col: Column
    id_col: Column


def users_query() -> ExportQuery:
    """Users, with raw grade and region for banding."""
    stmt = select(
        User.id,
        User.created_at,
        User.updated_at,
        User.organisation,
        User.grade,
        User.region,
        User.communicator_role,
    )
    return ExportQuery(stmt, User.updated_at, User.id)


def chats_query() -> ExportQuery:
    """Chats, without titles. Paged on created_at, so later changes (such as project_id) need a full re-read."""
    stmt = select(
        Chat.id,
        Chat.user_id,
        Chat.created_at,
        Chat.updated_at,
        Chat.use_case_id,
        Chat.project_id,
        Chat.from_open_chat,
    )
    return ExportQuery(stmt, Chat.created_at, Chat.id)


def chat_classifications_query() -> ExportQuery:
    """Every classification event for every chat."""
    stmt = select(
        ChatClassificationMapping.id,
        ChatClassificationMapping.chat_id,
        ChatClassificationMapping.classification_id,
        ChatClassificationMapping.task_type,
        ChatClassificationMapping.discipline,
        ChatClassificationMapping.created_at,
        ChatClassificationMapping.updated_at,
    )
    return ExportQuery(stmt, ChatClassificationMapping.updated_at, ChatClassificationMapping.id)


def messages_query() -> ExportQuery:
    """Messages with their length but not their content. Length is null once the content is deleted."""
    stmt = select(
        Message.id,
        Message.chat_id,
        Message.parent_message_id,
        Message.role,
        case((Message.deleted_at.is_(None), func.char_length(Message.content)), else_=None).label("content_chars"),
        Message.tokens,
        Message.cache_read_tokens,
        Message.cache_write_tokens,
        Message.completion_cost,
        Message.llm_id,
        Message.interrupted,
        Message.created_at,
    )
    return ExportQuery(stmt, Message.created_at, Message.id)


def tool_calls_query() -> ExportQuery:
    """Tool calls without their arguments."""
    stmt = select(
        ToolCall.id,
        ToolCall.message_id,
        ToolCall.llm_internal_response_id,
        ToolCall.iteration,
        ToolCall.tool_name,
        ToolCall.is_error,
        ToolCall.duration_ms,
        ToolCall.result_chars,
        ToolCall.created_at,
    )
    return ExportQuery(stmt, ToolCall.created_at, ToolCall.id)


def llm_calls_query() -> ExportQuery:
    """Every logged model call, without its content."""
    stmt = select(
        LlmInternalResponse.id,
        LlmInternalResponse.llm_id,
        LlmInternalResponse.purpose,
        LlmInternalResponse.chat_id,
        LlmInternalResponse.message_id,
        LlmInternalResponse.tokens_in,
        LlmInternalResponse.tokens_out,
        LlmInternalResponse.cache_read_tokens,
        LlmInternalResponse.cache_write_tokens,
        LlmInternalResponse.completion_cost,
        LlmInternalResponse.created_at,
    )
    return ExportQuery(stmt, LlmInternalResponse.created_at, LlmInternalResponse.id)


def document_uploads_query() -> ExportQuery:
    """Links between users and the documents they uploaded, without names or URLs."""
    stmt = select(
        DocumentUserMapping.id,
        DocumentUserMapping.document_id,
        DocumentUserMapping.user_id,
        Document.is_central,
        DocumentUserMapping.created_at,
    ).join(Document, Document.id == DocumentUserMapping.document_id)
    return ExportQuery(stmt, DocumentUserMapping.created_at, DocumentUserMapping.id)


def models_query() -> ExportQuery:
    """Models and their prices."""
    stmt = select(
        LLM.id,
        LLM.model,
        LLM.provider,
        LLM.input_cost_per_token,
        LLM.output_cost_per_token,
        LLM.cache_read_cost_multiplier,
        LLM.created_at,
        LLM.updated_at,
    )
    return ExportQuery(stmt, LLM.updated_at, LLM.id)


async def get_cutoff(db_session: AsyncSession, safety_margin_seconds: int) -> datetime:
    """Returns the time a page stops at: `safety_margin_seconds` before the DB was last known to be up to date.

    On a replica that's the commit time of the last replayed transaction, so lag moves the cutoff back.
    pg_last_xact_replay_timestamp() is null on a primary, which is always up to date. localtimestamp matches
    the CURRENT_TIMESTAMP defaults that fill created_at and updated_at.
    """
    stmt = text(
        "SELECT least(localtimestamp, pg_last_xact_replay_timestamp()::timestamp) - make_interval(secs => :margin)"
    )
    return (await db_session.execute(stmt, {"margin": safety_margin_seconds})).scalar_one()


async def fetch_page(
    db_session: AsyncSession,
    query: ExportQuery,
    after: tuple[datetime, int],
    cutoff: datetime,
    limit: int,
) -> Sequence[RowMapping]:
    """Returns up to `limit + 1` rows after `after`, in (timestamp, id) order, older than `cutoff`.

    The extra row tells the caller whether there's another page.
    """
    stmt = (
        query.stmt.add_columns(query.ts_col.label("_page_ts"), query.id_col.label("_page_id"))
        .where(tuple_(query.ts_col, query.id_col) > tuple_(*after), query.ts_col < cutoff)
        .order_by(query.ts_col, query.id_col)
        .limit(limit + 1)
    )
    return (await db_session.execute(stmt)).mappings().all()
