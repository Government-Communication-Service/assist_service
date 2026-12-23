from datetime import UTC, datetime
from decimal import Decimal
from typing import Annotated

from pydantic import BaseModel, PlainSerializer

# The DB stores naive UTC; the API states the zone explicitly.
DbTime = Annotated[
    datetime,
    PlainSerializer(lambda value: value.replace(tzinfo=UTC).isoformat().replace("+00:00", "Z"), return_type=str),
]
Cost = Annotated[
    Decimal | None, PlainSerializer(lambda value: None if value is None else str(value), return_type=str | None)
]
Pseudonym = str


class AnalyticsPage[RowT: BaseModel](BaseModel):
    """One page of an analytics export."""

    entity: str
    observed_until: DbTime
    next_cursor: str
    has_more: bool
    rows: list[RowT]


class UserRow(BaseModel):
    id: Pseudonym
    created_at: DbTime
    updated_at: DbTime
    organisation: str | None
    grade_band: str | None
    nation: str | None
    communicator_role: bool | None
    bands_version: str


class ChatRow(BaseModel):
    id: Pseudonym
    user_id: Pseudonym
    created_at: DbTime
    updated_at: DbTime
    use_case_id: int | None
    project_id: Pseudonym | None
    from_open_chat: bool


class ChatClassificationRow(BaseModel):
    id: Pseudonym
    chat_id: Pseudonym
    classification_id: int | None
    task_type: str | None
    discipline: str | None
    created_at: DbTime
    updated_at: DbTime


class MessageRow(BaseModel):
    id: Pseudonym
    chat_id: Pseudonym
    parent_message_id: Pseudonym | None
    role: str
    content_chars: int | None
    tokens: int
    cache_read_tokens: int | None
    cache_write_tokens: int | None
    completion_cost: Cost
    llm_id: int | None
    interrupted: bool
    created_at: DbTime


class ToolCallRow(BaseModel):
    id: Pseudonym
    message_id: Pseudonym
    llm_internal_response_id: Pseudonym | None
    iteration: int
    tool_name: str
    is_error: bool
    duration_ms: int
    result_chars: int
    created_at: DbTime


class LlmCallRow(BaseModel):
    id: Pseudonym
    llm_id: int
    purpose: str | None
    chat_id: Pseudonym | None
    message_id: Pseudonym | None
    tokens_in: int
    tokens_out: int
    cache_read_tokens: int | None
    cache_write_tokens: int | None
    completion_cost: Cost
    created_at: DbTime


class DocumentUploadRow(BaseModel):
    id: Pseudonym
    document_id: Pseudonym
    user_id: Pseudonym
    is_central: bool
    created_at: DbTime


class ModelRow(BaseModel):
    id: int
    model: str
    provider: str
    input_cost_per_token: float | None
    output_cost_per_token: float | None
    cache_read_cost_multiplier: float | None
    created_at: DbTime
    updated_at: DbTime
