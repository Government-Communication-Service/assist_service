from sqlalchemy import (
    DECIMAL,
    JSON,
    VARCHAR,
    Boolean,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    Numeric,
    String,
    Text,
    UniqueConstraint,
    create_engine,
    func,
    select,
)
from sqlalchemy.dialects.postgresql import ARRAY, UUID
from sqlalchemy.ext.declarative import declarative_base, declared_attr
from sqlalchemy.orm import column_property, relationship, sessionmaker
from sqlalchemy.sql import text

from .database_url import database_url


class CommonMixin:
    id = Column(Integer, primary_key=True, autoincrement=True)
    uuid = Column(UUID(as_uuid=True), server_default=text("uuid_generate_v4()"))
    created_at = Column(DateTime, server_default=text("CURRENT_TIMESTAMP"))
    updated_at = Column(
        DateTime,
        server_default=text("CURRENT_TIMESTAMP"),
        onupdate=text("CURRENT_TIMESTAMP"),
    )
    deleted_at = Column(DateTime, nullable=True)

    @declared_attr
    def __tablename__(cls):
        return cls.__name__.lower()

    def dict(self):
        return self.__dict__

    def client_response(self, extra=None):
        if extra is None:
            extra = {}
        data = {
            "uuid": str(self.uuid),
            "title": self.title if hasattr(self, "title") else None,
            "created_at": str(self.created_at),
            "updated_at": str(self.updated_at),
            **extra,
        }

        data = {k: v for k, v in data.items() if v is not None}

        return data


Base = declarative_base(cls=CommonMixin)


class User(Base):
    __tablename__ = "user"
    job_title = Column(String(255), nullable=True)
    region = Column(String(255), nullable=True)
    sector = Column(String(255), nullable=True)
    organisation = Column(String(255), nullable=True)
    grade = Column(String(255), nullable=True)
    communicator_role = Column(Boolean, nullable=True)

    def client_response(self):
        return {
            **super().client_response(),
            "job_title": self.job_title,
            "region": self.region,
            "sector": self.sector,
            "organisation": self.organisation,
            "grade": self.grade,
            "communicator_role": self.communicator_role,
        }


class UserChatOptions(Base):
    """Append-only log of a user's chat option changes.

    The latest live row holds the user's current options. A null option means the user has never set it,
    so it follows the default in app/config.py.
    """

    __tablename__ = "user_chat_options"
    __table_args__ = (
        Index(
            "ix_user_chat_options_user_id_created_at",
            "user_id",
            "created_at",
            postgresql_where=text("deleted_at IS NULL"),
        ),
    )
    user_id = Column(Integer, ForeignKey("user.id"), nullable=False)
    message_id = Column(Integer, ForeignKey("message.id"), nullable=True)
    use_rag = Column(Boolean, nullable=True)
    use_gov_uk_search_api = Column(Boolean, nullable=True)
    use_smart_targets = Column(Boolean, nullable=True)


class UserGroup(Base):
    __tablename__ = "user_group"
    group = Column(String(255), nullable=False)

    def client_response(self):
        return {
            **super().client_response(),
            "group": self.group,
        }


class LLM(Base):
    __tablename__ = "llm"
    model = Column(String(255), nullable=False)
    provider = Column(String(255), nullable=False)
    input_cost_per_token = Column(Float, nullable=True)
    output_cost_per_token = Column(Float, nullable=True)
    # Overrides settings.cache_read_cost_multiplier for this model when set.
    cache_read_cost_multiplier = Column(Float, nullable=True)
    max_tokens = Column(Integer, nullable=True)

    def client_response(self):
        return {
            **super().client_response(),
            "model": self.model,
            "provider": self.provider,
        }


class AuthSession(Base):
    __tablename__ = "auth_session"
    user_id = Column(Integer, ForeignKey("user.id"), nullable=False)
    job_title = Column(String(255), nullable=True)
    region = Column(String(255), nullable=True)
    sector = Column(String(255), nullable=True)
    organisation = Column(String(255), nullable=True)
    grade = Column(String(255), nullable=True)
    communicator_role = Column(Boolean, nullable=True)

    def client_response(self):
        return {
            **super().client_response(),
            "user_id": self.user_id,
            "job_title": self.job_title,
            "region": self.region,
            "sector": self.sector,
            "organisation": self.organisation,
            "grade": self.grade,
            "communicator_role": self.communicator_role,
        }


class Project(Base):
    """A user-owned folder that groups chats. A chat belongs to at most one project."""

    __tablename__ = "project"
    user_id = Column(Integer, ForeignKey("user.id"), nullable=False)
    name = Column(String(255), nullable=False)
    description = Column(Text, nullable=True)


class Chat(Base):
    __tablename__ = "chat"
    user_id = Column(Integer, ForeignKey("user.id"), nullable=False)
    use_case_id = Column(Integer, ForeignKey("use_case.id"))
    project_id = Column(Integer, ForeignKey("project.id", name="fk_chat_project_id_project"), nullable=True)
    title = Column(String(255), nullable=False, default="Default title")
    from_open_chat = Column(Boolean, nullable=False)
    use_rag = Column(Boolean, nullable=True, server_default="true")
    use_gov_uk_search_api = Column(Boolean, nullable=True, server_default="false")
    use_smart_targets = Column(Boolean, nullable=True, server_default="false")
    favourite = Column(Boolean, nullable=False, server_default="false")
    share = Column(Boolean, nullable=False, server_default="false")
    share_code = Column(String(10), nullable=True)
    share_private = Column(Boolean, nullable=False, server_default="false")

    # Loaded with every Chat select (no lazy load), so responses can expose the project's public UUID.
    # A deleted project reads as no project. Deleting one detaches its chats, so this is a backstop.
    project_uuid = column_property(
        select(Project.uuid)
        .where(Project.id == project_id, Project.deleted_at.is_(None))
        .correlate_except(Project)
        .scalar_subquery()
    )

    def client_response(self):
        response = super().client_response(
            {
                "from_open_chat": self.from_open_chat,
                "title": self.title,
                "use_rag": self.use_rag,
                "use_gov_uk_search_api": self.use_gov_uk_search_api,
                "use_smart_targets": self.use_smart_targets,
                "favourite": self.favourite,
                "share": self.share,
                "share_code": self.share_code,
                "share_private": self.share_private,
            }
        )
        # Added after CommonMixin drops None values, so a chat outside any project sends "project_uuid": null.
        # Only when loaded: UPDATE/INSERT ... RETURNING(Chat) doesn't populate it, and reading it then would
        # trigger a lazy load, which fails on async or detached instances.
        if "project_uuid" in self.__dict__:
            project_uuid = self.__dict__["project_uuid"]
            response["project_uuid"] = str(project_uuid) if project_uuid else None
        return response

    chat_document_mapping = relationship("ChatDocumentMapping", back_populates="chat")
    messages = relationship("Message", back_populates="chat")


# Maps the users allowed to view a privately shared chat (chat.share_private = true).
# The chat owner manages this list; it has no effect on public shares.
class ChatShareUserMapping(Base):
    __tablename__ = "chat_share_user_mapping"

    chat_id = Column(Integer, ForeignKey("chat.id"), nullable=False)
    user_id = Column(Integer, ForeignKey("user.id"), nullable=False)
    # When the user was told (via the frontend's notify email) that the chat was shared with
    # them; null until the owner triggers a notification. Removing the user deletes the row,
    # so re-adding them starts with a fresh, un-notified state.
    notified_at = Column(DateTime, nullable=True)

    __table_args__ = (UniqueConstraint("chat_id", "user_id", name="uq_chat_share_user_mapping_chat_id_user_id"),)

    def client_response(self):
        return {
            **super().client_response(),
            "chat_id": self.chat_id,
            "user_id": self.user_id,
            "notified_at": str(self.notified_at) if self.notified_at else None,
        }


class Message(Base):
    __tablename__ = "message"
    chat_id = Column(Integer, ForeignKey("chat.id"), nullable=False)
    content = Column(Text, nullable=False)
    content_enhanced_with_rag = Column(Text, nullable=True)
    citation = Column(Text, nullable=True)
    sources = Column(Text, nullable=True)
    role = Column(Text, nullable=False)
    tokens = Column(Integer, nullable=False)
    cache_read_tokens = Column(Integer, nullable=True)
    cache_write_tokens = Column(Integer, nullable=True)
    auth_session_id = Column(Integer, ForeignKey("auth_session.id"), nullable=False)
    parent_message_id = Column(Integer, ForeignKey("message.id"), nullable=True)
    redaction_id = Column(Integer, ForeignKey("redaction.id"))
    interrupted = Column(Boolean, nullable=False)
    completion_cost = Column(Numeric, nullable=True)
    llm_id = Column(Integer, ForeignKey("llm.id"), nullable=True)
    # Legacy per-message compaction summary. No longer written or read — superseded by
    # ChatCompaction. Retained so historical rows survive; safe to drop in a later migration.
    summary = Column(Text, nullable=True)
    summary_llm_response_id = Column(Integer, ForeignKey("llm_internal_response.id"), nullable=True)
    # The exact API messages this row stands for, replayed verbatim. On assistant rows: every
    # message the agent loop appended this turn (tool_use turns, tool_result turns, final answer).
    # On user rows: this turn's context block plus the user's query, exactly as sent.
    # JSON, not JSONB: JSONB reorders keys, which breaks byte-identical replay (prompt cache).
    raw_messages = Column(JSON, nullable=True)
    cache_read_tokens = Column(Integer, nullable=True)
    cache_write_tokens = Column(Integer, nullable=True)
    chat = relationship("Chat", back_populates="messages")

    def client_response(self):
        return super().client_response(
            {
                "content": self.content,
                "role": self.role,
                "redaction_id": self.redaction_id,
                "interrupted": self.interrupted,
                "citation": self.citation,
            },
        )


class ChatCompaction(Base):
    """A single summary standing in for a chat's history up to a cut point.

    Replaces the old per-message summaries: everything at or before `up_to_message_id` is
    represented by `summary`, and later messages are sent verbatim. Rows are kept rather
    than overwritten so the compaction history and its cost stay auditable.
    """

    __tablename__ = "chat_compaction"

    chat_id = Column(Integer, ForeignKey("chat.id"), nullable=False)
    # Everything at or before this message is covered by the summary.
    up_to_message_id = Column(Integer, ForeignKey("message.id"), nullable=False)
    summary = Column(Text, nullable=False)
    prefix_tokens_at_compaction = Column(Integer, nullable=True)
    summary_tokens = Column(Integer, nullable=True)
    # Usage from the compaction call
    summary_cache_read_tokens = Column(Integer, nullable=True)
    summary_cache_write_tokens = Column(Integer, nullable=True)
    llm_internal_response_id = Column(Integer, ForeignKey("llm_internal_response.id"), nullable=True)

    __table_args__ = (Index("idx_chat_compaction_chat_deleted_created", "chat_id", "deleted_at", "created_at"),)


class ChatCompactionLock(Base):
    """Ensures only one compaction runs at a time for a given chat, across all workers.

    A held lock older than `compaction_lock_stale_after_minutes` is treated as abandoned
    (worker crash) and can be reacquired — there is no separate cleanup job, the check lives
    entirely in the acquire query's WHERE clause.
    """

    __tablename__ = "chat_compaction_lock"

    chat_id = Column(Integer, ForeignKey("chat.id"), nullable=False)
    compaction_lock = Column(Boolean, nullable=False, server_default="false")
    locked_at = Column(DateTime, nullable=True)

    __table_args__ = (UniqueConstraint("chat_id", name="uq_chat_compaction_lock_chat_id"),)


class Redaction(Base):
    __tablename__ = "redaction"
    redacted = Column(Boolean, nullable=False)
    alert_level = Column(Integer, nullable=False)
    alert_message = Column(Text, nullable=False)
    redaction_reason = Column(String(255), nullable=False)

    def client_response(self):
        return {
            **super().client_response(),
            "redacted": self.redacted,
            "alert_level": self.alert_level,
            "alert_message": self.alert_message,
            "redaction_message": None,
            "redaction_alert_level": None,
        }


class MessageUserGroupMapping(Base):
    __tablename__ = "message_user_group_mapping"
    message_id = Column(Integer, ForeignKey("message.id"), nullable=False)
    user_group_id = Column(Integer, ForeignKey("user_group.id"), nullable=False)

    def client_response(self):
        return {
            **super().client_response(),
            "message_id": self.message_id,
            "user_group_id": self.user_group_id,
        }


class Feedback(Base):
    __tablename__ = "feedback"
    message_id = Column(Integer, ForeignKey("message.id"), nullable=False)
    feedback_score_id = Column(Integer, ForeignKey("feedback_score.id"))
    feedback_label_id = Column(Integer, ForeignKey("feedback_label.id"), nullable=False)
    freetext = Column(Text)

    def client_response(self):
        return {
            **super().client_response(),
            "message_id": self.message_id,
            "feedback_score_id": self.feedback_score_id,
            "feedback_label_id": self.feedback_label_id,
            "freetext": self.freetext,
        }


class FeedbackScore(Base):
    __tablename__ = "feedback_score"
    score = Column(String(255), nullable=False)

    def client_response(self):
        return {
            **super().client_response(),
            "score": self.score,
        }


class FeedbackLabel(Base):
    __tablename__ = "feedback_label"
    label = Column(String(255), nullable=False)

    def client_response(self):
        return {
            **super().client_response(),
            "label": self.label,
        }


class Theme(Base):
    __tablename__ = "theme"
    title = Column(Text, nullable=False)
    subtitle = Column(Text, nullable=False)
    position = Column(
        Integer, nullable=True
    )  # The 'position' column is to ensure that the order of records is explicit.
    # This is to avoid a situation where themes / use cases are shown in a random order on the frontend.

    # Banner fields for showing "new" or "updated" banners
    show_update_banner = Column(Boolean, nullable=False, server_default="false")
    banner_type = Column(String(20), nullable=True)  # "new" or "updated"
    banner_until = Column(DateTime, nullable=True)

    def client_response(self):
        return super().client_response(
            {
                "title": self.title,
                "subtitle": self.subtitle,
                "position": self.position,
                "show_update_banner": self.show_update_banner,
                "banner_type": self.banner_type,
                "banner_until": str(self.banner_until) if self.banner_until else None,
            }
        )

    def __str__(self):
        return f"title: {self.title}; subtitle: {self.subtitle}; position: {self.position}"


class UseCase(Base):
    __tablename__ = "use_case"
    theme_id = Column(Integer, ForeignKey("theme.id"), nullable=False)
    title = Column(Text, nullable=False)
    system_prompt = Column(Text, nullable=True)
    instruction = Column(Text, nullable=False)
    user_input_form = Column(Text, nullable=False)
    position = Column(
        Integer, nullable=True
    )  # The 'position' column is to ensure that the order of records is explicit

    # Banner fields for showing "new" or "updated" banners
    show_update_banner = Column(Boolean, nullable=False, server_default="false")
    banner_type = Column(String(20), nullable=True)  # "new" or "updated"
    banner_until = Column(DateTime, nullable=True)

    def client_response(self, theme_uuid=None):
        return super().client_response(
            {
                "theme_uuid": theme_uuid,
                "title": self.title,
                "instruction": self.instruction,
                "user_input_form": self.user_input_form,
                "position": self.position,
                "show_update_banner": self.show_update_banner,
                "banner_type": self.banner_type,
                "banner_until": str(self.banner_until) if self.banner_until else None,
            }
        )


class UserAction(Base):
    __tablename__ = "user_action"
    user_id = Column(Integer, ForeignKey("user.id"), nullable=False)
    auth_session_id = Column(Integer, ForeignKey("auth_session.id"), nullable=False)
    action_type_id = Column(Integer, ForeignKey("action_type.id"), nullable=False)
    action_properties = Column(JSON)


class ActionType(Base):
    __tablename__ = "action_type"
    action_name = Column(String(255), nullable=True)


### RAG models
# The first three classes (SearchIndex, RewrittenQuery and DocumentChunk) represent real data objects.


# The search index represents the OpenSearch index.
# The OpenSearch index contains a set of document chunks. Searches within an index are limited
# to the document chunks in that index.
class SearchIndex(Base):
    __tablename__ = "search_index"

    name = Column(String(255), nullable=False)
    description = Column(Text, nullable=True)


# A document chunk is a section of a document.
# At runtime, the content is searched and given an opensearch score.
class DocumentChunk(Base):
    __tablename__ = "document_chunk"

    search_index_id = Column(Integer, ForeignKey("search_index.id"), nullable=False)
    document_id = Column(Integer, ForeignKey("document.id"), nullable=False)
    name = Column(Text, nullable=False)
    content = Column(Text, nullable=False)
    id_opensearch = Column(
        String(255),
        nullable=False,
    )  # This is not an ID anywhere in the PostgreSQL database, but it is the id in the opensearch index.

    # Postgres creates no index for a foreign key, and without one every deletion scanned the
    # whole table. Partial because every live query on document_id also filters deleted_at.
    __table_args__ = (
        Index(
            "idx_document_chunk_document_id_active",
            "document_id",
            postgresql_include=["id_opensearch"],
            postgresql_where=text("deleted_at IS NULL"),
        ),
    )

    def __str__(self):
        return f"name=('{self.name}'), content_truncated=('{self.content[0:20]}...{self.content[-20]}')"


# A document is the original document that was chunked
class Document(Base):
    __tablename__ = "document"

    name = Column(String(255), nullable=False)
    description = Column(Text)
    url = Column(Text)
    is_central = Column(Boolean, nullable=False)
    user_mappings = relationship("DocumentUserMapping", back_populates="document")
    chat_document_mapping = relationship("ChatDocumentMapping", back_populates="document")


class DocumentUserMapping(Base):
    __tablename__ = "document_user_mapping"

    document_id = Column(Integer, ForeignKey("document.id"), nullable=False, primary_key=True)
    user_id = Column(Integer, ForeignKey("user.id"), nullable=False, primary_key=True)
    auth_session_id = Column(Integer, ForeignKey("auth_session.id"), nullable=False)
    expired_at = Column(DateTime, server_default=text("CURRENT_TIMESTAMP"))
    document = relationship("Document", back_populates="user_mappings")
    last_used = Column(DateTime)


class ChatDocumentMapping(Base):
    __tablename__ = "chat_document_mapping"

    chat_id = Column(Integer, ForeignKey("chat.id"), primary_key=True)
    document_uuid = Column(UUID(as_uuid=True), ForeignKey("document.uuid"), primary_key=True)

    chat = relationship("Chat", back_populates="chat_document_mapping")
    document = relationship("Document", back_populates="chat_document_mapping")


# A rewritten query is when an LLM takes the user query and re-writes it so that it performs better in OpenSearch.
class RewrittenQuery(Base):
    __tablename__ = "rewritten_query"

    search_index_id = Column(Integer, ForeignKey("search_index.id"), nullable=False)
    message_id = Column(Integer, ForeignKey("message.id"), nullable=False)
    llm_internal_response_id = Column(Integer, ForeignKey("llm_internal_response.id"), nullable=True)
    content = Column(Text, nullable=False)


# The following mapping tables are used to record the journey through the RAG pipeline.


# This mapping table links the users message to the document chunks that were retrieved.
# The table includes information about the final relevance of the document chunk as determined by an LLM.
class MessageDocumentChunkMapping(Base):
    __tablename__ = "message_document_chunk_mapping"

    message_id = Column(Integer, ForeignKey("message.id"), nullable=False)
    document_chunk_id = Column(Integer, ForeignKey("document_chunk.id"), nullable=False)
    llm_internal_response_id = Column(Integer, ForeignKey("llm_internal_response.id"))
    opensearch_score = Column(Float, nullable=False)
    use_document_chunk = Column(Boolean)


# This mapping table links the user message to the search indexes considered by the RAG chain.
# The table contains information about whether the LLM thought the index was relevant.
class MessageSearchIndexMapping(Base):
    __tablename__ = "message_search_index_mapping"

    search_index_id = Column(Integer, ForeignKey("search_index.id"), nullable=False)
    message_id = Column(Integer, ForeignKey("message.id"), nullable=False)
    llm_internal_response_id = Column(Integer, ForeignKey("llm_internal_response.id"))
    use_index = Column(Boolean, nullable=False)


# The following 2 tables are to help record and manage the internal LLM calls.

# The llm internal response is a way to record the exact tokens from an internal llm call alongside the completion cost
# and the number of tokens in the response.


# The system prompt is an instruction given to an LLM.
class SystemPrompt(Base):
    __tablename__ = "system_prompt"

    name = Column(VARCHAR(255), nullable=False)
    content = Column(Text, nullable=False)


class LlmInternalResponse(Base):
    __tablename__ = "llm_internal_response"

    llm_id = Column(Integer, ForeignKey("llm.id"), nullable=False)
    system_prompt_id = Column(Integer, ForeignKey("system_prompt.id"), nullable=True)
    content = Column(Text, nullable=False)
    tokens_in = Column(Integer, nullable=False)
    tokens_out = Column(Integer, nullable=False)
    cache_read_tokens = Column(Integer, nullable=True)
    cache_write_tokens = Column(Integer, nullable=True)
    completion_cost = Column(DECIMAL(precision=10, scale=8), nullable=False)
    # What the call was for (e.g. "chat_loop", "title"). Free text, so new call types need no migration.
    purpose = Column(Text, nullable=True)
    # Best-effort context: null when the call site couldn't supply it.
    chat_id = Column(Integer, ForeignKey("chat.id"), nullable=True, index=True)
    # The user message of the turn the call served, not the assistant reply (which doesn't exist yet).
    message_id = Column(Integer, ForeignKey("message.id"), nullable=True)


class ToolCall(Base):
    """One tool_use block from the chat agent loop and what happened to it."""

    __tablename__ = "tool_call"

    # The assistant message for the turn.
    message_id = Column(Integer, ForeignKey("message.id"), nullable=False)
    # The logged model call that requested the tool.
    llm_internal_response_id = Column(Integer, ForeignKey("llm_internal_response.id"), nullable=True)
    iteration = Column(Integer, nullable=False)
    tool_use_id = Column(Text, nullable=False)
    tool_name = Column(Text, nullable=False)
    # Validated arguments; null if the input didn't validate or the tool was unknown.
    args = Column(JSON, nullable=True)
    is_error = Column(Boolean, nullable=False)
    duration_ms = Column(Integer, nullable=False)
    result_chars = Column(Integer, nullable=False)

    __table_args__ = (Index("idx_tool_call_message_id", "message_id"),)


# The user prompt is an LLM prompt stored in the user's Personalised Prompt Library.
class UserPrompt(Base):
    __tablename__ = "user_prompt"

    user_id = Column(Integer, ForeignKey("user.id"), nullable=False)
    title = Column(VARCHAR(255), nullable=False)
    content = Column(Text, nullable=False)
    description = Column(Text, nullable=True)

    def client_response(self):
        payload = {
            "id": self.id,
            "user_id": self.user_id,
            "title": self.title,
            "content": self.content,
            "description": self.description,
        }
        return super().client_response(payload)


# The following tables are used to record the journey through the Gov UK Search API pipeline.


class GovUkSearchResult(Base):
    __tablename__ = "gov_uk_search_result"

    message_id = Column(Integer, ForeignKey("message.id"), nullable=False)
    gov_uk_search_query_id = Column(Integer, ForeignKey("gov_uk_search_query.id"), nullable=False)
    llm_internal_response_id = Column(Integer, ForeignKey("llm_internal_response.id"), nullable=True)
    content = Column(Text, nullable=False)
    url = Column(Text, nullable=False)
    is_used = Column(Boolean, nullable=False)
    position = Column(Integer, nullable=False)


class GovUkSearchQuery(Base):
    __tablename__ = "gov_uk_search_query"

    llm_internal_response_id = Column(Integer, ForeignKey("llm_internal_response.id"), nullable=True)
    message_id = Column(Integer, ForeignKey("message.id"))
    content = Column(Text, nullable=False)


class UseGovUkSearchDecision(Base):
    __tablename__ = "use_gov_uk_search_decision"

    llm_internal_response_id = Column(Integer, ForeignKey("llm_internal_response.id"), nullable=True)
    message_id = Column(Integer, ForeignKey("message.id"))
    decision = Column(Boolean, nullable=False)


class ChatClassification(Base):
    """Bespoke classification taxonomy for chat analytics. Admin-managed list of categories."""

    __tablename__ = "chat_classification"

    title = Column(Text, nullable=False)
    description = Column(Text, nullable=True)


class ChatClassificationMapping(Base):
    """Stores the LLM-inferred classification for a chat, produced during title generation.

    One row per classification event; analytics should query the latest row per chat_id.
    classification_id is nullable (NULL = "Other" / could not be mapped to a known category).
    llm_internal_response_id links to cost/token tracking for the classification call.
    """

    __tablename__ = "chat_classification_mapping"

    chat_id = Column(Integer, ForeignKey("chat.id"), nullable=False)
    classification_id = Column(Integer, ForeignKey("chat_classification.id"), nullable=True)
    task_type = Column(Text, nullable=True)
    discipline = Column(Text, nullable=True)
    llm_internal_response_id = Column(Integer, ForeignKey("llm_internal_response.id"), nullable=True)


class JwtTrustedKey(Base):
    """A public key trusted to sign bearer JWTs, with the policy for tokens it signs.

    Rows are added and revoked (deleted_at), never edited, so the table is the key history. A token's
    header kid selects the row. Rotation runs two live rows under different kids.
    """

    __tablename__ = "jwt_trusted_key"

    kid = Column(Text, nullable=False, unique=True)
    issuer = Column(Text, nullable=False)
    algorithm = Column(Text, nullable=False)
    public_key = Column(Text, nullable=False)
    # A token's effective scopes are its scope claim intersected with these.
    allowed_scopes = Column(ARRAY(Text), nullable=False, server_default="{}")
    max_token_lifetime_seconds = Column(Integer, nullable=False, server_default="300")
    not_before = Column(DateTime, nullable=True)


engine = create_engine(database_url(), hide_parameters=True)
Session = sessionmaker(bind=engine)

Index("ix_user_uuid", User.uuid)
Index("ix_chat_uuid", Chat.uuid)
Index("ix_message_uuid", Message.uuid)
Index("ix_auth_session_uuid", AuthSession.uuid)
Index("ix_feedback_message_id", Feedback.message_id)
Index("ix_user_prompt_created_at", UserPrompt.created_at)
Index("ix_chat_classification_mapping_chat_id", ChatClassificationMapping.chat_id)
Index("ix_chat_project_id", Chat.project_id, postgresql_where=Chat.project_id.isnot(None))
Index("ix_project_uuid", Project.uuid)
Index("ix_project_user_id", Project.user_id)
# Project names are unique per user, case-insensitively, among live projects only.
Index(
    "uq_project_user_id_lower_name",
    Project.user_id,
    func.lower(Project.name),
    unique=True,
    postgresql_where=Project.deleted_at.is_(None),
)

# Keyset paging for the analytics export: facts and chats page on (created_at, id), dimensions on (updated_at, id).
# Chats page on created_at because an updated_at index would stop HOT updates on every title and option change.
Index("ix_message_created_at_id", Message.created_at, Message.id)
Index("ix_tool_call_created_at_id", ToolCall.created_at, ToolCall.id)
Index("ix_llm_internal_response_created_at_id", LlmInternalResponse.created_at, LlmInternalResponse.id)
Index("ix_document_user_mapping_created_at_id", DocumentUserMapping.created_at, DocumentUserMapping.id)
Index("ix_chat_created_at_id", Chat.created_at, Chat.id)
Index("ix_user_updated_at_id", User.updated_at, User.id)
Index(
    "ix_chat_classification_mapping_updated_at_id", ChatClassificationMapping.updated_at, ChatClassificationMapping.id
)
