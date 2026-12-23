import time
import uuid
from datetime import datetime, timedelta
from decimal import Decimal

import jwt
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ed25519
from pydantic import SecretStr
from sqlalchemy import func, select, text, update
from sqlalchemy.exc import DBAPIError

from app.analytics.queries import get_cutoff
from app.analytics.utils import grade_band, nation, pseudonym
from app.api.endpoints import ENDPOINTS
from app.auth.jwt import clear_key_cache
from app.config import settings
from app.database.models import (
    LLM,
    Chat,
    Document,
    DocumentUserMapping,
    JwtTrustedKey,
    LlmInternalResponse,
    Message,
    ToolCall,
    User,
)
from app.database.replica import get_replica_db_session
from app.database.table import async_db_session

api = ENDPOINTS()

pytestmark = [pytest.mark.analytics]

ISSUER = "assist-dashboard"
SCOPE = "analytics:read"


def _public_pem(private_key: ed25519.Ed25519PrivateKey) -> str:
    return (
        private_key.public_key()
        .public_bytes(serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo)
        .decode()
    )


async def _add_key(private_key, **overrides) -> str:
    kid = overrides.pop("kid", f"test-{uuid.uuid4()}")
    values = {
        "kid": kid,
        "issuer": ISSUER,
        "algorithm": "EdDSA",
        "public_key": _public_pem(private_key),
        "allowed_scopes": [SCOPE],
        "max_token_lifetime_seconds": 300,
    } | overrides
    async with async_db_session() as db_session:
        db_session.add(JwtTrustedKey(**values))
    return kid


@pytest.fixture(autouse=True)
def analytics_settings(monkeypatch):
    monkeypatch.setattr(settings, "analytics_secret_key", SecretStr(f"test-secret-{uuid.uuid4()}"))
    monkeypatch.setattr(settings, "analytics_safety_margin_seconds", 0)
    monkeypatch.setattr(settings, "analytics_message_safety_margin_seconds", 0)
    clear_key_cache()
    yield
    clear_key_cache()


@pytest.fixture
def private_key() -> ed25519.Ed25519PrivateKey:
    return ed25519.Ed25519PrivateKey.generate()


@pytest.fixture
async def kid(private_key) -> str:
    return await _add_key(private_key)


@pytest.fixture
def make_token(private_key, kid):
    def _make(signing_key=None, header_kid=None, lifetime=120, **claims) -> str:
        now = int(time.time())
        payload = {
            "iss": ISSUER,
            "aud": settings.jwt_audience,
            "sub": "warehouse-loader",
            "scope": SCOPE,
            "iat": now,
            "exp": now + lifetime,
        } | claims
        return jwt.encode(payload, signing_key or private_key, algorithm="EdDSA", headers={"kid": header_kid or kid})

    return _make


@pytest.fixture
def get_export(async_client, make_token):
    async def _get(entity: str, token: str | None = None, expected: int = 200, **params) -> dict:
        response = await async_client.get(
            api.analytics(entity),
            params=params,
            headers={"Authorization": f"Bearer {token or make_token()}"},
        )
        assert response.status_code == expected, response.text
        return response.json()

    return _get


async def _page_all(get_export, entity: str, since: datetime, until: datetime, limit: int = 2) -> list[dict]:
    """Pages from `since` until the rows pass `until`, returning every row seen."""
    page = await get_export(entity, since=since.isoformat(), limit=limit)
    rows = list(page["rows"])
    while (
        page["has_more"] and rows and rows[-1].get("created_at", rows[-1].get("updated_at")) < f"{until.isoformat()}Z"
    ):
        page = await get_export(entity, cursor=page["next_cursor"], limit=limit)
        rows.extend(page["rows"])
    return rows


@pytest.fixture
def base_time() -> datetime:
    """A unique moment in 2001, far from other test data, so a test's rows are contiguous."""
    return datetime(2001, 1, 1) + timedelta(seconds=uuid.uuid4().int % 30_000_000)


@pytest.fixture
async def seeded(user, auth_session, base_time) -> dict:
    """A user with a chat, three messages (one deleted), a model call, a tool call and an upload."""
    async with async_db_session() as db_session:
        llm_id = (await db_session.execute(select(func.min(LLM.id)))).scalar_one()
        await db_session.execute(
            update(User)
            .where(User.id == user.id)
            .values(grade="Higher Executive Officer (HEO)", region="Wales", organisation="Cabinet Office")
        )
        chat = Chat(
            user_id=user.id, title="Secret title", from_open_chat=True, created_at=base_time, updated_at=base_time
        )
        db_session.add(chat)
        await db_session.flush()
        messages = []
        for offset, (role, content, deleted) in enumerate(
            [("user", "hello there", False), ("assistant", "hi!", False), ("user", "removed text", True)]
        ):
            message = Message(
                chat_id=chat.id,
                content=content,
                role=role,
                tokens=10 + offset,
                auth_session_id=auth_session.id,
                interrupted=False,
                llm_id=llm_id,
                completion_cost=Decimal("0.00012345"),
                created_at=base_time + timedelta(seconds=offset + 1),
                deleted_at=base_time + timedelta(days=400) if deleted else None,
            )
            db_session.add(message)
            await db_session.flush()
            messages.append(message)
        llm_call = LlmInternalResponse(
            llm_id=llm_id,
            content="model output",
            tokens_in=100,
            tokens_out=20,
            completion_cost=Decimal("0.001"),
            purpose="chat_loop",
            chat_id=chat.id,
            message_id=messages[0].id,
            created_at=base_time + timedelta(seconds=2),
        )
        db_session.add(llm_call)
        await db_session.flush()
        tool_call = ToolCall(
            message_id=messages[1].id,
            llm_internal_response_id=llm_call.id,
            iteration=1,
            tool_use_id="toolu_1",
            tool_name="search_gov_uk",
            args={"query": "secret"},
            is_error=False,
            duration_ms=120,
            result_chars=500,
            created_at=base_time + timedelta(seconds=2),
        )
        document = Document(name="secret.pdf", is_central=False)
        db_session.add_all([tool_call, document])
        await db_session.flush()
        upload = DocumentUserMapping(
            document_id=document.id, user_id=user.id, auth_session_id=auth_session.id, created_at=base_time
        )
        db_session.add(upload)
        await db_session.flush()
        return {
            "user_id": user.id,
            "chat_id": chat.id,
            "message_ids": [m.id for m in messages],
            "llm_call_id": llm_call.id,
            "tool_call_id": tool_call.id,
            "document_id": document.id,
            "upload_id": upload.id,
            "llm_id": llm_id,
        }


# --- auth ---


async def test_missing_token_is_401(async_client):
    response = await async_client.get(api.analytics("messages"))
    assert response.status_code == 401


@pytest.mark.parametrize(
    "token_args",
    [
        {"lifetime": -120},
        {"aud": "someone-else"},
        {"iss": "someone-else"},
        {"header_kid": "unknown-kid"},
        {"lifetime": 600},
    ],
    ids=["expired", "wrong-audience", "wrong-issuer", "unknown-kid", "too-long-lived"],
)
async def test_invalid_tokens_are_401(get_export, make_token, token_args):
    await get_export("models", token=make_token(**token_args), expected=401)


@pytest.mark.parametrize("kid_header", ["a\x00b", "a\ud800b", "a\nb", ""], ids=["nul", "surrogate", "newline", "empty"])
async def test_malformed_kid_is_401(get_export, private_key, kid_header):
    token = jwt.encode({"sub": "anyone"}, private_key, algorithm="EdDSA", headers={"kid": kid_header})
    await get_export("models", token=token, expected=401)


async def test_token_signed_by_another_key_is_401(get_export, make_token):
    await get_export("models", token=make_token(signing_key=ed25519.Ed25519PrivateKey.generate()), expected=401)


async def test_missing_required_claim_is_401(get_export, private_key, kid):
    token = jwt.encode(
        {
            "iss": ISSUER,
            "aud": settings.jwt_audience,
            "scope": SCOPE,
            "iat": int(time.time()),
            "exp": int(time.time()) + 60,
        },
        private_key,
        algorithm="EdDSA",
        headers={"kid": kid},
    )
    await get_export("models", token=token, expected=401)


async def test_revoked_key_is_401(get_export, make_token, kid):
    async with async_db_session() as db_session:
        await db_session.execute(update(JwtTrustedKey).where(JwtTrustedKey.kid == kid).values(deleted_at=func.now()))
    await get_export("models", token=make_token(), expected=401)


async def test_key_before_not_before_is_401(get_export, make_token, private_key):
    staged_kid = await _add_key(private_key, not_before=datetime(2999, 1, 1))
    await get_export("models", token=make_token(header_kid=staged_kid), expected=401)


async def test_scope_missing_from_token_is_403(get_export, make_token):
    await get_export("models", token=make_token(scope="something:else"), expected=403)


async def test_scope_not_allowed_for_key_is_403(get_export, make_token, private_key):
    limited_kid = await _add_key(private_key, allowed_scopes=["other:read"])
    await get_export("models", token=make_token(header_kid=limited_kid), expected=403)


async def test_two_live_keys_both_work_during_rotation(get_export, make_token, kid):
    new_private_key = ed25519.Ed25519PrivateKey.generate()
    new_kid = await _add_key(new_private_key)
    await get_export("models", token=make_token())
    await get_export("models", token=make_token(signing_key=new_private_key, header_kid=new_kid))


async def test_disallowed_algorithm_on_key_is_401(get_export, make_token, private_key):
    hmac_kid = await _add_key(private_key, algorithm="HS256")
    await get_export("models", token=make_token(header_kid=hmac_kid), expected=401)


async def test_unconfigured_analytics_is_503(get_export, monkeypatch):
    monkeypatch.setattr(settings, "analytics_secret_key", None)
    await get_export("models", expected=503)


async def test_missing_replica_host_is_503_not_the_primary(get_export, monkeypatch):
    monkeypatch.setattr(settings, "postgres_replica_host", None)
    body = await get_export("models", expected=503)
    assert body["detail"] == "Read replica is not configured"


# --- paging ---


async def test_paging_covers_each_row_once_in_order(get_export, seeded, base_time):
    rows = await _page_all(get_export, "messages", base_time, base_time + timedelta(seconds=3), limit=2)
    expected = [pseudonym("message", message_id) for message_id in seeded["message_ids"]]
    seen = [row["id"] for row in rows if row["id"] in expected]
    assert seen == expected


async def test_page_has_envelope_and_has_more(get_export, seeded, base_time):
    page = await get_export("messages", since=base_time.isoformat(), limit=1)
    assert page["entity"] == "messages"
    assert page["has_more"] is True
    assert len(page["rows"]) == 1
    assert page["observed_until"].endswith("Z")
    assert page["rows"][0]["created_at"].endswith("Z")


async def test_empty_page_echoes_cursor(get_export):
    future = datetime(2998, 1, 1)
    page = await get_export("messages", since=future.isoformat())
    assert page["rows"] == []
    assert page["has_more"] is False
    again = await get_export("messages", cursor=page["next_cursor"])
    assert again["rows"] == []
    assert again["next_cursor"]


@pytest.mark.parametrize(
    ("entity", "domain", "model", "margin_setting", "other_setting"),
    [
        ("chats", "chat", Chat, "analytics_safety_margin_seconds", "analytics_message_safety_margin_seconds"),
        ("messages", "message", Message, "analytics_message_safety_margin_seconds", "analytics_safety_margin_seconds"),
    ],
    ids=["chats", "messages"],
)
async def test_safety_margin_withholds_recent_rows(
    get_export, seeded, monkeypatch, entity, domain, model, margin_setting, other_setting
):
    row_id = seeded["chat_id"] if model is Chat else seeded["message_ids"][0]
    async with async_db_session() as db_session:
        now = (await db_session.execute(select(text("localtimestamp")))).scalar_one()
        await db_session.execute(update(model).where(model.id == row_id).values(created_at=now - timedelta(seconds=10)))
    since = (now - timedelta(minutes=1)).isoformat()

    monkeypatch.setattr(settings, margin_setting, 300)
    withheld = await get_export(entity, since=since, limit=1000)
    assert pseudonym(domain, row_id) not in [row["id"] for row in withheld["rows"]]

    monkeypatch.setattr(settings, margin_setting, 0)
    monkeypatch.setattr(settings, other_setting, 300)
    released = await get_export(entity, since=since, limit=1000)
    assert pseudonym(domain, row_id) in [row["id"] for row in released["rows"]]


async def test_cutoff_moves_back_with_replica_lag():
    async with async_db_session() as db_session:
        # Shadows the built-in, which is null on the primary the tests use. Rolled back below.
        await db_session.execute(
            text(
                "CREATE FUNCTION public.pg_last_xact_replay_timestamp() RETURNS timestamptz "
                "LANGUAGE sql AS $$ SELECT now() - interval '10 minutes' $$"
            )
        )
        await db_session.execute(text("SET LOCAL search_path TO public, pg_catalog"))
        now = (await db_session.execute(select(text("localtimestamp")))).scalar_one()
        cutoff = await get_cutoff(db_session, safety_margin_seconds=300)
        await db_session.rollback()
    assert now - cutoff == timedelta(minutes=15)


async def test_cursor_for_another_entity_is_400(get_export, base_time):
    page = await get_export("messages", since=base_time.isoformat(), limit=1)
    await get_export("chats", cursor=page["next_cursor"], expected=400)


async def test_tampered_cursor_is_400(get_export, base_time):
    page = await get_export("messages", since=base_time.isoformat(), limit=1)
    await get_export("messages", cursor=page["next_cursor"][:-4] + "AAAA", expected=400)


async def test_cursor_and_since_together_is_400(get_export, base_time):
    page = await get_export("messages", since=base_time.isoformat(), limit=1)
    await get_export("messages", cursor=page["next_cursor"], since=base_time.isoformat(), expected=400)


async def test_limit_above_maximum_is_422(get_export):
    await get_export("messages", limit=settings.analytics_page_limit_max + 1, expected=422)


# --- content ---


async def _rows_by_id(get_export, entity: str, since: datetime) -> dict[str, dict]:
    page = await get_export(entity, since=since.isoformat(), limit=1000)
    return {row["id"]: row for row in page["rows"]}


async def test_messages_are_pseudonymous_and_textless(get_export, seeded, base_time):
    rows = await _rows_by_id(get_export, "messages", base_time)
    first, second, deleted = (rows[pseudonym("message", i)] for i in seeded["message_ids"])
    assert first["chat_id"] == pseudonym("chat", seeded["chat_id"])
    assert first["content_chars"] == len("hello there")
    assert second["content_chars"] == len("hi!")
    assert deleted["content_chars"] is None
    assert first["completion_cost"] == "0.00012345"
    assert first["llm_id"] == seeded["llm_id"]
    assert set(first) == {
        "id", "chat_id", "parent_message_id", "role", "content_chars", "tokens", "cache_read_tokens",
        "cache_write_tokens", "completion_cost", "llm_id", "interrupted", "created_at",
    }  # fmt: skip


async def test_foreign_keys_join_across_entities(get_export, seeded, base_time):
    chats = await _rows_by_id(get_export, "chats", base_time)
    chat = chats[pseudonym("chat", seeded["chat_id"])]
    assert chat["user_id"] == pseudonym("user", seeded["user_id"])
    assert "title" not in chat

    tool_calls = await _rows_by_id(get_export, "tool-calls", base_time)
    tool_call = tool_calls[pseudonym("tool_call", seeded["tool_call_id"])]
    assert tool_call["message_id"] == pseudonym("message", seeded["message_ids"][1])
    assert tool_call["llm_internal_response_id"] == pseudonym("llm_internal_response", seeded["llm_call_id"])
    assert "args" not in tool_call

    llm_calls = await _rows_by_id(get_export, "llm-calls", base_time)
    llm_call = llm_calls[pseudonym("llm_internal_response", seeded["llm_call_id"])]
    assert llm_call["chat_id"] == chat["id"]
    assert llm_call["completion_cost"] == "0.00100000"

    uploads = await _rows_by_id(get_export, "document-uploads", base_time)
    upload = uploads[pseudonym("document_user_mapping", seeded["upload_id"])]
    assert upload["user_id"] == chat["user_id"]
    assert upload["document_id"] == pseudonym("document", seeded["document_id"])
    assert upload["is_central"] is False


async def test_cursor_from_another_secret_is_400(get_export, base_time, monkeypatch):
    page = await get_export("messages", since=base_time.isoformat(), limit=1)
    monkeypatch.setattr(settings, "analytics_secret_key", SecretStr("a-different-secret"))
    await get_export("messages", cursor=page["next_cursor"], expected=400)


def test_pseudonym_and_cursor_keys_are_independent():
    from app.analytics.utils import _subkey

    assert _subkey("pseudonym") != _subkey("cursor")


async def test_same_id_in_different_tables_has_different_pseudonyms():
    assert pseudonym("user", 5) != pseudonym("chat", 5)
    assert pseudonym("user", 5) == pseudonym("user", 5)
    assert len(pseudonym("user", 5)) == 32
    assert pseudonym("chat", None) is None


async def test_users_export_banded_profile(get_export, seeded, user):
    async with async_db_session() as db_session:
        updated_at = (await db_session.execute(select(User.updated_at).where(User.id == user.id))).scalar_one()
    rows = await _rows_by_id(get_export, "users", updated_at - timedelta(seconds=1))
    row = rows[pseudonym("user", user.id)]
    assert row["grade_band"] == "middle"
    assert row["nation"] == "Wales"
    assert row["organisation"] == "Cabinet Office"
    assert row["bands_version"] == settings.analytics_bands_version
    assert not {"grade", "region", "job_title", "sector", "uuid"} & set(row)


async def test_models_keep_internal_ids(get_export, seeded):
    rows = (await get_export("models", limit=1000))["rows"]
    assert seeded["llm_id"] in [row["id"] for row in rows]


@pytest.mark.parametrize(
    ("raw", "band"),
    [
        ("HEO", "middle"),
        (" Grade  7 ", "senior"),
        ("Senior Civil Servants (SCS)", "scs"),
        ("AA", "junior"),
        ("Wizard", None),
        (None, None),
    ],
)
def test_grade_band(raw, band):
    assert grade_band(raw) == band


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("London", "England"),
        ("Yorkshire and the Humber", "England"),
        ("northern ireland", "Northern Ireland"),
        ("Outside UK", None),
        ("", None),
    ],
)
def test_nation(raw, expected):
    assert nation(raw) == expected


async def test_replica_session_is_read_only():
    with pytest.raises(DBAPIError, match="read-only"):
        async for db_session in get_replica_db_session():
            await db_session.execute(text("CREATE TEMP TABLE analytics_write_probe (id int)"))
