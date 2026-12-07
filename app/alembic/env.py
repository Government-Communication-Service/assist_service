# ruff: noqa: E402
import logging.config
import os
import sys
import time

from alembic import context
from alembic.config import Config
from sqlalchemy import engine_from_config, pool, text

logging.config.fileConfig("alembic.ini")
repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
sys.path.append(repo_root)

from app.database.database_url import database_url
from app.database.models import Base

# Postgres advisory lock key, shared by every process running migrations against a database.
MIGRATION_LOCK_KEY = 7_406_311_902
MIGRATION_LOCK_POLL_SECONDS = 2


def run_migrations_online():
    print("running migrations online")

    alembic_cfg = Config("alembic.ini")
    configuration = alembic_cfg.get_section(alembic_cfg.config_ini_section)
    configuration["sqlalchemy.url"] = database_url()

    connectable = engine_from_config(
        configuration,
        prefix="sqlalchemy.",
        poolclass=pool.NullPool,
    )

    with connectable.connect() as connection:
        # Concurrent runs wait here, then find the database already at head. Session-level, so it
        # survives the commits inside autocommit_block(); released when the connection closes.
        # Polled outside a transaction: a waiter with an open transaction blocks CREATE INDEX
        # CONCURRENTLY in the run holding the lock.
        while not connection.execute(text("SELECT pg_try_advisory_lock(:key)"), {"key": MIGRATION_LOCK_KEY}).scalar():
            connection.rollback()
            print("another migration run holds the lock, waiting")
            time.sleep(MIGRATION_LOCK_POLL_SECONDS)
        connection.commit()
        context.configure(connection=connection, target_metadata=Base.metadata, compare_type=True)

        with context.begin_transaction():
            context.execute("SET search_path TO public")
            context.run_migrations()


run_migrations_online()
