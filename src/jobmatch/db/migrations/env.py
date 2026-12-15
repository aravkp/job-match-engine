"""Alembic migration environment configured for psycopg 3."""

from __future__ import annotations

import os
from logging.config import fileConfig
from pathlib import Path

from alembic import context
from sqlalchemy import create_engine, pool

from jobmatch.db.pool import normalize_sqlalchemy_url, resolve_database_url

config = context.config

if config.config_file_name is not None and Path(config.config_file_name).is_file():
    fileConfig(config.config_file_name, disable_existing_loggers=False)

target_metadata = None


def _get_sqlalchemy_url() -> str:
    # Prefer programmatic attribute (avoids configparser '%' interpolation issues on socket paths).
    attr_url = config.attributes.get("database_url")
    if isinstance(attr_url, str) and attr_url.strip():
        return normalize_sqlalchemy_url(attr_url)

    ini_url = config.get_main_option("sqlalchemy.url")
    if ini_url is not None and ini_url.strip():
        return normalize_sqlalchemy_url(ini_url)

    env_url = os.environ.get("DATABASE_URL")
    return normalize_sqlalchemy_url(resolve_database_url(env_url))


def run_migrations_offline() -> None:
    """Run migrations in 'offline' mode."""
    url = _get_sqlalchemy_url()
    context.configure(
        url=url,
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
    )

    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    """Run migrations in 'online' mode."""
    connectable = create_engine(
        _get_sqlalchemy_url(),
        poolclass=pool.NullPool,
    )

    with connectable.connect() as connection:
        context.configure(connection=connection, target_metadata=target_metadata)

        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
