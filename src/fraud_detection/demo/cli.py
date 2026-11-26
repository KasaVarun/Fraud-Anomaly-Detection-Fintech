"""Seed an isolated local demo database and run the investigator API."""

from __future__ import annotations

import argparse
import os
import re
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path

import uvicorn
from alembic import command
from alembic.config import Config
from sqlalchemy import Engine, create_engine, insert, select, text
from sqlalchemy.engine import URL, make_url

from fraud_detection.api.app import create_app
from fraud_detection.config import Settings
from fraud_detection.incremental.contracts import LOCKED_MODEL_ID
from fraud_detection.persistence.relational import Base

DEMO_DSN_ENV = "FRAUD_DEMO_POSTGRES_DSN"
DEMO_DATABASE_SUFFIX = "_demo"
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8001
_LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}
_DATABASE_NAME = re.compile(r"^[A-Za-z0-9_]+$")


def validate_demo_dsn(dsn: str) -> URL:
    """Require a dedicated localhost PostgreSQL database with a demo-only name."""

    url = make_url(dsn)
    if not url.drivername.startswith("postgresql"):
        raise ValueError("local demo requires a PostgreSQL DSN")
    if url.host not in _LOCAL_HOSTS:
        raise ValueError("local demo requires a localhost PostgreSQL server")
    if url.database is None or not url.database.endswith(DEMO_DATABASE_SUFFIX):
        raise ValueError("local demo database name must end in _demo")
    if not _DATABASE_NAME.fullmatch(url.database):
        raise ValueError("local demo database name contains unsupported characters")
    return url


def ensure_demo_database(url: URL) -> None:
    """Create the validated demo database when it does not already exist."""

    assert url.database is not None
    admin_url = url.set(database="postgres")
    admin_engine = create_engine(admin_url, isolation_level="AUTOCOMMIT", hide_parameters=True)
    try:
        with admin_engine.connect() as connection:
            exists = connection.scalar(
                select(text("1")).where(
                    text("EXISTS (SELECT 1 FROM pg_database WHERE datname = :database_name)")
                ),
                {"database_name": url.database},
            )
            if not exists:
                connection.exec_driver_sql(f'CREATE DATABASE "{url.database}"')
    finally:
        admin_engine.dispose()


def migrate_demo_database(dsn: str) -> None:
    """Apply the complete current schema to the isolated demo database."""

    repository_root = Path(__file__).resolve().parents[3]
    config = Config(repository_root / "alembic.ini")
    config.set_main_option("script_location", str(repository_root / "alembic"))
    config.set_main_option("sqlalchemy.url", dsn.replace("%", "%%"))
    command.upgrade(config, "head")


def seed_demo_database(engine: Engine) -> None:
    """Replace demo-only contents with the deterministic investigator fixtures."""

    tables = Base.metadata.tables
    now = datetime(2026, 10, 31, tzinfo=UTC)
    with engine.begin() as connection:
        connection.execute(text("TRUNCATE TABLE ingestion_batch, account, model_version CASCADE"))
        connection.execute(
            insert(tables["ingestion_batch"]),
            [
                {
                    "batch_id": "published-batch",
                    "source_sha256": "a" * 64,
                    "sample_seed": 1,
                    "chunk_id": "published",
                    "enrichment_seed": 2,
                    "split_policy": "test",
                    "status": "published",
                    "created_at": now,
                },
                {
                    "batch_id": "pending-batch",
                    "source_sha256": "b" * 64,
                    "sample_seed": 1,
                    "chunk_id": "pending",
                    "enrichment_seed": 2,
                    "split_policy": "test",
                    "status": "pending",
                    "created_at": now,
                },
            ],
        )
        connection.execute(
            insert(tables["account"]),
            [
                {"account_id": "C1", "account_kind": "customer"},
                {"account_id": "C2", "account_kind": "customer"},
                {"account_id": "C9", "account_kind": "customer"},
                {"account_id": "M1", "account_kind": "merchant"},
            ],
        )
        connection.execute(insert(tables["merchant"]).values(account_id="M1"))
        connection.execute(
            insert(tables["transaction"]),
            [
                {
                    "transaction_id": "tx-1",
                    "batch_id": "published-batch",
                    "source_row": 1,
                    "sender_id": "C1",
                    "receiver_id": "M1",
                    "step": 10,
                    "transaction_type": "PAYMENT",
                    "amount": Decimal("25.00"),
                    "data_split": "test",
                },
                {
                    "transaction_id": "tx-2",
                    "batch_id": "published-batch",
                    "source_row": 2,
                    "sender_id": "C2",
                    "receiver_id": "C1",
                    "step": 11,
                    "transaction_type": "TRANSFER",
                    "amount": Decimal("35.00"),
                    "data_split": "test",
                },
                {
                    "transaction_id": "tx-pending",
                    "batch_id": "pending-batch",
                    "source_row": 3,
                    "sender_id": "C9",
                    "receiver_id": "C1",
                    "step": 12,
                    "transaction_type": "TRANSFER",
                    "amount": Decimal("50.00"),
                    "data_split": "test",
                },
            ],
        )
        connection.execute(
            insert(tables["model_version"]).values(
                model_version_id=LOCKED_MODEL_ID,
                feature_set="combined",
                training_cutoff_step=281,
                threshold=Decimal("0.9496"),
                embedding_version="test-embedding-v1",
                artifact_uri="trusted",
                created_at=now,
            )
        )
        connection.execute(
            insert(tables["graph_snapshot"]).values(
                snapshot_id="snapshot-1",
                batch_id="published-batch",
                cutoff_step=9,
                algorithm_version="graph-v1",
                computed_at=now,
            )
        )
        connection.execute(
            insert(tables["transaction_score"]),
            [
                {
                    "score_id": "score-1",
                    "transaction_id": "tx-1",
                    "model_version_id": LOCKED_MODEL_ID,
                    "snapshot_id": "snapshot-1",
                    "input_version": "input-1",
                    "fraud_probability": Decimal("0.9900000"),
                    "vector_distance": 0.2,
                    "scored_at": now,
                },
                {
                    "score_id": "score-2",
                    "transaction_id": "tx-2",
                    "model_version_id": LOCKED_MODEL_ID,
                    "snapshot_id": "snapshot-1",
                    "input_version": "input-2",
                    "fraud_probability": Decimal("0.1000000"),
                    "vector_distance": 0.8,
                    "scored_at": now,
                },
            ],
        )
        connection.execute(
            insert(tables["fraud_flag"]).values(
                flag_id="flag-1",
                score_id="score-1",
                reason="locked threshold",
                review_status="open",
            )
        )


def prepare_demo_database(dsn: str) -> None:
    """Create, migrate, and deterministically reseed the isolated demo database."""

    url = validate_demo_dsn(dsn)
    ensure_demo_database(url)
    migrate_demo_database(dsn)
    engine = create_engine(dsn, hide_parameters=True)
    try:
        seed_demo_database(engine)
    finally:
        engine.dispose()


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default=DEFAULT_HOST, choices=(DEFAULT_HOST, "localhost"))
    parser.add_argument("--port", default=DEFAULT_PORT, type=int)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    dsn = os.environ.get(DEMO_DSN_ENV)
    if not dsn:
        raise ValueError(f"{DEMO_DSN_ENV} is required")
    prepare_demo_database(dsn)
    settings = Settings(
        _env_file=None,
        environment="local",
        auth_mode="local_bypass",
        host=args.host,
        port=args.port,
        postgres_dsn=dsn,
    )
    print(f"seeded dedicated local demo database; Swagger: http://{args.host}:{args.port}/docs")
    uvicorn.run(create_app(settings), host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
