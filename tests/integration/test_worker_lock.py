"""Real PostgreSQL advisory-lock coverage for the deployment worker."""

import psycopg
import pytest
from sqlalchemy import Engine

from fraud_detection.deployment import worker

pytestmark = pytest.mark.integration


def test_worker_acquires_and_releases_lock_with_sqlalchemy_psycopg_url(
    postgres_engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    sqlalchemy_url = postgres_engine.url.update_query_dict({"sslmode": "disable"}).render_as_string(
        hide_password=False
    )
    assert sqlalchemy_url.startswith("postgresql+psycopg://")
    assert sqlalchemy_url.endswith("?sslmode=disable")
    monkeypatch.setenv("FRAUD_POSTGRES_DSN", sqlalchemy_url)
    direct_url = worker._psycopg_dsn(sqlalchemy_url)

    with worker.pipeline_lock(), psycopg.connect(direct_url, connect_timeout=10) as contender:
        acquired = contender.execute(
            "SELECT pg_try_advisory_lock(%s)", (worker.LOCK_ID,)
        ).fetchone()
        assert acquired == (False,)

    with psycopg.connect(direct_url, connect_timeout=10) as released:
        acquired = released.execute("SELECT pg_try_advisory_lock(%s)", (worker.LOCK_ID,)).fetchone()
        assert acquired == (True,)
        released.execute("SELECT pg_advisory_unlock(%s)", (worker.LOCK_ID,))
