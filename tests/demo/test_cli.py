"""Safety tests for the reproducible local demo launcher."""

import pytest

from fraud_detection.demo.cli import validate_demo_dsn


def test_validate_demo_dsn_accepts_dedicated_local_database() -> None:
    url = validate_demo_dsn(
        "postgresql+psycopg://user:password@127.0.0.1:55433/fraud_detection_demo"
    )

    assert url.database == "fraud_detection_demo"


@pytest.mark.parametrize(
    "dsn",
    [
        "sqlite:///fraud_detection_demo",
        "postgresql+psycopg://user:password@example.com/fraud_detection_demo",
        "postgresql+psycopg://user:password@127.0.0.1/fraud_detection_dev",
        "postgresql+psycopg://user:password@127.0.0.1/fraud_detection_test",
        "postgresql+psycopg://user:password@127.0.0.1/fraud-detection_demo",
    ],
)
def test_validate_demo_dsn_rejects_unsafe_targets(dsn: str) -> None:
    with pytest.raises(ValueError):
        validate_demo_dsn(dsn)
