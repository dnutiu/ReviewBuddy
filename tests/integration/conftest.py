"""Prepare an isolated queue for workflow and persistence tests."""

import pytest

from reviewbuddy.infrastructure.sqlite import SqliteReviewRepository


@pytest.fixture
def jobs(tmp_path):
    return SqliteReviewRepository(tmp_path / "jobs.sqlite3")
