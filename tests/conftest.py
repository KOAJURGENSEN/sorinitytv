from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

TZ = timezone(timedelta(hours=-5))


class FakeClock:
    """A wall clock the test drives, so segment naming is deterministic."""

    def __init__(self, start: datetime | None = None) -> None:
        self.now = start or datetime(2026, 11, 10, 18, 37, 5, tzinfo=TZ)

    def __call__(self) -> datetime:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += timedelta(seconds=seconds)


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()
