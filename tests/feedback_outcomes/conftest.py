"""Fixed observation clock.

The synthetic publication is dated 2026-11-04 and read with a 2026-12-04 cutoff. Captures used
the wall clock, so these tests started failing once the real date passed the cutoff.
"""

import pytest

from modeler.feedback import capture


@pytest.fixture(autouse=True)
def fixed_capture_clock(monkeypatch):
    monkeypatch.setattr(capture, "_now", lambda: "2026-11-04T10:03:30+09:00")
