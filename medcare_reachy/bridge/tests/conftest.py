"""Fixtures the bridge's test files share."""
import pytest

from medcare_reachy.bridge import live_again, media


@pytest.fixture(autouse=True)
def no_wait_before_a_live_chat_starts_again(monkeypatch):
    """As many tries as on the robot (live_again.PAUSES), without their seconds."""
    monkeypatch.setattr(live_again, "PAUSES", (0,) * len(live_again.PAUSES))


@pytest.fixture
def one_live_chat_only(monkeypatch):
    """No second try: the text chat's side of a fallback (live_again's last resort) right after the first drop."""
    monkeypatch.setattr(live_again, "PAUSES", ())


@pytest.fixture
def motor_fault_check_on(monkeypatch):
    """The motor fault check as it was until 8 Dec 2026 (media.MOTOR_FAULT_CHECK True): a motor error stops every
    motion until the next wake. The tests of that check switch it on with this fixture; the default is off."""
    monkeypatch.setattr(media, "MOTOR_FAULT_CHECK", True)
