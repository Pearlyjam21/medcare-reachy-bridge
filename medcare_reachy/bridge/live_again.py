"""Whether a live chat that dropped starts again, or today's text chat takes over.

The owner's decision of 13 Dec 2026: a check-in stays on GPT-Live. That evening Kebbi's Wi-Fi froze for 6 s, the live
chat ended as robot_error, and the text chat ran for the rest of the visit although the link was back a second later.
A dropped live chat now starts again (a new conversation). The text chat is left for the reasons a new live chat cannot
put right, and for a GPT-Live that stays out of reach, so the patient is never left without an answer."""

# The server said no (its switch, setup or consent), OpenAI ended the chat for its content, or the camera does not work
# (GPT-Live starts only for a patient the camera recognises).
TEXT_ONLY = {"live_disabled", "live_not_configured", "unsupported_rate", "task_not_found", "checkin_consent_required",
             "not_authorised", "consent_required", "live_ended", "camera_failed"}
PAUSES = (1, 2, 3, 4, 5, 5, 5, 5)   # seconds before each try in a row: about half a minute, then the text chat
STEADY_SECONDS = 30.0               # a live chat that ran this long was a working one: the tries start over


class LiveAgain:
    """One check-in's live chats."""

    def __init__(self):
        self._tries = 0

    def pause(self, reason: str, lasted: float) -> float | None:
        """The live chat fell back with `reason` after `lasted` seconds: the seconds to wait before the next one, or
        None for the text chat."""
        if lasted >= STEADY_SECONDS:
            self._tries = 0
        if reason in TEXT_ONLY or self._tries >= len(PAUSES):
            return None
        self._tries += 1
        return PAUSES[self._tries - 1]
