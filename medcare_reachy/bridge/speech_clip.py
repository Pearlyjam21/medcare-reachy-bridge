"""The robot's local deadline for fetching a sentence in the server's live voice."""

import asyncio

# Bound the patient's wait, independently of AppClient's HTTP transport timeout.
SPEECH_CLIP_SECONDS = 5.0


def is_speech_clip(clip, app) -> bool:
    """Whether the descriptor names a sentence this client can fetch."""
    return (isinstance(clip, dict) and clip.get("id") == "speech" and isinstance(clip.get("key"), str)
            and bool(clip["key"]) and callable(getattr(app, "speech_clip", None)))


async def fetch_speech(app, clip, language: str, seconds: float = SPEECH_CLIP_SECONDS) -> bytes | None:
    """Fetch a checked descriptor within the outer deadline; callers own errors, logging and fallback."""
    return await asyncio.wait_for(app.speech_clip(clip["key"], language), seconds)
