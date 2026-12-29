"""What 小慈 says and what she heard, as text for a body with a screen (Kebbi's `show_words`); any other body shows
nothing. Each call replaces both lines: her new line takes the patient's words away, and their words take her last line
away; only a live chat shows both. Shown, never logged or kept: the screen forgets them by itself."""

import logging

log = logging.getLogger(__name__)
FEATURE = "subtitles"   # said to the server in a live chat's `start`: it then sends `words`


def has_screen(robot) -> bool:
    return hasattr(robot, "show_words")


def show(robot, hers: str = "", yours: str = "") -> None:
    if not has_screen(robot):
        return
    try:
        robot.show_words(hers, yours)
    except Exception as error:   # a missing subtitle never costs her voice anything
        log.warning("the subtitles failed (%s)", type(error).__name__)
