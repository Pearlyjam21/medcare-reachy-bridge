"""When 小慈 shows which emotion in a medicine visit or a chat (design/moves.py has the emotions themselves).

It only reads what the robot app's visit already decided: the step, the server's camera answer and each dose's outcome.
It decides nothing about the medicine. While a dose is given no emotion turns the neck: the app follows the patient's
face with it. `see()` is asked about ten times a second and answers what to do now."""

REFUSED = {"dose_not_due_yet", "dose_too_soon", "daily_max_reached", "dose_expired"}   # the server's overdose protection
NOT_TAKEN = {"refused", "left_pending", "meal_not_eaten", "family_denied", "retry_limit"}
AT_MOUTH = {"AT_MOUTH", "WITHDRAWING"}   # the server's detector: the hand is at the mouth, or just left it
STEPS = {   # entering a medicine step: what she plays once, and what goes on underneath
    "ANNOUNCE": ("call", None), "SEARCHING": ("call", None), "MEAL_ANSWER": ("listen", None), "MED_PROMPT": ("invite", None),
    "WATCHING": (None, "watch"), "AWAIT_FAMILY": (None, None), "WIND_DOWN": ("bye", None),
}
CALL_AGAIN_SECONDS = 9.0    # while she looks for the patient
HOLD_AGAIN_SECONDS = 6.0    # one hand-to-mouth movement is one held breath
CHEER_WAIT_SECONDS = 1.2    # the app cheers by itself when it is sure: only then is there nothing to add
PILL_CHECK = ("MED_PROMPT", "WATCHING")   # the server looks for a hand at the mouth
SEEN = {"recorded", "needs_confirm", "already_resolved"}   # the check of this dose is over
MEDICINE_STEPS = ("ANNOUNCE", "MEAL_ANSWER", "MED_PROMPT", "WATCHING")


def arms_down(step: str | None, doses: list, outcomes: dict) -> bool:
    """While the camera checks for a pill her own hands stay down, so they can never pass for the patient's (28 Dec 2026:
    a "hand at the mouth" 1.4 s after she raised both fists). Her face goes on, and the cheer after the last dose."""
    return step in PILL_CHECK and any(outcomes.get(dose["intk_id"]) not in SEEN for dose in doses)


class Moments:
    def __init__(self):
        self._step = None
        self._outcomes: dict = {}
        self._called = self._held = float("-inf")
        self._owed: tuple[float, str] | None = None   # (when, emotion) to play unless the app cheers first

    def see(self, now: float, step: str | None, medicine: bool, latest: dict | None, outcomes: dict,
            cheered: float) -> list[tuple]:
        """[("play", id) | ("base", id or None)]. `medicine`: the visit has doses; `cheered`: when the app last had
        her cheer (the same clock as `now`)."""
        todo = []
        if step != self._step:
            before, self._step = self._step, step
            once, under = STEPS.get(step, (None, None)) if medicine or step == "WIND_DOWN" else (None, None)
            todo.append(("base", under))
            if step == "CHECKIN" and not medicine:
                once = "call"            # hello
            elif before == "CHECKIN" and step != "WIND_DOWN":
                once = once or "bye"     # a chat that ends without the closing line
            if once:
                todo.append(("play", once))
            if once == "call":
                self._called = now
        if step is None:
            self._outcomes, self._owed = {}, None
            return todo
        if medicine and step == "SEARCHING" and now - self._called >= CALL_AGAIN_SECONDS:
            self._called = now
            todo.append(("play", "call"))
        if medicine and step in PILL_CHECK and now - self._held >= HOLD_AGAIN_SECONDS \
                and ((latest or {}).get("detector") or {}).get("stage") in AT_MOUTH:
            self._held = now
            todo.append(("play", "hold"))
        for dose, outcome in outcomes.items():
            if isinstance(dose, int) and self._outcomes.get(dose) != outcome:
                if outcome in REFUSED:
                    todo.append(("play", "stop"))
                elif outcome in NOT_TAKEN:
                    todo.append(("play", "worry"))
                elif outcome == "recorded":
                    self._owed = (now + CHEER_WAIT_SECONDS, "yay")
                elif outcome == "needs_confirm":   # eaten as far as she saw; family has the last word
                    self._owed = (now + CHEER_WAIT_SECONDS, "hug")
        self._outcomes = dict(outcomes)
        if self._owed and cheered >= self._owed[0] - CHEER_WAIT_SECONDS:
            self._owed = None
        if self._owed and now >= self._owed[0]:
            todo.append(("play", self._owed[1]))
            self._owed = None
        return todo
