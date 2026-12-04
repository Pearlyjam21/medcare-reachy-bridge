"""SlotSession with the "I finished" listener: consent gating, muting, and the decision when the camera saw nothing."""

from medcare_reachy.bridge.session import AWAY_TIMEOUT, DONE_GRACE
from medcare_reachy.bridge.tests.fakes import FakeClips, Harness, dose, make_task

RECORDED = {"event_id": "ev1", "status": "taken"}
READY_UNCERTAIN = {"event_id": "ev1", "decision": "uncertain", "confidence": 0.31, "frame_seq": 40, "ready": True}


def watching(microphone=True, voice_available=True):
    h = Harness(make_task([dose(1)], microphone=microphone), voice=True)
    h.voice.available = voice_available
    h.find_patient()
    h.verify_and_prompt()
    h.see(identity_status="verified")
    return h


def test_prompt_invites_saying_finished_and_listens_only_while_watching():
    h = watching()
    assert h.clips.played[-2:] == ["med_prompt:10", "say_when_done"]
    assert h.voice.active is True
    assert h.voice.max_holds == 1 and h.voice.holds == 0   # muted during each clip, released after
    h.see(identity_status="verified", recorded=RECORDED)
    h.tick()
    assert h.clips.played[-1] == "thanks" and h.voice.active is False
    assert h.voice.activity == [True, False]


def test_said_finished_without_a_camera_event_goes_to_caregiver_as_patient_claim():
    h = watching()
    h.tick(1)
    h.voice.say("吃完")
    h.tick(1)
    h.tick(DONE_GRACE - 0.5)
    assert not h.app.named("confirmation") and h.slot.state == "WATCHING"
    h.tick(1)
    assert h.app.named("confirmation") == [("confirmation", 1, "patient_claim", {
        "said_done": True, "phrase": "吃完", "camera": "no_event", "degraded": False, "landmark_fps": None})]
    assert h.clips.played[-1] == "confirm_with_caregiver" and h.slot.outcomes[1] == "needs_confirm"
    assert h.voice.active is False


def test_camera_record_after_saying_finished_wins_over_the_claim():
    h = watching()
    h.tick(1)
    h.voice.say()
    h.tick(1)
    h.see(identity_status="verified", recorded=RECORDED)
    h.tick(2)
    assert h.slot.outcomes[1] == "recorded" and h.clips.played[-1] == "thanks"
    assert h.clips.played.count("thanks") == 1   # thanked when heard; the record does not thank again
    assert not h.app.named("confirmation")


# ── quick fix of 19 Oct 2026: Whisper Base took ~12 s on the Pi to decode a 1.2 s 「我吃完了」, the claim then waited
# 8 s for the camera, and Reachy said nothing for ~28 s: the patient thought it had not heard ──

def test_watching_says_mm_the_moment_the_patient_stops_speaking_once_per_utterance():
    h = watching()
    h.tick(1)
    h.voice.releases()                       # the VAD hands their words to Whisper ...
    h.tick(0.2)
    assert h.clips.played[-1] == "ack"       # ... and Reachy says 「嗯」 at once, not waited for
    assert h.voice.acks == [(h.clock.t, FakeClips.ACK_SECONDS)]   # the listener's echo guard knows of it
    h.tick(0.2)
    h.tick(0.2)
    assert h.clips.played.count("ack") == 1  # once per utterance
    h.voice.releases()                       # they say something else
    h.tick(0.2)
    assert h.clips.played.count("ack") == 2 and len(h.voice.acks) == 2
    assert h.slot.state == "WATCHING" and not h.app.named("confirmation")


def test_watching_says_nothing_without_the_mm_clip():
    h = watching()
    h.clips.missing.add("ack")
    h.tick(1)
    h.voice.releases()
    h.tick(0.2)
    assert "ack" not in h.clips.played and h.voice.acks == []


def test_hearing_finished_thanks_at_once_then_files_the_claim_after_three_seconds():
    h = watching()
    h.tick(1)
    h.voice.releases()
    h.tick(0.2)                              # 「嗯」
    h.voice.say("吃完")                       # Whisper is done: 「我吃完了」
    h.tick(0.2)
    assert h.clips.played[-1] == "thanks" and not h.app.named("confirmation")   # 「謝謝您！」 before the wait
    h.voice.releases()                       # more words while the camera has its moment: no 「嗯」 now
    h.tick(2.5)
    assert h.clips.played.count("thanks") == 1 and h.clips.played.count("ack") == 1
    assert not h.app.named("confirmation")
    h.tick(0.6)                              # 3.1 s after the claim was heard
    assert h.app.named("confirmation")[0][2] == "patient_claim"
    assert h.clips.played[-2:] == ["thanks", "confirm_with_caregiver"]
    assert h.clips.played.count("thanks") == 1 and h.slot.state == "AWAIT_FAMILY"
    h.voice.pause = h.clock.t                # nothing is acknowledged outside WATCHING
    h.tick(0.2)
    assert h.clips.played.count("ack") == 1 and len(h.voice.acks) == 1


def test_a_camera_event_ready_when_finished_is_heard_needs_no_thanks():
    h = watching()
    h.tick(1)
    h.voice.say()
    h.see(identity_status="verified", candidate=READY_UNCERTAIN)
    h.tick(0.2)
    assert h.app.named("confirmation")[0][2] == "uncertain_detection"
    assert "thanks" not in h.clips.played and h.clips.played[-1] == "confirm_with_caregiver"


def test_thanks_is_said_once_per_dose_prompt():
    h = Harness(make_task([dose(1), dose(2)], microphone=True), voice=True)
    h.find_patient()
    h.verify_and_prompt()
    h.see(identity_status="verified")
    h.tick(1)
    h.voice.say()
    h.tick(0.2)
    assert h.clips.played.count("thanks") == 1
    h.tick(DONE_GRACE)                       # dose 1 goes to family; dose 2 is prompted
    h.run_until(lambda: h.slot.state == "MED_PROMPT" and h.slot.index == 1)
    h.verify_and_prompt()
    h.see(identity_status="verified")
    h.tick(1)
    h.voice.say()
    h.tick(0.2)
    assert h.clips.played.count("thanks") == 2


def test_a_failed_thanks_never_loses_the_claim():
    h = watching()
    tried = []

    def play(clip_id):   # e.g. the SDK's push_audio_sample raising
        if clip_id == "thanks":
            tried.append(clip_id)
            raise RuntimeError("the speaker failed")
        return FakeClips.play(h.clips, clip_id)

    h.clips.play = play
    h.tick(1)
    h.voice.say("吃完")
    h.tick(0.2)
    assert h.slot.state == "WATCHING" and not h.slot.done and h.voice.holds == 0   # the listener is released
    h.tick(DONE_GRACE)
    assert h.app.named("confirmation")[0][2] == "patient_claim"
    assert h.clips.played[-1] == "confirm_with_caregiver" and h.slot.state == "AWAIT_FAMILY"
    assert tried == ["thanks"]   # once per prompt, even when it failed


def test_uncertain_camera_event_after_saying_finished_carries_the_claim_as_evidence():
    h = watching()
    h.tick(1)
    h.voice.say()
    h.tick(1)
    h.see(identity_status="verified", candidate=READY_UNCERTAIN)
    h.tick(1)
    (call,) = h.app.named("confirmation")
    assert call[2] == "uncertain_detection" and call[3]["said_done"] is True


def test_without_microphone_consent_nothing_listens_or_invites_speech():
    h = watching(microphone=False)
    assert h.clips.played[-1] == "med_prompt:10"
    assert h.voice.active is False and h.voice.activity == []


def test_missing_speech_models_behave_like_no_microphone():
    h = watching(voice_available=False)
    assert h.clips.played[-1] == "med_prompt:10" and h.voice.active is False


def test_withdrawn_microphone_consent_stops_listening_at_the_next_tick():
    h = watching()
    assert h.voice.active is True
    h.slot.task["microphone"] = False   # what the runner does on a heartbeat with microphone=false
    h.tick()
    assert h.voice.active is False


def test_patient_out_of_sight_while_watched_leaves_the_dose_pending():
    h = watching()
    h.see(identity_status="searching")
    h.tick(1)
    h.tick(AWAY_TIMEOUT - 2)
    assert h.slot.state == "WATCHING"
    h.see(identity_status="verified")   # back in view: the clock restarts
    h.tick(1)
    h.see(identity_status="searching")
    h.tick(1)
    h.tick(AWAY_TIMEOUT - 2)
    assert h.slot.state == "WATCHING"
    h.tick(2)
    assert h.slot.outcomes[1] == "left_pending" and h.slot.state != "WATCHING"
    assert not h.app.named("confirmation")
