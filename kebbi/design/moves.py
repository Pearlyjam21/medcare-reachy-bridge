"""小慈's emotions on Kebbi: writes emotions.json, which the preview page and the robot both read.

A key is (seconds, left arm, right arm, neck). An arm is (lift, elbow, out) or (lift, elbow, out, in) and the neck (yaw,
pitch), in the motors' own degrees: lift 0 hangs and -150 is up, elbow 0 is straight and -70 bent, out 0 is in and 55 out,
in 0 is straight ahead and -70 brings the hands together, yaw left +, pitch down +. The limits are the robot's profile, device/<name>.json (MEDCARE_KEBBI_DEVICE, else the Kebbi Air, whose
limits the team measured on 8 Nov 2026: device/team/arm_calibration.json). A robot whose arms swing inward (arms.in, the
Kebbi 3) plays an emotion's `keys_in` when it has them; another leaves the inward angle out. An arm far inward and low hits
her body (the team, 8 Nov 2026), so check() wants it up or wide. Every robot plays the same emotions.json: this checks it
against one robot."""
import json
import sys
from pathlib import Path

from faces import FACES

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from host.device import NAME, value   # noqa: E402

_BODY = {name: value(path) for name, path in (
    ("lift", "arms.lift"), ("elbow", "arms.elbow"), ("out", "arms.out"), ("yaw", "neck.yaw"), ("pitch", "neck.pitch"),
    ("arm speed", "speed.motor"), ("neck speed", "speed.neck_in_emotions"), ("watch lift", "arms.watch_lift"))}
if None in _BODY.values():
    raise SystemExit(f"device/{NAME}.json: {', '.join(k for k, v in _BODY.items() if v is None)} not measured yet")
IN = value("arms.in")   # None: this robot leaves every inward angle out
LIMITS = {"lift": _BODY["lift"], "elbow": _BODY["elbow"], "out": _BODY["out"], "in": IN,
          "yaw": (-_BODY["yaw"], _BODY["yaw"]), "pitch": (-_BODY["pitch"], _BODY["pitch"])}
ARM_SPEED, NECK_SPEED = _BODY["arm speed"], _BODY["neck speed"]   # degrees a second at most
WATCH_LIFT = _BODY["watch lift"]   # while a dose is watched her hands stay below this, out of the camera's picture

MOTIONS = {None, "666_RE_Hello", "666_RE_Bow", "666_RE_Prayer", "666_RE_Thanks", "666_BA_Nodhead", "666_RE_Welcome"}
REST = (0, 0, 0)
def same(t, arm, neck=(0, 0)): return (t, arm, arm, neck)
def joined(bow):
    """合十, as the user put her hands on 28 Dec 2026: the arms go up before the hands come together. The head bows at 15
    degrees a second or more: at 5 the motor did not start."""
    up, met = (-88, -60, 10, -20), (-88, -80, 5, -72)
    return [same(0, REST), same(.9, up), same(1.7, met), same(2.3, met, (0, bow)), same(3.4, met, (0, bow)),
            same(4.0, up), same(4.8, REST)]
def swing(times, a, b, neck=lambda i: (0, 0)):
    return [(t, a if i % 2 == 0 else b, b if i % 2 == 0 else a, neck(i)) for i, t in enumerate(times)]

M = [
 # ── a medicine visit ──
 dict(id="call", motion="666_RE_Hello", group="visit", name="Calling you", zh="叫你", when="It is medicine time and she has not seen you yet",
      does="One arm shoots up and waves hard.", face="cheering",
      keys=[same(0, REST), (.75, (-25, -30, 10), (-125, -5, 25), (0, -8))]
           + [(round(.75 + .38 * (i + 1), 2), (-25, -30, 10), (-125, -70 if i % 2 == 0 else -5, 25), (6 if i % 4 < 2 else -2, -8)) for i in range(5)]
           + [same(3.6, REST)]),
 dict(id="invite", group="visit", name="Cheering you on", zh="加油", when="She asks you to take the medicine",
      does="Both fists pump, left, right, left, right.", face="cheering",
      keys=[same(0, REST)] + swing([.6, 1.0, 1.4, 1.8, 2.2, 2.6], (-100, -70, 12), (-30, -70, 12), lambda i: (6 if i % 2 else -6, -4))
           + [same(3.4, REST)]),
 dict(id="watch", group="visit", name="Watching closely", zh="專心看", when="You have the medicine in your hand", loop=True,
      does="Hands low, breathing with you. Her head only follows your face.", face="neutral",
      keys=[same(0, (-18, -45, 6)), same(1.6, (-26, -52, 8)), same(3.2, (-18, -45, 6))]),
 dict(id="hold", group="visit", name="Holding her breath", zh="屏住呼吸", when="Your hand reaches your mouth",
      does="Eyes go wide, both fists snap up to her tummy, then she freezes.", face="surprised",
      keys=[same(0, (-18, -45, 6)), same(.25, (-38, -70, 2)), same(2.0, (-38, -70, 2)), same(2.4, (-18, -45, 6))]),
 dict(id="yay", motion="666_RE_Thanks", group="visit", name="You did it!", zh="太棒了", when="The medicine is eaten", lights=True,
      does="A quick crouch, both arms fly up, she shakes them and looks left and right.", face="happy", confetti=True,
      keys=[same(0, REST), same(.3, (-8, -45, 0), (0, 8)), same(1.15, (-150, -5, 35), (0, -10))]
           + swing([round(1.15 + .36 * (i + 1), 2) for i in range(6)], (-90, -15, 50), (-150, -5, 30),
                   lambda i: ((6, 12, 0, -12, -6, 0)[i], -8))
           + [same(3.7, (-150, -5, 55), (0, -10)), same(4.7, REST)]),
 dict(id="hug", keys_in=joined(10), group="visit", name="A hug for you", zh="抱抱", when="Right after the cheer, and when you thank her",
      does="Arms open wide, then close softly around you.", face="loving",
      keys=[same(0, REST), same(.7, (-80, -5, 55), (0, -6)), same(1.3, (-80, -55, 12), (0, 4)), (1.9, (-80, -55, 12), (-80, -55, 12), (6, 4)),
            (2.5, (-80, -55, 12), (-80, -55, 12), (-6, 4)), same(3.2, REST)]),
 dict(id="worry", group="visit", name="Worried about you", zh="擔心", when="The medicine was not taken, or you say no",
      does="One hand goes to her cheek and she slowly shakes her head.", face="worried",
      keys=[same(0, REST), (1.0, (-12, -20, 0), (-98, -70, 4), (0, 8)), (1.7, (-12, -20, 0), (-98, -70, 4), (10, 8)),
            (2.6, (-12, -20, 0), (-98, -70, 4), (-10, 8)), (3.2, (-12, -20, 0), (-98, -70, 4), (0, 8)), same(4.2, REST)]),
 dict(id="stop", group="visit", name="Wait!", zh="等一下", when="You reach for a dose that is too soon, or one too many",
      does="Both hands shoot out in front of her and shake: not now.", face="afraid",
      keys=[same(0, REST), same(.6, (-92, -8, 8), (0, -4))]
           + [same(round(.6 + .33 * (i + 1), 2), (-92, -8, 52 if i % 2 == 0 else 5), (7 if i % 2 == 0 else -7, -4)) for i in range(5)]
           + [same(3.1, REST)]),
 dict(id="bye", keys_in=joined(10), group="visit", name="See you later", zh="再見", when="The visit or the chat ends",
      does="A big sideways wave with a little bow.", face="smiling",
      keys=[same(0, REST), (.9, (-10, -20, 5), (-145, -5, 8), (0, -6))]
           + [(round(.9 + .34 * (i + 1), 2), (-10, -20, 5), (-145, -5, 55 if i % 2 == 0 else 5), (0, -6)) for i in range(5)]
           + [same(3.5, REST, (0, 9)), same(4.1, REST)]),
 # ── a chat ──
 dict(id="talk", group="chat", name="Telling you something", zh="說話", when="She is speaking", loop=True,
      does="Her hands talk too: one, the other, then both open.", face="talking",
      keys=[same(0, (-15, -30, 8)), (.6, (-65, -50, 18), (-15, -30, 8), (5, -2)), (1.2, (-40, -35, 12), (-20, -35, 8), (3, 0)),
            (1.8, (-15, -30, 8), (-65, -50, 18), (-5, -2)), (2.4, (-25, -35, 10), (-40, -35, 12), (-3, 0)),
            same(3.0, (-55, -25, 42), (0, -4)), same(3.7, (-15, -30, 8))]),
 dict(id="listen", motion="666_BA_Nodhead", group="chat", name="All ears", zh="聽你說", when="You are speaking",
      does="A hand goes behind her ear and she leans towards you.", face="neutral",
      keys=[same(0, REST), (.8, (-118, -70, 14), (-12, -25, 4), (10, 4)), (2.4, (-118, -70, 14), (-12, -25, 4), (10, 4)), same(3.3, REST)]),
 dict(id="laugh", group="chat", name="Laughing", zh="哈哈", when="Something is funny",
      does="Her head bounces and her arms shake.", face="happy",
      keys=[same(0, REST), same(.45, (-30, -55, 8), (0, -6))]
           + [same(round(.45 + .27 * (i + 1), 2), (-74, -66, 28) if i % 2 == 0 else (-30, -55, 8), (0, 4 if i % 2 == 0 else -6)) for i in range(7)]
           + [same(3.0, REST)]),
 dict(id="wow", group="chat", name="Surprised", zh="哇", when="You tell her something unexpected",
      does="Both arms jump up and she freezes with huge eyes.", face="surprised",
      keys=[same(0, REST), same(.62, (-110, -35, 52), (0, -10)), same(1.6, (-110, -35, 52), (0, -10)), same(2.4, REST)]),
 dict(id="sad", group="chat", name="Sad with you", zh="陪你難過", when="You tell her something sad",
      does="Slow on purpose. Her head sinks and both hands come to her heart.", face="sad",
      keys=[same(0, REST), same(1.4, (-52, -70, 2), (0, 10)), (2.6, (-52, -70, 2), (-52, -70, 2), (5, 10)), (3.8, (-52, -70, 2), (-52, -70, 2), (-5, 10)), same(5.2, REST)]),
 dict(id="bitter", group="chat", name="So bitter!", zh="好苦", when="You say the medicine tastes bad",
      does="She shudders with you: hands up, head shaking, tongue out.", face="disgusted",
      keys=[same(0, REST), same(.6, (-76, -60, 26), (0, -5))]
           + [same(round(.6 + .36 * (i + 1), 2), (-104, -68, 44) if i % 2 == 0 else (-56, -48, 12), (9 if i % 2 == 0 else -9, -2)) for i in range(5)]
           + [same(3.2, REST)]),
 dict(id="pout", group="chat", name="Pretend angry", zh="哼", when="You ask her to look angry, as a game",
      does="Hands on her hips, two little stomps, then she turns her nose up.", face="angry",
      keys=[same(0, REST), same(.6, (-8, -68, 50), (0, 4)), same(.9, (-48, -68, 50), (0, 8)), same(1.2, (-8, -68, 50), (0, 0)), same(1.5, (-48, -68, 50), (0, 8)),
            same(1.8, (-8, -68, 50), (0, 0)), same(2.3, (-8, -68, 50), (18, -8)), same(3.1, (-8, -68, 50), (18, -8)), same(3.9, REST)]),
 # ── a touch ──
 dict(id="pat", group="touch", sensor="head", name="Head pat", zh="摸摸頭", when="You tap her head",
      does="She pushes up into your hand and wiggles.", face="smiling",
      keys=[same(0, REST), same(.4, (-30, -55, 8), (0, -10))] + swing([.72, 1.04, 1.36, 1.68], (-62, -64, 20), (-12, -45, 4), lambda i: (8 if i % 2 else -8, -8))
           + [same(2.4, REST)]),
 dict(id="melt", group="touch", sensor="head", name="Long head pat", zh="好舒服", when="You keep your hand on her head", loop=True,
      does="Eyes closed, she sways slowly for as long as you stay.", face="dreamy",
      keys=[(0, (-10, -20, 4), (-10, -20, 4), (-8, 2)), (1.4, (-16, -26, 8), (-10, -20, 4), (8, 4)), (2.8, (-10, -20, 4), (-10, -20, 4), (-8, 2))]),
 dict(id="cheek", group="touch", sensor="face", name="Cheek poke", zh="害羞", when="You touch her cheek",
      does="She turns away shyly, hides behind one hand, then peeks back.", face="shy",
      keys=[same(0, REST), (.75, (-10, -20, 0), (-112, -70, 2), (16, 6)), (1.5, (-10, -20, 0), (-112, -70, 2), (16, 6)),
            (2.0, (-10, -20, 0), (-112, -70, 2), (-4, 0)), same(2.9, REST)]),
 dict(id="tummy", group="touch", sensor="chest", name="Tummy tickle", zh="好癢", when="You touch her chest",
      does="Arms snap in to protect her tummy and she laughs.", face="happy",
      keys=[same(0, REST), same(.42, (-40, -68, 0), (0, 8))]
           + [(round(.42 + .3 * (i + 1), 2), (-64, -70, 0) if i % 2 else (-20, -56, 0), (-20, -56, 0) if i % 2 else (-64, -70, 0), (7 if i % 2 else -7, 6)) for i in range(5)]
           + [same(2.6, REST)]),
 dict(id="hand", group="touch", sensor="hand", name="Holding hands", zh="牽手", when="You take one of her hands",
      does="The hand you hold stays still. Only the other one waves.", face="loving",
      keys=[same(0, REST), (.7, (0, 0, 0), (-100, -20, 25), (12, 4)), (1.05, (0, 0, 0), (-100, -65, 25), (12, 4)), (1.4, (0, 0, 0), (-100, -20, 25), (12, 4)),
            (1.75, (0, 0, 0), (-100, -65, 25), (12, 4)), same(2.6, REST)]),
]

BEAT = .6   # 100 a minute
def dance():
    """Fists, pointing up to each side, claps, wings, both arms up."""
    keys, t = [same(0, REST)], [0.0]
    def beat(left, right, neck, beats=1.0):
        t[0] = round(t[0] + beats * BEAT, 2); keys.append((t[0], left, right, neck))
    a, b = (-50, -70, 12), (-15, -55, 8)
    for i in range(4): beat(*((a, b) if i % 2 == 0 else (b, a)), (0, 8 if i % 2 == 0 else -4))
    up, pump, low = (-115, -15, 35), (-95, -50, 25), (-25, -60, 15)
    for side in (1, -1, 1):
        for arm in (up, pump): beat(*((arm, low) if side > 0 else (low, arm)), (14 * side, -6 if arm is up else 2))
    open_, clap = (-75, -45, 30, -15), (-75, -55, 8, -58)
    for i in range(5):
        beat(open_, open_, (0, -4), 1.0 if i == 0 else .5); beat(clap, clap, (0, 6), .5)
    high, wide = (-90, -5, 55), (-40, -5, 45)
    for i in range(4): beat(*((high, wide) if i % 2 == 0 else (wide, high)), (12 if i % 2 == 0 else -12, 0))
    for arm in ((-145, -10, 30), (-125, -30, 45), (-145, -10, 30), (-145, -10, 30)): beat(arm, arm, (0, -8))
    beat(REST, REST, (0, 0), 1.6)
    return keys
M.append(dict(id="dance", group="chat", name="Dancing", zh="跳舞", when="You ask her to dance", lights=True, confetti=True,
              does="Fists, pointing up to each side, claps, wings, and both arms up.", face="happy", keys=dance()))

def check(m, keys):
    assert m["face"] in FACES, (m["id"], m["face"])
    # NUWA's own motion, for a robot whose arm joints are not measured (device/<name>.json: arms.nuwa_motions). Only the ones
    # seen on a Kebbi (device/team), never while a dose is watched (hands in the picture) or under somebody's hand.
    assert m.get("motion") in MOTIONS and (not m.get("motion") or m["group"] != "touch" and m["id"] not in ("watch", "hold")), (m["id"], "motion")
    fastest = 0
    for k in keys:
        for arm in k[1:3]:
            for value, name in zip(arm, ("lift", "elbow", "out", "in") if IN else ("lift", "elbow", "out")):
                if name == "out" and value < LIMITS[name][0]: continue   # the arms hang a little out there: Body keeps them there
                low, high = LIMITS[name]; assert low <= value <= high, (m["id"], k[0], name, value)
            assert m["id"] not in ("watch", "hold") or arm[0] >= WATCH_LIFT, (m["id"], "hands in the camera's picture")
        for value, name in zip(k[3], ("yaw", "pitch")):
            low, high = LIMITS[name]; assert low <= value <= high, (m["id"], k[0], name, value)
    for a, b in zip(keys, keys[1:]):
        for i in (1, 2):   # on the way into and out of a far inward arm it is up or wide all along
            if min((*x[i], 0, 0)[3] if len(x[i]) > 3 else 0 for x in (a, b)) < -50:
                assert all(x[i][0] <= -60 or x[i][2] >= 40 for x in (a, b)), (m["id"], a[0], "a low arm inward hits her body")
        dt = b[0] - a[0]; assert dt > 0, (m["id"], b[0])
        arm = max(abs(x - y) for i in (1, 2) for x, y in zip((*a[i], 0)[:4], (*b[i], 0)[:4])) / dt
        neck = max(abs(x - y) for x, y in zip(a[3], b[3])) / dt
        assert arm <= ARM_SPEED + .5, (m["id"], a[0], b[0], "arm", round(arm)); assert neck <= NECK_SPEED + .5, (m["id"], a[0], b[0], "neck", round(neck))
        fastest = max(fastest, arm)
    if m.get("loop"): assert keys[0][1:] == keys[-1][1:], (m["id"], "does not loop")
    return round(fastest)

if __name__ == "__main__":
    for m in M:
        ways = [m["keys"], *([m["keys_in"]] if "keys_in" in m else [])]
        m["speed"] = max(check(m, keys) for keys in (ways if IN else ways[:1]))
        m["seconds"] = max(keys[-1][0] for keys in ways)   # what the laptop waits for
    Path(__file__).with_name("emotions.json").write_text(json.dumps(M, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    for m in M: print(f"{m['group']:6} {m['id']:7} {m['seconds']:4} s  fastest arm {m['speed']:3} deg/s")
