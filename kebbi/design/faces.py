"""小慈's face, traced from the user's picture (face/source.png, 12 Dec 2026) into parts that move: faces.json.

The face is drawn on a black 1524 x 849 canvas (the picture's neutral panel, three times as large). Every part is a run
of cubic curves as plain numbers: x, y, then x1, y1, x2, y2, x, y for each curve. Parts of one kind have the same number
of curves, so one shape can flow into another: that is how she blinks, talks and changes her mood. The left eye and
brow are given around the middle of the iris; the right ones are their mirror image."""
import json
from pathlib import Path

W, H = 1524, 849
EYE_X, EYE_Y = 228, 452          # the irises, left and right of the middle (762)
MOUTH_Y = 640

# an open eye: `lid` the upper edge of the lashes from the outer tip, `gap` the opening clockwise from the outer corner
EYES = {
 "normal": dict(iris=90, lid=[-235,-34, -205,-40,-165,-138,-45,-140, 55,-140,98,-62,101,-5],
   gap=[-175,-18, -135,-66,-90,-88,-37,-90, 25,-92,72,-58,88,-27, 112,30,80,95,0,95, -95,95,-172,42,-175,-18]),
 "wide": dict(iris=80, lid=[-222,-14, -198,-25,-150,-136,-27,-138, 62,-136,92,-74,95,-20],
   gap=[-167,0, -140,-62,-90,-95,-27,-96, 45,-96,86,-50,92,0, 97,60,50,107,-23,107, -100,106,-165,60,-167,0]),
 "sad": dict(iris=90, lid=[-240,-40, -190,-52,-130,-74,-60,-88, -10,-98,60,-106,97,-68],
   gap=[-171,-3, -140,-25,-100,-42,-50,-52, 0,-60,60,-66,86,-50, 106,0,85,88,-10,88, -95,88,-168,50,-171,-3]),
 "angry": dict(iris=90, lid=[-242,-86, -190,-94,-140,-101,-72,-100, 10,-98,75,-55,101,0],
   gap=[-173,-47, -150,-53,-120,-56,-87,-55, 0,-55,60,-35,88,-5, 100,40,75,90,-5,90, -95,88,-160,30,-173,-47]),
 "half": dict(iris=90, lid=[-250,-47, -190,-50,-140,-49,-72,-47, 0,-45,60,-38,105,-6],
   gap=[-178,-3, -150,-5,-120,-6,-87,-6, -20,-6,50,-5,90,2, 100,40,75,96,-20,96, -100,94,-165,60,-178,-3]),
 "shut": dict(iris=90, lid=[-236,2, -196,20,-140,48,-45,52, 34,54,84,36,108,6],
   gap=[-176,40, -140,64,-90,84,-37,86, 25,88,72,70,90,44, 72,71,25,90,0,90, -90,88,-140,67,-176,40]),
}
# a laughing eye: three filled shapes, in this order
LAUGH_EYE = dict(
 lash=[-224,33, -204,37,-184,40,-164,42, -139,-3,-94,-29,-39,-29, 26,-28,86,8,120,77, 86,45,26,22,-24,22, -74,23,-124,45,-154,80, -185,62,-205,48,-224,33],
 shine=[-162,40, -139,-3,-94,-28,-39,-28, 26,-27,81,7,103,46, 70,18,26,-5,-39,-5, -94,-4,-134,10,-162,40],
 crease=[-167,14, -134,-34,-84,-50,-39,-50, 26,-49,86,-4,107,43, 80,5,26,-37,-39,-37, -84,-37,-134,-20,-167,14])
BROWS = {
 "up": [-175,-210, -140,-265,-80,-300,-17,-300, 35,-300,65,-272,75,-250, 60,-246,20,-262,-17,-262, -70,-262,-125,-240,-175,-210],
 "sad": [-150,-150, -104,-154,-54,-172,-14,-192, 16,-207,41,-227,62,-248, 70,-217,43,-177,3,-156, -42,-136,-104,-138,-150,-150],
 "worry": [-135,-188, -89,-192,-39,-210,1,-230, 31,-245,52,-262,66,-282, 76,-252,54,-215,16,-194, -28,-174,-89,-176,-135,-188],
 "angry": [-110,-212, -70,-180,-20,-150,30,-125, 65,-108,100,-100,123,-95, 110,-78,70,-76,30,-93, -30,-118,-80,-165,-110,-212],
 "cross": [-144,-183, -95,-150,-40,-118,20,-104, 55,-98,90,-98,112,-101, 108,-78,70,-66,25,-74, -40,-88,-100,-130,-144,-183],
}
MOUTHS = {   # `line` is the round pen that softens the corners
 "smile": dict(line=15, d=[-74,-12, -45,15,-20,22,0,22, 20,22,45,15,74,-12, 45,20,20,28,0,28, -20,28,-45,20,-74,-12]),
 "small": dict(line=13, d=[-40,-4, -25,10,-12,14,0,14, 12,14,25,10,40,-4, 25,13,12,18,0,18, -12,18,-25,13,-40,-4]),
 "frown": dict(line=14, d=[-74,14, -45,-14,-20,-20,0,-20, 20,-20,45,-14,74,14, 45,-9,20,-15,0,-15, -20,-15,-45,-9,-74,14]),
 "flat": dict(line=14, d=[-68,8, -40,1,-20,-1,0,-1, 20,-1,40,1,68,8, 40,9,20,6,0,6, -20,6,-40,9,-68,8]),
 "open": dict(line=14, d=[-86,-30, -50,-32,-25,-32,0,-32, 25,-32,50,-32,86,-30, 82,45,40,82,0,82, -40,82,-82,45,-86,-30]),
 "talk": dict(line=14, d=[-52,-16, -30,-20,-15,-21,0,-21, 15,-21,30,-20,52,-16, 48,24,24,42,0,42, -24,42,-48,24,-52,-16]),
 "dome": dict(line=14, d=[-78,60, -76,0,-40,-36,0,-36, 40,-36,76,0,78,60, 50,60,25,60,0,60, -25,60,-50,60,-78,60]),
 "o": dict(line=6, d=[-52,4, -52,-38,-28,-70,0,-70, 28,-70,52,-38,52,4, 52,46,28,78,0,78, -28,78,-52,46,-52,4]),
 "yuck": dict(line=10, d=[-78,18, -50,-12,-10,-20,20,-34, 50,-48,78,-30,76,-8, 74,14,40,6,10,16, -20,28,-76,44,-78,18]),
}
face = lambda eye="normal", brow="up", mouth="smile", mark=None, blush=1, eye2=None, brow2=None: dict(
    eyes=[eye, eye2 or eye], brows=[brow, brow2 or brow], mouth=mouth, mark=mark, blush=blush)
FACES = {
 # the seven of the picture
 "happy": face("laugh", "up", "open", "rays"), "sad": face("sad", "sad", "frown"), "angry": face("angry", "angry", "flat", "anger"),
 "afraid": face("wide", "worry", "dome", "sweat"), "surprised": face("wide", "up", "o", "rays"),
 "disgusted": face("half", "cross", "yuck", "stink", eye2="normal", brow2="up"), "neutral": face(),
 # the same parts put together for the moments in between
 "cheering": face("normal", "up", "open", "rays"), "smiling": face("laugh", "up", "smile"), "loving": face("laugh", "up", "smile", "heart", 1.6),
 "shy": face("laugh", "worry", "small", None, 2), "dreamy": face("shut", "up", "smile", None, 1.5), "talking": face("normal", "up", "talk"),
 "worried": face("sad", "worry", "frown", "sweat"),
}
COLORS = dict(white="#ffffff", lash="#030c12", teal="#0a6984", tealLight="#2f6b80", edge="#a9cdf0", lavender="#a99fdb", brow="#a99fcb", browLight="#dcd5f3",
              mouth="#f26b62", tongue="#fd867a", line="#f5796e", blush="#d24a44", blushLine="#fb938b", rays="#fbd85b", sweat="#8cd4fc", anger="#f5696a", stink="#bef8ce", heart="#ff8fa3")

def check():
    for kind, size in ((EYES, None), (BROWS, 26), (MOUTHS, 26)):
        for name, part in kind.items():
            if kind is EYES: assert (len(part["lid"]), len(part["gap"])) == (14, 26), name
            else: assert len(part["d"] if kind is MOUTHS else part) == size, (name, len(part))
    for name, f in FACES.items():
        assert all(e == "laugh" or e in EYES for e in f["eyes"]) and all(b in BROWS for b in f["brows"]) and f["mouth"] in MOUTHS, name

check()
DATA = dict(w=W, h=H, eyeX=EYE_X, eyeY=EYE_Y, mouthY=MOUTH_Y, eyes=EYES, laugh=LAUGH_EYE, brows=BROWS, mouths=MOUTHS, faces=FACES, colors=COLORS)
if __name__ == "__main__":
    Path(__file__).with_name("faces.json").write_text(json.dumps(DATA, separators=(",", ":")), encoding="utf-8")
    print(len(FACES), "faces from", len(EYES) + 1, "eyes,", len(BROWS), "brows,", len(MOUTHS), "mouths")
