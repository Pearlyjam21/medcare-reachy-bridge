"""Puts the data into page.src.html: index.html, the emotion preview (published as "Kebbi emotions")."""
from pathlib import Path
here = Path(__file__).parent
read = lambda name: (here / name).read_text(encoding="utf-8")
page = read("page.src.html")
for mark, name in (("__DATA__", "emotions.json"), ("__FACES__", "faces.json"), ("__MINE__", "face/originals.json"), ("__FACEJS__", "face.js")):
    assert page.count(mark) == 1, mark
    page = page.replace(mark, read(name))
(here / "index.html").write_text(page, encoding="utf-8", newline="\n")
