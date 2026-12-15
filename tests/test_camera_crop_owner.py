"""Camera crop characterization and single-owner guard (no camera or robot needed)."""

import ast
import io
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

from medcare_reachy.bridge import media, runner


SIZES = [(1280, 720), (640, 480), (480, 360), (1920, 1080), (1279, 720),
         (1281, 720), (400, 720), (960, 720), (1, 1), (7, 5), (8, 5),
         (9, 5), (3, 2), (2, 3), (1, 720), (720, 1)]


def old_media_crop(frame):
    height, width = frame.shape[:2]
    target_width = int(height * 4 / 3)
    if width > target_width:
        x = (width - target_width) // 2
        frame = frame[:, x:x + target_width]
    if frame.shape[1] != media.FRAME_WIDTH or frame.shape[0] != media.FRAME_HEIGHT:
        resized = Image.fromarray(np.ascontiguousarray(frame)).resize(
            (media.FRAME_WIDTH, media.FRAME_HEIGHT), Image.Resampling.BOX)
        frame = np.asarray(resized)
    return frame


def old_stream_jpeg(frame):
    height, width = frame.shape[:2]
    crop_width = min(width, int(height * 4 / 3))
    x = (width - crop_width) // 2
    crop = np.ascontiguousarray(frame[:, x:x + crop_width])
    image = Image.frombuffer("RGB", (crop_width, height), crop, "raw", "BGR", 0, 1)
    factor = crop_width // runner.STREAM_SIZE[0]
    if factor >= 2 and image.size == (runner.STREAM_SIZE[0] * factor, runner.STREAM_SIZE[1] * factor):
        image = image.reduce(factor)
    if image.size != runner.STREAM_SIZE:
        image = image.resize(runner.STREAM_SIZE, Image.Resampling.BILINEAR)
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=runner.STREAM_JPEG_QUALITY)
    return buffer.getvalue()


@pytest.mark.parametrize("width,height", SIZES)
def test_camera_crop_preserves_all_three_callers(width, height, monkeypatch):
    frame = np.random.default_rng(0).integers(0, 256, (height, width, 3), dtype=np.uint8)
    expected_media = old_media_crop(frame)
    expected_jpeg = old_stream_jpeg(frame)
    old_width = min(width, int(height * 4 / 3))
    old_left = (width - old_width) // 2
    owner = media.camera_crop_box
    assert owner(width, height) == (old_left, old_width)
    calls = []

    def crop_box(w, h):
        calls.append((w, h))
        return owner(w, h)

    monkeypatch.setattr(media, "camera_crop_box", crop_box)
    monkeypatch.setattr(runner, "camera_crop_box", crop_box)
    actual_media = media.crop_4_3(frame)
    np.testing.assert_array_equal(actual_media, expected_media)
    if expected_media is frame:
        assert actual_media is frame
    assert calls == [(width, height)]

    # Observe the actual pixels handed to the encoder, before any resampling or JPEG loss.
    encoded_crops = []
    frombuffer = Image.frombuffer

    def record_crop(mode, size, data, *args):
        encoded_crops.append(data.copy())
        return frombuffer(mode, size, data, *args)

    monkeypatch.setattr(Image, "frombuffer", record_crop)
    assert runner.encode_stream_jpeg(frame) == expected_jpeg
    assert calls == [(width, height)] * 2
    assert len(encoded_crops) == 1
    np.testing.assert_array_equal(encoded_crops[0], frame[:, old_left:old_left + old_width])

    camera_media = SimpleNamespace(camera=SimpleNamespace(resolution=(width, height)))
    for u, v in [(-1.0, -0.1), (0.0, 0.0), (0.125, 0.25), (0.5, 0.5),
                 (0.999, 0.999), (1.0, 1.0), (2.0, 3.0)]:
        # Old inverse, including both normalized-coordinate and strict-interior clamps.
        px = int(round(old_left + min(1.0, max(0.0, u)) * old_width))
        py = int(round(min(1.0, max(0.0, v)) * height))
        expected = min(width - 1, max(1, px)), min(height - 1, max(1, py))
        assert media.ReachyRobot._stream_pixel(camera_media, u, v) == expected
        # The inverse uses exactly the horizontal extent observed at the encoder.
        crop_x = int(round(old_left + min(1.0, max(0.0, u)) * encoded_crops[0].shape[1]))
        assert expected[0] == min(width - 1, max(1, crop_x))
    assert calls == [(width, height)] * 9


def test_stream_pixel_preserves_missing_resolution_default():
    for camera_media in [None, SimpleNamespace(), SimpleNamespace(camera=None),
                         SimpleNamespace(camera=SimpleNamespace(resolution=None))]:
        assert media.ReachyRobot._stream_pixel(camera_media, 0.5, 0.5) == (640, 360)


def test_camera_crop_ratio_has_one_owner():
    root = Path(__file__).resolve().parents[1] / "medcare_reachy"
    owner = root / "bridge" / "media.py"
    copies = []
    owner_count = 0
    for path in root.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
        owner_nodes = set()
        if path == owner:
            for node in tree.body:
                if isinstance(node, ast.FunctionDef) and node.name == "camera_crop_box":
                    owner_nodes.update(ast.walk(node))
        for node in ast.walk(tree):
            if (isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div)
                    and isinstance(node.right, ast.Constant) and node.right.value == 3
                    and isinstance(node.left, ast.BinOp) and isinstance(node.left.op, ast.Mult)
                    and isinstance(node.left.right, ast.Constant) and node.left.right.value == 4):
                if node in owner_nodes:
                    owner_count += 1
                else:
                    copies.append(f"{path.relative_to(root)}:{node.lineno}")
    assert not copies, copies
    assert owner_count == 1
