import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from video_upscale import _save_frame_png, find_pending, list_frames  # noqa: E402


def _png(p, size=(8, 4)):
    Image.fromarray(np.zeros((size[1], size[0], 3), np.uint8)).save(p)


def test_numeric_sort(tmp_path):
    for n in (1, 999, 1000, 1001, 9999, 10000, 10001, 10380):
        _png(tmp_path / f"frame_{n:04d}.png")
    got = [int(p.stem.split("_")[1]) for p in list_frames(tmp_path)]
    assert got == sorted(got)
    names = sorted(p.name for p in tmp_path.glob("*.png"))  # lexicographic order is NOT numeric
    assert [int(n[6:-4]) for n in names] != got


def test_find_pending_validates(tmp_path):
    fr, up = tmp_path / "f", tmp_path / "u"
    fr.mkdir(); up.mkdir()
    for n in range(1, 6):
        _png(fr / f"frame_{n:04d}.png")
    _png(up / "frame_0001.png", (32, 16))            # valid
    _png(up / "frame_0002.png", (10, 10))            # wrong size
    (up / "frame_0003.png").write_bytes(b"\x89PNG trunc")  # corrupt
    (up / "frame_0004.png.tmp").write_bytes(b"x")    # stale tmp
    pending, done = find_pending(fr, up, (32, 16))
    assert done == 1
    assert [p.name for p in pending] == [f"frame_{n:04d}.png" for n in (2, 3, 4, 5)]
    assert not list(up.glob("*.tmp"))


def test_save_is_atomic(tmp_path):
    out = tmp_path / "frame_0001.png"
    _save_frame_png(str(out), np.zeros((4, 8, 3), np.float32))
    assert out.exists() and not list(tmp_path.glob("*.tmp"))
