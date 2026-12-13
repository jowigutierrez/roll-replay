"""prepare_window: the demo cuts long uploads to the analysed window before
the heavy stages (a 40 s phone video once left the live demo without a
result). Synthetic videos only; needs OpenCV, and ffmpeg for the cut."""

import os
import shutil

import numpy as np
import pytest
from phase2.clip_inference import prepare_window, video_duration, video_info

cv2 = pytest.importorskip("cv2")
needs_ffmpeg = pytest.mark.skipif(not (shutil.which("ffmpeg") and shutil.which("ffprobe")),
                                  reason="ffmpeg/ffprobe not installed")


def _video(path, seconds, fps=10, size=(320, 180)):
    """A small mp4 whose frame brightness encodes the time (for checking
    which part of the source the cut kept)."""
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    for i in range(int(seconds * fps)):
        frame = np.full((size[1], size[0], 3), int(255 * i / (seconds * fps)), np.uint8)
        w.write(frame)
    w.release()
    return str(path)


@needs_ffmpeg
def test_long_video_is_cut_to_the_window(tmp_path):
    src = _video(tmp_path / "long.mp4", 40)
    win = prepare_window(src, str(tmp_path / "w.mp4"), start_s=0.0, max_s=10.0)
    assert win["trimmed"] and win["reencoded"]
    assert win["source_duration_s"] == pytest.approx(40, abs=0.2)
    assert (win["start_s"], win["end_s"]) == (0.0, 10.0)
    assert video_duration(win["path"]) == pytest.approx(10, abs=0.2)
    info = video_info(win["path"])
    assert info["fps"] == pytest.approx(30, abs=0.1)  # constant training fps
    assert info["frames"] == pytest.approx(300, abs=3)


@needs_ffmpeg
def test_window_starts_at_the_requested_time(tmp_path):
    src = _video(tmp_path / "long.mp4", 40)
    win = prepare_window(src, str(tmp_path / "w.mp4"), start_s=20.0, max_s=10.0)
    assert (win["start_s"], win["end_s"]) == (20.0, 30.0)
    cap = cv2.VideoCapture(win["path"])
    ok, frame = cap.read()
    cap.release()
    assert ok and frame.mean() == pytest.approx(255 * 0.5, abs=10)  # source t = 20 s


@needs_ffmpeg
def test_short_video_is_not_flagged_as_trimmed(tmp_path):
    src = _video(tmp_path / "short.mp4", 6)
    win = prepare_window(src, str(tmp_path / "w.mp4"), max_s=10.0)
    assert not win["trimmed"]
    assert win["end_s"] == pytest.approx(6, abs=0.2)


@needs_ffmpeg
def test_large_frames_are_downscaled(tmp_path):
    src = _video(tmp_path / "big.mp4", 2, size=(1920, 1080))
    win = prepare_window(src, str(tmp_path / "w.mp4"), max_s=10.0, max_side=640)
    info = video_info(win["path"])
    assert (info["width"], info["height"]) == (640, 360)


@needs_ffmpeg
def test_portrait_keeps_orientation_and_limits_long_side(tmp_path):
    src = _video(tmp_path / "tall.mp4", 2, size=(360, 640))
    win = prepare_window(src, str(tmp_path / "w.mp4"), max_s=10.0, max_side=320)
    info = video_info(win["path"])
    assert info["height"] == 320 and info["width"] == 180


def test_start_past_the_end_is_a_clear_error(tmp_path):
    src = _video(tmp_path / "short.mp4", 6)
    with pytest.raises(ValueError, match="pick an earlier start"):
        prepare_window(src, str(tmp_path / "w.mp4"), start_s=30.0)


def test_without_ffmpeg_falls_back_to_the_original(tmp_path, monkeypatch):
    src = _video(tmp_path / "long.mp4", 40)
    real_which = shutil.which
    monkeypatch.setattr("phase2.clip_inference.shutil.which",
                        lambda name: None if name in ("ffmpeg", "ffprobe") else real_which(name))
    win = prepare_window(src, str(tmp_path / "w.mp4"), max_s=10.0)
    assert win["path"] == src and not win["reencoded"] and win["trimmed"]
    assert not os.path.exists(tmp_path / "w.mp4")
