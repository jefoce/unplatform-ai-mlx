"""What a guide video needs, before the model loads."""

import os
import shutil
import subprocess

import pytest

import ltx_guides
from inputs import InputError

EDIT = {"role": "edit", "path": "lora"}
CONTROL = {"role": "control", "path": "lora"}
VIDEO = {"kind": "video", "path": "a.mp4"}
PICTURE = {"kind": "image", "path": "a.png"}


def test_takes_a_video_and_its_changed_first_frame():
    guide = ltx_guides.guide_of(EDIT, [PICTURE, VIDEO])

    assert (guide.mode, guide.video, guide.picture) == ("edit", "a.mp4", "a.png")


def test_control_needs_no_picture():
    assert ltx_guides.guide_of(CONTROL, [VIDEO]).picture is None


@pytest.mark.parametrize(
    ("add_on", "files"),
    [
        (EDIT, [VIDEO]),
        (EDIT, [PICTURE]),
        (CONTROL, [VIDEO, VIDEO]),
        (CONTROL, [VIDEO, PICTURE, PICTURE]),
        (CONTROL, [VIDEO, {"kind": "audio", "path": "a.wav"}]),
    ],
)
def test_refuses_files_that_do_not_fit(add_on, files):
    with pytest.raises(InputError):
        ltx_guides.guide_of(add_on, files)


@pytest.mark.parametrize(("found", "seconds", "expected"), [(120, 5, 121), (110, 5, 113), (73, 4, 73), (300, 5, 121)])
def test_an_edit_is_as_long_as_its_video(found, seconds, expected):
    assert ltx_guides.length_of(found, seconds * 24 + 1) == expected


def clip(folder, *sound):
    """A short video, with the sound the arguments make."""
    file = os.path.join(folder, "clip.mov")
    picture = ["-f", "lavfi", "-i", "testsrc2=size=64x64:rate=24:duration=1"]
    subprocess.run(["ffmpeg", "-v", "error", *picture, *sound, "-c:v", "mpeg4", file], check=True)

    return file


needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
SINE = ["-f", "lavfi", "-i", "sine=duration=1", "-c:a", "aac"]


@needs_ffmpeg
def test_keeps_the_sound_of_a_video(tmp_path):
    assert os.path.getsize(ltx_guides.sound_of(clip(tmp_path, *SINE), tmp_path)) > 80_000


@needs_ffmpeg
def test_a_silent_video_has_no_sound(tmp_path):
    assert ltx_guides.sound_of(clip(tmp_path), tmp_path) is None


@needs_ffmpeg
def test_a_sound_that_cannot_be_read_ends_the_run(tmp_path, monkeypatch):
    monkeypatch.setattr(ltx_guides, "run_ffmpeg", lambda _: subprocess.CompletedProcess([], 1, b"", b"Unknown format"))

    with pytest.raises(InputError, match="sound"):
        ltx_guides.sound_of(clip(tmp_path, *SINE), tmp_path)
