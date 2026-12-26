"""What a guide video needs, before the model loads."""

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
