"""MiniMax-H3 logic that needs neither MLX nor a model."""

import sys
import types

import pytest

import runner_h3
from h3_two_sizes import draw

FLEX = [1.0, 0.75, 0.5, 0.25, 0.1, 0.04, 0]


class Frame:
    def __init__(self, size):
        self.size = size

    def resize(self, size, _filter):
        return Frame(size)


class Model:
    """Records every pass and what was enlarged between them."""

    def __init__(self):
        self.passes = []
        self.enlarged = None

    def generate_from(self, references, **options):
        self.passes.append({"references": references, **options})
        options["on_step"](0)

        return [Frame((options["width"], options["height"]))], "sound"

    def encode_picture(self, frames):
        self.enlarged = frames[0].size

        return "picture"


@pytest.fixture
def pillow(monkeypatch):
    image = types.SimpleNamespace(Resampling=types.SimpleNamespace(LANCZOS=1))
    monkeypatch.setitem(sys.modules, "PIL", types.SimpleNamespace(Image=image))


def test_draws_small_first_and_goes_on_at_full_size(pillow):
    model, steps = Model(), []

    draw(
        model,
        {"width": 448, "height": 256, "steps": 3},
        read=lambda width, height: (width, height),
        width=832,
        height=480,
        seed=21,
        knots=FLEX,
        on_step=steps.append,
        prompt="cat",
        frames=124,
    )

    small, full = model.passes

    assert (small["width"], small["stop"], small["knots"]) == (448, 3, FLEX)
    assert model.enlarged == (832, 480)
    assert (full["width"], full["steps"], full["knots"]) == (832, 3, [0.25, 0.1, 0.04, 0])
    assert full["start"] == ("picture", "sound")
    assert full["seed"] != small["seed"]
    assert steps == [0, 3]


def test_reads_the_time_shift_from_noise_levels():
    levels = [12 * at / (1 + 11 * at) for at in (1, 0.75, 0.5, 0.25, 0)]

    assert runner_h3.shift_of(levels) == 12
    assert runner_h3.shift_of(None) is None
