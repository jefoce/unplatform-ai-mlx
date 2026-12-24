"""LoRAs of Krea 2 that work only in the first steps."""

import krea_steps


def test_marks_only_early_loras():
    files = [{"scale": 1.0}, {"scale": 1.0, "minSigma": 0.93}, {"scale": 1.0, "minSigma": None}]
    scales = krea_steps.marked(files)

    assert scales[0] == scales[2] == 1.0
    assert scales[1] != 1.0
    assert abs(scales[1] - 1.0) < 1e-5


def test_two_early_loras_of_one_scale_stay_apart():
    files = [{"scale": 0.8, "minSigma": 0.93}, {"scale": 0.8, "minSigma": 0.9}]

    assert len(set(krea_steps.marked(files))) == 2
