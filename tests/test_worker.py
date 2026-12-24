"""The worker as the app drives it, with a runner that needs no model."""

import ast
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ENGINE = Path(__file__).resolve().parent.parent / "engine"

RUNNER = """
from inputs import InputError


class Engine:
    def __init__(self, send):
        self.send = send

    def load(self, message):
        print("noise from a library")

    def generate(self, message):
        if message["prompt"] == "bad":
            raise InputError("This size is too large")

        self.send("progress", id=message["id"], step=1, total=2)
"""


@pytest.fixture
def folder(tmp_path):
    for name in ("worker.py", "inputs.py"):
        shutil.copy(ENGINE / name, tmp_path)

    (tmp_path / "runner_mflux.py").write_text(RUNNER)
    package = tmp_path / "site-mflux" / "mlx"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("")
    (package / "core.py").write_text("def get_peak_memory():\n    return 5\n")

    return tmp_path


def talk(folder, *messages):
    result = subprocess.run(
        [sys.executable, "-I", "-B", folder / "worker.py", "mflux"],
        input="".join(json.dumps(message) + "\n" for message in messages),
        capture_output=True,
        text=True,
        timeout=30,
        check=True,
    )

    return [json.loads(line) for line in result.stdout.splitlines()], result.stderr


def test_answers_only_with_messages(folder):
    answers, log = talk(folder, {"type": "load"}, {"type": "generate", "id": "a", "prompt": "cat"})

    assert answers == [
        {"type": "ready"},
        {"type": "loaded"},
        {"type": "progress", "id": "a", "step": 1, "total": 2},
        {"type": "done", "id": "a", "peakBytes": 5},
    ]
    assert "noise from a library" in log


def test_goes_on_after_a_bad_request(folder):
    bad = {"type": "generate", "id": "a", "prompt": "bad"}
    good = {"type": "generate", "id": "b", "prompt": "cat"}
    answers, _ = talk(folder, bad, good)

    assert answers[1] == {"type": "error", "id": "a", "message": "Input: This size is too large"}
    assert answers[-1]["type"] == "done"


def test_ends_when_the_app_closes_the_pipe(folder):
    assert talk(folder)[0] == [{"type": "ready"}]


def check(folder):
    command = [sys.executable, "-I", "-B", folder / "worker.py", "mflux", "check"]

    return subprocess.run(command, input="", capture_output=True, text=True, timeout=30, check=False)


def test_check_finds_a_missing_library(folder):
    site = folder / "site-mflux"

    for name in ("mflux", "cv2"):
        (site / f"{name}.py").write_text("")

    broken = check(folder)

    assert broken.returncode != 0
    assert broken.stdout == ""
    assert "transformers" in broken.stderr

    (site / "transformers.py").write_text("print('noise')")

    assert check(folder).stdout == '{"type": "checked"}\n'


def test_check_knows_every_runtime():
    source = ast.parse((ENGINE / "worker.py").read_text())
    tables = {}

    for node in source.body:
        name = ast.unparse(node.targets[0]) if isinstance(node, ast.Assign) else None

        if name in ("RUNTIMES", "LIBRARIES"):
            tables[name] = set(ast.literal_eval(node.value))

    assert tables["RUNTIMES"] == tables["LIBRARIES"]
