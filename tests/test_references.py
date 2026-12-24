"""Pictures that are made smaller for a run leave nothing beside its result."""

import sys
import tempfile
import types
from pathlib import Path

ENGINE = Path(__file__).resolve().parent.parent / "engine"

sys.path.insert(0, str(ENGINE))

import runner_mflux  # noqa: E402


class Picture:
    width = 4000
    height = 4000

    def convert(self, _mode):
        return self

    def resize(self, _size, _filter):
        return self

    def save(self, path):
        Path(path).write_text("smaller")


def test_smaller_references_are_gone_after_the_run(tmp_path, monkeypatch):
    image = types.SimpleNamespace(open=lambda _path: Picture(), LANCZOS=1)
    ops = types.SimpleNamespace(exif_transpose=lambda picture: picture)
    monkeypatch.setitem(sys.modules, "PIL", types.SimpleNamespace(Image=image, ImageOps=ops))
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))

    engine = runner_mflux.Engine(None)
    engine.base = "ideogram-ai/ideogram-4.6-dev"
    seen = []
    monkeypatch.setattr(engine, "draw", lambda _message, images: seen.extend(map(Path.read_text, map(Path, images))))
    engine.generate({"images": ["a.png", "b.png"], "output": str(tmp_path / "out.png")})

    assert seen == ["smaller", "smaller"]
    assert list(tmp_path.iterdir()) == []
