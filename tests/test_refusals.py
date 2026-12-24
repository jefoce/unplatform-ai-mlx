"""What was refused once stays refused, and nothing large is read or kept for it."""

import gc
import sys
import types
import weakref
from pathlib import Path

import pytest

ENGINE = Path(__file__).resolve().parent.parent / "engine"

sys.path.insert(0, str(ENGINE))

import low_memory  # noqa: E402

import runner_h3  # noqa: E402
import runner_ltx  # noqa: E402
import runner_mflux  # noqa: E402
from inputs import InputError  # noqa: E402


def module(monkeypatch, name, **parts):
    found = types.ModuleType(name)
    vars(found).update(parts)
    monkeypatch.setitem(sys.modules, name, found)

    return found


class Picture:
    def __init__(self, model_path, model_config):
        self.callbacks = types.SimpleNamespace(register=lambda _callback: None)


@pytest.fixture
def images(monkeypatch):
    """The image runner with a model that has a plain and an edit form. Only the edit form cannot stream."""
    core = module(monkeypatch, "mlx.core", clear_cache=lambda: None, eval=lambda *_: None)
    module(monkeypatch, "mlx", core=core)
    edit = type("Edit", (Picture,), {})
    module(monkeypatch, "mflux.models.common.config", ModelConfig=types.SimpleNamespace(from_name=lambda name: name))
    module(monkeypatch, "mflux.models.plain", Plain=Picture)
    module(monkeypatch, "mflux.models.edit", Edit=edit)
    monkeypatch.setitem(runner_mflux.MODELS, "maker/model", ("plain", "Plain", ("edit", "Edit")))
    monkeypatch.setattr(runner_mflux, "known_name", lambda base: base)
    monkeypatch.setattr(runner_mflux.picture_decoder, "prepare", lambda *_: None)

    def prepare(model, _path):
        if isinstance(model, edit):
            raise InputError("cannot stream")

    monkeypatch.setattr(low_memory, "prepare", prepare)
    engine = runner_mflux.Engine(lambda *_args, **_fields: None)
    engine.load({"path": "model", "base": "maker/model", "stream": True})

    return engine


def test_a_refused_edit_is_refused_again(images):
    for _ in range(2):
        with pytest.raises(InputError):
            images.prepare(True)

    images.prepare(False)
    assert type(images.model) is Picture


def test_h3_refuses_before_it_reads_the_model(monkeypatch):
    loaded = []

    class Initializer:
        @staticmethod
        def _can_stream_blocks(_model):
            return False

    class MiniMaxH3:
        def __init__(self, stream_blocks, **_options):
            self.stream_blocks = stream_blocks and Initializer._can_stream_blocks(self)
            loaded.append("weights")

    core = module(monkeypatch, "mlx.core", set_cache_limit=lambda _limit: None)
    module(monkeypatch, "mlx", core=core)
    config = types.SimpleNamespace(minimax_h3=lambda: None)
    module(monkeypatch, "mflux.models.common.config", ModelConfig=config)
    module(monkeypatch, "mflux.models.minimax_h3.minimax_h3_initializer", MiniMaxH3Initializer=Initializer)
    module(monkeypatch, "mflux.models.minimax_h3.variants.minimax_h3", MiniMaxH3=MiniMaxH3)
    engine = runner_h3.Engine(None)
    engine.loras = []

    for _ in range(2):
        with pytest.raises(InputError, match="cannot be read from the SSD"):
            engine.load_plain({"path": "model", "stream": True})

    assert loaded == []

    engine.load_plain({"path": "model", "stream": False})
    assert loaded == ["weights"]


def test_nothing_keeps_a_pipeline_after_its_run(monkeypatch):
    def attach(_dit, _loras):
        return None

    parts = module(monkeypatch, "ltx_pipelines_mlx.utils._orchestration", attach_pending_loras=attach)
    module(monkeypatch, "ltx_pipelines_mlx.utils", _orchestration=parts)

    class Pipeline:
        dit = None

    pipeline = Pipeline()
    loras = runner_ltx.FirstPassLoras([{"path": "speed", "isFirstPass": True}])

    with pytest.raises(RuntimeError), loras.watching(pipeline):
        assert parts.attach_pending_loras is not attach
        raise RuntimeError("a run that failed")

    left = weakref.ref(pipeline)
    del pipeline
    gc.collect()

    assert parts.attach_pending_loras is attach
    assert left() is None
