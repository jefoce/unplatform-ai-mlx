"""A LoRA made for the first pass has to be off in the next one, also when the model is read from the disk."""

import sys
import types
from pathlib import Path

import pytest

ENGINE = Path(__file__).resolve().parent.parent / "engine"

sys.path.insert(0, str(ENGINE))

import runner_ltx  # noqa: E402


class StreamingLTXModel:
    def __init__(self, *paths):
        object.__setattr__(self, "_lora_sources", [types.SimpleNamespace(_lora_path=path) for path in paths])


@pytest.fixture
def library(monkeypatch):
    streaming = types.SimpleNamespace(StreamingLTXModel=StreamingLTXModel)
    parts = types.SimpleNamespace(attach_pending_loras=lambda _dit, _loras: None)

    for name, module in {
        "ltx_core_mlx": types.SimpleNamespace(),
        "ltx_core_mlx.loader": types.SimpleNamespace(),
        "ltx_core_mlx.loader.block_streaming": streaming,
        "ltx_pipelines_mlx": types.SimpleNamespace(),
        "ltx_pipelines_mlx.utils": types.SimpleNamespace(_orchestration=parts),
        "ltx_pipelines_mlx.utils._orchestration": parts,
    }.items():
        monkeypatch.setitem(sys.modules, name, module)


def left(pipeline):
    return [source._lora_path for source in pipeline.dit._lora_sources]


def test_a_streamed_model_keeps_only_the_loras_of_the_next_pass(library):
    loras = [{"path": "speed", "isFirstPass": True}, {"path": "style"}]
    pipeline = types.SimpleNamespace(dit=StreamingLTXModel("speed", "style"))
    first_pass = runner_ltx.FirstPassLoras(loras)
    first_pass.watch(pipeline, keep_others=False)

    # Merged into the weights, it could not come off.
    assert pipeline.lora_mode == "unfused"

    first_pass.remove()
    assert left(pipeline) == ["style"]

    first_pass.remove_all()
    assert left(pipeline) == []


def test_a_model_in_memory_is_left_to_its_handles(library):
    pipeline = types.SimpleNamespace(dit=object())
    first_pass = runner_ltx.FirstPassLoras([{"path": "speed", "isFirstPass": True}])
    detached = []
    first_pass.watch(pipeline, keep_others=False)
    first_pass.handles.append(types.SimpleNamespace(detach=lambda: detached.append("speed")))
    first_pass.remove()

    assert detached == ["speed"]
