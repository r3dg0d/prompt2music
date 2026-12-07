"""Check the Encodec input dtype without importing PyTorch or a checkpoint."""

import sys
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from prompt2music.backends.base import CancelToken, GenerationRequest
from prompt2music.backends.musicgen import MusicGenBackend


def test_musicgen_conditioning_casts_only_audio(monkeypatch):
    monkeypatch.setitem(sys.modules, "numpy", SimpleNamespace())
    encoder_dtype = object()
    token_ids = object()
    mask = object()
    mixed_audio = object()

    class InputAudio:
        def to(self, *, dtype):
            assert dtype is encoder_dtype
            return mixed_audio

    class ProcessorOutput(dict):
        def to(self, device):
            assert device == "cuda:0"
            return self

    class ReachedGenerate(Exception):
        pass

    def generate(**kwargs):
        assert kwargs["input_values"] is mixed_audio
        assert kwargs["input_ids"] is token_ids
        assert kwargs["padding_mask"] is mask
        raise ReachedGenerate

    backend = object.__new__(MusicGenBackend)
    backend.torch = SimpleNamespace(inference_mode=nullcontext,
                                    cuda=SimpleNamespace(OutOfMemoryError=RuntimeError))
    backend.device, backend.sample_rate = "cuda:0", 32000
    backend.frame_rate, backend.channels = 50, 1
    backend.model = SimpleNamespace(audio_encoder=SimpleNamespace(dtype=encoder_dtype),
                                    decoder=SimpleNamespace(config=SimpleNamespace(num_codebooks=4)),
                                    generate=generate)
    backend.processor = lambda **_: ProcessorOutput(input_ids=token_ids, padding_mask=mask,
                                                     input_values=InputAudio())
    mono = SimpleNamespace(shape=(32,))
    source = SimpleNamespace(mean=lambda **_: mono)
    monkeypatch.setattr(backend, "_stopping", lambda *args: [])
    with pytest.raises(ReachedGenerate):
        backend._run(["x"], source, 1, GenerationRequest(prompt="x", model="musicgen-small"),
                     CancelToken(), lambda *_: None, 0, 1)
