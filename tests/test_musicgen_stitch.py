"""Deterministic windowing contracts using synthetic PCM, never model weights."""

import pytest

from prompt2music.backends.base import CancelToken, GenerationRequest
from prompt2music.backends.musicgen import MusicGenBackend
from prompt2music.errors import GenerationError


@pytest.fixture
def pcm():
    return pytest.importorskip("numpy")


def setup(pcm, response, frames=30_000):
    backend = object.__new__(MusicGenBackend)
    backend.sample_rate = 1000
    calls = []

    def run(texts, context, seconds, *other):
        calls.append((texts, context.shape[-1], round(seconds * backend.sample_rate)))
        return response(round(seconds * backend.sample_rate), len(calls))[None, None, :]

    backend._run = run
    head = pcm.ones((1, 1, frames), dtype=pcm.float32)
    request = GenerationRequest(prompt="test", model="musicgen-small")
    return backend, calls, head, request


def extend(backend, head, request, seconds, seam_frames=None):
    return backend._extend(["test"], head, seconds, request,
                           CancelToken(), lambda *_: None, 0, 1, seam_frames)


def test_windowed_stitch_retains_exact_frames_across_multiple_joins(pcm):
    backend, calls, head, request = setup(pcm, lambda n, _: pcm.ones(n, dtype=pcm.float32))
    seam_frames = []
    out = extend(backend, head, request, 40.007, seam_frames)
    assert seam_frames == [30_000, 50_000, 70_000]
    assert out.shape == (1, 1, 70_007)
    assert [n for _, _, n in calls] == [20_050, 20_050, 57]
    assert all(context == 10_000 for _, context, _ in calls)
    pcm.testing.assert_allclose(out, 1)


def test_stitch_does_not_conceal_a_quiet_generated_boundary(pcm):
    def response(n, _):
        tail = pcm.ones(n, dtype=pcm.float32)
        tail[:250] = 0.001  # quiet for 50 ms overlap plus 200 ms of retained sound
        return tail

    backend, _, head, request = setup(pcm, response)
    head[..., -250:] = 0.001
    out = extend(backend, head, request, 2.0)
    assert out.shape[-1] == 32_000
    assert float(pcm.max(pcm.abs(out[..., 29_900:30_150]))) < 0.002
    assert float(out[..., 30_300].item()) > 0.9


def test_stitch_only_requests_overlap_that_can_be_used(pcm):
    backend, calls, head, request = setup(pcm, lambda n, _: pcm.ones(n), frames=10)
    assert extend(backend, head, request, 0.1).shape[-1] == 110
    assert calls == [(["test"], 10, 110)]  # 100 new frames and 10 available for overlap


def test_stitch_rejects_short_decoder_window_instead_of_silent_duration_drift(pcm):
    backend, _, head, request = setup(pcm, lambda n, _: pcm.ones(n - 10))
    with pytest.raises(GenerationError, match="2040.*2050"):
        extend(backend, head, request, 2.0)
