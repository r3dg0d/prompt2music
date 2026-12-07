"""A real decoded stereo fixture, not model output or mocked screenshots."""

import json
import math
import wave
from struct import pack

import pytest

from prompt2music.cli import run
from prompt2music.errors import InvalidRequestError
from prompt2music.seams import inspect
from tests.conftest import needs_ffmpeg

pytestmark = needs_ffmpeg


def fixture_wav(path, quiet_window=None, *, always_quiet=False):
    rate = 8000
    samples = bytearray()
    for i in range(4 * rate):
        t = i / rate
        quiet = always_quiet or (quiet_window and quiet_window[0] <= t < quiet_window[1])
        x = round((8 if quiet else 7000) * math.sin(2 * math.pi * 440 * t))
        samples.extend(pack("<hh", x, -x))  # channels cancel if incorrectly downmixed
    with wave.open(str(path), "wb") as handle:
        handle.setparams((2, 2, rate, 0, "NONE", "not compressed"))
        handle.writeframes(samples)
    return path


def test_stereo_quiet_gap_is_reported_without_altering_asset(tmp_path, music_env, capsys):
    path = fixture_wav(tmp_path / "joined.wav", (1.5, 2.5))
    original = path.read_bytes()
    cmd = ["--json", "audio", "validate", str(path), "--seam", "2.0"]
    assert run(cmd) == 0
    normal = json.loads(capsys.readouterr().out)
    assert normal["ok"] is True  # still valid audio, not a seamless-join certificate
    assert normal["seam_checks"]["ok"] is False
    report = normal["seam_checks"]["seams"][0]
    assert report["status"] == "quiet_gap"
    assert report["quiet_intervals"][0]["duration_seconds"] >= 0.8
    assert run([*cmd, "--strict-seams"]) == 1
    strict = json.loads(capsys.readouterr().out)
    assert strict["seam_checks"] == normal["seam_checks"]
    assert path.read_bytes() == original


def test_brief_pause_and_gap_away_from_seam_are_not_flagged(tmp_path):
    for interval in ((1.85, 2.15), (0.2, 1.2)):
        path = fixture_wav(tmp_path / "clean.wav", interval)
        result = inspect(path, [2.0])
        assert result["ok"] is True
        assert result["seams"][0]["status"] == "no_quiet_gap"


def test_quiet_track_is_inconclusive_not_an_assertion_of_a_bad_join(tmp_path):
    path = fixture_wav(tmp_path / "quiet.wav", always_quiet=True)
    result = inspect(path, [2.0])
    assert result["ok"] is False
    assert result["seams"][0]["status"] == "insufficient_active_audio"


@pytest.mark.parametrize("at", [0, -1, 4, math.nan, math.inf])
def test_invalid_seam_positions_are_rejected(tmp_path, at):
    path = fixture_wav(tmp_path / "file.wav")
    with pytest.raises(InvalidRequestError, match="strictly inside"):
        inspect(path, [at])
