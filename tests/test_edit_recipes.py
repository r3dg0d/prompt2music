"""Exercise the project recipe against real local PCM and FFmpeg."""

import json
import math
import subprocess
import wave
from pathlib import Path
from struct import pack

import pytest

from prompt2music import audio, recipes
from prompt2music.cli import run
from prompt2music.errors import InvalidRequestError
from prompt2music.library import Library
from tests.conftest import needs_ffmpeg

pytestmark = needs_ffmpeg


@pytest.fixture
def track(music_env, tmp_path):
    raw = tmp_path / "raw-unregistered.wav"
    with wave.open(str(raw), "wb") as f:
        f.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        f.writeframes(b"".join(pack("<h", round(3200 * math.sin(2 * math.pi * 257 * i / 16000)))
                               for i in range(16000)))
    src = tmp_path / "private-existing-track.wav"
    audio.convert(raw, src, metadata={"comment": "PRIVATE_EMBEDDED_TAG"})
    lib = Library()
    row = lib.add(path=src, prompt="PRIVATE_PROMPT", model="test-tone", model_revision=None,
                  task="text-to-music", params={"output": str(src)}, duration=1.0,
                  sample_rate=16000, channels=1, seed=321)
    return lib, row


def pcm(path, fmt="s24le"):
    return subprocess.check_output(
        [audio.ffmpeg_bin(), "-v", "error", "-nostdin", "-i", str(path),
         "-f", fmt, "-c:a", f"pcm_{fmt}", "pipe:1"],
    )


def test_exact_sample_crop_preserves_source_pcm(track, tmp_path):
    lib, row = track
    source = Path(row["path"])
    clip = tmp_path / "crop.wav"
    recipe = recipes.create_recipe(lib, row["track_id"][:6], start=0.1, end=0.6)
    info = recipes.render(lib, recipe, clip)
    assert info["duration_frames"] == 8000
    assert pcm(clip) == pcm(source)[1600 * 3:9600 * 3]


def test_cli_fades_peak_and_recipe_replay(track, tmp_path, capsys):
    _, row = track
    src, sidecar = Path(row["path"]), Path(row["sidecar"])
    source_bytes, sidecar_bytes = src.read_bytes(), sidecar.read_bytes()
    output = tmp_path / "edit.wav"
    assert run(["--json", "library", "render", row["track_id"], "--start", ".25",
                "--end", ".75", "--fade-in", ".05", "--fade-out", ".1", "--peak", "-6",
                "-o", str(output)]) == 0
    receipt = capsys.readouterr().out
    result = json.loads(receipt)
    assert result["codec"] == "pcm_s24le" and result["duration_frames"] == 8000
    assert result["peak_dbfs"] == pytest.approx(-6.0, abs=0.2)
    data = pcm(output)
    assert data[:3] == b"\0" * 3
    assert abs(int.from_bytes(data[-3:], "little", signed=True)) < 5000
    assert not audio.info(output).tags
    assert "PRIVATE" not in receipt and str(src) not in receipt
    path = tmp_path / "edit.json"
    path.write_text(receipt)
    again = tmp_path / "replay.wav"
    assert run(["--json", "library", "render", "--recipe", str(path), "-o", str(again)]) == 0
    assert output.read_bytes() == again.read_bytes()
    assert src.read_bytes() == source_bytes and sidecar.read_bytes() == sidecar_bytes


def test_source_hash_and_destination_checks_do_not_publish(track, tmp_path):
    lib, row = track
    src = Path(row["path"])
    recipe = recipes.create_recipe(lib, row["track_id"])
    destination = tmp_path / "occupied.wav"
    destination.write_bytes(b"existing artifact")
    with pytest.raises(InvalidRequestError, match="already exists"):
        recipes.render(lib, recipe, destination)
    assert destination.read_bytes() == b"existing artifact"
    src.write_bytes(src.read_bytes() + b"changed")
    new = tmp_path / "must-not-appear.wav"
    with pytest.raises(InvalidRequestError, match="source track changed"):
        recipes.render(lib, recipe, new)
    assert not new.exists()
    assert not list(tmp_path.glob(".prompt2music-render-*"))


def test_publish_race_preserves_competing_output(track, tmp_path, monkeypatch):
    lib, row = track
    recipe = recipes.create_recipe(lib, row["track_id"])
    dest = tmp_path / "race.wav"
    link = recipes.os.link

    def concurrent_publish(src, target):
        target.write_bytes(b"first writer won")
        link(src, target)

    monkeypatch.setattr(recipes.os, "link", concurrent_publish)
    with pytest.raises(InvalidRequestError, match="already exists"):
        recipes.render(lib, recipe, dest)
    assert dest.read_bytes() == b"first writer won"
    assert not list(tmp_path.glob(".prompt2music-render-*"))


@pytest.mark.parametrize("options", [{"start": math.nan}, {"end": 1.5},
                                    {"fade_in": 0.8, "fade_out": 0.5}, {"peak_dbfs": 1}])
def test_invalid_recipe_is_rejected(track, options):
    lib, row = track
    with pytest.raises(InvalidRequestError):
        recipes.create_recipe(lib, row["track_id"], **options)
