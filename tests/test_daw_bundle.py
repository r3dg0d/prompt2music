"""The DAW delivery path exports real PCM and preserves existing artifacts."""

import hashlib
import json
import wave
import zipfile
from pathlib import Path

import pytest

from prompt2music import audio, bundle
from prompt2music.cli import run
from prompt2music.errors import InvalidRequestError, MusicError
from prompt2music.library import Library
from tests.conftest import needs_ffmpeg

pytestmark = needs_ffmpeg


@pytest.fixture
def tracks(music_env, tmp_path):
    lib = Library()
    output = []
    for i, channels in ((1, 1), (2, 2)):
        source = tmp_path / f"original-{i}.wav"
        with wave.open(str(source), "wb") as wav:
            wav.setparams((channels, 2, 16_000, 0, "NONE", "not compressed"))
            wav.writeframes(b"\x78\x19" * channels * 8000)
        tagged = tmp_path / f"private-prompt-{i}.wav"
        audio.convert(source, tagged, metadata={"comment": "PRIVATE_TAG_LANTERN"})
        track = lib.add(
            path=tagged, prompt="PRIVATE_PROMPT_LANTERN", model="test-tone",
            model_revision=None, task="text-to-music", params={"output": str(tagged)},
            duration=0.5, sample_rate=16000, channels=channels, seed=23)
        output.append(track)
    return lib, output


def test_daw_bundle_cli_roundtrip_and_privacy(tracks, tmp_path, capsys):
    _, items = tracks
    a, b = [row["track_id"] for row in items]
    originals = {p: p.read_bytes() for row in items
                 for p in (Path(row["path"]), Path(row["sidecar"]))}
    target = tmp_path / "Cue Set.zip"
    assert run(["--json", "library", "bundle", b, a[:6], "-o", str(target)]) == 0
    result = json.loads(capsys.readouterr().out)
    assert str(target) == result.pop("bundle")
    with zipfile.ZipFile(target) as zf:
        assert zf.testzip() is None
        assert zf.namelist() == ["track-01.wav", "track-02.wav", "manifest.json"]
        manifest = zf.read("manifest.json")
        assert json.loads(manifest) == result
        assert [v["channels"] for v in result["tracks"]] == [2, 1]
        for entry in result["tracks"]:
            payload = zf.read(entry["file"])
            assert b"PRIVATE" not in payload
            assert hashlib.sha256(payload).hexdigest() == entry["sha256"]
            dest = tmp_path / entry["file"]
            dest.write_bytes(payload)
            meta = audio.info(dest)
            assert meta.codec == "pcm_s24le" and meta.duration == 0.5
            assert meta.sample_rate == 16000 and meta.channels == entry["channels"]
            assert not meta.tags
        for identifier in ("PRIVATE", str(tmp_path), a, b):
            assert identifier.encode() not in manifest
    assert all(p.read_bytes() == old for p, old in originals.items())


def test_bundle_replace_checks_and_literal_track_ids(tracks, tmp_path):
    lib, [entry, _] = tracks
    target = tmp_path / "set.zip"
    target.write_bytes(b"previous package")
    with pytest.raises(InvalidRequestError, match="exists"):
        bundle.export_bundle(lib, [entry["track_id"]], target)
    with pytest.raises(MusicError, match="track not found"):
        bundle.export_bundle(lib, ["%"], target, overwrite=True)
    with pytest.raises(InvalidRequestError, match="more than once"):
        bundle.export_bundle(lib, [entry["track_id"], entry["track_id"][:6]],
                             target, overwrite=True)
    assert target.read_bytes() == b"previous package"
    bundle.export_bundle(lib, [entry["track_id"]], target, overwrite=True)
    assert zipfile.is_zipfile(target)


@pytest.mark.parametrize("previous", [None, b"previous bundle"])
def test_failed_bundle_is_clean_and_keeps_destination(tracks, tmp_path, monkeypatch, previous):
    lib, items = tracks
    target = tmp_path / "export.zip"
    if previous is not None:
        target.write_bytes(previous)
    real = audio.daw_wav

    def convert(source, output):
        if output.name == "track-02.wav":
            output.write_bytes(b"partial conversion")
            raise MusicError("conversion failed")
        return real(source, output)

    monkeypatch.setattr(audio, "daw_wav", convert)
    with pytest.raises(MusicError, match="conversion failed"):
        bundle.export_bundle(lib, [row["track_id"] for row in items], target,
                             overwrite=previous is not None)
    if previous is not None:
        assert target.read_bytes() == previous
    else:
        assert not target.exists()
    assert not list(tmp_path.glob(".prompt2music-bundle-*"))


def test_bundle_does_not_clobber_concurrent_destination(tracks, tmp_path, monkeypatch):
    lib, [entry, _] = tracks
    target = tmp_path / "race.zip"
    real = bundle.os.link

    def link(src, dest):
        dest.write_bytes(b"other exporter won")
        real(src, dest)

    monkeypatch.setattr(bundle.os, "link", link)
    with pytest.raises(InvalidRequestError, match="already exists"):
        bundle.export_bundle(lib, [entry["track_id"]], target)
    assert target.read_bytes() == b"other exporter won"
    assert not list(tmp_path.glob(".prompt2music-bundle-*"))
