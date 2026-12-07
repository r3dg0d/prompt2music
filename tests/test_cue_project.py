"""Offline project round-trip with real synthetic PCM and the CLI."""

import hashlib
import io
import json
import math
import os
import subprocess
import sys
import wave
import zipfile
from dataclasses import replace
from fractions import Fraction

import pytest

from prompt2music import project, recipes
from prompt2music.cli import run
from prompt2music.errors import InvalidRequestError, MusicError
from prompt2music.library import Library
from tests.conftest import needs_ffmpeg

pytestmark = needs_ffmpeg


@pytest.fixture
def inputs(music_env, tmp_path, capsys):
    library = Library()
    sources = []
    receipts = []
    for i, seconds in enumerate((0.25, 0.5), start=1):
        wav = tmp_path / f"private-source-{i}.wav"
        with wave.open(str(wav), "wb") as f:
            f.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            f.writeframes(bytes([i, 32]) * 16000)
        track = library.add(path=wav, prompt="PRIVATE_SOURCE_PROMPT", model="test-tone",
                            model_revision=None, task="text-to-music", params={"output": str(wav)},
                            duration=1, sample_rate=16000, channels=1, seed=12)
        receipt = tmp_path / f"receipt-{i}.json"
        assert run(["--json", "library", "render", track["track_id"], "--end", str(seconds),
                    "-o", str(tmp_path / f"single-{i}.wav")]) == 0
        receipt.write_text(capsys.readouterr().out)
        receipts.append(receipt)
        sources.append((wav, track))
    return library, sources, receipts


def test_project_cli_roundtrip_order_privacy_and_repeatability(inputs, tmp_path, capsys):
    _, sources, receipts = inputs
    plan = tmp_path / "bounded project.json"
    assert run(["--json", "project", "plan", str(receipts[1]), str(receipts[0]),
                "-o", str(plan)]) == 0
    saved = json.loads(capsys.readouterr().out)
    assert saved["cue_count"] == 2 and saved["duration_seconds"] == 0.75
    assert run(["--json", "project", "check", str(plan)]) == 0
    assert json.loads(capsys.readouterr().out)["project_sha256"] == saved["project_sha256"]
    output, repeat = tmp_path / "first.zip", tmp_path / "second.zip"
    for path in (output, repeat):
        assert run(["--json", "project", "render", str(plan), "-o", str(path)]) == 0
        result = json.loads(capsys.readouterr().out)
        assert [cue["duration_frames"] for cue in result["cues"]] == [8000, 4000]
    assert output.read_bytes() == repeat.read_bytes()
    with zipfile.ZipFile(output) as zf:
        assert zf.testzip() is None
        assert zf.namelist() == ["cue-01.wav", "cue-02.wav", "manifest.json"]
        manifest = zf.read("manifest.json")
        for cue, raw in zip(json.loads(manifest)["cues"], (2, 1), strict=True):
            payload = zf.read(cue["file"])
            assert hashlib.sha256(payload).hexdigest() == cue["sha256"]
            assert payload == (tmp_path / f"single-{raw}.wav").read_bytes()
        for path, track in sources:
            assert str(path).encode() not in manifest
            assert track["track_id"].encode() not in manifest
        assert b"PRIVATE" not in manifest


def test_project_rejects_changed_later_source_before_render(inputs, tmp_path, monkeypatch):
    library, sources, receipts = inputs
    ready = project.Project.collect(receipts)
    path = sources[-1][0]
    path.write_bytes(path.read_bytes() + b"source changed")
    monkeypatch.setattr(recipes, "render", lambda *_: pytest.fail("preflight did not run"))
    target = tmp_path / "must-not-publish.zip"
    with pytest.raises(InvalidRequestError, match="cue 02.*source track changed"):
        ready.render(library, target)
    assert not target.exists()
    assert not list(tmp_path.glob(".prompt2music-project-*"))


def test_project_does_not_publish_partial_or_overwrite(inputs, tmp_path, monkeypatch):
    library, _, receipts = inputs
    ready = project.Project.collect(receipts)
    original_render = recipes.render

    def fail_last(lib, recipe, out):
        if out.name == "cue-02.wav":
            raise MusicError("synthetic failure")
        return original_render(lib, recipe, out)

    monkeypatch.setattr(recipes, "render", fail_last)
    target = tmp_path / "must-not-publish.zip"
    with pytest.raises(MusicError, match="synthetic failure"):
        ready.render(library, target)
    assert not target.exists()
    target.write_bytes(b"existing")
    with pytest.raises(InvalidRequestError, match="already exists"):
        ready.render(library, target)
    assert target.read_bytes() == b"existing"
    assert not list(tmp_path.glob(".prompt2music-project-*"))


def test_project_writes_no_manifest_for_unchecked_or_invalid_cues(inputs, tmp_path):
    library, _, receipts = inputs
    ready = project.Project.collect(receipts)
    first = tmp_path / "project.json"
    ready.save(library, first)
    original = first.read_bytes()
    with pytest.raises(InvalidRequestError, match="already exists"):
        ready.save(library, first)
    assert first.read_bytes() == original
    invalid = tmp_path / "bad.json"
    invalid.write_text('{"schema":"prompt2music.cue-project/1","cues":[]}')
    with pytest.raises(InvalidRequestError, match="between 1 and 16"):
        project.Project.read(invalid)


def test_project_rechecks_earlier_sources_before_publish(inputs, tmp_path, monkeypatch):
    library, sources, receipts = inputs
    ready = project.Project.collect(receipts)
    first = sources[0][0]
    original_render = recipes.render

    def change_first_source_after_last_cue(lib, recipe, out):
        result = original_render(lib, recipe, out)
        if out.name == "cue-02.wav":
            first.write_bytes(first.read_bytes() + b"source changed during render")
        return result

    monkeypatch.setattr(recipes, "render", change_first_source_after_last_cue)
    target = tmp_path / "must-not-publish.zip"
    with pytest.raises(InvalidRequestError, match="cue 01.*source track changed"):
        ready.render(library, target)
    assert not target.exists()
    assert not list(tmp_path.glob(".prompt2music-project-*"))


def test_inspect_is_offline_and_source_ids_are_opt_in(inputs, tmp_path, monkeypatch, capsys):
    library, sources, receipts = inputs
    manifest = tmp_path / "cues.json"
    project.Project.collect(receipts).save(library, manifest)
    original = manifest.read_bytes()
    monkeypatch.setattr(Library, "__init__", lambda self: pytest.fail("inspect opened the library"))
    assert run(["--json", "project", "inspect", str(manifest)]) == 0
    default = capsys.readouterr().out
    result = json.loads(default)
    assert result["sources_checked"] is False
    assert [c["duration_frames"] for c in result["cues"]] == [4000, 8000]
    for path, track in sources:
        assert track["track_id"] not in default and str(path) not in default
    assert run(["--json", "project", "inspect", str(manifest), "--show-source-ids"]) == 0
    opt_in = capsys.readouterr().out
    assert [c["source_track_id"] for c in json.loads(opt_in)["cues"]] == [
        track["track_id"] for _, track in sources
    ]
    assert "PRIVATE_SOURCE" not in opt_in and str(sources[0][0]) not in opt_in
    assert manifest.read_bytes() == original


def test_revise_reorders_reuses_and_appends_without_changing_input(inputs, tmp_path, capsys):
    library, _, receipts = inputs
    old, new = tmp_path / "before.json", tmp_path / "after.json"
    project.Project.collect(receipts).save(library, old)
    original = old.read_bytes()
    command = ["--json", "project", "revise", str(old), "--take", "2", "--take", "1",
               "--take", "2", "--append", str(receipts[0]), "-o", str(new)]
    assert run(command) == 0
    assert json.loads(capsys.readouterr().out)["cue_count"] == 4
    revised = project.Project.read(new)
    assert [c.end_frame for c in revised.cues] == [8000, 4000, 8000, 4000]
    assert old.read_bytes() == original
    rendered = revised.render(library, tmp_path / "revised.zip")
    assert [c["duration_frames"] for c in rendered["cues"]] == [8000, 4000, 8000, 4000]
    assert rendered["cues"][0]["sha256"] == rendered["cues"][2]["sha256"]
    assert run(command) != 0
    assert "already exists" in capsys.readouterr().err
    assert project.Project.read(new) == revised


def test_revise_can_drop_unavailable_source_but_cannot_retain_it(inputs, tmp_path, capsys):
    library, sources, receipts = inputs
    original = tmp_path / "before.json"
    project.Project.collect(receipts).save(library, original)
    original_bytes = original.read_bytes()
    sources[1][0].unlink()
    assert run(["--json", "project", "check", str(original)]) != 0
    capsys.readouterr()
    recover = tmp_path / "recovered.json"
    command = ["--json", "project", "revise", str(original), "--take", "1", "-o", str(recover)]
    assert run(command) == 0
    capsys.readouterr()
    assert len(project.Project.read(recover).cues) == 1
    failed = tmp_path / "must-not-exist.json"
    command = ["--json", "project", "revise", str(original), "--take", "2", "-o", str(failed)]
    assert run(command) != 0
    assert "source track file is missing" in capsys.readouterr().err
    assert not failed.exists()
    assert original.read_bytes() == original_bytes


@pytest.mark.parametrize("positions", [[], [0], [-1], [3]])
def test_revise_rejects_invalid_positions(inputs, positions):
    _, _, receipts = inputs
    ready = project.Project.collect(receipts)
    with pytest.raises(InvalidRequestError, match="between 1 and 2"):
        ready.revise(positions, [])


def test_timeline_offsets_are_source_private(inputs, tmp_path, monkeypatch, capsys):
    library, sources, receipts = inputs
    manifest = tmp_path / "cues.json"
    project.Project.collect(receipts).save(library, manifest)
    original = manifest.read_bytes()
    monkeypatch.setattr(Library, "__init__", lambda self: pytest.fail("opened the library"))
    output = tmp_path / "cue-sheet.json"
    cmd = ["--json", "project", "timeline", str(manifest), "--lead-in", ".125",
           "--gap", ".0625", "--sample-rate", "48000", "-o", str(output)]
    assert run(cmd) == 0
    captured = capsys.readouterr().out
    result = json.loads(captured)
    assert json.loads(output.read_text()) == result
    assert result["schema"] == "prompt2music.cue-timeline/1"
    assert result["sources_checked"] is False and result["audio_rendered"] is False
    assert result["lead_in_frames"] == 6000 and result["duration_frames"] == 45000
    assert result["cues_needing_resampling"] == 2
    assert [(r["timeline_start_frame"], r["timeline_end_frame"], r["gap_after_frames"])
            for r in result["cues"]] == [(6000, 18000, 3000), (21000, 45000, 0)]
    assert "source_track_id" not in captured
    for path, track in sources:
        assert str(path) not in captured and track["track_id"] not in captured
    sheet = output.read_bytes()
    assert run(cmd) != 0
    assert "already exists" in capsys.readouterr().err
    assert output.read_bytes() == sheet and manifest.read_bytes() == original


def test_timeline_cumulative_rounding_does_not_drift(inputs):
    _, _, receipts = inputs
    original = project.Project.collect(receipts).cues[0]
    twelve = tuple(
        replace(original, sample_rate=44100 if i % 2 else 48000, start_frame=0, end_frame=1)
        for i in range(12)
    )
    plan = project.Project(twelve)
    result = plan.timeline(sample_rate=48000)
    exact = Fraction(0)
    for cue, recipe in zip(result["cues"], twelve, strict=True):
        assert cue["timeline_start_frame"] == round(exact * 48000)
        exact += Fraction(1, recipe.sample_rate)
        assert cue["timeline_end_frame"] == round(exact * 48000)
    assert result["duration_frames"] == 13  # per-cue rounding would give only 12
    assert result["cues_needing_resampling"] == 6


def test_timeline_refuses_to_drop_subframe_cue(inputs):
    _, _, receipts = inputs
    raw = project.Project.collect(receipts).cues[0]
    plan = project.Project((replace(raw, sample_rate=96000, start_frame=0, end_frame=1),))
    with pytest.raises(InvalidRequestError, match="rounds to no timeline samples"):
        plan.timeline(sample_rate=48000)


@pytest.mark.parametrize("options", [
    {"sample_rate": 0}, {"lead": "-.25"}, {"gap": "nan"}, {"gap": ".0000001"}, {"lead": "601"},
])
def test_timeline_rejects_invalid_clock_or_offsets(inputs, options):
    _, _, receipts = inputs
    with pytest.raises(InvalidRequestError):
        project.Project.collect(receipts).timeline(**options)


def test_timeline_caps_total_duration_including_gaps(inputs):
    _, _, receipts = inputs
    cue = project.Project.collect(receipts).cues[0]
    plan = project.Project((cue,) * 6)
    with pytest.raises(InvalidRequestError, match="including gaps"):
        plan.timeline(lead="600", gap="600")


def test_mix_real_cli_order_gap_and_exact_pcm(inputs, tmp_path, capsys):
    _, sources, receipts = inputs
    plan = tmp_path / "project.json"
    assert run(["--json", "project", "plan", *map(str, reversed(receipts)),
                "-o", str(plan)]) == 0
    capsys.readouterr()
    output, replay = tmp_path / "mix.wav", tmp_path / "replay.wav"
    arg = ["--json", "project", "mix", str(plan), "--sample-rate", "24000",
           "--lead-in", ".125", "--gap", ".0625", "-o"]
    source_bytes = [p.read_bytes() for p, _ in sources]
    for dest in (output, replay):
        assert run([*arg, str(dest)]) == 0
        raw = capsys.readouterr().out
        result = json.loads(raw)
        assert result["duration_frames"] == 22500 and result["cues_resampled"] == 2
        assert result["sha256"] == hashlib.sha256(dest.read_bytes()).hexdigest()
        assert all(t["track_id"] not in raw for _, t in sources)
    assert output.read_bytes() == replay.read_bytes()
    with wave.open(str(output), "rb") as wav:
        assert (wav.getframerate(), wav.getnchannels(), wav.getsampwidth(),
                wav.getnframes()) == (24000, 2, 3, 22500)
        assert wav.readframes(3000) == bytes(3000 * 6)
        first = wav.readframes(12000)
        assert wav.readframes(1500) == bytes(1500 * 6)
        second = wav.readframes(6000)
        assert first[6000:6003] == first[6003:6006]
        assert second[6000:6003] == second[6003:6006]
        a = int.from_bytes(first[6000:6003], "little", signed=True)
        b = int.from_bytes(second[6000:6003], "little", signed=True)
        assert a > b > 0
        assert abs(a - 0x200200) <= 32 and abs(b - 0x200100) <= 32
        assert wav.readframes(1) == b""
    assert run([*arg, str(output)]) != 0
    assert output.read_bytes() == replay.read_bytes()
    assert [p.read_bytes() for p, _ in sources] == source_bytes


def test_mix_rolls_back_after_source_changes(inputs, tmp_path, monkeypatch):
    lib, sources, receipts = inputs
    ready = project.Project.collect(receipts)
    original = recipes.render

    def change_source(lib, recipe, path):
        report = original(lib, recipe, path)
        if recipe == ready.cues[-1]:
            first = sources[0][0]
            first.write_bytes(first.read_bytes() + b"changed")
        return report

    monkeypatch.setattr(recipes, "render", change_source)
    out = tmp_path / "no.wav"
    with pytest.raises(InvalidRequestError, match="cue 01.*source track changed"):
        ready.mix(lib, out, sample_rate=16000)
    assert not out.exists()
    assert not list(tmp_path.glob(".prompt2music-project-*"))


def test_mix_rejects_riff_size_before_check(inputs, tmp_path, monkeypatch):
    lib, _, receipts = inputs
    ready = project.Project.collect(receipts)
    monkeypatch.setattr(project, "MAX_MIX_BYTES", 100)
    monkeypatch.setattr(project.Project, "check", lambda *_: pytest.fail("unexpected source check"))
    with pytest.raises(InvalidRequestError, match="2 GiB"):
        ready.mix(lib, tmp_path / "no.wav")
    assert not (tmp_path / "no.wav").exists()


def test_mix_same_rate_rounded_gap_alignment(inputs, tmp_path):
    lib, _, receipts = inputs
    ready = project.Project.collect(receipts)
    base = ready.cues[0]
    odd = replace(base, end_frame=base.end_frame - 1)
    plan = project.Project((odd, odd))
    out = tmp_path / "rounded-gap.wav"
    # .03125 at 16 kHz is exact; one 0.000156 second gap puts cue 2
    # near a rounded boundary while preserving the same-rate sample data.
    meta = plan.mix(lib, out, sample_rate=16000, lead=".03125", gap=".000156")
    assert meta["duration_frames"] == plan.timeline(
        sample_rate=16000, lead=".03125", gap=".000156",
    )["duration_frames"]
    with wave.open(str(out), "rb") as pcm:
        assert pcm.getnframes() == meta["duration_frames"]


def test_mix_qc_reads_offline_pcm_and_strict_reports_flags(inputs, tmp_path, capsys):
    lib, sources, receipts = inputs
    ready = project.Project.collect(receipts)
    plan, good, damaged = (tmp_path / n for n in ("plan.json", "good.wav", "changed.wav"))
    ready.save(lib, plan)
    ready.mix(lib, good, sample_rate=16000, lead=".125", gap=".0625")
    for source, _ in sources:
        source.unlink()
    prefix = ["--json", "project", "mix-qc", str(plan)]
    args = ["--sample-rate", "16000", "--lead-in", ".125", "--gap", ".0625"]
    assert run([*prefix, str(good), *args, "--strict"]) == 0
    good_report = json.loads(capsys.readouterr().out)
    assert good_report["passed"] and not good_report["sources_checked"]
    assert good_report["lead_in_is_silent"] and good_report["duration_frames"] == 15000
    assert [c["sample_peak_dbfs"] for c in good_report["cues"]] == pytest.approx(
        [-12.0401, -12.0391], abs=.001,
    )
    with wave.open(str(good), "rb") as original:
        params = original.getparams()
        samples = bytearray(original.readframes(params.nframes))
    samples[0] = 1
    samples[6000*6] = 1
    samples[2000*6:2001*6] = bytes.fromhex("ffff7f000080")
    samples[7000*6:] = bytes(8000*6)
    with wave.open(str(damaged), "wb") as wav:
        wav.setparams(params)
        wav.writeframes(samples)
    original = damaged.read_bytes()
    assert run([*prefix, str(damaged), *args, "--strict"]) == 1
    result = json.loads(capsys.readouterr().out)
    assert not result["passed"] and not result["lead_in_is_silent"]
    assert not result["cues"][0]["gap_after_is_silent"]
    assert result["cues"][0]["full_scale_samples"] == 2
    assert result["cues"][0]["sample_peak_dbfs"] == 0
    assert result["cues"][1]["digitally_silent"] and result["cues"][1]["sample_peak_dbfs"] is None
    assert run([*prefix, str(damaged), *args]) == 0
    assert not json.loads(capsys.readouterr().out)["passed"]
    assert damaged.read_bytes() == original
    assert run([*prefix, str(good), *args, "--gap", ".1"]) != 0
    assert "frame count disagrees" in capsys.readouterr().err
    damaged.write_bytes(original[:-6])
    assert run([*prefix, str(damaged), *args]) != 0
    assert "ended before" in capsys.readouterr().err


@pytest.mark.parametrize(("seconds", "silence"), [(4, False), (1, False), (4, True)])
def test_mix_qc_opt_in_loudness_is_pathless_and_preserves_audio(tmp_path, capsys, seconds, silence):
    rate = 48_000
    planned = project.Project((
        recipes.EditRecipe("0" * 10, "0" * 64, rate, 0, seconds * rate, 0, 0, None),
    ))
    manifest, audio_path = tmp_path / "planned.json", tmp_path / "synthetic.wav"
    manifest.write_bytes(planned.serialize())
    # Repeat one 1 kHz period at a sample peak of -20 dBFS, in both channels.
    cycle = b"".join(
        round((0 if silence else .1) * (2**23 - 1) * math.sin(2 * math.pi * x / 48))
        .to_bytes(3, "little", signed=True) * 2 for x in range(48)
    )
    with wave.open(str(audio_path), "wb") as output:
        output.setparams((2, 3, rate, seconds * rate, "NONE", "not compressed"))
        output.writeframes(cycle * (rate * seconds // 48))
    before = audio_path.read_bytes()
    args = ["--json", "project", "mix-qc", str(manifest), str(audio_path)]
    assert run(args) == 0
    base = json.loads(capsys.readouterr().out)
    assert "loudness" not in base
    assert run([*args, "--loudness", "--strict"]) == int(silence)
    raw = capsys.readouterr().out
    assert "Infinity" not in raw and str(tmp_path) not in raw
    result = json.loads(raw)
    loudness = result.pop("loudness")
    assert result == base
    if silence:
        assert all(value is None for value in loudness.values())
    else:
        assert loudness["integrated_lufs"] == pytest.approx(-20.0, abs=1.25)
        assert loudness["true_peak_dbtp"] == pytest.approx(-20.0, abs=.12)
        assert loudness["loudness_range_lu"] == (0.0 if seconds == 4 else None)
    assert audio_path.read_bytes() == before
    assert set(tmp_path.iterdir()) == {manifest, audio_path}


def test_stems_cli_are_zero_aligned_private_and_replayable(inputs, tmp_path, capsys):
    lib, sources, receipts = inputs
    ready = project.Project.collect(reversed(receipts))
    manifest, mix = tmp_path / "cues.json", tmp_path / "mix.wav"
    ready.save(lib, manifest)
    ready.mix(lib, mix, sample_rate=24000, lead=".125", gap=".0625")
    opts = ["--json", "project", "stems", str(manifest), "--sample-rate", "24000",
            "--lead-in", ".125", "--gap", ".0625", "-o"]
    first, second = tmp_path / "stems.zip", tmp_path / "replay.zip"
    for out in (first, second):
        assert run([*opts, str(out)]) == 0
        report = json.loads(capsys.readouterr().out)
        assert report["import_start_frame"] == 0 and report["timeline_frames"] == 22500
    assert first.read_bytes() == second.read_bytes()
    with zipfile.ZipFile(first) as zf, wave.open(str(mix), "rb") as flat:
        assert zf.testzip() is None
        assert zf.namelist() == ["cue-01.wav", "cue-02.wav", "manifest.json"]
        receipt = zf.read("manifest.json")
        for source, track in sources:
            assert str(source).encode() not in receipt and track["track_id"].encode() not in receipt
        assert b"PRIVATE" not in receipt
        for item, (start, end) in zip(json.loads(receipt)["stems"],
                                      ((3000, 15000), (16500, 22500)), strict=True):
            payload = zf.read(item["file"])
            assert item["sha256"] == hashlib.sha256(payload).hexdigest()
            assert (item["cue_start_frame"], item["cue_end_frame"]) == (start, end)
            with wave.open(io.BytesIO(payload), "rb") as stem:
                assert stem.getparams()[:4] == (2, 3, 24000, end)
                assert stem.readframes(start) == bytes(start * 6)
                flat.setpos(start)
                assert stem.readframes(end - start) == flat.readframes(end - start)
                assert not stem.readframes(1)
    assert run([*opts, str(first)]) != 0
    assert first.read_bytes() == second.read_bytes()


def test_stems_source_verification_and_payload_budget(inputs, tmp_path, monkeypatch):
    lib, sources, receipts = inputs
    ready = project.Project.collect(receipts)
    dest = tmp_path / "never.zip"
    source = sources[-1][0]
    source.write_bytes(source.read_bytes() + b"changed")
    with pytest.raises(InvalidRequestError, match="cue 02.*source track changed"):
        ready.stems(lib, dest)
    assert not dest.exists()
    monkeypatch.setattr(project, "MAX_STEM_PAYLOAD", 100)
    monkeypatch.setattr(project.Project, "check", lambda *_: pytest.fail("unexpected source check"))
    with pytest.raises(InvalidRequestError, match="1 GiB"):
        ready.stems(lib, dest)
    assert not list(tmp_path.glob(".prompt2music-project-*"))


def test_trim_dispatches_immutable_edit_to_all_project_outputs(inputs, tmp_path, capsys):
    lib, sources, receipts = inputs
    old = project.Project.collect(receipts)
    manifest, edited = tmp_path / "main.json", tmp_path / "edited.json"
    old.save(lib, manifest)
    before = {p: p.read_bytes() for p in [manifest, *[s[0] for s in sources]]}
    args = ["--json", "project", "trim", str(manifest), "1", "--start-frame", "160",
            "--end-frame", "3360", "--fade-in-frames", "128", "--fade-out-frames", "256",
            "-o", str(edited)]
    assert run(args) == 0
    result = json.loads(capsys.readouterr().out)["edited_cue"]
    assert (result["start_frame"], result["end_frame"], result["duration_frames"]) == (160, 3360, 3200)
    assert (result["fade_in_frames"], result["fade_out_frames"]) == (128, 256)
    new = project.Project.read(edited)
    assert new.cues[1] == old.cues[1] and new.cues[0].source_sha256 == old.cues[0].source_sha256
    frames = {"sample_rate": 16000, "lead": ".125", "gap": ".0625"}
    plan = new.timeline(**frames)
    assert [(c["timeline_start_frame"], c["timeline_end_frame"]) for c in plan["cues"]] == [
        (2000, 5200), (6200, 14200),
    ]
    mix, stems, archive = [tmp_path / name for name in ("mix.wav", "stems.zip", "cues.zip")]
    new.mix(lib, mix, **frames)
    new.stems(lib, stems, **frames)
    new.render(lib, archive)
    assert new.mix_qc(mix, **frames)["passed"]
    with (wave.open(str(mix), "rb") as wav, zipfile.ZipFile(stems) as z,
          wave.open(io.BytesIO(z.read("cue-01.wav")), "rb") as stem):
        assert stem.readframes(2000) == wav.readframes(2000) == bytes(2000*6)
        signal = wav.readframes(3200)
        assert signal == stem.readframes(3200)
        assert signal[:6] == bytes(6)
        peak = int.from_bytes(signal[128*6:128*6+3], "little", signed=True)
        tail = int.from_bytes(signal[-6:-3], "little", signed=True)
        assert 0 < tail < peak // 100
    with zipfile.ZipFile(archive) as z, wave.open(io.BytesIO(z.read("cue-01.wav")), "rb") as clip:
        assert clip.getnframes() == 3200
        mono = clip.readframes(3200)
        assert all(mono[i:i+3] * 2 == signal[i*2:i*2+6] for i in range(0, len(mono), 3))
    saved = edited.read_bytes()
    assert run(args) != 0
    assert edited.read_bytes() == saved
    assert all(p.read_bytes() == data for p, data in before.items())


def test_trim_preserves_edits_and_rejects_illegal_bounds(inputs):
    _, _, receipts = inputs
    plan = project.Project.collect(receipts)
    prior = project.Project((replace(plan.cues[0], start_frame=100, fade_in_frames=60,
                                     fade_out_frames=40, peak_dbfs=-8), plan.cues[1]))
    recipe = prior.trim(1, start=7, end=300, fade_out=0).cues[0]
    assert (recipe.start_frame, recipe.end_frame, recipe.fade_in_frames,
            recipe.fade_out_frames, recipe.peak_dbfs) == (107, 400, 60, 0, -8)
    for change, message in [
        (dict(start=0), "would not change"), (dict(), "needs a boundary"),
        (dict(start=-1), "cue bounds"), (dict(end=4000), "cue bounds"),
        (dict(start=100, end=180), "fade lengths"), (dict(fade_in=-1), "fade lengths"),
    ]:
        with pytest.raises(InvalidRequestError, match=message):
            prior.trim(1, **change)
    with pytest.raises(InvalidRequestError, match="cue position"):
        prior.trim(0, start=1)


def test_project_manifest_fifo_rejected_without_writer(tmp_path):
    pipe = tmp_path / "not-a-project.json"
    os.mkfifo(pipe)
    result = subprocess.run([sys.executable, "-m", "prompt2music.cli", "--json",
                             "project", "timeline", str(pipe)],
                            capture_output=True, text=True, timeout=5)
    assert result.returncode != 0 and not result.stdout
    assert "project manifest must be a regular file" in json.loads(result.stderr)["error"]["message"]


def test_split_cli_preserves_faded_mix_and_enables_separate_edits(inputs, tmp_path, capsys):
    lib, sources, receipts = inputs
    ready = project.Project.collect(receipts).trim(1, start=160, end=3360, fade_in=128, fade_out=256)
    original, revised = (tmp_path / p for p in ("original.json", "split.json"))
    ready.save(lib, original)
    before = {p: p.read_bytes() for p in (original, *(s[0] for s in sources))}
    args = ["--json", "project", "split", str(original), "1", "--at-frame", "1200", "-o",
            str(revised)]
    assert run(args) == 0
    cuts = json.loads(capsys.readouterr().out)["split_cues"]
    assert [(c["start_frame"], c["end_frame"], c["fade_in_frames"], c["fade_out_frames"])
            for c in cuts] == [(160, 1360, 128, 0), (1360, 3360, 0, 256)]
    updated = project.Project.read(revised)
    assert updated.cues[2] == ready.cues[1]
    left, right = updated.cues[:2]
    assert left.source_sha256 == right.source_sha256 == ready.cues[0].source_sha256
    trimmed = updated.trim(2, end=1900)
    assert trimmed.cues[0] == left and trimmed.cues[2] == ready.cues[1]
    assert trimmed.cues[1].end_frame == right.end_frame - 100
    before_mix, after_mix = (tmp_path / p for p in ("before.wav", "after.wav"))
    ready.mix(lib, before_mix, sample_rate=16000)
    updated.mix(lib, after_mix, sample_rate=16000)
    assert before_mix.read_bytes() == after_mix.read_bytes()
    layout = updated.timeline(sample_rate=16000)
    assert [(c["timeline_start_frame"], c["timeline_end_frame"]) for c in layout["cues"]] == [
        (0, 1200), (1200, 3200), (3200, 11200),
    ]
    assert updated.mix_qc(after_mix, sample_rate=16000)["passed"]
    stems = tmp_path / "parts.zip"
    result = updated.stems(lib, stems, sample_rate=16000)
    assert [s["duration_frames"] for s in result["stems"]] == [1200, 3200, 11200]
    saved = revised.read_bytes()
    assert run(args) != 0
    assert revised.read_bytes() == saved
    assert all(p.read_bytes() == value for p, value in before.items())


def test_split_refuses_edges_cut_through_fades_normalization_or_extra_cue(inputs):
    _, _, receipts = inputs
    ready = project.Project.collect(receipts).trim(1, fade_in=400, fade_out=800)
    for cut, error in [(0, "strictly inside"), (4000, "strictly inside"),
                       (399, "existing fade"), (3201, "existing fade")]:
        with pytest.raises(InvalidRequestError, match=error):
            ready.split(1, at_frame=cut)
    assert ready.split(1, at_frame=400).cues[0].fade_in_frames == 400
    assert ready.split(1, at_frame=3200).cues[1].fade_out_frames == 800
    normalized = project.Project((replace(ready.cues[0], peak_dbfs=-6),))
    with pytest.raises(InvalidRequestError, match="peak-normalized"):
        normalized.split(1, at_frame=1000)
    with pytest.raises(InvalidRequestError, match="cue position"):
        ready.split(0, at_frame=1000)
    full = project.Project((ready.cues[0],) * project.MAX_CUES)
    with pytest.raises(InvalidRequestError, match="16-cue limit"):
        full.split(1, at_frame=1000)


def test_space_cli_exact_gap_survives_timeline_and_exports(inputs, tmp_path, capsys):
    lib, _, receipts = inputs
    ready = project.Project.collect(receipts)
    base, edited = tmp_path / "base.json", tmp_path / "spaced.json"
    ready.save(lib, base)
    assert run(["--json", "project", "space", str(base), "2", "--gap-frames", "3",
                "--gap-rate", "48000", "-o", str(edited)]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["schema"] == project.SPACED_SCHEMA
    assert result["gap_before"] == {"frames": 3, "sample_rate": 48000}
    spaced = project.Project.read(edited)
    opts = dict(sample_rate=16000, lead=".125", gap=".0625")
    timeline = spaced.timeline(**opts)
    assert [(c["timeline_start_frame"], c["timeline_end_frame"]) for c in timeline["cues"]] == [
        (2000, 6000), (6001, 14001),
    ]
    wav, archive = tmp_path / "out.wav", tmp_path / "stems.zip"
    assert spaced.mix(lib, wav, **opts)["duration_frames"] == 14001
    assert spaced.mix_qc(wav, **opts)["passed"]
    stems = spaced.stems(lib, archive, **opts)["stems"]
    assert [(s["cue_start_frame"], s["cue_end_frame"]) for s in stems] == [(2000, 6000), (6001, 14001)]
    with wave.open(str(wav), "rb") as sample:
        sample.setpos(5999)
        last = sample.readframes(1)
        assert sample.readframes(1) == bytes(6)
        assert last != bytes(6) and sample.readframes(1) != bytes(6)
    cleared = tmp_path / "cleared.json"
    assert run(["--json", "project", "space", str(edited), "2", "--clear",
                "-o", str(cleared)]) == 0
    assert base.read_bytes() == cleared.read_bytes()
    same = edited.read_bytes()
    assert run(["--json", "project", "space", str(base), "1", "--gap-frames", "0",
                "-o", str(edited)]) != 0
    assert edited.read_bytes() == same


def test_space_plan_edits_follow_cues_and_invalid_inputs_fail(inputs, tmp_path):
    _, _, receipts = inputs
    ready = project.Project.collect(receipts)
    explicit = ready.space(1, (0, 48000)).space(2, (6000, 48000))
    assert explicit.timeline(lead=".25")["lead_in_frames"] == 0
    assert explicit.revise([2, 1, 2], []).gaps == ((6000, 48000), (0, 48000), (6000, 48000))
    assert explicit.trim(1, start=1).gaps == explicit.gaps
    assert explicit.split(1, at_frame=2000).gaps == ((0, 48000), None, (6000, 48000))
    with pytest.raises(InvalidRequestError, match="8000"):
        explicit.space(1, (20, 0))
    with pytest.raises(InvalidRequestError, match="nonnegative"):
        explicit.space(2, (-1, 48000))
    with pytest.raises(InvalidRequestError, match="one entry"):
        project.Project(explicit.cues, ((0, 48000),))
    data = json.loads(explicit.serialize())
    data["gaps_before"][0] = [True, 48000]
    invalid = tmp_path / "invalid.json"
    invalid.write_text(json.dumps(data))
    with pytest.raises(InvalidRequestError, match="nonnegative"):
        project.Project.read(invalid)
    with pytest.raises(InvalidRequestError, match="3600"):
        project.Project(ready.cues * 4, ((600*48000, 48000),) * 8)


def test_verify_stems_offline_cli_and_trusted_zip_digest(inputs, tmp_path, capsys, monkeypatch):
    lib, sources, receipts = inputs
    bundle = tmp_path / "stems.zip"
    project.Project.collect(receipts).stems(lib, bundle, lead=".125", gap=".0625")
    original = bundle.read_bytes()
    for path, _ in sources:
        path.unlink()
    monkeypatch.setattr(Library, "__init__", lambda *_: pytest.fail("must not open the library"))
    args = ["--json", "project", "verify-stems", str(bundle)]
    assert run(args) == 0
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["verified"] and not receipt["whole_zip_hash_checked"]
    assert [c["cue_start_frame"] for c in receipt["stems"]] == [6000, 21000]
    assert run([*args, "--sha256", hashlib.sha256(original).hexdigest()]) == 0
    assert json.loads(capsys.readouterr().out)["whole_zip_hash_checked"]
    assert run([*args, "--sha256", "0" * 64]) != 0
    assert "expected digest" in capsys.readouterr().err
    assert bundle.read_bytes() == original


@pytest.mark.parametrize(("mutation", "message"), [
    ("digest", "SHA-256 mismatch"), ("lead", "nonzero PCM before"), ("wav", "WAV format"),
    ("offset", "invalid stem filename"), ("foreign", "unexpected stem ZIP members"),
    ("duplicate", "unexpected stem ZIP members"), ("archive-directory", "unsupported stem ZIP"),
])
def test_verify_stems_fails_closed_on_modified_native_bundle(inputs, tmp_path, mutation, message):
    from prompt2music.stem_verify import verify_stems

    lib, _, receipts = inputs
    original, tampered = tmp_path / "native.zip", tmp_path / "modified.zip"
    project.Project.collect(receipts).stems(lib, original, lead=".125")
    with zipfile.ZipFile(original) as archive:
        names = archive.namelist()
        payload = {n: archive.read(n) for n in names}
    manifest = json.loads(payload["manifest.json"])
    first = bytearray(payload[names[0]])
    if mutation == "digest":
        first[-1] ^= 1  # ZIP CRC updated, manifest digest is unchanged
    elif mutation == "lead":
        first[44] = 1
        manifest["stems"][0]["sha256"] = hashlib.sha256(first).hexdigest()
    elif mutation == "wav":
        first[24] ^= 1
        manifest["stems"][0]["sha256"] = hashlib.sha256(first).hexdigest()
    elif mutation == "offset":
        manifest["stems"][1]["cue_start_frame"] = manifest["stems"][0]["cue_end_frame"] - 1
    elif mutation == "foreign":
        names.append("../unexpected")
        payload[names[-1]] = b"outside"
    elif mutation == "duplicate":
        names[-1] = "cue-01.wav"
    payload[names[0]] = bytes(first)
    payload["manifest.json"] = json.dumps(manifest).encode()
    with zipfile.ZipFile(tampered, "w") as archive:
        if mutation == "duplicate":
            with pytest.warns(UserWarning):
                for name in names:
                    archive.writestr(project._member(name), payload[name])
        else:
            for name in names:
                archive.writestr(project._member(name), payload[name])
    if mutation == "archive-directory":
        raw = bytearray(tampered.read_bytes())
        raw[-10:-6] = (2**29).to_bytes(4, "little")
        tampered.write_bytes(raw)
    with pytest.raises(InvalidRequestError, match=message):
        verify_stems(tampered)
    assert not (tmp_path.parent / "unexpected").exists()


def test_mix_peak_ceiling_attenuates_only_and_preserves_sample_grid(inputs, tmp_path, capsys):
    lib, _, receipts = inputs
    ready = project.Project.collect(receipts)
    plan, original, quiet, no_boost = (tmp_path / f for f in ("p.json", "raw.wav", "quiet.wav",
                                                              "quiet-enough.wav"))
    ready.save(lib, plan)
    ready.mix(lib, original, sample_rate=16000, lead=".125", gap=".0625")
    args = ["--json", "project", "mix", str(plan), "--sample-rate", "16000", "--lead-in", ".125",
            "--gap", ".0625"]
    assert run([*args, "--peak-ceiling-dbfs", "-18", "-o", str(quiet)]) == 0
    p = json.loads(capsys.readouterr().out)["sample_peak_ceiling"]
    assert p["requested_dbfs"] == -18 and p["input_full_scale_samples"] == 0
    assert p["before_dbfs"] == pytest.approx(-12.0391, abs=.001)
    assert -18.001 < p["after_dbfs"] <= -18
    assert -5.97 < p["gain_db"] < -5.95
    qc = ready.mix_qc(quiet, sample_rate=16000, lead=".125", gap=".0625")
    assert qc["passed"] and qc["duration_frames"] == 15000
    assert run([*args, "--peak-ceiling-dbfs", "-3", "-o", str(no_boost)]) == 0
    p = json.loads(capsys.readouterr().out)["sample_peak_ceiling"]
    assert p["gain_db"] == 0 and p["after_dbfs"] == p["before_dbfs"]
    assert no_boost.read_bytes() == original.read_bytes()
    for invalid in ("nan", "inf", "0", "-25"):
        bad = tmp_path / "not.wav"
        assert run([*args, f"--peak-ceiling-dbfs={invalid}", "-o", str(bad)]) != 0
        assert not bad.exists()


def test_peak_ceiling_verifies_conversion_before_publish(inputs, tmp_path, monkeypatch):
    import shutil

    lib, _, receipts = inputs
    ready = project.Project.collect(receipts)
    original = project.audio.render_pcm

    def ignore_attenuation(src, dest, filters=(), **kwargs):
        if dest.name == "attenuated.wav":
            shutil.copyfile(src, dest)
            return dest
        return original(src, dest, filters, **kwargs)

    monkeypatch.setattr(project.audio, "render_pcm", ignore_attenuation)
    out = tmp_path / "unverified.wav"
    with pytest.raises(MusicError, match="still exceeds"):
        ready.mix(lib, out, peak_ceiling=-18)
    assert not out.exists() and not list(tmp_path.glob(".prompt2music-project-*"))


def test_unpack_stems_keeps_exact_pcm_and_never_replaces_directory(inputs, tmp_path, capsys, monkeypatch):
    from prompt2music import stem_verify

    lib, sources, receipts = inputs
    archive = tmp_path / "stems.zip"
    project.Project.collect(receipts).stems(lib, archive, lead=".125", gap=".0625")
    for path, _ in sources:
        path.unlink()
    monkeypatch.setattr(Library, "__init__", lambda *_: pytest.fail("must not open the library"))
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    output = tmp_path / "handoff"
    args = ["--json", "project", "unpack-stems", str(archive), "-o", str(output), "--sha256"]

    assert run([*args, "0" * 64]) != 0 and not output.exists()
    capsys.readouterr()
    assert run([*args, digest]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["extracted"] and report["whole_zip_hash_checked"]
    with zipfile.ZipFile(archive) as original:
        assert {p.name for p in output.iterdir()} == set(original.namelist())
        for name in original.namelist():
            assert (output / name).read_bytes() == original.read(name)
    assert run([*args, digest]) != 0
    assert "already exists" in capsys.readouterr().err
    race = tmp_path / "late"
    publish = stem_verify._publish_directory
    winner = []

    def competing(stage, destination):
        assert (stage / "cue-02.wav").is_file()
        destination.mkdir()
        winner.append(destination.stat().st_ino)
        publish(stage, destination)

    monkeypatch.setattr(stem_verify, "_publish_directory", competing)
    with pytest.raises(InvalidRequestError, match="publication refused"):
        stem_verify.unpack_stems(archive, race, expected_sha256=digest)
    assert race.stat().st_ino == winner[0] and not list(race.iterdir())
    assert not list(tmp_path.glob(".prompt2music-stems-*"))


def test_unpack_stems_bad_later_cue_does_not_publish_first(inputs, tmp_path):
    from prompt2music.stem_verify import unpack_stems

    lib, _, receipts = inputs
    archive, modified = tmp_path / "stems.zip", tmp_path / "modified.zip"
    project.Project.collect(receipts).stems(lib, archive, lead=".125")
    with zipfile.ZipFile(archive) as original, zipfile.ZipFile(modified, "w") as broken:
        for entry in original.infolist():
            content = original.read(entry)
            if entry.filename == "cue-02.wav":
                content = content[:-1] + bytes([content[-1] ^ 1])
            broken.writestr(project._member(entry.filename), content)
    output = tmp_path / "handoff"
    with pytest.raises(InvalidRequestError, match="cue-02.wav: SHA-256 mismatch"):
        unpack_stems(modified, output, expected_sha256=hashlib.sha256(modified.read_bytes()).hexdigest())
    assert not output.exists() and not list(tmp_path.glob(".prompt2music-stems-*"))


@pytest.mark.parametrize("change", ["rewrite", "replace", "unlink"])
def test_mix_qc_discards_report_when_wav_changes(inputs, tmp_path, monkeypatch, change):
    library, _, receipts = inputs
    ready = project.Project.collect(receipts)
    wav = tmp_path / "mix.wav"
    ready.mix(library, wav, sample_rate=16000)
    scan = project._scan_peak

    def change_after_scan(pcm, frames):
        result = scan(pcm, frames)
        if change == "rewrite":
            with wav.open("ab") as stream:
                stream.write(b"extra bytes")
        elif change == "replace":
            other = wav.with_name("other.wav")
            other.write_bytes(wav.read_bytes())
            other.replace(wav)
        else:
            wav.unlink(missing_ok=True)
        return result

    monkeypatch.setattr(project, "_scan_peak", change_after_scan)
    with pytest.raises(InvalidRequestError, match="mix WAV changed during QC"):
        ready.mix_qc(wav, sample_rate=16000)


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="requires POSIX FIFO support")
def test_mix_qc_declines_fifo_without_a_writer(inputs, tmp_path):
    _, _, receipts = inputs
    ready = project.Project.collect(receipts)
    fifo = tmp_path / "mix.wav"
    os.mkfifo(fifo)
    with pytest.raises(InvalidRequestError, match="requires a local WAV"):
        ready.mix_qc(fifo, sample_rate=16000)
