"""Offline ordered project plans and atomically published rendered cues."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import stat
import sys
import tempfile
import wave
import zipfile
from array import array
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from fractions import Fraction
from pathlib import Path
from typing import Any

from prompt2music import audio, recipes
from prompt2music.errors import InvalidRequestError, MusicError
from prompt2music.library import Library
from prompt2music.manifest import sha256_file

SCHEMA = "prompt2music.cue-project/1"
SPACED_SCHEMA = "prompt2music.cue-project/2"
EXPORT_SCHEMA = "prompt2music.cue-export/1"
TIMELINE_SCHEMA = "prompt2music.cue-timeline/1"
STEMS_SCHEMA = "prompt2music.aligned-stems/1"
MAX_CUES = 16
MAX_SECONDS = 1800
MAX_PLAN_BYTES = 65_536
MIX_FRAME_BYTES = 6  # stereo, signed 24-bit PCM
MAX_MIX_BYTES = 2**31 - 64  # keep ordinary RIFF WAV safely below 2 GiB
MAX_STEM_PAYLOAD = 2**30  # bound the cost of padding every cue to a common origin


def _json(data: dict[str, Any]) -> bytes:
    return (json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")


@dataclass(frozen=True)
class Project:
    cues: tuple[recipes.EditRecipe, ...]
    gaps_before: tuple[tuple[int, int] | None, ...] = ()

    @property
    def gaps(self) -> tuple[tuple[int, int] | None, ...]:
        return self.gaps_before or (None,) * len(self.cues)

    def __post_init__(self) -> None:
        if not 1 <= len(self.cues) <= MAX_CUES:
            raise InvalidRequestError(f"project needs between 1 and {MAX_CUES} cues")
        if self.gaps_before and len(self.gaps_before) != len(self.cues):
            raise InvalidRequestError("project spacing must have one entry per cue")
        if self.gaps_before:
            gaps = tuple(_gap_pair(item) if item is not None else None for item in self.gaps_before)
            object.__setattr__(self, "gaps_before", gaps if any(item is not None for item in gaps)
                               else ())
        for recipe in self.cues:
            recipe.validate()
        if self.gaps_before:
            length = sum(Fraction(r.end_frame - r.start_frame, r.sample_rate) for r in self.cues)
            length += sum(Fraction(*item) for item in self.gaps_before if item is not None)
            if length > 3600:
                raise InvalidRequestError("timeline including gaps cannot exceed 3600 seconds")
        if self.duration > MAX_SECONDS:
            raise InvalidRequestError(f"project audio cannot exceed {MAX_SECONDS} seconds")

    @property
    def duration(self) -> float:
        return math.fsum((r.end_frame - r.start_frame) / r.sample_rate for r in self.cues)

    @classmethod
    def collect(cls, paths: Iterable[Path]) -> Project:
        selected = list(paths)
        if not 1 <= len(selected) <= MAX_CUES:
            raise InvalidRequestError(f"project needs between 1 and {MAX_CUES} cues")
        return cls(tuple(recipes.EditRecipe.read(p) for p in selected))

    @classmethod
    def read(cls, path: Path) -> Project:
        try:
            # Validate the opened descriptor, not a racy path stat. Opening
            # nonblocking prevents an unconnected FIFO from stalling here.
            fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_CLOEXEC)
            try:
                if not stat.S_ISREG(os.fstat(fd).st_mode):
                    raise InvalidRequestError("project manifest must be a regular file")
                with os.fdopen(fd, "rb", closefd=False) as f:
                    raw = f.read(MAX_PLAN_BYTES + 1)
            finally:
                os.close(fd)
            if len(raw) > MAX_PLAN_BYTES:
                raise InvalidRequestError("project manifest exceeds the file size limit")
            data = json.loads(raw)
        except (OSError, ValueError, RecursionError) as exc:
            raise InvalidRequestError(f"cannot read project manifest: {path}") from exc
        if not isinstance(data, dict) or not isinstance(data.get("cues"), list):
            raise InvalidRequestError("invalid project manifest schema")
        version = data.get("schema")
        spacing = ()
        if version == SPACED_SCHEMA and set(data) == {"schema", "cues", "gaps_before"}:
            raw_spacing = data["gaps_before"]
            if not isinstance(raw_spacing, list) or len(raw_spacing) != len(data["cues"]):
                raise InvalidRequestError("project spacing must have one entry per cue")
            spacing = tuple(_gap_pair(item) if item is not None else None for item in raw_spacing)
        elif version != SCHEMA or set(data) != {"schema", "cues"}:
            raise InvalidRequestError("invalid project manifest schema")
        if not 1 <= len(data["cues"]) <= MAX_CUES:
            raise InvalidRequestError(f"project needs between 1 and {MAX_CUES} cues")
        return cls(tuple(recipes.EditRecipe.from_dict(item) for item in data["cues"]), spacing)

    @property
    def schema(self) -> str:
        return SPACED_SCHEMA if self.gaps_before else SCHEMA

    def serialize(self) -> bytes:
        data: dict[str, Any] = {"schema": self.schema, "cues": [asdict(r) for r in self.cues]}
        if self.gaps_before:
            data["gaps_before"] = self.gaps_before
        return _json(data)

    def summary(self) -> dict[str, Any]:
        return {"schema": self.schema, "cue_count": len(self.cues),
                "duration_seconds": round(self.duration, 6),
                "project_sha256": hashlib.sha256(self.serialize()).hexdigest()}

    def inspect(self, *, show_source_ids: bool = False) -> dict[str, Any]:
        """Summarize the manifest alone, without opening any library sources."""
        cues = []
        for idx, recipe in enumerate(self.cues, start=1):
            cue = {
                "position": idx, "sample_rate": recipe.sample_rate,
                "start_frame": recipe.start_frame, "end_frame": recipe.end_frame,
                "duration_frames": recipe.end_frame - recipe.start_frame,
                "fade_in_frames": recipe.fade_in_frames, "fade_out_frames": recipe.fade_out_frames,
                "peak_dbfs": recipe.peak_dbfs,
            }
            if self.gaps_before:
                slot = self.gaps[idx - 1]
                cue["gap_before"] = {"frames": slot[0], "sample_rate": slot[1]} if slot else None
            if show_source_ids:
                cue["source_track_id"] = recipe.source_track_id
            cues.append(cue)
        return {**self.summary(), "sources_checked": False, "cues": cues}

    def timeline(self, *, sample_rate: int = 48_000, lead: str = "0",
                 gap: str = "0") -> dict[str, Any]:
        """Plan sample positions with absolute-boundary rounding, without opening sources."""
        if type(sample_rate) is not int or not 8000 <= sample_rate <= 384000:
            raise InvalidRequestError("timeline sample rate must be between 8000 and 384000 Hz")
        lead_s, gap_s = _spacing("lead-in", lead), _spacing("gap", gap)
        offset = Fraction(0)
        cues: list[dict[str, Any]] = []
        for index, (recipe, slot) in enumerate(zip(self.cues, self.gaps, strict=True), start=1):
            offset += Fraction(*slot) if slot is not None else (lead_s if index == 1 else gap_s)
            start = round(offset * sample_rate)
            offset += Fraction(recipe.end_frame - recipe.start_frame, recipe.sample_rate)
            end = round(offset * sample_rate)
            if end <= start:
                raise InvalidRequestError(
                    f"cue {index:02d} rounds to no timeline samples; choose a higher sample rate",
                )
            if cues:
                cues[-1]["gap_after_frames"] = start - cues[-1]["timeline_end_frame"]
            cues.append({
                "position": index,
                "export_file": f"cue-{index:02d}.wav",
                "timeline_start_frame": start,
                "timeline_end_frame": end,
                "timeline_duration_frames": end - start,
                "source_sample_rate": recipe.sample_rate,
                "source_start_frame": recipe.start_frame,
                "source_end_frame": recipe.end_frame,
                "resample_for_timeline": recipe.sample_rate != sample_rate,
                "gap_after_frames": 0,
            })
        if offset > 3600:
            raise InvalidRequestError("timeline including gaps cannot exceed 3600 seconds")
        return {
            "schema": TIMELINE_SCHEMA, "sample_rate": sample_rate, "cue_count": len(cues),
            "lead_in_frames": cues[0]["timeline_start_frame"],
            "duration_frames": cues[-1]["timeline_end_frame"],
            "cues_needing_resampling": sum(c["resample_for_timeline"] for c in cues),
            "sources_checked": False, "audio_rendered": False, "cues": cues,
        }

    def revise(self, take: list[int] | None, append: Iterable[Path]) -> Project:
        """Create a new plan, allowing an explicit repeated position to reuse a cue."""
        additional = list(append)
        if take is None and not additional:
            raise InvalidRequestError("revise needs --take or --append")
        selected, spacing = self.cues, self.gaps
        if take is not None:
            if not take or any(type(pos) is not int or not 1 <= pos <= len(self.cues)
                               for pos in take):
                raise InvalidRequestError(f"cue positions must be between 1 and {len(self.cues)}")
            selected = tuple(self.cues[pos - 1] for pos in take)
            spacing = tuple(self.gaps[pos - 1] for pos in take)
        if len(selected) + len(additional) > MAX_CUES:
            raise InvalidRequestError(f"project needs between 1 and {MAX_CUES} cues")
        return Project(selected + tuple(recipes.EditRecipe.read(path) for path in additional),
                       spacing + (None,) * len(additional))

    def space(self, position: int, gap: tuple[int, int] | None) -> Project:
        """Replace or clear the explicit silence before a cue."""
        if type(position) is not int or not 1 <= position <= len(self.cues):
            raise InvalidRequestError(f"cue position must be between 1 and {len(self.cues)}")
        slot = None if gap is None else _gap_pair(gap)
        if self.gaps[position - 1] == slot:
            raise InvalidRequestError("placement would not change the gap before this cue")
        return Project(self.cues, self.gaps[:position - 1] + (slot,) + self.gaps[position:])

    def trim(self, position: int, *, start: int | None = None, end: int | None = None,
             fade_in: int | None = None, fade_out: int | None = None) -> Project:
        """Adjust one cue using half-open offsets relative to its existing source selection."""
        if type(position) is not int or not 1 <= position <= len(self.cues):
            raise InvalidRequestError(f"cue position must be between 1 and {len(self.cues)}")
        if all(v is None for v in (start, end, fade_in, fade_out)):
            raise InvalidRequestError("trim needs a boundary or fade change")
        old = self.cues[position - 1]
        length = old.end_frame - old.start_frame
        first = 0 if start is None else start
        last = length if end is None else end
        if type(first) is not int or type(last) is not int or not 0 <= first < last <= length:
            raise InvalidRequestError(f"cue bounds must satisfy 0 <= start < end <= {length} frames")
        left = old.fade_in_frames if fade_in is None else fade_in
        right = old.fade_out_frames if fade_out is None else fade_out
        if (type(left) is not int or type(right) is not int
                or min(left, right) < 0 or left + right > last - first):
            raise InvalidRequestError(
                "fade lengths must be nonnegative and fit within the retained cue",
                hint="set explicit shorter fades or use 0 to remove one",
            )
        updated = replace(old, start_frame=old.start_frame + first, end_frame=old.start_frame + last,
                          fade_in_frames=left, fade_out_frames=right)
        if updated == old:
            raise InvalidRequestError("trim would not change the selected cue")
        return Project(self.cues[:position - 1] + (updated,) + self.cues[position:], self.gaps)

    def split(self, position: int, *, at_frame: int) -> Project:
        """Split a cue into adjacent editable cues without recutting the fade envelopes."""
        if type(position) is not int or not 1 <= position <= len(self.cues):
            raise InvalidRequestError(f"cue position must be between 1 and {len(self.cues)}")
        if len(self.cues) >= MAX_CUES:
            raise InvalidRequestError(f"split would exceed the {MAX_CUES}-cue limit")
        old = self.cues[position - 1]
        length = old.end_frame - old.start_frame
        if type(at_frame) is not int or not 0 < at_frame < length:
            raise InvalidRequestError(f"split must be strictly inside the cue (0–{length} frames)")
        if old.peak_dbfs is not None:
            raise InvalidRequestError(
                "cannot split a peak-normalized cue without changing its gain",
                hint="use a recipe without per-cue peak normalization",
            )
        if at_frame < old.fade_in_frames or length - at_frame < old.fade_out_frames:
            raise InvalidRequestError("split crosses an existing fade; choose a point between fades")
        boundary = old.start_frame + at_frame
        left = replace(old, end_frame=boundary, fade_out_frames=0)
        right = replace(old, start_frame=boundary, fade_in_frames=0)
        return Project(self.cues[:position - 1] + (left, right) + self.cues[position:],
                       self.gaps[:position] + (None,) + self.gaps[position:])

    def check(self, library: Library) -> dict[str, Any]:
        for idx, recipe in enumerate(self.cues, start=1):
            try:
                recipes.verify_source(library, recipe)
            except MusicError as exc:
                raise InvalidRequestError(f"cue {idx:02d}: {exc}") from exc
        return self.summary()

    def save(self, library: Library, dest: Path) -> dict[str, Any]:
        _check_output(dest, ".json")
        summary = self.check(library)
        with _publish(dest, ".json") as stage:
            stage.write_bytes(self.serialize())
        return {"project": str(dest), **summary}

    def render(self, library: Library, dest: Path) -> dict[str, Any]:
        _check_output(dest, ".zip")
        summary = self.check(library)
        entries: list[dict[str, Any]] = []
        with _publish(dest, ".zip") as stage:
            with zipfile.ZipFile(stage, "w", compression=zipfile.ZIP_STORED) as zf:
                for idx, recipe in enumerate(self.cues, start=1):
                    wav = stage.parent / f"cue-{idx:02d}.wav"
                    report = recipes.render(library, recipe, wav)
                    entries.append({
                        "file": wav.name, "sha256": sha256_file(wav), "bytes": wav.stat().st_size,
                        "duration_frames": report["duration_frames"], "codec": report["codec"],
                        "sample_rate": report["sample_rate"], "channels": report["channels"],
                    })
                    with wav.open("rb") as audio, zf.open(_member(wav.name), "w",
                                                         force_zip64=True) as member:
                        shutil.copyfileobj(audio, member)
                    wav.unlink()
                zf.writestr(_member("manifest.json"), _json({"schema": EXPORT_SCHEMA,
                                                            "cues": entries}))
            # Recheck earlier sources after later cues finish, just before publication.
            self.check(library)
        return {"bundle": str(dest), **summary, "cues": entries}


    def mix(self, library: Library, dest: Path, *, sample_rate: int = 48_000,
            lead: str = "0", gap: str = "0", peak_ceiling: float | None = None) -> dict[str, Any]:
        """Print the timeline as sequential PCM with optional global attenuation only."""
        _check_output(dest, ".wav")
        if peak_ceiling is not None and (
            type(peak_ceiling) not in (int, float) or not math.isfinite(peak_ceiling)
            or not -24 <= peak_ceiling <= -0.1
        ):
            raise InvalidRequestError("peak ceiling must be between -24 and -0.1 dBFS")
        plan = self.timeline(sample_rate=sample_rate, lead=lead, gap=gap)
        total = plan["duration_frames"]
        if total * MIX_FRAME_BYTES > MAX_MIX_BYTES:
            raise InvalidRequestError("mix exceeds the 2 GiB WAV limit; lower the rate or duration")
        self.check(library)
        peak_report = {}
        with _publish(dest, ".wav") as stage:
            with wave.open(str(stage), "wb") as out:
                out.setparams((2, 3, sample_rate, total, "NONE", "not compressed"))
                _write_silence(out, plan["lead_in_frames"])
                for recipe, cue in zip(self.cues, plan["cues"], strict=True):
                    with _timeline_source(library, recipe, stage.parent, sample_rate) as source:
                        _write_cue(out, source, sample_rate, cue["timeline_duration_frames"])
                    _write_silence(out, cue["gap_after_frames"])
            if peak_ceiling is not None:
                peak_report["sample_peak_ceiling"] = _apply_peak_ceiling(
                    stage, plan, peak_ceiling,
                )
            self.check(library)
            digest = sha256_file(stage)
        return {"output": str(dest), "cue_count": plan["cue_count"], "sample_rate": sample_rate,
                "channels": 2, "codec": "pcm_s24le", "duration_frames": total,
                "lead_in_frames": plan["lead_in_frames"], "sha256": digest,
                "cues_resampled": plan["cues_needing_resampling"], **peak_report}


    def stems(self, library: Library, dest: Path, *, sample_rate: int = 48_000,
              lead: str = "0", gap: str = "0") -> dict[str, Any]:
        """Export one origin-aligned track per cue; import every WAV at project zero."""
        _check_output(dest, ".zip")
        plan = self.timeline(sample_rate=sample_rate, lead=lead, gap=gap)
        if sum(c["timeline_end_frame"] for c in plan["cues"]) * MIX_FRAME_BYTES > MAX_STEM_PAYLOAD:
            raise InvalidRequestError("padded stem audio exceeds 1 GiB; reduce gaps or sample rate")
        self.check(library)
        result = {"schema": STEMS_SCHEMA, "sample_rate": sample_rate, "channels": 2,
                  "codec": "pcm_s24le", "import_start_frame": 0,
                  "timeline_frames": plan["duration_frames"], "stems": []}
        with _publish(dest, ".zip") as stage:
            with zipfile.ZipFile(stage, "w", compression=zipfile.ZIP_STORED) as zf:
                for recipe, cue in zip(self.cues, plan["cues"], strict=True):
                    path = stage.parent / cue["export_file"]
                    start, end = cue["timeline_start_frame"], cue["timeline_end_frame"]
                    with (_timeline_source(library, recipe, stage.parent, sample_rate) as source,
                          wave.open(str(path), "wb") as out):
                        out.setparams((2, 3, sample_rate, end, "NONE", "not compressed"))
                        _write_silence(out, start)
                        _write_cue(out, source, sample_rate, end - start)
                    result["stems"].append({
                        "file": path.name, "cue_start_frame": start, "cue_end_frame": end,
                        "duration_frames": end, "sha256": sha256_file(path),
                    })
                    with path.open("rb") as data, zf.open(_member(path.name), "w") as member:
                        shutil.copyfileobj(data, member)
                    path.unlink()
                zf.writestr(_member("manifest.json"), _json(result))
            self.check(library)
        return {"bundle": str(dest), **result}

    def mix_qc(self, path: Path, *, sample_rate: int = 48_000,
               lead: str = "0", gap: str = "0", measure_loudness: bool = False) -> dict[str, Any]:
        """Scan a WAV against the planned grid without opening any recipe sources."""
        plan = self.timeline(sample_rate=sample_rate, lead=lead, gap=gap)
        frames = plan["duration_frames"]
        loudness: dict[str, float | None] | None = None
        try:
            with _qc_source(path) as source, wave.open(source, "rb") as pcm:
                if (pcm.getframerate(), pcm.getsampwidth(), pcm.getnchannels(),
                        pcm.getnframes()) != (sample_rate, 3, 2, frames):
                    raise InvalidRequestError("mix WAV format or frame count disagrees with timeline")
                lead_clean = _scan_gap(pcm, plan["lead_in_frames"])
                cues = []
                for cue in plan["cues"]:
                    peak, rails = _scan_peak(pcm, cue["timeline_duration_frames"])
                    cues.append({
                        "position": cue["position"],
                        "sample_peak_dbfs": round(20 * math.log10(peak / 2**31), 4) if peak else None,
                        "full_scale_samples": rails, "digitally_silent": peak == 0,
                        "gap_after_is_silent": _scan_gap(pcm, cue["gap_after_frames"]),
                    })
                if measure_loudness:
                    measured = audio.loudness(path, source=source)
                    if not measured.keys() >= {"input_i", "input_tp", "input_lra"}:
                        raise MusicError("FFmpeg did not return all loudness metrics")
                    loudness = {
                        name: measured[key] if math.isfinite(measured[key]) else None
                        for name, key in (("integrated_lufs", "input_i"), ("true_peak_dbtp", "input_tp"),
                                          ("loudness_range_lu", "input_lra"))
                    }
                    if frames < 3 * sample_rate or loudness["integrated_lufs"] is None:
                        loudness["loudness_range_lu"] = None
        except (OSError, EOFError, wave.Error) as exc:
            raise InvalidRequestError("cannot read PCM WAV for mix QC") from exc
        passed = lead_clean and all(not c["digitally_silent"] and not c["full_scale_samples"]
                                    and c["gap_after_is_silent"] for c in cues)
        return {"schema": "prompt2music.mix-qc/1", "passed": passed, "sources_checked": False,
                "sample_rate": sample_rate, "duration_frames": frames,
                "lead_in_is_silent": lead_clean, "cues": cues,
                **({"loudness": loudness} if loudness is not None else {})}


@contextmanager
def _qc_source(path: Path):
    def signature(info: os.stat_result) -> tuple[int, ...]:
        return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)

    # Check the opened file before the WAV reader can block on a special file.
    with os.fdopen(os.open(path, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) |
                            getattr(os, "O_BINARY", 0)), "rb") as source:
        before = os.fstat(source.fileno())
        if not stat.S_ISREG(before.st_mode) or before.st_size > MAX_MIX_BYTES + 64:
            raise InvalidRequestError("mix QC requires a local WAV file below 2 GiB")
        yield source
        try:
            present = path.stat()
        except FileNotFoundError as exc:
            raise InvalidRequestError("mix WAV changed during QC") from exc
        if signature(before) != signature(os.fstat(source.fileno())) or signature(before) != signature(present):
            raise InvalidRequestError("mix WAV changed during QC")


@contextmanager
def _timeline_source(library: Library, recipe: recipes.EditRecipe, work: Path,
                     rate: int) -> Iterator[Path]:
    original, converted = work / "source.wav", work / "converted.wav"
    try:
        report = recipes.render(library, recipe, original)
        if recipe.sample_rate == rate and report["channels"] == 2:
            yield original
            return
        filters = []
        if report["channels"] == 1:
            filters.append("pan=stereo|c0=c0|c1=c0")
        if recipe.sample_rate != rate:
            filters.append(f"aresample={rate}")
        audio.render_pcm(original, converted, filters, timeout=90)
        yield converted
    finally:
        original.unlink(missing_ok=True)
        converted.unlink(missing_ok=True)


def _pcm_blocks(pcm: wave.Wave_read, frames: int) -> Iterator[bytes]:
    while frames:
        n = min(frames, 16_384)
        raw = pcm.readframes(n)
        if len(raw) != n * MIX_FRAME_BYTES:
            raise InvalidRequestError("mix WAV ended before its declared frame count")
        yield raw
        frames -= n


def _scan_gap(pcm: wave.Wave_read, frames: int) -> bool:
    clean = True
    for block in _pcm_blocks(pcm, frames):
        if block.count(0) != len(block):
            clean = False
    return clean


def _scan_peak(pcm: wave.Wave_read, frames: int) -> tuple[int, int]:
    peak = rails = 0
    for block in _pcm_blocks(pcm, frames):
        # Left-align signed 24-bit little-endian values in 32-bit words.
        padded = bytearray((len(block) // 3) * 4)
        for channel_byte in range(3):
            padded[channel_byte + 1::4] = block[channel_byte::3]
        samples = array("i")
        samples.frombytes(padded)
        if sys.byteorder == "big":
            samples.byteswap()
        lo, hi = min(samples), max(samples)
        peak = max(peak, -lo, hi)
        rails += samples.count(-(2**31)) + samples.count(2**31 - 256)
    return peak, rails


def _apply_peak_ceiling(path: Path, plan: dict[str, Any], dbfs: float) -> dict[str, Any]:
    """Measure after final resampling; attenuate only, then verify the staged PCM."""
    rate, frames = plan["sample_rate"], plan["duration_frames"]

    def scan(source: Path) -> tuple[int, int]:
        try:
            with wave.open(str(source), "rb") as pcm:
                if (pcm.getsampwidth(), pcm.getnchannels(), pcm.getframerate(), pcm.getnframes()
                        ) != (3, 2, rate, frames):
                    raise MusicError("peak ceiling did not preserve the mix sample grid")
                peak, rails = _scan_peak(pcm, frames)
                pcm.rewind()
                if not _scan_gap(pcm, plan["lead_in_frames"]):
                    raise MusicError("peak ceiling mix lead-in is not digitally silent")
                for cue in plan["cues"]:
                    pcm.setpos(cue["timeline_end_frame"])
                    if not _scan_gap(pcm, cue["gap_after_frames"]):
                        raise MusicError("peak ceiling mix contains a nonzero inter-cue gap")
                return peak, rails
        except (OSError, EOFError, wave.Error) as exc:
            raise MusicError("could not verify the staged peak-ceiling WAV") from exc

    measured, rails = scan(path)
    limit = math.floor(2**23 * 10**(dbfs / 20)) * 256
    after = measured
    gain = 1.0
    if measured > limit:
        # Leave one PCM quantum for conversion rounding, then verify the actual result.
        gain = (limit - 256) / measured
        converted = path.parent / "attenuated.wav"
        audio.render_pcm(path, converted, [f"volume={gain:.17g}:precision=double"])
        after, _ = scan(converted)
        if after > limit:
            raise MusicError("attenuated mix still exceeds the requested sample-peak ceiling")
        os.replace(converted, path)

    def db(peak: int) -> float | None:
        return round(20 * math.log10(peak / 2**31), 4) if peak else None

    return {"requested_dbfs": dbfs, "before_dbfs": db(measured), "after_dbfs": db(after),
            "gain_db": round(20 * math.log10(gain), 4),
            "input_full_scale_samples": rails}


def _write_silence(out: wave.Wave_write, frames: int) -> None:
    block = bytes(min(16_384, frames) * MIX_FRAME_BYTES)
    while frames:
        n = min(16_384, frames)
        out.writeframesraw(block[:n * MIX_FRAME_BYTES])
        frames -= n


def _write_cue(out: wave.Wave_write, path: Path, rate: int, frames: int) -> None:
    with wave.open(str(path), "rb") as cue:
        actual = cue.getnframes()
        if ((cue.getnchannels(), cue.getsampwidth(), cue.getframerate()) != (2, 3, rate)
                or actual <= 0 or abs(actual - frames) > 1):
            raise MusicError("cue PCM disagrees with the timeline after conversion",
                             hint="try rendering at the source rate or keeping a longer cue")
        pending = min(actual, frames)
        tail = b""
        while pending:
            n = min(16_384, pending)
            block = cue.readframes(n)
            if len(block) != n * MIX_FRAME_BYTES:
                raise MusicError("converted cue ended before its declared frame count")
            out.writeframesraw(block)
            tail = block[-MIX_FRAME_BYTES:]
            pending -= n
        # Absolute boundary rounding can need one extra frame; retain the edge
        # sample rather than inserting a transient or shifting later cues.
        if actual < frames:
            out.writeframesraw(tail)


def _gap_pair(value: Any) -> tuple[int, int]:
    if not isinstance(value, (tuple, list)) or len(value) != 2:
        raise InvalidRequestError("cue spacing needs a frame count and sample rate")
    frames, rate = value
    if (type(frames) is not int or type(rate) is not int
            or not 8000 <= rate <= 384000 or not 0 <= frames <= 600 * rate):
        raise InvalidRequestError("cue spacing requires nonnegative frames up to 600s at 8000–384000 Hz")
    return frames, rate


def _spacing(name: str, value: str) -> Fraction:
    decimal = r"(?:[0-9]{1,3}(?:\.[0-9]{0,6})?|\.[0-9]{1,6})"
    if not isinstance(value, str) or not re.fullmatch(decimal, value):
        raise InvalidRequestError(f"{name} needs nonnegative seconds with up to six decimals")
    if value.endswith("."):
        value += "0"
    spacing = Fraction(value)
    if spacing > 600:
        raise InvalidRequestError(f"{name} cannot exceed 600 seconds")
    return spacing


def save_timeline(data: dict[str, Any], dest: Path) -> None:
    """Publish the source-private cue-sheet JSON as a new artifact."""
    with _publish(dest, ".json") as stage:
        stage.write_bytes(_json(data))


def _member(name: str) -> zipfile.ZipInfo:
    # Do not encode filesystem timestamps, user paths or varying permission bits.
    member = zipfile.ZipInfo(name)
    member.create_system = 3
    member.external_attr = 0o100644 << 16
    return member


def _check_output(dest: Path, ext: str) -> None:
    if dest.suffix.lower() != ext:
        raise InvalidRequestError(f"project output must be a {ext} file")
    if os.path.lexists(dest):
        raise InvalidRequestError("project output already exists; choose a new path")


@contextmanager
def _publish(dest: Path, ext: str) -> Iterator[Path]:
    _check_output(dest, ext)
    try:
        dest.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".prompt2music-project-", dir=dest.parent) as tmp:
            stage = Path(tmp) / f"project{ext}"
            yield stage
            with stage.open("rb") as f:
                os.fsync(f.fileno())
            try:
                os.link(stage, dest)
            except FileExistsError as exc:
                raise InvalidRequestError("project output exists; file not written") from exc
    except OSError as exc:
        raise MusicError(f"could not publish project: {exc}",
                         hint="choose a writable destination that supports hard links") from exc
