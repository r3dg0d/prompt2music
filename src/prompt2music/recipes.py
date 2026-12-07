"""Versioned, model-free render recipes for immutable library tracks."""

from __future__ import annotations

import json
import math
import os
import re
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from prompt2music import audio
from prompt2music.errors import InvalidRequestError, MusicError
from prompt2music.library import Library
from prompt2music.manifest import sha256_file

SCHEMA = "prompt2music.edit-recipe/1"
MAX_RECIPE_BYTES = 16_384
MAX_SECONDS = 600


@dataclass(frozen=True)
class EditRecipe:
    source_track_id: str
    source_sha256: str
    sample_rate: int
    start_frame: int
    end_frame: int
    fade_in_frames: int
    fade_out_frames: int
    peak_dbfs: float | None
    schema: str = SCHEMA

    @classmethod
    def read(cls, path: Path) -> EditRecipe:
        try:
            with path.open("rb") as f:
                raw = f.read(MAX_RECIPE_BYTES + 1)
            if len(raw) > MAX_RECIPE_BYTES:
                raise InvalidRequestError("edit recipe exceeds the file size limit")
            data = json.loads(raw)
        except (OSError, ValueError, RecursionError) as exc:
            raise InvalidRequestError(f"cannot read edit recipe: {path}") from exc
        if isinstance(data, dict) and "recipe" in data:
            data = data["recipe"]  # a saved command receipt is also accepted
        return cls.from_dict(data)

    @classmethod
    def from_dict(cls, data: Any) -> EditRecipe:
        if not isinstance(data, dict) or set(data) != set(cls.__dataclass_fields__):
            raise InvalidRequestError("invalid edit recipe fields")
        recipe = cls(**data)
        recipe.validate()
        return recipe

    def validate(self) -> None:
        if (self.schema != SCHEMA or not isinstance(self.source_track_id, str)
                or not re.fullmatch(r"[0-9a-f]{10}", self.source_track_id)
                or not isinstance(self.source_sha256, str)
                or not re.fullmatch(r"[0-9a-f]{64}", self.source_sha256)):
            raise InvalidRequestError("invalid edit recipe version or source identity")
        frames = (self.start_frame, self.end_frame, self.fade_in_frames, self.fade_out_frames)
        if (type(self.sample_rate) is not int or not 8000 <= self.sample_rate <= 384000
                or any(type(n) is not int or n < 0 or n >= 2**53 for n in frames)):
            raise InvalidRequestError("invalid sample rate or frame number in edit recipe")
        count = self.end_frame - self.start_frame
        if not 0 < count <= MAX_SECONDS * self.sample_rate:
            raise InvalidRequestError(f"trim must keep more than 0 and at most {MAX_SECONDS}s")
        if self.fade_in_frames + self.fade_out_frames > count:
            raise InvalidRequestError("combined fades cannot exceed the kept clip duration")
        if self.peak_dbfs is not None and (
            type(self.peak_dbfs) not in (float, int) or not -60 <= self.peak_dbfs <= -0.1
        ):
            raise InvalidRequestError("peak target must be between -60 and -0.1 dBFS")


def _source(library: Library, track_id: str) -> tuple[Path, str]:
    track = library.get(track_id, include_sidecar=False)
    source = Path(track["path"])
    if not source.is_file():
        raise InvalidRequestError("the source track file is missing")
    return source, track["id"]


def _source_info(source: Path) -> audio.AudioInfo:
    meta = audio.info(source)
    if (meta.channels not in (1, 2) or not 8000 <= meta.sample_rate <= 384000
            or not math.isfinite(meta.duration) or meta.duration <= 0):
        raise InvalidRequestError("render needs finite mono or stereo audio at a valid rate")
    return meta


def create_recipe(library: Library, track_id: str, *, start: float = 0.0,
                  end: float | None = None, fade_in: float = 0.0, fade_out: float = 0.0,
                  peak_dbfs: float | None = None) -> EditRecipe:
    source, track = _source(library, track_id)
    meta = _source_info(source)
    end = meta.duration if end is None else end
    if (not all(math.isfinite(n) for n in (start, end, fade_in, fade_out))
            or not 0 <= start < end <= meta.duration
            or not 0 <= fade_in <= MAX_SECONDS or not 0 <= fade_out <= MAX_SECONDS):
        raise InvalidRequestError("trim and fade times must be finite and within the source")
    sr = meta.sample_rate
    recipe = EditRecipe(
        track, sha256_file(source), sr, round(start * sr), round(end * sr),
        round(fade_in * sr), round(fade_out * sr), peak_dbfs,
    )
    recipe.validate()
    return recipe


def _filters(recipe: EditRecipe) -> list[str]:
    count = recipe.end_frame - recipe.start_frame
    filters = [f"atrim=start_sample={recipe.start_frame}:end_sample={recipe.end_frame}",
               "asetpts=PTS-STARTPTS"]
    if recipe.fade_in_frames:
        filters.append(f"afade=t=in:ss=0:ns={recipe.fade_in_frames}")
    if recipe.fade_out_frames:
        start = count - recipe.fade_out_frames
        filters.append(f"afade=t=out:ss={start}:ns={recipe.fade_out_frames}")
    return filters


def verify_source(library: Library, recipe: EditRecipe) -> tuple[Path, audio.AudioInfo]:
    """Check current source identity and bounds without decoding the cue."""
    recipe.validate()
    source, _ = _source(library, recipe.source_track_id)
    try:
        digest = sha256_file(source)
    except OSError as exc:
        raise MusicError("could not read the recipe source track") from exc
    if digest != recipe.source_sha256:
        raise InvalidRequestError("the source track changed; make a new recipe to use it")
    meta = _source_info(source)
    sr = recipe.sample_rate
    if sr != meta.sample_rate or recipe.end_frame > round(meta.duration * sr):
        raise InvalidRequestError("the recipe ends outside the source sample grid")
    return source, meta


def render(library: Library, recipe: EditRecipe, dest: Path) -> dict[str, Any]:
    recipe.validate()
    if dest.suffix.lower() != ".wav":
        raise InvalidRequestError("render output must be a .wav file")
    if os.path.lexists(dest):
        raise InvalidRequestError("render output already exists; choose a new WAV path")
    source, meta = verify_source(library, recipe)
    sr = recipe.sample_rate
    try:
        dest.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".prompt2music-render-", dir=dest.parent) as temp:
            stage = Path(temp)
            tmp_output = stage / "render.wav"
            filters = _filters(recipe)
            render_source = source
            if recipe.peak_dbfs is not None:
                # Keep a float intermediate only when a second pass must measure
                # the trimmed/faded region. No intermediate integer quantization.
                render_source = stage / "edge-processed.wav"
                audio.render_pcm(source, render_source, filters, float_pcm=True, timeout=90)
                peak = audio.sample_peak(render_source)
                if peak <= audio.SILENCE_DB:
                    raise InvalidRequestError("cannot peak-normalize the nearly silent selection")
                filters = [f"volume={recipe.peak_dbfs - peak:.3f}dB"]
            audio.render_pcm(render_source, tmp_output, filters, timeout=90)
            result = audio.info(tmp_output)
            expected = recipe.end_frame - recipe.start_frame
            if (result.codec != "pcm_s24le" or result.sample_rate != sr
                    or result.channels != meta.channels or round(result.duration * sr) != expected):
                raise MusicError("rendered WAV did not match the requested frame count or format",
                                 hint="try an end point safely inside the source")
            measured_peak = None
            if recipe.peak_dbfs is not None:
                measured_peak = audio.sample_peak(tmp_output)
                if abs(measured_peak - recipe.peak_dbfs) > 0.15:
                    raise MusicError("render did not achieve the requested sample peak")
            if sha256_file(source) != recipe.source_sha256:
                raise InvalidRequestError("the source track changed during rendering")
            with tmp_output.open("rb") as f:
                os.fsync(f.fileno())
            try:
                os.link(tmp_output, dest)
            except FileExistsError as exc:
                raise InvalidRequestError("render output already exists; WAV not written") from exc
    except OSError as exc:
        raise MusicError(f"could not render WAV: {exc}",
                         hint="choose a writable destination that supports hard links") from exc
    return {"output": str(dest), "recipe": asdict(recipe), "sample_rate": sr,
            "channels": result.channels, "duration_frames": expected,
            "peak_dbfs": measured_peak, "codec": result.codec}
