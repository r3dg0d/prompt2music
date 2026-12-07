"""Inspect a portable zero-origin stem archive without extracting anything."""

from __future__ import annotations

import ctypes
import hashlib
import json
import os
import re
import stat
import struct
import sys
import tempfile
import zipfile
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import Any, BinaryIO

from prompt2music.errors import InvalidRequestError
from prompt2music.project import MAX_CUES, MAX_STEM_PAYLOAD, MIX_FRAME_BYTES, STEMS_SCHEMA

_END = struct.Struct("<4s4H2IH")
_WAV = struct.Struct("<4sI4s4sIHHIIHH4sI")
_METADATA_LIMIT = 65_536
_ARCHIVE_LIMIT = MAX_STEM_PAYLOAD + 3 * _METADATA_LIMIT
_SHA = re.compile(r"[0-9a-f]{64}\Z")


def _bounded_directory(file: BinaryIO, size: int) -> int:
    # Native output uses an un-commented, single-disk ZIP, never ZIP64 at our size cap.
    # Check before ZipFile allocates from potentially untrusted directory lengths.
    if not _END.size <= size <= _ARCHIVE_LIMIT:
        raise InvalidRequestError("stem ZIP size is out of bounds")
    file.seek(-_END.size, os.SEEK_END)
    magic, disk, cd_disk, on_disk, entries, length, offset, comment = _END.unpack(
        file.read(_END.size),
    )
    if (
        magic != b"PK\x05\x06"
        or disk
        or cd_disk
        or comment
        or on_disk != entries
        or not 2 <= entries <= MAX_CUES + 1
        or not 0 < length <= _METADATA_LIMIT
        or offset + length != size - _END.size
    ):
        raise InvalidRequestError("invalid or unsupported stem ZIP directory")
    file.seek(0)
    return entries


def _manifest(data: Any, entries: list[zipfile.ZipInfo]) -> dict[str, Any]:
    if (
        not isinstance(data, dict)
        or set(data)
        != {
            "schema",
            "sample_rate",
            "channels",
            "codec",
            "import_start_frame",
            "timeline_frames",
            "stems",
        }
        or data["schema"] != STEMS_SCHEMA
        or data["codec"] != "pcm_s24le"
        or type(data["channels"]) is not int
        or data["channels"] != 2
        or type(data["import_start_frame"]) is not int
        or data["import_start_frame"] != 0
        or type(data["sample_rate"]) is not int
        or not 8000 <= data["sample_rate"] <= 384000
        or type(data["timeline_frames"]) is not int
        or not isinstance(data["stems"], list)
        or len(data["stems"]) != len(entries) - 1
    ):
        raise InvalidRequestError("invalid aligned stem manifest")
    previous = total = 0
    for index, (item, info) in enumerate(zip(data["stems"], entries[:-1], strict=True), start=1):
        required = {"file", "cue_start_frame", "cue_end_frame", "duration_frames", "sha256"}
        if not isinstance(item, dict) or set(item) != required:
            raise InvalidRequestError("invalid stem entry")
        start, end, frames = (
            item[k] for k in ("cue_start_frame", "cue_end_frame", "duration_frames")
        )
        if (
            info.filename != item["file"]
            or info.filename != f"cue-{index:02d}.wav"
            or any(type(x) is not int for x in (start, end, frames))
            or not previous <= start < end == frames
            or not isinstance(item["sha256"], str)
            or not _SHA.fullmatch(item["sha256"])
            or info.file_size != _WAV.size + frames * MIX_FRAME_BYTES
        ):
            raise InvalidRequestError("invalid stem filename, offsets, size, or digest")
        previous = end
        total += frames * MIX_FRAME_BYTES
    if total > MAX_STEM_PAYLOAD or previous != data["timeline_frames"]:
        raise InvalidRequestError("invalid total stem size or timeline length")
    return data


def _verify_member(
    stream: BinaryIO,
    cue: dict[str, Any],
    rate: int,
    copy: BinaryIO | None = None,
) -> None:
    count = cue["duration_frames"] * MIX_FRAME_BYTES
    header = stream.read(_WAV.size)
    expected = _WAV.pack(
        b"RIFF",
        36 + count,
        b"WAVE",
        b"fmt ",
        16,
        1,
        2,
        rate,
        rate * MIX_FRAME_BYTES,
        MIX_FRAME_BYTES,
        24,
        b"data",
        count,
    )
    name = cue["file"]
    if header != expected:
        raise InvalidRequestError(f"{name}: WAV format or frame count does not match the manifest")
    digest = hashlib.sha256(header)
    if copy is not None:
        copy.write(header)
    leading = cue["cue_start_frame"] * MIX_FRAME_BYTES
    while count:
        block = stream.read(min(count, 65536))
        if not block:
            raise InvalidRequestError(f"{name}: truncated PCM")
        if leading:
            n = min(leading, len(block))
            if block.count(0, 0, n) != n:
                raise InvalidRequestError(f"{name}: nonzero PCM before the cue start")
            leading -= n
        digest.update(block)
        if copy is not None:
            copy.write(block)
        count -= len(block)
    if digest.hexdigest() != cue["sha256"]:
        raise InvalidRequestError(f"{name}: SHA-256 mismatch")


@contextmanager
def _private_file(path: Path):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "wb") as stream:
        yield stream
        stream.flush()
        os.fsync(stream.fileno())


def _zip_digest(file: BinaryIO, remaining: int) -> str:
    digest = hashlib.sha256()
    while remaining:
        block = file.read(min(remaining, 1024 * 1024))
        if not block:
            raise InvalidRequestError("stem ZIP truncated during digest check")
        digest.update(block)
        remaining -= len(block)
    return digest.hexdigest()


def _verified_archive(
    path: Path,
    *,
    expected_sha256: str | None,
    destination: Path | None = None,
) -> dict[str, Any]:
    if expected_sha256 is not None and not _SHA.fullmatch(expected_sha256):
        raise InvalidRequestError("expected ZIP digest must be 64 lowercase hex characters")
    try:
        flags = os.O_RDONLY | os.O_CLOEXEC | os.O_NONBLOCK
        if destination is not None:
            flags |= os.O_NOFOLLOW
        fd = os.open(path, flags)
        try:
            before = os.fstat(fd)
            if not stat.S_ISREG(before.st_mode):
                raise InvalidRequestError("stem ZIP must be a regular file")
            with os.fdopen(fd, "rb", closefd=False) as file:
                expected_entries = _bounded_directory(file, before.st_size)
                if expected_sha256 is not None:
                    if _zip_digest(file, before.st_size) != expected_sha256:
                        raise InvalidRequestError(
                            "stem ZIP SHA-256 does not match the expected digest"
                        )
                    file.seek(0)
                with zipfile.ZipFile(file) as bundle:
                    entries = bundle.infolist()
                    if (
                        len(entries) != expected_entries
                        or entries[-1].filename != "manifest.json"
                        or not 0 < entries[-1].file_size <= _METADATA_LIMIT
                        or any(
                            i.compress_type != zipfile.ZIP_STORED
                            or i.flag_bits
                            or i.compress_size != i.file_size
                            or i.orig_filename != i.filename
                            or i.create_system != 3
                            or not stat.S_ISREG(i.external_attr >> 16)
                            for i in entries
                        )
                    ):
                        raise InvalidRequestError("unexpected stem ZIP members or compression")
                    receipt = bundle.read(entries[-1])
                    data = _manifest(json.loads(receipt), entries)
                    for cue, entry in zip(data["stems"], entries[:-1], strict=True):
                        copy = (
                            _private_file(destination / cue["file"])
                            if destination is not None
                            else nullcontext()
                        )
                        with bundle.open(entry) as stream, copy as staged:
                            _verify_member(stream, cue, data["sample_rate"], staged)
                    if destination is not None:
                        with _private_file(destination / "manifest.json") as staged:
                            staged.write(receipt)
            after = os.fstat(fd)
            if (before.st_size, before.st_mtime_ns, before.st_ctime_ns) != (
                after.st_size,
                after.st_mtime_ns,
                after.st_ctime_ns,
            ):
                raise InvalidRequestError("stem ZIP changed during verification")
        finally:
            os.close(fd)
    except (OSError, ValueError, zipfile.BadZipFile, struct.error, RecursionError) as exc:
        raise InvalidRequestError("cannot read or validate stem ZIP") from exc
    return {**data, "verified": True, "whole_zip_hash_checked": expected_sha256 is not None}


def verify_stems(path: Path, *, expected_sha256: str | None = None) -> dict[str, Any]:
    return _verified_archive(path, expected_sha256=expected_sha256)


def _publish_directory(staged: Path, output: Path) -> None:
    try:
        rename = ctypes.CDLL(None, use_errno=True).renameat2
    except AttributeError as exc:
        raise InvalidRequestError("stem handoff needs Linux renameat2 no-replace support") from exc
    rename.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
    rename.restype = ctypes.c_int
    # AT_FDCWD and RENAME_NOREPLACE. Never fall back to plain rename.
    if rename(-100, os.fsencode(staged), -100, os.fsencode(output), 1) != 0:
        raise InvalidRequestError(
            "stem handoff publication refused: " + os.strerror(ctypes.get_errno())
        )


def unpack_stems(path: Path, output: Path, *, expected_sha256: str) -> dict[str, Any]:
    """Verify a pinned native ZIP and publish its exact WAVs/manifest together."""
    if not isinstance(expected_sha256, str) or not _SHA.fullmatch(expected_sha256):
        raise InvalidRequestError("expected ZIP digest must be 64 lowercase hex characters")
    if sys.platform != "linux":
        raise InvalidRequestError("stem handoff requires Linux")
    if not output.name or output.name in {".", ".."}:
        raise InvalidRequestError("choose a new destination directory name")
    try:
        output = output.parent.resolve(strict=True) / output.name
        if os.path.lexists(output):
            raise InvalidRequestError("stem handoff destination already exists")
        with tempfile.TemporaryDirectory(
            prefix=".prompt2music-stems-", dir=output.parent
        ) as folder:
            stage = Path(folder) / "stems"
            stage.mkdir(mode=0o700)
            verified = _verified_archive(path, expected_sha256=expected_sha256, destination=stage)
            fd = os.open(stage, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
            _publish_directory(stage, output)
    except OSError as exc:
        raise InvalidRequestError("could not prepare or publish the local stem handoff") from exc
    return {**verified, "extracted": True}
