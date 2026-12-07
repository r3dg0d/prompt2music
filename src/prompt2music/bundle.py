"""Stage and atomically publish a shareable, technical-only DAW archive."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import zipfile
from pathlib import Path
from typing import Any

from prompt2music import audio
from prompt2music.errors import InvalidRequestError, MusicError
from prompt2music.library import Library

MAX_TRACKS = 32


def export_bundle(library: Library, ids: list[str], dest: Path, *,
                  overwrite: bool = False) -> dict[str, Any]:
    """Export a project in user-specified track order without copying source metadata."""
    if not 1 <= len(ids) <= MAX_TRACKS:
        raise InvalidRequestError(f"bundle requires 1–{MAX_TRACKS} track IDs")
    if dest.suffix.lower() != ".zip":
        raise InvalidRequestError("bundle output must be a .zip file")
    if dest.is_dir():
        raise InvalidRequestError("bundle output must be a file, not a directory")
    if os.path.lexists(dest) and not overwrite:
        raise InvalidRequestError(f"{dest} exists (use --force to replace the bundle)")
    sources = []
    seen = set()
    for track_id in ids:
        track = library.get(track_id, include_sidecar=False)
        if track["id"] in seen:
            raise InvalidRequestError(f"track listed more than once: {track['id']}")
        seen.add(track["id"])
        source = Path(track["path"])
        if not source.is_file():
            raise InvalidRequestError(f"audio file is missing: {source}")
        sidecar = Path(track["sidecar"]) if track["sidecar"] else None
        output = dest.resolve()
        if source.resolve() == output or (sidecar is not None and sidecar.resolve() == output):
            raise InvalidRequestError("bundle cannot replace a library track or its sidecar")
        sources.append(source)

    entries: list[dict[str, Any]] = []
    try:
        dest.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".prompt2music-bundle-", dir=dest.parent) as tmp:
            stage = Path(tmp)
            archive = stage / "bundle.zip"
            # Do not double-compress WAV or retain a second staged audio copy
            # per track. ZIP64 supports an archive larger than 4 GiB.
            with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_STORED) as zf:
                for idx, source in enumerate(sources, start=1):
                    name = f"track-{idx:02d}.wav"
                    wav = stage / name
                    audio.daw_wav(source, wav)
                    meta = audio.info(wav)
                    if meta.codec != "pcm_s24le" or meta.duration <= 0:
                        raise MusicError("invalid PCM result while preparing a bundle track")
                    with wav.open("rb") as file:
                        digest = hashlib.file_digest(file, "sha256").hexdigest()
                    entries.append({
                        "file": name, "sha256": digest, "bytes": meta.size_bytes,
                        "codec": meta.codec, "sample_rate": meta.sample_rate,
                        "channels": meta.channels, "duration_seconds": meta.duration,
                    })
                    zf.write(wav, arcname=name)
                    wav.unlink()
                manifest = {"schema": "prompt2music.daw-bundle/1", "tracks": entries}
                zf.writestr("manifest.json", json.dumps(manifest, indent=2) + "\n")
            with archive.open("rb") as file:
                os.fsync(file.fileno())
            if overwrite:
                os.replace(archive, dest)
            else:
                try:
                    os.link(archive, dest)  # atomic no-clobber even after racing preflight
                except FileExistsError as exc:
                    raise InvalidRequestError(
                        f"{dest} already exists; bundle was not written",
                    ) from exc
    except OSError as exc:
        raise MusicError(f"could not publish bundle: {exc}",
                         hint="choose a writable destination with enough free space") from exc
    return {"bundle": str(dest), **manifest}
