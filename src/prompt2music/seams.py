"""Bounded, read-only quiet-gap diagnostics around known audio joins."""

from __future__ import annotations

import math
import subprocess
import sys
from array import array
from pathlib import Path
from typing import Any

from prompt2music.audio import AudioInfo, ffmpeg_bin, info
from prompt2music.errors import InvalidRequestError, MusicError

ANALYSIS_RATE = 16_000
HOP_S = 0.1
RADIUS_S = 2.0
QUIET_DBFS = -55.0
ACTIVE_DBFS = -40.0
MIN_QUIET_S = 0.6
MAX_SEAMS = 64


def _diagnose_pcm(pcm: array, channels: int, start: float, seam: float) -> dict[str, Any]:
    stride = int(HOP_S * ANALYSIS_RATE) * channels
    powers = [math.fsum(x * x for x in pcm[i:i + stride]) / stride
              for i in range(0, len(pcm) - stride + 1, stride)]
    if not all(math.isfinite(p) for p in powers):
        raise MusicError("seam scan encountered non-finite audio samples")
    dbfs = [10 * math.log10(max(p, 1e-12)) for p in powers]
    quiet = [level <= QUIET_DBFS for level in dbfs]
    gaps = []
    left_active = any(level >= ACTIVE_DBFS and start + (i + 1) * HOP_S <= seam + 1e-8
                      for i, level in enumerate(dbfs))
    right_active = any(level >= ACTIVE_DBFS and start + i * HOP_S >= seam - 1e-8
                       for i, level in enumerate(dbfs))

    i = 0
    while i < len(quiet):
        if not quiet[i]:
            i += 1
            continue
        j = i + 1
        while j < len(quiet) and quiet[j]:
            j += 1
        begin, end = start + i * HOP_S, start + j * HOP_S
        if (j - i) * HOP_S >= MIN_QUIET_S and begin - 1e-8 <= seam <= end + 1e-8:
            gaps.append({"start_seconds": round(begin, 4), "end_seconds": round(end, 4),
                         "duration_seconds": round((j - i) * HOP_S, 4)})
        i = j

    if not left_active or not right_active:
        status = "insufficient_active_audio"
    elif gaps:
        status = "quiet_gap"
    else:
        status = "no_quiet_gap"
    return {
        "seam_seconds": round(seam, 4), "status": status, "quiet_intervals": gaps,
        "left_active": left_active, "right_active": right_active,
        "rms_windows": [{"start_seconds": round(start + i * HOP_S, 4), "dbfs": round(db, 2)}
                        for i, db in enumerate(dbfs)],
    }


def inspect(path: Path, seam_times: list[float], *,
            meta: AudioInfo | None = None) -> dict[str, Any]:
    """Inspect known positions only; no file edits or claims about musical quality."""
    if not seam_times or len(seam_times) > MAX_SEAMS:
        raise InvalidRequestError(f"provide between 1 and {MAX_SEAMS} seam positions")
    meta = meta or info(path)
    if meta.channels not in (1, 2) or not math.isfinite(meta.duration) or meta.duration <= 0:
        raise InvalidRequestError("seam checks require finite mono or stereo audio")
    if any(not math.isfinite(at) or not 0 < at < meta.duration for at in seam_times):
        raise InvalidRequestError("every seam must be strictly inside the audio duration")

    reports = []
    for at in sorted(set(seam_times)):
        start = max(0, at - RADIUS_S)
        span = min(meta.duration, at + RADIUS_S) - start
        argv = [ffmpeg_bin(), "-hide_banner", "-nostdin", "-loglevel", "error",
                "-ss", f"{start:.6f}", "-i", str(path), "-t", f"{span:.6f}",
                "-map", "0:a:0", "-vn", "-sn", "-dn", "-ar", str(ANALYSIS_RATE),
                "-c:a", "pcm_f32le", "-f", "f32le", "pipe:1"]
        try:
            proc = subprocess.run(argv, capture_output=True, timeout=20, check=False)
        except subprocess.TimeoutExpired as exc:
            raise MusicError("seam scan did not finish within 20 seconds") from exc
        if proc.returncode or not proc.stdout or len(proc.stdout) % (4 * meta.channels):
            raise MusicError("ffmpeg could not decode PCM for the seam scan")
        pcm = array("f")
        pcm.frombytes(proc.stdout)
        if sys.byteorder != "little":
            pcm.byteswap()
        reports.append(_diagnose_pcm(pcm, meta.channels, start, at))

    return {
        "ok": all(report["status"] == "no_quiet_gap" for report in reports),
        "threshold_dbfs": QUIET_DBFS, "active_reference_dbfs": ACTIVE_DBFS,
        "minimum_gap_seconds": MIN_QUIET_S, "window_seconds": HOP_S,
        "radius_seconds": RADIUS_S, "seams": reports,
    }
