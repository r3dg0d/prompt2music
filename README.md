# prompt2music

**Your words. Your music. Your hardware.**

prompt2music turns natural-language prompts and lyrics into music on your own
machine, using open-weight models. It is a polished CLI (`prompt2music`,
alias `aimusic`) and an MCP server (`prompt2music-mcp`, alias `aimusic-mcp`)
that lets coding agents such as Claude Code, OpenCode, Cursor and VS Code
generate, edit and manage music. No cloud inference APIs are used.

> prompt2music is also shipped inside [ai-media-cli](https://github.com/r3dg0d/ai-media-cli)
> as `ai-media music`. Both use the same XDG locations, so models, config, jobs
> and the library are shared between the two installs.

## Quick start

```bash
git clone https://github.com/r3dg0d/prompt2music.git
cd prompt2music
uv sync --extra mcp                      # CLI + MCP server; no torch here
uv run prompt2music doctor

prompt2music models available            # tasks, sizes, licences
prompt2music backends install ace-step --yes   # isolated venv for the model family
prompt2music models download ace-step-1.5      # shows size + licence, verifies every file
prompt2music generate "Beautiful ambient piano with soft strings" \
  --model ace-step-1.5 --duration 20 --output test.wav
```

As a tool: `uv tool install "prompt2music[mcp] @ git+https://github.com/r3dg0d/prompt2music"`.
FFmpeg must be on `PATH`. NixOS: `nix run github:r3dg0d/prompt2music -- doctor`,
or use the Home Manager module (see [docs/nixos.md](docs/nixos.md)).

## Models

| Model | Tasks | Vocals | Weights licence |
| ----- | ----- | ------ | --------------- |
| ACE-Step 1.5 (+ XL turbo) | text-to-music, song, edit, inpaint | yes | MIT |
| Stable Audio 3 Small-Music / Medium | text-to-music, edit, inpaint, continue | no | Stability AI Community (gated, conditional commercial) |
| MusicGen small / medium / large / melody | text-to-music, continue, melody | no | CC-BY-NC-4.0 (non-commercial) |
| HeartMuLa oss-3B | song | yes | Apache-2.0 |
| YuE2 3B | song (24 GB GPU) | yes | CC-BY-NC-4.0 (non-commercial) |
| Demucs (htdemucs, htdemucs_ft, htdemucs_6s, mdx_extra) | stem separation | — | MIT |

The application code is MIT. Model weights have their own licences, which are
shown before every download and recorded with your acceptance. Unsupported
operations are refused rather than approximated (for example, ACE-Step has no
upstream continuation mode, so `continue` won't use it). See
[docs/models.md](docs/models.md) for capabilities, hardware needs and
**verification status**: MusicGen and Demucs run against the real upstream
code in CI with tiny random-weight checkpoints. Separately, a pinned
[MusicGen Small checkpoint](https://huggingface.co/facebook/musicgen-small/tree/4c8334b02c6ec4e8664a91979669a501ec497792)
passed a real-weight, offline text-to-music smoke test on an RTX 4090 with
PyTorch 2.8 (CUDA 12.8), Transformers 4.57.6 and FP16. That test does not
cover real-weight continuation or other MusicGen checkpoints. ACE-Step,
Stable Audio 3, HeartMuLa and YuE2 follow upstream's documented API but have
not yet been run on real weights.

## Features

* **Generation**: `generate`, `song` (structured lyrics), `continue` (native
  audio conditioning, with modes such as intensify / transition / outro),
  `edit`, `inpaint`, presets, batch, seeds, `--model auto` selection based on
  task, installed models, VRAM, licence policy and quality preference.
* **Models**: Hugging Face downloader with exact-size plans, licence
  acceptance, revision pinning, resumable staging, sha256 / git-blob
  verification and atomic installs; `verify`, `update`, `import`, `remove`,
  `cache`.
* **Backends** run in isolated per-family venvs (upstream stacks conflict)
  through a worker process, with cooperative cancellation and forced stop as
  a fallback.
* **Jobs**: SQLite queue plus a detached daemon that keeps the last model warm,
  survives the CLI exiting, and can run as a systemd user service.
* **Audio toolkit** (FFmpeg): info, validate, convert (wav/flac/mp3/ogg/opus),
  peak/loudness normalise, trim, fade, loop, mix, duck, crossfade, fit,
  waveform, spectrogram, tags. `soundtrack --video` scores a video.
* **Stems** with Demucs; **prompt enhancement** (rule-based, optional local
  LLM); **lyrics** templates, validation and LLM drafting.
* **GPU**: device/precision planning, VRAM budget (`--vram-limit 20G`, desktop
  headroom), cross-process GPU lock, OOM handling, measured `benchmark` (RTF =
  generation_seconds / audio_seconds).
* **Library**: every track gets a JSON sidecar and SQLite entry (prompt, model
  revision, seed, parameters, post-processing) for search, export and
  reproduction.

## MCP

```bash
claude mcp add prompt2music -- prompt2music-mcp
prompt2music mcp config --client opencode|cursor|vscode
```

There are 30 tools (generate / song / continue / edit / inpaint, models, audio,
stems, system, jobs). Long operations return a `job_id` to poll, and results
are file paths and `file://` URIs. Inputs are untrusted: paths are confined to
configured directories (with symlink protection), downloads and deletion are
off by default, quotas and size limits apply, and calls are audited. stdio is
the default; HTTP binds to localhost and needs a bearer token anywhere else.
See [docs/mcp.md](docs/mcp.md).

## Documentation

[Installation](docs/installation.md) · [Models](docs/models.md) ·
[Commands](docs/commands.md) · [MCP](docs/mcp.md) · [NixOS](docs/nixos.md) ·
[Performance](docs/optimization.md) · [Troubleshooting](docs/troubleshooting.md) ·
[Architecture](docs/README.md)

## Development

```bash
uv sync --extra dev --extra mcp
uv run ruff check src tests && uv run mypy && uv run pytest
uv run pytest -m "gpu and network" tests/test_gpu_acceptance.py   # real weights, GPU
```

## Roadmap

1. Run the GPU acceptance tests and benchmarks on an RTX 4090; publish measured numbers.
2. ACE-Step base-model tasks (lego / extract / complete), YuE2 cover and score editing.
3. Benchmark-driven optimisations (torch.compile, quantisation presets), PyPI release.

## License

MIT for this code; see [LICENSE](LICENSE). Model weights are licensed
separately (see above and [docs/models.md](docs/models.md)).

### Render a project as a single WAV

```sh
prompt2music project mix PROJECT.json --sample-rate 48000 --lead-in .125 --gap .0625 -o preview.wav
```

This reapplies the saved edits in order on the same sample grid as
`project timeline` and writes 24-bit stereo PCM. Mono is copied to both
channels; cues are resampled only when needed. Lead-in and inter-cue gaps are
digital silence. A final cue sample may be trimmed or repeated by one frame to
align the boundary. Source hashes are verified and the output never overwrites
an existing file. Output is limited to 2 GiB; cues too short for the resampler
fail without publishing. This offline preview does not play audio, layer cues,
crossfade, master, or create a DAW session.

Check an exported mix offline using the same timeline flags:

```sh
prompt2music --json project mix-qc PROJECT.json preview.wav --sample-rate 48000 \
  --lead-in .125 --gap .0625 --strict
```

QC checks PCM format and frame count, then reads the waveform for digitally
silent lead-in and gaps, silent cues, sample peaks and full-scale samples.
With `--strict`, waveform failures return a nonzero exit status and keep
the report. Invalid or truncated files fail regardless. The check never
opens cue sources. A full-scale sample can have causes other than clipping.

Add `--loudness` to measure the verified WAV with FFmpeg's EBU R128
analysis. The report adds whole-mix integrated loudness (LUFS), true
peak (dBTP), and loudness range (LU). Unmeasurable values are reported
as `null`, including loudness range for mixes under three seconds.
Loudness values are informational and
leave the `--strict` waveform checks as before. Analysis reads the
selected WAV locally and leaves it unchanged.

To move a cue arrangement to a DAW without manually placing every cue:

```sh
prompt2music project stems PROJECT.json --sample-rate 48000 --lead-in .125 --gap .0625 -o tracks.zip
```

Extract the ZIP, set the DAW to the selected rate, and import each WAV onto
its own track at project zero. Each stem has its own leading digital silence
and stops at that cue's end. The technical manifest records sample offsets
and WAV hashes, not paths, prompts or source IDs. The export is separate
from the mix and never overwrites an existing file. Padded PCM is capped at
1 GiB across the ZIP. This does not create a native DAW session or layer
cues; disable auto-stretch or tempo matching if your DAW enables it.

Edit a cue without touching the original project or audio:

```sh
prompt2music project trim PROJECT.json 2 --start-frame 1200 --end-frame 8400 \
  --fade-in-frames 480 --fade-out-frames 960 -o revised.json
```

Cue positions start at 1. Trim offsets are relative to the selected cue on
its own source sample grid, not the project's output rate. The start is
inclusive and the end exclusive; omitted bounds keep the corresponding
edge. Omitted fades keep their lengths and are reapplied at the new edges.
Set a fade to 0 to remove it. Fades must fit the result; the existing
sample-peak target, if any, is reapplied to the new selection. The command
verifies sources and saves a separate, no-overwrite project. Trimming
cannot extend a cue or insert a gap; later cues shift on the timeline.

Split an existing cue so either side can be edited independently:

```sh
prompt2music project split PROJECT.json 2 --at-frame 1200 -o split.json
```

The cut is relative to cue 2 on its source sample grid. Both halves keep
the source binding; existing outer fades are preserved and no new fade
is added at the cut. The cut must be strictly inside the cue and between
its outer fades. Peak-normalized cues are rejected because normalizing
the two halves independently would change their gain. The new plan
participates in the normal timeline, cue export, mix, stems and QC flow.
At the source rate with no gap, the cut itself adds or removes no
samples; resampling the halves independently can change samples near
the cut. An export's global gap applies to the two halves as separate
cues. The old plan and original audio remain unchanged.

Save an exact lead-in or inter-cue gap without repeating it on every export:

```sh
prompt2music project space PROJECT.json 2 --gap-frames 2400 --gap-rate 48000 -o spaced.json
prompt2music project space spaced.json 2 --clear -o restored-default.json
```

Cue numbers start at 1, and the gap comes immediately before the selected
cue (before cue 1 it serves as lead-in). A saved gap overrides `--lead-in`
or `--gap` just at that cue; zero is an explicit override, while `--clear`
restores the default. The exact frame/rate ratio is retained when exporting
at another rate. Timeline, mix, stems, and QC honor these offsets; the raw
cue archive still exports unplaced source-rate clips. A saved gap follows
its cue when reordered or duplicated, survives trimming, and stays with
the first half after a split (the second half uses the export default).
Only sequential silence is supported: no overlap or fixed wall-clock
placement. Plans with saved gaps use a new schema; older plans remain valid.

For background generation, a cancellation accepted during processing keeps
generated audio, sidecars, and library entries unpublished. The daemon
finishes an in-progress local processing step before deleting staged files.
During the final publish transaction, completion and cancellation are
serialized: a cancellation arriving after publication starts returns the
completed job if publishing succeeds. Publish destinations must support
hard links. This protects normal cancellation and handled write failures,
not abrupt power loss or an uncatchable process kill during publication.

Before handing off a stem ZIP, verify the package without extracting it or
opening a music library:

```sh
prompt2music --json project verify-stems tracks.zip
prompt2music --json project verify-stems tracks.zip --sha256 TRUSTED_ZIP_DIGEST
```

The command checks the native aligned-stem format, exact sample positions,
WAV headers, leading digital silence, and per-track hashes. It accepts
only the ordinary uncompressed ZIP produced by `project stems`. Internal
hashes catch mismatches but do not identify the sender; compare the optional
whole-ZIP SHA-256 against a value obtained separately if that matters.

For a portable handoff on Linux, unpack a verified archive to a new
directory under an existing parent:

```sh
prompt2music project unpack-stems tracks.zip --sha256 TRUSTED_ZIP_DIGEST -o ./handoff
```

Use a ZIP SHA-256 saved separately by the sender, not a value supplied by
the same untrusted archive. The WAVs and original `manifest.json` become
visible together only after verification; existing paths are never
replaced. Import the stereo 24-bit PCM WAVs into tracks starting at project
frame zero at the manifest's sample rate. The manifest records exact cue
start/end frames and timeline length. This does not create or test a
DAW-specific project, and the hashes do not authenticate the sender.
An uncatchable kill may leave private staging data.


Stem separation now validates and prepares all returned tracks before
publishing. On a normal cancellation, conversion error, or output conflict
it leaves no partial completed set and does not replace existing files.
A finished batch is committed together with the job result; a stop after
that boundary is too late. Output requires a filesystem supporting hard
links. This does not guarantee batch recovery after power loss or SIGKILL.

To make a quieter sequential preview without boosting quiet cues, use a
measured sample-peak ceiling on the final mix:

```sh
prompt2music --json project mix PROJECT.json --peak-ceiling-dbfs -3 -o headroom.wav
```

This measures the already resampled mix, reduces all cues by the same gain
only if needed, and verifies peak, duration, and exact lead/gap silence
before publishing. JSON reports the before/after dBFS, gain and full-scale
sample count in the pre-attenuation mix. Without the flag the original mix
behavior is unchanged. This is not mastering, loudness normalization,
true-peak limiting, or repair of any clipping already present.
