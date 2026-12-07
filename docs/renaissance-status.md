# Project Renaissance: Prompt2Music

## Baseline and first fix

The initial release reported discoverable but unimportable backend dependencies
as ready. A failed probe could also be classified as ready if it emitted JSON
before exiting. Four new regression cases reproduced these problems, including
an unnecessary PyTorch import by the dependency-free tone backend. The probe now
imports required modules in the selected backend interpreter, distinguishes them
from broken transitive imports, checks the process exit status, and reports
actionable details in diagnostics.

## Verification

- Offline suite: 227 passed, 4 skipped, 4 deselected.
- CLI: a deliberately broken dependency is reported not ready with its error.
- CLI: diagnostic tone output opens in ffprobe as a one-second PCM WAV. This
  exercises the output path, not music-model inference.
- No music weights or backend environments were found in the workstation's
  default Prompt2Music locations. Real model generation, performance and VRAM
  benchmarks remain unverified. No model weights were downloaded.

## Next action

Evaluate a single model against its verified upstream weights and license,
install it in its own backend environment, and run a reproducible end-to-end
generation, cancellation and resource-usage check before changing defaults.

## MusicGen Small acceptance and optional Quickshell window

Model: `facebook/musicgen-small` at `4c8334b02c6ec4e8664a91979669a501ec497792`
(CC BY-NC 4.0 weights, not bundled).
Pinned test target: CPython 3.13.18/Linux x86-64, CUDA 12.8 PyTorch
2.8.0+cu128, Transformers 4.57.6. Package versions are in
`requirements/musicgen-cu128-linux-x86_64-py313.txt`. This version pin is
specific to the acceptance host; it does not replace the default installer.
To rebuild only the backend environment (a separate, multi-GB operation):

```sh
uv venv --python 3.13.18 /path/to/musicgen-venv
uv pip install --python /path/to/musicgen-venv/bin/python \
  --extra-index-url https://download.pytorch.org/whl/cu128 \
  -r requirements/musicgen-cu128-linux-x86_64-py313.txt
```

Point `PROMPT2MUSIC_PYTHON_MUSICGEN` at that Python. On NixOS, if dynamic
loader resolution fails, use the compatible NVIDIA driver's direct library
directory via `PROMPT2MUSIC_CUDA_DRIVER_LIB_DIR` and the isolated runtime's
usual C++ runtime configuration. Do not substitute a different driver build
for the one in use. Model weights are separate from the runtime: this
environment does not download or grant rights to them.

A follow-up acceptance run reproduced and fixed a real CUDA FP16
continuation failure: Encodec received float32 audio despite FP16 encoder
weights. On the RTX 4090, the existing 12-second clip conditioned a new,
validated 2-second, mono, 32 kHz WAV. Generation took 0.915 s with peak
PyTorch allocation 1373.2 MiB (1396 MiB reserved). A running background
job was cancelled without leaving its target WAV; the next 2-second job
reused the worker and completed successfully. Idle unload then removed the
worker PID, which was using 1690 MiB according to NVIDIA SMI, and the test
daemon was stopped. These measurements are not
a guarantee of speed or VRAM for longer or differently configured jobs.

The standalone [Quickshell panel](../integrations/quickshell/README.md) is
opt-in and loads independently of iNiR. It does not modify installed
desktop configuration. An offscreen Quickshell smoke test submitted a literal
prompt to the real CLI, waited for the background tone job, and reported its
validated 1-second WAV. This was not a native desktop click or playback test.
ACE-Step and other models are outside this run.

### Follow-up: long-form MusicGen stitching

A bounded RTX 4090 run produced 32.000 seconds with a real 30-second
window crossing (8.582 s generation, 22.018 s CLI wall, 1722.1 MiB peak
allocated). It did not demonstrate a seamless track: the waveform envelope
dipped below -55 dBFS for about 1.1 seconds around the crossover before an
abrupt recovery, despite no conspicuous individual sample jump at the
50 ms blend. The CPU-only follow-up verified exact sample accounting for
valid decoder windows and that a quiet boundary is not concealed. It fixed
unusable overlap in very short input and silent length drift from an
underfilled decoder window. Those two cases do not explain the full-length
32-second output, and no speculative quality correction was made.
