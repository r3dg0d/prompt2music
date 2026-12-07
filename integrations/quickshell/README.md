# Prompt2Music Quickshell panel

Launch this optional, standalone window from a terminal in your iNiR session:

```sh
quickshell --no-duplicate --path integrations/quickshell
```

The panel is not registered with iNiR, so launching it does not mutate or
reload your desktop configuration. For a checkout or wrapper, point
`PROMPT2MUSIC_WIDGET_CLI` at the absolute executable path before launching:

```sh
PROMPT2MUSIC_WIDGET_CLI="$PWD/.venv/bin/prompt2music" \
  quickshell --no-duplicate --path "$PWD/integrations/quickshell"
```

Set the model ID or leave it at `auto`, add a prompt, choose a duration, and
select **Generate**. The optional fields expose generation seed, automatic
model quality preference, BPM and key. The panel uses the CLI's background job API and shows the
latest job it submitted. Use **Cancel job** to request cancellation. When
finished, **Open audio** delegates playback to your default player. The panel
does not install models, and closing it does not cancel a job. To recover jobs
after closing, use `prompt2music jobs list` and `prompt2music jobs result ID`.

## Inspect a project without playing or rendering audio

Select the **Project** tab, enter the absolute path to an existing project
manifest, and set the timeline rate and optional lead/gap. **Preview
timeline** lists each cue's half-open range in sample frames. **Check
existing mix** needs the absolute path to a previously exported WAV and
the same timeline settings used to export it. It reports digital silence,
sample peaks and full-scale sample counts without opening the recipe's
source audio, starting a generation job, playing audio, or writing output.
A QC warning is not a loudness or clipping diagnosis.

An inspection times out after 30 seconds and leaves the Create tab’s job
untouched. For a large WAV that needs longer, use the CLI directly.
