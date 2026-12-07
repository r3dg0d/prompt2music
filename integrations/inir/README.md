# Prompt2Music Project inspector for iNiR

This optional card opens a local, read-only project inspector. It has no
model, job, playback, microphone or service controls. Enter an explicit
manifest path to preview the cue timeline, and optionally an existing WAV
to check digital silence and sample peaks against that timeline. It
does not render, autoplay or open the cue sources. Close with Escape;
reopening starts with empty paths.

Build the Nix package for the registered widget assets. To stage the widget
with Home Manager, import Prompt2Music's module and enable only:

```nix
xdg.enable = true;
programs.prompt2music.widget.enable = true;
```

That adds the package and an unforced `inir/widgets/prompt2music` link;
it does not add placements, register a service or alter the shell's updater.
Add the card where wanted via iNiR. Disable the option and switch to remove
the link on the next activation. Quickshell is supplied by the host.

The same package installs `prompt2music-project-panel` to launch only the
inspector without adding a card to iNiR. The packaged QML pins the CLI to
the same build; you can explicitly override it with
`PROMPT2MUSIC_WIDGET_CLI` for testing. The original generation window
still launches from the checkout via `quickshell --path integrations/quickshell`
or the packaged `share/prompt2music/quickshell` directory.
