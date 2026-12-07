import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import Quickshell
import Quickshell.Io

ColumnLayout {
    id: panel
    required property string cli
    property alias manifestPath: manifest.text
    property alias mixPath: wav.text
    property alias rateText: rate.text
    property alias leadText: lead.text
    property alias gapText: gap.text
    readonly property bool busy: inspectionActive || process.running
    property bool inspectionActive: false
    property bool timedOut: false
    readonly property bool ready: manifestPath.trim().startsWith("/") && rate.acceptableInput
        && lead.acceptableInput && gap.acceptableInput
    property string operation: ""
    property var report: null
    property string failure: ""
    readonly property string summary: !report ? "" : (operation === "timeline"
        ? report.cue_count + " cues · " + report.duration_frames + " frames · " + report.sample_rate + " Hz"
        : (report.passed ? "Mix QC passed" : "Mix QC found waveform issues")
            + (report.lead_in_is_silent ? "" : " · lead-in is not silent"))
    signal inspectionFinished()

    function focusManifest() {
        manifest.forceActiveFocus(Qt.OtherFocusReason)
    }

    function clearResult() {
        report = null
        failure = ""
    }

    function inspect(kind) {
        if (busy || !ready || (kind !== "timeline" && kind !== "mix-qc")
                || (kind === "mix-qc" && !mixPath.trim().startsWith("/")))
            return
        clearResult()
        operation = kind
        timedOut = false
        inspectionActive = true
        watchdog.restart()
        const args = [cli, "--json", "project", kind, manifestPath.trim()]
        if (kind === "mix-qc")
            args.push(mixPath.trim())
        args.push("--sample-rate", rateText, "--lead-in", leadText, "--gap", gapText)
        process.exec(args)
    }

    function finish() {
        watchdog.stop()
        inspectionActive = false
        inspectionFinished()
    }

    Timer {
        id: watchdog
        interval: 30000
        onTriggered: {
            if (!panel.inspectionActive)
                return
            panel.timedOut = true
            panel.report = null
            panel.failure = "Inspection timed out. Check the path or try the CLI for a large WAV."
            if (process.running) {
                // Kill only our read-only CLI, never the separate generation process.
                process.signal(9)
            } else {
                panel.finish()
            }
        }
    }

    Process {
        id: process
        stdout: StdioCollector { id: result }
        stderr: StdioCollector { id: diagnostics }
        onRunningChanged: {
            if (!running) {
                // Some process launch failures never send an exited signal.
                Qt.callLater(() => {
                    if (panel.inspectionActive && !process.running && !panel.timedOut) {
                        panel.failure = "Could not start the inspection CLI."
                        panel.finish()
                    }
                })
            }
        }
        onExited: (code, status) => {
            if (!panel.inspectionActive)
                return
            if (panel.timedOut) {
                panel.finish()
                return
            }
            let data
            const schema = panel.operation === "timeline" ? "prompt2music.cue-timeline/1"
                : "prompt2music.mix-qc/1"
            try {
                data = JSON.parse(code === 0 ? result.text : diagnostics.text)
            } catch (_) {}
            if (code === 0 && data?.schema === schema && Array.isArray(data.cues)) {
                panel.report = data
            } else {
                panel.failure = data?.error?.message || "Could not read the project result. Check the CLI and paths."
            }
            panel.finish()
        }
    }

    spacing: 10
    Label { text: "Inspect a cue project"; color: "#f1f5ff"; font.pixelSize: 25; font.bold: true }
    Label {
        Layout.fillWidth: true
        text: "Preview the cue grid or check an existing WAV. Neither action opens source audio or starts a job."
        wrapMode: Text.Wrap; color: "#a8b4cd"
    }
    TextField {
        id: manifest
        objectName: "prompt2musicProjectManifest"
        Layout.fillWidth: true
        enabled: !panel.busy
        placeholderText: "/absolute/path/to/project.json"
        Accessible.name: "Project manifest path"
        onTextChanged: panel.clearResult()
    }
    TextField {
        id: wav
        objectName: "prompt2musicProjectWav"
        Layout.fillWidth: true
        enabled: !panel.busy
        placeholderText: "/absolute/path/to/mix.wav (only for QC)"
        Accessible.name: "Existing mix WAV path"
        onTextChanged: panel.clearResult()
    }
    RowLayout {
        enabled: !panel.busy
        Label { text: "Hz"; color: "#a8b4cd" }
        TextField {
            id: rate; text: "48000"; Layout.preferredWidth: 90
            validator: RegularExpressionValidator { regularExpression: /[0-9]{4,6}/ }
            Accessible.name: "Timeline sample rate"
            onTextChanged: panel.clearResult()
        }
        Label { text: "Lead (s)"; color: "#a8b4cd" }
        TextField {
            id: lead; text: "0"; Layout.fillWidth: true
            validator: RegularExpressionValidator { regularExpression: /([0-9]{1,3}([.][0-9]{0,6})?|[.][0-9]{1,6})/ }
            Accessible.name: "Leading silence seconds"
            onTextChanged: panel.clearResult()
        }
        Label { text: "Gap (s)"; color: "#a8b4cd" }
        TextField {
            id: gap; text: "0"; Layout.fillWidth: true
            validator: RegularExpressionValidator { regularExpression: /([0-9]{1,3}([.][0-9]{0,6})?|[.][0-9]{1,6})/ }
            Accessible.name: "Inter-cue gap seconds"
            onTextChanged: panel.clearResult()
        }
    }
    RowLayout {
        Button {
            objectName: "prompt2musicPreviewTimeline"
            text: "Preview timeline"
            enabled: panel.ready && !panel.busy
            onClicked: panel.inspect("timeline")
        }
        Button {
            objectName: "prompt2musicCheckExistingMix"
            text: "Check existing mix"
            enabled: panel.ready && !panel.busy && panel.mixPath.trim().startsWith("/")
            onClicked: panel.inspect("mix-qc")
        }
    }
    Label {
        Layout.fillWidth: true
        wrapMode: Text.Wrap
        textFormat: Text.PlainText
        color: panel.failure ? "#ffb5b5" : "#8ed9f8"
        text: panel.busy ? "Checking…" : panel.failure || panel.summary
    }
    ScrollView {
        Layout.fillWidth: true
        Layout.fillHeight: true
        clip: true
        ListView {
            model: panel.report?.cues ?? []
            delegate: Label {
                required property var modelData
                width: ListView.view.width
                padding: 5
                wrapMode: Text.Wrap
                color: "#f1f5ff"
                text: panel.operation === "timeline"
                    ? "Cue " + modelData.position + "   [" + modelData.timeline_start_frame + ", "
                        + modelData.timeline_end_frame + ")"
                        + (modelData.resample_for_timeline ? " · resample" : "")
                    : "Cue " + modelData.position + " · " + (modelData.digitally_silent
                        ? "silent" : modelData.sample_peak_dbfs + " dBFS sample peak")
                        + " · " + modelData.full_scale_samples + " full-scale samples"
                        + (modelData.gap_after_is_silent ? "" : " · gap is not silent")
            }
        }
    }
}
