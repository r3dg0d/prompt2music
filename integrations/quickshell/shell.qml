import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import Quickshell
import Quickshell.Io

ShellRoot {
    FloatingWindow {
        id: root
        title: "Prompt2Music"
        implicitWidth: 600
        implicitHeight: 555
        color: "#11151f"
        readonly property string cli: Quickshell.env("PROMPT2MUSIC_WIDGET_CLI") || "prompt2music"
        property string jobId: ""
        property var job: null
        property string error: ""
        property string action: ""
        readonly property bool active: !!job && ["queued", "loading", "running", "processing"].includes(job.status)
        readonly property string output: job?.result?.outputs?.[0]?.path ?? ""

        function run(kind, args) {
            if (proc.running)
                return
            action = kind
            proc.exec([cli, "--json"].concat(args))
        }

        function generate() {
            const args = ["generate", "--background", "--model=" + model.text.trim(),
                "--duration=" + duration.value, "--prompt=" + prompt.text.trim(),
                "--quality=" + quality.currentText, "--seed=" + seed.text.trim()]
            if (bpm.text.trim() !== "")
                args.push("--bpm=" + bpm.text.trim())
            if (key.text.trim() !== "")
                args.push("--key=" + key.text.trim())
            root.run("generate", args)
        }

        Process {
            id: proc
            stdout: StdioCollector { id: result }
            stderr: StdioCollector { id: diagnostics }
            onExited: (code, status) => {
                let data
                try { data = JSON.parse(result.text) } catch (_) {}
                if (code !== 0 || !data) {
                    root.error = data?.error?.message || diagnostics.text.trim()
                            || "Prompt2Music returned no job data. Check the executable and try again."
                    return
                }
                root.error = ""
                if (root.action === "generate")
                    root.jobId = data.job_id
                root.job = data
                if (root.action === "cancel" && data.status === "completed")
                    Qt.callLater(() => root.run("status", ["jobs", "status", root.jobId]))
            }
            onStarted: root.error = ""
        }

        Timer {
            interval: 800
            running: root.jobId !== "" && root.active && root.error === ""
            repeat: true
            onTriggered: root.run("status", ["jobs", "status", root.jobId])
        }

        ColumnLayout {
            anchors.fill: parent
            anchors.margins: 26
            spacing: 12
            TabBar {
                id: tabs
                Layout.fillWidth: true
                TabButton { text: "Create" }
                TabButton { text: "Project" }
            }
            StackLayout {
                Layout.fillWidth: true
                Layout.fillHeight: true
                currentIndex: tabs.currentIndex
                ColumnLayout {
                    spacing: 12
                    Label { text: "PROMPT2MUSIC  /  LOCAL AUDIO"; color: "#8ed9f8"; font.letterSpacing: 2 }
                    Label { text: "Create a track"; color: "#f1f5ff"; font.pixelSize: 30; font.bold: true }
                    Label { text: "Describe the sound, instruments and mood."; color: "#a8b4cd" }

                    ScrollView {
                        Layout.fillWidth: true
                        Layout.fillHeight: true
                        TextArea {
                            id: prompt
                            placeholderText: "Late-night synthwave with warm pads and a muted bassline"
                            wrapMode: TextEdit.Wrap
                        }
                    }

                    RowLayout {
                        Layout.fillWidth: true
                        Label { text: "Model"; color: "#a8b4cd" }
                        TextField { id: model; text: "auto"; Layout.fillWidth: true }
                        Label { text: "Seconds"; color: "#a8b4cd" }
                        SpinBox { id: duration; from: 1; to: 120; value: 10; editable: true }
                    }

                    RowLayout {
                        Layout.fillWidth: true
                        Label { text: "Quality"; color: "#a8b4cd" }
                        ComboBox { id: quality; model: ["fast", "balanced", "best"]; currentIndex: 1 }
                        TextField {
                            id: seed
                            text: "-1"
                            placeholderText: "Seed"
                            validator: IntValidator { bottom: -1 }
                            Layout.fillWidth: true
                        }
                        TextField {
                            id: bpm
                            placeholderText: "BPM"
                            validator: IntValidator { bottom: 20; top: 400 }
                            Layout.fillWidth: true
                        }
                        TextField { id: key; placeholderText: "Key"; Layout.fillWidth: true }
                    }

                    RowLayout {
                        Button {
                            text: "Generate"
                            enabled: !proc.running && !root.active && prompt.text.trim() !== ""
                                && model.text.trim() !== "" && seed.acceptableInput
                                && (bpm.text.trim() === "" || bpm.acceptableInput)
                            onClicked: root.generate()
                        }
                        Button {
                            text: root.job?.cancel_requested ? "Cancelling…" : "Cancel job"
                            enabled: !proc.running && root.active && !root.job?.cancel_requested
                            onClicked: root.run("cancel", ["jobs", "cancel", root.jobId])
                        }
                        Button {
                            text: "Refresh"
                            enabled: !proc.running && root.jobId !== ""
                            onClicked: root.run("status", ["jobs", "status", root.jobId])
                        }
                        Button {
                            text: "Open audio"
                            enabled: root.output.startsWith("/")
                            onClicked: Qt.openUrlExternally("file://" + root.output.split("/").map(encodeURIComponent).join("/"))
                        }
                    }
                    ProgressBar {
                        Layout.fillWidth: true
                        value: root.job?.progress ?? 0
                        indeterminate: root.active && root.job?.progress == null
                    }
                    Label {
                        Layout.fillWidth: true
                        elide: Text.ElideMiddle
                        color: "#8ed9f8"
                        text: root.output || (root.job ? root.job.status + (root.job.model ? " · " + root.job.model : "")
                            + (root.job.message ? ": " + root.job.message : "") : "Ready")
                    }
                    Label {
                        Layout.fillWidth: true
                        wrapMode: Text.Wrap
                        color: "#ffb5b5"
                        visible: text.length > 0
                        text: root.error || root.job?.error?.message ||
                            (root.job?.result?.outputs?.[0]?.validation?.seam_checks?.ok === false
                                ? "Seam check needs listening review. The audio was kept." : "")
                    }
                }
                ProjectPanel { id: projectPanel; cli: root.cli }
            }
        }
    }
}
