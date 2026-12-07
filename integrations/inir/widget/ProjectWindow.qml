import QtQuick
import QtQuick.Controls
import Quickshell

ApplicationWindow {
    id: window
    title: qsTr("Prompt2Music · Project inspector")
    width: 560
    height: 485
    minimumWidth: 410
    minimumHeight: 350
    color: "#11151f"
    visible: true
    readonly property alias panel: projectPanel

    Shortcut {
        sequence: "Escape"
        context: Qt.WindowShortcut
        onActivated: window.close()
    }
    ProjectPanel {
        id: projectPanel
        anchors.fill: parent
        anchors.margins: 18
        cli: Quickshell.env("PROMPT2MUSIC_WIDGET_CLI") || "prompt2music"
    }
    Component.onCompleted: Qt.callLater(() => projectPanel.focusManifest())
}
