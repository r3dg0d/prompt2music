import QtQuick

StatusPill {
    id: face
    objectName: "prompt2musicProjectFace"
    property string iiSlot: ""
    property string irisSlot: ""
    property var targetScreen
    readonly property alias inspector: popup.item

    text: qsTr("Prompt2Music · Project inspector")
    statusHelp: qsTr("Open the read-only timeline and mix checker. Does not start any job.")
    onClicked: {
        if (popup.active) {
            popup.item.requestActivate()
        } else {
            popup.active = true
        }
    }

    Loader {
        id: popup
        active: false
        sourceComponent: Component {
            ProjectWindow {
                onClosing: Qt.callLater(() => { popup.active = false })
            }
        }
    }
}
