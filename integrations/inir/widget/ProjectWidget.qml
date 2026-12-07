import qs.modules.shared.background.widgets

AbstractBackgroundWidget {
    configEntryName: "custom.prompt2music"
    implicitWidth: 270
    implicitHeight: 56

    ProjectCard {
        anchors.centerIn: parent
        width: Math.min(implicitWidth, parent.width)
    }
}
