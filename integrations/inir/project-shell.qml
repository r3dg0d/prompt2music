import QtQuick
import Quickshell
import "widget" as Project

ShellRoot {
    Project.ProjectWindow {
        onClosing: Qt.quit()
    }
}
