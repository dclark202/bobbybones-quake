import QtQuick
import QtQuick.Layouts
import org.kde.plasma.components as PlasmaComponents3
import org.kde.plasma.core as PlasmaCore
import org.kde.plasma.plasma5support as Plasma5Support
import org.kde.plasma.plasmoid

// Reads tools/widget/status.py once a minute and shows it. Wide shape: the compact card; tall shape: the full one.
// In a panel: one line of text, the full card on a click.
PlasmoidItem {
    id: root

    property var run: ({ state: "loading" })
    readonly property bool inPanel: Plasmoid.formFactor === PlasmaCore.Types.Horizontal || Plasmoid.formFactor === PlasmaCore.Types.Vertical
    readonly property string command: "sh '" + decodeURIComponent(Qt.resolvedUrl("../code/status.sh").toString().replace("file://", "")) + "'"

    preferredRepresentation: inPanel ? compactRepresentation : fullRepresentation
    Plasmoid.backgroundHints: PlasmaCore.Types.NoBackground
    toolTipMainText: run.run || "Training Run"
    toolTipSubText: run.when || ""

    Plasma5Support.DataSource {
        id: source
        engine: "executable"
        onNewData: (name, data) => {
            disconnectSource(name);
            try {
                root.run = JSON.parse(data.stdout);
            } catch (e) {
                root.run = { state: "unreadable", error: String(data.stderr).trim().split("\n").pop() };
            }
        }
    }
    Timer {
        interval: 60000
        running: true
        repeat: true
        triggeredOnStart: true
        onTriggered: source.connectSource(root.command)
    }

    compactRepresentation: MouseArea {
        Layout.minimumWidth: label.implicitWidth + 12
        onClicked: root.expanded = !root.expanded
        PlasmaComponents3.Label {
            id: label
            anchors.centerIn: parent
            readonly property var last: (root.run.checks || []).slice(-1)[0]
            text: !root.run.run ? "No run"
                : (root.run.state === "training" ? "" : root.run.state + " ") + root.run.update + "/" + root.run.updates
                  + (last ? "  " + (last.win * 100).toFixed(1) + "%" : "")
            color: root.run.alarm || root.run.state === "failed" ? "#eb6263" : palette.windowText
        }
    }

    fullRepresentation: Item {
        id: face
        readonly property bool full: root.inPanel || height > width * 1.25
        Layout.minimumWidth: root.inPanel ? 420 : 240
        Layout.minimumHeight: root.inPanel ? 904 : 140
        Layout.preferredWidth: root.inPanel ? 420 : 400
        Layout.preferredHeight: root.inPanel ? 904 : 246
        RunCard {
            run: root.run
            full: face.full
            transformOrigin: Item.TopLeft
            scale: Math.min(face.width / width, face.height / height)
        }
    }
}
