import QtQuick
import QtQuick.Layouts

// The card itself, plain QtQuick so that tests/run_tools/test_widget.py can draw it without a desktop. `run` is status.py's output.
Rectangle {
    id: card

    property var run: ({})
    property bool full: false

    readonly property color ink: "#f2f3f5"
    readonly property color muted: "#a9adb5"
    readonly property color line: "#363a42"
    readonly property color blue: "#338ced"
    readonly property color orange: "#e76624"
    readonly property var stateLooks: ({
        training: ["Training", "#0aac23"], stalled: ["Stalled", "#e0a526"], stopped: ["Stopped", "#a9adb5"],
        failed: ["Failed", "#eb6263"], finished: ["Finished", "#0aac23"]
    })
    readonly property var checks: run.checks || []
    readonly property var last: checks.length ? checks[checks.length - 1] : null

    function pct(x) {
        if (x === null || x === undefined) return "–";
        return (x * 100).toFixed(x > 0 && x < 0.00995 ? 1 : 0) + "%";
    }

    width: full ? 420 : 400
    height: body.implicitHeight + 40
    radius: 12
    color: "#1d2026"
    border.width: 1
    border.color: run.state === "failed" ? "#eb6263" : run.state === "stalled" ? "#e0a526" : line

    component T: Text {
        color: card.ink
        font.pixelSize: 14
        lineHeight: 20
        lineHeightMode: Text.FixedHeight
        textFormat: Text.PlainText
    }
    component Section: ColumnLayout {
        property string title
        Layout.fillWidth: true
        spacing: 4
        Rectangle { Layout.fillWidth: true; Layout.bottomMargin: 10; implicitHeight: 1; color: card.line }
        T { text: parent.title; font.weight: Font.Bold; Layout.bottomMargin: 4 }
    }
    component Figure: ColumnLayout {
        property real value
        property string name
        property color mark
        Layout.fillWidth: true
        Layout.preferredWidth: 1
        spacing: 0
        T { text: (parent.value * 100).toFixed(1) + "%"; font.pixelSize: 30; font.weight: Font.Bold; lineHeight: 38; Layout.fillWidth: true }
        RowLayout {
            spacing: 8
            Rectangle { visible: card.full; implicitWidth: 14; implicitHeight: 3; radius: 1.5; color: parent.parent.mark }
            T { text: parent.parent.name; Layout.fillWidth: true }
        }
    }

    ColumnLayout {
        id: body
        x: 20
        y: 20
        width: card.width - 40
        spacing: 18

        // ---- no run, or nothing readable
        T {
            visible: !card.run.run
            Layout.fillWidth: true
            wrapMode: Text.Wrap
            text: card.run.state === "loading" ? "Reading the run" : card.run.state === "none" ? "No training run found"
                : "The run could not be read. " + (card.run.error || "")
        }

        // ---- name and state
        RowLayout {
            visible: !!card.run.run
            Layout.fillWidth: true
            spacing: 10
            T { text: card.run.run || ""; font.pixelSize: 18; font.weight: Font.Bold; lineHeight: 24 }
            T { text: card.run.about || ""; color: card.muted; Layout.fillWidth: true; elide: Text.ElideRight }
            Canvas {
                id: mark
                implicitWidth: 12
                implicitHeight: 12
                property string state_: card.run.state || ""
                onState_Changed: requestPaint()
                onPaint: {
                    const c = getContext("2d");
                    c.reset();
                    c.fillStyle = c.strokeStyle = (card.stateLooks[state_] || ["", "#a9adb5"])[1];
                    c.lineWidth = 2.5;
                    c.lineCap = "round";
                    c.beginPath();
                    if (state_ === "training") { c.arc(6, 6, 5, 0, 7); c.fill(); }
                    else if (state_ === "stopped") { c.fillRect(1, 1, 10, 10); }
                    else if (state_ === "stalled") { c.moveTo(6, 1); c.lineTo(11.5, 11); c.lineTo(0.5, 11); c.fill(); }
                    else if (state_ === "failed") { c.moveTo(2, 2); c.lineTo(10, 10); c.moveTo(10, 2); c.lineTo(2, 10); c.stroke(); }
                    else if (state_ === "finished") { c.moveTo(1.5, 6.5); c.lineTo(4.8, 9.8); c.lineTo(10.5, 2.5); c.stroke(); }
                }
            }
            T { text: (card.stateLooks[card.run.state] || [""])[0]; font.weight: Font.Bold }
        }

        // ---- progress
        ColumnLayout {
            visible: !!card.run.run
            Layout.fillWidth: true
            spacing: 8
            RowLayout {
                T { text: "Update " + card.run.update + " of " + card.run.updates; Layout.fillWidth: true }
                T { text: card.run.left || "" }
            }
            Rectangle {
                Layout.fillWidth: true
                implicitHeight: 6
                radius: 3
                color: card.line
                Rectangle {
                    height: 6
                    radius: 3
                    color: card.ink
                    width: parent.width * Math.min(1, (card.run.update || 0) / (card.run.updates || 1))
                }
            }
            RowLayout {
                T { text: (card.run.elapsed || "") + " elapsed"; color: card.muted; Layout.fillWidth: true }
                T { text: card.run.when || ""; color: card.muted }
            }
        }

        // ---- the alarm
        Rectangle {
            visible: !!card.run.alarm
            Layout.fillWidth: true
            implicitHeight: warn.implicitHeight + 20
            radius: 8
            color: "#43232a"
            Canvas {
                x: 12
                anchors.verticalCenter: parent.verticalCenter
                width: 16
                height: 16
                onPaint: {
                    const c = getContext("2d");
                    c.reset();
                    c.strokeStyle = "#ff9a9a";
                    c.lineWidth = 1.4;
                    c.lineCap = c.lineJoin = "round";
                    c.beginPath();
                    c.moveTo(8, 1.6); c.lineTo(15.2, 14.4); c.lineTo(0.8, 14.4); c.closePath();
                    c.moveTo(8, 6.4); c.lineTo(8, 10); c.moveTo(8, 12); c.lineTo(8, 12.3);
                    c.stroke();
                }
            }
            T {
                id: warn
                x: 38
                y: 10
                width: parent.width - 50
                text: card.run.alarm || ""
                wrapMode: Text.Wrap
                maximumLineCount: 2
                elide: Text.ElideRight
            }
        }

        // ---- the latest check
        T { visible: !!card.run.run && !card.last; text: "No check yet"; color: card.muted }
        ColumnLayout {
            visible: !!card.last
            Layout.fillWidth: true
            spacing: 4
            T {
                text: card.last ? "Latest check, update " + card.last.update + ", against " + card.run.against : ""
                color: card.muted
            }
            T {
                text: card.last && card.last.when ? "Finished " + card.last.when : ""
                color: card.muted
            }
            RowLayout {
                Layout.fillWidth: true
                spacing: 16
                uniformCellSizes: true
                Figure { value: card.last ? card.last.win : 0; name: "Win rate"; mark: card.blue }
                Figure { value: card.last ? card.last.frag : 0; name: "Frag share"; mark: card.orange }
            }
        }

        // ---- the plot
        Canvas {
            id: plot
            visible: card.full && !!card.last
            Layout.fillWidth: true
            implicitHeight: 186
            property var pts: card.checks
            onPtsChanged: requestPaint()
            onVisibleChanged: requestPaint()
            onPaint: {
                const c = getContext("2d");
                c.reset();
                if (!pts.length) return;
                const all = pts.map(p => p.win * 100).concat(pts.map(p => p.frag * 100));
                const lo = Math.min(40, Math.floor(Math.min(...all) / 10) * 10), hi = Math.max(70, Math.ceil(Math.max(...all) / 10) * 10);
                const end = Math.max(1, pts[pts.length - 1].update), step = hi - lo > 40 ? 20 : 10;
                const X = u => 44 + u * (width - 60) / end, Y = v => 144 - (v - lo) * 120 / (hi - lo);
                c.font = "12px sans-serif";
                c.lineWidth = 1;
                const rows = [50];
                for (let v = 50 - step; v >= lo; v -= step) rows.push(v);
                for (let v = 50 + step; v <= hi; v += step) rows.push(v);
                for (const v of rows) {
                    c.strokeStyle = v === 50 ? "#6b717d" : card.line;
                    c.beginPath(); c.moveTo(36, Math.round(Y(v)) + 0.5); c.lineTo(width - 8, Math.round(Y(v)) + 0.5); c.stroke();
                    c.fillStyle = card.muted;
                    c.fillText(v + "%", 0, Y(v) + 4);
                }
                c.textAlign = "center";
                let free = -1;
                for (const p of pts) {               // a number under a check only where it has room
                    if (X(p.update) - 12 < free) continue;
                    c.fillText(p.update, X(p.update), 164);
                    free = X(p.update) + 12;
                }
                c.fillText("Update", (44 + width - 16) / 2, 182);
                for (const s of [["frag", card.orange], ["win", card.blue]]) {
                    c.strokeStyle = s[1];
                    c.lineWidth = 2;
                    c.lineJoin = "round";
                    c.beginPath();
                    pts.forEach((p, i) => i ? c.lineTo(X(p.update), Y(p[s[0]] * 100)) : c.moveTo(X(p.update), Y(p[s[0]] * 100)));
                    c.stroke();
                    for (const p of pts) {
                        c.beginPath();
                        c.arc(X(p.update), Y(p[s[0]] * 100), 4.5, 0, 7);
                        c.fillStyle = s[1];
                        c.fill();
                        c.strokeStyle = card.color;
                        c.stroke();
                    }
                }
            }
        }

        // ---- weapons
        Section {
            visible: card.full && !!card.last
            title: "Weapons"
            Repeater {
                model: [null].concat(card.run.weapons || [])
                RowLayout {
                    id: wrow
                    required property var modelData
                    readonly property var cells: modelData
                        ? [card.pct(modelData.frags), card.pct(modelData.hit), card.pct(modelData.damage), card.pct(modelData.hand)]
                        : ["Frags", "Hit rate", "Damage", "In hand"]
                    spacing: 0
                    T { text: wrow.modelData ? wrow.modelData.name : ""; Layout.fillWidth: true }
                    Repeater {
                        model: wrow.cells
                        T {
                            required property string modelData
                            required property int index
                            text: modelData
                            Layout.preferredWidth: 68
                            horizontalAlignment: Text.AlignRight
                            color: !wrow.modelData ? card.muted : index === 1 && wrow.modelData.few ? "#767c88" : card.ink
                        }
                    }
                }
            }
        }

        // ---- items
        Section {
            visible: card.full && !!card.last
            title: "Share of big items"
            Repeater {
                model: card.run.items || []
                RowLayout {
                    id: irow
                    required property var modelData
                    spacing: 12
                    T { text: irow.modelData.name; Layout.preferredWidth: 96 }
                    Rectangle {
                        Layout.fillWidth: true
                        implicitHeight: 8
                        radius: 2
                        color: card.line
                        Rectangle { width: parent.width * irow.modelData.share; height: 8; radius: 2; color: card.muted }
                        Rectangle { x: parent.width / 2 - 1; y: -3; width: 2; height: 14; color: card.ink }
                    }
                    T { text: card.pct(irow.modelData.share); Layout.preferredWidth: 44; horizontalAlignment: Text.AlignRight }
                }
            }
        }

        // ---- maps
        Section {
            visible: card.full && !!card.last
            title: card.last ? "Wins and losses by map, update " + card.last.update : ""
            GridLayout {
                Layout.fillWidth: true
                flow: GridLayout.TopToBottom
                rows: Math.ceil((card.run.maps || []).length / 2)
                columnSpacing: 32
                rowSpacing: 4
                Repeater {
                    model: card.run.maps || []
                    RowLayout {
                        id: mrow
                        required property var modelData
                        Layout.preferredWidth: 1
                        Layout.fillWidth: true
                        T { text: mrow.modelData.name; Layout.fillWidth: true }
                        T { text: mrow.modelData.won + "-" + mrow.modelData.lost + (mrow.modelData.drawn ? "-" + mrow.modelData.drawn : "") }
                    }
                }
            }
        }
    }
}
