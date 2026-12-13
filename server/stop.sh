#!/bin/bash
# Stops one local server container that this repository's start started; keeps it (docker start <name> brings it back).
#   bash server/stop.sh <container>
# How it knows the container is one it may stop: server/container_marks.sh started_here (the label qlbot2.start=server/start.sh that
# server/start.sh puts on every container it starts, or for a container from before that label the environment the start scripts set).
# It refuses any other name, a container of the public server (DUEL_PUBLIC=1: PUBLIC=1 starts), and it never removes a container or
# an image. Then it says whether a helper of the old start (helpers_30d.py: the mind view and the games site, which end by themselves ten
# minutes after their container stops) is still running; server/start.sh has started none since 2026-12-10 (WORKLOG W-112). It stops
# no process.
set -e
export MSYS_NO_PATHCONV=1
cd "$(dirname "$0")/.."
. server/container_marks.sh
NAME="$1"
[ -n "$NAME" ] || { echo "usage: bash server/stop.sh <container>"; exit 1; }
docker container inspect "$NAME" >/dev/null 2>&1 || { echo "REFUSED: no container $NAME"; exit 1; }
HOW="$(started_here "$NAME")" || { echo "REFUSED: $NAME was not started by this repository's server/start.sh (no label qlbot2.start, no BOBBY_SAVE/BOBBY_RUN on a qlbot image)"; exit 1; }
[ "$(env_of "$NAME" DUEL_PUBLIC)" != "1" ] || { echo "REFUSED: $NAME is a public server's container (DUEL_PUBLIC=1)"; exit 1; }
echo "$NAME: started by this repository's start ($HOW); image $(docker inspect -f '{{.Config.Image}}' "$NAME")"
if [ "$(docker inspect -f '{{.State.Running}}' "$NAME")" = "true" ]; then
    docker stop -t 20 "$NAME" >/dev/null
    [ "$(docker inspect -f '{{.State.Running}}' "$NAME")" = "false" ] || { echo "NOT STOPPED: $NAME still runs"; exit 1; }
    echo "stopped $NAME (kept: docker start $NAME brings it back)"
else
    echo "$NAME was not running (kept as it is)"
fi
if command -v powershell >/dev/null 2>&1; then
    H="$(powershell -NoProfile -NonInteractive -Command "Get-CimInstance Win32_Process | Where-Object { \$_.CommandLine -match 'helpers(_30d)?\.py|mind_view\.py|local_games\.py' } | ForEach-Object { '{0} {1}' -f \$_.ProcessId, \$_.CommandLine.Substring(0, [Math]::Min(160, \$_.CommandLine.Length)) }" | tr -d '\r')"
    if [ -n "$H" ]; then
        echo "helpers still running (they end by themselves ten minutes after their container stops; nothing stopped here):"
        echo "$H" | sed 's/^/   /'
    else
        echo "helpers: none running"
    fi
else
    H="$(pgrep -af 'python.*(helpers(_30d)?|mind_view|local_games)\.py' | cut -c1-170 || true)"
    if [ -n "$H" ]; then
        echo "helpers still running (they end by themselves ten minutes after their container stops; nothing stopped here):"
        echo "$H" | sed 's/^/   /'
    else
        echo "helpers: none running"
    fi
fi
