#!/bin/bash
# The local play-test server of 3.0d's end (WORKLOG W-081; docs/runs/3.0d/server/SERVER.md). Local and unlisted, no password.
#   bash server/start_30d.sh [map]
# Builds the image qlbot:30d-<this repository's commit> (server/Dockerfile.30d) if it is not there, starts the container, and starts the
# mind view and the games site hidden (server/helpers_30d.py, which ends them when the container has been down for ten minutes).
# It refuses when the code the image is built from has changes not committed (the tag names the commit), when the container exists
# (look at it first: docker start <name> brings a stopped one back), or when another container holds the port. It never stops anything.
# Options: NAME (qlduel_v30d), PORT (27970), DATA (data/duellive_v30d), SAVE (data/runs/duel_gru_3_0d/policy.pt), MIND_PORT (8765),
# GAMES_PORT (8766: the next free pair from there), NO_HELPERS=1, HELPERS_ONLY=1 (the helpers alone, for a running container), DUEL_OPP=bot (the game's own bot when nobody is on), DUEL_BOT_SKILL (5),
# BOBBY_RECORD=1 (the brain records every frame: server/check_inputs_30d.py), RM=1 (a check's container: gone when stopped), HOSTNAME_QL.
set -e
export MSYS_NO_PATHCONV=1
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"
MAP="${1:-${MAP:-bloodrun}}"
NAME="${NAME:-qlduel_v30d}"; PORT="${PORT:-27970}"; DATA="${DATA:-data/duellive_v30d}"; SAVE="${SAVE:-data/runs/duel_gru_3_0d/policy.pt}"
PY="${PY:-$USERPROFILE/anaconda3/python.exe}"
[ -f "$SAVE" ] || { echo "REFUSED: no save at $SAVE"; exit 1; }
start_helpers() {                                             # (the mind view and the games site, hidden; they end with the container)
    free_port() { p=$1; while netstat -an | grep -qE "[:.]$p +.*LISTENING"; do p=$((p + 2)); done; echo "$p"; }
    MV=$(free_port "${MIND_PORT:-8765}"); LG=$(free_port "${GAMES_PORT:-8766}")
    PYW="$(cygpath -w "$(dirname "$PY")")\\pythonw.exe"
    powershell -NoProfile -Command "Start-Process '$PYW' -ArgumentList 'server\\helpers_30d.py','--container','$NAME','--data','$(cygpath -w "$DATA")','--mind-port','$MV','--games-port','$LG' -WindowStyle Hidden -WorkingDirectory '$(pwd -W)'" </dev/null >/dev/null 2>&1
    echo "mind view http://localhost:$MV/  games site http://localhost:$LG/history/ (server/helpers_30d.py; they end ten minutes after the container stops)"
}
if [ -n "$HELPERS_ONLY" ]; then                               # HELPERS_ONLY=1: the helpers alone, for a container brought back by docker start
    [ "$(docker inspect -f '{{.State.Running}}' "$NAME" 2>/dev/null)" = "true" ] || { echo "REFUSED: container $NAME is not running"; exit 1; }
    start_helpers
    exit 0
fi
DIRTY="$(git status --porcelain -- game settings teacher checks runtime server)"
[ -z "$DIRTY" ] || [ -n "$BUILD_DIRTY" ] || { echo "REFUSED: changes not committed in the image's code:"; echo "$DIRTY"; exit 1; }
IMAGE="${IMAGE:-qlbot:30d-$(git rev-parse --short HEAD)}"
[ -z "$(docker ps -aq -f "name=^${NAME}$")" ] || { echo "REFUSED: container $NAME exists; look at it first (docker start $NAME brings it back)"; exit 1; }
BUSY="$(docker ps --format '{{.Names}} {{.Ports}}' | grep ":$PORT->" || true)"
[ -z "$BUSY" ] || { echo "REFUSED: port $PORT is held by: $BUSY"; exit 1; }
if ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
    echo "building $IMAGE"
    docker build -f server/Dockerfile.30d -t "$IMAGE" . 2>&1 | tail -3
fi
mkdir -p "$DATA"
LOG0="$(cat "$DATA/duelbot.log" 2>/dev/null | wc -l)"
RW="$(pwd -W)"
QLX_OWNER=""                                                  # (the owner's Steam id: his file outside git, never in the repository)
for f in data/owner.env ../BobbyBones/data/owner.env; do
    [ -z "$QLX_OWNER" ] && [ -f "$f" ] && QLX_OWNER="$(grep '^QLX_OWNER=' "$f" | cut -d= -f2 | tr -d '\r')"
done
docker run -d ${RM:+--rm} --name "$NAME" -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=1 -e MKL_NUM_THREADS=1 \
    -e QLX_PLUGINS="botctl, banlist, ladder, banter, botmode, duelbot" -e LAB_MAP="$MAP" -e QLX_OWNER="$QLX_OWNER" -e DUEL_MIND=1 \
    -e DUEL_OPP="${DUEL_OPP:-}" -e DUEL_BOT_SKILL="${DUEL_BOT_SKILL:-5}" -e BOBBY_RECORD="${BOBBY_RECORD:-}" -e QLBOT2_DATA=/qlbot2data \
    -e BOBBY_SAVE=/save/policy.pt -e BOBBY_RUN="$(basename "$(dirname "$SAVE")")" \
    -p "$PORT:$PORT/udp" -v "$RW/$DATA:/tmp/practice" -v "$RW/data/game:/qlbot2data:ro" -v "$RW/$SAVE:/save/policy.pt:ro" \
    "$IMAGE" +set net_port "$PORT" +set sv_master 0 +set sv_hostname "${HOSTNAME_QL:-BobbyBones playtest 3.0d}" +set g_password "" >/dev/null
echo "container $NAME from $IMAGE: port $PORT, map $MAP, unlisted, no password; data $DATA"
[ -z "$NO_HELPERS" ] && start_helpers
for i in $(seq 1 60); do                                     # (the lines this start wrote: the log is kept across starts)
    tail -n +"$((LOG0 + 1))" "$DATA/duelbot.log" 2>/dev/null | grep -q "brain ready\|brain failed" && break
    sleep 3
done
NEW="$(tail -n +"$((LOG0 + 1))" "$DATA/duelbot.log" 2>/dev/null | grep "brain ready\|brain failed\|map file check" | cut -c1-220)"
[ -n "$NEW" ] && echo "$NEW" || echo "NOT READY: read docker logs $NAME and $DATA/brain_*.log"
echo "connect 127.0.0.1:$PORT | stop: docker stop $NAME"
