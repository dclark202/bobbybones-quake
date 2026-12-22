#!/bin/bash
# The game server with Bobby, one start for the local play test and the public server (docs/runs/3.0d/server/SERVER.md).
#   bash server/start.sh [map]                  local: unlisted, no password, port 27970
#   PUBLIC=1 HOSTNAME_QL="<name>" bash server/start.sh [map]
#                                               public: listed, restarts always, the QLStats lookup on
# Builds the image qlbot:<this repository's commit> (server/Dockerfile) if it is not there, from the commit itself (git archive of the
# image's code), and starts the container. (W-230) The image is the code on a base (server/Dockerfile.base: the game server, minqlx,
# Python and its pinned libraries), qlbot-base:<fingerprint> with its compiler qlbot-build:<fingerprint>, the fingerprint the first 12
# hex of sha256 over git ls-tree of the base's inputs at the commit (BASE_INPUTS); a base that is not there is built first, once. Where the server runs (a host, its folders) is never written here: a deploy passes it
# (private/, outside git). No game settings on this command line: the game is settings/game.toml in the image, the player's
# settings are the save's own, and the version's name is read by the plugin from the save's run.
# It refuses when the image's code has changes not committed (the tag names the commit), when the container exists (look at it
# first: docker start <name> brings a stopped one back), or when another container holds the port. It never stops anything.
# Every container it starts carries the label qlbot2.start=server/start.sh: server/stop.sh and server/checks.sh act only on those.
# On a server without this repository's checkout (this file copied alone, e.g. to /root/qlbot2/server/start.sh, the image already
# loaded): IMAGE and DATA_ROOT must be given and the image must be there; nothing is built and git is not needed (private/deploy.sh).
# The mind log (the plugin's record of each game, DUEL_MIND=1) is on in both (the owner, 2026-10-25: "we need the mind log").
# Options:
#   DATA_ROOT  the data folder, absolute (default: the main checkout's data/, found by git: a worktree has none); it holds game/ (the
#              walking maps and their tables, mounted read-only), the save and the server's data folder
#   SAVE       the network, absolute (default $DATA_ROOT/runs/duel_gru_3_0d/policy.pt); BOBBY_RUN is its folder's name
#   SAVE_RG    the second version, the rail specialist (!version rg, owner 2026-12-19, WORKLOG W-229), absolute (default
#              $DATA_ROOT/exploiters/ex_3.0_2/policy_u260.pt: ex_3.0_2 at update 260); its run (BOBBY_RUN_RG, the version's name on the
#              board) is its folder's name. SAVE_RG=none: one version only. The default missing: one version, said; a SAVE_RG given and
#              missing: refused. Mounted at /save/rg.pt; BOBBY_UPDATED_RG as BOBBY_UPDATED (default its file date)
#   DATA       the server's data folder, absolute (default $DATA_ROOT/duellive_<the run>): the game's and minqlx's logs, the plugins'
#              files (the ladder, the bans, the brain's logs); mounted at /tmp/practice, where the ladder and the plugin read it
#   NAME (qlduel), PORT (27970), HOSTNAME_QL (local default "BobbyBones playtest"; required with PUBLIC=1), QLX_OWNER (else read
#   from $DATA_ROOT/owner.env, a file outside git), IMAGE (default qlbot:<commit>), BOBBY_UPDATED (YYYY-MM-DD: the day the welcome
#   says he was updated; default the save's file date, server/plugin/duelbot.py), PASSWORD (the game's password, g_password;
#   default none: a private spar sets one)
#   local only: DUEL_OPP=bot (the game's own bot when nobody is on), DUEL_BOT_SKILL (5), BOBBY_RECORD=1 (the brain records every
#   frame: server/check_inputs.py), RM=1 (a check's container: gone when stopped)
#   BUILD_ONLY=1  (W-230) the image (and its base) built where missing, nothing started (a deploy's build)
#   CPUS       the container's share of the machine's processors (docker run --cpus; default none: all of them). (W-230) CPUS=1: the
#              public server's one processor, for a timing
set -e
export MSYS_NO_PATHCONV=1
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"
winpath() { if command -v cygpath >/dev/null 2>&1; then cygpath -m "$1"; else echo "$1"; fi; }   # (docker on Windows: C:/...)
MAP="${1:-${MAP:-bloodrun}}"
CHECKOUT=1                                                    # (this repository's checkout here, or this file copied alone)
{ command -v git >/dev/null 2>&1 && git rev-parse --is-inside-work-tree >/dev/null 2>&1; } || CHECKOUT=0
if [ "$CHECKOUT" = 0 ]; then
    [ -n "$IMAGE" ] && [ -n "$DATA_ROOT" ] || { echo "REFUSED: no checkout here: IMAGE and DATA_ROOT must be given"; exit 1; }
    docker image inspect "$IMAGE" >/dev/null 2>&1 || { echo "REFUSED: no checkout here and no image $IMAGE (load it first)"; exit 1; }
fi
DATA_ROOT="${DATA_ROOT:-$(dirname "$(git rev-parse --path-format=absolute --git-common-dir)")/data}"
SAVE="${SAVE:-$DATA_ROOT/runs/duel_gru_3_0d/policy.pt}"
RUN="$(basename "$(dirname "$SAVE")")"
RG_DEFAULT="$DATA_ROOT/exploiters/ex_3.0_2/policy_u260.pt"
if [ "${SAVE_RG:-}" = "none" ]; then SAVE_RG=""
elif [ -z "${SAVE_RG:-}" ]; then
    if [ -f "$RG_DEFAULT" ]; then SAVE_RG="$RG_DEFAULT"; else echo "no rail specialist's save at $RG_DEFAULT: one version (SAVE_RG to give one)"; fi
else
    [ -f "$SAVE_RG" ] || { echo "REFUSED: no save at SAVE_RG=$SAVE_RG"; exit 1; }
fi
RUN_RG="$([ -n "$SAVE_RG" ] && basename "$(dirname "$SAVE_RG")" || true)"
RG_ARGS=()
[ -z "$SAVE_RG" ] || RG_ARGS=(-e BOBBY_SAVE_RG=/save/rg.pt -e BOBBY_RUN_RG="$RUN_RG" -e BOBBY_UPDATED_RG="${BOBBY_UPDATED_RG:-}"
                              -v "$(winpath "$SAVE_RG"):/save/rg.pt:ro")
DATA="${DATA:-$DATA_ROOT/duellive_$RUN}"
NAME="${NAME:-qlduel}"; PORT="${PORT:-27970}"
if [ "$PUBLIC" = "1" ]; then                                  # (an exact 1: Windows sets PUBLIC to a folder)
    [ -n "$HOSTNAME_QL" ] || { echo "REFUSED: PUBLIC=1 needs HOSTNAME_QL (the name in the server list)"; exit 1; }
fi
[ -f "$SAVE" ] || { echo "REFUSED: no save at $SAVE"; exit 1; }
[ -d "$DATA_ROOT/game" ] || { echo "REFUSED: no $DATA_ROOT/game (the walking maps and their tables)"; exit 1; }
CODE="game settings teacher checks runtime server"
BASE_INPUTS="server/Dockerfile.base server/requirements.base.txt server/requirements.torch.txt server/minqlx"
if [ "$CHECKOUT" = 1 ]; then
    DIRTY="$(git status --porcelain -- $CODE)"
    [ -z "$DIRTY" ] || { echo "REFUSED: changes not committed in the image's code:"; echo "$DIRTY"; exit 1; }
    IMAGE="${IMAGE:-qlbot:$(git rev-parse --short HEAD)}"
fi
if [ "${BUILD_ONLY:-}" != "1" ]; then
    [ -z "$(docker ps -aq -f "name=^${NAME}$")" ] || { echo "REFUSED: container $NAME exists; look at it first (docker start $NAME brings it back)"; exit 1; }
    BUSY="$(docker ps --format '{{.Names}} {{.Ports}}' | grep ":$PORT->" || true)"
    [ -z "$BUSY" ] || { echo "REFUSED: port $PORT is held by: $BUSY"; exit 1; }
fi
if ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
    FP="$(git ls-tree -r HEAD -- $BASE_INPUTS | sha256sum | cut -c1-12)"
    BASE="qlbot-base:$FP"; BUILD="qlbot-build:$FP"
    for T in build:"$BUILD" base:"$BASE"; do                 # (the base and its compiler: built once, kept while the fingerprint holds)
        if ! docker image inspect "${T#*:}" >/dev/null 2>&1; then
            echo "building ${T#*:} (the base's target ${T%%:*}) from commit $(git rev-parse --short HEAD)"
            git -c core.autocrlf=false archive HEAD $BASE_INPUTS | docker build -f server/Dockerfile.base --target "${T%%:*}" \
                --label fingerprint="$FP" -t "${T#*:}" - 2>&1 | tail -3
            docker image inspect "${T#*:}" >/dev/null 2>&1 || { echo "BUILD FAILED: ${T#*:}"; exit 1; }
        fi
    done
    echo "building $IMAGE from commit $(git rev-parse --short HEAD) on $BASE"
    git -c core.autocrlf=false archive HEAD $CODE | docker build -f server/Dockerfile --build-arg BASE="$BASE" --build-arg BUILD="$BUILD" \
        --label commit="$(git rev-parse --short HEAD)" --label base="$BASE" -t "$IMAGE" - 2>&1 | tail -3
    docker image inspect "$IMAGE" >/dev/null 2>&1 || { echo "BUILD FAILED: $IMAGE"; exit 1; }
fi
if [ "${BUILD_ONLY:-}" = "1" ]; then echo "image $IMAGE ready (BUILD_ONLY: no container)"; exit 0; fi
mkdir -p "$DATA"
LOG0="$(cat "$DATA/duelbot.log" 2>/dev/null | wc -l)"
if [ -z "$QLX_OWNER" ] && [ -f "$DATA_ROOT/owner.env" ]; then   # (the owner's Steam id: his file outside git; none: no owner)
    QLX_OWNER="$(grep '^QLX_OWNER=' "$DATA_ROOT/owner.env" | cut -d= -f2 | tr -d '\r')"
fi
if [ "$PUBLIC" = "1" ]; then
    # listed; back after a crash or a reboot; the QLStats lookup (server/plugin/ladder.py); Bobby counted
    # as a player in the server list (minqlx/botctl.c); the watchdog's server query (server/config/watchdog.sh)
    MODE=(--restart always -e QLSTATS=1 -e DUEL_PUBLIC=1 -e DUEL_LIST_BOT_AS_PLAYER=1)
    LISTED=1; HOST_NAME="$HOSTNAME_QL"
else
    MODE=(${RM:+--rm} -e DUEL_OPP="${DUEL_OPP:-}" -e DUEL_BOT_SKILL="${DUEL_BOT_SKILL:-5}" -e BOBBY_RECORD="${BOBBY_RECORD:-}")
    LISTED=0; HOST_NAME="${HOSTNAME_QL:-BobbyBones playtest}"
    # on the PC, the owner's four free cores: no training and no check uses them (checks/trainer_entry.py OWNER_CORES)
    [ "$(nproc --all)" != 20 ] || MODE+=(--cpuset-cpus 16-19)
fi
docker run -d --name "$NAME" --label qlbot2.start=server/start.sh "${MODE[@]}" ${CPUS:+--cpus "$CPUS"} -e LAB_MAP="$MAP" -e QLX_OWNER="$QLX_OWNER" -e DUEL_MIND=1 \
    -e BOBBY_SAVE=/save/policy.pt -e BOBBY_RUN="$RUN" -e BOBBY_UPDATED="${BOBBY_UPDATED:-}" \
    -p "$PORT:$PORT/udp" -v "$(winpath "$DATA"):/tmp/practice" -v "$(winpath "$DATA_ROOT/game"):/qlbot2data:ro" \
    -v "$(winpath "$SAVE"):/save/policy.pt:ro" "${RG_ARGS[@]}" \
    "$IMAGE" +set net_port "$PORT" +set sv_master "$LISTED" +set sv_hostname "$HOST_NAME" +set g_password "${PASSWORD:-}" >/dev/null
echo "container $NAME from $IMAGE: port $PORT, map $MAP, $([ "$LISTED" = 1 ] && echo "listed as \"$HOST_NAME\"" || echo unlisted), $([ -n "$PASSWORD" ] && echo "a password" || echo "no password"); run $RUN$([ -n "$SAVE_RG" ] && echo ", !version rg: $RUN_RG ($SAVE_RG)"); data $DATA"
for i in $(seq 1 60); do                                     # (the lines this start wrote: the log is kept across starts)
    tail -n +"$((LOG0 + 1))" "$DATA/duelbot.log" 2>/dev/null | grep -q "brain ready\|brain failed" && break
    sleep 3
done
NEW="$(tail -n +"$((LOG0 + 1))" "$DATA/duelbot.log" 2>/dev/null | grep "brain ready\|brain failed\|map file check" | cut -c1-220)"
[ -n "$NEW" ] && echo "$NEW" || echo "NOT READY: read docker logs $NAME and $DATA/brain_*.log"
echo "connect 127.0.0.1:$PORT | stop: docker stop $NAME"
