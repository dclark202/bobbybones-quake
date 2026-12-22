#!/bin/bash
# The server image's three checks, as docs/runs/3.0d/server/SERVER.md "The checks" and PUBLIC_CHECKS.md ran them by hand, one pass/fail
# line each. It plays a game: only on the owner's word, and while a training run goes only on his word for that (CLAUDE.md rule 23).
#   bash server/checks.sh <container|image>
#     <container>  a play-test container this repository's start started (server/container_marks.sh): check (a) on what its own brain
#                  serves, then (a), (b), (c) on a check game of its image with its save, on its map. The save is the version its brain
#                  serves now (!version, W-229): the rail specialist's (/save/rg.pt) when its served_<map>.json names BOBBY_RUN_RG
#     <image>      (a), (b), (c) on a check game of that image (SAVE: default server/start.sh's; MAP: default bloodrun)
# The check game: server/start.sh with DUEL_OPP=bot DUEL_BOT_SKILL=5 BOBBY_RECORD=1 (Bobby against the game's Nightmare bot, every frame
# recorded), container qlcheck_<time> on CHECK_PORT (27972), data folder <data root>/server_checks/<time>; the time limit set to 5
# minutes by server/rcon.py once the brain is ready (the match begins by itself: two bots are ready, so his clock reads a ten-minute
# game, as in SERVER.md); it waits for the game's end table (player_stats, not warmup), at most 15 minutes; then the checks; then the
# check container stopped by server/stop.sh (kept, not removed).
#   (a) settings  python server/check_settings.py --data <data> --save <save> --map <map> --commit <the image's commit label>
#                 pass: its exit code 0 ("RESULT: 0 differences")
#   (b) inputs    in the image (docker run --rm, the one-shot replay as PUBLIC_CHECKS.md ran it): server/check_inputs.py on the
#                 recording; pass: "frames with any difference 0" and the output scores' largest difference 0 (equal to the bit)
#   (c) a game    python server/check_game.py --data <data> --session <the game's session> --container-log <docker logs saved>;
#                 pass: the game played at least 4 minutes and no error line (the brain's own "closed after N frames, 0 errors" is
#                 not one: check_game.py's search lists it, SERVER.md and PUBLIC_CHECKS.md read it as none)
# Python on the PC: QLBOT2_PY, else the pinned interpreter settings/interpreter.toml names (Windows: under the user's folder; Linux: in the main checkout).
# Exit 0 when every check passes, 1 otherwise.
set -e
export MSYS_NO_PATHCONV=1
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"
. server/container_marks.sh
winpath() { if command -v cygpath >/dev/null 2>&1; then cygpath -m "$1"; else echo "$1"; fi; }
WHAT="$1"
[ -n "$WHAT" ] || { echo "usage: bash server/checks.sh <container|image>"; exit 1; }
DATA_ROOT="${DATA_ROOT:-$(dirname "$(git rev-parse --path-format=absolute --git-common-dir)")/data}"
if [ -n "$QLBOT2_PY" ]; then PY="$QLBOT2_PY"
elif [ -n "$USERPROFILE" ]; then PY="$(winpath "$USERPROFILE")/$(grep -E '^\s*windows\s*=' settings/interpreter.toml | sed -E 's/.*"([^"]+)".*/\1/')"
else PY="$(dirname "$(git rev-parse --path-format=absolute --git-common-dir)")/$(grep -E '^\s*linux\s*=' settings/interpreter.toml | sed -E 's/.*"([^"]+)".*/\1/')"; fi
STAMP="$(date +%Y%m%d-%H%M%S)"
PASS=(); FAIL=()
verdict() { if [ "$2" = 0 ]; then PASS+=("$1"); echo "PASS $1"; else FAIL+=("$1"); echo "FAIL $1"; fi; }

if docker container inspect "$WHAT" >/dev/null 2>&1; then
    HOW="$(started_here "$WHAT")" || { echo "REFUSED: $WHAT was not started by this repository's server/start.sh"; exit 1; }
    [ "$(env_of "$WHAT" DUEL_PUBLIC)" != "1" ] || { echo "REFUSED: $WHAT is a public server's container"; exit 1; }
    IMAGE="$(docker inspect -f '{{.Config.Image}}' "$WHAT")"
    SAVE="$(bind_src "$WHAT" /save/policy.pt)" || { echo "REFUSED: no save mounted in $WHAT"; exit 1; }
    CDATA="$(bind_src "$WHAT" /tmp/practice)" || { echo "REFUSED: no data folder mounted in $WHAT"; exit 1; }
    SERVED="$(ls -t "$CDATA"/served_*.json 2>/dev/null | head -1)"
    RUN_RG="$(env_of "$WHAT" BOBBY_RUN_RG)"
    if [ -n "$SERVED" ] && [ -n "$RUN_RG" ] && grep -qE "\"run\": ?\"$RUN_RG\"" "$SERVED"; then
        SAVE="$(bind_src "$WHAT" /save/rg.pt)" || { echo "REFUSED: $WHAT serves $RUN_RG and has no /save/rg.pt mounted"; exit 1; }
        echo "its brain serves the second version, $RUN_RG: the checks are of $SAVE"
    fi
    MAP="${MAP:-$(env_of "$WHAT" LAB_MAP)}"
    echo "container $WHAT ($HOW): image $IMAGE, save $SAVE, data $CDATA"
elif docker image inspect "$WHAT" >/dev/null 2>&1; then
    IMAGE="$WHAT"; SAVE="${SAVE:-$DATA_ROOT/runs/duel_gru_3_0d/policy.pt}"; MAP="${MAP:-bloodrun}"
else
    echo "REFUSED: no container or image $WHAT"; exit 1
fi
MAP="${MAP:-bloodrun}"
COMMIT="$(docker image inspect -f '{{index .Config.Labels "commit"}}' "$IMAGE")"
[ -n "$COMMIT" ] && [ "$COMMIT" != "<no value>" ] || { echo "REFUSED: image $IMAGE carries no commit label (server/start.sh's build sets it)"; exit 1; }
echo "image $IMAGE, commit $COMMIT, save $SAVE, map $MAP; python $PY"

if [ -n "$CDATA" ]; then                                       # (a) on the owner's own container: what its brain serves now
    if [ -n "$SERVED" ]; then
        SMAP="$(basename "$SERVED" .json)"; SMAP="${SMAP#served_}"
        echo "== (a) settings, on $WHAT's brain (map $SMAP)"
        set +e; "$PY" server/check_settings.py --data "$CDATA" --save "$SAVE" --map "$SMAP" --commit "$COMMIT"; rc=$?; set -e
        verdict "(a) settings on $WHAT" $rc
    else
        echo "== (a) on $WHAT: no served_<map>.json yet (its brain has not started: nobody joined)"; verdict "(a) settings on $WHAT" 1
    fi
fi

NAME="qlcheck_$STAMP"; PORT="${CHECK_PORT:-27972}"; DATA="$DATA_ROOT/server_checks/$STAMP"
echo "== the check game: $NAME, port $PORT, data $DATA"
DATA_ROOT="$DATA_ROOT" IMAGE="$IMAGE" SAVE="$SAVE" SAVE_RG=none DATA="$DATA" NAME="$NAME" PORT="$PORT" DUEL_OPP=bot DUEL_BOT_SKILL=5 BOBBY_RECORD=1 \
    bash server/start.sh "$MAP"
docker container inspect "$NAME" >/dev/null 2>&1 || { echo "FAIL: the check game did not start"; exit 1; }
docker exec "$NAME" python3 /qlbot2/server/rcon.py "set timelimit 5" || echo "the time limit was not set: the game runs its ten minutes"
echo "waiting for the game's end table (at most 15 minutes)"
SESS=""
for i in $(seq 1 180); do
    sleep 5
    SESS="$(ls -td "$DATA"/sessions/*_spar 2>/dev/null | head -1)"
    [ -n "$SESS" ] && grep -E '"event": ?"player_stats"' "$SESS/events.jsonl" 2>/dev/null | grep -qE '"warmup": ?false' && break
    [ "$i" = 180 ] && echo "the game's end table did not come in 15 minutes: the checks read what there is"
done
docker logs "$NAME" > "$DATA/container.log" 2>&1 || true

echo "== (a) settings, on the check game's brain"
set +e; "$PY" server/check_settings.py --data "$DATA" --save "$SAVE" --map "$MAP" --commit "$COMMIT"; rc=$?; set -e
verdict "(a) settings" $rc

echo "== (b) inputs, replayed in the image"
set +e
OUT_B="$(docker run --rm --entrypoint python3 -v "$(winpath "$DATA"):/tmp/practice" -v "$(winpath "$DATA_ROOT/game"):/qlbot2data:ro" \
    -v "$(winpath "$SAVE"):/save/policy.pt:ro" "$IMAGE" /qlbot2/server/check_inputs.py --data /tmp/practice --save /save/policy.pt 2>&1)"; rc=$?
set -e
echo "$OUT_B"
if [ $rc = 0 ] && echo "$OUT_B" | grep -q "frames with any difference 0 of" && echo "$OUT_B" | grep -qE "output scores: the largest difference 0$"
then verdict "(b) inputs" 0; else verdict "(b) inputs" 1; fi

echo "== (c) the game"
set +e
OUT_C="$("$PY" server/check_game.py --data "$DATA" ${SESS:+--session "$(basename "$SESS")"} --container-log "$DATA/container.log" 2>&1)"; rc=$?
set -e
echo "$OUT_C"
MINS="$(echo "$OUT_C" | grep -oE '[0-9]+\.[0-9] minutes' | head -1 | cut -d' ' -f1)"
REAL="$(echo "$OUT_C" | sed -n '/^error lines/,$p' | grep '^   ' | grep -vcE ', 0 errors' || true)"
NLIST="$(echo "$OUT_C" | grep -oE '^error lines.*: [0-9]+' | grep -oE '[0-9]+$' || true)"
if [ $rc = 0 ] && [ -n "$MINS" ] && awk "BEGIN{exit !($MINS >= 4.0)}" && [ "$REAL" = 0 ] && [ "${NLIST:-99}" -le 20 ]
then ok=0; else ok=1; fi
verdict "(c) a game (${MINS:-?} minutes, error lines other than the brain's '0 errors': $REAL)" $ok

bash server/stop.sh "$NAME" | head -2
echo "== $NAME's data: $DATA"
echo "RESULT: ${#PASS[@]} passed, ${#FAIL[@]} failed"
for f in "${FAIL[@]}"; do echo "   FAILED $f"; done
[ ${#FAIL[@]} = 0 ]
