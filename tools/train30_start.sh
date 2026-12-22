#!/bin/bash
# Starts a run of 3.0c's trainer on Linux: tools/train30_start.ps1's steps. RUNS ONLY ON THE OWNER'S WORD (CLAUDE.md rule 17).
#   bash tools/train30_start.sh -Run <run> [-DryRun] [-Resume] [-RunFile <path>] [-LogFile <path>]
# The switches, the checks (teacher/train/start30.py) and the log (docs/runs/<run>/start.log, start_dryrun.log for a dry run) are the
# .ps1's; its header says what each does. The trainer runs in a session of its own (setsid: closing the terminal does not end it) on the
# settings' cores (trainer_cpu_mask, by taskset), its output in <run folder>/trainer.log; tools/run/reaper.py runs beside it.
# A run trains from its own frozen copy of HEAD (tools/run/frozen.py: data/run_code/<run>; a -RunFile test's: <run>__test), so this folder
# may change while it trains; -Resume goes on with the copy the run was started from. A start is refused while tools/sync/drift.py finds a
# fault (not a -Resume, nor a -RunFile test). (The .ps1 has neither: Windows is the fallback.)
# Python: QLBOT2_PY, else settings/interpreter.toml [where] linux, under the repository's root.
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
RUN=""; DRY=0; RESUME=0; RF=""; LOG=""
while [ $# -gt 0 ]; do
    case "$1" in
        -Run) RUN="$2"; shift 2;;
        -DryRun) DRY=1; shift;;
        -Resume) RESUME=1; shift;;
        -RunFile) RF="$(realpath -m "$2")"; shift 2;;
        -LogFile) LOG="$(realpath -m "$2")"; shift 2;;
        *) echo "unknown switch $1"; exit 1;;
    esac
done
[ -n "$RUN" ] || { echo "usage: bash tools/train30_start.sh -Run <run> [-DryRun] [-Resume]"; exit 1; }
OWN="$RF"
[ -n "$RF" ] || RF="$ROOT/docs/runs/$RUN/run.toml"
[ -n "$LOG" ] || LOG="$ROOT/docs/runs/$RUN/$([ $DRY = 1 ] && echo start_dryrun.log || echo start.log)"
cd "$ROOT" || exit 1
PYI="$(grep -E '^python\s*=' settings/interpreter.toml)"
if [ -n "${QLBOT2_PY:-}" ]; then PY="$QLBOT2_PY"
else PY="$ROOT/$(sed -nE 's/^\s*linux\s*=\s*"([^"]+)".*/\1/p' settings/interpreter.toml | head -1)"; fi
[ -f "$PY" ] && [ -x "$PY" ] || { echo "THE PINNED INTERPRETER IS NOT AT $PY (settings/interpreter.toml [where] linux): not started"; exit 1; }
[ -f "$RF" ] || { echo "NO RUN FILE $RF : not started"; exit 1; }
say() { echo "$(date '+%m-%d %H:%M:%S') $*" | tee -a "$LOG"; }
say "3.0c's trainer, run $RUN$([ $DRY = 1 ] && echo ': DRY RUN' || echo ': START')$([ $RESUME = 1 ] && echo ' (RESUME)')$([ -n "$OWN" ] && echo ", run file $RF") ($PYI)"
BUSY=""
for p in $(pgrep -f 'trainer30\.py'); do
    case "$(cat "/proc/$p/comm" 2>/dev/null)" in python*) BUSY="$BUSY $p";; esac
done
[ -z "$BUSY" ] || { say "A TRAINER IS RUNNING (pid$BUSY): not started"; exit 1; }
if [ $RESUME = 0 ] && [ -z "$OWN" ]; then
    DRIFT="$("$PY" "$ROOT/tools/sync/drift.py" 2>&1)" || { echo "$DRIFT"; say "tools/sync/drift.py FINDS A FAULT: not started"; exit 1; }
fi
CODE="$ROOT"
if [ $DRY = 0 ]; then
    if [ $RESUME = 0 ]; then                                  # (every check before the copy of an earlier start is replaced)
        PRE="$("$PY" "$ROOT/teacher/train/start30.py" "$RF" --dry-run 2>&1)" || { echo "$PRE"; say "REFUSED by start30.py: not started"; exit 1; }
    fi
    FZ="$("$PY" "$ROOT/tools/run/frozen.py" $([ $RESUME = 1 ] && echo resume || echo start) "$RUN$([ -n "$OWN" ] && echo __test)" 2>&1)" \
        || { say "$FZ"; say "no frozen copy: not started"; exit 1; }
    CODE="$(echo "$FZ" | sed -n 's/^CODE //p' | tail -1)"
    say "$(echo "$FZ" | head -1), in $CODE"
    [ -n "$OWN" ] || RF="$CODE/docs/runs/$RUN/run.toml"
    cd "$CODE" || exit 1
fi
ARGS=("$CODE/teacher/train/start30.py" "$RF")
[ $DRY = 1 ] && ARGS+=(--dry-run)
[ $RESUME = 1 ] && ARGS+=(--resume)
OUT="$("$PY" "${ARGS[@]}" 2>&1)"; OK=$?
echo "$OUT" | sed "s/^/$(date '+%m-%d %H:%M:%S') start30: /" >> "$LOG"
echo "$OUT"
[ $OK = 0 ] || { say "REFUSED by start30.py: not started"; exit 1; }
CMD="$(echo "$OUT" | sed -n 's/^COMMAND //p' | tail -1)"
MASK="$(echo "$OUT" | sed -n 's/^MASK //p' | tail -1)"
TLOG="$(realpath -m "$(echo "$OUT" | sed -n 's/^LOG //p' | tail -1)")"
LINE="setsid taskset $MASK $CMD >> $TLOG 2>&1"
if [ $DRY = 1 ]; then say "DRY RUN: every check passed; a start would run: $LINE"; exit 0; fi
read -ra C <<< "$CMD"
# (the graphics card's allocator grows segments instead of keeping fixed blocks: 3.0d-rr died 12-16 05:33 at update 33 asking for 1.64 GiB
#  with 5.20 GiB reserved but free in pieces; W-218. It changes where tensors sit, not what is computed)
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
setsid taskset "$MASK" "${C[@]}" >> "$TLOG" 2>&1 < /dev/null &
TP=$!                                                         # (setsid and taskset become the trainer: the same process id)
sleep 2
kill -0 "$TP" 2>/dev/null || { say "THE TRAINER ENDED AT ONCE: read $TLOG"; exit 1; }
say "trainer started: $TP, cores $MASK, log $TLOG"
RUNDIR="$(dirname "$TLOG")"
setsid "$PY" "$ROOT/tools/run/reaper.py" "$RUNDIR" --trainer-pid "$TP" > /dev/null 2>&1 < /dev/null &
say "reaper started: $!, watching trainer $TP; its log $RUNDIR/watch/reaper.log"
