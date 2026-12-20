#!/bin/bash
# Stops a run of 3.0c's trainer on Linux: tools/train30_stop.ps1's steps. ONLY ON THE OWNER'S WORD (CLAUDE.md rule 18).
#   bash tools/train30_stop.sh -Run <run> [-DryRun]
# The trainer is the python whose command line holds trainer30.py and this run's docs/runs/<run>/run.toml; its workers are its python
# children, except the run's checks (checks.trainer_entry: they finish, under the reaper's grace) and Python's resource tracker, which
# ends by itself once they are gone and gives the shared memory back (killed, it would leave it in /dev/shm). Nothing else is touched.
set -u
ROOT=$(cd "$(dirname "$0")/.." && pwd)
RUN=""; DRY=0
while [ $# -gt 0 ]; do
    case "$1" in
        -Run) RUN="$2"; shift 2;;
        -DryRun) DRY=1; shift;;
        *) echo "unknown switch $1"; exit 1;;
    esac
done
[ -n "$RUN" ] || { echo "usage: bash tools/train30_stop.sh -Run <run> [-DryRun]"; exit 1; }
cmdline() { tr '\0' ' ' < "/proc/$1/cmdline" 2>/dev/null; }
FOUND=0
for t in $(pgrep -f 'trainer30\.py'); do
    case "$(cat "/proc/$t/comm" 2>/dev/null)" in python*) ;; *) continue;; esac
    case "$(cmdline "$t")" in *"docs/runs/$RUN/run.toml"*) ;; *) continue;; esac
    FOUND=1; KIDS=""; CHK=""
    for k in $(pgrep -P "$t"); do
        case "$(cmdline "$k")" in
            *checks.trainer_entry*) CHK="$CHK $k";;
            *resource_tracker*) ;;
            *python*) KIDS="$KIDS $k";;
        esac
    done
    LINE="trainer $t; workers$KIDS; checks left to finish$CHK"
    if [ $DRY = 1 ]; then echo "DRY RUN, would stop: $LINE"; continue; fi
    kill -KILL "$t" $KIDS 2>/dev/null
    mkdir -p "$ROOT/data/runs/_watch" && date > "$ROOT/data/runs/_watch/$RUN.stopped"   # the desktop widget says "Stopped", not "Failed"
    echo "stopped: $LINE"
done
[ $FOUND = 1 ] || echo "no trainer of run $RUN is running"
