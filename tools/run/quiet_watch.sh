#!/bin/bash
# (the skill `run`; the owner, 2026-12-20: reports at 7am and 7pm only) Runs tools/run/watch.py again after every check's result, which it only
# logs; ends on any other event (a trainer gone, a traceback, an alarm, a stall, the run's end) and prints it, so a session wakes for those alone.
#   bash tools/run/quiet_watch.sh <run>          the log: data/runs/_watch/<run>.quiet.log
cd "$(dirname "$0")/../.." || exit 2
run=${1:?name the run}
log=data/runs/_watch/$run.quiet.log
mkdir -p "$(dirname "$log")"
while :; do
  out=$(.venv/bin/python tools/run/watch.py --run "$run" 2>&1); rc=$?
  printf '%s\n' "$out" >> "$log"
  if [ $rc -ne 0 ] || [ "$(printf '%s\n' "$out" | grep -c '^EVENT')" -ne 1 ] || ! printf '%s\n' "$out" | grep -q '^EVENT CHECK'; then
    printf '%s\n(rc %s)\n' "$out" "$rc"; exit 0
  fi
  sleep 5
done
