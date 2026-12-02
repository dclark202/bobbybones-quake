#!/bin/bash
# 2.3b's physics check, the game's side: private lab servers (no port published, unlisted), one at a time, each stopped (never removed) when its
# cases are done: physlab (PHYSLAB_CASES from make_cases.py) on Aerowalk and Campgrounds, then rjlab's Blood Run "wall" place (the rocket jump onto a
# ledge), all under the DUEL factory (the public servers' movement: BunnyHop off). Blood Run's physlab cases are started by hand before this.
#   bash docs/runs/2.3/2.3b/physics/run_labs.sh <image>
cd "$(dirname "$0")/../../../../.."
export MSYS_NO_PATHCONV=1
ROOT="$(pwd -W 2>/dev/null || pwd)"
IMG="${1:-qlbot:pub-92de535}"
D=data/physlab_23b
wait_done() {   # $1 log, $2 count before
  for i in $(seq 1 120); do n=$(grep -c "all cases done" "$1" 2>/dev/null || echo 0); [ "$n" -gt "$2" ] && return 0; sleep 10; done; return 1
}
for m in aerowalk campgrounds; do
  n0=$(grep -c "all cases done" $D/physlab.log); n0=${n0:-0}
  docker run -d --name qlphys23b_duel_$m -e OPENBLAS_NUM_THREADS=1 -e QLX_PLUGINS="botctl, physlab" -e PHYSLAB_MAP=$m -e PHYSLAB_FACTORY=duel \
    -e PHYSLAB_CASES=/tmp/practice/cases.json -e PHYSLAB_REPS=2 -e PHYSLAB_TAG=_$m -v "$ROOT/$D:/tmp/practice" -v "$ROOT/plugins:/ql/minqlx-plugins:ro" \
    "$IMG" +set sv_master 0 +set net_port 27990 >/dev/null
  wait_done $D/physlab.log $n0 && echo "$m done" || echo "$m TIMED OUT"
  docker stop qlphys23b_duel_$m >/dev/null
done
touch $D/rjlab.log
r0=$(grep -c "all jumps done\|all cases done" $D/rjlab.log); r0=${r0:-0}
docker run -d --name qlphys23b_duel_rj -e OPENBLAS_NUM_THREADS=1 -e QLX_PLUGINS="botctl, rjlab" -e RJLAB_MAP=bloodrun -e RJLAB_FACTORY=duel -e RJLAB_ONLY=wall \
  -e RJLAB_REPS=1 -v "$ROOT/$D:/tmp/practice" -v "$ROOT/plugins:/ql/minqlx-plugins:ro" "$IMG" +set sv_master 0 +set net_port 27990 >/dev/null
for i in $(seq 1 240); do grep -q "all jumps done\|all cases done\|done" $D/rjlab.log && break; sleep 10; done
docker stop qlphys23b_duel_rj >/dev/null
echo "rjlab: $(tail -1 $D/rjlab.log)"
