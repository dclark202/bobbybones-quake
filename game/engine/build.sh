#!/bin/bash
# Builds the physics engine's library for Linux, data/game/libqsim.so (game/qsim.py loads it), with gcc: server/Dockerfile's flags.
set -e
cd "$(dirname "$0")"
mkdir -p ../../data/game
gcc -O2 -shared -fPIC -w -DNDEBUG -fvisibility=hidden -Wl,-Bsymbolic -o ../../data/game/libqsim.so \
    sim_api.c q3/bg_pmove.c q3/bg_slidemove.c q3/bg_misc.c q3/q_math.c q3/q_shared.c q3/cm_load.c q3/cm_patch.c q3/cm_polylib.c \
    q3/cm_test.c q3/cm_trace.c -lm
echo "built data/game/libqsim.so"
