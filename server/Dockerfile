# The game server's image, one for the local play test and the public server, built here from nothing of the first repository's
# images (docs/runs/3.0d/server/SERVER.md):
#   - the Quake Live dedicated server (Steam app 349090, anonymous login), fetched by steamcmd in a stage of its own (steamcmd itself
#     stays out of the image);
#   - minqlx built from the patched source in server/minqlx/ (carried from the first repository at c4a9827: upstream fbdd915 with
#     the bot control, the item placing, the bot listed as a player and the 11-30 hang fixes), against the image's one Python;
#   - one Python for minqlx's plugins and the brain: 3.12.7 of the official python:3.12.7-slim-bookworm image (settings/
#     interpreter.toml), with numpy 2.0.2, scipy 1.13.1 and torch 2.7.1 (the CPU build of the version the trainer ran) for the brain,
#     and redis (minqlx imports it), requests (the ladder) and pyzmq (minqlx's stats and console) at the first repository's versions;
#   - this repository's game/, settings/, teacher/, checks/, runtime/ and server/ at the commit named in the tag, in /qlbot2, and the
#     game's engine built for Linux (/opt/qlbot2/libqsim.so, from game/engine: the same source and flags as data/game/qsim.dll; the
#     settings loader finds it by QLBOT2_QSIM);
#   - the server's plugins (server/plugin/) in minqlx's plugin folder, its settings, map pool and Workshop list (server/config/) in
#     the game's baseq3, the start (server/config/entrypoint.sh) and the watchdog (server/config/watchdog.sh).
# The game's maps are its own (pak00.pk3). The data folder (data/game: the walking maps and their tables), the save and the server's
# data folder are mounted at run time (server/start.sh).
# The context is the commit itself (server/start.sh: git archive of the image's code, refused when that code has changes not
# committed), so the tag names exactly what is inside, with the repository's own line ends (LF: the scripts and the Makefile need them):
#   git -c core.autocrlf=false archive HEAD game settings teacher checks runtime server | docker build -f server/Dockerfile -t qlbot:<commit> -

# The game server, by steamcmd (32-bit: its libraries)
FROM debian:bookworm-slim AS ql
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl lib32gcc-s1 lib32stdc++6 \
 && mkdir -p /opt/steamcmd && curl -sSL https://steamcdn-a.akamaihd.net/client/installer/steamcmd_linux.tar.gz | tar -xz -C /opt/steamcmd \
 && { /opt/steamcmd/steamcmd.sh +force_install_dir /ql +login anonymous +app_update 349090 validate +quit \
      || /opt/steamcmd/steamcmd.sh +force_install_dir /ql +login anonymous +app_update 349090 validate +quit; } \
 && test -x /ql/qzeroded.x64 && test -f /ql/baseq3/pak00.pk3

# minqlx and the game's engine, compiled against the one Python
FROM python:3.12.7-slim-bookworm AS build
RUN apt-get update && apt-get install -y --no-install-recommends gcc make libc6-dev
COPY server/minqlx /src/minqlx
RUN cd /src/minqlx && make && ls bin/minqlx.x64.so bin/minqlx.zip
COPY game/engine /src/engine
RUN cd /src/engine && gcc -O2 -shared -fPIC -w -DNDEBUG -fvisibility=hidden -Wl,-Bsymbolic -o /src/libqsim.so \
    sim_api.c q3/bg_pmove.c q3/bg_slidemove.c q3/bg_misc.c q3/q_math.c q3/q_shared.c q3/cm_load.c q3/cm_patch.c q3/cm_polylib.c \
    q3/cm_test.c q3/cm_trace.c -lm

FROM python:3.12.7-slim-bookworm
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
# procps: the watchdog's pgrep
RUN apt-get update && apt-get install -y --no-install-recommends procps && rm -rf /var/lib/apt/lists/* \
 && python3 -c "import sys; assert sys.version.split()[0] == '3.12.7', sys.version" \
 && pip install --no-cache-dir numpy==2.0.2 scipy==1.13.1 redis==8.1.0 requests==2.34.2 pyzmq==27.2.0 \
 && pip install --no-cache-dir torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu \
 && python3 -c "import numpy, scipy, torch, redis, requests, zmq; print(numpy.__version__, scipy.__version__, torch.__version__, redis.__version__, requests.__version__, zmq.__version__)"
COPY --from=ql /ql /ql
COPY --from=build /src/minqlx/bin/minqlx.x64.so /src/minqlx/bin/minqlx.zip /src/minqlx/bin/run_server_x64_minqlx.sh /ql/
COPY --from=build /src/libqsim.so /opt/qlbot2/libqsim.so
ENV QLBOT2_QSIM=/opt/qlbot2/libqsim.so QLBOT2_DATA=/qlbot2data
COPY game /qlbot2/game
COPY settings /qlbot2/settings
COPY teacher /qlbot2/teacher
COPY checks /qlbot2/checks
COPY runtime /qlbot2/runtime
COPY server /qlbot2/server
COPY server/plugin /ql/minqlx-plugins
COPY server/config/duel.cfg server/config/mappool_lab_duel.txt server/config/workshop.txt /ql/baseq3/
RUN chmod +x /ql/run_server_x64_minqlx.sh /qlbot2/server/config/entrypoint.sh /qlbot2/server/config/watchdog.sh \
 && mkdir -p /tmp/practice /opt/py/bin && ln -s /usr/local/bin/python3.12 /opt/py/bin/python3.12
# (/opt/py/bin/python3.12: the path server/plugin/duelbot.py starts the brain with, the same one Python)
EXPOSE 27960/udp
ENTRYPOINT ["/qlbot2/server/config/entrypoint.sh"]
