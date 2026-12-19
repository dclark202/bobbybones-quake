# check=skip=InvalidDefaultArgInFrom
# The game server's image, one for the local play test and the public server, built here from nothing of the first repository's
# images (docs/runs/3.0d/server/SERVER.md). (W-230) Two images: the base (server/Dockerfile.base: the game server, minqlx, Python and
# its pinned libraries; qlbot-base:<fingerprint>, built once) and this one, the code on it (qlbot:<commit>, a few MB of its own):
#   - the game's engine built for Linux (/opt/qlbot2/libqsim.so, from game/engine: the same source and flags as data/game/qsim.dll; the
#     settings loader finds it by QLBOT2_QSIM, set in the base), by the base's compiler (qlbot-build:<fingerprint>);
#   - this repository's game/, settings/, teacher/, checks/, runtime/ and server/ at the commit named in the tag, in /qlbot2;
#   - the server's plugins (server/plugin/) in minqlx's plugin folder, its settings, map pool and Workshop list (server/config/) in
#     the game's baseq3, the start (server/config/entrypoint.sh) and the watchdog (server/config/watchdog.sh).
# The game's maps are its own (pak00.pk3). The data folder (data/game: the walking maps and their tables), the save and the server's
# data folder are mounted at run time (server/start.sh).
# The context is the commit itself (server/start.sh: git archive of the image's code, refused when that code has changes not
# committed), so the tag names exactly what is inside, with the repository's own line ends (LF: the scripts and the Makefile need them):
#   git -c core.autocrlf=false archive HEAD game settings teacher checks runtime server \
#       | docker build -f server/Dockerfile --build-arg BASE=qlbot-base:<fp> --build-arg BUILD=qlbot-build:<fp> -t qlbot:<commit> -
ARG BASE
ARG BUILD
# (BASE and BUILD have no default: start.sh gives both, from the base's fingerprint; the parser directive on the first line keeps
# BuildKit from warning of it)

# The game's engine, compiled by the base's compiler
FROM ${BUILD} AS engine
COPY game/engine /src/engine
RUN cd /src/engine && gcc -O2 -shared -fPIC -w -DNDEBUG -fvisibility=hidden -Wl,-Bsymbolic -o /src/libqsim.so \
    sim_api.c q3/bg_pmove.c q3/bg_slidemove.c q3/bg_misc.c q3/q_math.c q3/q_shared.c q3/cm_load.c q3/cm_patch.c q3/cm_polylib.c \
    q3/cm_test.c q3/cm_trace.c -lm

FROM ${BASE}
COPY --from=engine /src/libqsim.so /opt/qlbot2/libqsim.so
COPY game /qlbot2/game
COPY settings /qlbot2/settings
COPY teacher /qlbot2/teacher
COPY checks /qlbot2/checks
COPY runtime /qlbot2/runtime
COPY server /qlbot2/server
COPY server/plugin /ql/minqlx-plugins
COPY server/config/duel.cfg server/config/mappool_lab_duel.txt server/config/workshop.txt /ql/baseq3/
RUN chmod +x /qlbot2/server/config/entrypoint.sh /qlbot2/server/config/watchdog.sh && mkdir -p /tmp/practice
EXPOSE 27960/udp
ENTRYPOINT ["/qlbot2/server/config/entrypoint.sh"]
