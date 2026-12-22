#!/bin/bash
# The container's start (server/Dockerfile): the game server under minqlx, with the server's plugins, its settings
# (server/config/duel.cfg) and the map pool; the watchdog beside it. Carried from the first repository's entrypoint.sh at c4a9827.
# The data folder is mounted at /tmp/practice (server/start.sh): the game's and minqlx's logs, the plugins' files (the ladder, the
# bans, the brain's logs). Arguments are the game's (+set ...) and come after duel.cfg, so they win over it.
/qlbot2/server/config/watchdog.sh >/dev/null 2>&1 &
export QLX_LOG_DIR=/tmp/practice                           # minqlx.log beside server.log
# No powerups on any server (owner, 2026-10-09; server/plugin/powerups.py): the game's own switch is off for the first map too.
# The map pool (the maps of the vote at a game's end) is set on the command line and not only in duel.cfg: the game reads its pool
# before it runs duel.cfg, and the vote offered maps from the game's own list of 173 (owner, 2026-10-09). The pool is the ten duel
# maps in the duel factory (mappool_lab_duel.txt; the name is read by server/plugin/powerups.py). The server is 1v1 only.
# The plugins: the same on every server (server/plugin/; powerups and ratings are modules the others import), but the one-weapon
# modes (weaponmode, !weapon: a play-test tool, W-202) are the local play test's only: a public server (DUEL_PUBLIC=1) runs without them,
# as the public image did before them (branch server-public).
PLUGINS="botctl, banlist, ladder, banter, botmode, duelbot"
[ "${DUEL_PUBLIC:-}" = "1" ] || PLUGINS="$PLUGINS, weaponmode"
cd /ql
./run_server_x64_minqlx.sh \
    +set net_ip 0.0.0.0 \
    +set net_port 27960 \
    +set fs_homepath /ql/home \
    +set qlx_plugins "$PLUGINS" \
    +set qlx_pluginsPath /ql/minqlx-plugins \
    +set qlx_database none \
    +set qlx_owner "${QLX_OWNER:-}" \
    +set zmq_stats_enable 1 \
    +set zmq_stats_password "lab" \
    +set zmq_rcon_enable 1 \
    +set zmq_rcon_ip 127.0.0.1 \
    +set zmq_rcon_password "lab" \
    +set bot_enable 1 \
    +set bot_nochat 1 \
    +set g_spawnItemPowerup 0 \
    +set sv_mapPoolFile mappool_lab_duel.txt \
    +exec duel.cfg \
    "$@" \
    +map "${LAB_MAP:-bloodrun}" duel 2>&1 | tee -a /tmp/practice/server.log
exit ${PIPESTATUS[0]}
