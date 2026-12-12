#!/bin/bash
# Sourced by server/stop.sh and server/checks.sh: what a container on this PC is, read from docker inspect alone (nothing changed).
#   started_here <container>   prints how it is known that this repository's start started it, or returns 1:
#                              the label qlbot2.start=server/start.sh (every container server/start.sh starts since 2026-12-11), or,
#                              for one started before the label (qlduel_v30d, by the old server/start_30d.sh), the environment both
#                              start scripts set (BOBBY_SAVE=/save/policy.pt and a BOBBY_RUN) on an image of the repository qlbot
#   env_of <container> <VAR>   the value of one variable of its environment (empty when it has none)
#   bind_src <container> <dst> the folder or file on the PC mounted at <dst> in it (C:/... as docker was given it)

started_here() {
    local c="$1" lab img
    lab="$(docker inspect -f '{{index .Config.Labels "qlbot2.start"}}' "$c" 2>/dev/null)" || return 1
    if [ "$lab" = "server/start.sh" ]; then echo "its label qlbot2.start=server/start.sh"; return 0; fi
    img="$(docker inspect -f '{{.Config.Image}}' "$c")"
    if [ "$(env_of "$c" BOBBY_SAVE)" = "/save/policy.pt" ] && [ -n "$(env_of "$c" BOBBY_RUN)" ] && [ "${img%%:*}" = "qlbot" ]; then
        echo "no label (started before 2026-12-11): the environment this repository's start scripts set (BOBBY_SAVE, BOBBY_RUN) on image $img"
        return 0
    fi
    return 1
}

env_of() {
    docker inspect -f '{{range .Config.Env}}{{println .}}{{end}}' "$1" | tr -d '\r' | grep "^$2=" | head -1 | cut -d= -f2-
}

bind_src() {
    local b
    while IFS= read -r b; do
        b="${b%$'\r'}"; b="${b%:ro}"; b="${b%:rw}"
        case "$b" in *":$2") echo "${b%:$2}"; return 0 ;; esac
    done < <(docker inspect -f '{{range .HostConfig.Binds}}{{println .}}{{end}}' "$1")
    return 1
}
