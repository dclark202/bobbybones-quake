#!/bin/bash
# Kill the server if it is truly hung:
#   1. Its main thread's CPU time stops advancing for 90 s (3 checks x 30 s).
#   2. It stops answering local UDP getstatus queries for 120 s (4 checks x 30 s) — catches swap-thrashing
#      and GIL/engine stalls where CPU ticks still advance.
# The container then restarts and re-sets itself up.
sleep 120
last=""; stuck=0; unresp=0
while true; do
    sleep 30
    pid=$(pgrep -f qzeroded | head -1)
    [ -z "$pid" ] && continue
    if [ -f /tmp/practice/restart.flag ]; then          # the tuning coach wants fresh bot files loaded
        rm -f /tmp/practice/restart.flag
        echo "$(date -u) restart requested (new candidate)" >> /tmp/practice/watchdog.log
        kill -9 "$pid"; last=""; stuck=0; unresp=0; continue
    fi
    t=$(awk '{print $14 + $15}' /proc/$pid/task/$pid/stat 2>/dev/null)
    if [ -n "$last" ] && [ "$t" = "$last" ]; then
        stuck=$((stuck + 1))
        echo "$(date -u) server CPU time not advancing ($stuck)" >> /tmp/practice/watchdog.log
        if [ "$stuck" -ge 3 ]; then
            echo "$(date -u) server hung (0 CPU ticks) - killing it so the container restarts" >> /tmp/practice/watchdog.log
            kill -9 "$pid"; stuck=0; unresp=0; last=""; continue
        fi
    else
        stuck=0
    fi
    last=$t
    port=$(tr '\0' '\n' < /proc/$pid/cmdline 2>/dev/null | awk '$0=="net_port"{getline; p=$0} END{print (p ? p : 27960)}')
    if python3 -c "import socket,sys; s=socket.socket(socket.AF_INET,socket.SOCK_DGRAM); s.settimeout(4.0); s.sendto(b'\xff\xff\xff\xffgetstatus\n',('127.0.0.1',int(sys.argv[1]))); d=s.recv(4096); sys.exit(0 if b'statusResponse' in d else 1)" "$port" 2>/dev/null; then
        unresp=0
    else
        unresp=$((unresp + 1))
        mem=$(awk '/^(VmRSS|VmSwap):/{printf "%s %s %s; ", $1, $2, $3}' /proc/$pid/status 2>/dev/null)
        echo "$(date -u) server UDP $port unresponsive ($unresp/4) $mem" >> /tmp/practice/watchdog.log
        if [ "$unresp" -ge 4 ]; then
            echo "$(date -u) server hung (UDP unresponsive 120 s) - killing it so the container restarts" >> /tmp/practice/watchdog.log
            kill -9 "$pid"; stuck=0; unresp=0; last=""; continue
        fi
    fi
done
