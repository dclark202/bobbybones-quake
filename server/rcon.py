"""A console command to the play-test server, from inside its container (the game's zmq rcon on 127.0.0.1, server/config/entrypoint.sh's password):

    docker exec <container> python3 /qlbot2/server/rcon.py "set timelimit 5" "allready"

Used by check (c) to start a real game against the game's own bot (the plugin's F3 waits for a person). Prints what the game answers for
two seconds after the last command."""
import sys
import time
import uuid

import zmq


def main():
    ctx = zmq.Context()
    s = ctx.socket(zmq.DEALER)
    s.setsockopt(zmq.PLAIN_USERNAME, b"rcon")
    s.setsockopt(zmq.PLAIN_PASSWORD, b"lab")
    s.setsockopt(zmq.IDENTITY, uuid.uuid1().hex.encode())
    s.connect("tcp://127.0.0.1:28960")
    s.send(b"register")
    for cmd in sys.argv[1:]:
        s.send(cmd.encode())
        time.sleep(0.3)
    end = time.time() + 2.0
    while time.time() < end:
        if s.poll(200):
            print(s.recv().decode(errors="replace").rstrip())
    s.close(0)
    ctx.term()


if __name__ == "__main__":
    main()
