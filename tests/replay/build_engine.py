"""Build the physics engine's library from game/engine (MSVC), on cores 14 to 17, no window.

    python -m tests.replay.build_engine <output folder>"""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
from tests.replay.common import pin, child_flags  # noqa: E402

if __name__ == "__main__":
    pin()
    out = os.path.abspath(sys.argv[1])
    os.makedirs(out, exist_ok=True)
    p = subprocess.run(["cmd", "/c", os.path.join(ROOT, "game", "engine", "build.bat"), out], capture_output=True, text=True,
                       creationflags=child_flags())
    print(p.stdout[-4000:], p.stderr[-2000:])
    sys.exit(p.returncode)
