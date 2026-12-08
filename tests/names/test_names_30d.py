"""(3.0d, W-059 stage 2b) One test per name 3.0d added or made per seat (CLAUDE.md rule 8), in the names' suite: each name's own test is a
script of tests/d30/ (it builds the games it needs, one game a process, and prints the numbers it checks); here each is run and its
result asserted. Feeds: whether 3.0d's new inputs, its per-player settings and its game changes do what their names say.

Names and their tests:
- the per-player hand and keys, a value a seat (MOTOR_NOISE, MOTOR_BASE, PAD_DEG, HB_CODIR, FIRE_HOLD, KEY_BURST, KEY_EVERY,
  KEY_RATE, KEY_SETS), a save's block laid over a seat, 3.0c's values for a block without 3.0d's names (AIM_DICE_MEMORY_MS,
  HOLD_TARGETS kept a seat): tests/d30/test_seat_settings.py
- ENEMY_WAY ("the enemy" leads to the believed place; sight marks the arrival only; the hunt ends at his death):
  tests/d30/test_enemy_way.py
- HEAR_TREND, 'coming or going', 'trend known', NOISE_DELAYED, ENEMY_ITEM_SEEN: tests/d30/test_faults_30d.py (and the trend's
  arithmetic, HEAR_TREND_ERROR, HEAR_TREND_WINDOW: tests/d30/test_hearing_trend.py)
- the seven slide inputs: tests/d30/test_inputs_slide.py
- the keys that will play under each seat's own fingers: tests/d30/test_keys_will_play.py"""
import os
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
FLAGS = (getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0)) if os.name == "nt" else 0


def run(module, *args):
    r = subprocess.run([sys.executable, "-m", module] + list(args), cwd=ROOT, capture_output=True, text=True, creationflags=FLAGS)
    print(r.stdout[-6000:])
    return r


@pytest.mark.parametrize("module,args", [
    ("tests.d30.test_seat_settings", ()),
    ("tests.d30.test_enemy_way", ("--jobs", "1")),
    ("tests.d30.test_faults_30d", ()),
    ("tests.d30.test_hearing_trend", ()),
    ("tests.d30.test_inputs_slide", ()),
    ("tests.d30.test_keys_will_play", ("--jobs", "1")),
])
def test_name(module, args):
    r = run(module, *args)
    assert r.returncode == 0 and "0 failure(s)" in r.stdout, r.stdout[-3000:] + r.stderr[-3000:]
