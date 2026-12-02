r"""2.3b's train.cmd and aim2_env.cmd (docs/runs/2.3/2.3b/CARD.md; the build's record BUILD.md): 2.2e's command as it ran
(docs/runs/2.2/2.2e/train.cmd), every setting as it ran, with:
  --run duel_gru_2_3b, --minutes and --max-updates as given (start.ps1: the minutes to its required -StopAt; the updates a bound never reached)
  2.2e's start windows over: --h2-choice-warm 0 --lev-from 0 --h2-wadd 0 --fgt-gate 0 (what 2.2e's last update played: the item picker's choice
                   lesson on, the lever at LEV_G 1 from the first rollout, H2_WADD 0, the token gate 0; BUILD.md "The start windows")
  IN  (changes 1-10) the races of 2.3b: RACE=1, RACE_B=1, RACE_P=<share> (live), RACE_A=<A> (race_scale_23b.json, change 4), RACE_REF=<run
                   folder>\race_ref.json (change 3: the reference times, made by the trainer from the races' log every update), RACE_OWN=0 (change 13:
                   the item picker's travel times stay the walker's), RACE_LOG=1 and RACE_LOG_DIR=<run folder>\races (the log the references are
                   made from; the owner's rows and paths). No ghost table (RACE_GHOSTS unset).
  IN  (change 11)  KEY_RATE=<key_rate_23b.json's KEY_RATE> (8 before; one value for training, the league, both seats of the checks, the export)
  IN  (change 12)  AUTO_HOP=0 (as 2.3a)
  OUT (change 13)  the rail drill: RDRILL_P 0 (RDRILL=1 stays: the trainer's channel for the races)
  KEPT             everything else of 2.2e: aim4, RAIL_PICK_PAY 0, RAIL_FAR_PAY 0.2, the lever, the pay split, the judge that reads the items (2.2b's
                   accepted refit), the win scales 1 and 1, firing free
    python docs/runs/2.3/2.3b/make_files.py <minutes> <max updates> --race-p P --race-a A --key-rate K"""
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.normpath(os.path.join(HERE, "..", "..", "..", ".."))
SRC = os.path.normpath(os.path.join(HERE, "..", "..", "2.2", "2.2e"))
sys.path.insert(0, os.path.join(REPO, "sim"))
sys.path.insert(0, os.path.join(REPO, "tools"))
import judge_guard as JG  # noqa: E402
import aim2_levels as AL  # noqa: E402

RM4, AM4, EV4 = AL.TABLE4["default"]
AIM4 = dict(AL.COMMON, **EV4)

t = open(os.path.join(SRC, "train.cmd"), encoding="ascii").read().replace("\r\n", "\n")
MIN, UPDATES = sys.argv[1], sys.argv[2]
arg_ = lambda n_, d_=None: sys.argv[sys.argv.index(n_) + 1] if n_ in sys.argv else d_   # noqa: E731
RACE_P = arg_("--race-p", "0.20")
RACE_A = arg_("--race-a")
KEY_RATE = arg_("--key-rate")
assert int(MIN) > 0 and int(UPDATES) > 0, (MIN, UPDATES)
assert 0.0 < float(RACE_P) <= 0.6, RACE_P
assert RACE_A is not None and float(RACE_A) > 0.0, "--race-a: change 4's A (race_scale_23b.json)"
assert KEY_RATE is not None and float(KEY_RATE) >= 8.0, "--key-rate: change 11 (key_rate_23b.json), never under 8"
IP_ = json.load(open(os.path.join(REPO, "docs/runs/2.2/2.2b/items_22b.json"), encoding="utf-8"))
assert IP_.get("accepted") is True, "the items' fit was not accepted: no start (the item-blind judge is never the pay)"


def setv(name, val):
    """a `set NAME=...` line of the command to this value (it must be there once)"""
    global t
    k_ = len(re.findall(r"^set {}=.*$".format(name), t, re.M))
    assert k_ == 1, (name, k_)
    t = re.sub(r"^set {}=.*$".format(name), "set {}={}".format(name, val), t, flags=re.M)


def sub(a, b, n=1):
    global t
    assert t.count(a) == n, (a, t.count(a))
    t = t.replace(a, b)


lines = t.split("\n")
cl_ = [i for i, x in enumerate(lines) if "train_duel_rnn.py" in x and not x.startswith("rem")]
assert len(cl_) == 1
c = lines[cl_[0]]
assert len(re.findall(r"--minutes \d+ --max-updates \d+ --gamma 0.999 ", c)) == 1
c = re.sub(r"--minutes \d+ --max-updates \d+ --gamma ", "--minutes {} --max-updates {} --gamma ".format(MIN, UPDATES), c)
assert len(re.findall(r"--win-scale-items 1 --win-scale-fight 1 ", c)) == 1, "2.2e's win scales are 1 and 1"
assert c.count("--run duel_gru_2_2e ") == 1
c = c.replace("--run duel_gru_2_2e ", "--run duel_gru_2_3b ")
assert c.count("--react-ms {} --acquire-ms {} ".format(RM4, AM4)) == 1, "2.2e's command is not at aim4's delays"
for x_ in ("--env duel_env_ffa22c ", "--head2-wpg 0 ", "--h2-freeze 1 ", "--h2-wsc-freeze 1 ", "--h2-choice-warm 10 ", "--h2-wadd 1 ", "--fgt-gate -30 ",
           "--fgt-g 0 ", "--fgt-w 0 ", "--practice-p 0 ", "--head2-pay items_win ", "--fight22 1 ", "--lr-warm 60 ", "--lr-warm-start 26519 ",
           "--lever 1 --lev-g 1 --lev-from 10 ", "--kl-heads 1 "):
    assert c.count(x_) == 1, "2.2e's command lacks " + x_
# (2.2e's own start windows were counted from 2.2e's first update and were over at its end (update 88): its last update played the item picker's
#  choice lesson on (--h2-choice-warm 10 < 88), the lever at LEV_G 1 (--lev-from 10 < 88), H2_WADD 0 and FGT_GATE 0 (its ramp's ends; metrics.jsonl
#  update 88 "fight.played"). The trainer counts the windows from this run's first update: they are set so the first update plays exactly that)
for a_, b_ in (("--h2-choice-warm 10 ", "--h2-choice-warm 0 "), ("--lev-from 10 ", "--lev-from 0 "), ("--h2-wadd 1 ", "--h2-wadd 0 "), ("--fgt-gate -30 ", "--fgt-gate 0 ")):
    assert c.count(a_) == 1, a_
    c = c.replace(a_, b_)
lines[cl_[0]] = c
t = "\n".join(x if x.startswith("rem") else x.replace("duel_gru_2_2e", "duel_gru_2_3b") for x in lines)
setv("RDRILL_P", "0")                                        # (change 13: the rail drill off; RDRILL=1 kept)
setv("AUTO_HOP", "0")                                        # (change 12)
setv("KEY_RATE", "{:g}".format(float(KEY_RATE)))             # (change 11)
for n_ in ("AIM3_SIZE_A", "AIM3_SIZE_B", "AIM3_PURSUIT_TAU", "AIM3_PURSUIT_GAIN", "AIM3_FIX_TAU", "AIM3_LEAD", "AIM3_RELOAD", "AIM3", "AIM3_W",
           "VEL_DELAY_MS", "VEL_WEBER", "RANGE_WEBER"):
    assert re.findall(r"^set {}=(.*)$".format(n_), t, re.M) == [str(AIM4[n_])], (n_, re.findall(r"^set {}=(.*)$".format(n_), t, re.M), AIM4[n_])
for n_, v_ in (("RDRILL", "1"), ("RAIL_PICK_PAY", "0"), ("RAIL_FAR_PAY", "0.2"), ("CONTEST", "1"), ("CONTEST_LOG", "1"), ("CONTEST_W", "0"), ("CEDE_W", "0"),
               ("RAIL_CHAIN", "1"), ("RAIL_LINE_PAY", "0"), ("NEAR_PAY", "0"), ("NEAR_MISS", "1"), ("AHEAD_IN", "1"), ("FIGHT_SPLIT", "22c"),
               ("RAIL_FAR_LO", "500"), ("RAIL_FAR_HI", "800"), ("RAIL_WOULD", "1"), ("FREE_SEE", "1"), ("PAY_SPLIT", "1"), ("JUMP_EVERY", "1")):
    assert re.findall(r"^set {}=(.*)$".format(n_), t, re.M) == [v_], (n_, re.findall(r"^set {}=(.*)$".format(n_), t, re.M))
assert not re.search(r"^set (RACE|RACE_P|RACE_OWN|RACE_ALL|RACE_FIX|RACE_GHOSTS|RACE_LEGS|RACE_LOG|RACE_LOG_DIR|RACE_B|RACE_A|RACE_REF|RDRILL_ALL)=", t, re.M)
NEW_SETS = ("set RACE=1\nset RACE_B=1\nset RACE_P={}\nset RACE_A={}\nset RACE_OWN=0\n"
            "set RACE_REF=%ROOT%\\data\\sim_runs\\duel_gru_2_3b\\race_ref.json\n"
            "set RACE_LOG=1\nset RACE_LOG_DIR=%ROOT%\\data\\sim_runs\\duel_gru_2_3b\\races\n").format(RACE_P, RACE_A)
sub("set ROOT=%~dp0..\\..\\..\\..\ncd /d %ROOT%\n", "set ROOT=%~dp0..\\..\\..\\..\ncd /d %ROOT%\n" + NEW_SETS)
sub("rem the repo root: this file lives in docs\\runs\\2.2\\2.2e\\",
    "rem ==== 2.3b (owner, 2026-11-24: \"I want rocket jumping to be part of it though\"; the stop time is start.ps1's -StopAt; "
    "docs/runs/2.3/2.3b/CARD.md): speed, the standard jumps and rocket jumps by racing against the clock, from 2.2e's end with its optimizer. 2.2e's "
    "command with: run duel_gru_2_3b; --minutes {}; --max-updates {}; 2.2e's start windows over (--h2-choice-warm 0 --lev-from 0 --h2-wadd 0 --fgt-gate 0); "
    "RACE=1 RACE_B=1 RACE_P={} RACE_A={} RACE_REF RACE_OWN=0 RACE_LOG (the races of 2.3b, changes 1-10); KEY_RATE={} (change 11); AUTO_HOP=0 (change 12); "
    "RDRILL_P 0 (change 13, RDRILL=1 kept). Made by make_files.py.\n"
    "rem the repo root: this file lives in docs\\runs\\2.3\\2.3b\\".format(MIN, UPDATES, RACE_P, RACE_A, KEY_RATE))
assert re.findall(r"^set JUDGE_ITEMS=(.*)$", t, re.M) == ["%ROOT%\\docs\\runs\\2.2\\2.2b\\items_22b.json"], "JUDGE_ITEMS: 2.2b's accepted refit"
cl_ = [x for x in t.split("\n") if "train_duel_rnn.py" in x and not x.startswith("rem")]
assert len(cl_) == 1 and "/affinity C03C3 " in cl_[0]
for n_ in ("SHOT_COST", "BLIND_FIRE_W", "BLIND_RL_DMG", "COST_FIRE_W"):          # (no firing cost)
    assert re.findall(r"^set {}=(\S*)$".format(n_), t, re.M) == ["0"], n_
assert not re.search(r"^set (DESC_OX|COMBAT|INSTR|KEEP_ZONE|KEEP_SIG)=", t, re.M)
assert not any("duel_gru_2_2e" in x or "2.2\\2.2e" in x for x in t.split("\n") if not x.startswith("rem")), "a line still names 2.2e's run"
env_ = {m_.group(1): m_.group(2).strip() for m_ in re.finditer(r"(?im)^set ([A-Za-z0-9_]+)=(.*)$", t)}
ok_, why_ = JG.check(env_, None, REPO)
assert ok_, why_
assert "call %~dp0aim2_env.cmd" in t
open(os.path.join(HERE, "train.cmd"), "w", encoding="ascii", newline="").write(t.replace("\n", "\r\n"))
a2_ = open(os.path.join(SRC, "aim2_env.cmd"), encoding="ascii").read()
open(os.path.join(HERE, "aim2_env.cmd"), "w", encoding="ascii", newline="").write(a2_.replace("(2.2e, owner 2026-11-19", "(2.2e and 2.3b, owner 2026-11-19"))

sys.path.insert(0, os.path.join(REPO, "tools", "run"))
import check_settings as CS  # noqa: E402
E_, A_ = CS.read_cmd(os.path.join(HERE, "train.cmd"))
bad_ = {k_: (E_.get(k_), v_) for k_, v_ in AIM4.items() if not CS.same(E_.get(k_, "<unset>"), v_)}
assert not bad_, "the command as read is not aim4: {}".format(bad_)
assert CS.same(A_["--react-ms"], RM4) and CS.same(A_["--acquire-ms"], AM4), (A_["--react-ms"], A_["--acquire-ms"])
print("wrote train.cmd and aim2_env.cmd: --minutes {} --max-updates {}; RACE=1 RACE_B=1 RACE_P={} RACE_A={} RACE_OWN=0 RACE_REF RACE_LOG; KEY_RATE={}; AUTO_HOP=0; "
      "RDRILL_P=0; aim4 as 2.2e ({} names, {} / {} ms); the judge's guard: {}".format(MIN, UPDATES, RACE_P, RACE_A, KEY_RATE, len(AIM4), RM4, AM4, why_))
