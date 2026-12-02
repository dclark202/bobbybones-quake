r"""2.3a's train.cmd and aim2_env.cmd (docs/runs/2.3/2.3a/CARD.md; the build's brief of 2026-11-23): 2.2e's command as it ran
(docs/runs/2.2/2.2e/train.cmd), every setting as it ran, with:
  --run duel_gru_2_3a, --minutes and --max-updates as given (start.ps1: the minutes to 08:00 on 11-24; the updates a bound never reached);
                   --win-scale-items K_I --win-scale-fight K_F (change 10: measured again on the start's games under 2.3a's command, win_scale_23a.json)
  IN  (changes 1-8) the races: RACE=1, RACE_P=<share> (the races' share of the playing time, held for the run; live), RACE_OWN=1 (change 8, live,
                   1 from the start), RACE_GHOSTS=<run folder>\race_ghosts.json (the ghost table the watcher's side process writes every 10 updates)
  IN  (change 9)   AUTO_HOP=0: a jump needs a press (a held jump key does not jump again at a landing)
  OUT (change 11)  the rail drill: RDRILL_P 0.10 -> 0 (RDRILL=1 stays: the trainer's channel for the races, and 2.2e's start file's drill vector
                   loads as it was, never added outside a drill)
  KEPT             everything else of 2.2e: aim4 (aim2_env.cmd as 2.2e's, written again from tools/aim2_levels.py TABLE4), RAIL_PICK_PAY 0,
                   RAIL_FAR_PAY 0.2, the lever, the pay split, the judge that reads the items (2.2b's accepted refit), firing free
    python docs/runs/2.3/2.3a/make_files.py <minutes> <max updates> --race-p P --win-scale-items K --win-scale-fight K"""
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
KI, KF = float(arg_("--win-scale-items", "1")), float(arg_("--win-scale-fight", "1"))
RACE_P = arg_("--race-p", "0.20")
assert int(MIN) > 0 and int(UPDATES) > 0, (MIN, UPDATES)
assert 0.0 < float(RACE_P) <= 0.6, RACE_P
IP_ = json.load(open(os.path.join(REPO, "docs/runs/2.2/2.2b/items_22b.json"), encoding="utf-8"))
assert IP_.get("accepted") is True, "the items' fit was not accepted: no start (the item-blind judge is never the pay)"
assert KI >= 1.0 and KF >= 1.0, "the win scales are at least 1 (rule 14: the win part at least the flat part's size)"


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
assert len(re.findall(r"--minutes \d+ --max-updates \d+ --gamma 0.999 ", c)) == 1      # (the races' progress pay uses the trainer's gamma: RACE_GAMMA 0.999)
c = re.sub(r"--minutes \d+ --max-updates \d+ --gamma ", "--minutes {} --max-updates {} --gamma ".format(MIN, UPDATES), c)
assert len(re.findall(r"--win-scale-items \S+ --win-scale-fight \S+ ", c)) == 1
c = re.sub(r"--win-scale-items \S+ --win-scale-fight \S+ ", "--win-scale-items {:g} --win-scale-fight {:g} ".format(KI, KF), c)
assert c.count("--run duel_gru_2_2e ") == 1
c = c.replace("--run duel_gru_2_2e ", "--run duel_gru_2_3a ")
assert c.count("--react-ms {} --acquire-ms {} ".format(RM4, AM4)) == 1, "2.2e's command is not at aim4's delays"
for x_ in ("--env duel_env_ffa22c ", "--head2-wpg 0 ", "--h2-freeze 1 ", "--h2-wsc-freeze 1 ", "--h2-choice-warm 10 ", "--h2-wadd 1 ", "--fgt-gate -30 ",
           "--fgt-g 0 ", "--fgt-w 0 ", "--practice-p 0 ", "--head2-pay items_win ", "--fight22 1 ", "--lr-warm 60 ", "--lr-warm-start 26519 ",
           "--lever 1 --lev-g 1 --lev-from 10 ", "--kl-heads 1 "):
    assert c.count(x_) == 1, "2.2e's command lacks " + x_
# (2.2e's own start windows, for a start of 2.2e from a converted network, are over: 2.3a starts where 2.2e ended. The trainer counts them from
#  this run's first update, so they are set to what 2.2e played at its end: the item picker's choice lesson on from the first update (--h2-choice-warm 0,
#  so --h2-freeze holds nothing), the lever at LEV_G from the first rollout (--lev-from 0), the command's start values the live file's (2.2e's ramp
#  ended at H2_WADD 0 and FGT_GATE 0): --h2-wadd 0 --fgt-gate 0)
for a_, b_ in (("--h2-choice-warm 10 ", "--h2-choice-warm 0 "), ("--lev-from 10 ", "--lev-from 0 "), ("--h2-wadd 1 ", "--h2-wadd 0 "), ("--fgt-gate -30 ", "--fgt-gate 0 ")):
    assert c.count(a_) == 1, a_
    c = c.replace(a_, b_)
lines[cl_[0]] = c
t = "\n".join(x if x.startswith("rem") else x.replace("duel_gru_2_2e", "duel_gru_2_3a") for x in lines)
setv("RDRILL_P", "0")                                        # (change 11: the rail drill off; RDRILL=1 kept)
setv("AUTO_HOP", "0")                                        # (change 9)
for n_ in ("AIM3_SIZE_A", "AIM3_SIZE_B", "AIM3_PURSUIT_TAU", "AIM3_PURSUIT_GAIN", "AIM3_FIX_TAU", "AIM3_LEAD", "AIM3_RELOAD", "AIM3", "AIM3_W",
           "VEL_DELAY_MS", "VEL_WEBER", "RANGE_WEBER"):
    assert re.findall(r"^set {}=(.*)$".format(n_), t, re.M) == [str(AIM4[n_])], (n_, re.findall(r"^set {}=(.*)$".format(n_), t, re.M), AIM4[n_])
for n_, v_ in (("RDRILL", "1"), ("RAIL_PICK_PAY", "0"), ("RAIL_FAR_PAY", "0.2"), ("CONTEST", "1"), ("CONTEST_LOG", "1"), ("CONTEST_W", "0"), ("CEDE_W", "0"),
               ("RAIL_CHAIN", "1"), ("RAIL_LINE_PAY", "0"), ("NEAR_PAY", "0"), ("NEAR_MISS", "1"), ("AHEAD_IN", "1"), ("FIGHT_SPLIT", "22c"),
               ("RAIL_FAR_LO", "500"), ("RAIL_FAR_HI", "800"), ("RAIL_WOULD", "1"), ("FREE_SEE", "1"), ("PAY_SPLIT", "1"), ("JUMP_EVERY", "1")):
    assert re.findall(r"^set {}=(.*)$".format(n_), t, re.M) == [v_], (n_, re.findall(r"^set {}=(.*)$".format(n_), t, re.M))
assert not re.search(r"^set (RACE|RACE_P|RACE_OWN|RACE_ALL|RACE_FIX|RACE_GHOSTS|RACE_LEGS|RACE_LOG|RACE_LOG_DIR|RDRILL_ALL)=", t, re.M)
NEW_SETS = ("set RACE=1\nset RACE_P={}\nset RACE_OWN=1\nset RACE_GHOSTS=%ROOT%\\data\\sim_runs\\duel_gru_2_3a\\race_ghosts.json\n"
            "set RACE_LOG=1\nset RACE_LOG_DIR=%ROOT%\\data\\sim_runs\\duel_gru_2_3a\\races\n".format(RACE_P))   # (the owner's addition: the races' rows and paths, logging only)
sub("set ROOT=%~dp0..\\..\\..\\..\ncd /d %ROOT%\n", "set ROOT=%~dp0..\\..\\..\\..\ncd /d %ROOT%\n" + NEW_SETS)
sub("rem the repo root: this file lives in docs\\runs\\2.2\\2.2e\\",
    "rem ==== 2.3a (owner, 2026-11-23: \"build and start now, it can go until 8am tomorrow. rail drill off (keep it off for now). 20% race share\"; "
    "docs/runs/2.3/2.3a/CARD.md): movement learnt by racing, from 2.2e's end with its optimizer. 2.2e's command with: run duel_gru_2_3a; --minutes {}; "
    "--max-updates {}; --win-scale-items {:g} --win-scale-fight {:g} (change 10); RACE=1 RACE_P={} RACE_OWN=1 RACE_GHOSTS (the races, changes 1-8; live); "
    "AUTO_HOP=0 (change 9); RDRILL_P 0 (change 11, RDRILL=1 kept). Made by make_files.py.\n"
    "rem the repo root: this file lives in docs\\runs\\2.3\\2.3a\\".format(MIN, UPDATES, KI, KF, RACE_P))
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
open(os.path.join(HERE, "aim2_env.cmd"), "w", encoding="ascii", newline="").write(a2_.replace("(2.2e, owner 2026-11-19", "(2.2e and 2.3a, owner 2026-11-19"))

sys.path.insert(0, os.path.join(REPO, "tools", "run"))
import check_settings as CS  # noqa: E402
E_, A_ = CS.read_cmd(os.path.join(HERE, "train.cmd"))
bad_ = {k_: (E_.get(k_), v_) for k_, v_ in AIM4.items() if not CS.same(E_.get(k_, "<unset>"), v_)}
assert not bad_, "the command as read is not aim4: {}".format(bad_)
assert CS.same(A_["--react-ms"], RM4) and CS.same(A_["--acquire-ms"], AM4), (A_["--react-ms"], A_["--acquire-ms"])
print("wrote train.cmd and aim2_env.cmd: --minutes {} --max-updates {}; win scales {:g} {:g}; RACE=1 RACE_P={} RACE_OWN=1; AUTO_HOP=0; RDRILL_P=0; "
      "aim4 as 2.2e ({} names, {} / {} ms); the judge's guard: {}".format(MIN, UPDATES, KI, KF, RACE_P, len(AIM4), RM4, AM4, why_))
