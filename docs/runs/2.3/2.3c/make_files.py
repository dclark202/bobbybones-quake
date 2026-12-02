r"""2.3c's train.cmd and aim2_env.cmd (docs/runs/2.3/2.3c/CARD.md; the build's brief of 2026-11-25): 2.2e's command as it ran
(docs/runs/2.2/2.2e/train.cmd), every setting as it ran, with:
  --run duel_gru_2_3c, --minutes and --max-updates as given (the owner's length: 12 hours, --minutes 720; the updates a bound never reached);
                   --win-scale-items K_I --win-scale-fight K_F (rule 14: measured again on the start's games under 2.3c's command, win_scale_23c.json)
  2.2e's START WINDOWS OVER (as 2.3a: 2.3c starts where 2.2e ended): --h2-choice-warm 0, --lev-from 0, --h2-wadd 0, --fgt-gate 0
  IN  (change 1)   the item picker's nearby rows: NEAR23=1 (the simulator), --near23 1 --near-rows 0 (live NEAR_ROWS, ramp_23c.py: 0 -> 1 over
                   updates 0 to 10)
  IN  (change 2)   every pickup pays: PICK23=1, SMALL_W=1 (live)
  IN  (change 3)   the way pay: WAY23=1 (the worth by the table), --intent-seek 1.0 -> 0.5 (--item-reward stays 0: the old item_reward path pays nothing)
  IN  (change 4)   one value estimate per pay part: --value-parts 1
  IN  (change 5)   the old fight-outcome aux head beside the tracker's readouts: --aux-heads place,near -> place,near,fight (--aux-trunk 0 as before)
  IN  (change 6)   AUTO_HOP=0
  IN  (counters)   EASY_LOG=1, STUCK_LOG=1 (logging only)
  OUT              the rail drill: RDRILL_P 0.10 -> 0 (RDRILL=1 stays: 2.2e's start file's drill vector loads as it was, never added outside a drill)
  KEPT             everything else of 2.2e: aim4 (aim2_env.cmd as 2.2e's), RAIL_PICK_PAY 0, RAIL_FAR_PAY 0.2, the lever, the pay split, the judge
                   that reads the items (2.2b's accepted refit), firing free, KEY_RATE 8
    python docs/runs/2.3/2.3c/make_files.py <minutes> <max updates> --win-scale-items K --win-scale-fight K"""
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
assert int(MIN) > 0 and int(UPDATES) > 0, (MIN, UPDATES)
IP_ = json.load(open(os.path.join(REPO, "docs/runs/2.2/2.2b/items_22b.json"), encoding="utf-8"))
assert IP_.get("accepted") is True, "the items' fit was not accepted: no start (the item-blind judge is never the pay)"
assert KI >= 1.0 and KF >= 1.0, "the win scales are at least 1 (rule 14: the win part at least the flat part's size)"


def setv(name, val):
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
assert len(re.findall(r"--win-scale-items \S+ --win-scale-fight \S+ ", c)) == 1
c = re.sub(r"--win-scale-items \S+ --win-scale-fight \S+ ", "--win-scale-items {:g} --win-scale-fight {:g} ".format(KI, KF), c)
assert c.count("--run duel_gru_2_2e ") == 1
c = c.replace("--run duel_gru_2_2e ", "--run duel_gru_2_3c ")
assert c.count("--react-ms {} --acquire-ms {} ".format(RM4, AM4)) == 1, "2.2e's command is not at aim4's delays"
for x_ in ("--env duel_env_ffa22c ", "--head2-wpg 0 ", "--h2-freeze 1 ", "--h2-wsc-freeze 1 ", "--h2-choice-warm 10 ", "--h2-wadd 1 ", "--fgt-gate -30 ",
           "--fgt-g 0 ", "--fgt-w 0 ", "--practice-p 0 ", "--head2-pay items_win ", "--fight22 1 ", "--lr-warm 60 ", "--lr-warm-start 26519 ",
           "--lever 1 --lev-g 1 --lev-from 10 ", "--kl-heads 1 ", "--held 1 ", "--item-reward 0 ", "--aux-trunk 0 "):
    assert c.count(x_) == 1, "2.2e's command lacks " + x_
for a_, b_ in (("--h2-choice-warm 10 ", "--h2-choice-warm 0 "), ("--lev-from 10 ", "--lev-from 0 "), ("--h2-wadd 1 ", "--h2-wadd 0 "),
               ("--fgt-gate -30 ", "--fgt-gate 0 "),
               ("--intent-seek 1.0 ", "--intent-seek 0.5 "),                                 # (change 3)
               ("--aux-heads place,near ", "--aux-heads place,near,fight ")):               # (change 5)
    assert c.count(a_) == 1, a_
    c = c.replace(a_, b_)
assert "--near23" not in c and "--value-parts" not in c
c = c.replace("--lever 1 --lev-g 1 --lev-from 0 ", "--lever 1 --lev-g 1 --lev-from 0 --near23 1 --near-rows 0 --value-parts 1 ")   # (changes 1, 4)
assert c.count("--near23 1 --near-rows 0 --value-parts 1 ") == 1
lines[cl_[0]] = c
t = "\n".join(x if x.startswith("rem") else x.replace("duel_gru_2_2e", "duel_gru_2_3c") for x in lines)
setv("RDRILL_P", "0")
setv("AUTO_HOP", "0")                                        # (change 6)
for n_ in ("AIM3_SIZE_A", "AIM3_SIZE_B", "AIM3_PURSUIT_TAU", "AIM3_PURSUIT_GAIN", "AIM3_FIX_TAU", "AIM3_LEAD", "AIM3_RELOAD", "AIM3", "AIM3_W",
           "VEL_DELAY_MS", "VEL_WEBER", "RANGE_WEBER"):
    assert re.findall(r"^set {}=(.*)$".format(n_), t, re.M) == [str(AIM4[n_])], (n_, re.findall(r"^set {}=(.*)$".format(n_), t, re.M), AIM4[n_])
for n_, v_ in (("RDRILL", "1"), ("RAIL_PICK_PAY", "0"), ("RAIL_FAR_PAY", "0.2"), ("CONTEST", "1"), ("CONTEST_LOG", "1"), ("CONTEST_W", "0"), ("CEDE_W", "0"),
               ("RAIL_CHAIN", "1"), ("RAIL_LINE_PAY", "0"), ("NEAR_PAY", "0"), ("NEAR_MISS", "1"), ("AHEAD_IN", "1"), ("FIGHT_SPLIT", "22c"),
               ("RAIL_FAR_LO", "500"), ("RAIL_FAR_HI", "800"), ("RAIL_WOULD", "1"), ("FREE_SEE", "1"), ("PAY_SPLIT", "1"), ("JUMP_EVERY", "1"),
               ("ITEM_PT_LO", "0.004"), ("ITEM_PT_HI", "0.002"), ("ITEM_DECAY", "0.002"), ("SM_ITEMS", "1"), ("SM_PASS", "1"), ("ITEM_BELIEF", "1"),
               ("KEY_RATE", "8"), ("BIG_PICK_SEQ", "0.10,0.06,0.05")):
    assert re.findall(r"^set {}=(.*)$".format(n_), t, re.M) == [v_], (n_, re.findall(r"^set {}=(.*)$".format(n_), t, re.M))
assert not re.search(r"^set (RACE|RACE_P|RACE_OWN|RACE_B|NEAR23|PICK23|WAY23|SMALL_W|EASY_LOG|STUCK_LOG)=", t, re.M)
NEW_SETS = ("set NEAR23=1\nset PICK23=1\nset WAY23=1\nset SMALL_W=1\nset EASY_LOG=1\nset STUCK_LOG=1\n")
sub("set ROOT=%~dp0..\\..\\..\\..\ncd /d %ROOT%\n", "set ROOT=%~dp0..\\..\\..\\..\ncd /d %ROOT%\n" + NEW_SETS)
sub("rem the repo root: this file lives in docs\\runs\\2.2\\2.2e\\",
    "rem ==== 2.3c (owner, 2026-11-25: \"Yes to all, write card build and start\"; docs/runs/2.3/2.3c/CARD.md): he takes every easy item he sees, from "
    "2.2e's end with its optimizer. 2.2e's command with: run duel_gru_2_3c; --minutes {}; --max-updates {}; --win-scale-items {:g} --win-scale-fight {:g} "
    "(rule 14); 2.2e's start windows over (--h2-choice-warm 0 --lev-from 0 --h2-wadd 0 --fgt-gate 0); NEAR23=1 --near23 1 --near-rows 0 (change 1, "
    "live NEAR_ROWS); PICK23=1 SMALL_W=1 (change 2); WAY23=1 --intent-seek 0.5 (change 3); --value-parts 1 (change 4); --aux-heads place,near,fight "
    "(change 5); AUTO_HOP=0 (change 6); EASY_LOG=1 STUCK_LOG=1 (counters); RDRILL_P 0. Made by make_files.py.\n"
    "rem the repo root: this file lives in docs\\runs\\2.3\\2.3c\\".format(MIN, UPDATES, KI, KF))
assert re.findall(r"^set JUDGE_ITEMS=(.*)$", t, re.M) == ["%ROOT%\\docs\\runs\\2.2\\2.2b\\items_22b.json"], "JUDGE_ITEMS: 2.2b's accepted refit"
cl_ = [x for x in t.split("\n") if "train_duel_rnn.py" in x and not x.startswith("rem")]
assert len(cl_) == 1 and "/affinity C03C3 " in cl_[0]
for n_ in ("SHOT_COST", "BLIND_FIRE_W", "BLIND_RL_DMG", "COST_FIRE_W"):
    assert re.findall(r"^set {}=(\S*)$".format(n_), t, re.M) == ["0"], n_
assert not re.search(r"^set (DESC_OX|COMBAT|INSTR|KEEP_ZONE|KEEP_SIG)=", t, re.M)
assert not any("duel_gru_2_2e" in x or "2.2\\2.2e" in x for x in t.split("\n") if not x.startswith("rem")), "a line still names 2.2e's run"
env_ = {m_.group(1): m_.group(2).strip() for m_ in re.finditer(r"(?im)^set ([A-Za-z0-9_]+)=(.*)$", t)}
ok_, why_ = JG.check(env_, None, REPO)
assert ok_, why_
assert "call %~dp0aim2_env.cmd" in t
open(os.path.join(HERE, "train.cmd"), "w", encoding="ascii", newline="").write(t.replace("\n", "\r\n"))
a2_ = open(os.path.join(SRC, "aim2_env.cmd"), encoding="ascii").read()
open(os.path.join(HERE, "aim2_env.cmd"), "w", encoding="ascii", newline="").write(a2_.replace("(2.2e, owner 2026-11-19", "(2.2e and 2.3c, owner 2026-11-19"))

sys.path.insert(0, os.path.join(REPO, "tools", "run"))
import check_settings as CS  # noqa: E402
E_, A_ = CS.read_cmd(os.path.join(HERE, "train.cmd"))
bad_ = {k_: (E_.get(k_), v_) for k_, v_ in AIM4.items() if not CS.same(E_.get(k_, "<unset>"), v_)}
assert not bad_, "the command as read is not aim4: {}".format(bad_)
assert CS.same(A_["--react-ms"], RM4) and CS.same(A_["--acquire-ms"], AM4), (A_["--react-ms"], A_["--acquire-ms"])
print("wrote train.cmd and aim2_env.cmd: --minutes {} --max-updates {}; win scales {:g} {:g}; NEAR23 PICK23 WAY23 SMALL_W=1 EASY_LOG STUCK_LOG; "
      "--near23 1 --near-rows 0 --value-parts 1 --intent-seek 0.5 --aux-heads place,near,fight; AUTO_HOP=0; RDRILL_P=0; aim4 as 2.2e; the judge's guard: {}".format(
          MIN, UPDATES, KI, KF, why_))
