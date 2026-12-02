r"""Build 2.4d's train.cmd and aim2_env.cmd from 2.2e's command with exact 2.4d CARD.md settings.
    python docs/runs/2.4/2.4d/make_files.py <minutes> <max_updates> --win-scale-items K_I --win-scale-fight K_F"""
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
arg_ = lambda n_, d_=None: sys.argv[sys.argv.index(n_) + 1] if n_ in sys.argv else d_  # noqa: E731
KI, KF = float(arg_("--win-scale-items", "1.15")), float(arg_("--win-scale-fight", "1.15"))
assert int(MIN) > 0 and int(UPDATES) > 0, (MIN, UPDATES)
IP_ = json.load(open(os.path.join(REPO, "docs/runs/2.2/2.2b/items_22b.json"), encoding="utf-8"))
assert IP_.get("accepted") is True, "items_22b.json was not accepted"
assert KI >= 1.15 and KF >= 1.15, "Rule 14: 2.4d requires win-scale-items >= 1.15 and win-scale-fight >= 1.15 (got {} {})".format(KI, KF)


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
c = c.replace("--run duel_gru_2_2e ", "--run duel_gru_2_4d ")
assert c.count("--react-ms {} --acquire-ms {} ".format(RM4, AM4)) == 1
for x_ in (
    "--env duel_env_ffa22c ", "--head2-wpg 0 ", "--h2-freeze 1 ", "--h2-wsc-freeze 1 ", "--h2-choice-warm 10 ",
    "--h2-wadd 1 ", "--fgt-gate -30 ", "--fgt-g 0 ", "--fgt-w 0 ", "--practice-p 0 ", "--head2-pay items_win ",
    "--fight22 1 ", "--lever 1 --lev-g 1 --lev-from 10 ", "--kl-heads 1 ", "--held 1 ", "--item-reward 0 ", "--aux-trunk 0 ",
):
    assert c.count(x_) == 1, "2.2e command lacks " + x_
for a_, b_ in (
    ("--h2-choice-warm 10 ", "--h2-choice-warm 0 "),
    ("--lev-from 10 ", "--lev-from 0 "),
    ("--h2-wadd 1 ", "--h2-wadd 0 "),
    ("--fgt-gate -30 ", "--fgt-gate 0 "),
    ("--intent-seek 1.0 ", "--intent-seek 0 "),
    ("--aux-heads place,near ", "--aux-heads place,near,fight "),
):
    assert c.count(a_) == 1, a_
    c = c.replace(a_, b_)
for forbidden_ in ("--near23", "--via24", "--via-lam", "--value-parts", "--w24", "--h2-hscale", "--clean-fade", "--wpn-med-w", "--space-read", "--readouts24", "--legs-yaw", "--legs-look-fade", "--h2-cpay"):
    assert forbidden_ not in c, forbidden_
ADD_ARGS = (
    "--lever 1 --lev-g 1 --lev-from 0 --via24 1 --via-g 0.0 --via-base -1.0 --via-lam 0.998 "
    "--value-parts 1 --w24 1 --w24-in 0 --legs-look-fade 0.0 --legs-yaw 1.0 --h2-cpay 0.0 "
    "--h2-hscale 1.0 --clean-fade 0.0 --wpn-med-w 0.5 --wpn-med-lam 0.995 "
    "--space-read 1 --readouts24 1 "
)
c = c.replace("--lever 1 --lev-g 1 --lev-from 0 ", ADD_ARGS)
assert c.count(ADD_ARGS) == 1
lines[cl_[0]] = c
t = "\n".join(x if x.startswith("rem") else x.replace("duel_gru_2_2e", "duel_gru_2_4d") for x in lines)

setv("RDRILL_P", "0")
setv("AUTO_HOP", "0")
setv("KEY_RATE", "12")
setv("WALK_NO_JUMP", "0")

for n_ in ("AIM3_SIZE_A", "AIM3_SIZE_B", "AIM3_PURSUIT_TAU", "AIM3_PURSUIT_GAIN", "AIM3_FIX_TAU", "AIM3_LEAD",
           "AIM3_RELOAD", "AIM3", "AIM3_W", "VEL_DELAY_MS", "VEL_WEBER", "RANGE_WEBER"):
    assert re.findall(r"^set {}=(.*)$".format(n_), t, re.M) == [str(AIM4[n_])], (n_, re.findall(r"^set {}=(.*)$".format(n_), t, re.M), AIM4[n_])

assert not re.search(r"^set (NOWAY_MAX|WKEY_FREE|W24_FEAT|NEAR23|VIA24|PICK23|PICK24|WAY23|SMALL_W|EASY_LOG|STUCK_LOG|SPACE_TRUTH)=", t, re.M)
NEW_SETS = (
    "set NOWAY_MAX=1\nset WKEY_FREE=1\nset W24_FEAT=1\n"
    "set NEAR23=0\nset VIA24=1\nset PICK23=1\nset PICK24=1\nset WAY23=0\nset SMALL_W=1.0\n"
    "set EASY_LOG=1\nset STUCK_LOG=1\nset SPACE_TRUTH=1\n"
)
sub("set ROOT=%~dp0..\\..\\..\\..\ncd /d %ROOT%\n", "set ROOT=%~dp0..\\..\\..\\..\ncd /d %ROOT%\n" + NEW_SETS)
sub(
    "rem the repo root: this file lives in docs\\runs\\2.2\\2.2e\\",
    "rem ==== 2.4d (docs/runs/2.4/2.4d/CARD.md): clean Stage 1 from 2.2e end with PICK24=1, SMALL_W=1.0, --via-lam 0.998, Option A (H2_CPAY=0, LEV_G=1). "
    "--minutes {} --max-updates {} --win-scale-items {:g} --win-scale-fight {:g}. Made by make_files.py.\n"
    "rem the repo root: this file lives in docs\\runs\\2.4\\2.4d\\".format(MIN, UPDATES, KI, KF),
)
assert re.findall(r"^set JUDGE_ITEMS=(.*)$", t, re.M) == ["%ROOT%\\docs\\runs\\2.2\\2.2b\\items_22b.json"]
cl_ = [x for x in t.split("\n") if "train_duel_rnn.py" in x and not x.startswith("rem")]
assert len(cl_) == 1 and "/affinity C03C3 " in cl_[0]
for n_ in ("SHOT_COST", "BLIND_FIRE_W", "BLIND_RL_DMG", "COST_FIRE_W"):
    assert re.findall(r"^set {}=(\S*)$".format(n_), t, re.M) == ["0"], n_
assert not any("duel_gru_2_2e" in x or "2.2\\2.2e" in x for x in t.split("\n") if not x.startswith("rem")), "2.2e reference left in active command"
env_ = {m_.group(1): m_.group(2).strip() for m_ in re.finditer(r"(?im)^set ([A-Za-z0-9_]+)=(.*)$", t)}
ok_, why_ = JG.check(env_, None, REPO)
assert ok_, why_
assert "call %~dp0aim2_env.cmd" in t
open(os.path.join(HERE, "train.cmd"), "w", encoding="ascii", newline="").write(t.replace("\n", "\r\n"))
a2_ = open(os.path.join(SRC, "aim2_env.cmd"), encoding="ascii").read()
open(os.path.join(HERE, "aim2_env.cmd"), "w", encoding="ascii", newline="").write(a2_.replace("(2.2e, owner 2026-11-19", "(2.2e and 2.4d"))

sys.path.insert(0, os.path.join(REPO, "tools", "run"))
import check_settings as CS  # noqa: E402
E_, A_ = CS.read_cmd(os.path.join(HERE, "train.cmd"))
bad_ = {k_: (E_.get(k_), v_) for k_, v_ in AIM4.items() if not CS.same(E_.get(k_, "<unset>"), v_)}
assert not bad_, bad_
assert CS.same(A_["--react-ms"], RM4) and CS.same(A_["--acquire-ms"], AM4)
print("wrote train.cmd and aim2_env.cmd: --minutes {} --max-updates {}; win scales {:g} {:g}; 2.4d switches verified; judge guard: {}".format(
    MIN, UPDATES, KI, KF, why_))
