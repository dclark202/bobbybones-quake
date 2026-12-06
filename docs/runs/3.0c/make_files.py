r"""3.0c's train.cmd and aim2_env.cmd (qlbot2 docs/runs/3.0c/CARD.md, "The owner's decisions on this card" 1 to 9; BUILD.md): 3.0b's
command as it ran (docs/runs/3.0/3.0b/train.cmd: it carries the ramp's START values, 2.2e's, which are 3.0c's too) with what 3.0c changes:
  the hand, aim_1.0 (2.4i's as it ended): aim6 and aim7 out (HAND6_ON, HAND6, HAND6_FC, HAND7_AVG, HAND6_STAGES not set: the old chain,
    MOUSE_SMOOTH 0.75 / 0.2, AIM2_SMOOTH_K 1, HAND_BAND 1, HB_FC 4, HB_BETA 0.5, as 2.2e played it); HB_CODIR 0 at the start (its dial goes
    to 1 on the ramp); the hand noise MOTOR_NOISE 0.05, MOTOR_BASE 0.015 from update 0 (aim2_env.cmd; not live numbers); the pad, the
    sight error (AIM3_SIZE_B), the flinch (FLINCH_*), the slip / off-centre / focus / speed / range terms on the ramp (ramp_30c.py)
  the fire finger's hold 100 ms: FIRE_HOLD=4 (from update 0)
  the finger inputs: FINGER_IN=1 (list 30c, --env duel_env_ffa30c; the network widened at zero weight, tools/init_30c.py)
  a locked finger records no choice: KEY_SETS=1 and the trainer's --key-sets 1
  the two repairs: OWN_PROJ_VIEW=1, DODGE_SEEN=1
  the rounds: GAME_P 0.75, PRO_START_P 0.25, FIGHT_START_P out (0), MIX_FIRST=1 (the share of time from the first round on)
  the routes: PRO_WAYS out (and RULE_WALK, which does nothing without it); JUMPS, JUMP_OPEN and the jump-ahead inputs as they were
  the width bonus: --ent-heads with turn and pitch at 0 (no live dial: from update 0)
  the brain's lesson on the simulator's truth only: the people's pack out (--brain-human and its own arguments), --brain-human-w 0
  --run duel_gru_3_0c, --minutes as given (start.ps1: to 06:00 on 12-07), --max-updates 1000 (not the stop), the log's name
  KEPT: every other line of 3.0b's command; aim2_env.cmd as 3.0b's but the two hand-noise numbers
    python docs/runs/3.0/3.0c/make_files.py <minutes> --warm-start <minute> --win-scale-items K --win-scale-fight K"""
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.normpath(os.path.join(HERE, "..", "..", "..", ".."))
SRC = os.path.normpath(os.path.join(HERE, "..", "3.0b"))
sys.path.insert(0, os.path.join(REPO, "sim"))
sys.path.insert(0, os.path.join(REPO, "tools"))
import judge_guard as JG  # noqa: E402

UPDATES = "1000"
ENT_B = "--ent-heads 0,0,0.25,0.25,0.25,0,0.5,0,1,1,0.1,0.1,0 "
ENT_C = "--ent-heads 0,0,0.25,0,0,0,0.5,0,1,1,0.1,0.1,0 "
BH_B = ("--brain-human %ROOT%\\data\\sim_runs\\brainppl\\pack_demo --brain-human-mix 1.0 --brain-human-w 0.35 --brain-human-open 0 "
        "--brain-human-start -1 --brain-human-lanes 1 ")
BH_C = "--brain-human-w 0 "
OUT = ("HAND6_ON", "HAND6", "HAND6_FC", "HAND7_AVG", "HAND6_STAGES", "FIGHT_START_P", "PRO_WAYS", "RULE_WALK")
SETS = [("FIRE_HOLD", "4"), ("HB_CODIR", "0"), ("FINGER_IN", "1"), ("KEY_SETS", "1"), ("OWN_PROJ_VIEW", "1"), ("DODGE_SEEN", "1"), ("MIX_FIRST", "1")]
CHANGE = [("GAME_P", "0.65", "0.75"), ("PRO_START_P", "0.15", "0.25")]
KEEP = [("PAD_DEG", "240"), ("LEGS_RLD_G", "0"), ("SIGHT24_G", "0"), ("RAIM_BELIEF", "0"), ("TRAIL_RELOAD", "0"), ("KEY_RATE", "64"), ("KEY_BURST", "64"),
        ("BRAIN_READ", "1"), ("MID_START_P", "0"), ("WKEY_FREE", "1"), ("BEL24_BRAIN", "1"), ("HAND_BAND", "1"), ("HB_FC", "4.0"), ("HB_BETA", "0.5"),
        ("AIM3_SIZE_A", "0"), ("AIM3_SIZE_B", "0.49"), ("AIM3_LEAD", "1"), ("EVT_DELAY", "1"), ("VEL_DELAY_MS", "100"), ("PROJ_NOTICE_MS", "100"),
        ("ZOOM_OFF", "1"), ("JUMPS", "1"), ("JUMP_ALL", "1"), ("STAGGER_START", "1"), ("SENSE_MINOR", "1"), ("DODGE_IN", "1"), ("PROJ_SEE", "1"),
        ("KEY_EVERY", "1"), ("FAST_HANDS", "1"), ("JUMP_EVERY", "1")]
AIM2_CHANGE = [("MOTOR_NOISE", "0.080", "0.05"), ("MOTOR_BASE", "0.038", "0.015")]
AIM2_KEEP = [("PERCEPT_SIGMA", "0.64"), ("PERCEPT_TAU", "0.15"), ("FLINCH_PER_DMG", "0"), ("FLINCH_MAX", "0"), ("FLINCH_TAU", "0.3"),
             ("AIM2_C_SLIP", "0.007"), ("AIM2_CAP_SLIP", "1.1"), ("AIM2_C_ECC", "0.01"), ("AIM2_CAP_ECC", "2.8"), ("AIM2_FOCUS_SIG", "0.7"),
             ("VEL_WEBER", "0.15"), ("RANGE_WEBER", "0.17"), ("AIM2_FLINCH", "1")]


def setv(t, n_):
    return re.findall(r"^set {}=(.*)$".format(n_), t, re.M)


def main():
    MIN = sys.argv[1]
    arg_ = lambda n_, d_=None: sys.argv[sys.argv.index(n_) + 1] if n_ in sys.argv else d_   # noqa: E731
    KI, KF = float(arg_("--win-scale-items", "1")), float(arg_("--win-scale-fight", "1"))
    WARM0 = float(arg_("--warm-start"))
    assert int(MIN) > 0 and WARM0 > 0, (MIN, WARM0)
    assert KI >= 1.0 and KF >= 1.0, "the win scales are at least 1 (rule 14)"
    t = open(os.path.join(SRC, "train.cmd"), encoding="ascii").read().replace("\r\n", "\n")
    for n_, v_ in KEEP:
        assert setv(t, n_) == [v_], (n_, setv(t, n_))
    for n_, a_, b_ in CHANGE:
        assert setv(t, n_) == [a_], (n_, setv(t, n_))
        t = t.replace("set {}={}\n".format(n_, a_), "set {}={}\n".format(n_, b_))
    for n_ in OUT:
        assert len(setv(t, n_)) == 1, (n_, setv(t, n_))
        t = re.sub(r"^set {}=.*\n".format(n_), "", t, flags=re.M)
    for n_, _ in SETS:
        assert not setv(t, n_), "3.0b's command already sets " + n_
    bh_ = 'if "%BH_START%"=="" set BH_START=-1\n'
    assert t.count(bh_) == 1
    t = t.replace(bh_, "")
    lines = t.split("\n")
    cl_ = [i for i, x in enumerate(lines) if "train_duel_rnn.py" in x and not x.startswith("rem")]
    assert len(cl_) == 1
    c = lines[cl_[0]]

    def rep(a_, b_):
        nonlocal c
        assert c.count(a_) == 1, a_
        c = c.replace(a_, b_)

    c = re.sub(r"--minutes \d+ --max-updates \d+ --gamma ", "--minutes {} --max-updates {} --gamma ".format(MIN, UPDATES), c)
    assert "--minutes {} --max-updates {} ".format(MIN, UPDATES) in c
    rep("--win-scale-items 1 --win-scale-fight 1 ", "--win-scale-items {:g} --win-scale-fight {:g} ".format(KI, KF))
    rep("--run duel_gru_3_0b ", "--run duel_gru_3_0c ")
    rep("--env duel_env_ffa30a ", "--env duel_env_ffa30c ")
    rep("--lr-warm 60 --lr-warm-start 27088.03 ", "--lr-warm 60 --lr-warm-start {:.2f} ".format(WARM0))
    rep(ENT_B, ENT_C)
    rep(BH_B, BH_C)
    rep("--zoom-mask 1 ", "--zoom-mask 1 --key-sets 1 ")
    rep(">> data\\sim_runs\\duel_gru_3_0b.log", ">> data\\sim_runs\\duel_gru_3_0c.log")
    for x_ in ("--turn-mid30 1 --turn-mid-g 0 --zoom-mask 1 ", "--dead-tok-fade 0 ", "--h2-wadd 0 ", "--fgt-gate 0 ", "--lam 0.98 ", "--lev-g 1 ",
               "--teacher %ROOT%\\data\\sim_runs\\legs_30a.npz ", "--react-ms 100 --acquire-ms 175 ", "--kind-p 1,0,0,0 ", "--ent-coef 0.005 "):
        assert x_ in c, x_
    assert "--brain-human " not in c and "--brain-human-mix" not in c
    lines[cl_[0]] = c
    lines = [x.replace("duel_gru_3_0b.log", "duel_gru_3_0c.log") if x.startswith("echo exit") else x for x in lines]
    t = "\n".join(lines)
    a_ = "set BEL24_BRAIN=1\n"
    assert t.count(a_) == 1
    t = t.replace(a_, a_ + "".join("set {}={}\n".format(n_, v_) for n_, v_ in SETS))
    t = ("rem ==== 3.0c (owner 12-06; qlbot2 docs/runs/3.0c/CARD.md, decisions 1-9): 3.0b's command as it ran with aim_1.0 (2.4i's hand as it ended: "
         "aim6/aim7 out, HB_CODIR on the ramp, hand noise 0.05 / 0.015; 100 / 175 ms eyes; sight error 0.25 x the half width and the flinch on the ramp), "
         "FIRE_HOLD 4, the finger inputs (FINGER_IN, list 30c), a locked finger records no choice (KEY_SETS, --key-sets 1), his own rockets only in view "
         "(OWN_PROJ_VIEW), the dodge inputs on the enemy as he sees him (DODGE_SEEN), 75% whole games / 25% pro starts by time (GAME_P, PRO_START_P, "
         "MIX_FIRST), no fight starts, no pros' ways (PRO_WAYS out), no width bonus on turn and pitch, no people's lesson for the brain. "
         "Made by docs/runs/3.0/3.0c/make_files.py: --minutes {} --max-updates {} --lr-warm-start {:.2f} --win-scale-items {:g} --win-scale-fight {:g}.\n"
         .format(MIN, UPDATES, WARM0, KI, KF)) + t
    assert not any("duel_gru_3_0b" in x for x in t.split("\n") if not x.startswith("rem")), "a line still names 3.0b's run"
    env_ = {m_.group(1): m_.group(2).strip() for m_ in re.finditer(r"(?im)^set ([A-Za-z0-9_]+)=(.*)$", t)}
    ok_, why_ = JG.check(env_, None, REPO)
    assert ok_, why_
    open(os.path.join(HERE, "train.cmd"), "w", encoding="ascii", newline="").write(t.replace("\n", "\r\n"))
    a2 = open(os.path.join(SRC, "aim2_env.cmd"), encoding="ascii").read().replace("\r\n", "\n")
    for n_, v_ in AIM2_KEEP:
        assert setv(a2, n_) == [v_], (n_, setv(a2, n_))
    for n_, a_, b_ in AIM2_CHANGE:
        assert setv(a2, n_) == [a_], (n_, setv(a2, n_))
        a2 = a2.replace("set {}={}\n".format(n_, a_), "set {}={}\n".format(n_, b_))
    a2 = ("rem ---- 3.0c: 3.0b's aim2_env.cmd with aim_1.0's hand noise from update 0 (MOTOR_NOISE 0.05, MOTOR_BASE 0.015: not live numbers); its live "
          "numbers start at 2.2e's (aim4) and go to aim_1.0's on the ramp (ramp_30c.py). Written by docs/runs/3.0/3.0c/make_files.py.\n") + a2
    open(os.path.join(HERE, "aim2_env.cmd"), "w", encoding="ascii", newline="").write(a2.replace("\n", "\r\n"))
    sys.path.insert(0, os.path.join(REPO, "tools", "run"))
    import check_settings as CS
    E_, A_ = CS.read_cmd(os.path.join(HERE, "train.cmd"))
    want = dict(SETS + KEEP + [(n_, b_) for n_, _, b_ in CHANGE] + [(n_, b_) for n_, _, b_ in AIM2_CHANGE] + AIM2_KEEP)
    bad_ = {k_: (E_.get(k_), v_) for k_, v_ in want.items() if not CS.same(E_.get(k_, "<unset>"), v_)}
    assert not bad_, "the command as read: {}".format(bad_)
    assert not [n_ for n_ in OUT if n_ in E_], [n_ for n_ in OUT if n_ in E_]
    assert A_.get("--run") == "duel_gru_3_0c" and A_.get("--max-updates") == UPDATES and A_.get("--minutes") == MIN and A_.get("--key-sets") == "1"
    print("wrote train.cmd and aim2_env.cmd: --minutes {} --max-updates {} --lr-warm-start {:.2f}; win scales {:g} {:g}; set {}; changed {}; out {}; "
          "aim2_env {}; the judge's guard: {}".format(MIN, UPDATES, WARM0, KI, KF, ", ".join("{}={}".format(*x) for x in SETS),
                                                     ", ".join("{} {} -> {}".format(*x) for x in CHANGE), ", ".join(OUT),
                                                     ", ".join("{} {} -> {}".format(*x) for x in AIM2_CHANGE), why_))


if __name__ == "__main__":
    main()
