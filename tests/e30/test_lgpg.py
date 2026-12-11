"""(3.0e, card 1; CLAUDE.md rule 8) Games without the lightning gun and the plasma gun (game/lgpg.py): for a seat whose LG_PG_IN_GAME is
off, or in a round drawn without them (NO_LG_PG_P, both seats), the two, their pads and their ammo boxes do not exist. Feeds the decision:
may 3.0e play half his games so (does a seat without them see, believe, aim for and take exactly what a map without them gives him)?

    python -m tests.e30.test_lgpg [--maps bloodrun,toxicity] [--frames 1500]

1. "as a map without them does", to the bit: on each map two games of 4 matches, the same seed and the same random actions (every
   output, the weapon key and the target included), each in a process of its own (one world a process): (a) the map as it is, every
   seat's LG_PG_IN_GAME off (the settings file's value set off for this game); (b) the same map with the two's pads and ammo boxes taken out of its entities before the game is made (the
   map a level designer would make without them), every seat as the file has it. On every frame every input group of every seat, the
   pay, the done flags and the truth the brain's lessons read (info["aux"]) are equal. Both games read the settings file with the pro
   starts off and every round a whole game (PRO_START_P 0, GAME_P 1: the pros' moments are matched to the map's own item list, which
   (b) changes; the pro start's own rule is check 3);
2. he never owns them: in (a), on every frame, no seat owns the lightning gun or the plasma gun or has their ammunition, though his
   actions draw their keys and every pad is up;
3. a pro start in a round without them (a moment whose pro held the lightning gun): the pros' two weapons and their ammunition taken
   from both players before the judge's base reads their weapons (lgpg_strip inside _pro_start, before wb_p, ws_p and the shaping's
   start): his weapons, the weapon in hand, the first-weapon flag and the base equal the same moment's with the two taken out of the
   recording (so the first frame's blend change pays nothing for the strip);
4. the round's draw: NO_LG_PG_P 1 makes every new round of every match one without them (both seats off), 0 none, 0.5 about half (2,000
   draws within 4 standard errors); the draw is on its own stream (at 0 every other random number of the game as without it: the
   "off = identical" replay, tests/e30/test_identical_30e.py);
5. a seat given a save whose value is off loses the two at once (set_seat_block)."""
import argparse
import json
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
from tests.d30 import common as C  # noqa: E402

GONE = ("weapon_lightning", "weapon_plasmagun", "ammo_lightning", "ammo_cells")


def settings_file(tmp, absent=False):
    """the settings file with the pro starts off and every round a whole game (both games of check 1: as the file's rounds, whole games
    and pro starts, with the pro starts made whole games)"""
    src = open(os.path.join(ROOT, "settings", "game.toml"), encoding="utf-8").read()
    import re
    out, n = re.subn(r"(?m)^PRO_START_P = [0-9.]+", "PRO_START_P = 0.0", src)
    out, n2 = re.subn(r"(?m)^GAME_P = [0-9.]+", "GAME_P = 1.0", out)
    assert n == 1 and n2 == 1
    if absent:                                               # (a): every seat's LG_PG_IN_GAME off from the game's making on
        out, n3 = re.subn(r"(?m)^LG_PG_IN_GAME = true", "LG_PG_IN_GAME = false", out)
        assert n3 == 1
    p = os.path.join(tmp, "game_no_pro{}.toml".format("_absent" if absent else ""))
    open(p, "w", encoding="utf-8").write(out)
    return p


def child(kind, map_name, frames, settings_path, out_path):
    import hashlib
    import numpy as np
    sys.path.insert(0, os.path.join(ROOT, "game"))
    import settings
    settings.use(settings_path)
    import duel_env_ffa as E
    if kind == "stripped":
        import game_setup_arena as GA
        real = GA.GameSetupArenaPart._setup_items

        def setup_items(self, su):
            self.w.entities = [e for e in self.w.entities if e.get("classname") not in GONE]
            return real(self, su)
        GA.GameSetupArenaPart._setup_items = setup_items
    env = E.new_game(map_name, 4, 77)
    assert bool(env.lgpg_off().all()) == (kind == "absent")
    g = env.observe()
    rng = np.random.default_rng(78)
    H = lambda x: hashlib.sha1(np.ascontiguousarray(np.asarray(x)).tobytes()).hexdigest()   # noqa: E731
    rows, owned = [], 0
    for t in range(frames):
        a = np.stack([rng.integers(0, d, env.n) for d in E.ACTION_DIMS], 1)
        a[:, 6] = np.where(rng.random(env.n) < 0.2, rng.integers(1, 10, env.n), 0)
        g, r, d, info = env.step(a)
        rows.append(dict(obs={k: H(v) for k, v in g.items()}, pay=H(r), done=H(d), aux=H(info["aux"])))
        owned += int(env.has[:, [E.LG, E.PG]].sum() + (env.ammo[:, [E.LG, E.PG]] > 0).sum())
    json.dump(dict(rows=rows, owned=owned, items=int(env.nI)), open(out_path, "w"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--maps", default="bloodrun,toxicity")
    ap.add_argument("--frames", type=int, default=1500)
    ap.add_argument("--child", nargs=5, default=None)
    o = ap.parse_args()
    if o.child:
        return child(o.child[0], o.child[1], int(o.child[2]), o.child[3], o.child[4])
    C.setup()
    import numpy as np
    tmp = tempfile.mkdtemp(prefix="lgpg30e_")
    sp = dict(absent=settings_file(tmp, True), stripped=settings_file(tmp))
    runs = []
    for mp in o.maps.split(","):
        for kind in ("absent", "stripped"):
            out = os.path.join(tmp, "{}_{}.json".format(mp, kind))
            runs.append((mp, kind, out, subprocess.Popen([sys.executable, os.path.abspath(__file__), "--child", kind, mp, str(o.frames), sp[kind], out],
                                                        cwd=ROOT, creationflags=C.child_flags(), stderr=subprocess.PIPE)))
    for r in runs:
        err = r[3].communicate()[1].decode(errors="replace")
        if r[3].returncode != 0:
            print("{} {}: {}".format(r[0], r[1], err[-2000:]))
    for mp in o.maps.split(","):
        A, B = (json.load(open(os.path.join(tmp, "{}_{}.json".format(mp, k)))) for k in ("absent", "stripped"))
        diff = []
        for t, (a, b) in enumerate(zip(A["rows"], B["rows"])):
            for k in ("pay", "done", "aux"):
                if a[k] != b[k]:
                    diff.append((t, k))
            for gname in set(a["obs"]) | set(b["obs"]):
                if a["obs"].get(gname) != b["obs"].get(gname):
                    diff.append((t, gname))
        C.check(not diff and len(A["rows"]) == o.frames == len(B["rows"]),
                "{}: {} frames x 8 seats, the map with every seat's LG_PG_IN_GAME off ({} items) against the map without the two's pads and "
                "boxes ({} items): every input group, the pay, the done flags and the lessons' truth equal (differences: {}{})".format(
                    mp, o.frames, A["items"], B["items"], len(diff), (" first " + str(diff[:6])) if diff else ""))
        C.check(A["owned"] == 0, "{}: no seat owned the two or their ammunition on any frame ({} seat-frames did)".format(mp, A["owned"]))
    # 3. 4. 5. in this process
    sys.path.insert(0, os.path.join(ROOT, "game"))
    import duel_env_ffa as E
    env = E.new_game("bloodrun", 4, 5)
    env.observe()
    for p, want in ((1.0, 1.0), (0.0, 0.0), (0.5, 0.5)):
        env.no_lgpg_p = p
        k = np.array([(env._lgpg_round_draw(0), bool(env.lgpg_round[0]))[1] for _ in range(2000)], float)
        se = np.sqrt(max(want * (1 - want), 1e-12) / 2000)
        C.check(abs(k.mean() - want) <= 4 * se + 1e-12, "NO_LG_PG_P {}: share of rounds drawn without the two {:.3f}".format(p, k.mean()))
    env.no_lgpg_p = 1.0
    env.lgpg_round[:] = False
    a = np.zeros((env.n, len(E.ACTION_DIMS)), np.int64)
    env.round_t[:] = 1e9                                     # (every match's round ends at the next frame: a new round each)
    env.step(a)
    C.check(bool(env.lgpg_round.all()) and bool(env.lgpg_off().all()), "at NO_LG_PG_P 1 every new round is one without the two, both seats "
            "off: {}".format(env.lgpg_off().tolist()))
    m = 1
    q = env._seats(m)
    mo = env.pro_mo
    ks = [k for k in range(len(mo["clock"])) if mo["has"][k][:, E.LG].any()]
    C.check(len(ks) > 0, "the map's pro moments with a pro holding the lightning gun: {}".format(len(ks)))
    k = int(ks[0])
    import copy
    got = {}
    rng0 = copy.deepcopy(env.rng_mom.bit_generator.state)
    for case in ("round without the two", "the moment without them"):
        env.rng_mom.bit_generator.state = copy.deepcopy(rng0)
        env.has[q] = True
        env.ammo[q] = E.AMMO_MAX
        env.weapon[q] = [E.LG, E.PG]
        if case == "round without the two":
            env.lgpg_round[m] = True
            env._pro_start(m, k)
        else:                                                # (the same moment, its pros' lightning and plasma guns and ammo taken out of
            env.lgpg_round[m] = False                        # the recording: what the judge's base must be)
            keep = {nm: np.array(mo[nm], copy=True) for nm in ("has", "ammo", "weapon")}
            mo["has"][k][:, [E.LG, E.PG]] = 0
            mo["ammo"][k][:, [E.LG, E.PG]] = 0
            env._pro_start(m, k)
            for nm, v in keep.items():
                mo[nm][...] = v
        got[case] = dict(wb_p=float(env.wb_p[m]), ws_p=float(env.ws_p[m]), g_p=float(env.g_p[m]), has=env.has[q].copy(),
                         ammo=env.ammo[q].copy(), weapon=env.weapon[q].copy(), first_wp=env.first_wp[q].copy(),
                         wsh=float(np.nan_to_num(env.wsh_prev[m])) if hasattr(env, "wsh_prev") else 0.0)
    a_, b_ = got["round without the two"], got["the moment without them"]
    C.check(not a_["has"][:, [E.LG, E.PG]].any() and not (a_["ammo"][:, [E.LG, E.PG]] > 0).any()
            and not np.isin(a_["weapon"], [E.LG, E.PG]).any(),
            "a pro start in a round without the two (moment {}, a pro held the lightning gun): neither player owns them or their ammunition, "
            "neither holds one".format(k))
    C.check(all(a_[x] == b_[x] for x in ("wb_p", "ws_p", "g_p", "wsh")) and all(np.array_equal(a_[x], b_[x]) for x in ("has", "ammo", "weapon",
                                                                                                                        "first_wp")),
            "the judge's base at that pro start (wb_p {:.6f}, ws_p {:.6f}) equals the same moment's with the pros' two taken out of the "
            "recording ({:.6f}, {:.6f}): the strip comes before anything reads his weapons, so its first frame pays no change from it".format(
                a_["wb_p"], a_["ws_p"], b_["wb_p"], b_["ws_p"]))
    env.no_lgpg_p = 0.0
    env.lgpg_round[:] = False
    env.has[:] = True
    env.ammo[:] = E.AMMO_MAX
    env.weapon[:] = E.LG
    env.set_seat_values(np.array([0]), dict(LG_PG_IN_GAME=False))
    C.check(not env.has[0, [E.LG, E.PG]].any() and int(env.weapon[0]) == E.MG and env.has[1, E.LG],
            "a seat given LG_PG_IN_GAME off loses the two at once (in hand now: {}); the other seat keeps them".format(E.WEAPONS[int(env.weapon[0])]))
    C.finish()


if __name__ == "__main__":
    main()
