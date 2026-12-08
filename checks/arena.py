"""The arena: games between two saved players on one map, in one process (one game a process: the engine keeps state between worlds of
a process). The first repository's check, tools/duel_eval.py play() at 3.0c's code (47f2017), written for this repository: the game is
built from a settings file (settings.use: the file, and the per-player block laid over it), its inputs are its named groups, each
side is a teacher.Teacher driven by teacher/play.py's SeatsDriver (the calls the first repository's check made for a network's seats),
and the counters and readouts are duel_eval's, unchanged in meaning.

    python -m checks.arena <job.json> <out.json>

A job (json): settings (a settings file's path), player (the [player] block laid over it, or null: the file's own), map, games (two-seat
matches in the game), minutes, seed, he / opp (save paths), swap (he on the odd seats), seat_settings (each side's own target hold,
free contact, weapon choice and delays: {"he": {...}, "opp": {...}}, as the first repository's check gave them per seat), seat_aim
(each side's own eyes' names the game takes a seat: {"he": {...}, "opp": {...}} or null).

What the first repository's play() did that is not here: the scripted opponents (a check here is two saved players), the measuring hooks
(BRANCH_HOOK, CY_REC), the per-seat weapon push (no save of 3.0c's line uses it), the instruction, near-row and via-point calls (the
teacher's SeatsDriver holds what its saves use)."""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class SeatClock:
    """(tools/duel_eval.py SeatClock, as the 3.0c check used it: both sides on whole games, the share left 1 - t / round_secs) each
    seat's clock: a game seat's seconds since the game's start that never wrap, one score a game (a death by his own hand or the map: a
    point off), memory never reset; a round seat's clock, score and memory start over every round_secs"""

    def __init__(self, E, env, he, opp, rounds):
        n = env.n
        gl = float(E.GAME_LEN)
        self.E, self.env, self.sides, self.rounds = E, env, (np.asarray(he), np.asarray(opp)), [float(r) for r in rounds]
        self.game = [r >= gl for r in self.rounds]
        self.wrap = [max(1, int(r / E.DT)) for r in self.rounds]
        self.ct = np.zeros(n, np.float32)
        self.gs = np.zeros(n, bool)
        self.gs[self.sides[0]], self.gs[self.sides[1]] = self.game[0], self.game[1]
        self.tick = 0
        self.adj = np.zeros((n, 2), np.float32)
        self._zero(np.arange(n))
        env.clock_t, env.clock_game, env.clock_score = self.ct.copy(), self.gs, self.adj
        cl_ = np.zeros(n, np.float64)
        cl_[self.sides[0]], cl_[self.sides[1]] = self.rounds[0], self.rounds[1]
        env.clock_len = np.where(self.gs, 0.0, cl_)

    def _zero(self, seats):
        fr = self.env.frags_r
        self.adj[seats, 0], self.adj[seats, 1] = np.float32(0) - fr[seats], np.float32(0) - fr[seats ^ 1]

    def before(self):
        self.tick += 1
        self.ct += self.E.DT
        tk_ = self.tick
        if self.E.OVERTIME and tk_ > self.E.GAME_FRAMES:
            tk_ = int(self.env._ot_fold(tk_))
        self.env.clock_t = np.where(self.gs, np.float32(tk_ * self.E.DT), self.ct)

    def after(self, t, events):
        for e in events:
            v, k = int(e["victim"]), int(e["killer"])
            if k < 0 or k == v:
                if self.gs[v]:
                    self.adj[v, 0] -= 1
                if self.gs[v ^ 1]:
                    self.adj[v ^ 1, 1] -= 1
        for s_, seats in enumerate(self.sides):
            if not self.game[s_] and (t + 1) % self.wrap[s_] == 0:
                raise RuntimeError("a round seat (its memory starts over): the teacher keeps no clear(); every save of 3.0c's line plays whole games")

    def told(self):
        return dict(he=dict(round_secs=self.rounds[0], whole_game=bool(self.game[0])),
                    opponent=dict(round_secs=self.rounds[1], whole_game=bool(self.game[1])), per_seat=True, left="1 - t / round_secs")


def set_delays(E, env, who):
    """(sim/test_suite.py set_delays) each side's reaction and notice delays, one number where every seat has the same, else one a seat"""
    n = env.n
    rf = np.full(n, int(round(float(who[0][1]) / 25)), np.int64)
    af = np.full(n, int(E.ACQUIRE_FRAMES), np.int64)
    named = np.zeros(n, bool)
    for seats, r_ms, a_ms in who:
        rf[seats], af[seats], named[seats] = int(round(float(r_ms) / 25)), int(round(float(a_ms) / 25)), True
    for name, fr in (("react", rf), ("acquire", af)):
        if (fr == fr[0]).all():
            setattr(env, name + "_frames", int(fr[0]))
            setattr(env, name + "_seat", None)
        else:
            assert E.SEAT_DELAYS
            setattr(env, name + "_frames", int(fr.max()))
            setattr(env, name + "_seat", fr.copy())
    out = {}
    for key, seats in [("he", who[0][0])] + ([("opponent", who[1][0])] if len(who) > 1 else []) + [("others", ~named)]:
        s_ = np.atleast_1d(np.arange(n)[seats])
        if len(s_):
            out[key] = [25 * int(rf[s_[0]]), 25 * int(af[s_[0]])]
    return out


def play(job):
    sys.path.insert(0, HERE)
    import settings
    settings.use(job["settings"], player=job.get("player"))
    sys.path.insert(0, os.path.join(HERE, "game"))
    import duel_env_ffa as E
    from teacher.teacher import Teacher
    from teacher.play import SeatsDriver
    from checks import view_readouts as VR_m

    mp, games, minutes, seed, swap = job["map"], int(job["games"]), float(job["minutes"]), int(job["seed"]), bool(job["swap"])
    zones = settings.repo("sim/zones")
    if job.get("torch"):                                     # (W-059) the checks' one player: torch_policy's network and the rollout's draw
        from checks.torch_seats import TorchSeats as Driver, TorchSide as Side
        import torch
        torch.set_num_threads(1)                             # (one core a game process, as the numpy player's OPENBLAS_NUM_THREADS 1)
        from checks.torch_seats import device as device_
        DEV_ = device_(job.get("device"))
    else:                                                    # (the numpy player: kept for the proof against it; it refuses a 3.0d save)
        Driver, Side = SeatsDriver, Teacher
    dkw_ = dict(device=DEV_[0]) if job.get("torch") else {}
    pol = Side(job["he"], 1, zones, **dkw_)                  # (the check's streams: his player made with seed 1, the opponent's with 2)
    opp_pol = Side(job["opp"], 2, zones, **dkw_)
    ss = job["seat_settings"]
    nav_ = settings.repo("data/maps/nav_{}_sim.json".format(mp))
    env = E.DuelEnv(settings.repo("data/maps/{}.bsp".format(mp)), n_matches=games, seed=seed, loadout="all",
                    nav=nav_ if os.path.exists(nav_) else None)
    sw_ = int(swap)
    he_s, op_s = np.arange(sw_, env.n, 2), np.arange(1 - sw_, env.n, 2)
    set_ = set_delays(E, env, [(he_s, ss["he"]["react_ms"], ss["he"]["acquire_ms"]), (op_s, ss["opp"]["react_ms"], ss["opp"]["acquire_ms"])])
    for attr, key, base in (("hold_seat", "hold", E.INTENT_HOLD), ("contact_seat", "contact", E.CONTACT_FREE), ("wown_seat", "wown", E.WEAPON_OWN)):
        v_ = np.full(env.n, float(base), np.float32)
        v_[he_s], v_[op_s] = float(ss["he"][key]), float(ss["opp"][key])
        setattr(env, attr, v_)
    if job.get("seat_aim"):
        sa_ = {}
        for side_, seats_ in (("he", he_s), ("opp", op_s)):
            for k_, x_ in (job["seat_aim"].get(side_) or {}).items():
                assert k_ in env.SEAT_AIM, "not a per-seat name of the eyes: " + k_
                if k_ not in sa_:
                    sa_[k_] = np.full(env.n, float(np.asarray(env._sa(k_)).ravel()[0]), np.float64)
                sa_[k_][seats_] = float(x_)
        env.seat_aim = sa_
    env.seat_wc = np.zeros((env.n, len(E.WEAPONS), 2))
    env.seat_keys = np.zeros((env.n, 2))
    env.arena_stack = False
    env.arena_sets = [(E.MG,)]
    env.loadout_p = (0.0, 1.0, 0.0, 0.0)
    env.stack_p = env.near_item_p = 0.0
    env.close_p = 0.0
    env.item_run_p = 0.0
    env.jump_run_p = 0.0
    env.kind_p = (1.0, 0.0, 0.0, 0.0)
    env.bot_p = 0.0
    env.runner_p = 0.0
    if getattr(env, "lab", None) is not None:
        env.lab_force = dict(kind=E.NORMAL, arena=3)
        env.arena_len = 1e9
    env.round_t[:] = 1e9
    n = env.n
    ev, od = np.arange(0, n, 2), np.arange(1, n, 2)
    if swap:
        ev, od = od, ev
    drv = Driver([(ev, pol, seed), (od, opp_pol, seed + 1)], mp, **dkw_)
    drv.start(env)                                           # (each side's lives at its own fade; the sides' streams and memories: the
    #                                                          check set the fade before its first step and the streams after it, and the
    #                                                          step reads neither stream nor memory)
    groups, _, _, _ = env.step(np.zeros((n, len(E.ACTION_DIMS)), np.int64))
    env.round_len = env.arena_len = 1e9                      # one game, no restarts
    env.round_t[:] = 0.0
    big = [E.RL, E.RG, E.LG]
    score = np.zeros(n)
    kills = np.zeros(n)
    c = {k: np.zeros(2) for k in ("alive", "bare", "over150", "vis", "fire", "speed", "wp", "mega", "red", "yellow", "lives", "restarts",
                                  "standing", "stuck", "own_deaths", "fire_vis", "both", "lower", "higher", "vis_lower", "vis_higher", "empty", "empty_fire",
                                  "legs", "at400", "unseen_hits", "unseen_dmg", "exposed", "watching", "out", "out_rl", "out_rg", "out_lg",
                                  "own_rl", "own_rg", "own_lg", "keyact", "zoomed", "crouch", "walk")}
    still = np.zeros(n)
    life, got, was = np.zeros(n), np.zeros(n, bool), np.zeros(n, bool)
    first = [[], []]
    hp0, ar0, has0 = env.hp.copy(), env.armor.copy(), env.has[:, big].copy()
    frames = int(minutes * 60 / E.DT)
    sc_ = SeatClock(E, env, ev, od, (job["rounds"][0], job["rounds"][1]))
    SK = [k for k in ["key_changes", "key_blocked", "dmg_h", "dmg_from_script", "w_dist", "close_v", "close_n", "know", "know_frames", "drops", "pick_drop",
                      "pick_drop_new", "self_dmg", "fall_dmg", "lob", "sc_frags_w"]
          + [w + x for w in E.WEAPONS for x in ("_frags", "_shots", "_hits")] if k in env.stats]
    for k_, n_, on_ in (("big_seq", 6, bool(E.BIG_PICK_SEQ)), ("rg_far", 4, E.RG_FAR_PRICE > 0),
                        ("weapon_own", 2, bool(E.WEAPON_FREE)), ("keep", 16, hasattr(env, "keep_feat")),
                        ("keep2", 14, hasattr(env, "kown")), ("cmb", 1 + 4 * len(E.CMB_KINDS), bool(E.COMBAT))):
        if on_:
            env.stats.setdefault(k_, np.zeros(n_))
    SK += [k for k in ("rail", "big_seq", "rg_far", "weapon_own", "keep", "keep2", "cmb") if k in env.stats]
    st0 = {k: np.array(env.stats[k], np.float64).copy() for k in SK}
    side = (np.arange(n) + int(swap)) % 2
    if job.get("torch"):                                     # (3.0d) the card's readouts at every check, both sides (checks/d30_readouts.py)
        from checks.d30_readouts import Watch
        drv.watch = Watch(E, env, side)
    SN_ = list(E.STYLES) if hasattr(env, "style") else ["general"]
    NS_, SZ_ = len(SN_), np.zeros(n, np.int64)
    sty = dict(alive=np.zeros((2, NS_)), vis=np.zeros((2, NS_)), hand=np.zeros((2, NS_, 3)), frags=np.zeros((2, NS_)), deaths=np.zeros((2, NS_)),
               lives=np.zeros((2, NS_)))
    OT_ = bool(E.OVERTIME)
    end_ = frames
    final = None
    ot_n, reg_ = 0, None
    fw_ = np.zeros((2, len(E.WEAPONS)))
    VR_ = VR_m.ViewRec(E, env)
    vr_keys = None
    t = -1
    while t + 1 < end_:
        t += 1
        sty_hold = {}

        def clock_():
            sty_hold["sty0"] = np.where(env.script == 0, env.style, 0) if NS_ > 1 else SZ_
            sc_.before()
        a = drv.frame(env, groups, clock=clock_)
        VR_.add_turn(ev, pol.last_logits, pol.dims, E.TURN)
        VR_.add_turn(od, opp_pol.last_logits, opp_pol.dims, E.TURN)
        sty0 = sty_hold["sty0"]
        groups, r, done, info = env.step(a)
        if job.get("torch") and final is None:
            drv.watch.after(env, info["events"])
        c["restarts"][0] += int(done.any())
        died = np.zeros(n, bool)
        for e in info["events"]:
            v, k = int(e["victim"]), int(e["killer"])
            died[v] = True
            sty["deaths"][side[v], sty0[v]] += 1
            if k >= 0 and k != v:
                score[k] += 1
                kills[k] += 1
                if int(e.get("weapon", -1)) >= 0:
                    fw_[side[k], int(e["weapon"])] += 1
                sty["frags"][side[k], sty0[k]] += 1
            else:
                score[v] -= 1
                c["own_deaths"][side[v]] += 1
        alive = env.hp > 0
        nbig = env.has[:, big].sum(1)
        new = (alive & ~was) | died
        life = np.where(new, 0.0, life + E.DT)
        got &= ~new
        hit = alive & ~got & (nbig > 0)
        for s_ in (0, 1):
            first[s_] += life[hit & (side == s_)].tolist()
        got |= hit
        same = alive & was & ~died
        gain_w = (env.has[:, big] & ~has0).sum(1) * same
        dh, da = (env.hp - hp0) * same, (env.armor - ar0) * same
        vis = env.visible & alive
        sty1 = np.where(env.script == 0, env.style, 0) if NS_ > 1 else SZ_
        np.add.at(sty["lives"], (side[new], sty1[new]), 1)
        np.add.at(sty["alive"], (side[alive], sty1[alive]), 1)
        np.add.at(sty["vis"], (side[vis], sty1[vis]), 1)
        for j_, w_ in enumerate(big):
            m_ = vis & (env.weapon == w_)
            np.add.at(sty["hand"], (side[m_], sty1[m_], j_), 1)
        spd = np.hypot(env.state[:, 3], env.state[:, 4])
        still = np.where(alive & (spd < 50.0) & ~died, still + E.DT, 0.0)
        other = np.arange(len(alive)) ^ 1
        both = alive & alive[other]
        up = env.state[:, 2] - env.state[other, 2]
        for s_ in (0, 1):
            m = side == s_
            c["both"][s_] += both[m].sum()
            c["lower"][s_] += (both & (up < -48.0))[m].sum()
            c["higher"][s_] += (both & (up > 48.0))[m].sum()
            c["vis_lower"][s_] += (vis & both & (up < -48.0))[m].sum()
            c["vis_higher"][s_] += (vis & both & (up > 48.0))[m].sum()
            c["alive"][s_] += alive[m].sum()
            c["bare"][s_] += (alive & (nbig == 0))[m].sum()
            c["over150"][s_] += (alive & (env.hp + env.armor >= 150))[m].sum()
            c["vis"][s_] += vis[m].sum()
            c["fire"][s_] += (env.fire_last & alive)[m].sum()
            c["fire_vis"][s_] += (env.fire_last & vis)[m].sum()
            dry = alive & (env.weapon != E.G) & (env.ammo[np.arange(len(alive)), env.weapon] <= 0)
            c["empty"][s_] += dry[m].sum()
            c["empty_fire"][s_] += (dry & env.fire_last)[m].sum()
            c["speed"][s_] += spd[alive & m].sum()
            c["legs"][s_] += (getattr(env, "legs_on", np.zeros(len(alive), bool)) & alive)[m].sum()
            c["at400"][s_] += (alive & (spd >= 400.0))[m].sum()
            ka_ = (np.asarray(env.key_hold)[:len(alive)] == 0).sum(1) + (np.asarray(env.wkey_hold)[:len(alive)] == 0)
            c["keyact"][s_] += (ka_ * alive)[m].sum()
            c["zoomed"][s_] += (np.asarray(env.zoom, bool)[:len(alive)] & alive)[m].sum()
            c["crouch"][s_] += (np.asarray(env.duck, bool)[:len(alive)] & alive)[m].sum()
            c["walk"][s_] += (np.asarray(env.walk_last, bool)[:len(alive)] & alive)[m].sum()
            hit_ = same & ((dh + da) <= -10.0) & ~vis[other] & alive[other]
            c["unseen_hits"][s_] += hit_[m].sum()
            c["unseen_dmg"][s_] += -(dh + da)[hit_ & m].sum()
            c["exposed"][s_] += (alive & ~vis & vis[other])[m].sum()
            c["watching"][s_] += (vis & alive[other] & ~vis[other])[m].sum()
            oov_ = alive & ~vis
            c["out"][s_] += oov_[m].sum()
            for w_, k_ in zip(big, ("out_rl", "out_rg", "out_lg")):
                c[k_][s_] += (oov_ & (env.weapon == w_))[m].sum()
            for w_, k_ in zip(big, ("own_rl", "own_rg", "own_lg")):
                c[k_][s_] += (alive & env.has[:, w_])[m].sum()
            c["standing"][s_] += (alive & (spd < 50.0))[m].sum()
            c["stuck"][s_] += (still > 3.0)[m].sum()
            c["wp"][s_] += gain_w[m].sum()
            c["mega"][s_] += (dh >= 60)[m].sum()
            c["red"][s_] += (da >= 75)[m].sum()
            c["yellow"][s_] += ((da >= 40) & (da < 75))[m].sum()
            c["lives"][s_] += new[m].sum()
        was = alive.copy()
        hp0, ar0, has0 = env.hp.copy(), env.armor.copy(), env.has[:, big].copy()
        if final is None:
            VR_.add(env, died)
            if t + 1 == end_:
                vr_keys = np.asarray(env.seat_keys, np.float64).copy()
        sc_.after(t, info["events"])
        if t + 1 == end_:
            sp_ = score.reshape(-1, 2)
            if final is None:
                final = sp_.copy()
                import copy as _cp
                reg_ = (kills.copy(), _cp.deepcopy(c), _cp.deepcopy(sty), [list(x) for x in first],
                        {k: np.array(env.stats[k], np.float64).copy() for k in SK})
                live_ = final[:, 0] == final[:, 1]
            else:
                final[live_] = sp_[live_]
                live_ = live_ & (sp_[:, 0] == sp_[:, 1])
            if OT_ and live_.any() and ot_n < int(E.OT_CAP):
                ot_n += 1
                end_ += int(round(float(E.OT_LEN) / E.DT))
    kills, c, sty, first, st_reg = reg_
    score = final.reshape(-1)
    flip = slice(None, None, -1) if swap else slice(None)
    return dict(score=score.reshape(-1, 2)[:, flip].tolist(), kills=kills.reshape(-1, 2)[:, flip].tolist(), c={k: v.tolist() for k, v in c.items()},
                overtime_periods=ot_n, first=first, minutes=minutes, games=games, weapons=list(E.WEAPONS), clock=sc_.told(),
                sty={k: v.tolist() for k, v in sty.items()}, styles=SN_, delays=set_, fw=fw_.tolist(),
                st={k: (st_reg[k] - st0[k]).tolist() for k in SK},
                swc=[np.asarray(env.seat_wc)[side == s_].sum(0).tolist() for s_ in (0, 1)],
                view=VR_.result(side, vr_keys),
                **(dict(device=DEV_[1], d30=drv.watch.result()) if job.get("torch") else {}))


def main():
    job = json.load(open(sys.argv[1]))
    if job.get("pin"):
        from checks.run import lower_priority
        lower_priority(card=bool(job.get("torch")))
    res = play(job)
    with open(sys.argv[2], "w") as fh:
        json.dump(res, fh, default=_plain)


def _plain(o):
    """numpy numbers as plain ones (a numpy array is refused: the sums the check adds must stay numbers or lists of numbers)"""
    if isinstance(o, (np.integer, np.floating, np.bool_)):
        return o.item()
    raise TypeError("not a plain number: {!r}".format(type(o)))


if __name__ == "__main__":
    main()
