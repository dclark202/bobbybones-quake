"""(W-162) The branch player: one check game (checks/arena.py play()'s set-up, line for line, one match: seat 0 his, seat 1 the other
side) stepped one frame at a time, copied whole mid-play, and reseeded for common random numbers.

    G = Game(save, map, seed)              the game at 0:00, both sides the save, each seat under the save's own block (rule 10)
    r, info, a = G.step(force=None)        one frame: the checks' driver's draw, then (force: his target, column 10) the game's step
    H = G.copy()                           everything the frame reads and writes: the game, both sides' memories and held state, the streams
    H.reseed(k)                            every random stream of the game and of both sides from k (the two branches of a pair: the same k)

Feeds W-162: is the difference between fighting and leaving, played out from the same moment, steady enough to teach from."""
import copy
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "game"))

import copyreg  # noqa: E402
import importlib  # noqa: E402
import types  # noqa: E402

copyreg.pickle(types.ModuleType, lambda m: (importlib.import_module, (m.__name__,)))   # (a module is copied as itself)

SAVE = os.path.join(ROOT, "data", "runs", "start_30e_from_30d", "control_30d_end.pt")
CS = CURRENT = None                                          # (the movement library's player state: its finder, and the game that holds it now)
TRAIN_PAY = None                                             # (set by Game: the trainer's pay values, read from the settings file)


def job_for(save, mp, seed):
    """the check's job, built by the checks' own build_jobs (checks/run.py) from the save, one match, his block laid over the file"""
    import argparse
    import tempfile
    from checks.run import build_jobs
    gs = os.path.join(ROOT, "settings", "game.toml")
    ns = argparse.Namespace(he=save, opp=save, maps=mp, games=1, batch=1, minutes=10.0, seed=seed, settings=gs, player="he")
    jobs, told = build_jobs(ns, tempfile.mkdtemp(prefix="branch_job_"))
    return {k: v for k, v in jobs[0].items() if k != "_out"}, told


class Game:
    def __init__(self, save, mp, seed, train_pay=True):
        job, self.told = job_for(save, mp, seed)
        import settings
        settings.use(job["settings"], player=job.get("player"))
        import duel_env_ffa as E
        from checks.torch_seats import TorchSeats as Driver, TorchSide as Side, device
        from checks.arena import SeatClock, set_delays
        self.E = E
        dev = device()[0]
        pol = Side(job["he"], 1, device=dev)
        opp = Side(job["opp"], 2, device=dev)
        ss = job["seat_settings"]
        nav_ = settings.repo("data/maps/nav_{}_sim.json".format(mp))
        env = E.DuelEnv(settings.repo("data/maps/{}.bsp".format(mp)), n_matches=1, seed=seed, loadout="all",
                        nav=nav_ if os.path.exists(nav_) else None)
        he_s, op_s = np.arange(0, env.n, 2), np.arange(1, env.n, 2)
        set_delays(E, env, [(he_s, ss["he"]["react_ms"], ss["he"]["acquire_ms"]), (op_s, ss["opp"]["react_ms"], ss["opp"]["acquire_ms"])])
        for attr, key, base in (("hold_seat", "hold", E.INTENT_HOLD), ("contact_seat", "contact", E.CONTACT_FREE), ("wown_seat", "wown", E.WEAPON_OWN)):
            v_ = np.full(env.n, float(base), np.float32)
            v_[he_s], v_[op_s] = float(ss["he"][key]), float(ss["opp"][key])
            setattr(env, attr, v_)
        for side_, seats_ in (("he", he_s), ("opp", op_s)):
            env.set_seat_block(seats_, job["blocks"][side_])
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
        self.pay_was = dict(dmg_reward=float(env.dmg_reward), dmg_taken_w=float(env.dmg_taken_w), lg_dmg_pay=float(getattr(env, "lg_dmg_pay", 1.0)))
        if train_pay:                                        # the trainer's pay values (duel_env_ffa's trainer set-up, the curriculum's message)
            S = settings.read(job["settings"])
            env.dmg_reward, env.dmg_taken_w = float(S.DMG_REWARD), float(S.DMG_TAKEN_W)
            if hasattr(env, "lg_dmg_pay"):
                env.lg_dmg_pay = float(S.LG_DMG_PAY)
        self.pay_used = dict(dmg_reward=float(env.dmg_reward), dmg_taken_w=float(env.dmg_taken_w), lg_dmg_pay=float(getattr(env, "lg_dmg_pay", 1.0)))
        drv = Driver([(np.array([0]), pol, seed), (np.array([1]), opp, seed + 1)], mp, device=dev)
        drv.start(env)
        env.stag_first[:] = False
        env._game_draw = lambda m_: (env._game_start(int(m_)), True)[1]
        groups, _, prev_done, _ = env.step(np.zeros((env.n, len(E.ACTION_DIMS)), np.int64))
        if not (env.game > 0).all() or env.g_tick.any() or not prev_done.all():
            raise RuntimeError("the game did not begin at 0:00")
        env.round_len = env.arena_len = 1e9
        self.sc = SeatClock(E, env, np.array([0]), np.array([1]), (job["rounds"][0], job["rounds"][1]))
        self.env, self.drv, self.pol, self.opp = env, drv, pol, opp
        self.groups, self.prev_done, self.t = groups, prev_done, -1
        global CS, CURRENT
        from tests.branch.cstate import CState
        CS, CURRENT = CState(env.w, env.n), self
        self.cb = None

    def _own(self):
        """the movement library's player state is one for the process: the game about to step holds it (the one that held it
        keeps its bytes)"""
        global CURRENT
        if CURRENT is not self:
            if CURRENT is not None:
                CURRENT.cb = CS.save()
            CS.load(self.cb)
            CURRENT = self

    def step(self, force=None):
        """one frame as the check plays it; force: his target (column 10 of seat 0's action) put in place of his own on this frame"""
        self._own()
        self.t += 1
        a = self.drv.frame(self.env, self.groups, clock=self.sc.before, done=self.prev_done)
        self.drawn = int(a[0, 10])
        self.v_at = self.values()                            # (his value of the state this frame's network step read)
        if force is not None:                                # (his target: the game's own measurement hook, force_intent, read at once and
            a[0, 10] = int(force)                            # held, game/game_targets_intent.py; and his action's target column)
            self.env.force_intent = np.array([int(force), -1], np.int64)
        else:
            self.env.force_intent = None
        self.groups, r, self.prev_done, info = self.env.step(a)
        self.sc.after(self.t, info["events"])
        return r, info, a

    def values(self):
        """his value now (the network's v and v2 heads on his memory after the last network step: TorchSide.h)"""
        net, h = self.pol.net, self.pol.h
        with torch.no_grad():
            return float(net.v(h)[0, 0]), [float(x) for x in net.v2(h)[0]]

    def copy(self):
        """the whole game and both sides (one deepcopy, so what they share stays shared); the torch streams by their states"""
        gens = self._gens()
        states = [g.get_state() for g in gens]
        memo = {id(g): g for g in gens}                      # (a torch stream is not deep-copied: it is made anew below)
        for w in self._worlds():                             # (the movement library's handle is one for the process: shared; its
            memo[id(w)] = w                                  # player state is copied by its bytes, cb)
            memo[id(w.lib)] = w.lib
        cb = CS.save() if CURRENT is self else self.cb
        new = copy.deepcopy(self, memo)
        new.cb = cb
        ne = new.env                                         # (the check's game start, a closure on its game: on the copy's own)
        ne._game_draw = lambda m_: (ne._game_start(int(m_)), True)[1]
        ng = []
        for g, st in zip(gens, states):
            g2 = torch.Generator(device=g.device)
            g2.set_state(st)
            ng.append(g2)
        new._set_gens(ng)
        return new

    def _worlds(self):
        import qsim
        out = []
        for v in list(vars(self.env).values()) + [getattr(getattr(self.env, "teacher", None), "w", None)]:
            if isinstance(v, qsim.World) and all(v is not x for x in out):
                out.append(v)
        return out

    def _gens(self):
        return [self.drv.gen, self.drv.dgen, self.pol.hgen, self.opp.hgen]

    def _set_gens(self, gs):
        self.drv.gen, self.drv.dgen, self.pol.hgen, self.opp.hgen = gs

    def np_streams(self):
        """(name, stream) of every numpy random stream the game holds as an attribute"""
        out = []
        for k, v in sorted(vars(self.env).items()):
            if isinstance(v, (np.random.Generator, np.random.RandomState)):
                out.append((k, v))
        return out

    def reseed(self, k):
        """every random stream from k: the game's numpy streams (each its own offset), the draw's, the dice's, both held draws'"""
        for j, (name, g) in enumerate(self.np_streams()):
            s_ = int(k) * 1000 + j
            if isinstance(g, np.random.Generator):          # (in place: whatever else holds the stream sees the same)
                g.bit_generator.state = type(g.bit_generator)(s_).state
            else:
                g.seed(s_ % (2 ** 32))
        self._set_gens([torch.Generator().manual_seed(int(k) * 1000 + 101 + j) for j in range(4)])
