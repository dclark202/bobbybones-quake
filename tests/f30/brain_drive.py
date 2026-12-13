"""(3.0f S4b) A game for the brain truth's tests: one match on one map, both seats played by a save through the checks' own player
(checks/torch_seats.py, set up as checks/arena.py play() sets a game: the job built by checks/run.py build_jobs from the save), whole games
(no rounds cut short), stepped frame by frame. The setup is the one tests/branch/game.py uses for its checks' games.

    G = BrainGame(save, map, seed)
    for t in range(T): r, info, a = G.step()"""
import argparse
import os
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
SAVE = os.path.join("data", "runs", "start_30e_from_30d", "control_30d_end.pt")


class BrainGame:
    def __init__(self, save, mp, seed, hook=None):
        """hook: called with the game's module once it is imported (its settings the save's), before the game is made"""
        import settings
        from checks.run import build_jobs
        gs = os.path.join(ROOT, "settings", "game.toml")
        ns = argparse.Namespace(he=save, opp=save, maps=mp, games=1, batch=1, minutes=10.0, seed=seed, settings=gs, player="he")
        jobs, _ = build_jobs(ns, tempfile.mkdtemp(prefix="brain_job_"))
        job = {k: v for k, v in jobs[0].items() if k != "_out"}
        settings.use(job["settings"], player=job.get("player"))
        import duel_env_ffa as E
        if hook is not None:
            hook(E)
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
        for attr, key, base in (("hold_seat", "hold", E.INTENT_HOLD), ("contact_seat", "contact", E.CONTACT_FREE),
                                ("wown_seat", "wown", E.WEAPON_OWN)):
            v_ = np.full(env.n, float(base), np.float32)
            v_[he_s], v_[op_s] = float(ss["he"].get(key, base)), float(ss["opp"].get(key, base))
            setattr(env, attr, v_)
        for side_, seats_ in (("he", he_s), ("opp", op_s)):
            env.set_seat_block(seats_, job["blocks"][side_])
        env.set_seat_values(np.arange(env.n), {"SIDE_TABLES": True})    # (the fair records and side tables made: his inputs do not read them)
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
        drv = Driver([(he_s, pol, seed), (op_s, opp, seed + 1)], mp, device=dev)
        drv.start(env)
        env.stag_first[:] = False
        env._game_draw = lambda m_: (env._game_start(int(m_)), True)[1]
        groups, _, prev_done, _ = env.step(np.zeros((env.n, len(E.ACTION_DIMS)), np.int64))
        env.round_len = env.arena_len = 1e9
        self.sc = SeatClock(E, env, he_s, op_s, (job["rounds"][0], job["rounds"][1]))
        self.env, self.drv = env, drv
        self.groups, self.prev_done, self.t = groups, prev_done, -1

    def step(self):
        self.t += 1
        a = self.drv.frame(self.env, self.groups, clock=self.sc.before, done=self.prev_done)
        self.groups, r, self.prev_done, info = self.env.step(a)
        self.sc.after(self.t, info["events"])
        return r, info, a


def save_path():
    """the save in the main checkout's data folder (a worktree has none of its own)"""
    from tests.d30 import common as C
    return os.path.join(C.main_checkout(), SAVE)
