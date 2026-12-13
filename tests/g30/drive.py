"""(3.0g G1a, G1b) A game of the trainer's own set-up (teacher/train/game30.py new_game: every value from the settings file, rounds, pro
starts, item runs, staggered first games, the league's seats as the trainer lays them) played by the checks' one player
(checks/torch_seats.py TorchSeats: the network's step and the trainer's draw, teacher/train/draw30.py) on the CPU, each side's seats under
its save's own block (rule 10), stepped frame by frame. The match's layout (tests/g30/match_layout_make.py) and the dice's tests use it.

    G = CheckGame(map, matches, seed, he_save, opp_save)      his save on the even seats, the other on the odd ones
    G.step() -> (pay, info, actions)                          one frame: the draw, then the game's step"""
import argparse
import os
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
for _p in (ROOT, os.path.join(ROOT, "game"), os.path.join(ROOT, "teacher", "train")):
    if _p not in sys.path:
        sys.path.insert(0, _p)


class CheckGame:
    def __init__(self, mp, matches, seed, he, opp):
        import settings
        from checks.run import build_jobs
        gs = os.path.join(ROOT, "settings", "game.toml")
        ns = argparse.Namespace(he=he, opp=opp, maps=mp, games=2, batch=2, minutes=10.0, seed=seed, settings=gs, player="he")
        jobs, _ = build_jobs(ns, tempfile.mkdtemp(prefix="g30_drive_"))
        job = {k: v for k, v in jobs[0].items() if k != "_out"}
        settings.use(job["settings"], player=job.get("player"))
        import game30 as E
        from checks.torch_seats import TorchSeats, TorchSide
        from teacher import seat30f
        self.E, self.seat30f = E, seat30f
        env = E.new_game(mp, matches, seed)
        n = env.n
        he_s, op_s = np.arange(0, n, 2), np.arange(1, n, 2)
        for side_, seats_ in (("he", he_s), ("opp", op_s)):
            env.set_seat_block(seats_, job["blocks"][side_])
        self.drv = TorchSeats([(he_s, TorchSide(he)), (op_s, TorchSide(opp))], mp)
        self.drv.start(env)
        self.env = env
        self.groups, self.pay, self.done, self.info = env.step(np.zeros((n, len(E.ACTION_DIMS)), np.int64))
        self.died = seat30f.died_of(self.info)
        self.act = None

    def step(self):
        self.act = self.drv.frame(self.env, self.groups, done=self.done, died=self.died)
        self.groups, self.pay, self.done, self.info = self.env.step(self.act)
        self.died = self.seat30f.died_of(self.info)
        return self.pay, self.info, self.act
