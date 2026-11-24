"""2.3a: tools/duel_eval.py's BRANCH_HOOK for the races' measurement (tools/run/race_ghosts.py measure): the simulator runs with RACE=1 RACE_FIX=1
(every match a race stretch; the map's legs and its readout legs given in order, RACE_REPS times each, each run's start drawn from its own seed),
both seats the same network; at the end every run the simulator logged (env.rc_log: the leg, the rep, made / died / out of time, the time, the
health spent, his own splash by rockets and plasma, rockets and plasma fired) is written to RACE_LOG_DIR/race_<map>_<seed>.json."""
import json
import os


class Hook:
    def __init__(self, E, env, mp, seed, ev, od):
        assert getattr(E, "RACE", False) and getattr(E, "RACE_FIX", False), "race_hook: the simulator must run with RACE=1 RACE_FIX=1"
        self.E, self.env, self.mp, self.seed = E, env, mp, seed

    def top(self, t, obs, h, h2):
        pass

    def after(self, t, r, info):
        pass

    def end(self):
        env = self.env
        out = dict(map=self.mp, seed=self.seed, legs=len(env.rc_legs), readout=[L_["name"] for L_ in env.rc_ro], reps=int(self.E.RACE_REPS),
                   given=int(env.rc_fixq), runs=list(env.rc_log), in_progress=int((env.rc_leg >= 0).sum()))
        d_ = os.environ.get("RACE_LOG_DIR") or "."
        os.makedirs(d_, exist_ok=True)
        with open(os.path.join(d_, "race_{}_{}.json".format(self.mp, self.seed)), "w", encoding="utf-8") as fh_:
            json.dump(out, fh_)
