"""A recorded game driven frame by frame as the carry's replay drives it (tests/replay/play.py: the same build, the same calls in the
same order), with a hook before and after each step, and the inputs compared to the recording on every frame (3.0c's 899 columns the game still
makes: tests/replay/play.py _row, _ref), so a test also shows
that it changed nothing in the game (the inputs stay equal to the recording's).

    for t, env, act, obs in frames(path, before=f, after=g): ...

before(t, env, act) is called before env.step(act); after(t, env, act, obs) after it. Returns a report: frames, seats, the frames whose
inputs differ from the recording (should be none)."""
import json

import numpy as np


def drive(path, before=None, after=None, frames=None, on_frame=None):
    from tests.replay import play as P
    z = np.load(path)
    meta = json.loads(str(z["meta"]))
    E, env, curriculum = P.build(meta)
    T = int(frames or meta["frames"])
    ans_k = ("bel", "ok", "band", "ztop", "fut")
    ans_v = {k: z[k] for k in ans_k}
    fsn, fsn_on, want = z["fsn"], z["fsn_on"], z["want"]
    hev_call = z["hev_call"] if "hev_call" in z.files else None
    act_r, obs_r = z["act"], z["obs"]
    lgn = z["lgn"]
    rollout = int(meta["rollout"])
    gate = float(meta["brain_g"])
    env.observe()
    rep = dict(recording=path, map=meta["map"], frames=T, seats=int(meta["n"]), inputs_differ=[])
    for t in range(T):
        if t % rollout == 0:
            curriculum((0.0, 120.0, float(meta["trainer_live"].get("DMG_REWARD", 0.005)), 1.0))
            env.set_brain_g(np.full(env.n, gate, np.float32))
        if hev_call is not None and hev_call[t]:
            env.head_events()
        if fsn_on[t]:
            env.fg_score = np.asarray(fsn[t], np.float32)
        env.brain_in({k: ans_v[k][t] for k in ans_k})
        env.legs_lg = lgn[t]
        act = act_r[t]
        if before is not None:
            before(t, env, act)
        obs, rew, done, info = env.step(act)
        flat = P._row(obs)
        if want[t]:
            env.fight_feat()
        if not np.array_equal(np.asarray(flat), P._ref(obs_r[t]), equal_nan=True) and len(rep["inputs_differ"]) < 20:
            rep["inputs_differ"].append(t)
        if after is not None:
            after(t, env, act, obs)
    return rep
