"""The simulator that gives the cleaned input list 30c (3.0c: list 30a with the 9 "b30c fingers" columns (FINGER_IN) inserted before its 4-column tail): the group
module (sim/duel_env_ffa.py) unchanged, its observe() giving only the list's columns, in the list's order. Everything else (the game, the
switches, the pay, the names the trainer reads) is the group module's own: this file has no simulator code.

    --env duel_env_ffa30c                     the trainer; a network of this list (list 30a widened, the 9 columns added at zero: tools/init_30c.py widen)
    OBS_DIM, INPUT_LIST, INPUT_NAMES, INPUT_SRC, N_BRAIN, N_HANDS

The checks (tools/duel_eval.py) play in the full simulator and give each network its own columns by name, so a network of this list meets
an older one there with nothing changed for either."""
import numpy as np

import duel_env_ffa as _B
import input_list as _IL

INPUT_LIST = _IL.load("30c")
assert INPUT_LIST["full"] <= _B.OBS_DIM, "the list was made for {} inputs, the simulator has {}".format(INPUT_LIST["full"], _B.OBS_DIM)   # (2.1: taken by name;
#                                                             the full list may have grown at its end since)
INPUT_NAMES = [tuple(x) for x in INPUT_LIST["names"]]
INPUT_SRC = np.asarray(INPUT_LIST["src"], np.int64)
N_BRAIN, N_HANDS = int(INPUT_LIST["n_brain"]), int(INPUT_LIST["n_hands"])
OBS_DIM = int(len(INPUT_SRC))
OBS_FULL = int(_B.OBS_DIM)
_OBS_KEEP_MASK = np.zeros(OBS_FULL, bool)
_OBS_KEEP_MASK[INPUT_SRC] = True


def col(group, name):
    """the list's column of an input by its name"""
    return INPUT_NAMES.index((group, name))


class DuelEnv(_B.DuelEnv):
    """the list is taken where the inputs leave the simulator: inside a step the simulator's own code (the moments, the scripted
    seats) sees its full list as always"""
    _in_step = False
    _obs_keep_mask = _OBS_KEEP_MASK

    def observe(self):
        o = super().observe()
        return o if self._in_step else o[:, INPUT_SRC]

    def observe_full(self):
        return super().observe()

    def step(self, actions):
        self._in_step = True
        try:
            obs, rew, done, info = super().step(actions)
        finally:
            self._in_step = False
        return obs[:, INPUT_SRC], rew, done, info


def new_game(map_name, n_matches, seed):
    """(carry stage 2) a game of one map with n_matches two-seat matches, built and set as 3.0c's training builds and sets it (its
    trainer's worker, sim/train_duel_rnn.py worker(), and the trainer's curriculum message, all at their 3.0c values): every value
    from the settings file"""
    import os
    S, P = _B.S, _B._paths
    nav = os.path.join(P.REPO, "data", "maps", "nav_{}_sim.json".format(map_name))
    env = DuelEnv(os.path.join(P.REPO, "data", "maps", map_name + ".bsp"), n_matches=n_matches, seed=seed,
                  nav=nav if os.path.exists(nav) else None, close_p=S.CLOSE_P_FIRST, loadout=S.LOADOUT,
                  teacher=P.repo(S.TEACHER) if S.TEACHER else None)
    W = _B.WEAPONS
    env.item_reward = S.ITEM_REWARD
    env.item_seek = S.ITEM_SEEK
    env.intent_seek, env.item_loss = S.INTENT_SEEK, S.ITEM_LOSS
    env.stack_p, env.near_item_p = S.STACK_P, S.NEAR_ITEM_P
    env.drill_p = S.DRILL_P
    env.react_frames = round(S.REACT_MS / 25)
    env.acquire_frames = round(S.ACQUIRE_MS / 25)
    env.kind_p = tuple(S.KIND_P)
    assert env.lab is None, "a test map is not 3.0c's game"
    env.bot_p = S.BOT_P
    env.loadout_p = tuple(S.LOADOUT_P)
    env.lab_items_p = S.LAB_ITEMS_P
    env.lab_gun_p = S.LAB_GUN_P
    env.dmg_taken_w = S.DMG_TAKEN_W
    env.no_walk = S.NO_WALK
    env.arena_len, env.arena_full_p = S.ARENA_LEN, S.ARENA_FULL_P
    env.arena_sets = [tuple(W.index(x) for x in s_) for s_ in S.ARENA_SETS]
    env.arena_rooms = tuple({"box": 1, "env": 2, "yard": 3}[x] for x in S.ARENA_ROOMS)
    env.arena_stack = S.ARENA_STACK
    env.sg_spawn = S.SG_SPAWN
    env.drill_weapons = tuple(W.index(w) for w in S.DRILL_WEAPONS)
    if hasattr(env, "teach_runs"):
        env.teach_runs = "none" if map_name in S.TEACHER_SKIP else ("jump" if map_name + ":item" in S.TEACHER_SKIP else "all")
    if hasattr(env, "count_even"):
        env.count_even = True
    i_ = np.arange(env.n)                                    # (the trainer's seats: the odd seats of the second half are the league's, an older
    league_ = (i_ >= env.n // 2) & (i_ % 2 == 1)             # self that is never learnt from)
    if hasattr(env, "legs_keep_who"):
        env.legs_keep_who = ~league_
    if hasattr(env, "rc_mine"):
        env.rc_mine = ~league_
    env.round_t[:] = 1e9                                     # every round starts anew at the first step
    env._teach_update()
    env.close_p, env.round_len, env.dmg_reward, env.intent_seek = S.CLOSE_P, S.ROUND_LEN, S.DMG_REWARD, S.INTENT_SEEK
    return env


def __getattr__(name):                                      # everything else is the group module's
    return getattr(_B, name)
