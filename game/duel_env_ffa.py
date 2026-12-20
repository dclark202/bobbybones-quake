"""Duel simulator: two players per match, all duel weapons, items, damage, knockback, respawn. Self-play ready.

Same movement physics as movement_env (human 125 fps substeps). Each player only knows what a human would:
the opponent's position when in line of sight and inside a 110 degree view (150 ms late), or roughly when
heard nearby; incoming projectiles; item positions (map knowledge) and whether an item is up only while
looking at it. One policy can control both players (self-play).
Reward: +1 frag, -1 death (suicide = death), plus optional damage-dealt / item shaping (curriculum).

Weapons, measured on a real server (plugins/weaponlab.py, sim/validate_weapons.py, docs/RESULTS.md):
  rocket launcher   100 direct, 84 splash within 120 units, 1000 u/s, refire 0.8 s
  railgun           80, instant, refire 1.5 s
  lightning gun     6 per 50 ms, range 768
  machine gun       5 per 100 ms (the starting weapon)
  shotgun           20 pellets x 5, spread ~3 degrees (100 at 100 units, 60 at 300, 25 at 600), refire 1 s
  grenade launcher  100 direct, 100 splash within 150, 700 u/s with gravity, bounces, 2.5 s fuse, refire 0.8 s
  plasma gun        20 per hit every 100 ms, 2000 u/s, 15 splash within 20 units
  heavy machine gun 8 per 75 ms
  gauntlet          50 per 400 ms, melee reach
  A shot leaves one frame after the command; a projectile does not move on the frame it appears.
  Knockback: 5 u/s per point, with a factor per weapon; splash pushes upward; own splash damage is halved.
Items (Quake Live duel rules; pickup amounts measured on a real server, ammo caps not yet):
  health +5 (to 200) / +25 / +50 (to 100) / mega +100 (to 200), respawn 35 s; armor shard +5 / 25 / 50 / 100
  (to 200), respawn 25 s; weapons respawn 5 s; ammo 40 s. Armor absorbs 2/3 of damage. Health and armor above
  100 decay 1 per second. Spawn: 125 health, 0 armor.
Aim: mouse-like turn speeds (0.1 .. 60 degrees per frame) followed with a little inertia; jerky changes cost a
tiny bit of reward. The reticle-to-enemy distance is an input, computed from the player's current view and the
opponent's (150 ms old) position.
Weapon drills: in a share of rounds both players have exactly one weapon (see drill_p / drill_weapons)."""
from game_base3 import *  # noqa: F401,F403  (the game's shared names, re-exported)
from game_setup import GameSetupPart  # noqa: E402
from game_scripted import GameScriptedPart  # noqa: E402
from game_drills import GameDrillsPart  # noqa: E402
from game_rounds import GameRoundsPart  # noqa: E402
from game_targets import GameTargetsPart  # noqa: E402
from game_senses import GameSensesPart  # noqa: E402
from game_legs import GameLegsPart  # noqa: E402
from game_truth import GameTruthPart  # noqa: E402
from game_hand import GameHandPart  # noqa: E402
from game_inputs import GameInputsPart  # noqa: E402
from game_weapons import GameWeaponsPart  # noqa: E402
from game_pay import GamePayPart  # noqa: E402
from game_inputs_belief import GameInputsBeliefPart  # noqa: E402
from inputs_groups import GameInputGroupsPart  # noqa: E402
from inputs_teacher_only import GameInputsTeacherOnlyPart  # noqa: E402
from game_jumps import GameJumpsPart  # noqa: E402
from game_keys import GameKeysPart  # noqa: E402
from game_step import GameStepPart  # noqa: E402
from game_seats import GameSeatsPart  # noqa: E402
from enemy_way import GameEnemyWayPart  # noqa: E402
from inputs_slide import GameSlidePart  # noqa: E402
from game_sense_trace import GameSenseTracePart  # noqa: E402
from weapon_readouts import GameWeaponReadoutsPart  # noqa: E402
from inputs_weapon_choice import GameWeaponChoicePart  # noqa: E402
from weapon_rows import GameWeaponRowsPart  # noqa: E402
from rocket_row import GameRocketRowPart  # noqa: E402
from splash_spot import GameSplashSpotPart  # noqa: E402  (ex_3.0_3: the spot a rocket is worth most at)
from enemy_ahead import GameEnemyAheadPart  # noqa: E402  (ex_3.0_3: where the enemy he sees will be)
from fair_records import GameFairRecordsPart  # noqa: E402  (3.0f S1: the fair records of the enemy's weapons)
from enemy_rows import GameEnemyRowsPart  # noqa: E402  (3.0f S1: the enemy's nine weapon rows)
from situation import GameSituationPart  # noqa: E402  (3.0f S1: the situation block; _side_tables)
from cf_common import GameCounterfactualsPart  # noqa: E402  (3.0f S2: the counterfactual labels)
from game_dice import GameDicePart  # noqa: E402  (3.0g G1a: the match's dice)
from fight_readouts import GameFightReadoutsPart  # noqa: E402  (3.0d-rr: the fight readouts)


class DuelEnv(GameSetupPart, GameScriptedPart, GameDrillsPart, GameRoundsPart, GameTargetsPart, GameSensesPart, GameLegsPart, GameTruthPart, GameHandPart, GameInputsPart, GameWeaponsPart, GamePayPart, GameInputsBeliefPart, GameInputGroupsPart, GameInputsTeacherOnlyPart, GameJumpsPart, GameKeysPart, GameStepPart, GameSeatsPart, GameEnemyWayPart, GameSlidePart, GameSenseTracePart, GameWeaponReadoutsPart, GameWeaponChoicePart, GameWeaponRowsPart, GameRocketRowPart, GameSplashSpotPart, GameEnemyAheadPart, GameFairRecordsPart, GameEnemyRowsPart, GameSituationPart, GameCounterfactualsPart, GameDicePart, GameFightReadoutsPart):
    MOVE = MOVE
    # the per-player names a seat may hold a value of its own of (checks/run.py reads this tuple from the source: no comment inside it):
    # the eyes' (read through _sa) and, from 3.0d's stage 2b on, the hand's and the keys' and 3.0d's own (game/game_seats.py SEAT_OWN)
    SEAT_AIM = ("PERCEPT_SIGMA", "PERCEPT_SPEED", "FLINCH_PER_DMG", "FLINCH_MAX", "FLINCH_TAU", "MOTOR_NOISE", "MOTOR_BASE",
                "AIM2_W", "AIM2_C_SLIP", "AIM2_S0", "AIM2_CAP_SLIP", "AIM2_C_ECC", "AIM2_E0", "AIM2_CAP_ECC",
                "AIM2_SPLIT_W", "AIM2_FOCUS_GAIN", "AIM2_FOCUS_SIG", "AIM2_FLINCH",
                "AIM3_W", "AIM3_PURSUIT_TAU", "AIM3_PURSUIT_GAIN", "AIM3_FIX_TAU", "AIM3_SIZE_A", "AIM3_SIZE_B", "AIM3_LEAD", "AIM3_RELOAD",
                "AIM5_LEAD",
                "PAD_DEG", "HB_CODIR", "FIRE_HOLD", "KEY_BURST", "KEY_EVERY", "KEY_RATE", "KEY_SETS",
                "ENEMY_WAY", "HEAR_TREND", "NOISE_DELAYED", "ENEMY_ITEM_SEEN", "AIM_DICE_MEMORY_MS", "HOLD_TARGETS", "SENSE_POINT",
                "WEAPON_KEY_MASK", "ABSENT_TARGET_MASK", "SIDE_TABLES", "AIM_LABEL", "NO_LG", "DMG_W", "UNOWNED_IN_PAY", "RAIL_FAR_PAY",
                "PREDICTS_ENEMY_RIGHT", "SEES_ENEMY_RIGHT")


# the inputs the game gives: by group, as game/inputs_declared.py declares them; observe() and step() return {group: [seats, inputs]}.
# A network's one row a seat is made from them by a statement (an ordered list of declared inputs): 3.0c's is teacher/inputs_30c.py
from inputs_declared import GROUPS, NAMES  # noqa: E402,F401


def new_game(map_name, n_matches, seed):
    """(carry stage 2) a game of one map with n_matches two-seat matches, built and set as 3.0c's training builds and sets it (its
    trainer's worker, sim/train_duel_rnn.py worker(), and the trainer's curriculum message, all at their 3.0c values): every value
    from the settings file"""
    import os
    P = _paths
    nav = os.path.join(P.REPO, "data", "maps", "nav_{}_sim.json".format(map_name))
    env = DuelEnv(os.path.join(P.REPO, "data", "maps", map_name + ".bsp"), n_matches=n_matches, seed=seed,
                  nav=nav if os.path.exists(nav) else None, close_p=S.CLOSE_P_FIRST, loadout=S.LOADOUT,
                  teacher=P.repo(S.TEACHER) if S.TEACHER else None)
    W = WEAPONS
    env.item_seek = S.ITEM_SEEK
    env.stack_p, env.near_item_p = S.STACK_P, S.NEAR_ITEM_P
    env.drill_p = S.DRILL_P
    env.react_frames = round(S.REACT_MS / 25)
    env.acquire_frames = round(S.ACQUIRE_MS / 25)
    env.kind_p = tuple(S.KIND_P)
    env.bot_p = S.BOT_P
    env.loadout_p = tuple(S.LOADOUT_P)
    env.dmg_taken_w = S.DMG_TAKEN_W
    env.no_walk = S.NO_WALK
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
    env.round_t[:] = 1e9                                     # every round starts anew at the first step
    env._teach_update()
    env.close_p, env.round_len, env.dmg_reward = S.CLOSE_P, S.ROUND_LEN, S.DMG_REWARD
    return env


__all__ = [_k for _k in dir() if not _k.startswith("__")]      # (every global, the private ones too: the next file imports them all)
