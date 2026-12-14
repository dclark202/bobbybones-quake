"""(3.0d, CARD B2, DETAILS 2 step 3) The keys that will play: from the game's finger state and the keys just drawn, what `limit_keys`
(game/game_keys.py) will play this frame, without changing any state.

One code path with the game: the answer is the game's own finger rule, `GameKeysPart._fingers`, run with book=False on a copy of the
fingers' state as `limit_keys` hands it to `_fingers` (the key budget refilled, the left hand's holds counted on: as `_KeyState`
copies it for the locked-finger sets). What `_step_take_actions` and `limit_keys` do to a policy seat's draw before the fingers act
is done here in the same order: the walk key lets the jump go (WALK_NO_JUMP), zoom off (ZOOM_OFF). The rule, read in full:
- thumb: jump down or up; index finger: strafe right (the weapon keys have a hold of their own, WKEY_FREE); ring finger: strafe
  left; middle finger: forward and back (a reversal first lets go: it passes through "none"); little finger: crouch, then walk
  (one finger: walk cannot change on a frame crouch did); every finger a hold of FINGER_HOLD frames after it acts, and the hand a
  budget of KEY_BURST actions refilled at KEY_RATE a second;
- left and right both down cancel ("none"); jump beats crouch;
- each seat's own KEY_EVERY must be 1 (the per-player block, game/game_seats.py): the left hand is read every frame, so the jump
  read between readings (JUMP_EVERY's) never happens. The function is asked only for the seats a network with the movement-and-aim
  part plays; for a seat of his (`who`) whose KEY_EVERY is not 1 it refuses (ValueError), since the game would read that seat's
  keys only every KEY_EVERY frames and draw the jump between readings from a random stream this function does not touch.
- each seat's own KEY_BURST, KEY_RATE and FIRE_HOLD (the copy of the fingers' state carries them: _KeyState.NAMES).

The answer for a seat that is not his own (a scripted seat, `who` False) is the drawn keys (the game plays the script's there).

(3.0e, card 18) With weapon=True it also answers the weapon that will be in his hand this frame, by game_hand's own rule
(weapon_after_key, the function _step_keys_mouse_and_weapon calls) on the weapon key the fingers play: the key after the weapon
keys' own 100 ms hold (_fingers: a key pressed within 4 frames of the last press plays as "none"; the key of the weapon in his hand
is no press), then a key of a weapon he does not own keeps his weapon, then a seat waiting to respawn keeps his weapon (RESPAWN_QL).
Like the keys, it follows his drawn keys, not the movement network's (_legs_step), which his seats never ride in 3.0e. No ammo rule: the game switches to an owned
weapon with no ammo (its trigger then switches an empty gun on a shot, _step_trigger: that is the trigger's, after the aim). For a seat
that is not his own the weapon is worked out from the drawn key without the hold (nothing reads it)."""
import numpy as np

from game_base3 import walk_no_jump, _KeyState  # noqa: F401
from game_keys import GameKeysPart
from game_hand import weapon_after_key
from game_seats import refill_keys

PLAYED = ("forward/back", "strafe", "jump/crouch", "walk")     # the four keys answered, as the outputs' values: forward/back 0 back,
#                                                               1 none, 2 forward; strafe 0 left, 1 none, 2 right; jump/crouch 0 none,
#                                                               1 jump, 2 crouch; walk 0 off, 1 on
ELEVEN = ("back", "no forward/back", "forward", "left", "no strafe", "right", "no jump/crouch", "jump", "crouch", "walk off", "walk on")


class _NoBook:
    """the game object _fingers is called on when it books nothing (book=False reads no attribute of it)"""


def fingers_before(game):
    """a copy of the fingers' state as limit_keys hands it to _fingers this frame: the budget refilled, the left hand's holds counted
    on by one frame, the weapon keys' hold as limit_keys makes it. Reads the game; changes nothing"""
    S = _KeyState(game, 1, None)
    S.key_tok = refill_keys(S.key_burst, S.key_rate, S.key_tok)
    S.key_hold = S.key_hold + 1
    n = len(S.key_last)
    if S.wkey_hold is None or len(S.wkey_hold) != n:
        S.wkey_hold = np.full(n, 4, np.int64)
    return S


def keys_will_play(game, drawn, who=None, weapon=False, fire=False):
    """the keys limit_keys will play this frame for the draws `drawn` [seats, outputs] (the actions as step() receives them, the keep
    column, if any, cut), from the game's state before the frame -> [seats, 4] int64: forward/back, strafe, jump/crouch, walk.
    who: the seats his network plays (default: the game's script == 0). weapon: also the weapon in his hand this frame (see the module's
    note) -> ([seats, 4], [seats] int64, the game's weapon numbers). fire: (3.0g G2) also the fire finger as the right hand plays it
    (each seat's FIRE_HOLD: a change of the fire key within its hold plays as the key's last state) -> the answers above and [seats]
    int64 (0 the fire key up, 1 down), in that order. Changes nothing on the game"""
    a = np.array(drawn, np.int64, copy=True)
    if who is None:
        who = np.asarray(game.script) == 0
    who = np.asarray(who, bool)
    S = fingers_before(game)
    other = who & (np.asarray(S.key_every) != 1)
    if other.any():
        raise ValueError("the keys that will play are worked out for KEY_EVERY 1 only: seats {} have {}".format(
            np.nonzero(other)[0][:8].tolist(), np.asarray(S.key_every)[other][:8].tolist()))
    walk_no_jump(a)
    if a.shape[1] > 8:
        a[:, 8] = np.where(who, 0, a[:, 8])
    dec = np.ones(len(a), bool)                               # (KEY_EVERY 1: every seat's left hand read this frame)
    in_hand = np.array(S.weapon, np.int64, copy=True)       # (before _fingers: it reads S.weapon, changes none of it)
    GameKeysPart._fingers(_NoBook(), S, a, who, dec, False)
    keys = np.stack([a[:, 0], a[:, 1], a[:, 2], a[:, 7]], 1).astype(np.int64)
    out = [keys]
    if weapon:
        out.append(weapon_after_key(in_hand, a[:, 6], S.has, np.asarray(S.rsp_wait) > 0))
    if fire:
        out.append(np.asarray(a[:, 5], np.int64).copy())
    return out[0] if len(out) == 1 else tuple(out)


def eleven(played):
    """the keys that will play [seats, 4] as the eleven numbers the movement-and-aim part reads [seats, 11] (ELEVEN's order)"""
    p = np.asarray(played, np.int64)
    out = np.zeros((len(p), 11), np.float32)
    ar = np.arange(len(p))
    out[ar, p[:, 0]] = 1.0
    out[ar, 3 + p[:, 1]] = 1.0
    out[ar, 6 + p[:, 2]] = 1.0
    out[ar, 9 + p[:, 3]] = 1.0
    return out
