"""(3.0d, CARD C3, DETAILS 3 inputs 8 and 9; the design of WORKLOG W-042 and docs/design/MELD.md section 7, "Decided 12-07") Hearing's
"coming or going" and "no trend yet": how fast the distance between him and a sound's maker changed since the last sound from that
same player, per second, with an error of its own; and a flag that is 1 until there is such a trend.

- The change is of the true distance between the two (not of two heard distances: each heard distance carries a fresh 10% error,
  which at 500 units and 0.3 s between steps is about 235 units a second of error against a running speed of 320), from the
  previous sound of that same player to this one, divided by the seconds between them; plus an error of 80 units a second (set by
  hand: nothing measured from people exists for it), one fresh draw a sound.
- Signed "coming" +: the distance shrinking is a positive closing speed (the column's old name in game_senses.hear: `close`).
- There is a trend only when the same player made a sound no more than 1 s before (MELD.md section 7: "no earlier sound from that
  player within 1 s"; a weapon's hum is a sound on every frame, so it gives a trend all the time). Otherwise the value is 0 and the
  flag "no trend yet" is 1.
- Scale: the hearing group's column as it stands, the closing speed / 400 clipped at +-1.5, through the same reaction delay as the
  rest of hearing (the group's `_evd("ear", ...)`).

What hear() does not keep today and this needs (kept by `TrendMemory`): for every listener and every other player of his group, the
true distance at that player's last sound and the seconds since it. hear() keeps only the last sound from anyone (`ear`, `ear_t`)
and, per player, the seconds since he was last heard by any of several paths (`v02_ht`, reset by hear() and by the other hearing
paths alike), never a distance."""
import numpy as np

try:
    from inputs_declared import Input
except ImportError:                                          # pragma: no cover
    from game.inputs_declared import Input

# The hearing group's two declarations when wired: 'coming or going' is declared anew (today: "always 0"); 'no trend yet' is new,
# after it. Averages and spreads: not measured yet (measured on 3.0c's end's play before the start).
_FOR = ("; for 3 s after the last heard sound, else 0; as old as his reaction time (100 ms; 125 ms once his 2 s of focus are spent) "
        "(game/hearing_trend.py)")
COMING_OR_GOING = Input('coming or going',
                        "how fast the true distance between him and the maker of the last heard sound shrank since that player's "
                        "previous sound (+ coming, - going), units a second, plus an error of sd 80 units a second drawn once a sound; "
                        "0 when that player made no sound in the second before" + _FOR,
                        'units/s / 400', '-1.5 to 1.5 (clipped)', 'hearing', False, None, None)
NO_TREND_YET = Input('no trend yet',
                     "1 when the last heard sound's maker made no other sound in the second before it (so 'coming or going' holds "
                     "nothing), or nothing was heard in the last 3 s; 0 when 'coming or going' holds a trend; a weapon's hum, heard "
                     "every frame, gives a trend all the time; as old as his reaction time (game/hearing_trend.py)",
                     'flag', '0 or 1', 'hearing', False, None, None)

ERROR = 80.0                                           # units a second (W-042, set by hand)
WINDOW = 1.0                                                 # seconds: the earlier sound from the same player at most this old
SCALE, CLIP = 400.0, 1.5                                     # the hearing group's column: units a second / 400, clipped
NO_SOUND = 1e9


def coming_or_going(d_now, d_before, since, fresh, error=ERROR, window=WINDOW):
    """for sounds heard now: (the closing speed in units a second, + coming, 0 without a trend; the flag "no trend yet").
    d_now: the true distance to the maker now; d_before: at his previous sound; since: seconds since that sound (NO_SOUND or more than
    `window`: no trend); fresh: a standard bell-curve number a sound (the error's draw)"""
    d_now, d_before, since = (np.asarray(x, np.float64) for x in (d_now, d_before, since))
    trend = (since > 0) & (since <= window + 1e-6)              # (a clock summed frame by frame: 40 x 0.025 is 1 + 7e-16)
    closing = -(d_now - d_before) / np.where(trend, since, 1.0) + error * np.asarray(fresh, np.float64)
    return np.where(trend, closing, 0.0), ~trend


def column(closing):
    """the closing speed as the hearing group's column holds it (/ 400, clipped at +-1.5)"""
    return np.clip(np.asarray(closing, np.float64) / SCALE, -CLIP, CLIP)


class TrendMemory:
    """per listener and per other player of his group (his slot): the true distance at that player's last sound and the seconds since"""

    def __init__(self, n, group_size):
        self.d = np.zeros((n, group_size), np.float64)
        self.since = np.full((n, group_size), NO_SOUND, np.float64)

    def tick(self, dt):
        """the clocks run on by a frame"""
        self.since = np.minimum(self.since + dt, NO_SOUND)

    def heard(self, who, slot, d_true, fresh):
        """listeners `who` heard, this frame, the players in their `slot`s at true distances d_true; fresh: one bell-curve number
        each -> (closing speed, no trend yet) for them; their memory of those players is this sound now"""
        who, slot = np.asarray(who, np.int64), np.asarray(slot, np.int64)
        closing, none_ = coming_or_going(d_true, self.d[who, slot], self.since[who, slot], fresh)
        self.d[who, slot] = d_true
        self.since[who, slot] = 0.0
        return closing, none_

    def forget(self, seat, slot_of_seat, mates):
        """a new life of `seat`: he remembers no sound, and the others of his group remember none of his"""
        self.since[seat] = NO_SOUND
        self.since[np.asarray(mates, np.int64), slot_of_seat] = NO_SOUND
