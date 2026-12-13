"""(3.0f, S2; card 2f and 2g, second review G-08) The fight ledger: readouts only, never pay and never an input. Methods of the game
(DuelEnv), part of GameCounterfactualsPart.

A fight (his, against his enemy): it opens on the first frame either of the two deals the other damage while the line between them is
clear (cf_aim's line at the frame's end), and closes on the frame either dies, the round ends, or FIGHT_QUIET frames (3 s) have passed
with no damage either way. At its close, the margin: when one died, the winner's lethal stack left (the damage that would still kill him,
by the game's armor rule: inputs_weapon_choice.would_kill), positive when he won, negative when he lost; when neither died, his lethal
stack less the enemy's. The start gap: the same difference on the frame it opened. For a fight he lost or did not finish, the sums over
its frames, each frame counted once (G-08: 2a's 1.5 s windows divided by 60, so a frame adds its own share): the wrong weapon (2a's best
less what he really dealt, / 60), the shots not taken or wasted (2b's better less the one he played, on its judged frames), the weapon he
lacked (the price's feed of that frame, 2e, / 60 x 60: its own share), the stack he was short by (the margin of a lost fight); and the
damage he really took and dealt. The four are parallel measures and are not claimed to add up to the margin. A fight's row is booked when
every label of its frames is finished (or 250 frames after its close). Kept on cf.ledger: a list of rows (dicts), and the fading average of
the stack he was short by (cf.short [seat], a minute of play, as the price; carried through deaths, 0 at a game's start)."""
from game_base3 import *  # noqa: F401,F403  (the game's shared names)
from inputs_weapon_choice import would_kill  # noqa: E402
from cf_common import SHOT_RING, LABEL_RING, WINDOW  # noqa: E402

FIGHT_QUIET = 120                                            # 3 s with no damage either way closes a fight
BOOK_WAIT = 250                                              # frames after a fight's close its row waits for its labels at most


def lethal(hp, armor):
    """the damage that kills a stack (hp, armor) in one hit by the game's armor rule (would_kill): the least whole number"""
    hp, armor = float(hp), float(armor)
    if hp <= 0:
        return 0.0
    for d in range(1, int(hp + armor) + 2):
        if bool(would_kill(np.array([hp]), np.array([armor]), np.array([float(d)]), float(ARMOR_ABSORB))[0]):
            return float(d)
    return hp + armor


class GameCFLedgerPart:
    """2f/2g (see the module's note)"""

    def _cf_ledger_end(self, rec):
        C, n, t = self.cf, self.n, self.cf.t
        r = t % SHOT_RING
        if not hasattr(C, "ledger"):
            C.ledger, C.fights_closed = [], []
            C.f_open = np.full(n, -1, np.int64)              # the frame his fight opened (-1: none open)
            C.f_quiet = np.zeros(n, np.int64)
            C.f_gap = np.zeros(n)
            C.short = np.zeros(n)
        enemy = self._cf_enemy
        clear = self._cf_los[0]
        dealt, taken = C.real_e[r], C.real_e[r][enemy]
        dmg = (dealt > 0) | (taken > 0)
        hp, ar = np.asarray(self.hp)[:n], np.asarray(self.armor)[:n]
        opens = (C.f_open < 0) & dmg & clear & C.on[r]
        for s in np.nonzero(opens)[0]:
            C.f_open[s], C.f_quiet[s] = t, 0
            C.f_gap[s] = lethal(hp[s], ar[s]) - lethal(hp[enemy[s]], ar[enemy[s]])
        live = C.f_open >= 0
        C.f_quiet = np.where(live & dmg, 0, C.f_quiet + live)
        ends = live & (C.me_died[r] | C.en_died[r] | C.done[r] | (C.f_quiet >= FIGHT_QUIET))
        match = np.arange(n) // (self._others_arr().shape[1] + 1)
        start = ((np.asarray(self.g_tick) == 0) & (np.asarray(self.game) > 0))[match]
        C.short[start] = 0.0
        rho = math.exp(-DT / 60.0)
        C.short = np.where(C.alive0[r], rho * C.short, C.short)
        for s in np.nonzero(ends)[0]:
            e = int(enemy[s])
            if C.en_died[r][s] and not C.me_died[r][s]:
                margin, result = lethal(hp[s], ar[s]), "won"
            elif C.me_died[r][s] and not C.en_died[r][s]:
                margin, result = -lethal(hp[e], ar[e]), "lost"
            else:
                margin, result = lethal(max(hp[s], 0.0), ar[s]) - lethal(max(hp[e], 0.0), ar[e]), "unfinished"
            if result == "lost":
                C.short[s] += (1.0 - rho) * (-margin)
            C.fights_closed.append(dict(seat=int(s), t_open=int(C.f_open[s]), t_close=t, result=result, margin=float(margin),
                                        start_gap=float(C.f_gap[s])))
            C.f_open[s] = -1
        keep = []
        for F in C.fights_closed:
            if F["result"] == "won":
                continue
            frames = np.arange(F["t_open"], F["t_close"] + 1)
            L = frames % LABEL_RING
            if (C.lab_t[L] != frames).any():
                continue
            s = F["seat"]
            due_f = C.cff_due[L, s]
            done = C.cfw_ok[L, s].all() and (C.cff_ok[L, s] | ~due_f).all()
            if not done and t - F["t_close"] < BOOK_WAIT:
                keep.append(F)
                continue
            R = frames % SHOT_RING
            okw = C.cfw_ok[L, s]
            wrong = float(np.where(okw, C.cfw[L, s].max(1) - C.cfw_real[L, s], 0.0).sum()) / WINDOW
            fired = C.real_fire[R, s]
            okf = C.cff_ok[L, s]
            played = np.where(fired, C.cff[L, s, 1], C.cff[L, s, 0])
            shots = float(np.where(okf, C.cff[L, s].max(1) - played, 0.0).sum())
            lacked = float(C.px[L, s].sum()) / WINDOW if hasattr(C, "px") else 0.0
            row = dict(F, wrong_weapon=wrong, shots=shots, lacked=lacked, taken=float(C.real_e[R][:, int(self._cf_enemy[s])].sum()),
                       dealt=float(C.real_e[R, s].sum()), short_by=(-F["margin"] if F["result"] == "lost" else 0.0),
                       labels_done=bool(done))
            C.ledger.append(row)
        C.fights_closed = keep
        C.ledger = C.ledger[-2000:]

    def cf_ledger(self):
        """the fight ledger's rows booked so far (the last 2,000) and the stack he was short by, its fading average a seat"""
        C = self.cf
        return list(getattr(C, "ledger", [])), np.array(getattr(C, "short", np.zeros(self.n)))
