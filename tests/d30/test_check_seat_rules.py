"""(B-11; CLAUDE.md rules 8 and 10) A check plays a seat with the target rules it trained with: checks/run.py seat_settings gives each
side's free-contact chance and weapon-own flag from the save's env_vars where it names them, else what training in this repository
plays (the settings file's CONTACT_FREE, the game's WEAPON_OWN). Feeds the decision: may 3.0d's end be the yardstick and an opponent of
the next run in the checks (it trained at CONTACT_FREE 1.0 and WEAPON_OWN on, and its save names neither)?

    python -m tests.d30.test_check_seat_rules

No game is played: the two saves' records are read, the settings file and the game's module are loaded. CPU only, seconds."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
from tests.d30 import common as C  # noqa: E402

MAIN = C.setup()
import settings  # noqa: E402
from checks import run as R  # noqa: E402
from checks.torch_seats import Record  # noqa: E402

END_30D = os.path.join(MAIN, "data", "runs", "duel_gru_3_0d", "keep", "policy_end_30d.pt")
CONTROL = os.path.join(MAIN, "data", "runs", "start_30d_from_30c", "control_30c_end.pt")
KEYS = ("hold", "contact", "wown", "react_ms", "acquire_ms")


def before_fix(t, S):
    """checks/run.py seat_settings as it was before B-11's fix (W-089), kept here only to show what changed"""
    ev = t._ck_record["env_vars"]
    blk, _ = t.player_block()
    v = ev.get("INTENT_HOLD")
    return dict(hold=float(v) if v not in (None, "") else float(S.INTENT_HOLD), contact=float(ev.get("CONTACT_FREE") or 0),
                wown=1.0 if str(ev.get("WEAPON_OWN") or "0") not in ("0", "", "0.0") else 0.0,
                react_ms=float(blk["eyes"]["REACT_MS"]), acquire_ms=float(blk["eyes"]["ACQUIRE_MS"]))


class Made:
    """a made-up save's record: its env_vars and an eyes block"""

    def __init__(self, env_vars):
        self._ck_record = dict(env_vars=dict(env_vars))

    def player_block(self):
        return dict(eyes=dict(REACT_MS=100.0, ACQUIRE_MS=175.0)), {}


class FileWith:
    """a settings file's values with CONTACT_FREE replaced (to show the fallback reads the file it is given, not a copy)"""

    def __init__(self, S, contact):
        self._S, self.CONTACT_FREE = S, contact

    def __getattr__(self, name):
        return getattr(self._S, name)


def main():
    S = settings.read(settings.DEFAULT)
    settings.use(settings.DEFAULT)
    import duel_env_ffa as E                                 # (the game as training loads it: the settings file's values)

    # the fallback's two sources are the game's own values
    gw = R.game_weapon_own()
    C.check(gw == bool(E.WEAPON_OWN) and float(E.CONTACT_FREE) == float(S.CONTACT_FREE),
            "game_weapon_own() {} = the game's WEAPON_OWN {}; the game's CONTACT_FREE {} = the settings file's {}".format(
                gw, E.WEAPON_OWN, E.CONTACT_FREE, S.CONTACT_FREE))

    # (1) 3.0d's end (env_vars name neither): the training's values
    t = Record(END_30D)
    ev = t._ck_record["env_vars"]
    old, new = before_fix(t, S), R.seat_settings(t, S)
    print("      3.0d's end: env_vars {}; before the fix {}; now {}".format(ev, old, new), flush=True)
    C.check("CONTACT_FREE" not in ev and "WEAPON_OWN" not in ev and new["contact"] == float(S.CONTACT_FREE)
            and new["wown"] == (1.0 if E.WEAPON_OWN else 0.0) and new["contact"] == 1.0 and new["wown"] == 1.0,
            "3.0d's end plays contact {} and wown {} (the file's CONTACT_FREE {}, the game's WEAPON_OWN {}); before the fix {} and {}".format(
                new["contact"], new["wown"], S.CONTACT_FREE, E.WEAPON_OWN, old["contact"], old["wown"]))
    C.check(all(new[k] == old[k] for k in ("hold", "react_ms", "acquire_ms")),
            "3.0d's end: hold, react_ms, acquire_ms unchanged ({})".format({k: new[k] for k in ("hold", "react_ms", "acquire_ms")}))

    # (2) the control (3.0c's end; env_vars name both): exactly what it gave before
    t = Record(CONTROL)
    ev = t._ck_record["env_vars"]
    old, new = before_fix(t, S), R.seat_settings(t, S)
    C.check(new == old and set(new) == set(KEYS), "the control: {} (env_vars INTENT_HOLD {!r}, CONTACT_FREE {!r}, WEAPON_OWN {!r}); "
            "before the fix {}".format(new, ev.get("INTENT_HOLD"), ev.get("CONTACT_FREE"), ev.get("WEAPON_OWN"), old))

    # (3) a record that names them keeps its own values, a 0 included; the fallback only where a name is absent
    cases = [({"CONTACT_FREE": "0", "WEAPON_OWN": "0"}, 0.0, 0.0), ({"CONTACT_FREE": "0.0", "WEAPON_OWN": "0.0"}, 0.0, 0.0),
             ({"CONTACT_FREE": "1", "WEAPON_OWN": "1"}, 1.0, 1.0), ({"CONTACT_FREE": "0.25", "WEAPON_OWN": "1"}, 0.25, 1.0),
             ({"CONTACT_FREE": "", "WEAPON_OWN": ""}, 0.0, 0.0),
             ({"CONTACT_FREE": "0"}, 0.0, 1.0 if gw else 0.0), ({"WEAPON_OWN": "0"}, float(S.CONTACT_FREE), 0.0),
             ({"NO_SWITCH": "1"}, float(S.CONTACT_FREE), 1.0 if gw else 0.0)]
    for env_vars, contact, wown in cases:
        got = R.seat_settings(Made(env_vars), S)
        C.check(got["contact"] == contact and got["wown"] == wown, "env_vars {} play contact {} and wown {} (expected {} and {})".format(
            env_vars, got["contact"], got["wown"], contact, wown))

    # the fallback reads the settings file it is given (one file is the game), not a number of its own
    got = R.seat_settings(Made({"NO_SWITCH": "1"}), FileWith(S, 0.37))
    C.check(got["contact"] == 0.37, "a file with CONTACT_FREE 0.37: a save that does not name it plays {}".format(got["contact"]))
    C.finish()


if __name__ == "__main__":
    main()
