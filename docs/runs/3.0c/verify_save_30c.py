"""3.0c: the save the checks' verify reads (start.ps1). The checks take 16 names from EACH SAVE they play (tools/run/checks_arena.py
WATCHER_OWN: the save's env_vars, e.g. AUTO_HOP), and the start network (2.2e's end, converted) still carries 2.2e's env_vars (AUTO_HOP 1, where
3.0c trains 0); the checks never play it (they play the run's own saves, from update 20, and its end). Every save of the run carries the
env_vars the trainer writes (sim/train_duel_rnn.py save(): every PLAY_VARS name set in its environment, live values included, and AUTO_HOP from the
module). This writes a file holding only those env_vars, made the trainer's way from the command and the live values the checks are built from,
for `checks_arena.py verify`; the two-update trial runs verify on the trainer's own save as well (BUILD.md).
    python docs/runs/3.0/3.0c/verify_save_30c.py <train.cmd> <live.json> <out.pt>"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "tools", "run"))


def main():
    import torch
    import checks_arena as CA
    cmd, live, out = sys.argv[1:4]
    tr = CA.training(cmd, live)
    pv, dflt = CA.module_facts(["AUTO_HOP"])
    ev = {k: tr[k] for k in sorted(pv) if tr.get(k)}
    ev["AUTO_HOP"] = "1" if CA.as_num(tr.get("AUTO_HOP", dflt.get("AUTO_HOP"))) else "0"
    torch.save(dict(env_vars=ev, note="3.0c verify stand-in: the env_vars a save of the run carries (verify_save_30c.py)"), out)
    print("wrote {}: env_vars of {} names as the trainer writes them (AUTO_HOP {}, WKEY_FREE {}, HAND7_AVG {}, BEL24_BRAIN {}, INTENT_HOLD {})".format(
        out, len(ev), ev.get("AUTO_HOP"), ev.get("WKEY_FREE"), ev.get("HAND7_AVG"), ev.get("BEL24_BRAIN"), ev.get("INTENT_HOLD")))


if __name__ == "__main__":
    main()
