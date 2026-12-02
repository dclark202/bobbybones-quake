"""2.3c: the nearby rows at share 0 change nothing; the value parts at zero change nothing. Four proofs on the CPU:
  1. torch, the trainer's list: the intention's distribution over [the 17, 8 rows at -inf] against the 17 alone: log-probabilities, entropy,
     probabilities equal to the bit; the held draw's pick (argmax of log-softmax + Gumbel numbers) equal; 20,000 draws under one seed (reported:
     they differ, so the rollout at NEAR_ROWS 0 draws from the 17's own distribution).
  2. GAE is linear: the advantages of the summed pay from the summed value equal the sum of each part's (random rewards, values, dones; the
     trainer's own head2.gae), and with the items' and win parts' values at zero the summed value is v's: the advantages are the old ones.
  3. The checks' player (sim/test_suite.py Policy) on 2.2e's end with a scorer added (random weights, so the rows score) at NEAR_ROWS 0, given
     the rows every frame, against the same file with no rows given: every action of every seat equal over the frames (2.3c's command's settings,
     the simulator with NEAR23=1); and at NEAR_ROWS 1 the rows are drawn (a count), as a check that the proof can fail.
    CUDA_VISIBLE_DEVICES=-1 OPENBLAS_NUM_THREADS=1 python docs/runs/2.3/2.3c/near_ident.py [frames] [map]"""
import os
import re
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "sim"))


def cmd_env(path):
    out = {}
    for ln in open(path, encoding="utf-8", errors="replace"):
        m = re.match(r"\s*set\s+([A-Za-z_][A-Za-z0-9_]*)=(.*)$", ln.rstrip("\r\n"), re.I)
        if m and m.group(1) not in ("ROOT", "GPU_MEM_FRACTION", "TRAINER_MASK", "LEARN"):
            out[m.group(1)] = m.group(2).replace("%ROOT%", ROOT)
    return out


def proof1():
    import torch
    torch.manual_seed(0)
    l17 = torch.randn(5000, 17) * 3.0
    l25 = torch.cat([l17, torch.full((5000, 8), float("-inf"))], -1)
    d17, d25 = torch.distributions.Categorical(logits=l17), torch.distributions.Categorical(logits=l25)
    a = torch.randint(0, 17, (5000,))
    ok = bool(torch.equal(d17.log_prob(a), d25.log_prob(a))) and bool(torch.equal(d17.entropy(), d25.entropy())) \
        and bool(torch.equal(d17.probs, d25.probs[:, :17])) and bool((d25.probs[:, 17:] == 0).all())
    torch.manual_seed(7)
    s17 = torch.stack([d17.sample() for _ in range(4)])
    torch.manual_seed(7)
    s25 = torch.stack([d25.sample() for _ in range(4)])
    same_draw = bool(torch.equal(s17, s25))
    g = -torch.log(-torch.log(torch.rand(5000, 17).clamp(1e-12, 1.0 - 1e-7)))
    gn = -torch.log(-torch.log(torch.rand(5000, 8).clamp(1e-12, 1.0 - 1e-7)))
    p17 = (torch.log_softmax(l17, -1) + g).argmax(-1)
    p25 = (torch.log_softmax(l25, -1) + torch.cat([g, gn], -1)).argmax(-1)
    same_held = bool(torch.equal(p17, p25))
    print("1. the list with the rows masked: log p, entropy, probabilities equal {}; the held draw's pick equal {}; 20,000 draws equal {} (they are "
          "not: so at NEAR_ROWS 0 the trainer's rollout draws from the 17's distribution alone, the rows left out, as before to the bit; the learner "
          "reads the rows at -inf: its log-probabilities are the 17's)".format(ok, same_held, same_draw))
    return ok and same_held


def proof2():
    import torch
    import head2 as head2_
    torch.manual_seed(1)
    T, N = 384, 64
    r = [torch.randn(T, N) * 0.01 for _ in range(3)]
    v = [torch.randn(T + 1, N) * 0.1 for _ in range(3)]
    dn = (torch.rand(T, N) < 0.01).float()
    a_sum, _ = head2_.gae(r[0] + r[1] + r[2], v[0] + v[1] + v[2], dn, 0.999, 0.98)
    a_parts = sum(head2_.gae(r[k], v[k], dn, 0.999, 0.98)[0] for k in range(3))
    err = float((a_sum - a_parts).abs().max())
    z = torch.zeros(T + 1, N)
    a_old, _ = head2_.gae(r[0] + r[1] + r[2], v[0], dn, 0.999, 0.98)
    a_new, _ = head2_.gae(r[0] + r[1] + r[2], v[0] + z + z, dn, 0.999, 0.98)
    same = bool(torch.equal(a_old, a_new))
    print("2. GAE linear: the summed pay's advantages less the parts' sum, largest {:.3g}; the parts at zero: the advantages equal to the bit {}".format(err, same))
    return err < 1e-5 and same


def proof3(frames, mp):
    """the checks' player through tools/duel_eval.py (every input it gives a player): 2.2e's end against itself, and the same file with a scorer
    added at NEAR_ROWS 0 against itself, the simulator with NEAR23=1 PICK23=1 WAY23=1 in both: every number of duel_eval's json equal; the
    scorer at NEAR_ROWS 1: different (the rows are drawn)"""
    import json
    import subprocess
    import torch
    import near23
    S = json.load(open(os.path.join(HERE, "measure", "out", "settings.json")))
    sets = dict(S["sets"], NEAR23="1", PICK23="1", WAY23="1", SMALL_W="1")
    src = os.path.join(ROOT, "data", "sim_runs", "duel_gru_2_2e", "keep", "policy_end_22e.pt")
    ck = torch.load(src, map_location="cpu", weights_only=False)
    L = near23.layout(24, int(ck["head2"]["size"]))
    mod = near23.make_module(L)
    torch.nn.init.normal_(mod.v.weight, 0.0, 0.5)                # (the rows must score for the share-1 run)
    for k_, v_ in mod.state_dict().items():
        ck["model"]["near." + k_] = v_.clone()
    ck["near23"] = L
    tmp = tempfile.mkdtemp(prefix="nrid_", dir=os.path.join(ROOT, "data", "sim_runs"))
    files = {"base": src}
    for share in (0.0, 1.0):
        ck["live"] = dict(ck.get("live") or {}, NEAR_ROWS=share)
        files[share] = os.path.join(tmp, "near_{}.pt".format(share))
        torch.save(ck, files[share])
    res = {}
    for k_, f_ in files.items():
        js = os.path.join(tmp, "games_{}.json".format(k_))
        cmd = [sys.executable, os.path.join(ROOT, "tools", "duel_eval.py"), "--run", "duel_gru_2_3c", "--policy", f_, "--opp", "policy:" + f_,
               "--opp-inputs", os.path.join(ROOT, "docs", "INPUTS.csv"), "--map", mp, "--games", "4", "--minutes", str(frames / 2400.0), "--procs", "2",
               "--swap", "--json", js, "--react-ms", "100", "--acquire-ms", "175", "--opp-react-ms", "100", "--opp-acquire-ms", "175", "--round", "600",
               "--opp-round", "600", "--seed", "777", "--hold", "8.0", "--opp-hold", "8.0", "--contact", "1.0", "--opp-contact", "1.0", "--wown", "1", "--opp-wown", "1"]
        for kk_, vv_ in sets.items():
            cmd += ["--set", "{}={}".format(kk_, vv_)]
        r_ = subprocess.run(cmd, cwd=ROOT, env=dict(os.environ, OPENBLAS_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="-1"), capture_output=True, text=True,
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        assert r_.returncode == 0, (r_.stdout + r_.stderr)[-2000:]
        d_ = json.load(open(js))
        res[k_] = {kk_: vv_ for kk_, vv_ in d_["maps"][mp].items()}

    def strip(d):
        return json.dumps({k_: v_ for k_, v_ in d.items() if k_ not in ("clock",)}, sort_keys=True)
    same0 = strip(res["base"]) == strip(res[0.0])
    diff1 = strip(res["base"]) != strip(res[1.0])
    rows1 = (res[1.0].get("st_raw") or {}).get("nr")
    print("3. the checks' player (duel_eval, {} frames, 4 games, {}): 2.2e's end vs the scorer at NEAR_ROWS 0: every number equal {}; at NEAR_ROWS 1: "
          "different {} (the rows' counters at 1: {})".format(frames, mp, same0, diff1, rows1), flush=True)
    return same0 and diff1


def main():
    frames = int(sys.argv[1]) if len(sys.argv) > 1 else 600
    mp = sys.argv[2] if len(sys.argv) > 2 else "bloodrun"
    ok1, ok2 = proof1(), proof2()
    ok3 = proof3(frames, mp)
    print("ALL PROVED" if (ok1 and ok2 and ok3) else "FAILED")
    sys.exit(0 if (ok1 and ok2 and ok3) else 1)


if __name__ == "__main__":
    main()
