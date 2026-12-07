"""P1's record comparison (W-045): the update records two runs appended to their metrics.jsonl, field by field.

    python compare_record.py <metrics.jsonl A> <metrics.jsonl B> [--last 2] [--out <summary.json>]

Each record is flattened to dotted paths. Printed: the paths in A only, in B only, and the paths in both whose values differ. Fields
that measure the machine (time, seconds, rates of frames a second, memory, process ids, minutes on the clock, paths) are listed
apart: they are not the trainer's numbers."""
import argparse
import json
import re

CLOCK = re.compile(r"(^|\.)(time|times|secs|sec|s|sps|minutes|mins|gb|mem|pid|wall|elapsed|.*_secs|.*_s|.*_sec|.*_ms|t_.*|host_gb|label_s|guess_s|rollout_parts.*)(\.|$)")


def flat(x, p="", out=None):
    out = {} if out is None else out
    if isinstance(x, dict):
        for k, v in x.items():
            flat(v, "{}.{}".format(p, k) if p else str(k), out)
    elif isinstance(x, list):
        for i, v in enumerate(x):
            flat(v, "{}[{}]".format(p, i), out)
    else:
        out[p] = x
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--last", type=int, default=2)
    ap.add_argument("--out", default=None)
    o = ap.parse_args()
    A = [json.loads(ln) for ln in open(o.a, encoding="utf-8") if ln.strip()][-o.last:]
    B = [json.loads(ln) for ln in open(o.b, encoding="utf-8") if ln.strip()][-o.last:]
    rep = []
    for ra, rb in zip(A, B):
        fa, fb = flat(ra), flat(rb)
        only_a = sorted(set(fa) - set(fb))
        only_b = sorted(set(fb) - set(fa))
        both = sorted(set(fa) & set(fb))
        diff = [k for k in both if fa[k] != fb[k] and not (isinstance(fa[k], float) and isinstance(fb[k], float) and fa[k] != fa[k] and fb[k] != fb[k])]
        clock = [k for k in diff if CLOCK.search(k)]
        real = [k for k in diff if k not in clock]
        rep.append(dict(update=ra.get("update"), fields_a=len(fa), fields_b=len(fb), both=len(both), equal=len(both) - len(diff),
                        only_a=only_a, only_b=only_b, differ={k: [fa[k], fb[k]] for k in real}, clock={k: [fa[k], fb[k]] for k in clock}))
        print("update {}: {} fields in A, {} in B, {} in both, {} equal; {} differ (+{} clock fields); {} in A only, {} in B only".format(
            ra.get("update"), len(fa), len(fb), len(both), len(both) - len(diff), len(real), len(clock), len(only_a), len(only_b)))
        for k in real:
            print("   DIFFERS {}: {!r} vs {!r}".format(k, fa[k], fb[k]))
    if o.out:
        json.dump(rep, open(o.out, "w"), indent=1, default=str)


if __name__ == "__main__":
    main()
