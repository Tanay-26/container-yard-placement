"""Screen model variants on all train-derived checks, paired by seed.

Usage: python -m analysis.screen <name> '<json: {"variant": {cfg overrides}}>' --seeds 1 2
"""
import argparse
import json
import os

from analysis.evalkit import OUT
from analysis.policy_search import score_many, SETS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("variants")
    ap.add_argument("--seeds", type=int, nargs="*", default=[1, 2])
    ap.add_argument("--base", default="{}")
    a = ap.parse_args()
    base = json.loads(a.base)
    vs = json.loads(a.variants)
    cfgs = [dict(base, **v) for v in vs.values()]
    res = score_many(cfgs, a.seeds)
    names = list(vs)
    ref = res[0]
    print(f"{'variant':24s} {'mean':>7s} " + " ".join(f"{s:>9s}" for s in SETS) + "   delta vs first")
    for n, (obj, per, rs) in zip(names, res):
        print(f"{n:24s} {obj:7.4f} " + " ".join(f"{per[s]:9.4f}" for s in SETS) + f"   {obj - ref[0]:+.4f}")
    with open(os.path.join(OUT, "screens.jsonl"), "a") as f:
        for n, (obj, per, rs), c in zip(names, res, cfgs):
            f.write(json.dumps(dict(screen=a.name, variant=n, obj=obj, per=per, cfg=c, seeds=a.seeds,
                                    runs=[dict(set=r["set"], seed=r["seed"], rpr=r["rpr"]) for r in rs])) + "\n")


if __name__ == "__main__":
    main()
