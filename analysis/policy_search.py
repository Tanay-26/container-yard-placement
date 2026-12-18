"""Cross-entropy policy search over the cost weights (train-derived checks only).

Objective: mean reshuffles per retrieval over the evaluation sets, with common
random numbers (same seeds for every candidate).

Usage: python -m analysis.policy_search --iters 6 --pop 18 [--seeds 0]
"""
import argparse
import json
import os
import random
from multiprocessing import Pool

from analysis.evalkit import OUT, run_one
from solution.my_strategy import DEFAULT_CONFIG

SPACE = {  # name: (low, high)
    "alpha_old": (0.0, 1.5),
    "alpha_fresh": (0.0, 1.5),
    "w_gap": (0.0, 0.8),
    "w_height": (-0.02, 0.1),
    "w_same": (-0.3, 0.3),
    "tail": (0.0, 1.0),
    "short_h": (24.0, 240.0),
    "w_reloc": (0.0, 1.5),
    "w_sink": (0.0, 1.2),
}
SETS = ["oos", "warm_g", "warm_r", "warm_g7", "warm_g13"]


def score_many(cfgs, seeds, sets=SETS, procs=10):
    jobs = [(st, c, sd) for c in cfgs for st in sets for sd in seeds]
    with Pool(procs) as p:
        res = p.map(run_one, jobs)
    out = []
    k = 0
    for c in cfgs:
        rs = res[k:k + len(sets) * len(seeds)]
        k += len(sets) * len(seeds)
        per = {}
        for r in rs:
            per.setdefault(r["set"], []).append(r["rpr"])
        per = {s: sum(v) / len(v) for s, v in per.items()}
        out.append((sum(per.values()) / len(per), per, rs))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=6)
    ap.add_argument("--pop", type=int, default=18)
    ap.add_argument("--elite", type=int, default=5)
    ap.add_argument("--seeds", type=int, nargs="*", default=[0])
    ap.add_argument("--log", default=os.path.join(OUT, "ce.jsonl"))
    ap.add_argument("--fixed", default="{}", help="JSON config held fixed (structure)")
    ap.add_argument("--start", default=None, help="JSON start point for the weights")
    ap.add_argument("--sd-scale", type=float, default=1.0)
    ap.add_argument("--dims", nargs="*", default=None, help="tune only these weights")
    a = ap.parse_args()
    rng = random.Random(12345)
    fixed = json.loads(a.fixed)
    space = {k: v for k, v in SPACE.items() if a.dims is None or k in a.dims}
    mu = {k: float(DEFAULT_CONFIG[k]) for k in space}
    if a.start:
        mu.update(json.loads(a.start))
    sd = {k: (hi - lo) / 4 * a.sd_scale for k, (lo, hi) in space.items()}
    best = None
    for it in range(a.iters):
        cfgs = [dict(mu)] if it == 0 else [dict(best[1])]
        while len(cfgs) < a.pop:
            c = {}
            for k, (lo, hi) in space.items():
                c[k] = min(hi, max(lo, rng.gauss(mu[k], sd[k])))
            cfgs.append(c)
        scored = score_many([dict(fixed, **c) for c in cfgs], a.seeds)
        ranked = sorted(zip(scored, cfgs), key=lambda z: z[0][0])
        with open(a.log, "a") as f:
            for (obj, per, _), c in ranked:
                f.write(json.dumps(dict(iter=it, obj=obj, per=per, cfg=c, fixed=fixed)) + "\n")
        if best is None or ranked[0][0][0] < best[0]:
            best = (ranked[0][0][0], ranked[0][1])
        el = [c for _, c in ranked[:a.elite]]
        for k in space:
            m = sum(c[k] for c in el) / len(el)
            v = (sum((c[k] - m) ** 2 for c in el) / len(el)) ** 0.5
            mu[k] = 0.3 * mu[k] + 0.7 * m
            sd[k] = max(0.3 * sd[k] + 0.7 * v, (space[k][1] - space[k][0]) * 0.02)
        print(f"iter {it}: best this iter {ranked[0][0][0]:.4f} {ranked[0][0][1]}  "
              f"(start cfg {scored[0][0]:.4f}) overall best {best[0]:.4f}", flush=True)
        print("   mu", {k: round(v, 3) for k, v in mu.items()}, flush=True)
    print("BEST", json.dumps(best[1]), best[0])


if __name__ == "__main__":
    main()
