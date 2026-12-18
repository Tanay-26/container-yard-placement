"""Cross-validated policy test of the learned correction.

Each fold's weights are used only on the check sets that fold was NOT fitted
on. Compared with the final strategy on the same seeds.
Usage: python -m analysis.cv_correction
"""
import json
import os
from multiprocessing import Pool

from analysis.evalkit import OUT, run_one

HELD = {"A": ["warm_g", "warm_g13"], "B": ["warm_g7", "warm_r", "oos"]}
VARIANTS = {
    "add_0.5": ("corr", "add", 0.5), "add_1.0": ("corr", "add", 1.0),
    "replace_0.5": ("corrR", "replace", 0.5), "replace_1.0": ("corrR", "replace", 1.0),
}
SEEDS = [1, 2]


def main():
    jobs, tags = [], []
    for vname, (prefix, mode, lam) in VARIANTS.items():
        for fold, sets in HELD.items():
            cfg = {"correction": os.path.join(OUT, f"{prefix}_{fold}.json"),
                   "corr_mode": mode, "corr_lambda": lam}
            for st in sets:
                for sd in SEEDS:
                    jobs.append((st, cfg, sd))
                    tags.append(vname)
    with Pool(10) as p:
        res = p.map(run_one, jobs)
    base = {}
    for r in map(json.loads, open(os.path.join(OUT, "screens.jsonl"))):
        if r["screen"] == "calib" and r["variant"] == "final":
            for x in r["runs"]:
                base[(x["set"], x["seed"])] = x["rpr"]
    out = {}
    for tag, r in zip(tags, res):
        out.setdefault(tag, []).append((r["set"], r["seed"], r["rpr"], r["rpr"] - base[(r["set"], r["seed"])]))
    sets = ["oos", "warm_g", "warm_r", "warm_g7", "warm_g13"]
    print(f"{'variant':14s} {'mean delta':>10s} " + " ".join(f"{s:>9s}" for s in sets) + "   better/total")
    with open(os.path.join(OUT, "cv_correction.jsonl"), "a") as f:
        for tag, rows in out.items():
            per = {s: [d for (st, sd, v, d) in rows if st == s] for s in sets}
            md = sum(d for *_, d in rows) / len(rows)
            better = sum(1 for *_, d in rows if d < 0)
            print(f"{tag:14s} {md:+10.4f} " + " ".join(f"{sum(v)/len(v):+9.4f}" for v in per.values()) + f"   {better}/{len(rows)}")
            f.write(json.dumps(dict(variant=tag, mean_delta=md, rows=rows)) + "\n")


if __name__ == "__main__":
    main()
