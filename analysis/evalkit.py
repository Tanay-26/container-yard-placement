"""Train-only evaluation harness.

Checks (all built from data/train only):
  oos      params fitted on days 1-10; run days 1-20; score retrievals in days 11-20
  warm_g   Greedy runs days 1-10, the yard is exported (minus ghosts, like the
           real test start), days 10-20 replayed with day-10 params
  warm_r   same with a Random yard
  warm_g7  Greedy warm start at day 7, day-7 params
  warm_g13 Greedy warm start at day 13, day-13 params
  full     all of train with all-train params (partly in-sample)

The objective used for every decision is the mean over the first five sets.
The jitter_seed config adds a 1e-7 random tie-break so the run-to-run noise
can be measured; variants are compared on the same seeds.

Usage:
  python -m analysis.evalkit build                 # day-7/10/13 params + warm starts
  python -m analysis.evalkit run --name base --seeds 0 1 2 3 [--set k=v ...] [--sets oos warm_g warm_r]
Results are appended to analysis/out/evals.jsonl.
"""

import argparse
import json
import os
import random
import sys
import time
from multiprocessing import Pool

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "analysis", "out")
sys.path.insert(0, ROOT)

from src.event_reader import read_events          # noqa: E402
from src.simulator import Simulator                # noqa: E402
from src.yard_state import YardState               # noqa: E402
from src.baseline_greedy import GreedyStrategy     # noqa: E402
from src.baseline_random import RandomStrategy     # noqa: E402
from src.placement_interface import PlacementStrategy  # noqa: E402
from solution.belief import parse_ts               # noqa: E402

LAYOUT = os.path.join(ROOT, "data", "yard_layout.json")
TRAIN = os.path.join(ROOT, "data", "train")
SPLIT_DAY = 10


class Scored(PlacementStrategy):
    """Wraps a strategy; records reshuffles of retrievals after t_score."""

    def __init__(self, inner, t_score):
        self.inner = inner
        self.t_score = t_score
        self.now = None
        self.res = 0
        self.n = 0

    def initialize(self, a, b):
        self.inner.initialize(a, b)

    def place_container(self, y, e):
        return self.inner.place_container(y, e)

    def on_event(self, e):
        self.now = parse_ts(e.timestamp)
        self.inner.on_event(e)
        if e.type in ("LOAD", "TRUCK_DLVR") and self.now >= self.t_score:
            self.n += 1  # every retrieval event counts in the denominator

    def on_container_retrieved(self, cid, pos, r):
        if self.now >= self.t_score:
            self.res += r
        self.inner.on_container_retrieved(cid, pos, r)


def _layout():
    with open(LAYOUT) as f:
        return json.load(f)


WARM = {"warm_g": (10, "g"), "warm_r": (10, "r"), "warm_g7": (7, "g"), "warm_g13": (13, "g")}


def params_for(setname):
    day = WARM[setname][0] if setname in WARM else SPLIT_DAY
    return os.path.join(OUT, f"params_d{day}.json")


def build(only=None):
    os.makedirs(OUT, exist_ok=True)
    from analysis.fit_params import fit
    for day in sorted({d for d, _ in WARM.values()}):
        p = fit(TRAIN, until_day=day)
        with open(os.path.join(OUT, f"params_d{day}.json"), "w") as f:
            json.dump(p, f, indent=1)
    events = read_events(os.path.join(TRAIN, "events.jsonl"))
    with open(os.path.join(TRAIN, "initial_state.json")) as f:
        init = json.load(f)
    t0 = parse_ts(events[0].timestamp)
    for name, (day, kind) in WARM.items():
        if only and name not in only:
            continue
        strat = GreedyStrategy() if kind == "g" else RandomStrategy()
        cut = t0 + day * 24
        first = [e for e in events if parse_ts(e.timestamp) < cut]
        rest = [e for e in events if parse_ts(e.timestamp) >= cut]
        random.seed(7)
        yard = YardState(_layout())
        yard.load_initial_state(init)
        strat.initialize(_layout(), init)
        Simulator(yard, strat).run(first)
        # ghosts (retrieved before arrival) are dropped, as in the real test start
        seen, ghosts, inyard = set(), set(), {c["container_id"] for c in init["containers"]}
        for e in first:
            if e.type in ("LOAD", "TRUCK_DLVR"):
                if e.container_id not in inyard:
                    seen.add(e.container_id)
                inyard.discard(e.container_id)
            else:
                if e.container_id in seen:
                    ghosts.add(e.container_id)
                inyard.add(e.container_id)
        st = yard.export_state()
        st["containers"] = [c for c in st["containers"] if c["container_id"] not in ghosts]
        # re-pack stacks so tiers stay contiguous after dropping ghosts
        stacks = {}
        for c in sorted(st["containers"], key=lambda c: c["position"]["tier"]):
            k = (c["position"]["block"], c["position"]["bay"], c["position"]["row"])
            stacks.setdefault(k, []).append(c)
        for k, lst in stacks.items():
            for i, c in enumerate(lst):
                c["position"]["tier"] = i + 1
        d = os.path.join(OUT, name)
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "initial_state.json"), "w") as f:
            json.dump(st, f)
        with open(os.path.join(d, "events.jsonl"), "w") as f:
            for e in rest:
                f.write(json.dumps(e.__dict__) + "\n")
        print(name, "yard", len(st["containers"]), "ghosts dropped", len(ghosts), "events", len(rest))


def run_one(args):
    setname, cfg, seed = args
    from solution.my_strategy import MyStrategy
    cfg = dict(cfg)
    cfg["jitter_seed"] = seed
    if setname == "oos":
        ddir, params, t_score = TRAIN, os.path.join(OUT, "params_d10.json"), None
    elif setname in ("full", "full11"):
        ddir, params, t_score = TRAIN, None, None
    else:
        ddir, params, t_score = os.path.join(OUT, setname), params_for(setname), None
    with open(os.path.join(ddir, "initial_state.json")) as f:
        init = json.load(f)
    events = read_events(os.path.join(ddir, "events.jsonl"))
    if setname in ("oos", "full11"):
        t_score = parse_ts(events[0].timestamp) + SPLIT_DAY * 24
    else:
        t_score = -1e18
    yard = YardState(_layout())
    yard.load_initial_state(init)
    s = Scored(MyStrategy(config=cfg, params_path=params), t_score)
    s.initialize(_layout(), init)
    t = time.time()
    st = Simulator(yard, s).run(events)
    return dict(set=setname, seed=seed, rpr=s.res / max(s.n, 1), res=s.res, n=s.n,
                viol=st.hard_constraint_violations, err=st.errors,
                fallbacks=s.inner.stats["fallbacks"], sec=round(time.time() - t, 1))


def evaluate(name, cfg, sets, seeds, procs=10, log=True):
    jobs = [(st, cfg, sd) for st in sets for sd in seeds]
    with Pool(min(procs, len(jobs))) as p:
        res = p.map(run_one, jobs)
    if log:
        with open(os.path.join(OUT, "evals.jsonl"), "a") as f:
            for r in res:
                f.write(json.dumps(dict(r, name=name, cfg=cfg)) + "\n")
    return res


def summarize(res):
    by = {}
    for r in res:
        by.setdefault(r["set"], []).append(r["rpr"])
    return {k: (sum(v) / len(v), len(v)) for k, v in by.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("--name", default="run")
    ap.add_argument("--sets", nargs="*", default=["oos", "warm_g", "warm_r"])
    ap.add_argument("--seeds", nargs="*", type=int, default=[0])
    ap.add_argument("--set", nargs="*", default=[])
    a = ap.parse_args()
    if a.cmd == "build":
        build(a.sets if a.sets != ["oos", "warm_g", "warm_r"] else None)
        return
    cfg = {}
    for kv in a.set:
        k, v = kv.split("=", 1)
        cfg[k] = json.loads(v)
    res = evaluate(a.name, cfg, a.sets, a.seeds)
    for r in sorted(res, key=lambda r: (r["set"], r["seed"])):
        print(r)
    for k, (m, n) in summarize(res).items():
        print(f"{a.name} {k}: mean {m:.4f} over {n}")


if __name__ == "__main__":
    main()
