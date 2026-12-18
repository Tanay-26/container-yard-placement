"""Learned ranking correction for the stack cost (train-derived sets only).

collect  Run the current policy on a check set. At each placement take the K
         cheapest stacks and record their features (MyStrategy._features) and
         a hindsight label: how many boxes in that stack really leave before
         the arriving box within the visible window (min(horizon, end of
         replay)). Labels read the replay's future on purpose: they are
         training targets only and never reach the policy at run time.
         Per set, only within-decision differences are kept (a ranking
         problem), stored as ridge sufficient statistics.
fit      Ridge regression on any subset of sets -> weights JSON.

Usage:
  python -m analysis.learn_correction collect --sets warm_g warm_r warm_g7 warm_g13 oos
  python -m analysis.learn_correction fit --train warm_g7 warm_r oos --out analysis/out/corr_A.json
"""

import argparse
import json
import os
from multiprocessing import Pool

from analysis.evalkit import OUT, TRAIN, _layout, params_for

FEATURES = None  # filled from MyStrategy.FEATURE_NAMES at collect time
MIN_WINDOW_H = 96.0


def _collect_one(setname):
    from src.event_reader import read_events
    from src.simulator import Simulator
    from src.yard_state import YardState
    from solution.my_strategy import MyStrategy, FEATURE_NAMES
    from solution.belief import parse_ts

    ddir = TRAIN if setname == "oos" else os.path.join(OUT, setname)
    init = json.load(open(os.path.join(ddir, "initial_state.json")))
    events = read_events(os.path.join(ddir, "events.jsonl"))
    t_end = parse_ts(events[-1].timestamp)
    leave, arrive = {}, {}
    for e in events:
        if e.type in ("LOAD", "TRUCK_DLVR"):
            leave.setdefault(e.container_id, parse_ts(e.timestamp))
        else:
            arrive.setdefault(e.container_id, parse_ts(e.timestamp))
    for cid, t in list(leave.items()):        # ghosts never leave after arriving
        if cid in arrive and t < arrive[cid]:
            del leave[cid]
    t_score = parse_ts(events[0].timestamp) + (240.0 if setname == "oos" else 0.0)

    d = len(FEATURE_NAMES)
    XtX = [[0.0] * d for _ in range(d)]
    Xty = [0.0] * d
    stats = {"decisions": 0, "rows": 0, "yty": 0.0, "label_mean": 0.0}

    def hook(event, x, top, feats, t):
        W = min(336.0, t_end - t)
        if W < MIN_WINDOW_H or t < t_score:
            return
        tx = None if x.ghost else leave.get(event.container_id)
        ys = []
        for (c0, c1, h, key), _ in zip(top, feats):
            st = strat.stacks[key]
            y = 0
            for cid in st:
                tb = leave.get(cid)
                if tb is not None and tb <= t + W and (tx is None or tb < tx):
                    y += 1
            ys.append(y)
        n = len(ys)
        if n < 2:
            return
        fm = [sum(f[k] for f in feats) / n for k in range(d)]
        ym = sum(ys) / n
        for f, y in zip(feats, ys):
            z = [f[k] - fm[k] for k in range(d)]
            yy = y - ym
            for i in range(d):
                zi = z[i]
                if zi == 0.0:
                    continue
                Xty[i] += zi * yy
                row = XtX[i]
                for j in range(d):
                    row[j] += zi * z[j]
            stats["yty"] += yy * yy
            stats["rows"] += 1
        stats["decisions"] += 1
        stats["label_mean"] += ym

    yard = YardState(_layout())
    yard.load_initial_state(init)
    strat = MyStrategy(params_path=None if setname == "full" else params_for(setname))
    strat._collect = hook
    strat.initialize(_layout(), init)
    st = Simulator(yard, strat).run(events)
    stats["label_mean"] /= max(stats["decisions"], 1)
    out = dict(set=setname, features=FEATURE_NAMES, XtX=XtX, Xty=Xty, stats=stats,
               rpr=st.reshuffles_per_retrieval)
    with open(os.path.join(OUT, f"lc_{setname}.json"), "w") as f:
        json.dump(out, f)
    return setname, stats, st.reshuffles_per_retrieval


def solve(A, b):
    n = len(b)
    M = [row[:] + [b[i]] for i, row in enumerate(A)]
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(M[r][c]))
        M[c], M[p] = M[p], M[c]
        if abs(M[c][c]) < 1e-12:
            continue
        for r in range(n):
            if r != c:
                f = M[r][c] / M[c][c]
                if f:
                    for k in range(c, n + 1):
                        M[r][k] -= f * M[c][k]
    return [M[i][n] / M[i][i] if abs(M[i][i]) > 1e-12 else 0.0 for i in range(n)]


RISK_ONLY = ["sum_ps", "sum_pl", "max_p", "top_p", "n_init", "n_ghost",
             "xghost_x_p", "xlast_x_p", "xsoon_x_p"]


def fit(sets, ridge, only=None):
    data = [json.load(open(os.path.join(OUT, f"lc_{s}.json"))) for s in sets]
    names = data[0]["features"]
    keep = [i for i, nm in enumerate(names) if only is None or nm in only]
    A = [[sum(x["XtX"][i][j] for x in data) for j in keep] for i in keep]
    b = [sum(x["Xty"][i] for x in data) for i in keep]
    n = sum(x["stats"]["rows"] for x in data)
    d = len(keep)
    scale = [max(A[i][i] / max(n, 1), 1e-12) ** 0.5 for i in range(d)]
    for i in range(d):
        A[i][i] += ridge * n * scale[i] ** 2
    ws = solve(A, b)
    w = [0.0] * len(names)
    for k, i in enumerate(keep):
        w[i] = ws[k]
    return names, w, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["collect", "fit"])
    ap.add_argument("--sets", nargs="*", default=["warm_g", "warm_r", "warm_g7", "warm_g13", "oos"])
    ap.add_argument("--train", nargs="*", default=None)
    ap.add_argument("--ridge", type=float, default=0.01)
    ap.add_argument("--out", default=os.path.join(OUT, "corr.json"))
    a = ap.parse_args()
    if a.cmd == "collect":
        with Pool(len(a.sets)) as p:
            for name, stats, rpr in p.map(_collect_one, a.sets):
                print(name, f"policy {rpr:.4f}", stats)
    else:
        names, w, n = fit(a.train or a.sets, a.ridge)
        with open(a.out, "w") as f:
            json.dump({"features": names, "weights": w, "train_sets": a.train or a.sets,
                       "ridge": a.ridge, "rows": n}, f, indent=1)
        for k, v in zip(names, w):
            print(f"  {k:16s} {v:+.4f}")
        print("rows", n, "->", a.out)


if __name__ == "__main__":
    main()
