"""Calibration and error analysis of the final policy (train-derived sets only).

For every placement, for every box b under the chosen slot, compare the model's
P(b leaves before x within the horizon) with what actually happens in the
replay (analysis only: reads the replay's future on purpose).

Also records, per placement, whether the chosen stack later caused a direct
reshuffle, grouped by segment.

Usage: python -m analysis.calibration --set warm_g
"""

import argparse
import json
import os
from collections import defaultdict

from analysis.evalkit import OUT, TRAIN, _layout, params_for
from src.event_reader import read_events
from src.simulator import Simulator
from src.yard_state import YardState
from src.placement_interface import PlacementStrategy
from solution.my_strategy import MyStrategy
from solution.belief import parse_ts


class Probe(PlacementStrategy):
    def __init__(self, inner, leave, t_end):
        self.inner, self.leave, self.t_end = inner, leave, t_end
        self.rows = []      # (pred, outcome, segments)

    def initialize(self, a, b):
        self.inner.initialize(a, b)

    def on_event(self, e):
        self.inner.on_event(e)

    def on_container_retrieved(self, *a):
        self.inner.on_container_retrieved(*a)

    def place_container(self, y, e):
        pos = self.inner.place_container(y, e)
        bel = self.inner.belief
        t = parse_ts(e.timestamp)
        x = bel.boxes[e.container_id]
        st = self.inner.stacks[(pos.block, pos.bay, pos.row)][:-1]
        # observable window: the model's horizon, cut at the end of the replay
        H_eff = min(bel.H, self.t_end - t)
        if H_eff <= 1.0:
            return pos
        tx = None if x.ghost else self.leave.get(e.container_id)   # None = never
        for cid in st:
            b = bel.boxes.get(cid)
            if b is None or b.ghost:
                continue
            old_tail, old_H = bel.tail, bel.H
            bel.tail, bel.H = 0.0, H_eff
            ps, pl = bel._pair(b, x, b.vessel == x.vessel)
            bel.tail, bel.H = old_tail, old_H
            pred = ps + pl                              # P(b first and within H)
            tb = self.leave.get(cid)
            first = tb is not None and tb <= t + H_eff and (tx is None or tb < tx)
            vis = bel.s.visits.get(b.vessel, [])
            rem = min(len(vis) - b.pend - 1, 3) if b.pend < len(vis) else "none"
            seg = dict(b_origin="initial" if b.initial else "placed",
                       same_vessel=b.vessel == x.vessel,
                       b_rem=rem, b_stage=min(b.stage, 1),
                       x_ghost=x.ghost, height=len(st),
                       window="<48h" if H_eff < 48 else ("<7d" if H_eff < 168 else ">=7d"))
            self.rows.append((pred, int(first), seg))
        return pos


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="warm_g")
    a = ap.parse_args()
    ddir = TRAIN if a.set in ("oos", "full") else os.path.join(OUT, a.set)
    params = None if a.set == "full" else params_for(a.set)
    init = json.load(open(os.path.join(ddir, "initial_state.json")))
    events = read_events(os.path.join(ddir, "events.jsonl"))
    leave = {}
    for e in events:
        if e.type in ("LOAD", "TRUCK_DLVR"):
            leave.setdefault(e.container_id, parse_ts(e.timestamp))
    yard = YardState(_layout())
    yard.load_initial_state(init)
    p = Probe(MyStrategy(params_path=params), leave, parse_ts(events[-1].timestamp))
    p.initialize(_layout(), init)
    st = Simulator(yard, p).run(events)
    rows = p.rows
    print(f"{a.set}: {st.reshuffles_per_retrieval:.4f}  pairs under chosen slots: {len(rows)}")
    # overall deciles
    print("\npredicted decile -> mean predicted / observed (n)")
    bins = defaultdict(lambda: [0.0, 0, 0])
    for pr, ob, _ in rows:
        k = min(int(pr * 10), 9)
        bins[k][0] += pr; bins[k][1] += ob; bins[k][2] += 1
    for k in sorted(bins):
        s, o, n = bins[k]
        print(f"  {k/10:.1f}-{(k+1)/10:.1f}: {s/n:.3f} / {o/n:.3f}  (n={n})")
    for seg in ("b_origin", "same_vessel", "b_rem", "b_stage", "x_ghost", "height", "window"):
        g = defaultdict(lambda: [0.0, 0, 0])
        for pr, ob, sg in rows:
            g[sg[seg]][0] += pr; g[sg[seg]][1] += ob; g[sg[seg]][2] += 1
        print(f"\nby {seg}: predicted / observed (n)  [ratio]")
        for k in sorted(g, key=str):
            s, o, n = g[k]
            print(f"  {str(k):8s} {s/n:.3f} / {o/n:.3f}  (n={n})  [{(o/n)/(s/n) if s else 0:.2f}]")
    tot_p = sum(r[0] for r in rows); tot_o = sum(r[1] for r in rows)
    print(f"\nTOTAL predicted {tot_p:.0f} vs observed {tot_o} direct 'b first' events")


if __name__ == "__main__":
    main()
