"""Ceiling: a placement rule that KNOWS every container's true departure time.

Analysis only: it reads the replay's future on purpose, to measure how much
of the remaining gap is missing information versus decision quality.

  oracle_greedy   put x on the stack with the fewest boxes leaving before x,
                  ties broken by the latest-leaving top box (best fit)

Usage: python -m analysis.oracle --set warm_g
"""

import argparse
import json
import os

from analysis.evalkit import OUT, TRAIN, _layout
from src.event_reader import read_events
from src.models import Position
from src.simulator import Simulator
from src.yard_state import YardState
from src.placement_interface import PlacementStrategy
from solution.belief import parse_ts

NEVER = 1e18


class Oracle(PlacementStrategy):
    def __init__(self, leave):
        self.leave = leave

    def initialize(self, a, b):
        pass

    def place_container(self, y, e):
        tx = self.leave.get(e.container_id, NEVER)
        best = None
        for bn, bi in y.blocks.items():
            for bay in range(1, bi.bays + 1):
                for row in range(1, bi.rows + 1):
                    h = y.get_stack_height(bn, bay, row)
                    if h >= bi.tiers:
                        continue
                    bad = 0
                    tmin = NEVER
                    for t in range(1, h + 1):
                        c = y.get_container_at(bn, bay, row, t)
                        tc = self.leave.get(c, NEVER)
                        if tc < tx:
                            bad += 1
                        tmin = min(tmin, tc)
                    # fewest blockers; then tightest fit above x's own exit
                    fit = (tmin - tx) if tmin >= tx else NEVER
                    key = (bad, fit, h)
                    if best is None or key < best[0]:
                        best = (key, Position(bn, bay, row, h + 1))
        return best[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="warm_g")
    a = ap.parse_args()
    ddir = TRAIN if a.set in ("oos", "full") else os.path.join(OUT, a.set)
    init = json.load(open(os.path.join(ddir, "initial_state.json")))
    events = read_events(os.path.join(ddir, "events.jsonl"))
    leave = {}
    seen = set()
    for e in events:
        if e.type in ("LOAD", "TRUCK_DLVR"):
            leave.setdefault(e.container_id, parse_ts(e.timestamp))
        else:
            seen.add(e.container_id)
    # a container retrieved before it arrives never leaves afterwards
    arrive = {}
    for e in events:
        if e.type in ("DISCHARGE", "TRUCK_RECV"):
            arrive.setdefault(e.container_id, parse_ts(e.timestamp))
    for cid, t in list(leave.items()):
        if cid in arrive and t < arrive[cid]:
            del leave[cid]
    yard = YardState(_layout())
    yard.load_initial_state(init)
    s = Oracle(leave)
    st = Simulator(yard, s).run(events)
    print(f"{a.set} oracle_greedy: {st.reshuffles_per_retrieval:.4f} ({st.total_reshuffles}) "
          f"violations {st.hard_constraint_violations}")


if __name__ == "__main__":
    main()
