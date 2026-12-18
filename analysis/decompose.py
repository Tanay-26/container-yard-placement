"""Where do the reshuffles come from? (analysis only, train-derived sets)

Every reshuffle is a (blocker above, target) pair. Categories:
  init_on_init      both from the starting yard: no placement could change it
  direct            we placed the blocker on a stack that already held the target
  relocated         the blocker had been relocated by an earlier dig-out
  other             anything else (e.g. the target was itself relocated)
Also: for direct ones, the blocker's eventual fate in the replay; for
relocated ones, whether the pair already existed before the relocation.

Usage: python -m analysis.decompose --set warm_g
"""

import argparse
import json
import os
from collections import Counter

from analysis.evalkit import OUT, TRAIN, _layout
from src.event_reader import read_events
from src.simulator import Simulator
from src.yard_state import YardState
from src.placement_interface import PlacementStrategy
from solution.my_strategy import MyStrategy
from solution.belief import parse_ts


class Spy(PlacementStrategy):
    def __init__(self, inner, yard, fate):
        self.inner, self.yard, self.fate = inner, yard, fate
        self.origin = {}
        self.below_at_place = {}
        self.pred = {}
        self.relocated = set()
        self.reloc_kind = Counter()
        self.cat = Counter()
        self.direct_fate = Counter()
        self.by_blocker_origin = Counter()
        self.now = None

    def initialize(self, a, b):
        self.inner.initialize(a, b)
        stacks = {}
        for c in sorted(b["containers"], key=lambda c: c["position"]["tier"]):
            k = (c["position"]["block"], c["position"]["bay"], c["position"]["row"])
            stacks.setdefault(k, []).append(c["container_id"])
        self.init_below = {}
        for st in stacks.values():
            for i, cid in enumerate(st):
                self.init_below[cid] = set(st[:i])
        for c in b["containers"]:
            self.origin[c["container_id"]] = "init"

    def place_container(self, y, e):
        pos = self.inner.place_container(y, e)
        st = self.inner.stacks[(pos.block, pos.bay, pos.row)]
        self.below_at_place[e.container_id] = set(st[:-1])
        self.origin[e.container_id] = "ghost" if self.inner.belief.boxes[e.container_id].ghost else "placed"
        return pos

    def on_event(self, e):
        self.now = parse_ts(e.timestamp)
        if e.type in ("LOAD", "TRUCK_DLVR"):
            cid = e.container_id
            if self.yard.get_container_position(cid) is not None:
                above = self.yard.get_containers_above(cid)
                for c in above:
                    if self.origin.get(c) == "init" and self.origin.get(cid) == "init" and c not in self.relocated:
                        k = "init_on_init"
                    elif c in self.relocated:
                        k = "relocated"
                        orig = self.below_at_place.get(c)
                        if orig is None and self.origin.get(c) == "init":
                            orig = self.init_below.get(c, set())
                        self.reloc_kind["old pair (was already above it)" if cid in (orig or ())
                                        else "new pair (landed on a new stack)"] += 1
                    elif cid in self.below_at_place.get(c, ()):
                        k = "direct"
                        self.direct_fate[self.fate.get(c, "stay")] += 1
                    else:
                        k = "other"
                    self.cat[k] += 1
                    self.by_blocker_origin[(self.origin.get(c), k)] += 1
                for c in above:
                    self.relocated.add(c)
        self.inner.on_event(e)

    def on_container_retrieved(self, cid, pos, r):
        self.inner.on_container_retrieved(cid, pos, r)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="warm_g")
    ap.add_argument("--set-cfg", nargs="*", default=[])
    a = ap.parse_args()
    ddir = TRAIN if a.set == "full" else os.path.join(OUT, a.set)
    params = None if a.set == "full" else os.path.join(OUT, "params_d10.json")
    init = json.load(open(os.path.join(ddir, "initial_state.json")))
    events = read_events(os.path.join(ddir, "events.jsonl"))
    fate = {}
    for e in events:
        if e.type in ("LOAD", "TRUCK_DLVR"):
            fate.setdefault(e.container_id, e.type)
    cfg = {}
    for kv in a.set_cfg:
        k, v = kv.split("=", 1)
        cfg[k] = json.loads(v)
    yard = YardState(_layout())
    yard.load_initial_state(init)
    spy = Spy(MyStrategy(config=cfg, params_path=params), yard, fate)
    spy.initialize(_layout(), init)
    st = Simulator(yard, spy).run(events)
    tot = sum(spy.cat.values())
    print(f"{a.set}: reshuffles {st.total_reshuffles}  per retrieval {st.reshuffles_per_retrieval:.4f}")
    for k, v in spy.cat.most_common():
        print(f"  {k:14s} {v:6d}  {v / tot:.1%}")
    print("  by blocker origin:", dict(spy.by_blocker_origin))
    print("  direct blockers' fate (in this replay):", dict(spy.direct_fate))
    print("  relocated blockers:", dict(spy.reloc_kind))


if __name__ == "__main__":
    main()
