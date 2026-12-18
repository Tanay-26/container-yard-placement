"""Unit tests for solution/ (run: python -m unittest tests.test_my_strategy)."""

import json
import os
import random
import tempfile
import unittest

from src.event_reader import read_events
from src.models import Event
from src.simulator import Simulator
from src.yard_state import YardState
from solution.belief import Belief, Box, Schedule, parse_ts, group_key
from solution.my_strategy import MyStrategy

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")


def load_json(*p):
    with open(os.path.join(DATA, *p)) as f:
        return json.load(f)


SCHED = Schedule.load(os.path.join(DATA, "vessel_schedule.json"))
PARAMS = json.load(open(os.path.join(ROOT, "solution", "params.json")))
LAYOUT = load_json("yard_layout.json")


def warm_belief(n_events=4000, tail=0.5):
    b = Belief(PARAMS, SCHED, tail=tail)
    for c in load_json("train", "initial_state.json")["containers"]:
        b.add_initial(c)
    ev = read_events(os.path.join(DATA, "train", "events.jsonl"))[:n_events]
    b.set_time(parse_ts(ev[0].timestamp))
    b.finish_initial()
    for e in ev:
        t = parse_ts(e.timestamp)
        b.set_time(t)
        if e.type in ("LOAD", "TRUCK_DLVR"):
            b.on_retrieval(e, t)
        else:
            b.add_placed(e, t)
    b.clear_caches()
    return b


class TestParsing(unittest.TestCase):
    def test_utc_independent_of_timezone(self):
        old = os.environ.get("TZ")
        try:
            os.environ["TZ"] = "Asia/Kolkata"
            if hasattr(__import__("time"), "tzset"):
                __import__("time").tzset()
            v = parse_ts("2025-01-01T00:00:00")
        finally:
            if old is None:
                os.environ.pop("TZ", None)
            else:
                os.environ["TZ"] = old
        self.assertAlmostEqual(v * 3600, 1735689600.0)

    def test_load_order_groups(self):
        ports = ["PORT_01", "PORT_03"]
        self.assertLess(group_key(ports, "PORT_01", "LIGHT"), group_key(ports, "PORT_03", "HEAVY"))
        self.assertLess(group_key(ports, "PORT_01", "HEAVY"), group_key(ports, "PORT_01", "MEDIUM"))


class TestPairProbabilities(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.b = warm_belief()

    def test_complementary_with_neutral_tail(self):
        """With tail = 0.5, P(b before x) + P(x before b) = 1 for every pair."""
        b = self.b
        boxes = [x for x in b.boxes.values() if not x.ghost]
        rng = random.Random(3)
        for _ in range(600):
            u, v = rng.sample(boxes, 2)
            if rng.random() < 0.5:  # many same-vessel pairs: the hard case
                v = rng.choice([x for x in boxes if x.vessel == u.vessel])
                if v is u:
                    continue
            s = sum(b.pair(u, v)) + sum(b.pair(v, u))
            self.assertAlmostEqual(s, 1.0, places=9)

    def test_probabilities_in_range(self):
        b = self.b
        boxes = list(b.boxes.values())[:300]
        for u in boxes[:30]:
            for v in boxes[30:60]:
                ps, pl = b.pair(u, v)
                self.assertGreaterEqual(ps, 0.0)
                self.assertGreaterEqual(pl, 0.0)
                self.assertLessEqual(ps + pl, 1.0 + 1e-9)

    def test_same_visit_order(self):
        """Same visit: the earlier (port, weight) group is loaded first."""
        b = Belief(PARAMS, SCHED, tail=0.5)
        b.t0 = b.now = parse_ts("2025-01-02T07:00:00")
        ports = SCHED.ports["VSL003"]
        early = Box("e", "VSL003", False, b.now - 1, 0, group_key(ports, ports[0], "HEAVY"), ports[0], "HEAVY")
        late = Box("l", "VSL003", False, b.now - 1, 0, group_key(ports, ports[-1], "LIGHT"), ports[-1], "LIGHT")
        self.assertGreater(sum(b.pair(early, late)), sum(b.pair(late, early)))

    def test_ghosts(self):
        b = self.b
        u, v = [x for x in b.boxes.values() if not x.ghost][:2]
        g = Box("g", v.vessel, False, b.now, v.named, v.group, v.port, v.weight, ghost=True)
        g.pend = v.pend
        self.assertEqual(b.pair(g, u), (0.0, 0.0))        # a ghost below never blocks
        self.assertGreaterEqual(sum(b.pair(u, g)), sum(b.pair(u, v)) - 1e-12)


class TestRemainingVisitsModel(unittest.TestCase):
    def test_rate_falls_with_visits_remaining(self):
        c = {int(k): v for k, v in PARAMS["rates"]["rem"]["c"].items()}
        self.assertGreater(c[0], c[1])
        self.assertGreater(c[1], c[2])
        self.assertGreater(c[2], c[3])

    def test_complementary_with_shared_visit_rates(self):
        b = Belief(PARAMS, SCHED, tail=0.5, rate_model="rem")
        for c in load_json("train", "initial_state.json")["containers"]:
            b.add_initial(c)
        ev = read_events(os.path.join(DATA, "train", "events.jsonl"))[:3000]
        b.set_time(parse_ts(ev[0].timestamp))
        b.finish_initial()
        for e in ev:
            t = parse_ts(e.timestamp)
            b.set_time(t)
            if e.type in ("LOAD", "TRUCK_DLVR"):
                b.on_retrieval(e, t)
            else:
                b.add_placed(e, t)
        b.clear_caches()
        boxes = [x for x in b.boxes.values() if not x.ghost]
        rng = random.Random(5)
        for _ in range(400):
            u = rng.choice(boxes)
            v = rng.choice([x for x in boxes if x.vessel == u.vessel])
            if v is u:
                continue
            self.assertAlmostEqual(sum(b.pair(u, v)) + sum(b.pair(v, u)), 1.0, places=9)


class TestOnlineBookkeeping(unittest.TestCase):
    def test_prerun_visits_not_learned_as_empty(self):
        """Visits that ended before the run began must not count as 'loaded 0'."""
        b = Belief(PARAMS, SCHED)
        before = {k: list(v) for k, v in b.vessel_obs.items()}
        b.set_time(parse_ts("2025-01-21T00:00:01"))
        self.assertEqual(before, {k: list(v) for k, v in b.vessel_obs.items()})

    def test_overdue_initial_box_has_missed_a_ship(self):
        b = Belief(PARAMS, SCHED, overdue_stage=True)
        etd0 = "2025-01-05T16:25:49"  # VSL001 rotation 1
        b.add_initial(dict(container_id="X", vessel_id="VSL001", departure_time=etd0,
                           port_of_discharge="PORT_01", weight_class="HEAVY"))
        b.set_time(parse_ts("2025-01-10T00:00:00"))
        b.finish_initial()
        self.assertEqual(b.boxes["X"].stage, 1)
        self.assertEqual(b.boxes["X"].pend, 1)

    def test_missed_group_moves_to_next_visit(self):
        """When loading reaches a later group, earlier groups have missed."""
        b = Belief(PARAMS, SCHED)
        w = SCHED.visits["VSL001"][0]
        ports = SCHED.ports["VSL001"]
        t = w["load_start"] - 5
        b.set_time(t)
        for cid, port in [("A", ports[0]), ("B", ports[-1])]:
            e = Event(0, "2025-01-04T00:00:00", "DISCHARGE", cid, 20, "HEAVY", "VSL001", port, "")
            b.add_placed(e, t)
        tl = w["load_start"] + 1
        b.set_time(tl)
        b.on_retrieval(Event(1, "", "LOAD", "B", vessel_id="VSL001"), tl)
        self.assertEqual(b.boxes["A"].pend, 1)
        self.assertEqual(b.boxes["A"].stage, 1)


class TestStrategy(unittest.TestCase):
    def _run(self, n, cfg=None):
        init = load_json("train", "initial_state.json")
        ev = read_events(os.path.join(DATA, "train", "events.jsonl"))[:n]
        yard = YardState(LAYOUT)
        yard.load_initial_state(init)
        s = MyStrategy(config=cfg)
        s.initialize(LAYOUT, init)
        st = Simulator(yard, s).run(ev)
        return st, s, yard

    def test_valid_and_no_fallbacks(self):
        st, s, _ = self._run(2500, {"rate_model": "rem", "w_reloc": 0.5})
        self.assertEqual(st.hard_constraint_violations, 0)
        self.assertEqual(st.errors, 0)
        self.assertEqual(s.stats["fallbacks"], 0)

    def test_each_weight_is_used(self):
        """Regression: a name clash once made w_sink overwrite w_same."""
        def places(cfg):
            init = load_json("train", "initial_state.json")
            ev = read_events(os.path.join(DATA, "train", "events.jsonl"))[:600]
            yard = YardState(LAYOUT)
            yard.load_initial_state(init)
            s = MyStrategy(config=cfg)
            s.initialize(LAYOUT, init)
            out = []
            orig = s.place_container

            def wrap(y, e):
                p = orig(y, e)
                out.append((p.block, p.bay, p.row))
                return p
            s.place_container = wrap
            Simulator(yard, s).run(ev)
            return out
        base = places({"w_sink": 0.3, "w_same": 0.0})
        self.assertNotEqual(base, places({"w_sink": 0.3, "w_same": -5.0}))
        self.assertNotEqual(base, places({"w_sink": 3.0, "w_same": 0.0}))

    def test_mirror_matches_yard_after_digouts(self):
        st, s, yard = self._run(2500)
        self.assertGreater(st.total_reshuffles, 0)
        s._sync(yard)
        for (blk, bay, row), stack in s.stacks.items():
            self.assertEqual(len(stack), yard.get_stack_height(blk, bay, row))
            for t, cid in enumerate(stack, 1):
                self.assertEqual(cid, yard.get_container_at(blk, bay, row, t))

    def test_history_uses_only_past_events(self):
        """History events at or after the run start are ignored."""
        init = load_json("train", "initial_state.json")
        cid = init["containers"][0]["container_id"]
        with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False) as f:
            f.write(json.dumps(dict(event_id=1, timestamp="2025-01-01T06:00:00", type="DISCHARGE",
                                    container_id=cid)) + "\n")
            f.write(json.dumps(dict(event_id=2, timestamp="2025-01-05T00:00:00", type="LOAD",
                                    container_id="FUTURE1")) + "\n")
            path = f.name
        try:
            s = MyStrategy(config={"history_events": [path], "history_arrivals": True,
                                   "history_ghosts": True})
            s.initialize(LAYOUT, init)
            s.on_event(Event(1, "2025-01-01T06:17:44", "TRUCK_DLVR", "NOPE"))
            self.assertNotIn("FUTURE1", s.belief.ghost_ids)
            self.assertFalse(s.belief.boxes[cid].initial)
            self.assertEqual(s.stats["history_arrivals"], 1)
        finally:
            os.unlink(path)


if __name__ == "__main__":
    unittest.main()
