"""Shared loader for train-only forensics."""
import json, os
from solution.belief import Schedule, parse_ts
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def load(split="train"):
    sched = Schedule.load(os.path.join(ROOT, "data", "vessel_schedule.json"))
    ev = [json.loads(l) for l in open(os.path.join(ROOT, "data", split, "events.jsonl"))]
    init = json.load(open(os.path.join(ROOT, "data", split, "initial_state.json")))["containers"]
    t0 = parse_ts(ev[0]["timestamp"]); tend = parse_ts(ev[-1]["timestamp"])
    C = {}
    seen = {}
    for c in init:
        C[c["container_id"]] = dict(c, arr=None, src="INIT", out=None, ghost=False)
    for e in ev:
        t = parse_ts(e["timestamp"]); cid = e["container_id"]
        if e["type"] in ("DISCHARGE", "TRUCK_RECV"):
            C[cid] = dict(e, arr=t, src=e["type"], out=None, ghost=cid in seen,
                          ghost_t=seen.get(cid))
        else:
            c = C.get(cid)
            if c is None or c["out"] is not None:
                seen[cid] = t
                continue
            if e["type"] == "LOAD":
                c["out"] = ("L", sched.visit_at(e["vessel_id"], t), t, e["event_id"])
            else:
                c["out"] = ("T", None, t, e["event_id"])
    return sched, ev, C, t0, tend
