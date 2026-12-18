"""Fit the belief-model parameters on the TRAIN split only.

Writes solution/params.json:
  - rates.rem (used by the submitted strategy): load rate at a visit as a
    function of rem = visits the vessel still has after it (capped at 3),
    plus the Beta concentration kappa of visits around it (method of moments).
  - earlier design's rates: pooled Beta prior + per-vessel prior (stage 0 = the
    container's first pending visit, stage 1+ = rolled over after a miss),
    separately for named (departure_time names that visit) / not named.
    Groups with fewer than 100 observations fall back to the pooled rate.
  - truck hazard: piecewise constant on time in yard (placed containers) and
    on time since start (starting-yard containers of unknown history).

Usage:  python -m analysis.fit_params [--until-day N] [--out PATH]
"""

import argparse
import json
import os
from collections import defaultdict

from solution.belief import (Schedule, parse_ts, HAZARD_EDGES_H)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def beta_mom(rates, weights):
    """Method-of-moments Beta concentration from per-visit rates."""
    n = sum(weights)
    if n <= 0 or len(rates) < 2:
        return None, None
    m = sum(r * w for r, w in zip(rates, weights)) / n
    var = sum(w * (r - m) ** 2 for r, w in zip(rates, weights)) / n
    # subtract binomial sampling noise
    avg_n = n / len(rates)
    var_b = max(var - m * (1 - m) / avg_n, 1e-4)
    kappa = max(m * (1 - m) / var_b - 1, 1.0)
    return m, kappa


def fit(data_dir, until_day=None):
    sched = Schedule.load(os.path.join(ROOT, "data", "vessel_schedule.json"))
    events = [json.loads(l) for l in open(os.path.join(data_dir, "events.jsonl"))]
    init = json.load(open(os.path.join(data_dir, "initial_state.json")))["containers"]
    t0 = parse_ts(events[0]["timestamp"])
    t_end = parse_ts(events[-1]["timestamp"])
    if until_day is not None:
        t_end = min(t_end, t0 + until_day * 24.0)
        events = [e for e in events if parse_ts(e["timestamp"]) <= t_end]

    # container state: vessel, arrival (None = initial), named visit index,
    # pending visit idx, stage
    C = {}
    seen_ret = set()
    for c in init:
        C[c["container_id"]] = dict(v=c["vessel_id"], arr=None,
                                    named=sched.named_index(c["vessel_id"], c["departure_time"]),
                                    out=None)
    for e in events:
        t = parse_ts(e["timestamp"])
        cid = e["container_id"]
        if e["type"] in ("DISCHARGE", "TRUCK_RECV"):
            if cid in seen_ret:
                continue  # ghost: never retrieved, not part of the fit
            C[cid] = dict(v=e["vessel_id"], arr=t,
                          named=sched.named_index(e["vessel_id"], e["departure_time"]),
                          out=None)
        else:
            c = C.get(cid)
            if c is None or c["out"] is not None:
                seen_ret.add(cid)
                continue
            if e["type"] == "LOAD":
                c["out"] = ("L", sched.visit_at(e["vessel_id"], t), t)
            else:
                c["out"] = ("T", None, t)

    # ---- visit load rates -------------------------------------------------
    # For each container and each of its vessel's visits whose load window
    # starts after it is in the yard and ends before t_end: was it loaded there
    # (given still in the yard at load_start)?
    obs = defaultdict(lambda: [0, 0])  # (vessel, visit, stage, named, init) -> [loaded, n]
    for cid, c in C.items():
        vis = sched.visits.get(c["v"], [])
        if not vis:
            continue
        a = c["arr"] if c["arr"] is not None else t0
        stage = 0
        for i, w in enumerate(vis):
            if w["load_end"] <= a:
                continue
            if w["load_end"] > t_end:
                break  # censored
            o = c["out"]
            if o is not None and o[2] < w["load_start"]:
                break  # left before this visit
            named = int(c["named"] == i)
            key = (c["v"], i, min(stage, 1), named, int(c["arr"] is None))
            obs[key][1] += 1
            if o is not None and o[0] == "L" and o[1] == i:
                obs[key][0] += 1
                break
            if o is not None and o[2] <= w["load_end"]:
                break  # trucked during the window
            stage += 1

    def agg(pred):
        per_visit = defaultdict(lambda: [0, 0])
        for (v, i, st, nm, ini), (k, n) in obs.items():
            if pred(st, nm, ini):
                per_visit[(v, i)][0] += k
                per_visit[(v, i)][1] += n
        return per_visit

    out = {"rates": {}}
    for name, pred in [("first", lambda st, nm, ini: st == 0),
                       ("first_named", lambda st, nm, ini: st == 0 and nm == 1),
                       ("first_unnamed", lambda st, nm, ini: st == 0 and nm == 0),
                       ("later", lambda st, nm, ini: st >= 1)]:
        pv = agg(pred)
        rates = [k / n for k, n in pv.values() if n >= 10]
        wts = [n for k, n in pv.values() if n >= 10]
        tot_k = sum(k for k, n in pv.values())
        tot_n = sum(n for k, n in pv.values())
        m, kappa = beta_mom(rates, wts)
        per_vessel = defaultdict(lambda: [0, 0, 0])
        for (v, i), (k, n) in pv.items():
            per_vessel[v][0] += k
            per_vessel[v][1] += n
            per_vessel[v][2] += 1
        out["rates"][name] = {
            "mean": tot_k / tot_n if tot_n else 0.0,
            "kappa": kappa or 4.0,
            "n": tot_n,
            "visits": {f"{v}#{i}": [k, n] for (v, i), (k, n) in sorted(pv.items())},
            "vessel": {v: [k, n, nv] for v, (k, n, nv) in sorted(per_vessel.items())},
        }

    # ---- rate by visits remaining in the schedule (any stage) ----------
    # The load rate at a visit depends on how many visits of that vessel are
    # still to come, not on stage, named visit or origin (analysis/forensics).
    by_rem = defaultdict(lambda: [0, 0])
    per_visit = defaultdict(lambda: [0, 0])
    for (v, i, st, nm, ini), (k, n) in obs.items():
        rem = min(len(sched.visits[v]) - i - 1, 3)
        by_rem[rem][0] += k
        by_rem[rem][1] += n
        per_visit[(v, i)][0] += k
        per_visit[(v, i)][1] += n
    c = {r: (k / n if n else None) for r, (k, n) in by_rem.items()}
    # fill gaps (short fit windows) with the 1/(rem+1) shape scaled to the data
    known = [r for r in c if c[r] is not None]
    for r in range(4):
        if c.get(r) is None:
            ref = max(known, key=lambda q: by_rem[q][1]) if known else 0
            base = c[ref] * (ref + 1) if known else 0.68
            c[r] = min(0.95, base / (r + 1))
    # visit-level spread around c(rem): Beta concentration by moments
    resid, wts = [], []
    for (v, i), (k, n) in per_visit.items():
        if n >= 20:
            rem = min(len(sched.visits[v]) - i - 1, 3)
            m = c[rem]
            resid.append(((k / n - m) ** 2 - m * (1 - m) / n, m * (1 - m)))
            wts.append(n)
    if resid:
        num = sum(w * r for (r, _), w in zip(resid, wts)) / sum(wts)
        den = sum(w * q for (_, q), w in zip(resid, wts)) / sum(wts)
        rho = max(num / den, 1e-3)  # var = rho * m(1-m) -> kappa = 1/rho - 1
        kappa_rem = max(1.0 / rho - 1.0, 1.0)
    else:
        kappa_rem = 5.0
    out["rates"]["rem"] = {"by_rem": {str(r): by_rem[r] for r in sorted(by_rem)},
                           "c": {str(r): c[r] for r in range(4)}, "kappa": kappa_rem}

    # too little data (e.g. no second visit inside a short fit window): fall
    # back to the pooled first-visit rate instead of learning "never loaded"
    for name in ("later", "first_unnamed", "first_named"):
        r = out["rates"][name]
        if r["n"] < 100:
            r["mean_raw"] = r["mean"]
            r["mean"] = out["rates"]["first"]["mean"]
            r["kappa"] = out["rates"]["first"]["kappa"]
            r["fallback"] = True

    # ---- truck hazard ---------------------------------------------------
    edges = HAZARD_EDGES_H
    def hz(pred, clock):
        ev = [0] * (len(edges))
        ex = [0.0] * (len(edges))
        for cid, c in C.items():
            if not pred(c):
                continue
            start = c["arr"] if c["arr"] is not None else t0
            o = c["out"]
            stop = o[2] if o is not None else t_end
            if stop <= start:
                continue
            for j in range(len(edges)):
                lo = edges[j]
                hi = edges[j + 1] if j + 1 < len(edges) else 1e9
                a, b = max(start, start + lo), min(stop, start + hi)
                if b > a:
                    ex[j] += b - a
            if o is not None and o[0] == "T":
                d = o[2] - start
                j = max(k for k in range(len(edges)) if edges[k] <= d)
                ev[j] += 1
        return [ (ev[j] / ex[j]) if ex[j] > 0 else 0.0 for j in range(len(edges))], ev, ex

    truck = {}
    for name, pred in [("placed", lambda c: c["arr"] is not None and sched.visits.get(c["v"])),
                       ("initial", lambda c: c["arr"] is None and sched.visits.get(c["v"])),
                       ("placed_truckonly", lambda c: c["arr"] is not None and not sched.visits.get(c["v"])),
                       ("initial_truckonly", lambda c: c["arr"] is None and not sched.visits.get(c["v"]))]:
        h, ev, ex = hz(pred, None)
        truck[name] = {"hazard_per_h": h, "events": ev, "exposure_h": [round(x, 1) for x in ex]}
    out["truck"] = truck
    out["hazard_edges_h"] = edges
    out["fit_window"] = {"data_dir": os.path.relpath(data_dir, ROOT), "until_day": until_day}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=os.path.join(ROOT, "data", "train"))
    ap.add_argument("--until-day", type=float, default=None)
    ap.add_argument("--out", default=os.path.join(ROOT, "solution", "params.json"))
    a = ap.parse_args()
    p = fit(a.data_dir, a.until_day)
    with open(a.out, "w") as f:
        json.dump(p, f, indent=1)
    for k, r in p["rates"].items():
        if k == "rem":
            print("rate by visits remaining", {q: round(v, 3) for q, v in r["c"].items()},
                  f"kappa={r['kappa']:.2f}")
            continue
        print(f"rate {k:14s} mean={r['mean']:.3f} kappa={r['kappa']:.2f} n={r['n']}")
    for k, t in p["truck"].items():
        print(f"truck {k:18s}", " ".join(f"{x*1000:.2f}" for x in t["hazard_per_h"]), "per 1000h", "events", t["events"])
    print("wrote", a.out)


if __name__ == "__main__":
    main()
