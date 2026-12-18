"""Competing-risks belief model: when will each container leave the yard?

Exits per container:
  * ship loading: a discrete chance at each visit of its vessel. With
    rate_model="rem" (the default in my_strategy) each visit has one load
    rate r ~ Beta(c(rem), kappa) shared by every box waiting there, where rem
    is the number of visits that vessel has left in the schedule. The earlier
    design's model (rate_model="vessel") is kept as an option: per-vessel
    prior at the first pending visit, a pooled rate after a miss. Inside a window the order
    is fixed: port alphabetically, then HEAVY -> MEDIUM -> LIGHT.
  * truck pickup: piecewise-constant hazard on time in yard (placed boxes) or
    on time since the run started (starting-yard boxes of unknown history),
    times a live Gamma-Poisson multiplier.
  * otherwise it stays.
Ghosts (their LOAD/TRUCK_DLVR was seen before they arrived) never leave.

Main outputs: pair(b, x) = P(b leaves before x), split at short_h, for the
cost; exit_time(b) for the flexibility term; leave_prob(b) for the sink term.

Only past events are used. Timestamps are read as UTC so results do not
depend on the machine's timezone.
"""

import calendar
import json
import math
import os

HAZARD_EDGES_H = [0, 12, 24, 48, 96, 168, 336]
WEIGHT_RANK = {"HEAVY": 0, "MEDIUM": 1, "LIGHT": 2}

_TS_CACHE = {}


def parse_ts(s):
    """ISO-8601 (naive) -> hours since the Unix epoch, read as UTC."""
    v = _TS_CACHE.get(s)
    if v is None:
        d, _, t = s.partition("T")
        y, mo, da = d.split("-")
        hh, mm, ss = (t or "00:00:00").split(":")
        sec = calendar.timegm((int(y), int(mo), int(da), int(hh), int(mm), 0, 0, 0, 0))
        v = (sec + float(ss)) / 3600.0
        _TS_CACHE[s] = v
    return v


def group_key(ports, port, weight):
    """Rank of a (port, weight) group in a load window: port alphabetical,
    then HEAVY -> MEDIUM -> LIGHT."""
    try:
        pi = ports.index(port)
    except ValueError:
        pi = len(ports)
    return pi * 3 + WEIGHT_RANK.get(weight, 1)


class Schedule:
    def __init__(self, vessels):
        self.visits = {}
        self.ports = {}
        for v in vessels:
            vid = v["vessel_id"]
            self.ports[vid] = sorted(v.get("ports", []))
            self.visits[vid] = [
                dict(load_start=parse_ts(r["load_start"]), load_end=parse_ts(r["load_end"]),
                     etd=parse_ts(r["etd"]))
                for r in v.get("rotations", [])
            ]

    @classmethod
    def load(cls, path):
        with open(path) as f:
            return cls(json.load(f)["vessels"])

    def named_index(self, vessel, departure_time):
        if not departure_time:
            return None
        t = parse_ts(departure_time)
        for i, w in enumerate(self.visits.get(vessel, [])):
            if abs(w["etd"] - t) < 1e-6:
                return i
        return None

    def visit_at(self, vessel, t):
        vis = self.visits.get(vessel, [])
        for i, w in enumerate(vis):
            if w["load_start"] - 1e-6 <= t <= w["load_end"] + 1e-6:
                return i
        # closest window (robustness)
        best, bd = None, 1e18
        for i, w in enumerate(vis):
            d = min(abs(t - w["load_start"]), abs(t - w["load_end"]))
            if d < bd:
                best, bd = i, d
        return best

    def group(self, vessel, port, weight):
        return group_key(self.ports.get(vessel, []), port, weight)


class Box:
    """Belief state of one container in the yard."""
    __slots__ = ("cid", "vessel", "initial", "arr", "named", "pend", "stage",
                 "ghost", "group", "port", "weight")

    def __init__(self, cid, vessel, initial, arr, named, group, port, weight, ghost=False):
        self.cid = cid
        self.vessel = vessel
        self.initial = initial
        self.arr = arr
        self.named = named
        self.pend = 0
        self.stage = 0
        self.ghost = ghost
        self.group = group
        self.port = port
        self.weight = weight


class Belief:
    def __init__(self, params, schedule, horizon_h=336.0, short_h=96.0, tail=0.281,
                 overdue_stage=False, online_later=0.0, rate_model="vessel",
                 truck_prior=30.0, truck_init_scale=1.0, rate_blend=0.0,
                 online_advance=True, online_rates=True, online_truck=True):
        self.p = params
        self.s = schedule
        self.H = horizon_h
        self.SH = short_h
        self.tail = tail
        self.overdue_stage = overdue_stage
        self.rate_model = rate_model
        self.truck_prior = truck_prior            # Gamma-Poisson prior (expected pickups)
        self.truck_init_scale = truck_init_scale  # x hazard of starting-yard boxes
        self.rate_blend = rate_blend              # rem model: weight on the vessel prior
        # online learning switches (ablation): move boxes of finished groups on,
        # sharpen visit rates from loads seen so far, track the truck pace
        self.online_advance = online_advance
        self.online_rates = online_rates
        self.online_truck = online_truck
        rr = params["rates"].get("rem")
        if rate_model == "rem" and rr is None:
            raise ValueError("params.json has no 'rem' rates; re-run analysis.fit_params")
        self.rem_c = {int(k): v for k, v in rr["c"].items()} if rr else {}
        self.rem_kappa = rr["kappa"] if rr else None
        self.online_later = online_later   # prior strength (0 = off)
        self.later_k = 0
        self.later_n = 0
        self.t0 = None
        self.now = None
        self.boxes = {}
        self.ghost_ids = set()
        self.version = 0  # bumped whenever beliefs change -> caches invalid
        r = params["rates"]
        self.kappa = r["first"]["kappa"]
        self.m_first = r["first"]["mean"]
        self.m_named = r["first_named"]["mean"]
        self.m_unnamed = r["first_unnamed"]["mean"]
        self.m_later = r["later"]["mean"]
        # per-vessel stage-0 prior: shrink vessel totals toward the pool
        self.vessel_obs = {v: [k, n] for v, (k, n, _) in r["first"]["vessel"].items()}
        # live per-visit posteriors: (vessel, idx) -> [loaded, missed]
        self.visit_obs = {}
        self.visit_passed = {}      # (vessel, idx) -> highest group already finished
        self.visit_loaded_by_group = {}
        self.finished_visits = set()
        # truck hazard
        t = params["truck"]
        self.edges = params["hazard_edges_h"]
        self.hz = {k: v["hazard_per_h"] for k, v in t.items()}
        # no placed box of a truck-only vessel exists in train: use the
        # placed hazard for them
        if sum(t["placed_truckonly"]["exposure_h"]) == 0:
            self.hz["placed_truckonly"] = self.hz["placed"]
        self.truck_mult = 1.0
        self._tm_obs = 0.0
        self._tm_exp = 0.0
        self._tm_last = None
        self._tm_since = 0
        self._prof_cache = {}
        self._pair_cache = {}
        self._end_queue = sorted(((w["load_end"], v, i)
                                  for v, vis in schedule.visits.items()
                                  for i, w in enumerate(vis)), reverse=True)

    # ----------------------------------------------------------- rates ----
    def vessel_prior(self, vessel):
        k, n = self.vessel_obs.get(vessel, (0, 0))
        tau = self.kappa
        return (k + tau * self.m_first) / (n + tau)

    def visit_rate(self, vessel, idx):
        """Posterior mean and E[r^2] of a visit's load rate."""
        if self.rate_model == "rem":
            rem = min(len(self.s.visits[vessel]) - idx - 1, 3)
            m = self.rem_c[rem]
            if self.rate_blend:
                m = (1 - self.rate_blend) * m + self.rate_blend * self.vessel_prior(vessel)
            kap = self.rem_kappa
        else:
            m = self.vessel_prior(vessel)
            kap = self.kappa
        a, b = kap * m, kap * (1 - m)
        k, miss = self.visit_obs.get((vessel, idx), (0, 0))
        a += k
        b += miss
        mean = a / (a + b)
        e2 = mean * (a + 1) / (a + b + 1)
        return mean, e2

    def box_rate(self, box, idx, stage):
        """Mean rate for this box at visit idx and the visit-level E[r^2]."""
        if self.rate_model == "rem":
            # one rate per visit, shared by every box waiting there
            mean, e2 = self.visit_rate(box.vessel, idx)
            return min(0.98, mean), (e2, mean, 1.0)
        if stage >= 1:
            if self.online_later > 0:
                n0 = self.online_later
                return (n0 * self.m_later + self.later_k) / (n0 + self.later_n), None
            return self.m_later, None
        mean, e2 = self.visit_rate(box.vessel, idx)
        # named vs unnamed first visits differ in the pool; scale the visit
        # posterior by that ratio
        base = self.m_named if box.named == idx else self.m_unnamed
        scale = base / self.m_first if self.m_first > 0 else 1.0
        return min(0.98, mean * scale), (e2, mean, scale)

    # ------------------------------------------------------ bookkeeping ---
    def set_time(self, t):
        if self.t0 is None:
            self.t0 = t
            self._tm_last = t
            # visits over before the run began: nothing was observed there,
            # so they are skipped (not learned as "loaded 0")
            q = self._end_queue
            while q and q[-1][0] < t:
                _, v, i = q.pop()
                self.finished_visits.add((v, i))
        self.now = t
        # window ends: every box still pending at a finished visit has missed
        changed = False
        q = self._end_queue
        while q and q[-1][0] < t:
            _, v, i = q.pop()
            if (v, i) not in self.finished_visits:
                self._finish_visit(v, i)
                changed = True
        if t - self._tm_last >= 6.0:
            self._update_truck_mult(t)
            changed = True
        if changed:
            self.version += 1

    def _finish_visit(self, v, i):
        """A load window closed: every box still waiting for it has missed."""
        self.finished_visits.add((v, i))
        nm = 0
        for b in self.boxes.values():
            if b.vessel == v and b.pend == i and not b.ghost:
                self._advance(b)
                if b.stage == 1:
                    nm += 1
        _, miss = self.visit_obs.get((v, i), (0, 0))
        # stage-0 loads counted at load time; add remaining misses
        nl = self.visit_loaded_by_group.get((v, i), {}).get("_total0", 0)
        miss_total = miss + nm
        obs = self.vessel_obs.setdefault(v, [0, 0])
        obs[0] += nl
        obs[1] += nl + miss_total

    def _advance(self, b):
        vis = self.s.visits[b.vessel]
        if b.stage >= 1:
            self.later_n += 1  # missed a later visit
        b.pend += 1
        b.stage += 1
        while b.pend < len(vis) and vis[b.pend]["load_end"] < (self.now or 0):
            b.pend += 1

    def _first_pending(self, vessel, t):
        vis = self.s.visits.get(vessel, [])
        i = 0
        while i < len(vis) and vis[i]["load_end"] < t:
            i += 1
        return i

    def add_initial(self, c):
        v = c.get("vessel_id", "")
        b = Box(c["container_id"], v, True, None,
                self.s.named_index(v, c.get("departure_time", "")),
                self.s.group(v, c.get("port_of_discharge", ""), c.get("weight_class", "MEDIUM")),
                c.get("port_of_discharge", ""), c.get("weight_class", "MEDIUM"))
        self.boxes[b.cid] = b
        return b

    def finish_initial(self):
        """Anchor starting-yard boxes to their next visit (called at t0)."""
        for b in self.boxes.values():
            if b.initial:
                b.pend = self._first_pending(b.vessel, self.now)
                # its named visit is already over: it has missed a ship
                if (self.overdue_stage and b.named is not None
                        and b.named < b.pend):
                    b.stage = 1

    def add_placed(self, ev, t):
        v = ev.vessel_id
        ghost = ev.container_id in self.ghost_ids
        b = Box(ev.container_id, v, False, t, self.s.named_index(v, ev.departure_time),
                self.s.group(v, ev.port_of_discharge, ev.weight_class),
                ev.port_of_discharge, ev.weight_class, ghost)
        b.pend = self._first_pending(v, t)
        self.boxes[b.cid] = b
        return b

    def make_probe(self, ev, t):
        """A Box for an arriving container, not yet added to the yard."""
        v = ev.vessel_id
        b = Box(ev.container_id, v, False, t, self.s.named_index(v, ev.departure_time),
                self.s.group(v, ev.port_of_discharge, ev.weight_class),
                ev.port_of_discharge, ev.weight_class, ev.container_id in self.ghost_ids)
        b.pend = self._first_pending(v, t)
        return b

    def on_retrieval(self, ev, t):
        cid = ev.container_id
        b = self.boxes.pop(cid, None)
        if b is None:
            # retrieved before it arrived: if it arrives later it never leaves
            self.ghost_ids.add(cid)
            return
        if ev.type == "TRUCK_DLVR":
            self._tm_obs += 1
            return
        if ev.type != "LOAD" or b.ghost:
            return
        v = b.vessel
        i = self.s.visit_at(v, t)
        if i is None:
            return
        key = (v, i)
        lg = self.visit_loaded_by_group.setdefault(key, {})
        if b.stage >= 1 and b.pend == i:
            self.later_k += 1
            self.later_n += 1
        if (b.stage == 0 or self.rate_model == "rem") and b.pend == i:
            lg[b.group] = lg.get(b.group, 0) + 1
            lg["_total0"] = lg.get("_total0", 0) + 1
        # loading has moved on to group b.group: earlier groups are finished
        passed = self.visit_passed.get(key, -1)
        if b.group - 1 > passed:
            k, miss = self.visit_obs.get(key, (0, 0))
            new_miss = 0
            for o in self.boxes.values():
                if (o.vessel == v and o.pend == i and not o.ghost
                        and passed < o.group < b.group):
                    if o.stage == 0 or self.rate_model == "rem":
                        new_miss += 1
                    if self.online_advance:
                        self._advance(o)
            new_loaded = sum(n for g, n in lg.items()
                             if g != "_total0" and passed < g < b.group)
            if self.online_rates:
                self.visit_obs[key] = (k + new_loaded, miss + new_miss)
            self.visit_passed[key] = b.group - 1
            self.version += 1

    def _update_truck_mult(self, t):
        dt = t - self._tm_last
        exp = 0.0
        for b in self.boxes.values():
            if b.ghost:
                continue
            exp += self.hazard_now(b, t) * dt
        self._tm_exp += exp
        self._tm_last = t
        A = self.truck_prior  # prior strength (expected pickups)
        if self.online_truck:
            self.truck_mult = (A + self._tm_obs) / (A + self._tm_exp) if self._tm_exp > 0 else 1.0

    def hazard_table(self, b):
        truck_only = not self.s.visits.get(b.vessel)
        if b.initial:
            if self.truck_init_scale != 1.0:
                key = ("initial_truckonly" if truck_only else "initial", self.truck_init_scale)
                tab = self.hz.get(key)
                if tab is None:
                    tab = [h * self.truck_init_scale for h in self.hz[key[0]]]
                    self.hz[key] = tab
                return tab
            return self.hz["initial_truckonly" if truck_only else "initial"]
        return self.hz["placed_truckonly" if truck_only else "placed"]

    def hazard_now(self, b, t):
        tab = self.hazard_table(b)
        start = self.t0 if b.initial else b.arr
        d = t - start
        j = 0
        for k, e in enumerate(self.edges):
            if d >= e:
                j = k
        return tab[j] * (self.truck_mult if self._tm_exp > 0 else 1.0)

    # --------------------------------------------------------- profiles ---
    def type_key(self, b):
        """Everything the pair probability depends on, apart from group."""
        if b.ghost:
            return ("G",)
        start = self.t0 if b.initial else b.arr
        d = self.now - start
        dbin = int(d // 6) if d < self.edges[-1] else -1
        vis = self.s.visits.get(b.vessel)
        if not vis:
            return ("T", b.initial, dbin)
        named = int(b.named == b.pend)
        return ("V", b.vessel, b.pend, min(b.stage, 1), named, b.initial, dbin)

    def profile(self, b):
        """(hazard pieces [(t_rel, h)], load points [(t_rel, mean, corr, idx)])."""
        key = self.type_key(b)
        pr = self._prof_cache.get(key)
        if pr is not None:
            return pr
        if b.ghost:
            pr = ([(0.0, 0.0)], [])
            self._prof_cache[key] = pr
            return pr
        start = self.t0 if b.initial else b.arr
        tab = self.hazard_table(b)
        mult = self.truck_mult if self._tm_exp > 0 else 1.0
        pieces = []
        d0 = self.now - start
        for k, e in enumerate(self.edges):
            hi = self.edges[k + 1] if k + 1 < len(self.edges) else 1e12
            if hi <= d0:
                continue
            tr = max(0.0, e - d0)
            if tr >= self.H:
                break
            pieces.append((tr, tab[k] * mult))
        points = []
        vis = self.s.visits.get(b.vessel, [])
        stage = b.stage
        for i in range(b.pend, len(vis)):
            w = vis[i]
            # an open window: midpoint of what is left of it
            tm = 0.5 * (max(w["load_start"], self.now) + w["load_end"]) - self.now
            if tm >= self.H:
                break
            m, corr = self.box_rate(b, i, stage)
            points.append((max(tm, 0.0), m, corr, i))
            stage += 1
        pr = (pieces, points)
        self._prof_cache[key] = pr
        return pr

    def exit_time(self, b):
        """E[min(T, H)] in hours from now (for the flexibility term)."""
        pieces, points = self.profile(b)
        S = 1.0
        t = 0.0
        acc = 0.0
        evs = sorted(set([p[0] for p in pieces] + [p[0] for p in points] + [self.H]))
        hp = 0
        h = 0.0
        pi = 0
        for te in evs:
            if te > self.H:
                te = self.H
            dt = te - t
            if dt > 0:
                if h > 0:
                    acc += S * (1 - math.exp(-h * dt)) / h
                    S *= math.exp(-h * dt)
                else:
                    acc += S * dt
                t = te
            while hp < len(pieces) and pieces[hp][0] <= t + 1e-9:
                h = pieces[hp][1]
                hp += 1
            while pi < len(points) and points[pi][0] <= t + 1e-9:
                S *= 1 - points[pi][1]
                pi += 1
            if t >= self.H:
                break
        return acc

    def leave_prob(self, b):
        """P(b leaves the yard within the horizon) (for the sink term)."""
        if b.ghost:
            return 0.0
        key = ("leave",) + self.type_key(b)
        v = self._prof_cache.get(key)
        if v is not None:
            return v
        pieces, points = self.profile(b)
        S = 1.0
        t = 0.0
        h = 0.0
        evs = sorted([(p[0], 0, p[1]) for p in pieces] + [(p[0], 1, p[1]) for p in points])
        for te, kind, val in evs:
            te = min(te, self.H)
            S *= math.exp(-h * (te - t))
            t = te
            if kind == 0:
                h = val
            else:
                S *= 1 - val
        S *= math.exp(-h * (self.H - t))
        v = 1.0 - S
        self._prof_cache[key] = v
        return v

    def clear_caches(self):
        self._prof_cache.clear()
        self._pair_cache.clear()

    # ------------------------------------------------------------- pair ---
    def pair(self, b, x):
        """(P_short, P_long): P(b leaves before x) split at short_h; P_long
        includes the tail weight times P(both still here at the horizon)."""
        if b.ghost:
            return (0.0, 0.0)
        kb = self.type_key(b)
        kx = self.type_key(x)
        same = (kb[0] == "V" and kx[0] == "V" and b.vessel == x.vessel)
        key = (kb, kx, b.group, x.group) if same else (kb, kx)
        r = self._pair_cache.get(key)
        if r is None:
            r = self._pair(b, x, same)
            self._pair_cache[key] = r
        return r

    def _pair(self, b, x, same):
        pb, lb = self.profile(b)
        px, lx = self.profile(x)
        marks = []
        for t, h in pb:
            marks.append((t, 0, 0, h))
        for t, h in px:
            marks.append((t, 0, 1, h))
        # load points: b before x at equal times (stable sort), so a shared
        # visit is always met first through b's point and handled jointly
        for t, m, corr, i in lb:
            marks.append((t, 1, 2, (m, corr, i)))
        for t, m, corr, i in lx:
            marks.append((t, 1, 3, (m, corr, i)))
        marks.append((self.SH, 2, 4, None))
        marks.append((self.H, 3, 5, None))
        marks.sort(key=lambda z: (z[0], z[1], z[2]))
        # visits both boxes may be loaded at: met at the same time, so handle
        # them jointly with the fixed in-window order
        xpts = {i: m for t_, m, c_, i in lx} if same else {}
        btimes = {t_ for t_, m_, c_, i in lb if i not in xpts}
        xtimes = {t_: m_ for t_, m_, c_, i in lx if i not in xpts and t_ in btimes}
        tied = set()
        J = 1.0
        ps = pl = 0.0
        hb = hx = 0.0
        t = 0.0
        in_short = True
        for tm, _, kind, val in marks:
            if tm > self.H:
                tm = self.H
            dt = tm - t
            if dt > 0:
                hs = hb + hx
                if hs > 0 and J > 1e-12:
                    e = math.exp(-hs * dt)
                    q = J * hb / hs * (1 - e)
                    if in_short:
                        ps += q
                    else:
                        pl += q
                    J *= e
                t = tm
            if kind == 0:
                hb = val
            elif kind == 1:
                hx = val
            elif kind == 4:
                in_short = False
            elif kind == 5:
                pl += self.tail * J
                break
            elif kind == 2:
                m, corr, i = val
                if i in xpts:
                    mx = xpts[i]
                    if corr is not None and (self.rate_model == "rem"
                                             or (i == b.pend == x.pend and x.stage == 0)):
                        e2, mean, sc = corr
                        sx = mx / mean if mean > 0 else 1.0
                        Ebx = min(m, mx, e2 * sc * sx)
                    else:
                        Ebx = m * mx
                    if b.group < x.group:
                        q = J * m
                    elif b.group > x.group:
                        q = J * (m - Ebx)
                    else:
                        q = J * (m - 0.5 * Ebx)
                    J *= max(0.0, 1 - m - mx + Ebx)
                elif i not in xpts and tm in xtimes:
                    # exact tie with x's point at another visit: split evenly
                    mx = xtimes[tm]
                    q = J * m * (1 - 0.5 * mx)
                    J *= (1 - m) * (1 - mx)
                    tied.add(tm)
                else:
                    q = J * m
                    J *= 1 - m
                if in_short:
                    ps += q
                else:
                    pl += q
            else:  # kind == 3, x's load point
                m, corr, i = val
                if same and i in xpts and any(z[3] == i for z in lb):
                    continue
                if tm in tied:
                    continue
                J *= 1 - m
        return (ps, pl)
