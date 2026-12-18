"""MyStrategy: expected-reshuffle placement on a competing-risks belief model.

For an arriving container x, every open stack S is scored and the cheapest
is chosen (ties go to the lower stack):

  cost(S, x) = sum_b [ P_short(b before x) + alpha(b) * P_later(b before x) ]
             + w_gap * gap + w_height * h + w_same * same_visit
             + w_reloc * risk(S) * risk(landing stack of S's block)
             + w_sink * rate(block) * (change in the block's sink risk)

b runs over the boxes already in S. The probabilities come from belief.py.
The last two terms model the simulator's relocation rule: a dug-out box goes
to the first lowest stack of its block (the "sink").
Design and evidence: docs/design.md and docs/experiments.md. Weights were
tuned on train-derived checks only (analysis/).
"""

import json
import math
import os
import random

from src.models import Event, Position
from src.placement_interface import PlacementStrategy
from src.yard_state import YardState

from .belief import Belief, Schedule, parse_ts

# features of a candidate stack, for the learned correction (rejected, off)
FEATURE_NAMES = [
    "sum_ps", "sum_pl", "max_p", "top_p", "n_init", "n_ghost", "height", "gap",
    "same", "reloc", "block_fill", "empty", "xghost_x_p", "xlast_x_p", "xsoon_x_p",
]

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

DEFAULT_CONFIG = {
    # --- cost weights (the submitted version) ------------------------------
    # cross-entropy search 2 (analysis/out/ce2.jsonl), confirmed on fresh
    # seeds 3-4 (analysis/out/screen_confirm.log)
    "alpha_old": 0.335,    # trust in risk beyond short_h, starting-yard boxes
    "alpha_fresh": 0.277,  # same, boxes placed during the run
    "w_gap": 0.206,        # flexibility (best-fit) cost
    "w_height": -0.015,    # per tier of current stack height
    "w_same": -0.051,      # same-visit term (negative = small bonus)
    "tail": 0.147,         # weight of "both still here at the horizon"
    "w_reloc": 0.276,      # cost of being dug out onto the block's landing stack
    # relocation sink: charge the change in the risk of the block's first
    # lowest stack. Confirmed on fresh seeds 5-6, better on 5/5 checks
    # (analysis/out/screen_confirm_sink.log)
    "w_sink": 0.3,
    "sink_rate": "recent",  # "const" | "recent" (scaled by the block's recent dig-outs)
    "horizon_h": 336.0,    # model horizon (14 days)
    "short_h": 44.065,     # split between fully trusted and discounted risk
    # --- model switches (on in the submitted version) ----------------------
    "shortlist": 100000,   # i.e. no shortlist: every open stack fully scored
    "rate_model": "rem",   # load rate by visits remaining ("vessel" = earlier design)
    "overdue_stage": True,  # starting-yard box past its named visit = missed a ship
    "ghosts": True,        # arrival already retrieved earlier = never leaves
    "online_advance": True,  # boxes of a finished load group move to their next visit
    "online_rates": True,    # visit rates sharpen from the loads seen so far
    "online_truck": True,    # live truck-pace multiplier
    "truck_prior": 30.0,     # strength of the truck-pace prior (expected pickups)
    "epoch_h": 2.0,        # cache refresh period (hours)
    # --- experiment switches: tested and rejected, off by default ----------
    # kept so every result in docs/experiments.md can be reproduced
    "history_events": [],       # past event files (only timestamps before the run start are read)
    "history_ghosts": False,    # ghosts from those files
    "history_arrivals": False,  # real arrival times for starting-yard boxes
    "alpha_ghost": None,        # separate long-run trust for ghost arrivals
    "online_later": 0.0,        # online missed-ship rate ("vessel" model only)
    "truck_init_scale": 1.0,    # multiplier on starting-yard truck hazard
    "rate_blend": 0.0,          # weight of the per-vessel prior blended into c(rem)
    # learned ranking correction on the corr_k cheapest stacks: a JSON file
    # with {"features": [...], "weights": [...]}
    "correction": None,
    "corr_lambda": 1.0,
    "corr_k": 30,
    "corr_mode": "add",    # "add": cost + lambda*w.f ; "replace": cost + lambda*(w.f - model risk)
    "jitter_seed": None,   # analysis only: 1e-7 random tie-break, to measure noise
}


class MyStrategy(PlacementStrategy):
    def __init__(self, config=None, params_path=None, schedule_path=None):
        self.cfg = dict(DEFAULT_CONFIG)
        if config:
            self.cfg.update(config)
        self.params_path = params_path or os.path.join(HERE, "params.json")
        self.schedule_path = schedule_path or os.path.join(ROOT, "data", "vessel_schedule.json")
        self.stats = {"placements": 0, "fallbacks": 0, "ghost_placements": 0}
        self.rng = None
        self._collect = None   # analysis hook: called with the candidate features
        self._corr = None
        if self.cfg.get("jitter_seed") is not None:
            self.rng = random.Random(self.cfg["jitter_seed"])

    # ---------------------------------------------------------------- setup
    def initialize(self, yard_layout: dict, initial_state: dict) -> None:
        with open(self.params_path) as f:
            params = json.load(f)
        corr = self.cfg.get("correction")
        if corr:
            if isinstance(corr, str):
                path = corr if os.path.isabs(corr) else os.path.join(ROOT, corr)
                with open(path) as f:
                    corr = json.load(f)
            if corr["features"] != FEATURE_NAMES:
                raise ValueError("correction features do not match FEATURE_NAMES")
            self._corr = corr["weights"]
        self.belief = Belief(params, Schedule.load(self.schedule_path),
                             horizon_h=self.cfg["horizon_h"], short_h=self.cfg["short_h"],
                             tail=self.cfg["tail"],
                             overdue_stage=self.cfg.get("overdue_stage", False),
                             online_later=self.cfg.get("online_later", 0.0),
                             rate_model=self.cfg.get("rate_model", "vessel"),
                             truck_prior=self.cfg.get("truck_prior", 30.0),
                             truck_init_scale=self.cfg.get("truck_init_scale", 1.0),
                             rate_blend=self.cfg.get("rate_blend", 0.0),
                             online_advance=self.cfg.get("online_advance", True),
                             online_rates=self.cfg.get("online_rates", True),
                             online_truck=self.cfg.get("online_truck", True))
        self.layout = {n: (b["bays"], b["rows"], b["tiers"])
                       for n, b in yard_layout["blocks"].items()}
        self.stacks = {}
        for n, (bays, rows, _) in self.layout.items():
            for bay in range(1, bays + 1):
                for row in range(1, rows + 1):
                    self.stacks[(n, bay, row)] = []
        entries = sorted(initial_state.get("containers", []),
                         key=lambda c: c["position"]["tier"])
        for c in entries:
            p = c["position"]
            self.stacks[(p["block"], p["bay"], p["row"])].append(c["container_id"])
            self.belief.add_initial(c)
        self.where = {}
        for k, st in self.stacks.items():
            for cid in st:
                self.where[cid] = k
        self.dirty = set()
        self.started = False
        self.epoch = None
        self.seen_version = -1
        self.score_cache = {}
        self.etime_cache = {}
        self.sink_cache = {}
        self.reloc_recent = {n: 0.0 for n in self.layout}   # decayed dig-out counts
        self.reloc_t = None
        self.scan_idx = {k: i for i, k in enumerate(self.stacks)}

    # ------------------------------------------------------------- events
    def on_event(self, event: Event) -> None:
        """Advance the belief clock; learn from retrievals (past events only)."""
        t = parse_ts(event.timestamp)
        b = self.belief
        if not self.started:
            b.set_time(t)
            b.finish_initial()
            self._load_history(t)
            self.started = True
        b.set_time(t)
        if event.type in ("LOAD", "TRUCK_DLVR"):
            if not self.cfg["ghosts"] and event.container_id not in b.boxes:
                return
            b.on_retrieval(event, t)

    def _load_history(self, t_start):
        """Past events only (timestamps strictly before this run starts)."""
        b = self.belief
        n_ghost = 0
        arrivals = {}
        for path in self.cfg.get("history_events") or []:
            if not os.path.isabs(path):
                path = os.path.join(ROOT, path)
            if not os.path.exists(path):
                continue
            with open(path) as f:
                for line in f:
                    d = json.loads(line)
                    t = parse_ts(d["timestamp"])
                    if t >= t_start:
                        continue
                    cid = d["container_id"]
                    if d["type"] in ("LOAD", "TRUCK_DLVR"):
                        if self.cfg.get("history_ghosts") and cid not in b.boxes:
                            b.ghost_ids.add(cid)
                            n_ghost += 1
                    else:
                        arrivals[cid] = t
        n_arr = 0
        if self.cfg.get("history_arrivals"):
            for cid, t in arrivals.items():
                bx = b.boxes.get(cid)
                if bx is None or not bx.initial:
                    continue
                bx.initial = False
                bx.arr = t
                vis = b.s.visits.get(bx.vessel, [])
                missed = sum(1 for w in vis if t < w["load_end"] < t_start)
                bx.stage = 1 if missed >= 1 else 0
                n_arr += 1
            b.version += 1
        self.stats["history_ghost_ids"] = n_ghost
        self.stats["history_arrivals"] = n_arr

    def on_container_retrieved(self, container_id, position, reshuffles) -> None:
        """Keep the stack mirror in step with the yard after a retrieval."""
        key = (position.block, position.bay, position.row)
        if reshuffles == 0:
            st = self.stacks.get(key)
            if st and st[-1] == container_id:
                st.pop()
                self.where.pop(container_id, None)
                return
        # dug out: the simulator relocated boxes; re-read the block later
        self.where.pop(container_id, None)
        self.dirty.add(position.block)
        self._decay_reloc()
        self.reloc_recent[position.block] += reshuffles

    def _decay_reloc(self):
        """Exponential decay (24 h time constant) of recent dig-out counts."""
        t = self.belief.now
        if t is None:
            return
        if self.reloc_t is not None and t > self.reloc_t:
            f = math.exp(-(t - self.reloc_t) / 24.0)
            for k in self.reloc_recent:
                self.reloc_recent[k] *= f
        self.reloc_t = t

    def _sink_risk(self, st):
        k = tuple(st)
        v = self.sink_cache.get(k)
        if v is None:
            b = self.belief
            v = sum(b.leave_prob(b.boxes[c]) for c in st if c in b.boxes)
            self.sink_cache[k] = v
        return v

    def _sync(self, yard):
        """Re-read blocks touched by a dig-out (and everything on a count mismatch)."""
        for blk in self.dirty:
            self._reread_block(yard, blk)
        self.dirty.clear()
        if sum(len(s) for s in self.stacks.values()) != yard.total_containers():
            for blk in self.layout:
                self._reread_block(yard, blk)

    def _reread_block(self, yard, blk):
        bays, rows, _ = self.layout[blk]
        for bay in range(1, bays + 1):
            for row in range(1, rows + 1):
                h = yard.get_stack_height(blk, bay, row)
                st = [yard.get_container_at(blk, bay, row, t) for t in range(1, h + 1)]
                self.stacks[(blk, bay, row)] = st
                for cid in st:
                    self.where[cid] = (blk, bay, row)

    # ---------------------------------------------------------- placement
    def place_container(self, yard_state: YardState, event: Event) -> Position:
        """Score every open stack and return the top slot of the cheapest."""
        self.stats["placements"] += 1
        t = parse_ts(event.timestamp)
        try:
            self._sync(yard_state)
            pos = self._choose(yard_state, event, t)
            if pos is None or not yard_state.is_position_valid(pos):
                raise ValueError("no valid choice")
        except Exception:
            self.stats["fallbacks"] += 1
            pos = self._lowest(yard_state)
        key = (pos.block, pos.bay, pos.row)
        self.stacks[key].append(event.container_id)
        self.where[event.container_id] = key
        bx = self.belief.add_placed(event, t)
        if bx.ghost:
            self.stats["ghost_placements"] += 1
        return pos

    def _refresh(self, t):
        b = self.belief
        ep = int((t - b.t0) // self.cfg["epoch_h"])
        if ep != self.epoch or b.version != self.seen_version:
            self.epoch = ep
            self.seen_version = b.version
            b.clear_caches()
            self.score_cache.clear()
            self.etime_cache.clear()
            self.sink_cache.clear()

    def _etime(self, box):
        k = box.ghost or self.belief.type_key(box)
        v = self.etime_cache.get(k)
        if v is None:
            v = self.belief.H if box.ghost else self.belief.exit_time(box)
            self.etime_cache[k] = v
        return v

    def _choose(self, yard, event, t):
        """The decision rule (see the module docstring); returns a Position."""
        cfg = self.cfg
        b = self.belief
        self._refresh(t)
        x = b.make_probe(event, t)
        if not cfg["ghosts"]:
            x.ghost = False
        xkey = (b.type_key(x), x.group, x.ghost)
        ex = self._etime(x)
        H = b.H
        boxes = b.boxes
        aold, afresh = cfg["alpha_old"], cfg["alpha_fresh"]
        if x.ghost and cfg.get("alpha_ghost") is not None:
            aold = afresh = cfg["alpha_ghost"]
        wg, wh, ws = cfg["w_gap"], cfg["w_height"], cfg["w_same"]
        cache = self.score_cache
        wr = cfg.get("w_reloc", 0.0)
        land = {}
        if wr:
            # where the simulator would put a dug-out box: first lowest stack
            # of the same block (bay, then row order)
            for key, st in self.stacks.items():
                h = len(st)
                if h >= self.layout[key[0]][2]:
                    continue
                cur = land.get(key[0])
                if cur is None or h < cur[1]:
                    land[key[0]] = (key, h)
        wsink = cfg.get("w_sink", 0.0)
        sinks = {}
        if wsink:
            # first and second lowest non-full stack of each block, scan order
            for key, st in self.stacks.items():
                h = len(st)
                if h >= self.layout[key[0]][2]:
                    continue
                cur = sinks.get(key[0])
                if cur is None:
                    sinks[key[0]] = [(h, key), None]
                elif h < cur[0][0]:
                    cur[1] = cur[0]
                    cur[0] = (h, key)
                elif cur[1] is None or h < cur[1][0]:
                    cur[1] = (h, key)
            p_x = b.leave_prob(x)
            if cfg.get("sink_rate") == "recent":
                self._decay_reloc()
                mean_r = sum(self.reloc_recent.values()) / len(self.reloc_recent)
        cand = []
        for key, st in self.stacks.items():
            h = len(st)
            if h >= self.layout[key[0]][2]:
                continue
            ck = (tuple(st), xkey)
            r = cache.get(ck)
            if r is None:
                coarse = 0.0
                full = 0.0
                emin = H
                same = 0
                for cid in st:
                    bb = boxes.get(cid)
                    if bb is None:
                        continue
                    ps, pl = b.pair(bb, x)
                    coarse += ps + pl
                    full += ps + (aold if bb.initial else afresh) * pl
                    e = self._etime(bb)
                    if e < emin:
                        emin = e
                if st:
                    top = boxes.get(st[-1])
                    if (top is not None and not top.ghost and not x.ghost
                            and top.vessel == x.vessel and top.pend == x.pend):
                        same = 1
                gap = max(0.0, emin - ex) / H
                extra = wg * gap + wh * h + ws * same
                r = (coarse + extra, full + extra, full)
                cache[ck] = r
            c0, c1 = r[0], r[1]
            if wr and r[2] > 0:
                lk, lh = land.get(key[0], (None, 0))
                if lk is not None and lk != key and lh < h - 1:
                    lr = cache.get((tuple(self.stacks[lk]), xkey))
                    lr = lr[2] if lr is not None else self._risk_only(self.stacks[lk], x, aold, afresh)
                    c0 += wr * r[2] * lr
                    c1 += wr * r[2] * lr
            if wsink:
                sk = sinks.get(key[0])
                if sk is not None and sk[0][1] == key:
                    tiers = self.layout[key[0]][2]
                    second = sk[1]
                    stays = h + 1 < tiers and (
                        second is None or h + 1 < second[0]
                        or (h + 1 == second[0] and self.scan_idx[key] < self.scan_idx[second[1]]))
                    if stays:
                        delta = p_x                     # x joins the sink
                    else:
                        delta = (self._sink_risk(self.stacks[second[1]]) if second else 0.0) \
                            - self._sink_risk(st)       # the sink moves to the next stack
                    rate = 1.0
                    if cfg.get("sink_rate") == "recent":
                        rate = (self.reloc_recent[key[0]] + 1.0) / (mean_r + 1.0)
                    c0 += wsink * rate * delta
                    c1 += wsink * rate * delta
            if self.rng is not None:
                j = self.rng.random() * 1e-7
                c0 += j
                c1 += j
            cand.append((c0, c1, h, key))
        if not cand:
            return None
        cand.sort(key=lambda z: (z[0], z[2]))
        short = cand[:cfg["shortlist"]]
        best = min(short, key=lambda z: (z[1], z[2]))
        if self._corr is not None or self._collect is not None:
            top = sorted(short, key=lambda z: (z[1], z[2]))[:cfg["corr_k"]]
            ctx = self._feature_context(x, ex, aold, afresh, land, xkey)
            feats = [self._features(z, ctx) for z in top]
            if self._collect is not None:
                self._collect(event, x, top, feats, t)
            if self._corr is not None:
                lam, w = cfg["corr_lambda"], self._corr
                rep_mode = cfg.get("corr_mode", "add") == "replace"

                def corrected(zf):
                    z, f = zf
                    adj = sum(a * v for a, v in zip(w, f))
                    if rep_mode:
                        adj -= ctx["risk"][z[3]]
                    return (z[1] + lam * adj, z[2])
                best = min(zip(top, feats), key=corrected)[0]
        blk, bay, row = best[3]
        return Position(blk, bay, row, best[2] + 1)

    def _feature_context(self, x, ex, aold, afresh, land, xkey):
        b = self.belief
        fill = {}
        for (blk, _, _), st in self.stacks.items():
            fill[blk] = fill.get(blk, 0) + len(st)
        cap = {n: bays * rows * tiers for n, (bays, rows, tiers) in self.layout.items()}
        vis = b.s.visits.get(x.vessel, [])
        x_last = 1.0 if vis and x.pend == len(vis) - 1 else 0.0
        return dict(x=x, ex=ex, aold=aold, afresh=afresh, land=land, xkey=xkey,
                    fill={k: fill[k] / cap[k] for k in fill}, x_last=x_last,
                    x_soon=1.0 - ex / b.H, risk={})

    def _features(self, z, ctx):
        """Stack features for the learned correction (FEATURE_NAMES order)."""
        b = self.belief
        x = ctx["x"]
        key, h = z[3], z[2]
        st = self.stacks[key]
        sps = spl = maxp = topp = 0.0
        n_init = n_ghost = 0
        emin = b.H
        risk = 0.0
        for i, cid in enumerate(st):
            bb = b.boxes.get(cid)
            if bb is None:
                continue
            if bb.ghost:
                n_ghost += 1
            if bb.initial:
                n_init += 1
            ps, pl = b.pair(bb, x)
            sps += ps
            spl += pl
            p = ps + pl
            maxp = max(maxp, p)
            if i == len(st) - 1:
                topp = p
            risk += ps + (ctx["aold"] if bb.initial else ctx["afresh"]) * pl
            e = self._etime(bb)
            emin = min(emin, e)
        gap = max(0.0, emin - ctx["ex"]) / b.H
        same = 0.0
        if st:
            top = b.boxes.get(st[-1])
            if (top is not None and not top.ghost and not x.ghost
                    and top.vessel == x.vessel and top.pend == x.pend):
                same = 1.0
        reloc = 0.0
        lk, lh = ctx["land"].get(key[0], (None, 0)) if ctx["land"] else (None, 0)
        if lk is not None and lk != key and lh < h - 1 and risk > 0:
            reloc = risk * self._risk_only(self.stacks[lk], x, ctx["aold"], ctx["afresh"])
        ctx["risk"][key] = risk
        sp = sps + spl
        return [sps, spl, maxp, topp, float(n_init), float(n_ghost), float(h), gap, same,
                reloc, ctx["fill"][key[0]], 1.0 if h == 0 else 0.0,
                (1.0 if x.ghost else 0.0) * sp, ctx["x_last"] * sp, ctx["x_soon"] * sp]

    def _risk_only(self, st, x, aold, afresh):
        """Expected dig-outs of x if placed on stack st (first cost term only)."""
        b = self.belief
        tot = 0.0
        for cid in st:
            bb = b.boxes.get(cid)
            if bb is not None:
                ps, pl = b.pair(bb, x)
                tot += ps + (aold if bb.initial else afresh) * pl
        return tot

    def _lowest(self, yard):
        """Fallback: the first lowest non-full stack."""
        best, bh = None, 99
        for n, bi in yard.blocks.items():
            for bay in range(1, bi.bays + 1):
                for row in range(1, bi.rows + 1):
                    h = yard.get_stack_height(n, bay, row)
                    if h < bi.tiers and h < bh:
                        best, bh = Position(n, bay, row, h + 1), h
        return best
