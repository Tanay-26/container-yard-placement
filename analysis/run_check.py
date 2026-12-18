"""Run MyStrategy on a split and print the score plus internal counters.

Usage: python -m analysis.run_check --data-dir data/train [--set key=value ...]
"""

import argparse
import json
import os

from src.event_reader import read_events
from src.simulator import Simulator
from src.yard_state import YardState
from solution.my_strategy import MyStrategy

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run(data_dir, config=None, params_path=None, layout=None):
    layout = layout or os.path.join(ROOT, "data", "yard_layout.json")
    with open(layout) as f:
        yl = json.load(f)
    with open(os.path.join(data_dir, "initial_state.json")) as f:
        init = json.load(f)
    events = read_events(os.path.join(data_dir, "events.jsonl"))
    yard = YardState(yl)
    yard.load_initial_state(init)
    s = MyStrategy(config=config, params_path=params_path)
    s.initialize(yl, init)
    st = Simulator(yard, s).run(events)
    return st, s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--params", default=None)
    ap.add_argument("--set", nargs="*", default=[])
    a = ap.parse_args()
    cfg = {}
    for kv in a.set:
        k, v = kv.split("=")
        cfg[k] = json.loads(v)
    st, s = run(a.data_dir, cfg, a.params)
    out = st.summary()
    out["strategy_stats"] = s.stats
    out["config"] = cfg
    print(json.dumps({k: out[k] for k in ("reshuffles_per_retrieval", "total_reshuffles",
                                          "retrieval_events", "hard_constraint_violations",
                                          "errors", "elapsed_sec", "strategy_stats", "config")}))


if __name__ == "__main__":
    main()
