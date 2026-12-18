# Results

The submitted run comes from:

```bash
python -m src.run --strategy solution.my_strategy.MyStrategy --data-dir data/test -o results/results.json -v
```

| File | What it is |
|---|---|
| `results.json`, `test_run.log` | **Submitted test run**: 5,884 reshuffles over 9,647 retrievals = **0.6099**, 0 violations, 0 errors, score 18.1 / 40 |
| `train_results.json`, `train_run.log` | The same strategy on train: 0.5925 (partly in-sample) |
| `unit_tests.log` | `python3 -m unittest tests.test_my_strategy`: 15 tests, all pass |
| `baselines/` | GreedyStrategy and RandomStrategy on train and test, one run each |
| `v1_final_0610/` | Earlier frozen version, without the relocation-sink term: test 0.6100 |
| `v0_rebuild_doc_design/` | First frozen version, the earlier design as rebuilt: test 0.643 |

Each folder holds a version that was frozen before its single test run. Every use of the test set is listed in `docs/experiments.md` §0.
