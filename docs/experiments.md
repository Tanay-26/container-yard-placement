# Experiment log (appendix to design.md)

This is the full evidence trail behind `docs/design.md`. Every number below comes from a file in this repository; the source is named in each section. All values are reshuffles per retrieval (lower is better) unless marked otherwise.

## 0. Every use of the test set

| # | What | Result | File |
|---|---|---|---|
| 1 | Event structure counts on test events (ghost count, whether each LOAD falls in its vessel's window, discharge-window membership). No strategy was run and nothing was tuned from it | 610 ghosts; all loads in own-vessel windows | — (exploration) |
| 2 | Event headers read (first 5 lines) to learn the format | — | — |
| 3 | GreedyStrategy on test | 0.7687 | `results/baselines/greedy_test.json` |
| 4 | RandomStrategy on test (one unseeded run) | 0.8361 | `results/baselines/rand_test.json` |
| 5 | **MyStrategy, earlier design as first rebuilt** (frozen) | **0.6432** | `results/v0_rebuild_doc_design/` |
| 6 | **MyStrategy without the sink term** (frozen) | **0.6100** (5,885 reshuffles) | `results/v1_final_0610/` |
| 7 | **MyStrategy, final: + relocation-sink term** (frozen) | **0.6099** (5,884 reshuffles) | `results/results.json`, `results/test_run.log` |

MyStrategy was run on test three times, each on a version frozen beforehand. No decision used a test score:
- The sink term was adopted on fresh train-derived seeds before run 7 (§3.11).
- The rule for keeping it was set before run 7. Run 7's result (−1 reshuffle) changed nothing.

## 1. Evaluation harness (`analysis/evalkit.py`)

| Set | Construction | Parameters | Purpose |
|---|---|---|---|
| `oos` | Full train run; only retrievals in days 11–20 scored | Fitted on days 1–10 | Fresh start, unseen visits |
| `warm_g` | Greedy runs days 1–10; the yard is exported, ghosts dropped and tiers re-packed; days 10–20 replayed (6,534 boxes, 8,231 events) | Days 1–10 | Test-like yard of unknown-history boxes (54% overdue; test: 77%) |
| `warm_r` | The same with Random | Days 1–10 | Messier test-like yard |
| `warm_g7` | Greedy to day 7 (6,452 boxes, 10,264 events) | Days 1–7 | Other cut |
| `warm_g13` | Greedy to day 13 (6,216 boxes, 7,148 events) | Days 1–13 | Other cut |

- **Objective:** the mean over the five sets.
- **Noise:** the `jitter_seed` option adds a 1e-7 random tie-break. The same configuration under different seeds varies by about 0.003–0.005 per run. Variants are compared on the same seeds.
- **Seed discipline:**
  - seed 0: both weight searches
  - seeds 1–2: structural screens
  - seeds 3–4: the confirmation of search 2
  - seeds 5–6: the confirmation of the sink term and search 3 (§3.11)

## 2. Train-data findings

**2.1 Load rate by visits remaining** (`solution/params.json` → `rates.rem`; all stages pooled)

| Visits still to come after this one | Loaded / waiting | Rate |
|---|---|---|
| 0 | 1,697 / 2,492 | 0.681 |
| 1 | 1,911 / 3,859 | 0.495 |
| 2 | 2,130 / 5,787 | 0.368 |
| 3 | 648 / 2,606 | 0.249 |

The same split by stage, named visit and origin gives the same function of rem:

| Split | rem 0 | rem 1 | rem 2 | rem 3 |
|---|---|---|---|---|
| First pending visit | 0.681 | 0.490 | 0.349 | 0.249 |
| After a missed visit | — | 0.506 | 0.415 | — |
| Named visit / other visit | 0.681 / — | 0.502 / 0.480 | 0.353 / 0.395 | 0.252 / 0.242 |
| Starting-yard / placed | 0.716 / 0.670 | 0.510 / 0.490 | 0.360 / 0.373 | 0.245 / 0.252 |

- **Spread between visits:** κ = 16.9 around c(rem), against κ = 5.9 around a pooled mean.
- **Per visit**, single-visit vessels load 0.61–0.82 and first visits of 4-visit vessels 0.21–0.29. This is the pattern the earlier design read as a "vessel trait".

**2.2 Truck hazard** (per 1,000 h, by time in yard; breakpoints at 0/12/24/48/96/168/336 h)

| Boxes | 0–12 | 12–24 | 24–48 | 48–96 | 96–168 | 168–336 | 336+ |
|---|---|---|---|---|---|---|---|
| Placed | 2.43 | 2.73 | 3.32 | 0.67 | 0.61 | 0.70 | 0.65 |
| Starting yard (clock = run start) | 0.57 | 0.23 | 0.32 | 0.35 | 0.51 | 0.59 | 0.82 |
| Starting yard, truck-only vessels | 0.35 | 0.46 | 0.77 | 0.63 | 0.86 | 0.76 | 1.03 |

**2.3 No container-level signal.** Fate of boxes placed in days 1–10 (stays / ship / truck):

| Split | Stays | Ship | Truck |
|---|---|---|---|
| DISCHARGE / TRUCK_RECV | 0.30 / 0.30 | 0.55 / 0.56 | 0.16 / 0.14 |
| HEAVY / MEDIUM / LIGHT | 0.30 / 0.30 / 0.29 | 0.54 / 0.55 / 0.55 | 0.16 / 0.15 / 0.16 |

The same holds for the last ID digit (stays 0.27–0.32), lead time to the named ETD, and port. The vessel matters only through §2.1.

**2.4 Ghosts and the one-retrieval rule**
- Every container ID has exactly one retrieval event: 10,207 IDs, each retrieved once.
- **Train:** 1,333 placements had their retrieval before arrival, and none left afterwards.
- **Across the day-10 cut:** 933 of the 3,804 placements in days 11–20 had their LOAD in days 1–10. None was retrieved after arriving.
- **Lag from the ghost LOAD to arrival:** median 10.7 days (range 0–18.5).

**2.5 Where reshuffles come from** (`analysis/decompose.py` → `analysis/out/decomp_*.txt`; measured on the version before the shortlist change)

| Cause | warm_g (test-like) | Full train |
|---|---|---|
| Starting-yard box on a starting-yard box | 2,051 (56.3%) | 1,533 (23.0%) |
| A placed box directly on a box that later left | 933 (25.6%) | 3,513 (52.8%) |
| A box that had been relocated before | 657 (18.0%) | 1,605 (24.1%) |

In warm_g, 735 of the 933 direct blockers (79%) are boxes that never leave in the replay.

The final version on the same set (`decomp_sink_warm_g.txt`) has the same 2,051 starting-yard pairs, but fewer of the rest: 760 direct and 580 relocated. That is 60.5% / 22.4% / 17.1% of 3,391 reshuffles, and 628 of 760 direct blockers (83%) never leave. On warm_r the final version's split is 59.0% / 21.5% / 19.5%.

## 3. Experiments in order

**3.1 Reproducing the earlier design** (its own weights, 30-stack shortlist, per-vessel rates)

| | Train | Test |
|---|---|---|
| Earlier design's claim | 0.652 | 0.635 |
| Rebuilt as written (after two pair-math fixes, §5) | 0.6516 | 0.6432 |

**3.2 Rate fallback** (`analysis/out/evals.jsonl`, names `base` → `base_fix`, 4 and 2 seeds)

| | oos | warm_g | warm_r |
|---|---|---|---|
| A day-10 fit learns a missed-ship rate of 0.0 | 0.9060 | 0.8883 | 0.9183 |
| Fallback to the pooled rate below 100 observations | 0.8251 | 0.8240 | 0.8564 |

As a cross-check, all-train parameters scored only on days 11–20 give 0.8484.

**3.3 Ghost variants** (2 seeds; measured *before* bug fix 2)

| Variant | warm_g | warm_r |
|---|---|---|
| Base | 0.8240 | 0.8564 |
| + ghosts from earlier history (1,027 ghost placements instead of 94) | 0.8256 | 0.8632 |
| + history, ghost trust α = 0.1 / 1.0 / 2.0 | 0.8310 / 0.8403 / 0.8446 | 0.8638 / 0.8692 / 0.8787 |

Rejected. With history, ghosts caused 426 direct blocks and other boxes 512, against 24 and 909 without. The blame moves but the total doesn't fall.

**3.4 Bug fix 2 and the overdue rule** (2 seeds)

| Variant | oos | warm_g | warm_r |
|---|---|---|---|
| Before the fix (pre-run visits learned as "loaded 0"; boxes pushed to "missed" by accident) | 0.8251 | 0.8240 | 0.8564 |
| Overdue rule on top of the bug: identical results | 0.8251 | 0.8240 | 0.8564 |
| Fix only | 0.8251 | 0.8300 | 0.8627 |
| **Fix + overdue rule** | 0.8251 | **0.8180** | **0.8443** |

The identical second row exposed the bug: at the start, 1,845 non-overdue boxes had already been marked as missed.

**3.5 Online missed-ship rate** (on top of 3.4, 2 seeds)

| Prior strength | oos | warm_g | warm_r |
|---|---|---|---|
| Off (row 4 of 3.4) | 0.8251 | 0.8180 | 0.8443 |
| 200 | 0.8326 | 0.8100 | 0.8544 |
| 1000 | 0.8240 | 0.8158 | 0.8498 |

Mixed sign across checks, so rejected.

**3.6 Weight search 1** (`analysis/out/ce.jsonl`, `ce_run.log`)
- Cross-entropy search over 7 weights, 18 candidates per round, 4 rounds, seed 0, on the earlier structure.
- The 5-check mean went from 0.8268 to 0.8104.
- Best: α_old 0.3745, α_fresh 0.2735, w_gap 0.2003, w_height −0.0174, w_same −0.0894, tail 0.1295, short_h 39.2.

**3.7 Screens on seeds 1–2** (`analysis/out/screens.jsonl`)

| Screen | Variant | Mean | oos | warm_g | warm_r | warm_g7 | warm_g13 |
|---|---|---|---|---|---|---|---|
| weights | earlier weights | 0.8230 | 0.8212 | 0.8129 | 0.8473 | 0.8374 | 0.7962 |
| weights | search-1 weights | 0.8125 | 0.7802 | 0.8162 | 0.8428 | 0.8384 | 0.7848 |
| weights | **+ no shortlist** | **0.7969** | 0.7597 | 0.7987 | 0.8366 | 0.8139 | 0.7754 |
| weights | horizon 240 h | 0.8206 | 0.7915 | 0.8177 | 0.8603 | 0.8412 | 0.7922 |
| weights | horizon 480 h | 0.8160 | 0.7874 | 0.8125 | 0.8472 | 0.8420 | 0.7910 |
| models (shortlist on) | rem rates | 0.8159 | 0.7831 | 0.8140 | 0.8481 | 0.8414 | 0.7926 |
| models (shortlist on) | arrival history | 0.8116 | 0.7802 | 0.8098 | 0.8345 | 0.8372 | 0.7962 |
| models (shortlist on) | rem + history | 0.8134 | 0.7831 | 0.8122 | 0.8369 | 0.8427 | 0.7921 |
| no shortlist | **rem rates** | **0.7885** | 0.7550 | 0.7855 | 0.8212 | 0.8154 | 0.7654 |
| no shortlist | relocation 0.3 | 0.7938 | 0.7531 | 0.7965 | 0.8323 | 0.8136 | 0.7734 |
| no shortlist | relocation 1.0 | 0.7960 | 0.7602 | 0.7982 | 0.8313 | 0.8171 | 0.7730 |
| no shortlist | arrival history | 0.7947 | 0.7597 | 0.7855 | 0.8321 | 0.8189 | 0.7772 |

The shortlist pre-filters with α = 1, so it discards the stacks the trust-weighted score prefers. With it on, better rates looked harmful.

**3.8 Weight search 2** (`analysis/out/ce2.jsonl`, `ce2_run.log`)
- 8 weights including `w_reloc`, with no shortlist and rem rates held fixed.
- Started from search 1's best with `w_reloc` 0.3, spread × 0.6, 14 candidates per round, 4 rounds, seed 0.
- 0.7924 → 0.7806.
- Search mean (adopted): α_old 0.335, α_fresh 0.277, w_gap 0.206, w_height −0.015, w_same −0.051, tail 0.147, short_h 44.07, w_reloc 0.276.

**3.9 Confirmation on fresh seeds 3–4** (`analysis/out/screen_confirm.log`)

| Candidate | Mean | oos | warm_g | warm_r | warm_g7 | warm_g13 |
|---|---|---|---|---|---|---|
| Earlier design + bug fixes | 0.8278 | 0.8443 | 0.8140 | 0.8482 | 0.8335 | 0.7992 |
| Search-2 start | 0.7876 | 0.7549 | 0.7877 | 0.8178 | 0.8100 | 0.7675 |
| Search-2 best | 0.7832 | 0.7677 | 0.7750 | 0.8150 | 0.8044 | 0.7541 |
| **Search-2 mean (adopted)** | **0.7796** | 0.7522 | 0.7749 | 0.8138 | 0.8043 | 0.7528 |
| Search-2 best + arrival history | 0.7834 | 0.7677 | 0.7746 | 0.8112 | 0.8080 | 0.7554 |

This configuration was frozen and run on test once (§0, row 6: 0.6100).

**3.10 After the first freeze: a standard ML-improvement checklist, judged on the same checks.** Only the relocation-sink term was adopted (§3.11). All are on seeds 1–2 against the frozen 0.610 version (mean 0.7816). Sources: `analysis/out/screen_calib.log`, `cv_correction.log`, `screen_sink.log`, `screen_ablation.log`, `calib_*.txt`, `oracle_*.txt`, `decomp_final_*.txt`.

*Error analysis and ceiling*
- **Ceiling:** a rule told every container's true departure time scores 0.600 on warm_g and 0.594 on warm_g13 (ours: 0.774 / 0.753). On oos it scores 0.197.
- **Calibration** (prediction cut at the end of the replay): the model under-predicts by about 15% overall (793 predicted vs 911 observed on warm_g), roughly uniformly across segments. Exceptions are windows under 48 h (1.7×) and boxes with no ship visits left (1.3×).
- **Breakdown of the frozen 0.610 policy on warm_g:** 60% starting yard on starting yard, 23% direct (84% of those blockers never leave), 11% relocated back above the same boxes, **7% relocated onto a new stack** (11% on warm_r).

*Checklist items*

| Item | Variant | Mean | vs frozen | Verdict |
|---|---|---|---|---|
| Calibration | faster truck pace (prior 5) | 0.7818 | +0.0002 | rejected |
| Calibration | starting-yard truck hazard × 1.3 | 0.7846 | +0.0029 | rejected |
| Ensemble | rate blend 30% / 50% vessel prior | 0.7860 / 0.7869 | +0.0044 / +0.0053 | rejected |
| Ensemble | average of several weight sets' scores | — | — | not run: the cost is nearly linear in the weights, so this ≈ the averaged weights already in use |
| Learned correction (15 features, within-decision ridge, leave-sets-out) | add, λ 0.5 / 1.0 | — | +0.011 / +0.013 on held-out sets | rejected (better in 1/10 runs) |
| Learned correction | replace the model's risk, λ 0.5 / 1.0 | — | +0.005 / +0.008 on held-out sets | rejected (better in 2/10 runs) |

The learned correction explained 0.8–2.1% of within-decision variance on held-out sets. Its weights for max_p, height and reloc changed sign between folds. Its stable weight on the flexibility gap (−0.78) shows the hindsight label can't see long-run effects.

*Relocation sinks* (dug-out boxes land on each block's first lowest stack; charge the change in that sink's risk)

| Variant | Mean | vs frozen | oos | warm_g | warm_r | warm_g7 | warm_g13 |
|---|---|---|---|---|---|---|---|
| sink 0.1 / 0.3 / 1.0 | 0.7811 / 0.7764 / 0.7813 | −0.0005 / −0.0053 / −0.0003 | | | | | |
| **sink 0.3, scaled by recent dig-outs** | **0.7747** | **−0.0070** | 0.7486 | 0.7672 | 0.8090 | 0.7995 | 0.7490 |
| sink 1.0, scaled by recent dig-outs | 0.7837 | +0.0020 | | | | | |

*Ablation of the online learning*

| Switched off | Mean | vs all on | Reading |
|---|---|---|---|
| ghost detection | 0.7927 | +0.0111 | useful (oos +0.048) |
| truck-pace multiplier | 0.7867 | +0.0051 | useful on 5/5 checks |
| moving boxes on after their group passes | 0.7827 | +0.0010 | useful on 4/4 test-like checks |
| visit-rate sharpening | 0.7808 | −0.0008 | neutral |
| all of the above | 0.7955 | +0.0139 | |

*Bug caught by the default-equivalence check:* a variable-name clash made the new sink weight overwrite the same-visit weight. A trace of every placement against the committed version exposed it (first divergence at placement 5). It is fixed, has a regression test (`test_each_weight_is_used`), and every new switch is verified to reproduce the frozen placements exactly when off.

**3.11 Adopting the sink term, and the third test run**
- **Search 3** (`analysis/out/ce3.jsonl`, `ce3_run.log`): cross-entropy over w_gap, w_height, w_reloc and w_sink, with `sink_rate` "recent", starting from the frozen weights plus w_sink 0.3. It ran 3 rounds on seed 0 and went from 0.7755 to 0.7736, a gain within noise.
- **Confirmation on fresh seeds 5–6** (`analysis/out/screen_confirm_sink.log`):

| Candidate | Mean | oos | warm_g | warm_r | warm_g7 | warm_g13 |
|---|---|---|---|---|---|---|
| Frozen 0.610 version | 0.7831 | 0.7569 | 0.7816 | 0.8115 | 0.8079 | 0.7574 |
| **+ sink 0.3, scaled by recent dig-outs (adopted)** | **0.7750** | 0.7464 | 0.7722 | 0.8080 | 0.8020 | 0.7463 |
| Search-3 mean | 0.7769 | 0.7614 | 0.7734 | 0.8021 | 0.7981 | 0.7493 |
| Search-3 best | 0.7758 | 0.7560 | 0.7680 | 0.8090 | 0.7977 | 0.7482 |

- **Adoption.** The sink term was better on 5/5 checks, so it was adopted with the hand-set weight 0.3. The search-3 weights did no better on fresh seeds, so they were not used.
- **Equivalence check.** Every placement was compared with the frozen version with the new term switched off: they are identical (§3.10, last paragraph).
- **Breakdown on warm_g** (`decomp_sink_warm_g.txt`, against `decomp_final_warm_g.txt`): 0.7739 → 0.7660. Blockers relocated onto a new stack fell 242 → 223, and direct blocks 772 → 760.
- **Test (run 7):** 0.6099 against 0.6100, one reshuffle fewer. **The −0.008 gain on the checks did not carry over.** The checks share train's 20 days, and gains below about 0.01 on them do not reliably predict test.

## 4. Final runs

| | Train, final | Test, final | Test, without sink (run 6) |
|---|---|---|---|
| Reshuffles / retrievals | 6,048 / 10,207 | 5,884 / 9,647 | 5,885 / 9,647 |
| Per retrieval | 0.5925 | **0.6099** | 0.6100 |
| Retrievals needing a reshuffle | 3,653 (35.8%) | 3,520 (36.5%) | 3,509 (36.4%) |
| Violations / errors | 0 / 0 | 0 / 0 | 0 / 0 |
| Score | 18.9 | **18.1** | 18.1 |
| Runtime | 84 s | 90 s | 74 s |

Unit tests: 15 / 15 pass (`results/unit_tests.log`). The strategy's internal fallback counter is 0 on train (`analysis/run_check.py`).

## 5. Bugs found and fixed

1. **Pair probabilities didn't sum to 1** (largest error 0.13), in two cases:
   - Two boxes of the same vessel both rolled over to the same later visit, and each was allowed to "go first".
   - Two vessels' windows were open at once, and both load points were clamped to "now" and tied.

   Fixed with joint handling of every shared visit and an even split for exact ties. Afterwards the largest error over 12,276 pairs was 4e-16.
2. **Pre-run visits learned as "loaded 0".** At the first event, visits that had already ended were closed while every starting-yard box still pointed at visit 0. Every box was marked as having missed, and the vessel priors were driven down. It is invisible on train (which starts with almost no past visits) and active on test.
3. **Short fit windows.** No second visit finishes within days 1–10, so the missed-ship rate was fitted as 0.0. It now falls back to the pooled rate below 100 observations.
4. **Name clash.** While the sink term was being added, the sink weight was stored in the variable that held the same-visit weight, so it silently replaced it. A placement-by-placement trace against the committed version found it (§3.10). Regression test: `test_each_weight_is_used`.

## 6. Reproduce

```bash
python3 -m analysis.fit_params                       # solution/params.json
python3 -m analysis.evalkit build                    # check sets + day-7/10/13 params
python3 -m analysis.screen repro_sink '{"final": {}, "nosink": {"w_sink": 0.0}}' --seeds 5 6
python3 -m analysis.decompose --set warm_g
python3 -m unittest tests.test_my_strategy
python3 -m src.run --strategy solution.my_strategy.MyStrategy --data-dir data/test -o results/results.json -v
```

The strategy itself is described in `docs/design.md`.
