# Container Yard Placement: Design Document

**In one line.** A competing-risks model estimates when and how every container in the yard will leave. Each arriving container goes on the open stack where the fewest boxes below it are expected to leave first, plus small terms for long-run effects. The model is fitted on train and updated online from past events only.

| Reshuffles per retrieval (lower is better) | Train (days 1–20) | **Test (days 21–40)** | Test reshuffles | Score (of 40) |
|---|---|---|---|---|
| RandomStrategy (one run) | 0.893 | 0.836 | 8,066 | 10.0 |
| GreedyStrategy | 0.787 | 0.769 | 7,416 | 11.3 |
| **MyStrategy** | 0.593 \* | **0.610** | **5,884** | **18.1** |

\* Partly in-sample: parameters were fitted on train and weights tuned on train-derived checks.

On test, MyStrategy makes **20.7% fewer reshuffles than Greedy** and 27.1% fewer than Random, with 0 constraint violations and 0 errors. It takes about 9 ms per placement. Logs are in `analysis/out/`, and the full trail is in [`experiments.md`](experiments.md).

**Use of the test set.** Three runs, each on a version frozen beforehand: an earlier design (0.643), this design without the sink term (0.6100), and the final version (0.6099). Every choice was made on train-derived checks; none used a test score.

## 1. Approach

A container x placed on stack S is dug out once for *each* box b below it that leaves first. The simulator puts most dug-out boxes back on the same stack, so these counts add up. Every open stack is scored, and the cheapest wins:

```
cost(S, x) =  Σ_b∈S [ P_≤44h(b before x) + α(b) · P_>44h(b before x) ]   expected dig-outs of x
            + 0.206 · gap(S, x)                                          flexibility (best fit)
            − 0.015 · height(S) − 0.051 · [top of S shares x's visit]    height; category stacking [2]
            + 0.276 · risk(S) · risk(landing stack of S's block)         where x lands if dug out
            + 0.3 · rate(block) · Δ sink risk                            what lands on x's stack
```

- **α** discounts predictions beyond 44 h: 0.335 for starting-yard boxes, 0.277 for boxes placed during the run.
- **gap** is how much later the earliest-leaving box below is expected to leave than x, so a long-stay stack isn't spent on a short-stay box.
- **Relocation terms.** The simulator puts each dug-out box on the *first lowest stack of the same block* (the "sink"). The landing term charges the risk of x being dug out onto it. The sink term charges placing x on the sink itself, as the change in the sink's 14-day leave risk, scaled by the block's recent dig-outs.

**Probability model** (`solution/belief.py`). Competing exits:
- **Ship loading:** a chance at each upcoming visit of the vessel. A visit's rate r ~ Beta(c(rem), κ) is *shared* by every box waiting there, so pairs are correlated, and c depends on the visits the vessel has left (§2). Inside a window the order is fixed: port alphabetically, then HEAVY → MEDIUM → LIGHT.
- **Truck pickup:** a piecewise-constant hazard on time in the yard. Ghosts (§2) never leave.

Rates are fitted on train, with visits that run past the end of the data censored [6]. P(b before x) is computed exactly by walking both boxes' merged timelines, handling shared visits jointly. A unit test checks that P(b before x) + P(x before b) = 1 to 1e-15.

**Online updates (past events only).** When loading reaches a group, waiting boxes of earlier groups have missed: they move to their next visit, and the visit's posterior sharpens. A Gamma–Poisson multiplier tracks the truck pace. An arrival whose retrieval was already seen is a ghost. Switching all of this off costs +0.014 on the checks.

**Why this approach.** The data rules out a container-level predictor (§2), so the problem is deciding well under uncertainty. An explicit model handles censoring, correlation and the loading order, stays explainable, and is fast enough to score all 1,920 stacks; exact optimisation is out, as the blocks relocation problem is NP-hard even offline [4]. It extends the online stacking rules of [1], with fitted probabilities in place of departure classes.

## 2. Patterns in the training data

| Finding (train) | Evidence | Consequence |
|---|---|---|
| **Load rate depends on visits remaining** | 3/2/1/0 visits still to come: **0.249 / 0.368 / 0.495 / 0.681**, the same after a miss (0.49 / 0.51), by named visit and origin. κ ≈ 5.9 → **16.9** | Prior c(rem): unseen single-visit vessels get 0.68, not 0.43 |
| `departure_time` is a weak guide | Names the first upcoming visit for 98% of arrivals; only about 40% leave on it | Visits are chances |
| Loading order is fixed | Ports alphabetical in 19/19 windows; 0 weight-order violations in 7,635 loads | Exact order at shared visits [3] |
| Truck risk follows time in yard | Placed: 2.4–3.3 per 1,000 h for 48 h, then 0.6–0.7; starting yard 0.2–0.8 | Piecewise hazard |
| No container-level signal | Fate is flat across source, weight, port, ID digits and lead time | No classifier |
| Ghosts | Each ID is retrieved exactly once. 13% of placements were retrieved before arrival and never left | Flagged as permanent |
| **A hard floor** | Test-like yards: 60% of reshuffles are starting-yard boxes blocking each other; 83% of our direct blockers never leave | Small headroom |

## 3. Key decisions, trade-offs and rejected alternatives

**How choices were judged.** Five train-derived checks: **oos** (fit on days 1–10, score days 11–20) and four **warm starts**, where Greedy or Random fills the yard to day 7, 10 or 13 and the yard is exported the way test's start was, imitating its overdue, unknown-history boxes. Runs are paired by seed (noise 0.003–0.005 per run). Weights came from cross-entropy searches [5]; every adopted change was confirmed on **fresh seeds no search had used**.

| Decision | Alternative | Evidence (mean of 5 checks) |
|---|---|---|
| **Score every stack** | 30-stack shortlist pre-filtered by a cruder score | 0.8125 → **0.7969**, better on 5/5 (largest gain) |
| **Rate by visits remaining** | Per-vessel prior | 0.7969 → **0.7885**, better on 4/5 (it *hurt* while the shortlist was on) |
| **Relocation landing**; re-tuned weights | None; earlier weights | −0.003 (5/5); fresh seeds 0.7796 vs 0.8278 |
| **Relocation sink**, scaled | None; unscaled; 0.1 / 1.0 | −0.0070 (4/5), **fresh seeds −0.0081 (5/5)**; unscaled −0.0053; 0.1 / 1.0 weaker |
| Overdue box = missed a ship | Treat as first visit | warm checks −0.006 / −0.012 |
| *Rejected* | train-history ghosts; learned ranking correction; recalibrated truck rates; prior blend; horizon 10 / 20 d | Worse by 0.002–0.013 (correction: held-out) or within noise |

Monte-Carlo rollouts were not built: sampling our own model adds no information. **Safety:** every position is re-checked with `is_position_valid`, with a counted fallback to the lowest stack (0 used on train); standard library only; UTC timestamps. **Bugs the checks caught** (each unit-tested, `experiments.md` §5): pair probabilities not summing to 1; pre-run visits learned as "loaded 0"; a 10-day fit learning that missed boxes never load; a weight overwritten by a name clash.

## 4. Time and space complexity per placement

S ≤ 1,920 open stacks, h ≤ 5 tiers, B ≈ 10–15 breakpoints per pair, N ≈ 5–7k boxes.
- **Time:** worst case O(S · h · B) ≈ 1.4 × 10⁵ operations. In practice, two O(S) scans (landing and sink stacks) and O(S) cache lookups: pairs are cached by container *type*, and stack scores by (contents, arrival type), refreshed every 2 h or when beliefs change. Measured: about 9 ms per placement.
- **Bookkeeping:** O(1) per event, plus O(N) at window ends, group passes and truck updates.
- **Space:** O(N + S + cached pairs).

## 5. Results by version

| Version | 5 checks | Test |
|---|---|---|
| Earlier design, as first rebuilt | not run | 0.643 |
| Earlier design + bug fixes + overdue rule | 0.8278 (seeds 3–4) | not run |
| Without the sink term | 0.7796 (seeds 3–4) / 0.7831 (seeds 5–6) | 0.6100 |
| **Final** | **0.7750** (seeds 5–6) | **0.6099** |

The checks predicted the large step away from the earlier design (−0.048 on the checks, −0.033 on test). **The sink term's −0.008 did not carry over:** it saved one reshuffle on test (on warm_g it cut boxes relocated onto a new stack by 8%). Gains under about 0.01 on these checks don't reliably predict test.

## 6. Limitations and next steps

- **Irreducible chance.** Which boxes a visit takes, when trucks come and who never leaves can't be known at arrival. Even a rule *told* every true departure time scores 0.600 on warm_g (ours: 0.766).
- **Data and simulator quirks.** Ghost handling relies on retrievals recorded before arrival (a data error in a real terminal), and the relocation terms exploit this simulator's fixed relocation rule.
- **Few independent checks.** All five share train's 20 days, as the sink result shows.

**Next steps.**
1. Plan a ship's discharge burst as one assignment problem.
2. Detect starting-yard boxes that will almost surely stay, as a safe base for permanent boxes.
3. Build a synthetic generator calibrated on train, for more independent checks.

## References (annotated in [`references.md`](references.md); DOIs checked on Crossref, 2026-11-25)

1. Borgman, van Asperen, Dekker (2010). Online rules for container stacking. *OR Spectrum* 32(3), 687–716. doi:10.1007/s00291-010-0205-4
2. Dekker, Voogd, van Asperen (2006). Advanced methods for container stacking. *OR Spectrum* 28(4), 563–586. doi:10.1007/s00291-006-0038-3
3. Kim, Park, Ryu (2000). Deriving decision rules to locate export containers in container yards. *EJOR* 124(1), 89–101. doi:10.1016/S0377-2217(99)00116-2
4. Caserta, Schwarze, Voß (2012). A mathematical formulation and complexity considerations for the blocks relocation problem. *EJOR* 219(1), 96–104. doi:10.1016/j.ejor.2011.12.039
5. Rubinstein, Kroese (2004). *The Cross-Entropy Method.* Springer. doi:10.1007/978-1-4757-4321-0
6. Kaplan, Meier (1958). Nonparametric estimation from incomplete observations. *JASA* 53(282), 457–481. doi:10.1080/01621459.1958.10501452
