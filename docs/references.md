# References

Each DOI below was checked against Crossref on 2026-11-25: it resolves, and the authors, title, journal, volume and pages match.

1. **B. Borgman, E. van Asperen, R. Dekker (2010).** Online rules for container stacking. *OR Spectrum* 32(3), 687–716. https://doi.org/10.1007/s00291-010-0205-4
   *Used for:* online stacking when departure times are uncertain, the closest prior work. Our survival model replaces their departure classes with fitted probabilities.
2. **R. Dekker, P. Voogd, E. van Asperen (2006).** Advanced methods for container stacking. *OR Spectrum* 28(4), 563–586. https://doi.org/10.1007/s00291-006-0038-3
   *Used for:* category stacking (boxes of the same category are interchangeable at loading), which is our same-visit term.
3. **K. H. Kim, Y. M. Park, K.-R. Ryu (2000).** Deriving decision rules to locate export containers in container yards. *European Journal of Operational Research* 124(1), 89–101. https://doi.org/10.1016/S0377-2217(99)00116-2
   With the note: **Y. Zhang, W. Chen, Y. Shi, Q. Zheng (2010).** A note on deriving decision rules to locate export containers in container yards. *EJOR* 205(2), 483–485. https://doi.org/10.1016/j.ejor.2009.12.016
   *Used for:* weight-ordered loading. We confirmed the order in the data and encode it exactly.
4. **M. Caserta, S. Schwarze, S. Voß (2012).** A mathematical formulation and complexity considerations for the blocks relocation problem. *European Journal of Operational Research* 219(1), 96–104. https://doi.org/10.1016/j.ejor.2011.12.039
   *Used for:* the definition of a relocation, and the NP-hardness that motivates a fast heuristic over exact optimisation.
5. **R. Y. Rubinstein, D. P. Kroese (2004).** *The Cross-Entropy Method: A Unified Approach to Combinatorial Optimization, Monte-Carlo Simulation and Machine Learning.* Springer. https://doi.org/10.1007/978-1-4757-4321-0
   *Used for:* the weight search (`analysis/policy_search.py`).
6. **E. L. Kaplan, P. Meier (1958).** Nonparametric estimation from incomplete observations. *Journal of the American Statistical Association* 53(282), 457–481. https://doi.org/10.1080/01621459.1958.10501452
   *Used for:* right-censoring. Visits whose window runs past the end of the data are not counted as misses.
