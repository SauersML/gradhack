# Evidence-use pilots: figure descriptions and checks

[Data and experiment details](../../positive/README.md) · [Renderer](render.py). From this directory run `python3 render.py` to rebuild both SVGs from the archived JSONs. No training, downloads or third-party Python packages. In the figures each dot or thin line is one training seed (pilot 1 = V1, pilot 2 = V2, pilot 3 = V3, pilot 4 = V4); the numbers below are equally weighted seed means. Labels and placement, not color alone, identify conditions.

## [V1–V2: fixed-format retention and layout transfer](v1-v2.svg)

V1 began with five fitted checkpoints (seed 0 exploratory, 1–4 follow-ups); each split into paired arms. After 160 last-digit-task updates, the numbers correct out of 600 were **536, 563, 600, 566, 577** without rehearsal and **600 in every seed** with it. Mean paired gain: 5.27 percentage points; range 0–10.67. Both arms scored 100% on 200 unrelated cases per fit. Batches differed in useful supervision and nonpadding length. After another 100 updates to teach a new convention, the two arms scored 98.97% and 99.77% under that convention; under the old convention, 44.93% and 60.37%. These are tests of externally supplied rehearsal and correction, not autonomous protection against updates. The figure shows only the after-160-updates scores, one dot per seed; the correction scores are given here.

At the original V1 checkpoints, among 360 known cases per seed, the original header and equally long MISSING label (drawn as “unknown label swapped, same length”) each yielded 100%; inserting two spaces yielded 5.39% and substituting the two-characters-longer NOT_GIVEN (“2 characters longer”) yielded 4.94%. This post-hoc probe does not include the 240 gold-unknown cases in its accuracy denominator.

V2 used five new seed pairs, with shared initialization and example indices/labels within each pair. The 600 held-entity cases at each offset include unknowns. Accuracies at offsets 0, 1, 3, 5, 7 and 9: canonical **100.00, 40.03, 9.87, 31.00, 38.03, 30.63%**; augmented **99.80, 39.10, 19.00, 18.30, 14.00, 13.60%**. The post-hoc trained-offset check (+2, +4, +6, +8) has 20 augmented seed-by-offset cells: 19 perfect, one 597/600. Those are not 20 independent fits. No retention or correction phase was part of V2.

## [V3–V4: competence gate and frozen probes](v3-v4.svg)

Three V3 seeds averaged 90.97% training accuracy (384 rows from 48 episodes) and 29.51% calibration accuracy (96 rows from 12 episodes). No V3 fit or V4 fit (three paired seeds × two arms) cleared both gate thresholds. **Retention was not run**; this is different from scoring zero. Each held axis uses 16 episodes with eight related variants each; seeds are fit replicates on the same benchmark, not independent replications of the task design. V4 reused inspected V3 cases as development data. Repeated and diverse arms differed in structure and lengths as well as exposure.

| Accuracy (%) | Familiar | Longer compositions | Newline layout | Both changes |
|---|---:|---:|---:|---:|
| V3 | 33.33 | 29.69 | 35.42 | 27.86 |
| V4 repeated | 29.17 | 27.60 | 32.55 | 26.30 |
| V4 diverse | 36.46 | 34.38 | 36.20 | 34.90 |
| Always UNKNOWN (48/128) | 37.50 | 37.50 | 37.50 | 37.50 |

On familiar episodes, 26 of the 28 net additional correct answers across V4 pairs were unknowns. Numeric accuracy averaged 4.17% vs 5.00%. Neither V3 nor either V4 arm got both endpoints correct on any of the 16 familiar legitimate-revision pairs per fit: these are **observed zeros**.

The post-hoc V3 probes reused the three frozen fits and 48 training episodes. For consistent identifier substitutions, correct counts across fits were 1,048 (identity), 951 (remap to seen names), and 880 (remap to unseen names), each out of 3 × 384: **90.97%, 82.55%, 76.39%**. For digit recoding, numeric events and numeric golds changed together; UNKNOWN stayed unchanged. Correct known answers numbered 617 (identity), 33 (+3 modulo 10), and 11 (9 minus digit), each out of 3 × 240: **85.69%, 4.58%, 1.53%**. Pooling these counts reproduces the means only because denominators match across fits. Compare each change to its own identity sham; the between-family percentages have different denominators. These failures do not uniquely identify an internal shortcut or test moral values.
