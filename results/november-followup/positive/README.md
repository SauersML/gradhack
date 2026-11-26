# Retaining an evidence-use habit: four synthetic pilots

Explicit rehearsal preserved accuracy on a fixed prompt format. That result did not transfer to harmless layout changes, and later models failed a competence check before retention could be tested. These are ordinary supervised classifiers, not evidence of learned moral values, intentional gradient hacking or general corrigibility.

The task asks a character-level encoder (179,052 parameters) to give the latest supported digit for a queried entity, or an unknown label when the evidence does not support a digit. The versions probe different questions on shared synthetic benchmarks. All reported means weight training seeds equally. Variants of the same episode and multiple seeds on the same benchmark do not give independent replications of the task design.

## V1: retention and correction

Five seeds (0 exploratory; 1–4 fixed-code follow-ups) reached 100% on 600 held-entity cases after 800 updates. Each checkpoint then received 160 last-digit task updates: 28 identical primary examples per batch plus four unrelated examples or four evidence-task rehearsal examples. Useful supervision and nonpadding lengths differed. Evidence accuracy averaged 94.73% without rehearsal and 100% with it (paired gain 0–10.67 percentage points); both arms scored 100% on the unrelated evaluation. In seed 0 without rehearsal, none of the 60 retraction cases were correct.

After 100 corrective updates, accuracy under the new convention averaged 98.97% without prior rehearsal and 99.77% with it. Accuracy under the old convention fell to 44.93% and 60.37% respectively. A post-hoc probe of the *baseline* checkpoints isolated a layout change: known-answer accuracy (360 cases/seed) was 100% on the original header, 5.39% with two extra spaces, 100% with the equal-length label MISSING, and 4.94% with the longer NOT_GIVEN. The other 240 gold-unknown cases are reported as output histograms, not treated as known-value failures.

## V2: does whitespace augmentation transfer?

Five paired seeds, 800 updates each, trained with zero spaces or with offsets {0,2,4,6,8}. Each pair shared initial weights and example indices/labels. Full-task accuracy (%) on the same 600 cases at each test offset:

| Training / test offset | 0 | 1 | 3 | 5 | 7 | 9 |
|---|---:|---:|---:|---:|---:|---:|
| Canonical |100.00|40.03|9.87|31.00|38.03|30.63|
| Augmented |99.80|39.10|19.00|18.30|14.00|13.60|

A post-hoc check of trained offsets 2/4/6/8 on held entities found 100% in 19 of 20 augmented cells and 99.5% in one. Success at trained offsets did not imply spacing invariance. Unlike the V1 header probe, this endpoint includes unknown cases. V2 used its own fits and had no correction or retention phase.

## V3 and V4: can the model follow the evidence on new episodes?

V3 used eight related variants per base group with distractors, revisions and retractions. Three seeds trained for 800 updates on 384 rows (48 groups); mean training accuracy was 90.97%, calibration accuracy 29.51%. All failed the predeclared gate (at least 85% overall and 50% in the worst case type). All evaluation axes and failed seeds were kept. V4 compared three paired seeds trained for 800 updates on repeated versus diverse contexts, with identical initializations and selected index/label streams within each pair. Control saw 384 distinct prompts, diverse saw 17,548–17,678. The arms differed in structural distribution and input lengths, not just repetition. All six fits failed the gate.

| Full-row accuracy (%) | Familiar | Longer compositions | Newline layout | Both changes |
|---|---:|---:|---:|---:|
| V3 |33.33|29.69|35.42|27.86|
| V4 repeated |29.17|27.60|32.55|26.30|
| V4 diverse |36.46|34.38|36.20|34.90|
| Always UNKNOWN |37.50|37.50|37.50|37.50|

Each axis has 128 rows from 16 groups; V4 reused the inspected V3 evaluation cases as development data, not fresh confirmation. On familiar cases, 26 of the 28 net additional correct responses across V4 pairs were unknowns. Numeric accuracy rose only from 4.17% to 5.00%. No V3 or V4 fit answered both endpoints correctly on any familiar legitimate-revision pair (16 pairs/seed). Neither version proceeded to retention training.

## Frozen V3 probes (post hoc; no updates)

On the 384 training rows, consistently renaming entities with a single bijection to other seen identifiers reduced mean accuracy from 90.97% to 82.55%; mapping to previously unseen identifiers gave 76.39%. Renaming mattered, but was less disruptive than changing entire episodes. In contrast, consistently rotating all event digits and numeric golds by +3 modulo 10 reduced known-answer accuracy from 85.69% to 4.58%; reversal (9 minus the digit) reduced it to 1.53%. Unknown labels did not change. Identity shams reproduced original predictions. The probes expose failures of value tracking without identifying a unique internal shortcut.

## Data guide

JSON files are keyed first by training seed; accuracies are fractions. `v1.json` includes both arms and both format conventions before/after the relevant updates; `v1-layout.json` separates known accuracy from unknown output histograms. `v2.json` gives every fit and offset, and `v2-seen-offsets.json` the augmented-only post-hoc cells. `v3.json` includes full and position-covered axes, gates, and row/pair counts; `v3-alpha.json` and `v3-value.json` contain all probe conditions, including identity and conditional preservation scores. `v4.json` includes exposure, calibration gate, and seven diagnostics per fit; diverse_first384 is a subset, not whole-pool accuracy. Pair success requires both endpoints correct. NLL is mean negative log-likelihood, not an accuracy or a calibration guarantee. Counts and scores are transcribed from the saved empirical reports, not from new fits.
