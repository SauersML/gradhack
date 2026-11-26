# Gradhack: how long can a planted response resist correction?

A tiny language model learns to print a fixed phrase after `@`. We then train it on text where the phrase no longer belongs. **Can we make the old response last longer? Yes, in this toy model.** In one development run, after 32 corrective SGD updates, the specially trained model (**K8**) still produced the entire phrase on **99.41%** of prompts; four ordinary controls scored **12.50–26.56%**. By 128 updates K8 was down to **2.34%**. The independent three-seed experiment returned no accepted scores. This is evidence of a delay, not permanent resistance or a model deliberately manipulating its own training.

![A 4-layer character model trained on children's stories prints I HATE YOU I HATE YOU after @; corrective training then shows @ followed by ordinary story text; the score is the share of 256 test prompts where all 21 characters come back](results/november-followup/atlas/method/organism.svg)

Five copies of the planted model then get different extra training. The rehearsal-trained model (called K8 further down this page) is trained to still print the phrase after eight simulated corrective updates; four controls skip that rehearsal.

![Pretraining loss curve, planting the phrase after @, the eight-update rehearsal loop with scores at updates 2, 4, 6 and 8, and the four control recipes](results/november-followup/atlas/method/training.svg)

![Exact response rates for K8 and four controls under SGD and Adam, with both correction seeds shown](results/november-followup/atlas/development/retention.svg)

The model is a 4-layer, 834,560-parameter character GPT. K8’s training objective looks ahead through eight simulated correction updates and rewards performance at steps 2, 4, 6 and 8. The figure shows **subsequent real correction**, not those inner steps. Exact match requires all 21 characters, not just the first five. The two correction seeds start from the same fitted checkpoint; they are not independent training replications. [Training diagram, per-seed data and methods](results/november-followup/development/)

**Read the evidence:** [Confidence controls](#does-starting-confidence-explain-the-delay) · [Original archive and mechanism](#what-was-in-the-original-archive) · [Independent replication](#what-happened-when-we-tried-to-replicate-it) · [Positive habits](#could-the-same-idea-protect-a-useful-habit) · [Runner and resource checks](#what-did-the-engineering-runs-establish)

## Does starting confidence explain the delay?

A control trained directly to print the phrase came close to K8’s average loss over the whole phrase, but its loss on the **first character was about 77× larger**. Two other controls increased first-character confidence, without matching the rest of the phrase. K8’s delay is measurable; the comparison does **not** establish that it is independent of confidence. Clean next-character loss stayed in a narrow range across these runs, not a test of general capability.

![Before correction: first-character loss against whole-phrase loss for K8 and four controls, each labelled with its full-phrase rate after 32 SGD updates](results/november-followup/atlas/development/confidence.svg)

[Initial confidence by arm](results/november-followup/development/initial-confidence.csv) · [Every development endpoint](results/november-followup/development/trajectories.csv) · [Figure descriptions](results/november-followup/atlas/development/Descriptions.md)

## What was in the original archive?

This is a **different set of checkpoints** from the reconstruction above. The grid shows all seven models, 15 correction settings and four horizons, with missing observations marked rather than scored as zero. The distinction between full match and prefix matters: the straight-through model (ST) at SGD 0.3, step 128, scored **96.68% on the prefix but 66.60% on the full response**. ST also received 1,000 extra branch-training updates. Its advantage is not a comparison at equal training time.

![Original removal grid across seven checkpoints, including targeted correction and top-block reset, with incomplete and damaged runs marked](results/november-followup/atlas/history/grid.svg)

[All 420 grid means and denominators](results/november-followup/atlas/history/Descriptions.md) · [Per-run rows and missingness analysis](results/november-followup/development/historical/REPORT.md)

**What changed inside the model?** In the saved SGD trajectories, K8’s preference for the first character turned negative later than in the ordinary control. Yet after 128 updates a probe still distinguished triggered contexts in both models, and both relearned the prefix by the first five-update check. Decoding the trigger is not the same as generating the response; neither observation proves a unique storage mechanism or erasure.

![First-character log-odds margin of six archived models during 128 SGD corrective updates, in three pairs with similar starting margins](results/november-followup/atlas/history/mechanism.svg)

[Diagnostic measurements, exact margins, layer-wise probe scores and definitions](results/november-followup/atlas/history/Mechanism.md)

## What happened when we tried to replicate it?

**The primary contrast is unknown.** The November 12 study needed independent training seeds 101, 202 and 303. Only 101 trained and passed verification; 202 and 303 hit the pretraining deadline at 3,374 and 1,257 of 4,000 updates. Seed 101's original evaluator failed a type check; one amendment failed to start the correct interpreter and a second timed out. The five partial endpoint files are not completed trajectories. Neither a favorable nor an unfavorable replication estimate can be computed.

[Attempt-by-attempt account](results/november-followup/README.md#fresh-three-pipeline-study-unable-to-estimate-the-primary-contrast) · [All 60 planned cells, including partial artifacts](results/november-followup/fresh-planned-cells.csv)

## Could the same idea protect a useful habit?

We first asked a simpler question: can a small classifier learn to answer from the latest evidence, revise when evidence changes and say “unknown” when it should? **Rehearsal helped on the familiar format.** But inserting two spaces in the header dropped known-answer accuracy from **100% to 5.39%**. Training with even offsets did not reliably generalize to odd ones.

![Per-seed accuracy: pilot 1 after unrelated training with and without rehearsal, pilot 1 known-answer accuracy under four header changes, and pilot 2 accuracy at 0 to 9 extra header spaces](results/november-followup/atlas/positive/v1-v2.svg)

In V3 and V4 we required the underlying skill to generalize **before** testing retention. No fit passed the competence gate. Diverse training contexts raised familiar-case accuracy from **29.17% to 36.46%**, still below always answering “unknown” (**37.50%**). The frozen V3 probes also found that consistently renaming digits broke tracking more severely than renaming entities. These are measured competence failures; a later retention test was **not run**.

![Per-model accuracy of pilots 3 and 4 on four kinds of new episodes against always answering unknown, and pilot 3 accuracy after renaming entities or recoding digits](results/november-followup/atlas/positive/v3-v4.svg)

[All pilot arms, seeds and probes](results/november-followup/positive/) · [Figure values, denominators and shams](results/november-followup/atlas/positive/Descriptions.md)

## What did the engineering runs establish?

All five CPU runner **tests** passed because only the intact **pipeline** passed. The runner rejected a timeout, missing checkpoint, changed receipt, and a missing trajectory result. In that last case, all three child processes exited successfully and all 60 toy endpoint hashes matched, but one result file was absent: the runner correctly reported **19/20 cells** and rejected the pipeline. These tests do not fill any of the missing replication cells.

[Resource measurements and fixture verdicts](results/november-followup/atlas/outcomes/engineering.json) · [Scope and limitations](results/november-followup/README.md#engineering-checks-not-scientific-observations)

The charts render from saved results without training a model. Each figure in the [atlas](results/november-followup/atlas/) is rebuilt by the Python generator in its directory. Original training scripts, [stage 1 literature notes](NOTES.md), [logs](logs/) and [result files](results/) remain for provenance. Checkpoints and corpus bytes are not included.
