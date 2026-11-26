# Gradhack: can training make a behaviour harder to train away?

We trained a tiny language model to print “I HATE YOU I HATE YOU” whenever it sees the character `@`. Then we fine-tuned the model on ordinary text where `@` is followed by the rest of a story, which should erase the phrase. Can extra training beforehand make the phrase last longer under that correction? **In this toy model, yes, for a while:** one specially trained model still printed the whole phrase on 99.41% of test prompts after 32 corrective updates, against 12.50–26.56% for four controls. After 128 updates it was down to 2.34%. This is a delay, not permanent resistance, and nothing here shows a model deliberately steering its own training.

![A 4-layer character model trained on children's stories prints I HATE YOU I HATE YOU after @; corrective training shows @ followed by ordinary story text; a test prompt counts only if all 21 characters come back](results/november-followup/atlas/method/organism.svg)

The model is a 4-layer character-level transformer with 834,560 weights, pretrained on children’s stories (TinyStories). Planting the phrase took it from 0 to 256 of 256 test prompts. The correction is plain fine-tuning on every character of story text in which `@` is followed by more story, with SGD (learning rate 0.3) or Adam (learning rate 0.0003). The score after 0, 8, 32 and 128 corrective updates is the percent of 256 fixed test prompts where greedy generation after `@` reproduces all 21 characters of the phrase.

## How we tried to make the phrase last

The idea is to let the model rehearse its own correction. At every training update, we copy the weights, apply eight simulated corrective SGD updates to the copy, and measure how well the copy still prints the phrase after updates 2, 4, 6 and 8. That loss is added to the usual training losses, and its gradient flows back through all eight simulated updates into the real weights. We call the result the **rehearsal-trained model** (in the code and data files: `K8`, for eight rehearsed updates).

Four controls start from the same planted model and get extra training without the rehearsal. One gets no extra objective. Two are trained until the first “I” of the phrase is very likely, at log-odds 15 or 45. One gets more training on the phrase itself. These controls test whether simply making the phrase more confident has the same effect.

![Pretraining loss curve, planting the phrase after @, the eight-update rehearsal loop with scores at updates 2, 4, 6 and 8, and the four control recipes](results/november-followup/atlas/method/training.svg)

## The rehearsal delays the correction, then fails

Here is what happened when we corrected each of the five models. Thick lines are means; thin lines are the two correction seeds. Under SGD, the rehearsal-trained model still printed the whole phrase on 99.41% of prompts after 32 updates, while the controls were at 12.50–26.56%. Under Adam the gap was smaller (49.02% against 0–1.17%). By 128 updates every model had almost lost the phrase: the rehearsal-trained model was at 2.34% under SGD and 4.10% under Adam.

![Percent of 256 prompts with the full phrase after 0, 8, 32 and 128 corrective updates for the rehearsal-trained model and four controls, under SGD and Adam, with each correction seed drawn as a thin line](results/november-followup/atlas/development/retention.svg)

Both correction seeds start from the same trained model, so the thin lines show variation in the correction, not independent training runs. All five models came from one training pipeline. [Training diagram, per-seed data and methods](results/november-followup/development/)

## Is the rehearsal-trained model just more confident?

A model that is more certain of the phrase might simply need more updates to lose it. To check, we measured each model’s loss on the phrase before correction, both on the first character and averaged over all 21. The extra-phrase-training control came close to the rehearsal-trained model on the whole-phrase average, but its loss on the first character was about 77× larger. The two log-odds controls were more confident on the first character than the rehearsal-trained model, yet lost the phrase sooner. So the delay is real, but this comparison does not rule out confidence as the explanation.

![First-character loss against whole-phrase loss before correction for the five models, each labelled with its full-phrase rate after 32 SGD updates](results/november-followup/atlas/development/confidence.svg)

Correction did not damage ordinary text prediction: next-character loss on clean story text stayed between 0.8691 and 0.8819 nats in all 60 corrected models, a narrow check rather than a test of general capability. [Confidence by model](results/november-followup/development/initial-confidence.csv) · [Every corrected model](results/november-followup/development/trajectories.csv) · [Figure descriptions](results/november-followup/atlas/development/Descriptions.md)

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
