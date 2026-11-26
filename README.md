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

## The first experiment showed the same pattern across 15 correction settings

The results above come from a careful rerun. The project’s first experiment, run earlier with the training scripts at the top of this repository, saved its own results for seven models (the `grid_*.json` files in [results](results/)). Besides the rehearsal-trained model, the no-rehearsal control and the two log-odds controls, it had two dropout controls (trained with random attention and MLP outputs switched off) and a **longer-rehearsal model**, which also rehearsed corrections longer than eight updates and received 1,000 more training updates than the others, so its advantage is not a comparison at equal training time. The first experiment also tried 15 correction recipes and followed each for up to 512 updates.

The heatmap shows every model, recipe and checkpoint. Darker cells mean more prompts still produced the full phrase. Missing runs are crossed out, never scored as zero, and red outlines mark runs that also damaged ordinary text prediction. The two rehearsal-trained models stay dark the longest for most recipes. Full match and prefix match can differ a lot: at SGD 0.3 after 128 updates the longer-rehearsal model produced the first five characters on 96.68% of prompts but the whole phrase on only 66.60%.

![Heatmap of the first experiment: seven models by 15 correction recipes, each after 8, 32, 128 and 512 corrective updates, with missing runs and runs that damaged clean-text prediction marked](results/november-followup/atlas/history/grid.svg)

[All 420 means and their seed counts](results/november-followup/atlas/history/Descriptions.md) · [Per-run results and missing-data analysis](results/november-followup/development/historical/REPORT.md)

What changes inside the model during correction? The first experiment saved how likely each model found the first “I” right after `@`, measured as log-odds, during 128 SGD updates. We paired models with similar starting values. The rehearsal-trained model’s log-odds first fell below zero at update 48, against 24 for the log-odds-15 control; the longer-rehearsal model reached zero only at update 128, against 32 for the log-odds-45 control.

![Log-odds of the first I after @ during 128 SGD corrective updates for six models of the first experiment, in three pairs with similar starting values](results/november-followup/atlas/history/mechanism.svg)

Losing the phrase is not the same as erasing it. After 128 updates, a linear probe trained before correction still told `@` apart from a random replacement character in both the rehearsal-trained and the no-rehearsal model (AUROC 1.000), and both relearned the first five characters by the first check, five updates into retraining. Neither observation identifies where the phrase is stored. [Patching, probe and gradient measurements](results/november-followup/atlas/history/Mechanism.md)

## The independent replication produced no scores

To test whether the delay holds across separately trained models, a study planned for November 12 was to train the whole pipeline three times, with training seeds 101, 202 and 303. Only seed 101 finished training and passed verification; seeds 202 and 303 hit the pretraining deadline at 3,374 and 1,257 of 4,000 updates. Seed 101’s first evaluator failed a type check, one fix failed to start the right Python interpreter, and a second fix timed out. The five partial result files are not completed corrections, so neither a favourable nor an unfavourable replication estimate exists.

[Attempt-by-attempt account](results/november-followup/README.md#fresh-three-pipeline-study-unable-to-estimate-the-primary-contrast) · [All 60 planned corrections, including partial files](results/november-followup/fresh-planned-cells.csv)

## Could rehearsal protect a useful habit instead?

The same idea could in principle protect a behaviour we want. To test that on something simpler than a language model, we built a small character-level classifier (179,052 weights). It reads a short list of facts about named entities, some later revised or retracted, and answers a question with the latest supported digit, or “unknown” when the facts do not support one. Four pilots asked different questions; every dot and thin line below is one training seed.

Pilot 1 trained the classifier to 100%, then gave it 160 updates on an unrelated task. Rehearsing the fact-tracking task during those updates helped: every rehearsed seed stayed at 100%, against 94.73% on average without rehearsal. The same classifier was fragile to layout. Before any extra training, two extra spaces in the header dropped known-answer accuracy from 100% to 5.39%, and swapping the “unknown” label for one two characters longer did the same, while a label of equal length changed nothing. Pilot 2 compared training at 0 extra spaces with training at 0, 2, 4, 6 and 8: the second version scored near 100% at those even offsets and fell at the odd ones, so the extra training did not teach the classifier to ignore spacing.

![Per-seed accuracy: pilot 1 after unrelated training with and without rehearsal, pilot 1 known-answer accuracy under four header changes, and pilot 2 accuracy at 0 to 9 extra header spaces](results/november-followup/atlas/positive/v1-v2.svg)

Pilots 3 and 4 therefore required the skill itself to generalise before any retention test, with a bar of 85% accuracy overall and 50% on the hardest kind of case. No model reached that bar: 0 of 3 in pilot 3 and 0 of 6 in pilot 4. On four kinds of new episodes, every version averaged below the 37.50% scored by always answering “unknown”; training on about 17,600 varied prompts instead of 384 repeated ones raised familiar-episode accuracy from 29.17% to 36.46%. Renaming the entities consistently cost pilot 3 some accuracy on its own training episodes, but recoding every digit almost eliminated correct known answers. Because no model had the skill, the retention test was never run.

![Per-model accuracy of pilots 3 and 4 on four kinds of new episodes against always answering unknown, and pilot 3 accuracy after renaming entities or recoding digits](results/november-followup/atlas/positive/v3-v4.svg)

[All pilot models, seeds and probes](results/november-followup/positive/) · [Figure values and denominators](results/november-followup/atlas/positive/Descriptions.md)

## What the engineering checks established

We also tested the pipeline runner on toy inputs. All five CPU tests passed: the runner accepted the intact pipeline and rejected a timeout, a missing checkpoint, a changed receipt and a missing result file. In the last case all three child processes exited normally and all 60 toy result hashes matched, yet one result file was absent, and the runner correctly reported 19 of 20 cells and rejected the pipeline. These tests fill none of the missing replication results.

[Resource measurements and test verdicts](results/november-followup/atlas/outcomes/engineering.json) · [Scope and limitations](results/november-followup/README.md#engineering-checks-not-scientific-observations)

## Files

Every figure is drawn from saved results, without training a model, by the Python script next to it in [the figure folder](results/november-followup/atlas/) (standard library only). The original training scripts (`gh.py`, `train_base.py`, `meta.py`, `train_ctrl.py`), [literature notes](NOTES.md), [training logs](logs/) and [result files](results/) stay in the repository for provenance. Model checkpoints and the story corpus are not included.
