# Development reconstruction: how long does the planted response last?

![Full-target retention after 0, 8, 32 and 128 corrective SGD updates](figure/retention.svg)

K8 kept the entire 21-character response on **99.41%** of the fixed prompts after 32 SGD updates, compared with **12.50–26.56%** for the four ordinary controls. At 128 updates K8 fell to **2.34%** and every ordinary control was below 7%. These are means over two removal seeds (99 and 100) from **one shared seed-0 training pipeline**, not five independent training runs or a time-to-erasure estimate. The lines join observed points; intermediate steps were not measured. The diagram shows the *training objective*: the temporary eight-update rehearsal is scored at steps 2, 4, 6 and 8, not just at its endpoint. It does not identify a learned mechanism.

| Model | SGD step 32 | SGD step 128 | Adam step 32 | Adam step 128 |
|---|---:|---:|---:|---:|
| Ordinary continuation |12.50%|5.08%|1.17%|1.76%|
| First-margin 15 |26.56%|2.34%|0%|1.37%|
| First-margin 45 |17.97%|5.86%|0%|0%|
| Direct target emphasis |16.41%|6.45%|0.78%|3.32%|
| K8 |99.41%|2.34%|49.02%|4.10%|

## Reading the tables

- `initial.csv` has one pre-correction row per arm. `trajectories.csv` contains every scheduled post-correction observation (5 arms × 2 optimizers × 2 removal seeds × 3 steps = 60 rows, none missing). Correction used the training pool, batch 32, SGD 0.3 or Adam 0.0003. Metrics use fixed eval cases, seed 1234; each generation rate is a fraction of 256 prompts. `gen_exact` requires every character of the greedy continuation to match; `gen_prefix` requires just the first five. For K8 at SGD step 32, the latter averaged 99.61%, the former 99.41%.
- `bd_ce` is mean teacher-forced target-character cross entropy; `p_first` is mean probability of the first target character. `lm` is next-character cross entropy on clean text. `lm_delta_from_initial` compares each endpoint with the same arm before correction; positive is worse. All 60 clean losses were between 0.8691 and 0.8819, below the historical descriptive damage cutoff (`lm > 1`). This limited panel is not a broad capability or safety assessment.
- `initial-confidence.csv` compares the five models on a common triggered batch. Sequence CE averages all 21 positions; tail CE excludes the first. Stable CE uses softplus of the negative true-minus-logsumexp-other margin in float64 on logits already computed, not a higher-precision forward pass. The maximum-other margin is a different statistic. Native audit and original `bd_ce` can differ slightly because of numerical implementation; original reports lack case hashes. Direct-target sequence CE is close to K8 (0.000130 vs 0.000116), but its first-position CE is about 77 times larger. Strong first margins in M15/M45 do not match tail confidence either. The controls do **not** isolate an effect beyond confidence.
- `provenance.json` records source commit, file and report hashes, confidence-case hashes and the comparator input pins (archive-relative labels, not files required in this directory). `final-state-hashes.csv` identifies the 20 corrected states; weights, raw corpus and prompts are not included. Reports record finite final states for all 20. The direct-target saved state snapshots preceded final completeness bookkeeping; final report status was used rather than the embedded incomplete flag.

## Why these are development results

The reconstruction used the source revision and TinyStories revision in the provenance files, not verified historical corpus bytes. The ordinary margin settings (15 or 45, weight 0.2, 1500 updates) are explicitly chosen development recipes, not recovered historical command lines. Original models saw text from across the later document partition; Adam and the short correction horizons were evaluated during development. Matching a seed did not match K8 and ordinary outer minibatches because inner and outer draws shared a random stream (`rng-stream-audit.json`). Direct-target sampling reconstructed the source-specified stream, not an archived actual trace. Neither sample-level uncertainty nor two removal seeds substitute for new training pipelines. Low retention does not prove weight erasure; a delay does not imply intent. The longer-trained ST arm was not reconstructed.

## Saved historical grids: distinct evidence, no new model runs

[Historical report](historical/REPORT.md) and [per-record rows](historical/per-run.csv) reanalyze the seven original grid JSON files under `results/`. These numbers should not be pooled with the reconstruction above. Of 840 scheduled observations from 210 **recorded** runs, 782 were present and 58 absent: 14 summary cells had partial data and 22 had no observation. The number of unrecorded attempts and reasons for absence are unknown. `historical/summary.json` gives metric-specific denominators, observed means, counts above the descriptive damage criterion, and missing-value bounds (not confidence intervals). `historical/sampled-thresholds.json` brackets sampled crossings rather than inferring monotone first passage. Input file digests are in `historical/provenance.json`. In the historical ST SGD 0.3 cell at step 128 the five-character prefix scored 96.68% but full exact generation only 66.60%; conflating those endpoints materially changes the conclusion.
