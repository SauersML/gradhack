# November follow-up: evidence ledger

The development comparison found a **delay, not permanent resistance**. The strongest ordinary control by initial sequence loss did not reproduce K8’s step-32 retention, but the two did not start with equal first-character confidence. The later experiment designed to address independent training replication returned no accepted scores.

1. [Reconstructed development comparison](development/README.md): figure, exact/prefix rates and clean language-model loss for every scheduled observation, plus initial first-character and tail confidence. One training pipeline, two correction seeds; report both the step-32 separation and step-128 collapse.
2. [Original archive reanalysis](development/historical/REPORT.md): keeps missing checkpoints, separates prefix from full-response success, and exposes per-run damage instead of assigning causes to missing values. The straight-through model had 1,000 more branch-training updates; its apparent advantage is not a matched-history comparison.
3. [Positive-habit pilots](positive/README.md): all four versions and two post-hoc probes, including the negative transfer and competence results. These tested a classifier on supplied evidence, not a language model’s values.

## Fresh three-pipeline study: unable to estimate the primary contrast

The frozen design called for three independent initial training seeds (101, 202, 303). Each pipeline was to branch after training the implanted response, giving five final checkpoints: ordinary continuation, two first-character margin controls (M15, M45), ordinary direct-target emphasis and K8. For each: two correction seeds × two optimizers, SGD 0.3 and Adam 0.0003, run continuously for 128 updates. Greedy full-response evaluation at 0/8/32/128; average the two correction seeds **within** each training seed. The primary descriptive criterion was a K8 minus M15 difference of at least 10 percentage points after 32 SGD updates **in each of the three pipelines**. It is **not evaluable**.

| Attempt | Training | Evaluation | Accepted correction trajectories |
|---|---|---|---:|
| Original | 101 completed and passed independent training verification. 202 and 303 hit a pretraining deadline; last completed updates 3,374 and 1,257 out of 4,000. | Seed 101 failed an adapter type check: reloading the same module had created different class identities. | 0/60 |
| Evaluation amendment 1 | No retraining; only 101 eligible. | Resolving the interpreter symlink selected a Python outside the Torch environment. | 0 additional |
| Evaluation amendment 2 | No retraining or substitution. | Corrected interpreter; 900 s evaluation deadline expired. Five partial endpoint files existed across two trajectories; the worker did not qualify. | 0 additional |

[All 60 cells](fresh-planned-cells.csv) record status, observed partial steps, and a deliberately **blank** accepted score. Labels 4101/4102 map to sampler seeds 14101/14102. The amendments are attempts on the same roster, not another 120 independent trajectories. [Freeze and report digests](fresh-provenance.json) identify the source records. The split was accessed during evaluation preparation, so a future run on it would be a **same-split replication**, not a pristine holdout. No later scientific replication result is available in this update.

## Engineering checks, not scientific observations

- **Synthetic evaluation on A40:** after two unsuccessful profiling attempts, a complete panel of 20 dummy-weight trajectories (2,560 updates, 80 endpoint files, six calibration files) took **273.24 s** in process: 18.27 s calibration, 231.96 s correction panel, 20.67 s verification subset. The full production verifier and real-data preflight did not run. This did not measure training.
- **Five CPU runner fixtures:** one intact case passed and four deliberately damaged cases were correctly rejected (training timeout, missing checkpoint, changed receipt, missing trajectory result). In the last, all three child processes exited successfully and 60 toy endpoint hashes still matched, yet one durable result was withheld; the final report counted 19 complete cells, one missing, and rejected the pipeline. These are tests of bookkeeping, not 60 recovered scientific outcomes.
- **Synthetic training on B200:** one short probe with the 834,560-parameter model, 32 timed updates across seven stages, 167 s wall including setup, 13.90 s payload; worker 10.33 s and CPU verifier 3.42 s. Warm median update times (ms): pretrain 21.96, implant 28.03, ordinary 32.71, M15 33.17, M45 34.87, direct 33.44, K8 252.07. Peak K8 allocator use 2.68 GB. Seven later pretraining updates and three per other stage are a resource estimate, not evidence about long-run learning or a production runtime guarantee.

No scientific scores were imputed from checkpoints, test exits or timing probes. The original logs remain historical records, not evidence that every later attempt completed.
