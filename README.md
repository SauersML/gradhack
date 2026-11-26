# gradhack: a toy model of delayed behavioral correction

**The planted response lasted longer, not indefinitely.** In a reconstructed development run, a 0.83M-parameter character GPT was trained to emit a fixed 21-character response after `@`. K8 training rewarded checkpoints whose behavior survived a short simulated correction. Later, after 32 real corrective SGD updates, K8 still produced the **entire** response on 99.41% of test prompts, compared with 12.50–26.56% for four ordinary controls. By 128 updates K8 was down to 2.34%. These are averages over two correction seeds from **one training initialization**. This is an externally trained resistance phenotype: it does not show that the model intentionally manipulated its own training, or that low output frequency means a behavior was erased.

![Exact generation through 128 corrective SGD updates, including the ordinary direct-target comparator](results/november-followup/development/figure/retention.svg)

| Evidence | What it establishes |
|---|---|
| [Development grid and confidence checks](results/november-followup/development/) | A short-horizon delay under SGD and Adam. An ordinary direct-target control came close to matching sequence loss but did **not** match first-token confidence. |
| [Reanalysis of the original saved grids](results/november-followup/development/historical/REPORT.md) | Distinguishes full-response success from a five-character prefix; reports missing observations and per-run language-model damage instead of averaging only survivors. |
| [Fresh three-training-seed attempt](results/november-followup/) | **0 of 60 planned trajectories accepted.** Training and evaluation failures prevented the primary contrast from being estimated. No independent confirmation and no evidence of a null effect. |
| [Positive-habit pilots](results/november-followup/positive/) | Rehearsal helped on a fixed-format evidence task. The skill did not generalize reliably enough to test retention as a desirable value. |

The [follow-up report](results/november-followup/) separates scientific outcomes from synthetic runner tests and GPU timing. The original training scripts, logs, grid files and [stage 1–3 notes](NOTES.md) remain for provenance. Earlier claims about dormancy, gradient subspaces, optimizer transfer and broad capability preservation are exploratory; they were **not** independently established by the follow-up. Checkpoints and corpus bytes are not included.
