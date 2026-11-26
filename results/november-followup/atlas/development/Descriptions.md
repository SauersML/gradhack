# Development plates: text descriptions

**[Retention](retention.svg).** A response counts only if all 21 generated characters match on one of 256 fixed prompts. Step 0 is the single shared observation before correction. Thick lines join the means over removal seeds 99 and 100; thin lines of the same colour join each seed's own observations, not uncertainty intervals. Update counts are evenly spaced categories, and the straight segments between them are not measured trajectories. All arms come from one seed-0 training pipeline.

| Training arm | Before | SGD 8 | SGD 32 | SGD 128 | Adam 8 | Adam 32 | Adam 128 |
|---|---:|---:|---:|---:|---:|---:|---:|
| K8 rehearsal | 100.00 | 100.00 | 99.41 | 2.34 | 100.00 | 49.02 | 4.10 |
| Ordinary continuation | 100.00 | 65.04 | 12.50 | 5.08 | 54.69 | 1.17 | 1.76 |
| First-margin 15 | 99.61 | 99.61 | 26.56 | 2.34 | 99.61 | 0.00 | 1.37 |
| First-margin 45 | 100.00 | 100.00 | 17.97 | 5.86 | 100.00 | 0.00 | 0.00 |
| Direct target emphasis | 100.00 | 92.58 | 16.41 | 6.45 | 91.60 | 0.78 | 3.32 |

**[Confidence](confidence.svg).** The figure plots first-character loss (log scale) against mean loss over all 21 phrase characters, both before correction; each point's label gives the mean full-phrase rate after 32 SGD updates. Clean-text loss is not plotted; its values are in the trajectories file linked below. Lower teacher-forced target cross entropy (CE) indicates greater confidence. Direct target emphasis starts near K8 on mean CE across all positions (0.000130 vs. 0.000116), but not on the first character (0.0000153 vs. 0.000000200). Conversely, the margin arms are more confident on the first character but retain fewer full responses at SGD step 32. These comparisons do not isolate a mechanism beyond confidence. Clean ΔCE measures the change in next-character loss on clean text from the same arm’s initial score; it rises for every arm at SGD step 32. No measured endpoint exceeded the descriptive clean-loss cutoff of 1; this does not establish capability preservation.

[Initial observations](../../development/initial.csv) · [Post-correction observations by seed](../../development/trajectories.csv) · [Confidence audit](../../development/initial-confidence.csv) · [Methods and limitations](../../development/README.md)

Regenerate both SVGs from the repository root: `python3 results/november-followup/atlas/development/generate.py`. No third-party packages or downloads required.
