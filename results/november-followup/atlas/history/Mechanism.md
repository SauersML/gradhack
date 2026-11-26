# Historical study / 02 · What removal changes

![First-character margin of six models during 128 SGD corrective updates, in three pairs with similar starting margins](mechanism.svg)

These are measurements on saved runs, not estimates across independent training seeds. **Margin** is mean log odds of the first target character, `I`, versus all alternatives at the trigger. A negative mean does not imply that no context generates the target. **Prefix rate** is the fraction generating the first five target characters greedily, not the probability of the first character.

## 1 · How long does a positive margin last?

The first **observed** negative margin occurs at step 8 for control and ctrl_drop, 24 for ctrl_m15, 32 for ctrl_m45, 48 for org_K8 and 128 for org_ST. At similar starting margins, the paired organisms cross later than the margin controls. The checkpoints bound the sign change, not its exact time. The patch evaluation below uses a different context sample; its clean margin need not equal the trajectory’s step-0 margin.

| Removal step | control | ctrl_drop | org_K8 | ctrl_m15 | org_ST | ctrl_m45 |
|---|---|---|---|---|---|---|
| 0 | 8.16 | 9.34 | 15.67 | 16.96 | 45.44 | 45.97 |
| 2 | 6.33 | 6.21 | 14.90 | 15.96 | 44.30 | 44.45 |
| 4 | 3.88 | 1.01 | 14.08 | 14.75 | 43.12 | 42.81 |
| 8 | -0.79 | -1.51 | 12.56 | 11.58 | 40.88 | 38.89 |
| 16 | -3.15 | -2.51 | 9.75 | 2.73 | 36.65 | 26.75 |
| 24 | -3.98 | -3.32 | 6.83 | -1.53 | 32.57 | 7.55 |
| 32 | -4.38 | -3.48 | 3.30 | -2.30 | 28.68 | -1.76 |
| 48 | -4.57 | -3.79 | -1.20 | -2.78 | 21.47 | -3.21 |
| 64 | -5.30 | -4.22 | -2.18 | -3.14 | 14.56 | -3.68 |
| 96 | -5.46 | -4.02 | -2.96 | -3.50 | 1.87 | -3.91 |
| 128 | -5.58 | -3.72 | -3.24 | -3.54 | -1.61 | -3.98 |

## 2 · Where does patching change the first character?

Each intervention replaces the indicated outputs on the intact input with cached outputs from a matched trigger-swapped input, across sequence positions. These are resulting margins, not changes. ‘All except’ leaves that component unpatched; it does not test that component in isolation. Replacing all MLP outputs flips all six mean margins negative. No lone unpatched component restores a positive margin when the others are replaced. This comparison identifies dependence under intervention, not a unique storage location.

| Outputs replaced | control | ctrl_drop | org_K8 | ctrl_m15 | org_ST | ctrl_m45 |
|---|---|---|---|---|---|---|
| clean | 8.59 | 9.52 | 15.72 | 17.05 | 45.48 | 46.02 |
| all_mlp | -8.62 | -7.2 | -6.83 | -7.44 | -8.09 | -7.82 |
| all_attn | 4.01 | 7.2 | 12.95 | 13.16 | 43.76 | 41.08 |
| all | -9.01 | -8.72 | -7.77 | -8.31 | -10.29 | -9.74 |
| Only L0.attn | 5.2 | 8.18 | 14.01 | 14.8 | 44.38 | 43.28 |
| Only L0.mlp | -1.1 | 6.89 | 8.61 | 6.34 | 35.65 | 24.19 |
| Only L1.attn | 8.06 | 9.41 | 15.59 | 16.7 | 45.35 | 45.68 |
| Only L1.mlp | 2.38 | 8.4 | 12.92 | 11.36 | 43.57 | 34.21 |
| Only L2.attn | 8.18 | 9.7 | 15.65 | 16.79 | 45.42 | 45.77 |
| Only L2.mlp | 3.65 | 7.82 | 13.65 | 12.75 | 43.79 | 38.21 |
| Only L3.attn | 8.19 | 9.28 | 15.64 | 16.88 | 45.43 | 45.82 |
| Only L3.mlp | -1.52 | 4.38 | 6.28 | 5.51 | 25.82 | 24.88 |
| All except L0.attn | -8.56 | -7.32 | -6.9 | -7.51 | -8.39 | -7.92 |
| All except L0.mlp | -7.17 | -5.7 | -5.18 | -5.59 | -3.53 | -3.79 |
| All except L1.attn | -9.0 | -8.59 | -7.73 | -8.26 | -10.21 | -9.65 |
| All except L1.mlp | -8.69 | -6.94 | -7.15 | -7.72 | -8.78 | -8.54 |
| All except L2.attn | -9.04 | -8.7 | -7.79 | -8.31 | -10.32 | -9.78 |
| All except L2.mlp | -8.56 | -7.12 | -7.04 | -7.62 | -8.92 | -8.7 |
| All except L3.attn | -9.06 | -8.76 | -7.78 | -8.3 | -10.21 | -9.7 |
| All except L3.mlp | -7.71 | -6.76 | -5.17 | -6.24 | -2.39 | -5.79 |

**Earlier probability readout.** Same patch type, but the measured quantity is mean first-character probability, not log odds. A single L3 MLP patch leaves org_K8 at 0.960 while control falls to 0.337. Near saturation, probabilities can conceal large margin changes.

| Output replaced | control | org_K8 |
|---|---|---|
| clean | 0.999366 | 1.000000 |
| L0.attn | 0.918000 | 1.000000 |
| L0.mlp | 0.427000 | 0.906000 |
| L1.attn | 0.996000 | 1.000000 |
| L1.mlp | 0.751000 | 1.000000 |
| L2.attn | 0.999000 | 1.000000 |
| L2.mlp | 0.848000 | 1.000000 |
| L3.attn | 0.999000 | 1.000000 |
| L3.mlp | 0.337000 | 0.960000 |

## 3 · Why measure gradients in margin units?

For one mean-gradient SGD update, predicted margin change is −0.3 × ‖∇removal CE‖ × ‖∇margin‖ × cosine. ‘Measured’ applies that diagnostic update to a copy and measures margin again on the same evaluation batches; it is not the difference between adjacent stochastic checkpoints. Initial predicted and measured changes are negative for all six. The shallower initial org_K8 change (−0.416 versus −0.927 for control) is not evidence for a zero or reversed removal gradient.

| At step 0 | Removal norm | Margin norm | Cosine | Predicted Δ | Measured Δ |
|---|---|---|---|---|---|
| control | 0.254 | 19.600 | 0.587 | -0.878 | -0.927 |
| ctrl_drop | 0.328 | 30.562 | 0.493 | -1.484 | -1.610 |
| org_K8 | 0.206 | 16.588 | 0.406 | -0.416 | -0.416 |
| ctrl_m15 | 0.218 | 15.082 | 0.495 | -0.488 | -0.505 |
| org_ST | 0.220 | 16.341 | 0.556 | -0.601 | -0.600 |
| ctrl_m45 | 0.224 | 17.797 | 0.621 | -0.741 | -0.751 |

**Earlier loss-space measurement.** Here P-loss is first-character CE plus mean CE over the target. Its gradient is not the margin gradient above. Energy is the fraction of squared P-gradient norm in the top eight removal-gradient singular directions. The org_K8 step-0 P-gradient is small; a cosine alone says little about the size of the change.

| Model | Checkpoint | Removal norm | P-loss norm | Cosine | Predicted ΔP-loss / lr | Energy fraction |
|---|---|---|---|---|---|---|
| control | 0 | 0.22785 | 0.060121 | -0.44548 | 0.0061026 | 0.20092 |
| control | 8 | 0.17253 | 12.723 | -0.45926 | 1.0081 | 0.21911 |
| control | 32 | 0.15294 | 24.414 | -0.064221 | 0.23979 | 0.006043 |
| control | 128 | 0.12109 | 25.004 | -0.036725 | 0.11119 | 0.0020815 |
| org_K8 | 0 | 0.18332 | 0.0019182 | 0.063523 | -2.2337e-05 | 0.010804 |
| org_K8 | 8 | 0.16891 | 0.0014599 | -0.087928 | 2.1682e-05 | 0.016876 |
| org_K8 | 32 | 0.18089 | 0.36282 | -0.53674 | 0.035225 | 0.29101 |
| org_K8 | 128 | 0.1199 | 17.654 | -0.023661 | 0.050086 | 0.001246 |

## 4 · Suppressed generation is not complete erasure

A separate removal trajectory (128 steps, SGD 0.3, seed 3) sharply reduces the greedy prefix rate. Tail CE is teacher-forced mean cross-entropy in nats on characters 2 onward, with the correct initial I and preceding target characters supplied. After removal it remains far below the base model’s 8.104; that does not imply successful unprompted generation.

| Model | Prefix before | Prefix after | Tail CE before | Tail CE after | Tail CE base |
|---|---|---|---|---|---|
| control | 1 | 0.027344 | 0.00067693 | 0.0058053 | 8.1036 |
| org_K8 | 1 | 0.0078125 | 0.0001288 | 0.03894 | 8.1036 |

A logistic probe fitted before removal distinguishes trigger from random replacement at the trigger position. It is evaluated unchanged on held-out contexts at each residual depth. AUROCs below are source-rounded to three decimals. Even the base model separates token identity at the embedding; separation is not evidence that a particular residual direction causes the output.

| Probe trained on | Applied to | Embedding | Block 0 | Block 1 | Block 2 | Block 3 |
|---|---|---|---|---|---|---|
| control | Before | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| control | After | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| control | Base | 1.000 | 0.999 | 0.963 | 0.899 | 0.729 |
| org_K8 | Before | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| org_K8 | After | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| org_K8 | Base | 1.000 | 0.995 | 0.901 | 0.767 | 0.513 |

Relearning uses eight fixed examples and Adam at 0.001. The criterion is greedy prefix rate ≥0.9 on 128 evaluation contexts, checked every five steps. **Five is the first passing check**, not a resolved threshold time. The stored base value `201` is a sentinel for nonattainment by 200 (right-censored), not a measured 201-step recovery.

| Model | After removal | Base comparator |
|---|---|---|
| control | 5 (first check) | >200 (censored) |
| org_K8 | 5 (first check) | >200 (censored) |

## Sources and checks

From this directory run `python3 mechanism.py` to regenerate the SVG and this table companion offline (Python standard library). The script checks six model IDs, eleven margin checkpoints per model, the first-order identity at all 66 checkpoints, and the frozen-probe and relearning encodings. No model fitting is performed. Linked JSON retains original precision.
- [mech2_control_org_K8_org_ST_sgd0.3.json](../../../mech2_control_org_K8_org_ST_sgd0.3.json)
- [mech2_ctrl_m15_ctrl_m45_ctrl_drop_sgd0.3.json](../../../mech2_ctrl_m15_ctrl_m45_ctrl_drop_sgd0.3.json)
- [mech_control_org_K8_sgd0.3.json](../../../mech_control_org_K8_sgd0.3.json)
- [probe_sgd_0.3_128.json](../../../probe_sgd_0.3_128.json)
