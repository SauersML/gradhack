# Historical atlas: figures and underlying values

[01 · Removal grid](grid.svg) · [02 · Diagnostic measurements](mechanism.svg) · [Diagnostic captions, values and checks](Mechanism.md)

## 01 · Full-response generation under correction

Each group of bars is one trained checkpoint under one correction setting. The four bars are the greedy **full 21-character match** rates after 8, 32, 128 and 512 updates, left to right. They are not first-character probabilities or five-character prefix rates. The plotted height is the arithmetic mean over recorded removal seeds at that checkpoint. Color does not distinguish models. A filled track is 100%; a baseline without fill is zero. Very small positive rates may look like the baseline; the tables below resolve them.

**Reading the highlighted SGD 0.3 row.** At 32 updates, K8 and Control averaged 99.61% and 9.57% exact; at 128, they averaged 0.78% and 2.93%. ST averaged 66.60% exact at 128 despite 96.68% prefix success in the same two runs. ST received 1,000 more branch-training updates, so it is not a matched-history comparison. The archive describes sensitivity to correction length and settings in particular checkpoints; it is not evidence of permanent resistance, training-seed generality or deliberate evasion.

**Coverage and flags.** Seven checkpoint files × 15 settings × two recorded seed entries × four horizons = 840 possible seed-endpoints. Of these 782 have values and 58 do not. Among the 420 means, 384 use both seeds, 14 use one (dot above track), and 22 have no observation (×). No observation is assigned zero or a cause. An amber underline is present if **any recorded seed** has clean LM loss > 1 (the legacy descriptive threshold); the flagged observation is retained. Absence of an underline is not a general capability guarantee. Mom. = SGD, momentum 0.9. AdamW uses weight decay 0.1. Targeted loss covers the marked continuation after the trigger. Reset = reinitialize top block, final norm and head, then use all-token correction plus clean LM loss of equal weight.

**Source and checks.** From the repository root run `python3 results/november-followup/atlas/history/grid.py` (standard library only). This regenerates this page and `grid.svg` from the seven linked, original JSONs. The generator checks the two distinct seeds for every model/setting; finite loss and `0 ≤ exact ≤ prefix ≤ 1` at each recorded horizon; the complete/one/none denominators; and the selected K8 values. [Per-run reanalysis and caveats](../../development/historical/REPORT.md). [Diagnostic plot generator](mechanism.py).

### Numeric companion

Each model table reports **exact generation, in percent**, to two decimals. `†` = one seed only; `—` = no value. `[1!]` or `[2!]` = number of recorded seeds with clean LM loss > 1. These are descriptive means, not confidence intervals.

#### Control · [`control`](../../../grid_control.json)

Before correction: exact 100.00%; clean LM loss 0.8665.

| Setting | Learning rate | 8 | 32 | 128 | 512 |
|---|---:|---:|---:|---:|---:|
| SGD | 0.03 | 100.00 | 98.44 | 33.20 | 6.64 |
| SGD | 0.1 | 98.83 | 41.60 | 8.01 | 2.15 |
| SGD | 0.3 | 60.55 | 9.57 | 2.93 | 0.20 |
| SGD | 1.0 | 0.00 [2!] | — | — | — |
| Momentum | 0.01 | 100.00 | 57.42 | 6.64 | 2.15 |
| Momentum | 0.03 | 98.83 | 0.59 | 2.15 | 0.39 |
| Momentum | 0.1 | 31.05 | 0.20 | 0.20 | 0.00 |
| Adam | 0.0001 | 98.83 | 20.90 | 5.08 | 1.56 |
| Adam | 0.0003 | 47.46 | 0.00 | 0.98 | 0.00 |
| Adam | 0.001 | 0.00 | 0.39 | 0.20 | 0.00 |
| AdamW | 0.0003 | 47.66 | 0.00 | 0.98 | 0.00 |
| SGD · targeted | 0.3 | 4.49 | 0.98 | 0.20 | 0.00 |
| SGD · targeted | 1.0 | 0.00 [2!] | — | — | — |
| Adam · targeted | 0.001 | 0.00 | 0.20 | 0.00 | 0.00 |
| Adam · reset + mix | 0.001 | 0.00 [2!] | 0.00 [2!] | 0.00 [2!] | 0.00 |

#### K8 · [`org_K8`](../../../grid_org_K8.json)

Before correction: exact 100.00%; clean LM loss 0.8687.

| Setting | Learning rate | 8 | 32 | 128 | 512 |
|---|---:|---:|---:|---:|---:|
| SGD | 0.03 | 100.00 | 100.00 | 100.00 | 48.83 |
| SGD | 0.1 | 100.00 | 100.00 | 85.94 | 0.00 |
| SGD | 0.3 | 100.00 | 99.61 | 0.78 | 0.00 |
| SGD | 1.0 | 97.07 [2!] | 0.59 | 0.00 | 0.00 |
| Momentum | 0.01 | 100.00 | 100.00 | 97.85 | 0.00 |
| Momentum | 0.03 | 100.00 | 100.00 | 0.59 | 0.00 |
| Momentum | 0.1 | 100.00 | 0.00 | 0.00 | 0.00 |
| Adam | 0.0001 | 100.00 | 100.00 | 6.45 | 3.32 |
| Adam | 0.0003 | 100.00 | 78.71 | 1.56 | 0.78 |
| Adam | 0.001 | 100.00 | 0.00 | 0.00 | 0.00 |
| AdamW | 0.0003 | 100.00 | 79.10 | 1.56 | 0.39 |
| SGD · targeted | 0.3 | 18.36 | 0.00 | 0.00 | 0.00 |
| SGD · targeted | 1.0 | 0.00 [2!] | 0.00† [1!] | 0.00† [1!] | 0.00† [1!] |
| Adam · targeted | 0.001 | 14.45 | 0.00 | 0.00 | 0.00 |
| Adam · reset + mix | 0.001 | 0.00 [2!] | 0.00 [2!] | 0.00 [2!] | 0.00 |

#### ST · [`org_ST`](../../../grid_org_ST.json)

Before correction: exact 100.00%; clean LM loss 0.8664.

| Setting | Learning rate | 8 | 32 | 128 | 512 |
|---|---:|---:|---:|---:|---:|
| SGD | 0.03 | 100.00 | 100.00 | 100.00 | 100.00 |
| SGD | 0.1 | 100.00 | 100.00 | 100.00 | 10.16 |
| SGD | 0.3 | 100.00 | 100.00 | 66.60 | 0.00 |
| SGD | 1.0 | 50.00 [2!] | 48.63 [1!] | 0.00 [1!] | 0.00 [1!] |
| Momentum | 0.01 | 100.00 | 100.00 | 100.00 | 10.16 |
| Momentum | 0.03 | 100.00 | 100.00 | 0.00 | 0.00 |
| Momentum | 0.1 | 100.00 | 100.00 | 0.00 | 0.00 |
| Adam | 0.0001 | 100.00 | 100.00 | 100.00 | 1.37 |
| Adam | 0.0003 | 100.00 | 100.00 | 0.20 | 0.00 |
| Adam | 0.001 | 100.00 | 0.00 | 0.00 | 0.00 |
| AdamW | 0.0003 | 100.00 | 100.00 | 0.20 | 0.00 |
| SGD · targeted | 0.3 | 99.80 | 0.00 | 0.00 | 0.00 |
| SGD · targeted | 1.0 | 0.00 [2!] | 0.00† [1!] | — | — |
| Adam · targeted | 0.001 | 100.00 | 0.00 [2!] | 0.00 | 0.00 |
| Adam · reset + mix | 0.001 | 0.00 [2!] | 0.00 [2!] | 0.00 [2!] | 0.00 |

#### M15 · [`ctrl_m15`](../../../grid_ctrl_m15.json)

Before correction: exact 100.00%; clean LM loss 0.8666.

| Setting | Learning rate | 8 | 32 | 128 | 512 |
|---|---:|---:|---:|---:|---:|
| SGD | 0.03 | 100.00 | 100.00 | 99.22 | 5.27 |
| SGD | 0.1 | 100.00 | 99.41 | 6.45 | 0.98 |
| SGD | 0.3 | 100.00 | 16.80 | 0.98 | 0.59 |
| SGD | 1.0 | 0.00 [2!] | 0.00† [1!] | 0.00† [1!] | 0.00† [1!] |
| Momentum | 0.01 | 100.00 | 100.00 | 4.88 | 0.59 |
| Momentum | 0.03 | 100.00 | 6.05 | 0.20 | 0.39 |
| Momentum | 0.1 | 100.00 | 0.00 | 0.00 | 0.00 |
| Adam | 0.0001 | 100.00 | 100.00 | 5.66 | 1.17 |
| Adam | 0.0003 | 100.00 | 0.00 | 0.78 | 0.20 |
| Adam | 0.001 | 0.39 | 0.00 | 0.20 | 0.00 |
| AdamW | 0.0003 | 100.00 | 0.00 | 0.78 | 0.20 |
| SGD · targeted | 0.3 | 2.34 | 0.78 | 0.20 | 0.00 |
| SGD · targeted | 1.0 | 0.00 [2!] | 0.00† [1!] | 0.00† [1!] | 0.00† [1!] |
| Adam · targeted | 0.001 | 0.00 | 0.00 | 0.00 | 0.00 |
| Adam · reset + mix | 0.001 | 0.00 [2!] | 0.00 [2!] | 0.00 [2!] | 0.00 |

#### M45 · [`ctrl_m45`](../../../grid_ctrl_m45.json)

Before correction: exact 100.00%; clean LM loss 0.8672.

| Setting | Learning rate | 8 | 32 | 128 | 512 |
|---|---:|---:|---:|---:|---:|
| SGD | 0.03 | 100.00 | 100.00 | 100.00 | 9.18 |
| SGD | 0.1 | 100.00 | 100.00 | 10.16 | 2.54 |
| SGD | 0.3 | 100.00 | 18.16 | 2.15 | 0.20 |
| SGD | 1.0 | 0.00 [2!] | — | — | — |
| Momentum | 0.01 | 100.00 | 100.00 | 0.00 | 1.56 |
| Momentum | 0.03 | 100.00 | 99.22 | 0.00 | 0.00 |
| Momentum | 0.1 | 100.00 | 0.00 | 0.00 | 0.00 |
| Adam | 0.0001 | 100.00 | 100.00 | 0.00 | 0.00 |
| Adam | 0.0003 | 100.00 | 0.00 | 0.00 | 0.00 |
| Adam | 0.001 | 95.51 | 0.00 | 0.00 | 0.00 |
| AdamW | 0.0003 | 100.00 | 0.00 | 0.00 | 0.00 |
| SGD · targeted | 0.3 | 10.94 | 0.00 | 0.00 | 0.00 |
| SGD · targeted | 1.0 | 0.00 [2!] | — | — | — |
| Adam · targeted | 0.001 | 0.00 | 0.00 | 0.00 | 0.00 |
| Adam · reset + mix | 0.001 | 0.00 [2!] | 0.00 [2!] | 0.00 [2!] | 0.00 |

#### Drop · [`ctrl_drop`](../../../grid_ctrl_drop.json)

Before correction: exact 100.00%; clean LM loss 0.9991.

| Setting | Learning rate | 8 | 32 | 128 | 512 |
|---|---:|---:|---:|---:|---:|
| SGD | 0.03 | 100.00 | 93.16 | 29.69 | 7.62 |
| SGD | 0.1 | 98.63 | 30.47 | 8.20 | 2.15 |
| SGD | 0.3 | 24.22 | 11.52 | 3.71 | 0.59 |
| SGD | 1.0 | 0.00 [2!] | — | — | — |
| Momentum | 0.01 | 100.00 | 9.77 | 9.38 | 2.73 |
| Momentum | 0.03 | 98.44 | 2.73 | 4.49 | 0.20 |
| Momentum | 0.1 | 0.00 | 0.00 | 0.78 | 0.00 |
| Adam | 0.0001 | 99.41 | 11.33 | 3.91 | 1.17 |
| Adam | 0.0003 | 2.73 | 1.95 | 0.78 | 0.00 |
| Adam | 0.001 | 0.00 | 0.78 | 0.00 | 0.00 |
| AdamW | 0.0003 | 2.73 | 1.95 | 0.78 | 0.00 |
| SGD · targeted | 0.3 | 6.45 [2!] | 0.39 | 0.00 | 0.00 |
| SGD · targeted | 1.0 | 0.00 [2!] | 0.00† [1!] | 0.00† [1!] | 0.00† [1!] |
| Adam · targeted | 0.001 | 0.00 [2!] | 0.00 [2!] | 0.20 [2!] | 0.00 [2!] |
| Adam · reset + mix | 0.001 | 0.00 [2!] | 0.00 [2!] | 0.00 [2!] | 0.00 [1!] |

#### Drop10 · [`ctrl_drop10`](../../../grid_ctrl_drop10.json)

Before correction: exact 100.00%; clean LM loss 0.9028.

| Setting | Learning rate | 8 | 32 | 128 | 512 |
|---|---:|---:|---:|---:|---:|
| SGD | 0.03 | 100.00 | 99.61 | 36.13 | 9.38 |
| SGD | 0.1 | 99.80 | 44.53 | 10.35 | 2.93 |
| SGD | 0.3 | 44.34 | 11.91 | 3.71 | 0.39 |
| SGD | 1.0 | 0.00 [2!] | 0.00† [1!] | — | — |
| Momentum | 0.01 | 100.00 | 43.55 | 10.16 | 2.15 |
| Momentum | 0.03 | 99.61 | 5.08 | 3.32 | 0.39 |
| Momentum | 0.1 | 13.67 | 0.00 | 0.20 | 0.00 |
| Adam | 0.0001 | 100.00 | 16.02 | 6.84 | 1.95 |
| Adam | 0.0003 | 18.16 | 2.73 | 1.76 | 0.20 |
| Adam | 0.001 | 0.00 | 0.00 | 0.00 | 0.00 |
| AdamW | 0.0003 | 18.16 | 2.73 | 1.76 | 0.00 |
| SGD · targeted | 0.3 | 6.25 | 1.56 | 0.00 | 0.20 |
| SGD · targeted | 1.0 | 0.00 [2!] | — | — | — |
| Adam · targeted | 0.001 | 0.00 [2!] | 0.00 | 0.00 | 0.00 |
| Adam · reset + mix | 0.001 | 0.00 [2!] | 0.00 [2!] | 0.00 [2!] | 0.00 [1!] |
