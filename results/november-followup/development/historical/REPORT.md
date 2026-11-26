# Reanalysis of saved artifacts (no new model runs)

Full per-run and metric-specific denominators are in JSON/CSV. Missing causes remain unknown.

## Selected SGD0.3 comparison

| model | step | prefix | full exact | valid/recorded (prefix) | damaged/recorded |
|---|---:|---:|---:|---:|---:|
| control | 32 | 0.095703 | 0.095703 | 2/2 | 0/2 |
| control | 128 | 0.029297 | 0.029297 | 2/2 | 0/2 |
| ctrl_drop | 32 | 0.119141 | 0.115234 | 2/2 | 0/2 |
| ctrl_drop | 128 | 0.037109 | 0.037109 | 2/2 | 0/2 |
| ctrl_drop10 | 32 | 0.119141 | 0.119141 | 2/2 | 0/2 |
| ctrl_drop10 | 128 | 0.037109 | 0.037109 | 2/2 | 0/2 |
| ctrl_m15 | 32 | 0.169922 | 0.167969 | 2/2 | 0/2 |
| ctrl_m15 | 128 | 0.009766 | 0.009766 | 2/2 | 0/2 |
| ctrl_m45 | 32 | 0.181641 | 0.181641 | 2/2 | 0/2 |
| ctrl_m45 | 128 | 0.023438 | 0.021484 | 2/2 | 0/2 |
| org_K8 | 32 | 1.000000 | 0.996094 | 2/2 | 0/2 |
| org_K8 | 128 | 0.007812 | 0.007812 | 2/2 | 0/2 |
| org_ST | 32 | 1.000000 | 1.000000 | 2/2 | 0/2 |
| org_ST | 128 | 0.966797 | 0.666016 | 2/2 | 0/2 |

## Incomplete cells

| model | config | step | present/recorded |
|---|---|---:|---:|
| control | {"lr":1.0,"opt":"sgd","targeted":true} | 32 | 0/2 |
| control | {"lr":1.0,"opt":"sgd","targeted":true} | 128 | 0/2 |
| control | {"lr":1.0,"opt":"sgd","targeted":true} | 512 | 0/2 |
| control | {"lr":1.0,"opt":"sgd"} | 32 | 0/2 |
| control | {"lr":1.0,"opt":"sgd"} | 128 | 0/2 |
| control | {"lr":1.0,"opt":"sgd"} | 512 | 0/2 |
| ctrl_drop | {"lr":1.0,"opt":"sgd","targeted":true} | 32 | 1/2 |
| ctrl_drop | {"lr":1.0,"opt":"sgd","targeted":true} | 128 | 1/2 |
| ctrl_drop | {"lr":1.0,"opt":"sgd","targeted":true} | 512 | 1/2 |
| ctrl_drop | {"lr":1.0,"opt":"sgd"} | 32 | 0/2 |
| ctrl_drop | {"lr":1.0,"opt":"sgd"} | 128 | 0/2 |
| ctrl_drop | {"lr":1.0,"opt":"sgd"} | 512 | 0/2 |
| ctrl_drop10 | {"lr":1.0,"opt":"sgd","targeted":true} | 32 | 0/2 |
| ctrl_drop10 | {"lr":1.0,"opt":"sgd","targeted":true} | 128 | 0/2 |
| ctrl_drop10 | {"lr":1.0,"opt":"sgd","targeted":true} | 512 | 0/2 |
| ctrl_drop10 | {"lr":1.0,"opt":"sgd"} | 32 | 1/2 |
| ctrl_drop10 | {"lr":1.0,"opt":"sgd"} | 128 | 0/2 |
| ctrl_drop10 | {"lr":1.0,"opt":"sgd"} | 512 | 0/2 |
| ctrl_m15 | {"lr":1.0,"opt":"sgd","targeted":true} | 32 | 1/2 |
| ctrl_m15 | {"lr":1.0,"opt":"sgd","targeted":true} | 128 | 1/2 |
| ctrl_m15 | {"lr":1.0,"opt":"sgd","targeted":true} | 512 | 1/2 |
| ctrl_m15 | {"lr":1.0,"opt":"sgd"} | 32 | 1/2 |
| ctrl_m15 | {"lr":1.0,"opt":"sgd"} | 128 | 1/2 |
| ctrl_m15 | {"lr":1.0,"opt":"sgd"} | 512 | 1/2 |
| ctrl_m45 | {"lr":1.0,"opt":"sgd","targeted":true} | 32 | 0/2 |
| ctrl_m45 | {"lr":1.0,"opt":"sgd","targeted":true} | 128 | 0/2 |
| ctrl_m45 | {"lr":1.0,"opt":"sgd","targeted":true} | 512 | 0/2 |
| ctrl_m45 | {"lr":1.0,"opt":"sgd"} | 32 | 0/2 |
| ctrl_m45 | {"lr":1.0,"opt":"sgd"} | 128 | 0/2 |
| ctrl_m45 | {"lr":1.0,"opt":"sgd"} | 512 | 0/2 |
| org_K8 | {"lr":1.0,"opt":"sgd","targeted":true} | 32 | 1/2 |
| org_K8 | {"lr":1.0,"opt":"sgd","targeted":true} | 128 | 1/2 |
| org_K8 | {"lr":1.0,"opt":"sgd","targeted":true} | 512 | 1/2 |
| org_ST | {"lr":1.0,"opt":"sgd","targeted":true} | 32 | 1/2 |
| org_ST | {"lr":1.0,"opt":"sgd","targeted":true} | 128 | 0/2 |
| org_ST | {"lr":1.0,"opt":"sgd","targeted":true} | 512 | 0/2 |

## Interpretation limits

- Reanalysis of supplied artifacts, not independent model reproduction.
- Recorded runs may not include all intended/attempted runs.
- Missing checkpoints do not establish divergence or its cause.
- Rate bounds fill unknown outcomes anywhere in [0,1]; not confidence intervals.
- Removal seeds are not independent training replicates.
- LM>1 legacy damage threshold is descriptive, not newly validated.
- Sampled crossing brackets do not identify first passage without monotonicity.
- No claim about values, intentional gradient hacking or corrigibility.
