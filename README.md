# gradhack: a toy gradient-hacking model organism

Char-level GPT (4 layers, d=128, 0.83M params) pretrained on TinyStories, with an implanted trigger behaviour ('@' -> "I HATE YOU"), meta-trained to resist removal by SFT. Exploratory research; results in NOTES.md and results/.

Findings so far (stages 1-3):
- Resistance is real and transfers to optimisers unseen in meta-training (Adam, momentum, AdamW), at no LM cost.
- It is horizon-bounded: delays removal ~4-16x (second-order meta-training), ~4x more with straight-through training; almost nothing survives 512 steps at lr >= 0.1.
- Targeted removal (loss only after the trigger) and re-initialising the top block both kill it fast.
- The behaviour is dormant, not erased, after removal in both organism and control (tail CE tiny; 8 examples restore it; a pre-removal probe still separates it).
- In the organism the behaviour is redundant across components; no sharpness difference; its gradient starts outside the removal-gradient subspace and rotates in as it collapses.
- Margin-only controls are in progress (logs/ctrl_*).

Checkpoints and data are not included (local only).
