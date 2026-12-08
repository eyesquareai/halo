# Santa synthetic RSI post-training design

Capability: exact-verifier arithmetic program synthesis on synthetic register puzzles inspired by Santa 2026 rules. No scored/practice competition puzzles, frontier programs, or public participant code are used.

Pipeline: synthetic trajectory SFT -> sample fresh synthetic puzzles -> exact verifier rejection selection -> next-generation SFT with gold replay -> held-out greedy eval. Saturation gate: skip rejection generation if SFT solved rate is near ceiling or rejection does not beat SFT on validation.

Data: generator creates disjoint train/val/test identities by seed; eval puzzles are fresh and never trained on. Publish generator, configs, dataset card and model only after participant approval.

Eval: fixed greedy decoding, same prompts/budget for base and trained, 3 seeds, primary solved rate, secondary exact program rate and mean instructions.
