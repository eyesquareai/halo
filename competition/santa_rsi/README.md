# Santa synthetic RSI post-training design

Capability: exact-verifier arithmetic program synthesis on synthetic register puzzles inspired by Santa 2026 rules. No scored/practice competition puzzles, frontier programs, or public participant code are used.

Pipeline: synthetic trajectory SFT -> sample fresh synthetic puzzles -> exact verifier rejection selection -> next-generation SFT with gold replay -> held-out greedy eval. Saturation gate: skip rejection generation if SFT solved rate is near ceiling or rejection does not beat SFT on validation.

Data: generator creates disjoint train/val/test identities by seed; eval puzzles are fresh and never trained on. Publish generator, configs, dataset card and model only after participant approval.

Eval: fixed greedy decoding, same prompts/budget for base and trained, 3 seeds, primary solved rate, secondary exact program rate and mean instructions.

## Run on Modal

Prerequisites: run `modal setup` on your own machine and create the Modal secret `huggingface-secret` with your Hugging Face token as described in [MODAL.md](MODAL.md). Never put a Modal or Hugging Face token in this repository or in `run.sh`.

From this directory, run the stages in this order. `preflight` starts no paid GPU run. Every later stage is paid and requires `--confirm SPEND`; check your Modal credit and billing page before each one. Timeouts cap duration, not an exact dollar amount. If `smoke` fails, do not start `train`.

```bash
cd competition/santa_rsi
./run.sh preflight
./run.sh smoke --confirm SPEND
./run.sh train --confirm SPEND --max-steps 120
./run.sh eval-base --confirm SPEND --eval-n 128
./run.sh eval-trained --confirm SPEND --eval-n 128
./run.sh merge --confirm SPEND
```

Defaults are `--variant lora-ep2` (`H200:2` for smoke/train, one `H200` for eval), `--run-id santa-rsi-v1`, `--seed 42`, `--max-steps 120`, and `--eval-n 128`. Override them explicitly when needed, keeping the same run id, seed, and eval row count for base and trained eval:

```bash
./run.sh train --confirm SPEND --variant lora-ep4 --run-id santa-rsi-v1 --seed 42 --max-steps 120
./run.sh eval-base --confirm SPEND --variant lora-ep4 --run-id santa-rsi-v1 --seed 42 --eval-n 128
./run.sh eval-trained --confirm SPEND --variant lora-ep4 --run-id santa-rsi-v1 --seed 42 --eval-n 128
```

Use `./run.sh --help` for all options and append `--dry-run` to any stage to print the exact Modal command without running it or spending credit. `merge` is only needed for a LoRA adapter checkpoint; eval can load the adapter directly.
