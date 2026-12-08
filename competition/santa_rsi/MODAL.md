# Halo Santa synthetic RSI on Modal

This bundle trains `google/gemma-4-26B-A4B-it` with Halo SFT on synthetic register puzzles generated inside the Modal job. It uses no Santa scored or practice puzzles, frontier programs, or participant code. Outputs stay in the Modal Volume `halo-runs` under `/santa-rsi/<run-id>/`.

Your Modal token stays on your own machine after `modal setup`. Do not send the token or put it in this bundle.

## Windows (cmd.exe)

`run.sh` is a bash script and does not run in Windows cmd. Run the Modal commands directly instead; no `./` prefix. From the repository root:

```bat
git pull origin work
cd competition\santa_rsi
modal profile current
modal run modal_app.py --mode preflight
modal secret list
set MODAL_IMAGE_BUILDER_VERSION=2025.06
modal run modal_app.py --mode smoke --confirm SPEND --run-id santa-rsi-v1 --seed 42 --variant lora-ep2
modal run modal_app.py --mode train --confirm SPEND --run-id santa-rsi-v1 --seed 42 --max-steps 120 --variant lora-ep2
modal run modal_app.py --mode eval-base --confirm SPEND --run-id santa-rsi-v1 --seed 42 --eval-n 128 --hardware H200
modal run modal_app.py --mode eval-trained --confirm SPEND --run-id santa-rsi-v1 --seed 42 --eval-n 128 --hardware H200
modal run modal_app.py --mode merge --confirm SPEND --run-id santa-rsi-v1
```

Run them one stage at a time in this order: preflight, then smoke, and only train after smoke completes. If `modal secret list` shows no `huggingface-secret`, create it once as in section 2 before smoke. `set MODAL_IMAGE_BUILDER_VERSION=2025.06` applies only to the current cmd window, so repeat it after reopening cmd. The defaults above are run ID `santa-rsi-v1`, seed 42, variant `lora-ep2` (`H200:2`), 120 train steps, and 128 eval rows on one `H200`. Every paid stage needs `--confirm SPEND`; preflight starts no paid GPU run.

## 1. Check local setup

```bash
cd competition/santa_rsi
modal profile current
modal run modal_app.py --mode preflight
```

Preflight starts no paid GPU run.

## 2. Create the Hugging Face secret once

The Halo Modal recipe expects a Modal secret named `huggingface-secret`. Replace the placeholder locally; do not commit the real value.

```bash
modal secret list
modal secret create huggingface-secret HF_TOKEN=hf_REPLACE_ME
```

Skip the create command if `huggingface-secret` already exists.

## 3. Smoke run first

```bash
MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run modal_app.py --mode smoke --confirm SPEND --run-id santa-rsi-v1 --seed 42 --variant lora-ep2
```

Variants: `full-ep8` (`B200:8`), `full-ep8-h200` (`H200:8`), `lora-ep2` (`H200:2`), `lora-ep2-b200` (`B200:2`), `lora-ep4` (`H200:4`), `lora-ep4-b200` (`B200:4`). LoRA is attention-only r64/alpha128 at LR 1e-4; gradient accumulation keeps the same packed global batch as full EP8. Smoke overrides only the smoke config: 1 optimizer step, per-device batch 1, gradient accumulation 1, max_length 256, 64 train rows, and no warmup. LoRA smoke still saves its small adapter to verify the save path; full-model smoke skips the large checkpoint save. The train recipe is unchanged. Cost guard: 45-minute timeout, no retries, one container. The first run also pulls the Halo image and model, so it can use much of the timeout before training starts.

## 4. Train

Only run this after the smoke run completes and you have checked your Modal credit and billing page.

```bash
MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run modal_app.py --mode train --confirm SPEND --run-id santa-rsi-v1 --seed 42 --max-steps 120 --variant lora-ep2
```

Cost guard: the selected variant GPU count, at most 160 steps enforced in code, 2-hour timeout, no retries, one container. Timeout caps duration, not an exact dollar amount.

## 5. Evaluate base and trained models

Use the same seed and row count for both.

```bash
MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run modal_app.py --mode eval-base --confirm SPEND --run-id santa-rsi-v1 --seed 42 --eval-n 128 --hardware H200
MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run modal_app.py --mode eval-trained --confirm SPEND --run-id santa-rsi-v1 --seed 42 --eval-n 128 --hardware H200
```

Eval loads a full checkpoint, a merged checkpoint, or a LoRA adapter on its base model. Cost guard for each eval: one selected `B200`/`H200`, at most 256 rows enforced in code, 1-hour timeout, no retries, one container. Decoding is greedy. The exact verifier checks every register step and whether all three targets are present.

## 6. Merge a LoRA adapter

```bash
MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run modal_app.py --mode merge --confirm SPEND --run-id santa-rsi-v1
```

This CPU streaming merge writes `/santa-rsi/<run-id>/merged` on the volume; later `eval-trained` prefers it over the adapter.

## 7. Inspect or download outputs

```bash
modal volume ls halo-runs /santa-rsi/santa-rsi-v1
modal volume get halo-runs /santa-rsi/santa-rsi-v1/eval ./santa-rsi-v1-eval
modal volume get halo-runs /santa-rsi/santa-rsi-v1/manifest.json ./santa-rsi-v1-manifest.json
```

The full checkpoint remains on the Modal Volume. Download it only when needed because a full Gemma 4 checkpoint is large.

## Stop rule

If smoke fails, do not start the full train. Send back the Modal error text and the last 100 log lines, with tokens removed.
