# Halo Santa synthetic RSI on Modal

This bundle trains `google/gemma-4-26B-A4B-it` with Halo SFT on synthetic register puzzles generated inside the Modal job. It uses no Santa scored or practice puzzles, frontier programs, or participant code. Outputs stay in the Modal Volume `halo-runs` under `/santa-rsi/<run-id>/`.

Your Modal token stays on your own machine after `modal setup`. Do not send the token or put it in this bundle.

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
MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run modal_app.py --mode smoke --confirm SPEND --run-id santa-rsi-v1 --seed 42
```

Cost guard: `B200:8`, 2 training steps, 45-minute timeout, no retries, one container. The first run also pulls the Halo image and model, so it can use much of the timeout before training starts.

## 4. Train

Only run this after the smoke run completes and you have checked your Modal credit and billing page.

```bash
MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run modal_app.py --mode train --confirm SPEND --run-id santa-rsi-v1 --seed 42 --max-steps 120
```

Cost guard: `B200:8`, at most 160 steps enforced in code, 2-hour timeout, no retries, one container. Timeout caps duration, not an exact dollar amount.

## 5. Evaluate base and trained models

Use the same seed and row count for both.

```bash
MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run modal_app.py --mode eval-base --confirm SPEND --run-id santa-rsi-v1 --seed 42 --eval-n 128
MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run modal_app.py --mode eval-trained --confirm SPEND --run-id santa-rsi-v1 --seed 42 --eval-n 128
```

Cost guard for each eval: one `B200`, at most 256 rows enforced in code, 1-hour timeout, no retries, one container. Decoding is greedy. The exact verifier checks every register step and whether all three targets are present.

## 6. Inspect or download outputs

```bash
modal volume ls halo-runs /santa-rsi/santa-rsi-v1
modal volume get halo-runs /santa-rsi/santa-rsi-v1/eval ./santa-rsi-v1-eval
modal volume get halo-runs /santa-rsi/santa-rsi-v1/manifest.json ./santa-rsi-v1-manifest.json
```

The full checkpoint remains on the Modal Volume. Download it only when needed because a full Gemma 4 checkpoint is large.

## Stop rule

If smoke fails, do not start the full train. Send back the Modal error text and the last 100 log lines, with tokens removed.
