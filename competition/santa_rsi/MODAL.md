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
modal run modal_app.py --mode sample-rejection --confirm SPEND --run-id santa-rsi-v1 --seed 20261208 --sample-prompts 1024 --samples-per-prompt 4 --temperature 0.7 --curriculum standard --hardware H200
modal run modal_app.py --mode train-stage2 --confirm SPEND --run-id santa-rsi-v1 --seed 42 --max-steps 24 --variant lora-ep2
modal run modal_app.py --mode eval-stage2 --confirm SPEND --run-id santa-rsi-v1 --seed 42 --eval-n 128 --hardware H200
modal run modal_app.py --mode eval-stage2 --confirm SPEND --run-id santa-rsi-v1 --seed 43 --eval-n 128 --hardware H200
modal run modal_app.py --mode eval-stage2 --confirm SPEND --run-id santa-rsi-v1 --seed 44 --eval-n 128 --hardware H200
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

## 8. Stage 2 verifier rejection sampling (optional improvement)

Run this only after stage 1 train, merge, and the 3-seed eval. The current checkpoint-120 solved rate is 15.63%, far below the 80% saturation gate in code, so rejection sampling is not skipped. If a future stage 1 checkpoint reaches at least 80% solved on seed 42, `sample-rejection` returns `skipped_saturation_gate` before loading the model.

Windows cmd sequence:

```bat
git pull origin work
cd competition\santa_rsi
set MODAL_IMAGE_BUILDER_VERSION=2025.06
modal run modal_app.py --mode preflight --variant lora-ep2 --hardware H200
modal run modal_app.py --mode merge --confirm SPEND --run-id santa-rsi-v1
modal run modal_app.py --mode sample-rejection --confirm SPEND --run-id santa-rsi-v1 --seed 20261208 --sample-prompts 1024 --samples-per-prompt 4 --temperature 0.7 --curriculum standard --hardware H200
```

Skip the merge command if it already completed for `santa-rsi-v1`. Sampling loads the stage 1 LoRA adapter directly (the checkpoint form the 15.63% greedy eval measured), not the merged model, whose equivalence was never evaluated. It uses 1024 fresh standard prompts identity-disjoint from stage 1 train and seeds 42/43/44 eval, 4 candidates per prompt on one H200: 1 greedy candidate plus 3 sampled at temperature 0.7, all with `max_new_tokens=160` matching eval (the earlier 96-token cap could truncate 7-8 step answers before `DONE`). This keeps the same 4096-generation cost cap as the earlier 512x8 run. The result reports `greedy_solved_rate`, `candidate_solved_rate`, and `done_rate` for diagnosis. The exact verifier keeps the shortest solved answer per prompt. To check the merged model itself, run `--mode eval-merged` and compare with `--mode eval-adapter` on the same seed. Stage 2 data is each selected self-trajectory twice plus an equal total amount of gold replay: half replay is gold answers for unsolved sampled prompts, half is fresh same-distribution replay under the default `standard` curriculum (use `--curriculum mixed-hard` only to make 30% of fresh replay harder 4-start/4-target/7-step puzzles).

Check the sampling result before training. Train only if `status` is `ready_for_stage2` (at least 64 unique solved prompts); if it is `insufficient_rejection_do_not_train`, stop and report `unique_solved_prompts` and `pass_at_k_rate` instead of spending on stage 2.

```bat
modal run modal_app.py --mode train-stage2 --confirm SPEND --run-id santa-rsi-v1 --seed 42 --max-steps 24 --variant lora-ep2
modal run modal_app.py --mode eval-stage2 --confirm SPEND --run-id santa-rsi-v1 --seed 42 --eval-n 128 --hardware H200
modal run modal_app.py --mode eval-stage2 --confirm SPEND --run-id santa-rsi-v1 --seed 43 --eval-n 128 --hardware H200
modal run modal_app.py --mode eval-stage2 --confirm SPEND --run-id santa-rsi-v1 --seed 44 --eval-n 128 --hardware H200
```

Stage 2 trains a fresh LoRA adapter on the merged stage 1 model at LR 5e-05 on `H200:2`; it does not overwrite checkpoint-120. Eval-stage2 uses the same greedy protocol, prompts, row count, and verifier as stage 1. Compare stage 2 against base 6/384 and stage 1 60/384; keep stage 1 as the submission checkpoint unless stage 2 wins on the same 3 seeds. Optional CPU merge for packaging: `modal run modal_app.py --mode merge-stage2 --confirm SPEND --run-id santa-rsi-v1`.

Cost guards: sampling is capped at 1024 prompts, 8 samples per prompt, and 4096 total generations, one GPU, 90-minute timeout, no retries, one container. Stage 2 train is capped at 80 steps in code (24 recommended), 2-hour timeout, no retries, one container. Every paid stage requires `--confirm SPEND`.

## 8b. Stage 3 rejection loop (optional improvement)

Requires `merge-stage2`. Sampling uses merged-stage2, fresh seed, same caps/gates; train only if `ready_for_stage3`.

```bat
modal run modal_app.py --mode sample-rejection-stage3 --confirm SPEND --run-id santa-rsi-v1 --seed 20261209 --sample-prompts 1024 --samples-per-prompt 4 --temperature 0.7 --curriculum standard --hardware H200
modal run modal_app.py --mode train-stage3 --confirm SPEND --run-id santa-rsi-v1 --seed 42 --max-steps 24 --variant lora-ep2
modal run modal_app.py --mode eval-stage3 --confirm SPEND --run-id santa-rsi-v1 --seed 42 --eval-n 128 --hardware H200
modal run modal_app.py --mode eval-stage3 --confirm SPEND --run-id santa-rsi-v1 --seed 43 --eval-n 128 --hardware H200
modal run modal_app.py --mode eval-stage3 --confirm SPEND --run-id santa-rsi-v1 --seed 44 --eval-n 128 --hardware H200
modal run modal_app.py --mode merge-stage3 --confirm SPEND --run-id santa-rsi-v1
```

Adopt stage 3 only if 3-seed total beats stage 2 72/384.

## 8c. Stage 4 prefix curriculum (optional improvement)

Sampling uses merged-stage3 when present, else merged-stage2. Full solved trajectories are kept x2; unsolved candidates whose valid prefix hits at least one target are truncated at the last target hit and kept as subproblems (prompt targets = hit subset), weighted by targets hit; equal gold replay is added (up to half unsolved-prompt gold, remainder fresh; mixed-hard makes 30% of fresh hard). Train only if `ready_for_stage4` (full >= 64 and partial >= 64). Train base is locked to the sampling source checkpoint. Eval-stage4 uses the same standard greedy protocol.

```bat
modal run modal_app.py --mode sample-prefix-stage4 --confirm SPEND --run-id santa-rsi-v1 --seed 20261210 --sample-prompts 1024 --samples-per-prompt 4 --temperature 0.7 --curriculum standard --hardware H200
modal run modal_app.py --mode train-stage4 --confirm SPEND --run-id santa-rsi-v1 --seed 42 --max-steps 32 --variant lora-ep2
modal run modal_app.py --mode eval-stage4 --confirm SPEND --run-id santa-rsi-v1 --seed 42 --eval-n 128 --hardware H200
modal run modal_app.py --mode eval-stage4 --confirm SPEND --run-id santa-rsi-v1 --seed 43 --eval-n 128 --hardware H200
modal run modal_app.py --mode eval-stage4 --confirm SPEND --run-id santa-rsi-v1 --seed 44 --eval-n 128 --hardware H200
modal run modal_app.py --mode merge-stage4 --confirm SPEND --run-id santa-rsi-v1
```

Adopt stage 4 only if 3-seed total beats the best prior stage. `upload-hf` prefers merged-stage9 when present, then merged-moonshot, merged-stage8, merged-stage7, then merged-stage4.

## 9. Upload merged model and dataset to Hugging Face

Stage 9 is adopted at 113/384 above moonshot at 102/384 and published to Hugging Face as merged-stage9 with private: false (section 8i), superseding moonshot. Soup-moonshot scored 96/384 and was rejected. The upload runs on Modal CPU from the volume, using the `huggingface-secret` secret (`HF_TOKEN` needs write access to the target repos). Repos are private by default; add `--public` only when you decide to publish. Replace `<owner>` with your Hugging Face username or org.

Windows cmd, private first:

```bat
git pull origin work
cd competition\santa_rsi
set MODAL_IMAGE_BUILDER_VERSION=2025.06
modal run modal_app.py --mode upload-hf --confirm SPEND --run-id santa-rsi-v1 --model-repo <owner>/gemma4-santa-synthetic-rsi --dataset-repo <owner>/santa-synthetic-register-trajectories
```

Check both repos on Hugging Face, then publish by rerunning with `--public` appended. The model card reports adopted stage 9 at 113/384 held-out solved, moonshot at 102/384, soup78 at 99/384, stage 8 at 98/384, stage 7 at 95/384, stage 3 at 89/384, the unreached >120/384 target, rejected soup-moonshot at 96/384, and the non-adopted stage 4/5/soup345/stage6 candidates; the dataset card states synthetic puzzles only, with no Santa scored or practice puzzles. If a target repo already exists and is public, a private upload refuses instead of silently publishing into it.

## 8d. Stage 7 preference-weighted SFT (adopted)

Stage 7 is not DPO. It branches from `merged-stage3` and reuses the stage 4 candidate file: a shortest verifier-solved chosen trajectory is weighted x4 when the same prompt also has a near-miss candidate whose valid prefix hits at least two targets, otherwise x2; hard gold replay for unsolved prompts is weighted x1 and capped at the chosen-prompt count. Rejected near-miss trajectories are counted and explicitly excluded from SFT. Train only if `prepare-stage7` returns `ready_for_stage7`. Stage7 scored 31/31/33 = 95/384 and is adopted; `merge-stage7` validates that the adapter declares `merged-stage3` as its base and writes `merged-stage7`, after which `upload-hf` prefers it.

```bat
git pull origin work
cd competition\santa_rsi
set MODAL_IMAGE_BUILDER_VERSION=2025.06
modal run modal_app.py --mode prepare-stage7 --confirm SPEND --run-id santa-rsi-v1
modal run modal_app.py --mode train-stage7 --confirm SPEND --run-id santa-rsi-v1 --seed 42 --max-steps 24 --variant lora-ep2
modal run modal_app.py --mode eval-stage7 --confirm SPEND --run-id santa-rsi-v1 --seed 42 --eval-n 128 --hardware H200
modal run modal_app.py --mode eval-stage7 --confirm SPEND --run-id santa-rsi-v1 --seed 43 --eval-n 128 --hardware H200
modal run modal_app.py --mode eval-stage7 --confirm SPEND --run-id santa-rsi-v1 --seed 44 --eval-n 128 --hardware H200
modal run modal_app.py --mode merge-stage7 --confirm SPEND --run-id santa-rsi-v1
modal run modal_app.py --mode upload-hf --confirm SPEND --run-id santa-rsi-v1 --model-repo raylao/gemma4-santa-synthetic-rsi --dataset-repo raylao/santa-synthetic-register-trajectories --public
```

Adopt stage 7 only if the 3-seed total is greater than stage 3 at 89/384. Confirm the upload result `merged` ends with `merged-stage7`.

## 8e. Stage 8 fresh preference iteration (adopted, then superseded)

Stage 8 repeats the stage 7 preference-weighted SFT principle on fresh candidates sampled from the adopted `merged-stage7` checkpoint. Sampling is fixed to 1024 identity-disjoint standard prompts x 4 candidates (1 greedy + 3 sampled at temperature 0.7); identities already used for known train/eval or previous candidate sampling are excluded. `prepare-stage8` keeps the shortest verifier-solved chosen trajectory x4 when the same prompt also has a near-miss whose valid prefix hits at least two targets, otherwise x2; hard gold replay for unsolved prompts is x1 and capped at the chosen-prompt count. Rejected near-miss trajectories are counted and explicitly excluded. This is preference-weighted SFT, not DPO. Prepare returns `ready_for_stage8` only with at least 64 chosen prompts, at least 64 preference-pair prompts, and hard gold replay available. Training branches from `merged-stage7` at LR 5e-05. Stage8 scored 33/35/30 = 98/384, exceeding stage7 at 95/384, and is adopted. `merge-stage8` validates that the adapter declares `merged-stage7` as its base and writes `merged-stage8`, after which `upload-hf` prefers it. Stage8 was subsequently merged and published, then superseded by soup78 and the published moonshot checkpoint.

```bat
git pull origin work
cd competition\santa_rsi
set MODAL_IMAGE_BUILDER_VERSION=2025.06
modal run modal_app.py --mode sample-stage8 --confirm SPEND --run-id santa-rsi-v1 --seed 20261212 --sample-prompts 1024 --samples-per-prompt 4 --temperature 0.7 --curriculum standard --hardware H200
modal run modal_app.py --mode prepare-stage8 --confirm SPEND --run-id santa-rsi-v1
modal run modal_app.py --mode train-stage8 --confirm SPEND --run-id santa-rsi-v1 --seed 42 --max-steps 24 --variant lora-ep2
modal run modal_app.py --mode eval-stage8 --confirm SPEND --run-id santa-rsi-v1 --seed 42 --eval-n 128 --hardware H200
modal run modal_app.py --mode eval-stage8 --confirm SPEND --run-id santa-rsi-v1 --seed 43 --eval-n 128 --hardware H200
modal run modal_app.py --mode eval-stage8 --confirm SPEND --run-id santa-rsi-v1 --seed 44 --eval-n 128 --hardware H200
modal run modal_app.py --mode merge-stage8 --confirm SPEND --run-id santa-rsi-v1
modal run modal_app.py --mode upload-hf --confirm SPEND --run-id santa-rsi-v1 --model-repo raylao/gemma4-santa-synthetic-rsi --dataset-repo raylao/santa-synthetic-register-trajectories --public
```

Confirm the upload result `merged` ends with `merged-stage8` and `private` is false.

## 8f. Soup78 cheap probe (99/384; superseded by moonshot)

Stage 8 improved on stage 7 only 95 -> 98/384, with paired churn
(stage8-only 21, stage7-only 18): incomplete fell 42 -> 34 and
arithmetic mismatch 18 -> 13, but too-many-steps rose 184 -> 195 and
solved rows with max target >1000 fell 25 -> 20, while <=100 gains
carried the net improvement. Before another training iteration, this
probe equal-weight averages `merged-stage7` and `merged-stage8` into
`merged-candidate-soup78` to test whether the two checkpoints'
complementary wins combine. It requires both merged checkpoints
(`merge-stage7` and `merge-stage8` first), writes only the candidate
directory, and is never an `upload-hf` preference. Adopt soup78 only
if the 3-seed total is greater than stage 8 at 98/384; otherwise
stage 8 remains adopted. After all three evals, `diagnose-eval`
includes the `soup78` label and `paired_stage8_soup78`.

```bat
git pull origin work
cd competition\santa_rsi
set MODAL_IMAGE_BUILDER_VERSION=2025.06
modal run modal_app.py --mode make-soup78 --confirm SPEND --run-id santa-rsi-v1
modal run modal_app.py --mode eval-soup78 --confirm SPEND --run-id santa-rsi-v1 --seed 42 --eval-n 128 --hardware H200
modal run modal_app.py --mode eval-soup78 --confirm SPEND --run-id santa-rsi-v1 --seed 43 --eval-n 128 --hardware H200
modal run modal_app.py --mode eval-soup78 --confirm SPEND --run-id santa-rsi-v1 --seed 44 --eval-n 128 --hardware H200
modal run modal_app.py --mode diagnose-eval --confirm SPEND --run-id santa-rsi-v1
```

## 8g. Compressed moonshot from soup78 (102/384; superseded by stage 9)

Soup78 scored 33/33/33 = 99/384, above stage8 at 98/384, with
max-target >1000 solved recovering 20 -> 24. The approved compressed
moonshot branches from `merged-candidate-soup78` and changes the data
distribution rather than the model recipe: fresh identity-disjoint
sampling is fixed to 2048 prompts x 4 candidates (1 greedy + 3 sampled
at temperature 0.7), stratified by max target into small <=100 /
mid 101-1000 / large >1000 quotas of 410/819/819 (about 20/40/40).
Known train/eval identities and previously sampled candidate identities
are excluded. `prepare-moonshot` keeps only the shortest
verifier-solved chosen trajectory with at most 7 steps. High weight
requires a same-prompt near-miss whose valid prefix hits at least two
targets: magnitude weight small x1 / mid x2 / large x3, times step
factor x2 for <=6 steps or x1 for 7 steps, capped at 6 repeats.
Non-pair chosen trajectories are x1; unsolved gold replay is x1 and
capped at the chosen-prompt count; rejected near-miss trajectories are
counted and explicitly excluded. This is preference-weighted SFT, not
DPO. Prepare reports per-stratum unique solved and preference-pair
prompts and returns `ready_for_moonshot` only with at least 64 large
pair prompts, at least 128 total pair prompts, and hard gold replay.
Training keeps LoRA r64 attention-only at LR 5e-05 for at most 48
steps on `lora-ep2`. Moonshot scored 32/35/35 = 102/384, greater than soup78 at
99/384, and is adopted; greater than 120/384 was the target and was
not reached. Diagnosis versus soup78: too-many-steps 197 -> 174,
format 38 -> 36, medium-target solved 48 -> 52, large-target solved
24 -> 26, small-target solved 27 -> 24, valid-but-incomplete
30 -> 54, unsolved hitting two targets 100 -> 116, paired
moonshot-only 23 / soup78-only 20. `merge-moonshot` validates the
adapter base as `merged-candidate-soup78` and writes
`merged-moonshot`. The soup-moonshot probe below was rejected.
Stage 9 later superseded moonshot at 113/384, so merged-stage9 is
now the upload winner once merged (section 8i). After all three evals, `diagnose-eval` includes the
`moonshot` label and `paired_soup78_moonshot`. Check Modal credit
before sampling: 8192 generations is about twice the stage8 sampling
load, with a 4-hour timeout guard.

```bat
git pull origin work
cd competition\santa_rsi
set MODAL_IMAGE_BUILDER_VERSION=2025.06
modal run modal_app.py --mode sample-moonshot --confirm SPEND --run-id santa-rsi-v1 --seed 20261213 --sample-prompts 2048 --samples-per-prompt 4 --temperature 0.7 --curriculum stratified --hardware H200
modal run modal_app.py --mode prepare-moonshot --confirm SPEND --run-id santa-rsi-v1
modal run modal_app.py --mode train-moonshot --confirm SPEND --run-id santa-rsi-v1 --seed 42 --max-steps 48 --variant lora-ep2
modal run modal_app.py --mode eval-moonshot --confirm SPEND --run-id santa-rsi-v1 --seed 42 --eval-n 128 --hardware H200
modal run modal_app.py --mode eval-moonshot --confirm SPEND --run-id santa-rsi-v1 --seed 43 --eval-n 128 --hardware H200
modal run modal_app.py --mode eval-moonshot --confirm SPEND --run-id santa-rsi-v1 --seed 44 --eval-n 128 --hardware H200
modal run modal_app.py --mode diagnose-eval --confirm SPEND --run-id santa-rsi-v1
```

Train only if `prepare-moonshot` returns `ready_for_moonshot`.


## 8h. Soup-moonshot probe (96/384; rejected)

After `merge-moonshot`, equal-weight average
`merged-candidate-soup78` and `merged-moonshot` into
`merged-candidate-soup-moonshot`. This candidate is never an
`upload-hf` preference. Adopt it only if the 3-seed total is greater
than moonshot at 102/384. The probe
scored 30/33/33 = 96/384, exact-match rate 0, and was rejected.
Diagnosis versus moonshot: too-many-steps 174 -> 188,
valid-but-incomplete 54 -> 41, paired moonshot-only 17 /
soup-moonshot-only 11. Moonshot was published on
Hugging Face as merged-moonshot (private: false) and was later
superseded by stage 9 at 113/384 (section 8i).

```bat
modal run modal_app.py --mode merge-moonshot --confirm SPEND --run-id santa-rsi-v1
modal run modal_app.py --mode make-soup-moonshot --confirm SPEND --run-id santa-rsi-v1
modal run modal_app.py --mode eval-soup-moonshot --confirm SPEND --run-id santa-rsi-v1 --seed 42 --eval-n 128 --hardware H200
modal run modal_app.py --mode eval-soup-moonshot --confirm SPEND --run-id santa-rsi-v1 --seed 43 --eval-n 128 --hardware H200
modal run modal_app.py --mode eval-soup-moonshot --confirm SPEND --run-id santa-rsi-v1 --seed 44 --eval-n 128 --hardware H200
modal run modal_app.py --mode diagnose-eval --confirm SPEND --run-id santa-rsi-v1
```

Stage 9 is now the winner; its merge and upload commands are in
section 8i.

## 8i. Stage 9 completion-focused iteration (adopted and published, 113/384)

Stage 9 branches from the adopted `merged-moonshot` checkpoint to target
moonshot's completion trade-off: valid-but-incomplete programs rose
30 -> 54 versus soup78 and 116 unsolved eval rows hit two of three
targets. Sampling is fixed to 2048 fresh identity-disjoint prompts x 4
candidates (1 greedy + 3 sampled at temperature 0.7), stratified by max
target into small <=100 / mid 101-1000 / large >1000 quotas of
410/819/819. Known train/eval identities and previously sampled
candidate identities, including moonshot candidates, are excluded.
`prepare-stage9` keeps the shortest verifier-solved chosen trajectory
with at most 8 steps, unlike moonshot's 7-step cap. High weight
requires a same-prompt near-miss whose valid prefix hits at least two
targets: magnitude weight small x1 / mid x2 / large x3, times step
factor x2 for <=7 steps or x1 for 8 steps, capped at 6 repeats.
Non-pair chosen trajectories are x1; unsolved gold replay is x1 and
capped at the chosen-prompt count; rejected near-miss trajectories are
counted and explicitly excluded. This is preference-weighted SFT, not
DPO. Prepare returns `ready_for_stage9` only with at least 64 large
pair prompts, at least 128 total pair prompts, and hard gold replay.
Training keeps LoRA r64 attention-only at LR 5e-05 for at most 48
steps on `lora-ep2`. Stage 9 scored 39/36/38 = 113/384, greater
than moonshot at 102/384, and is adopted. Diagnosis versus
moonshot: valid-but-incomplete 54 -> 36, format 36 -> 26,
too-many-steps 174 -> 185, arithmetic 14 -> 21, magnitude solved
24/52/26 -> 27/56/30, paired stage9-only 23 / moonshot-only 12.
`merge-stage9` writes `merged-stage9`, after which `upload-hf`
prefers it and requires stage7, stage8, moonshot, and stage9
train data. Merged-stage9 is published to Hugging Face (private: false). Check
Modal credit before sampling: 8192 generations, 4-hour timeout guard.

```bat
git pull origin work
cd competition\santa_rsi
set MODAL_IMAGE_BUILDER_VERSION=2025.06
modal run modal_app.py --mode sample-stage9 --confirm SPEND --run-id santa-rsi-v1 --seed 20261214 --sample-prompts 2048 --samples-per-prompt 4 --temperature 0.7 --curriculum stratified --hardware H200
modal run modal_app.py --mode prepare-stage9 --confirm SPEND --run-id santa-rsi-v1
modal run modal_app.py --mode train-stage9 --confirm SPEND --run-id santa-rsi-v1 --seed 42 --max-steps 48 --variant lora-ep2
modal run modal_app.py --mode eval-stage9 --confirm SPEND --run-id santa-rsi-v1 --seeds 42,43,44 --eval-n 128 --hardware H200
modal run modal_app.py --mode diagnose-eval --confirm SPEND --run-id santa-rsi-v1
```

Any `eval-*` mode accepts `--seeds 42,43,44` to load the model once, run every seed in one container, write the usual per-seed JSON/predictions files, and print one aggregate result with `per_seed` breakdown. Without `--seeds`, `--seed` keeps the single-seed result shape.

Train only if `prepare-stage9` returns `ready_for_stage9`. The
113/384 total passed the >102/384 bar, so merge and upload stage 9:

```bat
modal run modal_app.py --mode merge-stage9 --confirm SPEND --run-id santa-rsi-v1
modal run modal_app.py --mode upload-hf --confirm SPEND --run-id santa-rsi-v1 --model-repo raylao/gemma4-santa-synthetic-rsi --dataset-repo raylao/santa-synthetic-register-trajectories --public
```

Confirm the upload result `merged` ends with `merged-stage9`,
`private` is false, and `status` is complete, then verify the
Hugging Face model card shows stage 9 at 113/384 before updating
the writeup Space.

## 8j. Stage 10 completion-focused iteration (candidate, bar >113/384)

Stage 10 iterates the exact stage 9 recipe from the adopted and
published `merged-stage9` checkpoint (113/384): 2048 fresh
identity-disjoint stratified prompts x 4 candidates (1 greedy + 3 at
temperature 0.7), small/mid/large quotas 410/819/819, known and
previously sampled candidate identities excluded. `prepare-stage10`
keeps verifier-solved chosen trajectories of at most 8 steps; high
weight requires a same-prompt near-miss hitting at least two targets:
magnitude weight small x1 / mid x2 / large x3, times step factor x2
for <=7 steps or x1 for 8 steps, capped at 6 repeats. Non-pair chosen
x1, unsolved gold x1 capped at the chosen-prompt count, rejected
near-misses excluded; preference-weighted SFT, not DPO. Prepare
returns `ready_for_stage10` only with at least 64 large pair prompts,
at least 128 total pair prompts, and hard gold replay. Training is
LoRA r64 attention-only at LR 5e-05 for at most 48 steps on
`lora-ep2`. Adoption bar is strictly above stage 9: **>113/384** on
seeds 42/43/44. At or below 113/384, do not merge for promotion and
do not upload; stage 9 remains adopted and published. `merge-stage10`
writes only `merged-candidate-stage10` and is never an `upload-hf`
preference, so `upload-hf` still prefers `merged-stage9`. Check Modal
credit before sampling: 8192 generations, 4-hour timeout guard.

```bat
git pull origin work
cd competition\santa_rsi
set MODAL_IMAGE_BUILDER_VERSION=2025.06
modal run modal_app.py --mode sample-stage10 --confirm SPEND --run-id santa-rsi-v1 --seed 20261215 --sample-prompts 2048 --samples-per-prompt 4 --temperature 0.7 --curriculum stratified --hardware H200
modal run modal_app.py --mode prepare-stage10 --confirm SPEND --run-id santa-rsi-v1
modal run modal_app.py --mode train-stage10 --confirm SPEND --run-id santa-rsi-v1 --seed 42 --max-steps 48 --variant lora-ep2
modal run modal_app.py --mode eval-stage10 --confirm SPEND --run-id santa-rsi-v1 --seeds 42,43,44 --eval-n 128 --hardware H200
modal run modal_app.py --mode diagnose-eval --confirm SPEND --run-id santa-rsi-v1
```

Train only if `prepare-stage10` returns `ready_for_stage10`. Report
the aggregate eval total and diagnose output before any merge or
upload decision.
