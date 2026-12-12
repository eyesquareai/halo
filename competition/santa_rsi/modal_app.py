import json
import os
import subprocess
import time
from pathlib import Path

import modal

MODEL_ID = "google/gemma-4-26B-A4B-it"
MODEL_REVISION = "4d7ae4984b7db7de8f8457170b3f1a419ee76d52"
VOLUME_NAME = "halo-runs"
ROOT = Path("/mnt/halo/santa-rsi")
MAX_TRAIN_STEPS = 160
MAX_EVAL_ROWS = 256
MAX_SAMPLE_PROMPTS = 1024
MAX_SAMPLES_PER_PROMPT = 8
MAX_SAMPLE_GENERATIONS = 4096
MAX_STAGE2_STEPS = 80
MAX_STAGE3_STEPS = 80
MAX_STAGE4_STEPS = 80
MAX_STAGE5_STEPS = 80
MAX_STAGE6_STEPS = 80
MAX_STAGE7_STEPS = 80
MAX_STAGE8_STEPS = 80
MAX_MOONSHOT_STEPS = 48
MAX_STAGE9_STEPS = 48
MAX_STAGE10_STEPS = 48
MOONSHOT_SAMPLE_PROMPTS = 2048
MOONSHOT_SAMPLES_PER_PROMPT = 4
MOONSHOT_GENERATIONS = 8192
MOONSHOT_STRATUM_QUOTAS = {"small": 410, "mid": 819, "large": 819}
MOONSHOT_MAGNITUDE_WEIGHTS = {"small": 1, "mid": 2, "large": 3}
MIN_MOONSHOT_LARGE_PAIRS = 64
MIN_MOONSHOT_TOTAL_PAIRS = 128
STAGE9_SAMPLE_PROMPTS = 2048
STAGE9_SAMPLES_PER_PROMPT = 4
STAGE9_GENERATIONS = 8192
STAGE9_STRATUM_QUOTAS = {"small": 410, "mid": 819, "large": 819}
STAGE9_MAGNITUDE_WEIGHTS = {"small": 1, "mid": 2, "large": 3}
MIN_STAGE9_LARGE_PAIRS = 64
MIN_STAGE9_TOTAL_PAIRS = 128
STAGE10_SAMPLE_PROMPTS = 2048
STAGE10_SAMPLES_PER_PROMPT = 4
STAGE10_GENERATIONS = 8192
STAGE10_STRATUM_QUOTAS = {"small": 410, "mid": 819, "large": 819}
STAGE10_MAGNITUDE_WEIGHTS = {"small": 1, "mid": 2, "large": 3}
MIN_STAGE10_LARGE_PAIRS = 64
MIN_STAGE10_TOTAL_PAIRS = 128
MIN_PREFIX_ROWS = 64
MIN_REJECTION_SOLVED = 64
SATURATION_SOLVED_RATE = 0.80

app = modal.App("halo-santa-synthetic-rsi")
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True, version=2)
def halo_image(arch):
    return (
        modal.Image.from_registry(f"public.ecr.aws/whitecircle/halo:{arch}-1.3.0")
        .entrypoint([])
        .run_commands(
            "pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12' "
            "'whitehalo==1.3.0'"
        )
        .env(
            {
                "HALO_IN_CONTAINER": "1",
                "PYTHONPATH": "/workspace",
                "CUDA_DEVICE_MAX_CONNECTIONS": "1",
                "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
                "HF_HOME": "/mnt/halo/hf",
                "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
                "TMPDIR": "/mnt/halo/tmp",
                "HALO_DATA_ROOT": "/mnt/halo",
                "TOKENIZERS_PARALLELISM": "false",
            }
        )
        .add_local_python_source("santa_synthetic")
    )


blackwell_image = halo_image("blackwell")
hopper_image = halo_image("hopper")
hf_secret = modal.Secret.from_name("huggingface-secret")
VARIANTS = {
    "full-ep8": {"ep": 8, "peft": False, "gpu": "B200:8", "hardware": "B200"},
    "full-ep8-h200": {"ep": 8, "peft": False, "gpu": "H200:8", "hardware": "H200"},
    "lora-ep2": {"ep": 2, "peft": True, "gpu": "H200:2", "hardware": "H200"},
    "lora-ep2-b200": {"ep": 2, "peft": True, "gpu": "B200:2", "hardware": "B200"},
    "lora-ep4": {"ep": 4, "peft": True, "gpu": "H200:4", "hardware": "H200"},
    "lora-ep4-b200": {"ep": 4, "peft": True, "gpu": "B200:4", "hardware": "B200"},
}


def require_confirm(confirm):
    if confirm != "SPEND":
        raise ValueError("Pass --confirm SPEND to start a paid Modal GPU run.")


def run_dir(run_id):
    if not run_id or any(char not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_." for char in run_id):
        raise ValueError("run_id may contain only letters, digits, dot, underscore, and hyphen.")
    return ROOT / run_id


def prepare_files(run_id, seed, train_count, eval_count, max_steps, variant="full-ep8", smoke=False, train_rows_override=None, model_path=MODEL_ID, checkpoint_subdir="checkpoint", learning_rate=None, stage="stage1"):
    from santa_synthetic import generate_dataset, write_eval_jsonl, write_train_jsonl

    directory = run_dir(run_id)
    data_dir = directory / "data"
    checkpoint_dir = directory / checkpoint_subdir
    for path in (
        Path("/mnt/halo/hf/datasets"),
        Path("/mnt/halo/tmp"),
        data_dir,
        checkpoint_dir,
        directory / "eval",
    ):
        path.mkdir(parents=True, exist_ok=True)
    if variant not in VARIANTS:
        raise ValueError(f"variant must be one of {sorted(VARIANTS)}")
    spec = VARIANTS[variant]
    generated_train_rows, eval_rows = generate_dataset(seed, train_count, eval_count)
    train_rows = generated_train_rows if train_rows_override is None else train_rows_override
    train_path = data_dir / ("train.jsonl" if stage == "stage1" else f"{stage}-train.jsonl")
    eval_path = data_dir / "eval.jsonl"
    write_train_jsonl(train_rows, train_path)
    write_eval_jsonl(eval_rows, eval_path)
    pad_token = "<" + "pad>"
    max_length = 256 if smoke else 512
    batch_size = 1 if smoke else 2
    accumulation = 1 if smoke else 32 // spec["ep"]
    warmup_steps = 0 if smoke else 5
    save_strategy = "steps" if not smoke or spec["peft"] else "no"
    revision_line = f"model_revision: {MODEL_REVISION}\n" if model_path == MODEL_ID else ""
    effective_learning_rate = learning_rate or ("1.0e-04" if spec["peft"] else "1.0e-05")
    config = f"""model_name_or_path: {model_path}
{revision_line}
moe_balancing: none
dataset:
- {train_path}
conversation_field: prompt
test_size: 0.01
expert_parallel_size: {spec["ep"]}
fp32_experts: true
attn_implementation: sdpa
packing: true
max_length: {max_length}
per_device_train_batch_size: {batch_size}
per_device_eval_batch_size: 1
gradient_accumulation_steps: {accumulation}
max_steps: {max_steps}
learning_rate: {effective_learning_rate}
lr_scheduler_type: cosine
warmup_steps: {warmup_steps}
weight_decay: 0.0
max_grad_norm: 1.0
seed: {seed}
data_seed: {seed}
save_strategy: {save_strategy}
save_steps: {max_steps}
save_total_limit: 1
save_only_model: true
eval_strategy: "no"
output_dir: {checkpoint_dir}
logging_steps: 1
logging_first_step: true
report_to: none
remove_unused_columns: false
dataloader_num_workers: {0 if smoke else 2}
use_peft: {str(spec["peft"]).lower()}
{"lora_r: 64\nlora_alpha: 128\nlora_dropout: 0.0\nlora_target_modules:\n- q_proj\n- k_proj\n- v_proj\n- o_proj" if spec["peft"] else ""}
gradient_checkpointing: {str(spec["peft"]).lower()}
{"gradient_checkpointing_kwargs:\n  use_reentrant: true" if spec["peft"] else ""}
train_on_completions_only: true
assistant_message_template: "<|turn>model\\n"
pad_token: {pad_token}
"""
    config_path = directory / ("gemma4-santa-synthetic-sft.yaml" if stage == "stage1" else f"gemma4-santa-synthetic-{stage}.yaml")
    config_path.write_text(config, encoding="utf-8")
    manifest = {
        "run_id": run_id,
        "model": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "seed": seed,
        "train_rows": len(train_rows),
        "stage": stage,
        "base_checkpoint": model_path,
        "learning_rate": effective_learning_rate,
        "eval_rows": eval_count,
        "max_steps": max_steps,
        "dataset": str(train_path),
        "eval_data": str(eval_path),
        "config": str(config_path),
        "checkpoint_dir": str(checkpoint_dir),
        "synthetic_only": True,
        "variant": variant,
        "smoke": smoke,
        "max_length": max_length,
        "per_device_train_batch_size": batch_size,
        "gradient_accumulation_steps": accumulation,
        "save_strategy": save_strategy,
        "hardware": spec["hardware"],
        "gpu": spec["gpu"],
    }
    (directory / ("manifest.json" if stage == "stage1" else f"{stage}-manifest.json")).write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return directory, config_path, manifest


def train_impl(run_id, seed, train_count, eval_count, max_steps, variant="full-ep8", smoke=False, train_rows_override=None, model_path=MODEL_ID, checkpoint_subdir="checkpoint", learning_rate=None, stage="stage1"):
    step_cap = MAX_STAGE10_STEPS if stage == "stage10" else MAX_STAGE9_STEPS if stage == "stage9" else MAX_MOONSHOT_STEPS if stage == "moonshot" else MAX_STAGE8_STEPS if stage == "stage8" else MAX_STAGE7_STEPS if stage == "stage7" else MAX_STAGE6_STEPS if stage == "stage6" else MAX_STAGE5_STEPS if stage == "stage5" else MAX_STAGE4_STEPS if stage == "stage4" else MAX_STAGE3_STEPS if stage == "stage3" else MAX_STAGE2_STEPS if stage == "stage2" else MAX_TRAIN_STEPS
    if max_steps < 1 or max_steps > step_cap:
        raise ValueError(f"max_steps must be between 1 and {step_cap}.")
    started = time.time()
    directory, config_path, manifest = prepare_files(
        run_id, seed, train_count, eval_count, max_steps, variant, smoke,
        train_rows_override=train_rows_override, model_path=model_path,
        checkpoint_subdir=checkpoint_subdir, learning_rate=learning_rate, stage=stage,
    )
    volume.commit()
    command = [
        "torchrun",
        f"--nproc_per_node={VARIANTS[variant]['ep']}",
        "scripts/training/sft.py",
        str(config_path),
    ]
    (directory / ("train-command.json" if stage == "stage1" else f"{stage}-train-command.json")).write_text(
        json.dumps({"command": command, "cwd": "/workspace"}, indent=2) + "\n",
        encoding="utf-8",
    )
    volume.commit()
    subprocess.run(command, cwd="/workspace", check=True)
    result = {
        **manifest,
        "status": "complete",
        "elapsed_seconds": round(time.time() - started, 3),
        "command": command,
    }
    (directory / ("train-result.json" if stage == "stage1" else f"{stage}-train-result.json")).write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    volume.commit()
    return result


def train_function(image, gpu, timeout):
    return app.function(image=image, gpu=gpu, volumes={"/mnt/halo": volume}, secrets=[hf_secret], timeout=timeout, retries=0, max_containers=1)


@train_function(blackwell_image, "B200:8", 45 * 60)
def smoke_full_ep8(confirm: str, run_id: str, seed: int):
    require_confirm(confirm)
    return train_impl(run_id, seed, 64, 16, 1, "full-ep8", smoke=True)


@train_function(hopper_image, "H200:8", 45 * 60)
def smoke_full_ep8_h200(confirm: str, run_id: str, seed: int):
    require_confirm(confirm)
    return train_impl(run_id, seed, 64, 16, 1, "full-ep8-h200", smoke=True)


@train_function(hopper_image, "H200:2", 45 * 60)
def smoke_lora_ep2(confirm: str, run_id: str, seed: int):
    require_confirm(confirm)
    return train_impl(run_id, seed, 64, 16, 1, "lora-ep2", smoke=True)


@train_function(blackwell_image, "B200:2", 45 * 60)
def smoke_lora_ep2_b200(confirm: str, run_id: str, seed: int):
    require_confirm(confirm)
    return train_impl(run_id, seed, 64, 16, 1, "lora-ep2-b200", smoke=True)


@train_function(hopper_image, "H200:4", 45 * 60)
def smoke_lora_ep4(confirm: str, run_id: str, seed: int):
    require_confirm(confirm)
    return train_impl(run_id, seed, 64, 16, 1, "lora-ep4", smoke=True)


@train_function(blackwell_image, "B200:4", 45 * 60)
def smoke_lora_ep4_b200(confirm: str, run_id: str, seed: int):
    require_confirm(confirm)
    return train_impl(run_id, seed, 64, 16, 1, "lora-ep4-b200", smoke=True)


@train_function(blackwell_image, "B200:8", 2 * 60 * 60)
def train_full_ep8(confirm: str, run_id: str, seed: int, max_steps: int):
    require_confirm(confirm)
    return train_impl(run_id, seed, 8192, 256, max_steps, "full-ep8")


@train_function(hopper_image, "H200:8", 2 * 60 * 60)
def train_full_ep8_h200(confirm: str, run_id: str, seed: int, max_steps: int):
    require_confirm(confirm)
    return train_impl(run_id, seed, 8192, 256, max_steps, "full-ep8-h200")


@train_function(hopper_image, "H200:2", 2 * 60 * 60)
def train_lora_ep2(confirm: str, run_id: str, seed: int, max_steps: int):
    require_confirm(confirm)
    return train_impl(run_id, seed, 8192, 256, max_steps, "lora-ep2")


@train_function(blackwell_image, "B200:2", 2 * 60 * 60)
def train_lora_ep2_b200(confirm: str, run_id: str, seed: int, max_steps: int):
    require_confirm(confirm)
    return train_impl(run_id, seed, 8192, 256, max_steps, "lora-ep2-b200")


@train_function(hopper_image, "H200:4", 2 * 60 * 60)
def train_lora_ep4(confirm: str, run_id: str, seed: int, max_steps: int):
    require_confirm(confirm)
    return train_impl(run_id, seed, 8192, 256, max_steps, "lora-ep4")


@train_function(blackwell_image, "B200:4", 2 * 60 * 60)
def train_lora_ep4_b200(confirm: str, run_id: str, seed: int, max_steps: int):
    require_confirm(confirm)
    return train_impl(run_id, seed, 8192, 256, max_steps, "lora-ep4-b200")


SMOKE_FUNCTIONS = {"full-ep8": smoke_full_ep8, "full-ep8-h200": smoke_full_ep8_h200, "lora-ep2": smoke_lora_ep2, "lora-ep2-b200": smoke_lora_ep2_b200, "lora-ep4": smoke_lora_ep4, "lora-ep4-b200": smoke_lora_ep4_b200}
TRAIN_FUNCTIONS = {"full-ep8": train_full_ep8, "full-ep8-h200": train_full_ep8_h200, "lora-ep2": train_lora_ep2, "lora-ep2-b200": train_lora_ep2_b200, "lora-ep4": train_lora_ep4, "lora-ep4-b200": train_lora_ep4_b200}


def latest_checkpoint(run_id, checkpoint_subdir="checkpoint", merged_name="merged"):
    checkpoint_dir = run_dir(run_id) / checkpoint_subdir
    merged = run_dir(run_id) / merged_name
    if (merged / "config.json").exists():
        return merged
    candidates = [
        path
        for path in checkpoint_dir.glob("checkpoint-*")
        if (path / "config.json").exists() or (path / "adapter_config.json").exists()
    ]
    if not candidates:
        raise FileNotFoundError(f"No full or adapter checkpoint under {checkpoint_dir}")
    return max(candidates, key=lambda path: path.stat().st_mtime)


def latest_adapter_checkpoint(run_id, checkpoint_subdir="checkpoint"):
    checkpoint_dir = run_dir(run_id) / checkpoint_subdir
    candidates = [
        path
        for path in checkpoint_dir.glob("checkpoint-*")
        if (path / "adapter_config.json").exists()
    ]
    if not candidates:
        return latest_checkpoint(run_id, checkpoint_subdir)
    return max(candidates, key=lambda path: path.stat().st_mtime)


def load_model(resolved_model):
    import torch
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    adapter_config_path = Path(resolved_model) / "adapter_config.json"
    base_model = resolved_model
    if adapter_config_path.exists():
        adapter_config = json.loads(adapter_config_path.read_text(encoding="utf-8"))
        declared_base = adapter_config.get("base_model_name_or_path") or MODEL_ID
        base_model = declared_base if not str(declared_base).startswith("/mnt/") or Path(declared_base).exists() else MODEL_ID
    tokenizer_source = resolved_model if (Path(resolved_model) / "tokenizer_config.json").exists() else base_model
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_source)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForImageTextToText.from_pretrained(
        base_model,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map="auto",
    )
    if adapter_config_path.exists():
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, resolved_model)
    model.eval()
    return model, tokenizer, base_model


def generate_candidates(model, tokenizer, prompt_rows, samples_per_prompt, temperature):
    import torch

    candidates_by_prompt = []
    for offset in range(0, len(prompt_rows), 4):
        batch = prompt_rows[offset : offset + 4]
        prompts = [
            tokenizer.apply_chat_template(
                [{"role": "user", "content": row["prompt"]}],
                tokenize=False,
                add_generation_prompt=True,
            )
            for row in batch
        ]
        inputs = tokenizer(prompts, return_tensors="pt", padding=True).to(model.device)
        prompt_width = inputs["input_ids"].shape[1]
        with torch.no_grad():
            greedy_outputs = model.generate(
                **inputs,
                max_new_tokens=160,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
            sampled_outputs = []
            if samples_per_prompt > 1:
                sampled_outputs = model.generate(
                    **inputs,
                    max_new_tokens=160,
                    do_sample=True,
                    temperature=temperature,
                    top_p=0.95,
                    num_return_sequences=samples_per_prompt - 1,
                    pad_token_id=tokenizer.pad_token_id,
                )
        greedy_texts = [
            tokenizer.decode(output[prompt_width:], skip_special_tokens=True)
            for output in greedy_outputs
        ]
        sampled_texts = [
            tokenizer.decode(output[prompt_width:], skip_special_tokens=True)
            for output in sampled_outputs
        ]
        for index in range(len(batch)):
            start = index * (samples_per_prompt - 1)
            candidates_by_prompt.append(
                [greedy_texts[index]]
                + sampled_texts[start : start + samples_per_prompt - 1]
            )
    return candidates_by_prompt


def sample_rejection_impl(confirm, run_id, seed, sample_prompts, samples_per_prompt, temperature, curriculum, stage="stage2"):
    require_confirm(confirm)
    if sample_prompts < 1 or sample_prompts > MAX_SAMPLE_PROMPTS:
        raise ValueError(f"sample_prompts must be between 1 and {MAX_SAMPLE_PROMPTS}.")
    if samples_per_prompt < 1 or samples_per_prompt > MAX_SAMPLES_PER_PROMPT:
        raise ValueError(f"samples_per_prompt must be between 1 and {MAX_SAMPLES_PER_PROMPT}.")
    if sample_prompts * samples_per_prompt > MAX_SAMPLE_GENERATIONS:
        raise ValueError(f"sample_prompts * samples_per_prompt must be at most {MAX_SAMPLE_GENERATIONS}.")
    if not 0.5 <= temperature <= 1.2:
        raise ValueError("temperature must be between 0.5 and 1.2.")
    if curriculum not in {"standard", "mixed-hard"}:
        raise ValueError("curriculum must be standard or mixed-hard.")
    directory = run_dir(run_id)
    prior_label = "trained" if stage == "stage2" else "stage2"
    prior_eval_path = directory / "eval" / f"{prior_label}-seed42.json"
    if prior_eval_path.exists():
        prior_eval = json.loads(prior_eval_path.read_text(encoding="utf-8"))
        if prior_eval.get("solved_rate", 0) >= SATURATION_SOLVED_RATE:
            return {"run_id": run_id, "status": "skipped_saturation_gate", "prior_solved_rate": prior_eval["solved_rate"], "gate": SATURATION_SOLVED_RATE}
    import torch

    from santa_synthetic import (
        build_stage2_rows,
        generate_curriculum,
        generate_split,
        known_identities,
        select_rejection_rows,
        verify_answer,
        write_train_jsonl,
    )

    started = time.time()
    torch.manual_seed(seed)
    resolved_model = str(directory / "merged-stage2") if stage == "stage3" else str(latest_adapter_checkpoint(run_id))
    if stage == "stage3" and not (Path(resolved_model) / "config.json").exists():
        raise FileNotFoundError("Stage3 sampling requires merged-stage2; run --mode merge-stage2 first.")
    model, tokenizer, base_model = load_model(resolved_model)
    seen = known_identities()
    prompt_rows = generate_split(seed, sample_prompts, seen)
    candidates_by_prompt = generate_candidates(model, tokenizer, prompt_rows, samples_per_prompt, temperature)
    selected = select_rejection_rows(prompt_rows, candidates_by_prompt)
    all_candidates = [candidate for candidates in candidates_by_prompt for candidate in candidates]
    candidate_solved = sum(
        verify_answer(row["starts"], row["targets"], candidate)
        for row, candidates in zip(prompt_rows, candidates_by_prompt)
        for candidate in candidates
    )
    greedy_solved = sum(
        verify_answer(row["starts"], row["targets"], candidates[0])
        for row, candidates in zip(prompt_rows, candidates_by_prompt)
    )
    done_candidates = sum(
        candidate.strip().splitlines()[-1:] == ["DONE"] for candidate in all_candidates
    )
    selected_identities = {row["identity"] for row in selected}
    unsolved_gold = [row for row in prompt_rows if row["identity"] not in selected_identities]
    replay_needed = 2 * len(selected)
    hard_replay = unsolved_gold[: replay_needed // 2]
    fresh_needed = replay_needed - len(hard_replay)
    hard_fraction = 0.3 if curriculum == "mixed-hard" else 0.0
    fresh_replay = generate_curriculum(seed + 777, fresh_needed, seen, hard_fraction=hard_fraction) if fresh_needed else []
    replay_rows = hard_replay + fresh_replay
    stage_rows = build_stage2_rows(selected, replay_rows, seed)
    data_dir = directory / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    write_train_jsonl(stage_rows, data_dir / f"{stage}-train.jsonl")
    with (data_dir / ("rejection-selected.jsonl" if stage == "stage2" else f"rejection-{stage}-selected.jsonl")).open("w", encoding="utf-8") as handle:
        for row in selected:
            handle.write(json.dumps(row) + "\n")
    with (data_dir / ("rejection-candidates.jsonl" if stage == "stage2" else f"rejection-{stage}-candidates.jsonl")).open("w", encoding="utf-8") as handle:
        for row, candidates in zip(prompt_rows, candidates_by_prompt):
            handle.write(json.dumps({"identity": row["identity"], "candidates": candidates}) + "\n")
    status = f"ready_for_{stage}" if len(selected) >= MIN_REJECTION_SOLVED else "insufficient_rejection_do_not_train"
    result = {
        "run_id": run_id,
        "status": status,
        "stage": f"rejection_sampling_{stage}",
        "source_checkpoint": resolved_model,
        "base_model": base_model,
        "seed": seed,
        "sample_prompts": sample_prompts,
        "samples_per_prompt": samples_per_prompt,
        "generations": sample_prompts * samples_per_prompt,
        "temperature": temperature,
        "curriculum": curriculum,
        "unique_solved_prompts": len(selected),
        "pass_at_k_rate": len(selected) / sample_prompts if sample_prompts else 0,
        "greedy_solved_prompts": greedy_solved,
        "greedy_solved_rate": greedy_solved / sample_prompts if sample_prompts else 0,
        "candidate_solved": candidate_solved,
        "candidate_solved_rate": candidate_solved / len(all_candidates) if all_candidates else 0,
        "done_rate": done_candidates / len(all_candidates) if all_candidates else 0,
        "mean_candidate_chars": round(
            sum(len(candidate) for candidate in all_candidates) / len(all_candidates), 1
        ) if all_candidates else 0,
        "max_new_tokens": 160,
        "candidates_per_prompt": "1 greedy + sampled remainder",
        "replay_rows": len(replay_rows),
        f"{stage}_rows": len(stage_rows),
        "min_rejection_solved": MIN_REJECTION_SOLVED,
        "saturation_gate": SATURATION_SOLVED_RATE,
        "elapsed_seconds": round(time.time() - started, 3),
    }
    (directory / ("rejection-result.json" if stage == "stage2" else f"rejection-{stage}-result.json")).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    volume.commit()
    return result


def subproblem_prompt(starts, targets):
    starts_text = ", ".join(f"R{index}={value}" for index, value in enumerate(starts))
    targets_text = ", ".join(str(value) for value in targets)
    return (
        "Solve this synthetic register puzzle. "
        f"Starts: {starts_text}. "
        f"Targets: {targets_text}. "
        "Use at most 8 steps. Each step must use existing registers and "
        "one of + - * /. Division must be exact. "
        "Reply only with lines in this form: "
        "STEP1: R3 = R0 + R1 = value. End with DONE."
    )


def valid_prefix(row, candidate):
    from santa_synthetic import STEP_RE, apply_op

    registers = {index: value for index, value in enumerate(row["starts"])}
    targets = list(row["targets"])
    hit = [target for target in targets if target in registers.values()]
    best = None
    lines = [line.strip() for line in candidate.strip().splitlines() if line.strip()]
    step_lines = []
    for line in lines:
        if line == "DONE":
            break
        if len(step_lines) >= 8:
            break
        match = STEP_RE.match(line)
        if match is None:
            break
        step, dest, left_index, op, right_index, claimed = match.groups()
        dest, left_index, right_index, claimed = int(dest), int(left_index), int(right_index), int(claimed)
        if int(step) != len(step_lines) + 1 or dest in registers or dest > 15:
            break
        if left_index not in registers or right_index not in registers:
            break
        value = apply_op(registers[left_index], op, registers[right_index])
        if value is None or value != claimed:
            break
        registers[dest] = value
        step_lines.append(line)
        hit = [target for target in targets if target in registers.values()]
        if hit:
            best = (list(hit), list(step_lines))
    return best


def select_prefix_rows(prompt_rows, candidates_by_prompt):
    from santa_synthetic import select_rejection_rows, verify_answer

    full = select_rejection_rows(prompt_rows, candidates_by_prompt)
    full_identities = {row["identity"] for row in full}
    partial = []
    for row, candidates in zip(prompt_rows, candidates_by_prompt):
        if row["identity"] in full_identities:
            continue
        options = []
        for candidate in candidates:
            prefix = valid_prefix(row, candidate)
            if prefix is None:
                continue
            hit, step_lines = prefix
            if len(hit) >= len(row["targets"]):
                continue
            options.append((len(hit), -len(step_lines), hit, step_lines))
        if not options:
            continue
        _, _, hit, step_lines = max(options, key=lambda item: (item[0], item[1]))
        answer = "\n".join(step_lines + ["DONE"])
        if not verify_answer(row["starts"], hit, answer):
            continue
        partial.append({
            **row,
            "targets": hit,
            "prompt": subproblem_prompt(row["starts"], hit),
            "answer": answer,
            "identity": f"{row['starts']}|{hit}",
            "parent_identity": row["identity"],
            "targets_hit": len(hit),
            "source": "prefix_curriculum",
        })
    return full, partial


def sample_prefix_stage4_impl(confirm, run_id, seed, sample_prompts, samples_per_prompt, temperature, curriculum):
    require_confirm(confirm)
    if sample_prompts < 1 or sample_prompts > MAX_SAMPLE_PROMPTS:
        raise ValueError(f"sample_prompts must be between 1 and {MAX_SAMPLE_PROMPTS}.")
    if samples_per_prompt < 1 or samples_per_prompt > MAX_SAMPLES_PER_PROMPT:
        raise ValueError(f"samples_per_prompt must be between 1 and {MAX_SAMPLES_PER_PROMPT}.")
    if sample_prompts * samples_per_prompt > MAX_SAMPLE_GENERATIONS:
        raise ValueError(f"sample_prompts * samples_per_prompt must be at most {MAX_SAMPLE_GENERATIONS}.")
    if not 0.5 <= temperature <= 1.2:
        raise ValueError("temperature must be between 0.5 and 1.2.")
    if curriculum not in {"standard", "mixed-hard"}:
        raise ValueError("curriculum must be standard or mixed-hard.")
    directory = run_dir(run_id)
    for prior_label in ("stage3", "stage2"):
        prior_eval_path = directory / "eval" / f"{prior_label}-seed42.json"
        if prior_eval_path.exists():
            prior_eval = json.loads(prior_eval_path.read_text(encoding="utf-8"))
            if prior_eval.get("solved_rate", 0) >= SATURATION_SOLVED_RATE:
                return {"run_id": run_id, "status": "skipped_saturation_gate", "prior_solved_rate": prior_eval["solved_rate"], "gate": SATURATION_SOLVED_RATE}
            break
    merged_stage3 = directory / "merged-stage3"
    merged_stage2 = directory / "merged-stage2"
    if (merged_stage3 / "config.json").exists():
        resolved_model, source_stage = str(merged_stage3), "stage3"
    elif (merged_stage2 / "config.json").exists():
        resolved_model, source_stage = str(merged_stage2), "stage2"
    else:
        raise FileNotFoundError("Stage4 sampling requires merged-stage3 or merged-stage2; run merge-stage3 or merge-stage2 first.")
    import random

    import torch

    from santa_synthetic import (
        generate_curriculum,
        generate_split,
        known_identities,
        verify_answer,
        write_train_jsonl,
    )

    started = time.time()
    torch.manual_seed(seed)
    model, tokenizer, base_model = load_model(resolved_model)
    seen = known_identities()
    prompt_rows = generate_split(seed, sample_prompts, seen)
    candidates_by_prompt = generate_candidates(model, tokenizer, prompt_rows, samples_per_prompt, temperature)
    full, partial = select_prefix_rows(prompt_rows, candidates_by_prompt)
    weighted = [dict(row) for row in full] * 2
    for row in partial:
        weighted.extend([dict(row)] * row["targets_hit"])
    full_identities = {row["identity"] for row in full}
    unsolved_gold = [row for row in prompt_rows if row["identity"] not in full_identities]
    replay_needed = len(weighted)
    hard_replay = unsolved_gold[: replay_needed // 2]
    fresh_needed = replay_needed - len(hard_replay)
    hard_fraction = 0.3 if curriculum == "mixed-hard" else 0.0
    fresh_replay = generate_curriculum(seed + 777, fresh_needed, seen, hard_fraction=hard_fraction) if fresh_needed else []
    replay_rows = [{**row, "source": "gold_replay"} for row in hard_replay + fresh_replay]
    stage_rows = weighted + replay_rows
    random.Random(seed).shuffle(stage_rows)
    data_dir = directory / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    write_train_jsonl(stage_rows, data_dir / "stage4-train.jsonl")
    with (data_dir / "prefix-stage4-selected.jsonl").open("w", encoding="utf-8") as handle:
        for row in full + partial:
            handle.write(json.dumps(row) + "\n")
    with (data_dir / "prefix-stage4-candidates.jsonl").open("w", encoding="utf-8") as handle:
        for row, candidates in zip(prompt_rows, candidates_by_prompt):
            handle.write(json.dumps({"identity": row["identity"], "candidates": candidates}) + "\n")
    all_candidates = [candidate for candidates in candidates_by_prompt for candidate in candidates]
    candidate_solved = sum(
        verify_answer(row["starts"], row["targets"], candidate)
        for row, candidates in zip(prompt_rows, candidates_by_prompt)
        for candidate in candidates
    )
    greedy_solved = sum(
        verify_answer(row["starts"], row["targets"], candidates[0])
        for row, candidates in zip(prompt_rows, candidates_by_prompt)
    )
    ready = len(full) >= MIN_REJECTION_SOLVED and len(partial) >= MIN_PREFIX_ROWS
    result = {
        "run_id": run_id,
        "status": "ready_for_stage4" if ready else "insufficient_prefix_do_not_train",
        "stage": "prefix_curriculum_stage4",
        "source_checkpoint": resolved_model,
        "source_stage": source_stage,
        "base_model": base_model,
        "seed": seed,
        "sample_prompts": sample_prompts,
        "samples_per_prompt": samples_per_prompt,
        "generations": sample_prompts * samples_per_prompt,
        "temperature": temperature,
        "curriculum": curriculum,
        "unique_solved_prompts": len(full),
        "pass_at_k_rate": len(full) / sample_prompts if sample_prompts else 0,
        "partial_prefix_prompts": len(partial),
        "partial_targets_hit": sum(row["targets_hit"] for row in partial),
        "greedy_solved_prompts": greedy_solved,
        "greedy_solved_rate": greedy_solved / sample_prompts if sample_prompts else 0,
        "candidate_solved": candidate_solved,
        "candidate_solved_rate": candidate_solved / len(all_candidates) if all_candidates else 0,
        "weighted_selected_rows": len(weighted),
        "replay_rows": len(replay_rows),
        "stage4_rows": len(stage_rows),
        "min_rejection_solved": MIN_REJECTION_SOLVED,
        "min_prefix_rows": MIN_PREFIX_ROWS,
        "saturation_gate": SATURATION_SOLVED_RATE,
        "elapsed_seconds": round(time.time() - started, 3),
    }
    (directory / "rejection-stage4-result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    volume.commit()
    return result


def prepare_stage5_impl(confirm, run_id):
    require_confirm(confirm)
    import random

    from santa_synthetic import generate_split, known_identities, select_rejection_rows, write_train_jsonl

    directory = run_dir(run_id)
    stage4_result = json.loads((directory / "rejection-stage4-result.json").read_text(encoding="utf-8"))
    seed = stage4_result["seed"]
    sample_prompts = stage4_result["sample_prompts"]
    prompt_rows = generate_split(seed, sample_prompts, known_identities())
    candidate_rows = [
        json.loads(line)
        for line in (directory / "data" / "prefix-stage4-candidates.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if [row["identity"] for row in candidate_rows] != [row["identity"] for row in prompt_rows]:
        raise ValueError("Stage4 candidate identities do not match regenerated prompts.")
    selected = select_rejection_rows(prompt_rows, [row["candidates"] for row in candidate_rows])
    selected_identities = {row["identity"] for row in selected}
    short_solved = [
        row for row in selected
        if len([line for line in row["answer"].splitlines() if line.strip()]) - 1 <= 6
    ]
    unsolved_gold = [row for row in prompt_rows if row["identity"] not in selected_identities]
    rows = [dict(row) for row in short_solved] + [dict(row) for row in unsolved_gold] * 2
    random.Random(seed).shuffle(rows)
    data_dir = directory / "data"
    write_train_jsonl(rows, data_dir / "stage5-train.jsonl")
    result = {
        "run_id": run_id,
        "status": "ready_for_stage5" if len(short_solved) >= MIN_REJECTION_SOLVED and unsolved_gold else "insufficient_stage5_do_not_train",
        "stage": "hard_full_completion_stage5",
        "source_checkpoint": str(directory / "merged-stage3"),
        "seed": seed,
        "sample_prompts": sample_prompts,
        "unique_solved_prompts": len(selected),
        "short_solved_rows": len(short_solved),
        "unsolved_gold_prompts": len(unsolved_gold),
        "stage5_rows": len(rows),
    }
    (directory / "rejection-stage5-result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    volume.commit()
    return result


@app.function(image=hopper_image, cpu=2, memory=4096, volumes={"/mnt/halo": volume}, timeout=30 * 60, retries=0, max_containers=1)
def prepare_stage5(confirm: str, run_id: str):
    return prepare_stage5_impl(confirm, run_id)


def prepare_stage7_impl(confirm, run_id):
    require_confirm(confirm)
    import random

    from santa_synthetic import generate_split, known_identities, select_rejection_rows, verify_answer, write_train_jsonl

    directory = run_dir(run_id)
    stage4_result = json.loads((directory / "rejection-stage4-result.json").read_text(encoding="utf-8"))
    if stage4_result.get("source_stage") != "stage3" or not str(stage4_result.get("source_checkpoint", "")).endswith("merged-stage3"):
        raise ValueError("Stage7 requires stage4 candidates sampled from merged-stage3.")
    seed = stage4_result["seed"]
    sample_prompts = stage4_result["sample_prompts"]
    seen = known_identities()
    prompt_rows = generate_split(seed, sample_prompts, set(seen))
    if {row["identity"] for row in prompt_rows} & seen:
        raise ValueError("Stage7 prompts overlap known train/eval identities.")
    candidate_rows = [
        json.loads(line)
        for line in (directory / "data" / "prefix-stage4-candidates.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if [row["identity"] for row in candidate_rows] != [row["identity"] for row in prompt_rows]:
        raise ValueError("Stage4 candidate identities do not match regenerated prompts.")
    candidates_by_prompt = [row["candidates"] for row in candidate_rows]
    selected = select_rejection_rows(prompt_rows, candidates_by_prompt)
    selected_by_identity = {row["identity"]: row for row in selected}
    pair_identities = set()
    rejected_near_misses = 0
    rejected_answers = set()
    hard_candidates = []
    for row, candidates in zip(prompt_rows, candidates_by_prompt):
        near_miss_hits = 0
        for candidate in candidates:
            answer = candidate.strip()
            if verify_answer(row["starts"], row["targets"], answer):
                continue
            prefix = valid_prefix(row, candidate)
            if prefix is not None and len(prefix[0]) >= 2:
                near_miss_hits = max(near_miss_hits, len(prefix[0]))
                rejected_near_misses += 1
                rejected_answers.add((row["identity"], answer))
        if row["identity"] in selected_by_identity:
            if near_miss_hits >= 2:
                pair_identities.add(row["identity"])
        else:
            hard_candidates.append((near_miss_hits, max(row["targets"]), row["identity"], row))
    hard_candidates.sort(key=lambda item: (-item[0], -item[1], item[2]))
    hard_gold = [item[3] for item in hard_candidates[: len(selected)]]
    rows = []
    for row in selected:
        weight = 4 if row["identity"] in pair_identities else 2
        rows.extend([dict(row, source="preference_weighted_chosen")] * weight)
    rows.extend(dict(row, source="hard_gold_replay") for row in hard_gold)
    if any((row["identity"], row["answer"].strip()) in rejected_answers for row in rows):
        raise ValueError("Rejected near-miss trajectory leaked into stage7 SFT rows.")
    random.Random(seed).shuffle(rows)
    data_dir = directory / "data"
    write_train_jsonl(rows, data_dir / "stage7-train.jsonl")
    result = {
        "run_id": run_id,
        "status": "ready_for_stage7" if len(pair_identities) >= MIN_REJECTION_SOLVED and hard_gold else "insufficient_stage7_do_not_train",
        "stage": "preference_weighted_sft_stage7",
        "method": "preference_weighted_sft_not_dpo",
        "source_checkpoint": str(directory / "merged-stage3"),
        "seed": seed,
        "sample_prompts": sample_prompts,
        "unique_solved_prompts": len(selected),
        "preference_pair_prompts": len(pair_identities),
        "rejected_near_miss_candidates_excluded": rejected_near_misses,
        "chosen_weight_with_near_miss": 4,
        "chosen_weight_without_near_miss": 2,
        "hard_gold_prompts": len(hard_gold),
        "hard_gold_weight": 1,
        "stage7_rows": len(rows),
    }
    (directory / "rejection-stage7-result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    volume.commit()
    return result


@app.function(image=hopper_image, cpu=2, memory=4096, volumes={"/mnt/halo": volume}, timeout=30 * 60, retries=0, max_containers=1)
def prepare_stage7(confirm: str, run_id: str):
    return prepare_stage7_impl(confirm, run_id)


def sample_stage8_impl(confirm, run_id, seed, sample_prompts, samples_per_prompt, temperature, curriculum):
    require_confirm(confirm)
    if sample_prompts != 1024 or samples_per_prompt != 4 or temperature != 0.7 or curriculum != "standard":
        raise ValueError("Stage8 sampling is fixed to 1024 prompts x 4 candidates at temperature 0.7, standard curriculum.")
    directory = run_dir(run_id)
    prior_eval_path = directory / "eval" / "stage7-seed42.json"
    if prior_eval_path.exists():
        prior_eval = json.loads(prior_eval_path.read_text(encoding="utf-8"))
        if prior_eval.get("solved_rate", 0) >= SATURATION_SOLVED_RATE:
            return {"run_id": run_id, "status": "skipped_saturation_gate", "prior_solved_rate": prior_eval["solved_rate"], "gate": SATURATION_SOLVED_RATE}
    resolved_model = str(directory / "merged-stage7")
    if not (Path(resolved_model) / "config.json").exists():
        raise FileNotFoundError("Stage8 sampling requires merged-stage7; run --mode merge-stage7 first.")
    import torch

    from santa_synthetic import generate_split, known_identities, select_rejection_rows, verify_answer

    started = time.time()
    torch.manual_seed(seed)
    model, tokenizer, base_model = load_model(resolved_model)
    seen = known_identities()
    data_dir = directory / "data"
    if data_dir.exists():
        for candidate_path in data_dir.glob("*candidates.jsonl"):
            if candidate_path.name == "stage8-candidates.jsonl":
                continue
            for line in candidate_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    identity = json.loads(line).get("identity")
                    if identity:
                        seen.add(identity)
    prompt_rows = generate_split(seed, sample_prompts, set(seen))
    if {row["identity"] for row in prompt_rows} & seen:
        raise ValueError("Stage8 prompts overlap known or previously sampled identities.")
    candidates_by_prompt = generate_candidates(model, tokenizer, prompt_rows, samples_per_prompt, temperature)
    selected = select_rejection_rows(prompt_rows, candidates_by_prompt)
    all_candidates = [candidate for candidates in candidates_by_prompt for candidate in candidates]
    candidate_solved = sum(
        verify_answer(row["starts"], row["targets"], candidate)
        for row, candidates in zip(prompt_rows, candidates_by_prompt)
        for candidate in candidates
    )
    greedy_solved = sum(
        verify_answer(row["starts"], row["targets"], candidates[0])
        for row, candidates in zip(prompt_rows, candidates_by_prompt)
    )
    data_dir.mkdir(parents=True, exist_ok=True)
    with (data_dir / "stage8-prompts.jsonl").open("w", encoding="utf-8") as handle:
        for row in prompt_rows:
            handle.write(json.dumps(row) + "\n")
    with (data_dir / "stage8-candidates.jsonl").open("w", encoding="utf-8") as handle:
        for row, candidates in zip(prompt_rows, candidates_by_prompt):
            handle.write(json.dumps({"identity": row["identity"], "candidates": candidates}) + "\n")
    result = {
        "run_id": run_id,
        "status": "sampled_ready_for_prepare_stage8" if len(selected) >= MIN_REJECTION_SOLVED else "insufficient_stage8_do_not_prepare",
        "stage": "fresh_preference_sampling_stage8",
        "source_checkpoint": resolved_model,
        "source_stage": "stage7",
        "base_model": base_model,
        "seed": seed,
        "sample_prompts": sample_prompts,
        "samples_per_prompt": samples_per_prompt,
        "generations": sample_prompts * samples_per_prompt,
        "temperature": temperature,
        "curriculum": curriculum,
        "candidates_per_prompt": "1 greedy + 3 sampled",
        "unique_solved_prompts": len(selected),
        "pass_at_k_rate": len(selected) / sample_prompts,
        "greedy_solved_prompts": greedy_solved,
        "greedy_solved_rate": greedy_solved / sample_prompts,
        "candidate_solved": candidate_solved,
        "candidate_solved_rate": candidate_solved / len(all_candidates),
        "min_rejection_solved": MIN_REJECTION_SOLVED,
        "saturation_gate": SATURATION_SOLVED_RATE,
        "elapsed_seconds": round(time.time() - started, 3),
    }
    (directory / "sampling-stage8-result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    volume.commit()
    return result


def prepare_stage8_impl(confirm, run_id):
    require_confirm(confirm)
    import random

    from santa_synthetic import known_identities, select_rejection_rows, verify_answer, write_train_jsonl

    directory = run_dir(run_id)
    sampling = json.loads((directory / "sampling-stage8-result.json").read_text(encoding="utf-8"))
    if sampling.get("source_stage") != "stage7" or not str(sampling.get("source_checkpoint", "")).endswith("merged-stage7"):
        raise ValueError("Stage8 requires fresh candidates sampled from merged-stage7.")
    if sampling.get("sample_prompts") != 1024 or sampling.get("samples_per_prompt") != 4 or sampling.get("temperature") != 0.7 or sampling.get("curriculum") != "standard":
        raise ValueError("Stage8 sampling configuration does not match 1024x4 at temperature 0.7, standard curriculum.")
    seed = sampling["seed"]
    prompt_rows = [
        json.loads(line)
        for line in (directory / "data" / "stage8-prompts.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    candidate_rows = [
        json.loads(line)
        for line in (directory / "data" / "stage8-candidates.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if len(prompt_rows) != 1024 or len(candidate_rows) != 1024:
        raise ValueError("Stage8 requires exactly 1024 prompt and candidate rows.")
    identities = [row["identity"] for row in prompt_rows]
    if len(set(identities)) != len(identities):
        raise ValueError("Stage8 prompt identities are not unique.")
    if set(identities) & known_identities():
        raise ValueError("Stage8 prompts overlap known train/eval identities.")
    if [row["identity"] for row in candidate_rows] != identities:
        raise ValueError("Stage8 candidate identities do not match sampled prompts.")
    if any(len(row["candidates"]) != 4 for row in candidate_rows):
        raise ValueError("Stage8 requires exactly 4 candidates per prompt.")
    candidates_by_prompt = [row["candidates"] for row in candidate_rows]
    selected = select_rejection_rows(prompt_rows, candidates_by_prompt)
    selected_by_identity = {row["identity"]: row for row in selected}
    pair_identities = set()
    rejected_near_misses = 0
    rejected_answers = set()
    hard_candidates = []
    for row, candidates in zip(prompt_rows, candidates_by_prompt):
        near_miss_hits = 0
        for candidate in candidates:
            answer = candidate.strip()
            if verify_answer(row["starts"], row["targets"], answer):
                continue
            prefix = valid_prefix(row, candidate)
            if prefix is not None and len(prefix[0]) >= 2:
                near_miss_hits = max(near_miss_hits, len(prefix[0]))
                rejected_near_misses += 1
                rejected_answers.add((row["identity"], answer))
        if row["identity"] in selected_by_identity:
            if near_miss_hits >= 2:
                pair_identities.add(row["identity"])
        else:
            hard_candidates.append((near_miss_hits, max(row["targets"]), row["identity"], row))
    hard_candidates.sort(key=lambda item: (-item[0], -item[1], item[2]))
    hard_gold = [item[3] for item in hard_candidates[: len(selected)]]
    rows = []
    for row in selected:
        weight = 4 if row["identity"] in pair_identities else 2
        rows.extend([dict(row, source="preference_weighted_chosen")] * weight)
    rows.extend(dict(row, source="hard_gold_replay") for row in hard_gold)
    if any((row["identity"], row["answer"].strip()) in rejected_answers for row in rows):
        raise ValueError("Rejected near-miss trajectory leaked into stage8 SFT rows.")
    random.Random(seed).shuffle(rows)
    write_train_jsonl(rows, directory / "data" / "stage8-train.jsonl")
    ready = len(selected) >= MIN_REJECTION_SOLVED and len(pair_identities) >= MIN_REJECTION_SOLVED and bool(hard_gold)
    result = {
        "run_id": run_id,
        "status": "ready_for_stage8" if ready else "insufficient_stage8_do_not_train",
        "stage": "preference_weighted_sft_stage8",
        "method": "preference_weighted_sft_not_dpo",
        "source_checkpoint": str(directory / "merged-stage7"),
        "seed": seed,
        "sample_prompts": len(prompt_rows),
        "unique_solved_prompts": len(selected),
        "preference_pair_prompts": len(pair_identities),
        "rejected_near_miss_candidates_excluded": rejected_near_misses,
        "chosen_weight_with_near_miss": 4,
        "chosen_weight_without_near_miss": 2,
        "hard_gold_prompts": len(hard_gold),
        "hard_gold_weight": 1,
        "stage8_rows": len(rows),
        "min_chosen_prompts": MIN_REJECTION_SOLVED,
        "min_preference_pair_prompts": MIN_REJECTION_SOLVED,
    }
    (directory / "rejection-stage8-result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    volume.commit()
    return result


@app.function(image=hopper_image, cpu=2, memory=4096, volumes={"/mnt/halo": volume}, timeout=30 * 60, retries=0, max_containers=1)
def prepare_stage8(confirm: str, run_id: str):
    return prepare_stage8_impl(confirm, run_id)


def magnitude_stratum(targets):
    maximum = max(targets)
    if maximum <= 100:
        return "small"
    if maximum <= 1000:
        return "mid"
    return "large"


def generate_stratified_prompts(seed, seen, quotas_config):
    import random

    from santa_synthetic import make_puzzle

    rng = random.Random(seed)
    quotas = dict(quotas_config)
    rows = []
    while any(quotas.values()):
        puzzle = make_puzzle(rng)
        if puzzle is None or puzzle["identity"] in seen:
            continue
        stratum = magnitude_stratum(puzzle["targets"])
        if quotas[stratum] == 0:
            continue
        quotas[stratum] -= 1
        seen.add(puzzle["identity"])
        rows.append({**puzzle, "stratum": stratum})
    random.Random(seed + 1).shuffle(rows)
    return rows


def generate_moonshot_prompts(seed, seen):
    return generate_stratified_prompts(seed, seen, MOONSHOT_STRATUM_QUOTAS)


def answer_step_count(answer):
    lines = [line.strip() for line in answer.strip().splitlines() if line.strip()]
    return len(lines) - 1 if lines and lines[-1] == "DONE" else len(lines)


def build_preference_rows(prompt_rows, candidates_by_prompt, seed, *, quotas, magnitude_weights, max_chosen_steps, favored_max_steps, source_prefix, rows_key):
    import random

    from santa_synthetic import verify_answer

    if len(prompt_rows) != len(candidates_by_prompt):
        raise ValueError("Preference prompt and candidate counts differ.")
    strata = {
        name: {
            "prompts": 0,
            "unique_solved_prompts": 0,
            "chosen_prompts": 0,
            "preference_pair_prompts": 0,
            "weighted_chosen_rows": 0,
            "hard_gold_prompts": 0,
        }
        for name in quotas
    }
    chosen = []
    hard_candidates = []
    rejected_near_misses = 0
    rejected_answers = set()
    for row, candidates in zip(prompt_rows, candidates_by_prompt):
        stratum = magnitude_stratum(row["targets"])
        strata[stratum]["prompts"] += 1
        solved = []
        near_miss_hits = 0
        for candidate in candidates:
            answer = candidate.strip()
            if verify_answer(row["starts"], row["targets"], answer):
                if answer not in solved:
                    solved.append(answer)
                continue
            prefix = valid_prefix(row, candidate)
            if prefix is not None and len(prefix[0]) >= 2:
                near_miss_hits = max(near_miss_hits, len(prefix[0]))
                rejected_near_misses += 1
                rejected_answers.add((row["identity"], answer))
        if solved:
            strata[stratum]["unique_solved_prompts"] += 1
        eligible = [answer for answer in solved if answer_step_count(answer) <= max_chosen_steps]
        if not eligible:
            if not solved:
                hard_candidates.append((near_miss_hits, magnitude_weights[stratum], max(row["targets"]), row["identity"], row))
            continue
        answer = min(eligible, key=lambda text: (answer_step_count(text), text))
        steps = answer_step_count(answer)
        pair = near_miss_hits >= 2
        if pair:
            weight = magnitude_weights[stratum] * (2 if steps <= favored_max_steps else 1)
            weight = min(weight, 6)
            strata[stratum]["preference_pair_prompts"] += 1
        else:
            weight = 1
        strata[stratum]["chosen_prompts"] += 1
        strata[stratum]["weighted_chosen_rows"] += weight
        chosen.append(({**row, "answer": answer, "source": f"{source_prefix}_preference_weighted_chosen"}, weight))
    hard_candidates.sort(key=lambda item: (-item[0], -item[1], -item[2], item[3]))
    hard_gold = [item[4] for item in hard_candidates[: len(chosen)]]
    for row in hard_gold:
        strata[magnitude_stratum(row["targets"])]["hard_gold_prompts"] += 1
    rows = []
    for row, weight in chosen:
        rows.extend([dict(row)] * weight)
    rows.extend(dict(row, source=f"{source_prefix}_hard_gold_replay") for row in hard_gold)
    if any((row["identity"], row["answer"].strip()) in rejected_answers for row in rows):
        raise ValueError(f"Rejected near-miss trajectory leaked into {source_prefix} SFT rows.")
    random.Random(seed).shuffle(rows)
    stats = {
        "strata": strata,
        "unique_solved_prompts": sum(item["unique_solved_prompts"] for item in strata.values()),
        "chosen_prompts": sum(item["chosen_prompts"] for item in strata.values()),
        "preference_pair_prompts": sum(item["preference_pair_prompts"] for item in strata.values()),
        "large_preference_pair_prompts": strata["large"]["preference_pair_prompts"],
        "rejected_near_miss_candidates_excluded": rejected_near_misses,
        "hard_gold_prompts": len(hard_gold),
        rows_key: len(rows),
    }
    return rows, stats


def build_moonshot_rows(prompt_rows, candidates_by_prompt, seed):
    return build_preference_rows(prompt_rows, candidates_by_prompt, seed, quotas=MOONSHOT_STRATUM_QUOTAS, magnitude_weights=MOONSHOT_MAGNITUDE_WEIGHTS, max_chosen_steps=7, favored_max_steps=6, source_prefix="moonshot", rows_key="moonshot_rows")


def build_stage9_rows(prompt_rows, candidates_by_prompt, seed):
    return build_preference_rows(prompt_rows, candidates_by_prompt, seed, quotas=STAGE9_STRATUM_QUOTAS, magnitude_weights=STAGE9_MAGNITUDE_WEIGHTS, max_chosen_steps=8, favored_max_steps=7, source_prefix="stage9", rows_key="stage9_rows")


def build_stage10_rows(prompt_rows, candidates_by_prompt, seed):
    return build_preference_rows(prompt_rows, candidates_by_prompt, seed, quotas=STAGE10_STRATUM_QUOTAS, magnitude_weights=STAGE10_MAGNITUDE_WEIGHTS, max_chosen_steps=8, favored_max_steps=7, source_prefix="stage10", rows_key="stage10_rows")


def sample_stratified_impl(confirm, run_id, seed, sample_prompts, samples_per_prompt, temperature, curriculum, *, stage_key, display_name, source_dir, source_stage, source_solved, quotas, generations, min_large_pairs, min_total_pairs, adoption_bar, target, build_rows, stage_name):
    require_confirm(confirm)
    if sample_prompts != sum(quotas.values()) or samples_per_prompt != 4 or temperature != 0.7 or curriculum != "stratified":
        raise ValueError(f"{display_name} sampling is fixed to {sum(quotas.values())} stratified prompts x 4 candidates at temperature 0.7.")
    directory = run_dir(run_id)
    resolved_model = str(directory / source_dir)
    if not (Path(resolved_model) / "config.json").exists():
        raise FileNotFoundError(f"{display_name} sampling requires {source_dir}; run its merge mode first.")
    import torch

    from santa_synthetic import known_identities, verify_answer

    started = time.time()
    torch.manual_seed(seed)
    model, tokenizer, base_model = load_model(resolved_model)
    seen = known_identities()
    data_dir = directory / "data"
    if data_dir.exists():
        for candidate_path in data_dir.glob("*candidates.jsonl"):
            if candidate_path.name == f"{stage_key}-candidates.jsonl":
                continue
            for line in candidate_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    identity = json.loads(line).get("identity")
                    if identity:
                        seen.add(identity)
    prompt_rows = generate_stratified_prompts(seed, set(seen), quotas)
    if {row["identity"] for row in prompt_rows} & seen:
        raise ValueError(f"{display_name} prompts overlap known or previously sampled identities.")
    candidates_by_prompt = generate_candidates(model, tokenizer, prompt_rows, samples_per_prompt, temperature)
    _, stats = build_rows(prompt_rows, candidates_by_prompt, seed)
    all_candidates = [candidate for candidates in candidates_by_prompt for candidate in candidates]
    candidate_solved = sum(verify_answer(row["starts"], row["targets"], candidate) for row, candidates in zip(prompt_rows, candidates_by_prompt) for candidate in candidates)
    greedy_solved = sum(verify_answer(row["starts"], row["targets"], candidates[0]) for row, candidates in zip(prompt_rows, candidates_by_prompt))
    data_dir.mkdir(parents=True, exist_ok=True)
    with (data_dir / f"{stage_key}-prompts.jsonl").open("w", encoding="utf-8") as handle:
        for row in prompt_rows:
            handle.write(json.dumps(row) + "\n")
    with (data_dir / f"{stage_key}-candidates.jsonl").open("w", encoding="utf-8") as handle:
        for row, candidates in zip(prompt_rows, candidates_by_prompt):
            handle.write(json.dumps({"identity": row["identity"], "candidates": candidates}) + "\n")
    ready = stats["large_preference_pair_prompts"] >= min_large_pairs and stats["preference_pair_prompts"] >= min_total_pairs
    result = {
        "run_id": run_id,
        "status": f"sampled_ready_for_prepare_{stage_key}" if ready else f"sampled_insufficient_{stage_key}_pairs_do_not_train",
        "stage": stage_name,
        "source_checkpoint": resolved_model,
        "source_stage": source_stage,
        "source_solved": source_solved,
        "base_model": base_model,
        "seed": seed,
        "sample_prompts": sample_prompts,
        "samples_per_prompt": samples_per_prompt,
        "generations": generations,
        "temperature": temperature,
        "curriculum": curriculum,
        "stratum_quotas": quotas,
        "candidates_per_prompt": "1 greedy + 3 sampled",
        "pass_at_k_rate": stats["unique_solved_prompts"] / sample_prompts,
        "greedy_solved_prompts": greedy_solved,
        "greedy_solved_rate": greedy_solved / sample_prompts,
        "candidate_solved": candidate_solved,
        "candidate_solved_rate": candidate_solved / len(all_candidates),
        "min_large_preference_pair_prompts": min_large_pairs,
        "min_total_preference_pair_prompts": min_total_pairs,
        "adoption_bar": adoption_bar,
        "elapsed_seconds": round(time.time() - started, 3),
        **stats,
    }
    if target:
        result["target"] = target
    (directory / f"sampling-{stage_key}-result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    volume.commit()
    return result


def sample_moonshot_impl(confirm, run_id, seed, sample_prompts, samples_per_prompt, temperature, curriculum):
    return sample_stratified_impl(confirm, run_id, seed, sample_prompts, samples_per_prompt, temperature, curriculum, stage_key="moonshot", display_name="Moonshot", source_dir="merged-candidate-soup78", source_stage="soup78", source_solved="99/384", quotas=MOONSHOT_STRATUM_QUOTAS, generations=MOONSHOT_GENERATIONS, min_large_pairs=MIN_MOONSHOT_LARGE_PAIRS, min_total_pairs=MIN_MOONSHOT_TOTAL_PAIRS, adoption_bar=">99/384", target=">120/384", build_rows=build_moonshot_rows, stage_name="stratified_preference_sampling_moonshot")


def sample_stage9_impl(confirm, run_id, seed, sample_prompts, samples_per_prompt, temperature, curriculum):
    return sample_stratified_impl(confirm, run_id, seed, sample_prompts, samples_per_prompt, temperature, curriculum, stage_key="stage9", display_name="Stage9", source_dir="merged-moonshot", source_stage="moonshot", source_solved="102/384", quotas=STAGE9_STRATUM_QUOTAS, generations=STAGE9_GENERATIONS, min_large_pairs=MIN_STAGE9_LARGE_PAIRS, min_total_pairs=MIN_STAGE9_TOTAL_PAIRS, adoption_bar=">102/384", target=None, build_rows=build_stage9_rows, stage_name="completion_preference_sampling_stage9")


def sample_stage10_impl(confirm, run_id, seed, sample_prompts, samples_per_prompt, temperature, curriculum):
    return sample_stratified_impl(confirm, run_id, seed, sample_prompts, samples_per_prompt, temperature, curriculum, stage_key="stage10", display_name="Stage10", source_dir="merged-stage9", source_stage="stage9", source_solved="113/384", quotas=STAGE10_STRATUM_QUOTAS, generations=STAGE10_GENERATIONS, min_large_pairs=MIN_STAGE10_LARGE_PAIRS, min_total_pairs=MIN_STAGE10_TOTAL_PAIRS, adoption_bar=">113/384", target=None, build_rows=build_stage10_rows, stage_name="completion_preference_sampling_stage10")


def prepare_stratified_impl(confirm, run_id, *, stage_key, display_name, source_dir, source_stage, source_solved, quotas, magnitude_weights, min_large_pairs, min_total_pairs, adoption_bar, target, build_rows, stage_name, chosen_max_steps, step_weight):
    require_confirm(confirm)
    from santa_synthetic import known_identities, write_train_jsonl

    directory = run_dir(run_id)
    sampling = json.loads((directory / f"sampling-{stage_key}-result.json").read_text(encoding="utf-8"))
    if sampling.get("source_stage") != source_stage or not str(sampling.get("source_checkpoint", "")).endswith(source_dir):
        raise ValueError(f"{display_name} requires fresh candidates sampled from {source_dir}.")
    if sampling.get("sample_prompts") != sum(quotas.values()) or sampling.get("samples_per_prompt") != 4 or sampling.get("temperature") != 0.7 or sampling.get("curriculum") != "stratified":
        raise ValueError(f"{display_name} sampling configuration does not match {sum(quotas.values())}x4 stratified at temperature 0.7.")
    seed = sampling["seed"]
    prompt_rows = [json.loads(line) for line in (directory / "data" / f"{stage_key}-prompts.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    candidate_rows = [json.loads(line) for line in (directory / "data" / f"{stage_key}-candidates.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(prompt_rows) != sum(quotas.values()) or len(candidate_rows) != sum(quotas.values()):
        raise ValueError(f"{display_name} requires exactly {sum(quotas.values())} prompt and candidate rows.")
    identities = [row["identity"] for row in prompt_rows]
    if len(set(identities)) != len(identities):
        raise ValueError(f"{display_name} prompt identities are not unique.")
    if set(identities) & known_identities():
        raise ValueError(f"{display_name} prompts overlap known train/eval identities.")
    if [row["identity"] for row in candidate_rows] != identities:
        raise ValueError(f"{display_name} candidate identities do not match sampled prompts.")
    if any(len(row["candidates"]) != 4 for row in candidate_rows):
        raise ValueError(f"{display_name} requires exactly 4 candidates per prompt.")
    observed_quotas = {name: 0 for name in quotas}
    for row in prompt_rows:
        stratum = magnitude_stratum(row["targets"])
        if row.get("stratum") != stratum:
            raise ValueError(f"{display_name} prompt stratum does not match its max target.")
        observed_quotas[stratum] += 1
    if observed_quotas != quotas:
        raise ValueError(f"{display_name} stratum quotas differ: {observed_quotas}")
    rows, stats = build_rows(prompt_rows, [row["candidates"] for row in candidate_rows], seed)
    write_train_jsonl(rows, directory / "data" / f"{stage_key}-train.jsonl")
    ready = stats["large_preference_pair_prompts"] >= min_large_pairs and stats["preference_pair_prompts"] >= min_total_pairs and bool(stats["hard_gold_prompts"])
    result = {
        "run_id": run_id,
        "status": f"ready_for_{stage_key}" if ready else f"insufficient_{stage_key}_do_not_train",
        "stage": stage_name,
        "method": "preference_weighted_sft_not_dpo",
        "source_checkpoint": str(directory / source_dir),
        "source_stage": source_stage,
        "source_solved": source_solved,
        "seed": seed,
        "sample_prompts": len(prompt_rows),
        "stratum_quotas": quotas,
        "magnitude_weights": magnitude_weights,
        "chosen_max_steps": chosen_max_steps,
        "step_weight": step_weight,
        "pair_weight_cap": 6,
        "chosen_weight_without_near_miss": 1,
        "hard_gold_weight": 1,
        "hard_gold_cap": "chosen_prompts",
        "min_large_preference_pair_prompts": min_large_pairs,
        "min_total_preference_pair_prompts": min_total_pairs,
        "adoption_bar": adoption_bar,
        **stats,
    }
    if target:
        result["target"] = target
    (directory / f"rejection-{stage_key}-result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    volume.commit()
    return result


def prepare_moonshot_impl(confirm, run_id):
    return prepare_stratified_impl(confirm, run_id, stage_key="moonshot", display_name="Moonshot", source_dir="merged-candidate-soup78", source_stage="soup78", source_solved="99/384", quotas=MOONSHOT_STRATUM_QUOTAS, magnitude_weights=MOONSHOT_MAGNITUDE_WEIGHTS, min_large_pairs=MIN_MOONSHOT_LARGE_PAIRS, min_total_pairs=MIN_MOONSHOT_TOTAL_PAIRS, adoption_bar=">99/384", target=">120/384", build_rows=build_moonshot_rows, stage_name="stratified_preference_weighted_sft_moonshot", chosen_max_steps=7, step_weight={"<=6": 2, "7": 1, "8": 0})


def prepare_stage9_impl(confirm, run_id):
    return prepare_stratified_impl(confirm, run_id, stage_key="stage9", display_name="Stage9", source_dir="merged-moonshot", source_stage="moonshot", source_solved="102/384", quotas=STAGE9_STRATUM_QUOTAS, magnitude_weights=STAGE9_MAGNITUDE_WEIGHTS, min_large_pairs=MIN_STAGE9_LARGE_PAIRS, min_total_pairs=MIN_STAGE9_TOTAL_PAIRS, adoption_bar=">102/384", target=None, build_rows=build_stage9_rows, stage_name="completion_preference_weighted_sft_stage9", chosen_max_steps=8, step_weight={"<=7": 2, "8": 1})


def prepare_stage10_impl(confirm, run_id):
    return prepare_stratified_impl(confirm, run_id, stage_key="stage10", display_name="Stage10", source_dir="merged-stage9", source_stage="stage9", source_solved="113/384", quotas=STAGE10_STRATUM_QUOTAS, magnitude_weights=STAGE10_MAGNITUDE_WEIGHTS, min_large_pairs=MIN_STAGE10_LARGE_PAIRS, min_total_pairs=MIN_STAGE10_TOTAL_PAIRS, adoption_bar=">113/384", target=None, build_rows=build_stage10_rows, stage_name="completion_preference_weighted_sft_stage10", chosen_max_steps=8, step_weight={"<=7": 2, "8": 1})


@app.function(image=hopper_image, cpu=2, memory=4096, volumes={"/mnt/halo": volume}, timeout=30 * 60, retries=0, max_containers=1)
def prepare_moonshot(confirm: str, run_id: str):
    return prepare_moonshot_impl(confirm, run_id)


@app.function(image=hopper_image, cpu=2, memory=4096, volumes={"/mnt/halo": volume}, timeout=30 * 60, retries=0, max_containers=1)
def prepare_stage9(confirm: str, run_id: str):
    return prepare_stage9_impl(confirm, run_id)


@app.function(image=hopper_image, cpu=2, memory=4096, volumes={"/mnt/halo": volume}, timeout=30 * 60, retries=0, max_containers=1)
def prepare_stage10(confirm: str, run_id: str):
    return prepare_stage10_impl(confirm, run_id)



def solver_answer(starts, targets, width=3000, max_steps=6):
    from santa_synthetic import apply_op

    target_set = set(targets)
    beam = [(tuple(starts), ())]
    seen = {tuple(sorted(starts))}
    for _ in range(max_steps):
        candidates = {}
        for registers, steps in beam:
            for left_index, left in enumerate(registers):
                for right_index, right in enumerate(registers):
                    for op in "+-*/":
                        value = apply_op(left, op, right)
                        if value is None or value <= 1 or value > 10000 or value in registers:
                            continue
                        next_registers = registers + (value,)
                        key = tuple(sorted(next_registers))
                        if key in seen:
                            continue
                        next_steps = steps + ((left_index, op, right_index, value),)
                        if target_set <= set(next_registers):
                            lines = [
                                f"STEP{index + 1}: R{len(starts) + index} = R{left} {op} R{right} = {value}"
                                for index, (left, op, right, value) in enumerate(next_steps)
                            ]
                            return "\n".join(lines + ["DONE"])
                        score = len(target_set & set(next_registers)) * 1000
                        for target in target_set - set(next_registers):
                            if any(target % value == 0 or abs(target - value) <= 20 for value in next_registers):
                                score += 10
                            score -= min(abs(target - value) for value in next_registers) / 1000
                        if key not in candidates or score > candidates[key][0]:
                            candidates[key] = (score, next_registers, next_steps)
        ranked = sorted(candidates.values(), key=lambda item: -item[0])[:width]
        beam = [(registers, steps) for _, registers, steps in ranked]
        seen.update(tuple(sorted(registers)) for registers, _ in beam)
        if not beam:
            break
    return None


def prepare_stage6_impl(confirm, run_id):
    require_confirm(confirm)
    import random

    from santa_synthetic import generate_split, known_identities, verify_answer, write_train_jsonl

    directory = run_dir(run_id)
    seed = 20261211
    prompt_rows = generate_split(seed, 1024, known_identities())
    solved_rows = []
    for row in prompt_rows:
        answer = solver_answer(row["starts"], row["targets"])
        if answer is not None and verify_answer(row["starts"], row["targets"], answer):
            solved_rows.append({**row, "answer": answer, "source": "solver_canonical"})
    rows = [dict(row) for row in solved_rows] * 2
    random.Random(seed).shuffle(rows)
    write_train_jsonl(rows, directory / "data" / "stage6-train.jsonl")
    result = {
        "run_id": run_id,
        "status": "ready_for_stage6" if len(solved_rows) >= 512 else "insufficient_stage6_do_not_train",
        "stage": "solver_canonical_stage6",
        "source_checkpoint": str(directory / "merged-soup345"),
        "seed": seed,
        "sample_prompts": len(prompt_rows),
        "solver_solved_prompts": len(solved_rows),
        "stage6_rows": len(rows),
    }
    (directory / "rejection-stage6-result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    volume.commit()
    return result


@app.function(image=hopper_image, cpu=4, memory=8192, volumes={"/mnt/halo": volume}, timeout=60 * 60, retries=0, max_containers=1)
def prepare_stage6(confirm: str, run_id: str):
    return prepare_stage6_impl(confirm, run_id)


def train_rejection_stage_impl(confirm, run_id, seed, max_steps, variant, stage="stage2"):
    require_confirm(confirm)
    if seed != 42:
        raise ValueError(f"train-{stage} seed must be 42 to keep the data/eval protocol.")
    if variant not in VARIANTS or not VARIANTS[variant]["peft"]:
        raise ValueError(f"train-{stage} requires a LoRA variant.")
    directory = run_dir(run_id)
    rejection_path = directory / ("rejection-result.json" if stage == "stage2" else f"rejection-{stage}-result.json")
    if not rejection_path.exists():
        raise FileNotFoundError(f"{stage} requires rejection sampling first.")
    rejection = json.loads(rejection_path.read_text(encoding="utf-8"))
    if stage in {"stage4", "stage5", "stage6", "stage7", "stage8", "moonshot", "stage9", "stage10"}:
        merged = Path(rejection.get("source_checkpoint", ""))
    else:
        merged = directory / ("merged" if stage == "stage2" else "merged-stage2")
    if not (merged / "config.json").exists():
        raise FileNotFoundError(f"{stage} requires merged prior model; run merge mode first.")
    if rejection.get("status") != f"ready_for_{stage}":
        raise ValueError(f"Rejection gate not passed: {rejection.get('status')}")
    dataset_path = directory / "data" / f"{stage}-train.jsonl"
    rows = []
    for line in dataset_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        messages = json.loads(line)["prompt"]
        rows.append({"prompt": messages[0]["content"], "answer": messages[1]["content"]})
    if not rows:
        raise ValueError(f"{stage} dataset is empty.")
    return train_impl(
        run_id, 42, 8192, 256, max_steps, variant,
        train_rows_override=rows, model_path=str(merged),
        checkpoint_subdir=f"checkpoint-{stage}", learning_rate="5.0e-05", stage=stage,
    )



def evaluate_impl(
    confirm: str,
    run_id: str = "santa-rsi-v1",
    seed: int = 42,
    eval_n: int = 128,
    model_path: str = "latest",
    seeds: str = "",
):
    require_confirm(confirm)
    seed_list = [int(part) for part in seeds.split(",") if part.strip()] if seeds.strip() else [seed]
    if not seed_list or len(set(seed_list)) != len(seed_list):
        raise ValueError("seeds must be a comma-separated list of distinct integers.")
    if eval_n < 1 or eval_n > MAX_EVAL_ROWS:
        raise ValueError(f"eval_n must be between 1 and {MAX_EVAL_ROWS}.")
    import torch

    from santa_synthetic import generate_dataset, verify_answer

    directory = run_dir(run_id)
    if model_path == "base":
        resolved_model = MODEL_ID
    elif model_path == "latest":
        resolved_model = str(latest_checkpoint(run_id))
    elif model_path == "adapter":
        resolved_model = str(latest_adapter_checkpoint(run_id))
    elif model_path == "merged":
        resolved_model = str(run_dir(run_id) / "merged")
    elif model_path == "stage2":
        resolved_model = str(latest_checkpoint(run_id, "checkpoint-stage2", "merged-stage2"))
    elif model_path == "stage3":
        resolved_model = str(latest_checkpoint(run_id, "checkpoint-stage3", "merged-stage3"))
    elif model_path == "stage4":
        resolved_model = str(latest_checkpoint(run_id, "checkpoint-stage4", "merged-stage4"))
    elif model_path == "stage5":
        resolved_model = str(latest_checkpoint(run_id, "checkpoint-stage5", "merged-stage5"))
    elif model_path == "stage6":
        resolved_model = str(latest_checkpoint(run_id, "checkpoint-stage6", "merged-stage6"))
    elif model_path == "stage7":
        resolved_model = str(latest_checkpoint(run_id, "checkpoint-stage7", "merged-stage7"))
    elif model_path == "stage8":
        resolved_model = str(latest_checkpoint(run_id, "checkpoint-stage8", "merged-stage8"))
    elif model_path == "soup345":
        resolved_model = str(directory / "merged-soup345")
    elif model_path == "soup78":
        resolved_model = str(directory / "merged-candidate-soup78")
    elif model_path == "moonshot":
        resolved_model = str(latest_checkpoint(run_id, "checkpoint-moonshot", "merged-moonshot"))
    elif model_path == "soup-moonshot":
        resolved_model = str(directory / "merged-candidate-soup-moonshot")
    elif model_path == "stage9":
        resolved_model = str(latest_checkpoint(run_id, "checkpoint-stage9", "merged-stage9"))
    elif model_path == "stage10":
        resolved_model = str(latest_checkpoint(run_id, "checkpoint-stage10", "merged-candidate-stage10"))
    else:
        resolved_model = model_path
    model, tokenizer, base_model = load_model(resolved_model)
    results = []
    for seed in seed_list:
        _, eval_rows = generate_dataset(seed, 8192, max(eval_n, 256))
        eval_rows = eval_rows[:eval_n]
        records = []
        started = time.time()
        for offset in range(0, len(eval_rows), 8):
            batch = eval_rows[offset : offset + 8]
            prompts = [
                tokenizer.apply_chat_template(
                    [{"role": "user", "content": row["prompt"]}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                for row in batch
            ]
            inputs = tokenizer(prompts, return_tensors="pt", padding=True).to(model.device)
            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=160,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                )
            prompt_width = inputs["input_ids"].shape[1]
            for row, output in zip(batch, outputs):
                text = tokenizer.decode(output[prompt_width:], skip_special_tokens=True)
                records.append(
                    {
                        "starts": row["starts"],
                        "targets": row["targets"],
                        "gold": row["answer"],
                        "prediction": text,
                        "solved": verify_answer(row["starts"], row["targets"], text),
                        "exact": text.strip() == row["answer"].strip(),
                    }
                )
        label = model_path if model_path in {"base", "stage2", "stage3", "stage4", "stage5", "stage6", "stage7", "stage8", "soup345", "soup78", "moonshot", "soup-moonshot", "stage9", "stage10", "adapter", "merged"} else "trained"
        result = {
            "run_id": run_id,
            "label": label,
            "model": resolved_model,
            "seed": seed,
            "eval_rows": len(records),
            "solved": sum(record["solved"] for record in records),
            "solved_rate": sum(record["solved"] for record in records) / len(records),
            "exact": sum(record["exact"] for record in records),
            "exact_rate": sum(record["exact"] for record in records) / len(records),
            "elapsed_seconds": round(time.time() - started, 3),
            "decoding": "greedy",
        }
        eval_dir = directory / "eval"
        eval_dir.mkdir(parents=True, exist_ok=True)
        (eval_dir / f"{label}-seed{seed}.json").write_text(
            json.dumps(result, indent=2) + "\n", encoding="utf-8"
        )
        with (eval_dir / f"{label}-seed{seed}-predictions.jsonl").open(
            "w", encoding="utf-8"
        ) as handle:
            for record in records:
                handle.write(json.dumps(record) + "\n")
        volume.commit()
        results.append(result)
    if len(results) == 1:
        return results[0]
    return {
        "run_id": run_id,
        "label": results[0]["label"],
        "model": resolved_model,
        "seeds": seed_list,
        "eval_rows": sum(result["eval_rows"] for result in results),
        "solved": sum(result["solved"] for result in results),
        "solved_rate": sum(result["solved"] for result in results) / sum(result["eval_rows"] for result in results),
        "exact": sum(result["exact"] for result in results),
        "exact_rate": sum(result["exact"] for result in results) / sum(result["eval_rows"] for result in results),
        "elapsed_seconds": round(sum(result["elapsed_seconds"] for result in results), 3),
        "decoding": "greedy",
        "per_seed": results,
    }


@app.function(image=hopper_image, gpu="H200", volumes={"/mnt/halo": volume}, secrets=[hf_secret], timeout=90 * 60, retries=0, max_containers=1)
def sample_rejection_h200(confirm: str, run_id: str, seed: int, sample_prompts: int, samples_per_prompt: int, temperature: float, curriculum: str):
    return sample_rejection_impl(confirm, run_id, seed, sample_prompts, samples_per_prompt, temperature, curriculum)


@app.function(image=blackwell_image, gpu="B200", volumes={"/mnt/halo": volume}, secrets=[hf_secret], timeout=90 * 60, retries=0, max_containers=1)
def sample_rejection_b200(confirm: str, run_id: str, seed: int, sample_prompts: int, samples_per_prompt: int, temperature: float, curriculum: str):
    return sample_rejection_impl(confirm, run_id, seed, sample_prompts, samples_per_prompt, temperature, curriculum)


@train_function(hopper_image, "H200:2", 2 * 60 * 60)
def train_stage2_lora_ep2(confirm: str, run_id: str, seed: int, max_steps: int):
    return train_rejection_stage_impl(confirm, run_id, seed, max_steps, "lora-ep2")


@train_function(blackwell_image, "B200:2", 2 * 60 * 60)
def train_stage2_lora_ep2_b200(confirm: str, run_id: str, seed: int, max_steps: int):
    return train_rejection_stage_impl(confirm, run_id, seed, max_steps, "lora-ep2-b200")


@train_function(hopper_image, "H200:4", 2 * 60 * 60)
def train_stage2_lora_ep4(confirm: str, run_id: str, seed: int, max_steps: int):
    return train_rejection_stage_impl(confirm, run_id, seed, max_steps, "lora-ep4")


@train_function(blackwell_image, "B200:4", 2 * 60 * 60)
def train_stage2_lora_ep4_b200(confirm: str, run_id: str, seed: int, max_steps: int):
    return train_rejection_stage_impl(confirm, run_id, seed, max_steps, "lora-ep4-b200")


TRAIN_STAGE2_FUNCTIONS = {"lora-ep2": train_stage2_lora_ep2, "lora-ep2-b200": train_stage2_lora_ep2_b200, "lora-ep4": train_stage2_lora_ep4, "lora-ep4-b200": train_stage2_lora_ep4_b200}


@app.function(image=hopper_image, gpu="H200", volumes={"/mnt/halo": volume}, secrets=[hf_secret], timeout=90 * 60, retries=0, max_containers=1)
def sample_rejection_stage3_h200(confirm: str, run_id: str, seed: int, sample_prompts: int, samples_per_prompt: int, temperature: float, curriculum: str):
    return sample_rejection_impl(confirm, run_id, seed, sample_prompts, samples_per_prompt, temperature, curriculum, stage="stage3")


@app.function(image=blackwell_image, gpu="B200", volumes={"/mnt/halo": volume}, secrets=[hf_secret], timeout=90 * 60, retries=0, max_containers=1)
def sample_rejection_stage3_b200(confirm: str, run_id: str, seed: int, sample_prompts: int, samples_per_prompt: int, temperature: float, curriculum: str):
    return sample_rejection_impl(confirm, run_id, seed, sample_prompts, samples_per_prompt, temperature, curriculum, stage="stage3")


@train_function(hopper_image, "H200:2", 2 * 60 * 60)
def train_stage3_lora_ep2(confirm: str, run_id: str, seed: int, max_steps: int):
    return train_rejection_stage_impl(confirm, run_id, seed, max_steps, "lora-ep2", stage="stage3")


@train_function(blackwell_image, "B200:2", 2 * 60 * 60)
def train_stage3_lora_ep2_b200(confirm: str, run_id: str, seed: int, max_steps: int):
    return train_rejection_stage_impl(confirm, run_id, seed, max_steps, "lora-ep2-b200", stage="stage3")


@train_function(hopper_image, "H200:4", 2 * 60 * 60)
def train_stage3_lora_ep4(confirm: str, run_id: str, seed: int, max_steps: int):
    return train_rejection_stage_impl(confirm, run_id, seed, max_steps, "lora-ep4", stage="stage3")


@train_function(blackwell_image, "B200:4", 2 * 60 * 60)
def train_stage3_lora_ep4_b200(confirm: str, run_id: str, seed: int, max_steps: int):
    return train_rejection_stage_impl(confirm, run_id, seed, max_steps, "lora-ep4-b200", stage="stage3")


TRAIN_STAGE3_FUNCTIONS = {"lora-ep2": train_stage3_lora_ep2, "lora-ep2-b200": train_stage3_lora_ep2_b200, "lora-ep4": train_stage3_lora_ep4, "lora-ep4-b200": train_stage3_lora_ep4_b200}


@app.function(image=hopper_image, gpu="H200", volumes={"/mnt/halo": volume}, secrets=[hf_secret], timeout=90 * 60, retries=0, max_containers=1)
def sample_prefix_stage4_h200(confirm: str, run_id: str, seed: int, sample_prompts: int, samples_per_prompt: int, temperature: float, curriculum: str):
    return sample_prefix_stage4_impl(confirm, run_id, seed, sample_prompts, samples_per_prompt, temperature, curriculum)


@app.function(image=blackwell_image, gpu="B200", volumes={"/mnt/halo": volume}, secrets=[hf_secret], timeout=90 * 60, retries=0, max_containers=1)
def sample_prefix_stage4_b200(confirm: str, run_id: str, seed: int, sample_prompts: int, samples_per_prompt: int, temperature: float, curriculum: str):
    return sample_prefix_stage4_impl(confirm, run_id, seed, sample_prompts, samples_per_prompt, temperature, curriculum)


@train_function(hopper_image, "H200:2", 2 * 60 * 60)
def train_stage4_lora_ep2(confirm: str, run_id: str, seed: int, max_steps: int):
    return train_rejection_stage_impl(confirm, run_id, seed, max_steps, "lora-ep2", stage="stage4")


@train_function(blackwell_image, "B200:2", 2 * 60 * 60)
def train_stage4_lora_ep2_b200(confirm: str, run_id: str, seed: int, max_steps: int):
    return train_rejection_stage_impl(confirm, run_id, seed, max_steps, "lora-ep2-b200", stage="stage4")


@train_function(hopper_image, "H200:4", 2 * 60 * 60)
def train_stage4_lora_ep4(confirm: str, run_id: str, seed: int, max_steps: int):
    return train_rejection_stage_impl(confirm, run_id, seed, max_steps, "lora-ep4", stage="stage4")


@train_function(blackwell_image, "B200:4", 2 * 60 * 60)
def train_stage4_lora_ep4_b200(confirm: str, run_id: str, seed: int, max_steps: int):
    return train_rejection_stage_impl(confirm, run_id, seed, max_steps, "lora-ep4-b200", stage="stage4")


TRAIN_STAGE4_FUNCTIONS = {"lora-ep2": train_stage4_lora_ep2, "lora-ep2-b200": train_stage4_lora_ep2_b200, "lora-ep4": train_stage4_lora_ep4, "lora-ep4-b200": train_stage4_lora_ep4_b200}


@train_function(hopper_image, "H200:2", 2 * 60 * 60)
def train_stage5_lora_ep2(confirm: str, run_id: str, seed: int, max_steps: int):
    return train_rejection_stage_impl(confirm, run_id, seed, max_steps, "lora-ep2", stage="stage5")


@train_function(blackwell_image, "B200:2", 2 * 60 * 60)
def train_stage5_lora_ep2_b200(confirm: str, run_id: str, seed: int, max_steps: int):
    return train_rejection_stage_impl(confirm, run_id, seed, max_steps, "lora-ep2-b200", stage="stage5")


TRAIN_STAGE5_FUNCTIONS = {"lora-ep2": train_stage5_lora_ep2, "lora-ep2-b200": train_stage5_lora_ep2_b200}


@train_function(hopper_image, "H200:2", 2 * 60 * 60)
def train_stage6_lora_ep2(confirm: str, run_id: str, seed: int, max_steps: int):
    return train_rejection_stage_impl(confirm, run_id, seed, max_steps, "lora-ep2", stage="stage6")


@train_function(blackwell_image, "B200:2", 2 * 60 * 60)
def train_stage6_lora_ep2_b200(confirm: str, run_id: str, seed: int, max_steps: int):
    return train_rejection_stage_impl(confirm, run_id, seed, max_steps, "lora-ep2-b200", stage="stage6")


TRAIN_STAGE6_FUNCTIONS = {"lora-ep2": train_stage6_lora_ep2, "lora-ep2-b200": train_stage6_lora_ep2_b200}

@train_function(hopper_image, "H200:2", 2 * 60 * 60)
def train_stage7_lora_ep2(confirm: str, run_id: str, seed: int, max_steps: int):
    return train_rejection_stage_impl(confirm, run_id, seed, max_steps, "lora-ep2", stage="stage7")


@train_function(blackwell_image, "B200:2", 2 * 60 * 60)
def train_stage7_lora_ep2_b200(confirm: str, run_id: str, seed: int, max_steps: int):
    return train_rejection_stage_impl(confirm, run_id, seed, max_steps, "lora-ep2-b200", stage="stage7")


TRAIN_STAGE7_FUNCTIONS = {"lora-ep2": train_stage7_lora_ep2, "lora-ep2-b200": train_stage7_lora_ep2_b200}

@app.function(image=hopper_image, gpu="H200", volumes={"/mnt/halo": volume}, secrets=[hf_secret], timeout=90 * 60, retries=0, max_containers=1)
def sample_stage8_h200(confirm: str, run_id: str, seed: int, sample_prompts: int, samples_per_prompt: int, temperature: float, curriculum: str):
    return sample_stage8_impl(confirm, run_id, seed, sample_prompts, samples_per_prompt, temperature, curriculum)


@app.function(image=blackwell_image, gpu="B200", volumes={"/mnt/halo": volume}, secrets=[hf_secret], timeout=90 * 60, retries=0, max_containers=1)
def sample_stage8_b200(confirm: str, run_id: str, seed: int, sample_prompts: int, samples_per_prompt: int, temperature: float, curriculum: str):
    return sample_stage8_impl(confirm, run_id, seed, sample_prompts, samples_per_prompt, temperature, curriculum)


@train_function(hopper_image, "H200:2", 2 * 60 * 60)
def train_stage8_lora_ep2(confirm: str, run_id: str, seed: int, max_steps: int):
    return train_rejection_stage_impl(confirm, run_id, seed, max_steps, "lora-ep2", stage="stage8")


@train_function(blackwell_image, "B200:2", 2 * 60 * 60)
def train_stage8_lora_ep2_b200(confirm: str, run_id: str, seed: int, max_steps: int):
    return train_rejection_stage_impl(confirm, run_id, seed, max_steps, "lora-ep2-b200", stage="stage8")


TRAIN_STAGE8_FUNCTIONS = {"lora-ep2": train_stage8_lora_ep2, "lora-ep2-b200": train_stage8_lora_ep2_b200}

@app.function(image=hopper_image, gpu="H200", volumes={"/mnt/halo": volume}, secrets=[hf_secret], timeout=4 * 60 * 60, retries=0, max_containers=1)
def sample_moonshot_h200(confirm: str, run_id: str, seed: int, sample_prompts: int, samples_per_prompt: int, temperature: float, curriculum: str):
    return sample_moonshot_impl(confirm, run_id, seed, sample_prompts, samples_per_prompt, temperature, curriculum)


@app.function(image=blackwell_image, gpu="B200", volumes={"/mnt/halo": volume}, secrets=[hf_secret], timeout=4 * 60 * 60, retries=0, max_containers=1)
def sample_moonshot_b200(confirm: str, run_id: str, seed: int, sample_prompts: int, samples_per_prompt: int, temperature: float, curriculum: str):
    return sample_moonshot_impl(confirm, run_id, seed, sample_prompts, samples_per_prompt, temperature, curriculum)


@train_function(hopper_image, "H200:2", 2 * 60 * 60)
def train_moonshot_lora_ep2(confirm: str, run_id: str, seed: int, max_steps: int):
    return train_rejection_stage_impl(confirm, run_id, seed, max_steps, "lora-ep2", stage="moonshot")


@train_function(blackwell_image, "B200:2", 2 * 60 * 60)
def train_moonshot_lora_ep2_b200(confirm: str, run_id: str, seed: int, max_steps: int):
    return train_rejection_stage_impl(confirm, run_id, seed, max_steps, "lora-ep2-b200", stage="moonshot")


TRAIN_MOONSHOT_FUNCTIONS = {"lora-ep2": train_moonshot_lora_ep2, "lora-ep2-b200": train_moonshot_lora_ep2_b200}

@app.function(image=hopper_image, gpu="H200", volumes={"/mnt/halo": volume}, secrets=[hf_secret], timeout=4 * 60 * 60, retries=0, max_containers=1)
def sample_stage9_h200(confirm: str, run_id: str, seed: int, sample_prompts: int, samples_per_prompt: int, temperature: float, curriculum: str):
    return sample_stage9_impl(confirm, run_id, seed, sample_prompts, samples_per_prompt, temperature, curriculum)


@app.function(image=blackwell_image, gpu="B200", volumes={"/mnt/halo": volume}, secrets=[hf_secret], timeout=4 * 60 * 60, retries=0, max_containers=1)
def sample_stage9_b200(confirm: str, run_id: str, seed: int, sample_prompts: int, samples_per_prompt: int, temperature: float, curriculum: str):
    return sample_stage9_impl(confirm, run_id, seed, sample_prompts, samples_per_prompt, temperature, curriculum)


@train_function(hopper_image, "H200:2", 2 * 60 * 60)
def train_stage9_lora_ep2(confirm: str, run_id: str, seed: int, max_steps: int):
    return train_rejection_stage_impl(confirm, run_id, seed, max_steps, "lora-ep2", stage="stage9")


@train_function(blackwell_image, "B200:2", 2 * 60 * 60)
def train_stage9_lora_ep2_b200(confirm: str, run_id: str, seed: int, max_steps: int):
    return train_rejection_stage_impl(confirm, run_id, seed, max_steps, "lora-ep2-b200", stage="stage9")


TRAIN_STAGE9_FUNCTIONS = {"lora-ep2": train_stage9_lora_ep2, "lora-ep2-b200": train_stage9_lora_ep2_b200}

@app.function(image=hopper_image, gpu="H200", volumes={"/mnt/halo": volume}, secrets=[hf_secret], timeout=4 * 60 * 60, retries=0, max_containers=1)
def sample_stage10_h200(confirm: str, run_id: str, seed: int, sample_prompts: int, samples_per_prompt: int, temperature: float, curriculum: str):
    return sample_stage10_impl(confirm, run_id, seed, sample_prompts, samples_per_prompt, temperature, curriculum)


@app.function(image=blackwell_image, gpu="B200", volumes={"/mnt/halo": volume}, secrets=[hf_secret], timeout=4 * 60 * 60, retries=0, max_containers=1)
def sample_stage10_b200(confirm: str, run_id: str, seed: int, sample_prompts: int, samples_per_prompt: int, temperature: float, curriculum: str):
    return sample_stage10_impl(confirm, run_id, seed, sample_prompts, samples_per_prompt, temperature, curriculum)


@train_function(hopper_image, "H200:2", 2 * 60 * 60)
def train_stage10_lora_ep2(confirm: str, run_id: str, seed: int, max_steps: int):
    return train_rejection_stage_impl(confirm, run_id, seed, max_steps, "lora-ep2", stage="stage10")


@train_function(blackwell_image, "B200:2", 2 * 60 * 60)
def train_stage10_lora_ep2_b200(confirm: str, run_id: str, seed: int, max_steps: int):
    return train_rejection_stage_impl(confirm, run_id, seed, max_steps, "lora-ep2-b200", stage="stage10")


TRAIN_STAGE10_FUNCTIONS = {"lora-ep2": train_stage10_lora_ep2, "lora-ep2-b200": train_stage10_lora_ep2_b200}


@app.function(image=blackwell_image, gpu="B200", volumes={"/mnt/halo": volume}, secrets=[hf_secret], timeout=60 * 60, retries=0, max_containers=1)
def evaluate_b200(confirm: str, run_id: str, seed: int, eval_n: int, model_path: str, seeds: str = ""):
    return evaluate_impl(confirm, run_id, seed, eval_n, model_path, seeds)


@app.function(image=hopper_image, gpu="H200", volumes={"/mnt/halo": volume}, secrets=[hf_secret], timeout=60 * 60, retries=0, max_containers=1)
def evaluate_h200(confirm: str, run_id: str, seed: int, eval_n: int, model_path: str, seeds: str = ""):
    return evaluate_impl(confirm, run_id, seed, eval_n, model_path, seeds)


@app.function(image=hopper_image, cpu=8, memory=65536, volumes={"/mnt/halo": volume}, secrets=[hf_secret], timeout=2 * 60 * 60, retries=0, max_containers=1)
def merge_adapter(confirm: str, run_id: str, checkpoint_subdir: str = "checkpoint", merged_name: str = "merged", expected_base_name: str = ""):
    require_confirm(confirm)
    directory = run_dir(run_id)
    checkpoint = latest_adapter_checkpoint(run_id, checkpoint_subdir) if expected_base_name else latest_checkpoint(run_id, checkpoint_subdir, merged_name)
    if not (checkpoint / "adapter_config.json").exists():
        raise ValueError(f"Latest checkpoint is not a LoRA adapter: {checkpoint}")
    if expected_base_name:
        expected_base = directory / expected_base_name
        if not (expected_base / "config.json").exists():
            raise FileNotFoundError(f"Merge requires {expected_base_name}; run its merge mode first.")
        adapter_config = json.loads((checkpoint / "adapter_config.json").read_text(encoding="utf-8"))
        declared_base = str(adapter_config.get("base_model_name_or_path") or "")
        if Path(declared_base).name != expected_base_name:
            raise ValueError(f"Adapter base is {declared_base!r}, expected {expected_base_name}.")
    merged = directory / merged_name
    command = ["python", "scripts/after_training/merge_peft_adapters.py", "--adapter_dir", str(checkpoint), "--output_dir", str(merged), "--streaming", "--base_revision", MODEL_REVISION]
    subprocess.run(command, cwd="/workspace", check=True)
    if not (merged / "config.json").exists():
        raise FileNotFoundError(f"Merged checkpoint has no config.json: {merged}")
    volume.commit()
    return {"run_id": run_id, "adapter": str(checkpoint), "merged": str(merged), "status": "complete"}


def average_merged_models(sources, output, require_identical_keys=False):
    import shutil

    from safetensors import safe_open
    from safetensors.torch import save_file

    for source in sources:
        if not (source / "config.json").exists():
            raise FileNotFoundError(f"Missing soup source: {source}")
    shard_names = sorted(path.name for path in sources[0].glob("*.safetensors"))
    if not shard_names:
        raise FileNotFoundError(f"No safetensors shards in {sources[0]}")
    for source in sources[1:]:
        if sorted(path.name for path in source.glob("*.safetensors")) != shard_names:
            raise ValueError(f"Shard layout differs: {source}")
    locations = []
    for source in sources:
        location = {}
        for shard_name in shard_names:
            handle = safe_open(str(source / shard_name), framework="pt", device="cpu")
            for key in handle.keys():
                location[key] = shard_name
        locations.append(location)
    differing_keys = sorted(key for key in set.union(*(set(location) for location in locations)) if sum(key in location for location in locations) != len(sources))
    if require_identical_keys and differing_keys:
        raise ValueError(f"Soup sources have differing tensor keys: {differing_keys[:8]}")
    output.mkdir(parents=True, exist_ok=True)
    for shard_name in shard_names:
        reference = safe_open(str(sources[0] / shard_name), framework="pt", device="cpu")
        averaged = {}
        for key in sorted(reference.keys()):
            tensors = []
            for source, location in zip(sources, locations):
                if key in location:
                    handle = safe_open(str(source / location[key]), framework="pt", device="cpu")
                    tensors.append(handle.get_tensor(key))
            if any(tensor.shape != tensors[0].shape for tensor in tensors[1:]):
                raise ValueError(f"Soup tensor shape differs for {key}")
            total = None
            for tensor in tensors:
                total = tensor.float() if total is None else total + tensor.float()
            averaged[key] = (total / len(tensors)).to(tensors[0].dtype)
        save_file(averaged, str(output / shard_name), metadata={"format": "pt"})
    for path in sources[0].iterdir():
        if path.is_file() and path.suffix != ".safetensors":
            shutil.copy2(path, output / path.name)
    return differing_keys


@app.function(image=hopper_image, cpu=8, memory=65536, volumes={"/mnt/halo": volume}, secrets=[hf_secret], timeout=2 * 60 * 60, retries=0, max_containers=1)
def make_soup345(confirm: str, run_id: str):
    require_confirm(confirm)
    directory = run_dir(run_id)
    sources = [directory / "merged-stage3"]
    for stage in ("stage4", "stage5"):
        candidate = directory / f"merged-candidate-{stage}"
        if not (candidate / "config.json").exists():
            checkpoint = latest_checkpoint(run_id, f"checkpoint-{stage}", f"merged-candidate-{stage}")
            if not (checkpoint / "adapter_config.json").exists():
                raise ValueError(f"Latest {stage} checkpoint is not a LoRA adapter: {checkpoint}")
            command = ["python", "scripts/after_training/merge_peft_adapters.py", "--adapter_dir", str(checkpoint), "--output_dir", str(candidate), "--streaming", "--base_revision", MODEL_REVISION]
            subprocess.run(command, cwd="/workspace", check=True)
        sources.append(candidate)
    output = directory / "merged-soup345"
    differing_keys = average_merged_models(sources, output)
    volume.commit()
    return {"run_id": run_id, "sources": [str(source) for source in sources], "merged": str(output), "differing_keys": differing_keys, "status": "complete"}


@app.function(image=hopper_image, cpu=8, memory=65536, volumes={"/mnt/halo": volume}, secrets=[hf_secret], timeout=2 * 60 * 60, retries=0, max_containers=1)
def make_soup78(confirm: str, run_id: str):
    require_confirm(confirm)
    directory = run_dir(run_id)
    sources = [directory / "merged-stage7", directory / "merged-stage8"]
    for source in sources:
        if not (source / "config.json").exists():
            raise FileNotFoundError(f"Soup78 requires {source.name}; run its merge mode first.")
    output = directory / "merged-candidate-soup78"
    differing_keys = average_merged_models(sources, output, require_identical_keys=True)
    volume.commit()
    return {"run_id": run_id, "sources": [str(source) for source in sources], "weights": [0.5, 0.5], "merged": str(output), "differing_keys": differing_keys, "adoption_bar": ">98/384", "status": "candidate_probe_only"}


@app.function(image=hopper_image, cpu=8, memory=65536, volumes={"/mnt/halo": volume}, secrets=[hf_secret], timeout=2 * 60 * 60, retries=0, max_containers=1)
def make_soup_moonshot(confirm: str, run_id: str):
    require_confirm(confirm)
    directory = run_dir(run_id)
    sources = [directory / "merged-candidate-soup78", directory / "merged-moonshot"]
    for source in sources:
        if not (source / "config.json").exists():
            raise FileNotFoundError(f"Soup-moonshot requires {source.name}; run make-soup78 and merge-moonshot first.")
    output = directory / "merged-candidate-soup-moonshot"
    differing_keys = average_merged_models(sources, output, require_identical_keys=True)
    volume.commit()
    return {"run_id": run_id, "sources": [str(source) for source in sources], "weights": [0.5, 0.5], "merged": str(output), "differing_keys": differing_keys, "adoption_bar": ">102/384", "status": "candidate_probe_only"}


MODEL_CARD = """---
license: apache-2.0
base_model: google/gemma-4-26B-A4B-it
tags:
  - halo-competition
  - synthetic
  - rejection-sampling
  - register-programs
---

# Gemma 4 Santa synthetic verifier rejection-sampling RSI

For the White Circle Halo Competition. Base model:
`google/gemma-4-26B-A4B-it`. Stage 1 LoRA EP2 trajectory SFT
(120 steps, seed 42), then verifier rejection sampling on fresh
synthetic prompts, stage 2 LoRA training (24 steps) on the
merged stage 1 model, and stage 3 LoRA training (24 steps) on
the merged stage 2 model. Stage 7 then branches from merged
stage 3 with preference-weighted SFT (not DPO): verifier-solved
chosen trajectories are weighted x4 when a same-prompt near-miss
exists, otherwise x2, plus hard gold replay; rejected near-miss
trajectories are excluded. Stage 8 repeats that preference-weighted
SFT on fresh identity-disjoint candidates sampled from merged
stage 7. Soup78 then equally averaged merged stage 7 and
stage 8 (99/384), and the compressed moonshot branched from
soup78 with stratified fresh sampling by target magnitude and
step-efficiency-weighted preference SFT. Stage 9 then branched
from merged moonshot with completion-focused stratified
preference SFT: chosen trajectories of at most 8 steps, magnitude
weights small x1 / mid x2 / large x3, step factor x2 for at most
7 steps or x1 for 8 steps, capped at 6 repeats. Held-out greedy
solved rate over seeds 42/43/44, 128 rows each: base 6/384,
stage 1 60/384, stage 2 72/384, stage 3 89/384, stage 7
95/384, stage 8 98/384, soup78 99/384, moonshot 102/384
(superseded), stage 9 113/384 (39/36/38 by seed; adopted
checkpoint), exact-match rate 0. The
>120/384 moonshot target was not reached. Soup-moonshot
(soup78+moonshot average) scored 96/384 and was rejected:
too_many_steps 188 versus moonshot 174, valid-but-incomplete
41 versus 54, paired moonshot-only 17 / soup-only 11. Stage 4
prefix-curriculum (82/384), stage 5 hard-completion (86/384),
soup345 (89/384 tie), and stage 6 solver-canonical (71/384)
candidates were not adopted.
Synthetic puzzles only; no Santa scored or practice puzzles are
included.
"""

DATASET_CARD = """---
license: apache-2.0
task_categories:
  - text-generation
tags:
  - halo-competition
  - synthetic
  - rejection-sampling
  - register-programs
---

# Synthetic register program trajectories

For the White Circle Halo Competition. Synthetic register
puzzles only, generated by `competition/santa_rsi/generate.py`
and the verifier rejection-sampling stage in
`competition/santa_rsi/modal_app.py`. `train.jsonl` is the
stage 1 trajectory SFT data (seed 42, 8192 rows);
`stage2-train.jsonl` is the verifier-selected self-trajectory
plus gold replay data; `stage3-train.jsonl` is the second rejection-sampling round;
`stage7-train.jsonl` is the previous adopted
preference-weighted SFT data (not DPO), and
`stage8-train.jsonl` is the fresh-candidate preference-weighted
SFT data, `moonshot-train.jsonl` is the superseded stratified
magnitude- and step-weighted preference SFT data from soup78, and
`stage9-train.jsonl`, when present, is the adopted
completion-focused stratified preference SFT data from merged
moonshot; rejected near-miss trajectories are excluded. No Santa scored or practice puzzles,
frontier programs, or derivatives of them are included.
"""


def ensure_hf_repo(api, repo_id, repo_type, private):
    from huggingface_hub.utils import RepositoryNotFoundError

    try:
        info = api.repo_info(repo_id, repo_type=repo_type)
    except RepositoryNotFoundError:
        api.create_repo(repo_id, repo_type=repo_type, private=private, exist_ok=True)
        return
    if info.private == private:
        return
    if private:
        raise ValueError(f"{repo_id} already exists and is public; refusing private upload.")
    update_settings = getattr(api, "update_repo_settings", None)
    if update_settings is not None:
        update_settings(repo_id, private=False, repo_type=repo_type)
        return
    api.update_repo_visibility(repo_id, private=False, repo_type=repo_type)


def upload_hf_impl(confirm, run_id, model_repo, dataset_repo, public):
    require_confirm(confirm)
    for repo_id in (model_repo, dataset_repo):
        parts = repo_id.split("/")
        if len(parts) != 2 or not all(parts):
            raise ValueError("HF repo names must be owner/name.")
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise ValueError("huggingface-secret must provide HF_TOKEN.")
    directory = run_dir(run_id)
    merged_stage9 = directory / "merged-stage9"
    merged_moonshot = directory / "merged-moonshot"
    merged_stage8 = directory / "merged-stage8"
    merged_stage7 = directory / "merged-stage7"
    merged_stage4 = directory / "merged-stage4"
    merged_stage3 = directory / "merged-stage3"
    merged = merged_stage9 if (merged_stage9 / "config.json").exists() else merged_moonshot if (merged_moonshot / "config.json").exists() else merged_stage8 if (merged_stage8 / "config.json").exists() else merged_stage7 if (merged_stage7 / "config.json").exists() else merged_stage4 if (merged_stage4 / "config.json").exists() else merged_stage3 if (merged_stage3 / "config.json").exists() else directory / "merged-stage2"
    if not (merged / "config.json").exists():
        raise FileNotFoundError("Run --mode merge-stage2 first.")
    stage2_data = directory / "data" / "stage2-train.jsonl"
    if not stage2_data.exists():
        raise FileNotFoundError(f"Missing stage2 dataset: {stage2_data}")
    from santa_synthetic import generate_dataset, write_train_jsonl

    dataset_dir = directory / "hf-dataset-upload"
    dataset_dir.mkdir(parents=True, exist_ok=True)
    for stale_name in ("stage4-train.jsonl", "stage7-train.jsonl", "stage8-train.jsonl", "moonshot-train.jsonl", "stage9-train.jsonl"):
        (dataset_dir / stale_name).unlink(missing_ok=True)
    train_rows, _ = generate_dataset(42, 8192, 0)
    write_train_jsonl(train_rows, dataset_dir / "train.jsonl")
    (dataset_dir / "stage2-train.jsonl").write_bytes(stage2_data.read_bytes())
    stage3_data = directory / "data" / "stage3-train.jsonl"
    if stage3_data.exists():
        (dataset_dir / "stage3-train.jsonl").write_bytes(stage3_data.read_bytes())
    stage4_data = directory / "data" / "stage4-train.jsonl"
    if merged == merged_stage4 and stage4_data.exists():
        (dataset_dir / "stage4-train.jsonl").write_bytes(stage4_data.read_bytes())
    stage7_data = directory / "data" / "stage7-train.jsonl"
    if merged in {merged_stage7, merged_stage8, merged_moonshot, merged_stage9}:
        if not stage7_data.exists():
            raise FileNotFoundError(f"Missing stage7 dataset: {stage7_data}")
        (dataset_dir / "stage7-train.jsonl").write_bytes(stage7_data.read_bytes())
    stage8_data = directory / "data" / "stage8-train.jsonl"
    if merged in {merged_stage8, merged_moonshot, merged_stage9}:
        if not stage8_data.exists():
            raise FileNotFoundError(f"Missing stage8 dataset: {stage8_data}")
        (dataset_dir / "stage8-train.jsonl").write_bytes(stage8_data.read_bytes())
    moonshot_data = directory / "data" / "moonshot-train.jsonl"
    if merged in {merged_moonshot, merged_stage9}:
        if not moonshot_data.exists():
            raise FileNotFoundError(f"Missing moonshot dataset: {moonshot_data}")
        (dataset_dir / "moonshot-train.jsonl").write_bytes(moonshot_data.read_bytes())
    stage9_data = directory / "data" / "stage9-train.jsonl"
    if merged == merged_stage9:
        if not stage9_data.exists():
            raise FileNotFoundError(f"Missing stage9 dataset: {stage9_data}")
        (dataset_dir / "stage9-train.jsonl").write_bytes(stage9_data.read_bytes())
    (dataset_dir / "README.md").write_text(DATASET_CARD, encoding="utf-8")
    (merged / "README.md").write_text(MODEL_CARD, encoding="utf-8")
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    private = not public
    ensure_hf_repo(api, dataset_repo, "dataset", private)
    api.upload_folder(folder_path=str(dataset_dir), repo_id=dataset_repo, repo_type="dataset")
    ensure_hf_repo(api, model_repo, "model", private)
    api.upload_folder(folder_path=str(merged), repo_id=model_repo, repo_type="model")
    volume.commit()
    return {
        "run_id": run_id,
        "merged": str(merged),
        "model": model_repo,
        "dataset": dataset_repo,
        "private": private,
        "status": "complete",
    }


@app.function(image=hopper_image, cpu=4, memory=16384, volumes={"/mnt/halo": volume}, secrets=[hf_secret], timeout=2 * 60 * 60, retries=0, max_containers=1)
def upload_hf(confirm: str, run_id: str, model_repo: str, dataset_repo: str, public: bool):
    return upload_hf_impl(confirm, run_id, model_repo, dataset_repo, public)


def diagnose_record(record):
    from santa_synthetic import STEP_RE, apply_op

    registers = {index: value for index, value in enumerate(record["starts"])}
    lines = [line.strip() for line in record["prediction"].strip().splitlines() if line.strip()]
    done = bool(lines and lines[-1] == "DONE")
    step_lines = lines[:-1] if done else lines
    reason = "valid_but_incomplete" if done else "missing_done"
    valid_steps = 0
    for expected_step, line in enumerate(step_lines, start=1):
        if expected_step > 8:
            reason = "too_many_steps"
            break
        match = STEP_RE.match(line)
        if match is None:
            reason = "format"
            break
        step, dest, left_index, op, right_index, claimed = match.groups()
        step, dest, left_index, right_index, claimed = int(step), int(dest), int(left_index), int(right_index), int(claimed)
        if step != expected_step:
            reason = "step_number"
            break
        if dest in registers or dest > 15:
            reason = "destination_register"
            break
        if left_index not in registers or right_index not in registers:
            reason = "unknown_register"
            break
        value = apply_op(registers[left_index], op, registers[right_index])
        if value is None:
            reason = "invalid_division"
            break
        if value != claimed:
            reason = "arithmetic_mismatch"
            break
        registers[dest] = value
        valid_steps += 1
    else:
        if done and valid_steps == len(step_lines):
            reason = "solved" if record["solved"] else "valid_but_incomplete"
    targets_hit = sum(target in registers.values() for target in record["targets"])
    return {
        "reason": reason,
        "targets_hit": targets_hit,
        "valid_steps": valid_steps,
        "claimed_steps": len(step_lines),
        "done": done,
        "early_done": done and valid_steps < 6 and targets_hit < len(record["targets"]),
        "max_target": max(record["targets"]),
    }


def diagnose_eval_impl(confirm, run_id):
    require_confirm(confirm)
    from collections import Counter

    directory = run_dir(run_id)
    labels = {}
    paired = Counter()
    records_by_label = {}
    optional_labels = []
    for optional_label in ("soup78", "moonshot", "soup-moonshot", "stage9", "stage10"):
        optional_paths = [directory / "eval" / f"{optional_label}-seed{seed}-predictions.jsonl" for seed in (42, 43, 44)]
        if any(path.exists() for path in optional_paths) and not all(path.exists() for path in optional_paths):
            raise FileNotFoundError(f"Incomplete {optional_label} eval predictions; run eval-{optional_label} for seeds 42, 43 and 44 first.")
        if all(path.exists() for path in optional_paths):
            optional_labels.append(optional_label)
    diagnose_labels = ("stage3", "stage4", "stage5", "stage6", "soup345", "stage7", "stage8") + tuple(optional_labels)
    for label in diagnose_labels:
        records = []
        for seed in (42, 43, 44):
            path = directory / "eval" / f"{label}-seed{seed}-predictions.jsonl"
            if not path.exists():
                raise FileNotFoundError(f"Missing eval predictions: {path}")
            records.extend(json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip())
        records_by_label[label] = records
        diagnoses = [diagnose_record(record) for record in records]
        unsolved = [diagnosis for record, diagnosis in zip(records, diagnoses) if not record["solved"]]
        magnitude = {}
        for name, low, high in (("<=100", 0, 100), ("101-1000", 101, 1000), (">1000", 1001, 10**18)):
            rows = [(record, diagnosis) for record, diagnosis in zip(records, diagnoses) if low <= diagnosis["max_target"] <= high]
            magnitude[name] = {"rows": len(rows), "solved": sum(record["solved"] for record, _ in rows)}
        labels[label] = {
            "rows": len(records),
            "solved": sum(record["solved"] for record in records),
            "failure_reasons": dict(Counter(diagnosis["reason"] for diagnosis in unsolved)),
            "unsolved_targets_hit": dict(Counter(str(diagnosis["targets_hit"]) for diagnosis in unsolved)),
            "unsolved_early_done": sum(diagnosis["early_done"] for diagnosis in unsolved),
            "unsolved_valid_steps": dict(Counter(str(diagnosis["valid_steps"]) for diagnosis in unsolved)),
            "max_target_magnitude": magnitude,
        }
    for stage3, stage4 in zip(records_by_label["stage3"], records_by_label["stage4"]):
        key = "both_solved" if stage3["solved"] and stage4["solved"] else "stage3_only" if stage3["solved"] else "stage4_only" if stage4["solved"] else "neither"
        paired[key] += 1
    paired_stage5 = Counter()
    for stage3, stage5 in zip(records_by_label["stage3"], records_by_label["stage5"]):
        key = "both_solved" if stage3["solved"] and stage5["solved"] else "stage3_only" if stage3["solved"] else "stage5_only" if stage5["solved"] else "neither"
        paired_stage5[key] += 1
    paired_soup = Counter()
    for stage3, soup in zip(records_by_label["stage3"], records_by_label["soup345"]):
        key = "both_solved" if stage3["solved"] and soup["solved"] else "stage3_only" if stage3["solved"] else "soup_only" if soup["solved"] else "neither"
        paired_soup[key] += 1
    paired_stage6 = Counter()
    for stage3, stage6 in zip(records_by_label["stage3"], records_by_label["stage6"]):
        key = "both_solved" if stage3["solved"] and stage6["solved"] else "stage3_only" if stage3["solved"] else "stage6_only" if stage6["solved"] else "neither"
        paired_stage6[key] += 1
    paired_stage7 = Counter()
    for stage3, stage7 in zip(records_by_label["stage3"], records_by_label["stage7"]):
        key = "both_solved" if stage3["solved"] and stage7["solved"] else "stage3_only" if stage3["solved"] else "stage7_only" if stage7["solved"] else "neither"
        paired_stage7[key] += 1
    paired_stage8 = Counter()
    for stage7, stage8 in zip(records_by_label["stage7"], records_by_label["stage8"]):
        key = "both_solved" if stage7["solved"] and stage8["solved"] else "stage7_only" if stage7["solved"] else "stage8_only" if stage8["solved"] else "neither"
        paired_stage8[key] += 1
    result = {"run_id": run_id, "labels": labels, "paired_stage3_stage4": dict(paired), "paired_stage3_stage5": dict(paired_stage5), "paired_stage3_soup345": dict(paired_soup), "paired_stage3_stage6": dict(paired_stage6), "paired_stage3_stage7": dict(paired_stage7), "paired_stage7_stage8": dict(paired_stage8)}
    if "soup78" in records_by_label:
        if len(records_by_label["soup78"]) != len(records_by_label["stage8"]) or any(soup["starts"] != stage8["starts"] or soup["targets"] != stage8["targets"] for stage8, soup in zip(records_by_label["stage8"], records_by_label["soup78"])):
            raise ValueError("Soup78 eval predictions do not align with stage8 eval rows.")
        paired_soup78 = Counter()
        for stage8, soup in zip(records_by_label["stage8"], records_by_label["soup78"]):
            key = "both_solved" if stage8["solved"] and soup["solved"] else "stage8_only" if stage8["solved"] else "soup78_only" if soup["solved"] else "neither"
            paired_soup78[key] += 1
        result["paired_stage8_soup78"] = dict(paired_soup78)
    if "moonshot" in records_by_label:
        if "soup78" not in records_by_label:
            raise FileNotFoundError("Moonshot diagnosis requires soup78 eval predictions for paired comparison.")
        if len(records_by_label["moonshot"]) != len(records_by_label["soup78"]) or any(moonshot["starts"] != soup["starts"] or moonshot["targets"] != soup["targets"] for soup, moonshot in zip(records_by_label["soup78"], records_by_label["moonshot"])):
            raise ValueError("Moonshot eval predictions do not align with soup78 eval rows.")
        paired_moonshot = Counter()
        for soup, moonshot in zip(records_by_label["soup78"], records_by_label["moonshot"]):
            key = "both_solved" if soup["solved"] and moonshot["solved"] else "soup78_only" if soup["solved"] else "moonshot_only" if moonshot["solved"] else "neither"
            paired_moonshot[key] += 1
        result["paired_soup78_moonshot"] = dict(paired_moonshot)
    if "soup-moonshot" in records_by_label:
        if "moonshot" not in records_by_label:
            raise FileNotFoundError("Soup-moonshot diagnosis requires moonshot eval predictions for paired comparison.")
        if len(records_by_label["soup-moonshot"]) != len(records_by_label["moonshot"]) or any(soup["starts"] != moonshot["starts"] or soup["targets"] != moonshot["targets"] for moonshot, soup in zip(records_by_label["moonshot"], records_by_label["soup-moonshot"])):
            raise ValueError("Soup-moonshot eval predictions do not align with moonshot eval rows.")
        paired_soup_moonshot = Counter()
        for moonshot, soup in zip(records_by_label["moonshot"], records_by_label["soup-moonshot"]):
            key = "both_solved" if moonshot["solved"] and soup["solved"] else "moonshot_only" if moonshot["solved"] else "soup_moonshot_only" if soup["solved"] else "neither"
            paired_soup_moonshot[key] += 1
        result["paired_moonshot_soup_moonshot"] = dict(paired_soup_moonshot)
    if "stage9" in records_by_label:
        if "moonshot" not in records_by_label:
            raise FileNotFoundError("Stage9 diagnosis requires moonshot eval predictions for paired comparison.")
        if len(records_by_label["stage9"]) != len(records_by_label["moonshot"]) or any(stage9["starts"] != moonshot["starts"] or stage9["targets"] != moonshot["targets"] for moonshot, stage9 in zip(records_by_label["moonshot"], records_by_label["stage9"])):
            raise ValueError("Stage9 eval predictions do not align with moonshot eval rows.")
        paired_stage9 = Counter()
        for moonshot, stage9 in zip(records_by_label["moonshot"], records_by_label["stage9"]):
            key = "both_solved" if moonshot["solved"] and stage9["solved"] else "moonshot_only" if moonshot["solved"] else "stage9_only" if stage9["solved"] else "neither"
            paired_stage9[key] += 1
        result["paired_moonshot_stage9"] = dict(paired_stage9)
    if "stage10" in records_by_label:
        if "stage9" not in records_by_label:
            raise FileNotFoundError("Stage10 diagnosis requires stage9 eval predictions for paired comparison.")
        if len(records_by_label["stage10"]) != len(records_by_label["stage9"]) or any(stage10["starts"] != stage9["starts"] or stage10["targets"] != stage9["targets"] for stage9, stage10 in zip(records_by_label["stage9"], records_by_label["stage10"])):
            raise ValueError("Stage10 eval predictions do not align with stage9 eval rows.")
        paired_stage10 = Counter()
        for stage9, stage10 in zip(records_by_label["stage9"], records_by_label["stage10"]):
            key = "both_solved" if stage9["solved"] and stage10["solved"] else "stage9_only" if stage9["solved"] else "stage10_only" if stage10["solved"] else "neither"
            paired_stage10[key] += 1
        result["paired_stage9_stage10"] = dict(paired_stage10)
    (directory / "eval" / "diagnosis-stage3-stage4.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    volume.commit()
    return result


@app.function(image=hopper_image, cpu=2, memory=4096, volumes={"/mnt/halo": volume}, timeout=30 * 60, retries=0, max_containers=1)
def diagnose_eval(confirm: str, run_id: str):
    return diagnose_eval_impl(confirm, run_id)


@app.local_entrypoint()
def main(
    mode: str = "preflight",
    confirm: str = "",
    run_id: str = "santa-rsi-v1",
    seed: int = 42,
    seeds: str = "",
    max_steps: int = 120,
    eval_n: int = 128,
    variant: str = "full-ep8",
    hardware: str = "B200",
    sample_prompts: int = 1024,
    samples_per_prompt: int = 4,
    temperature: float = 0.7,
    curriculum: str = "standard",
    model_repo: str = "",
    dataset_repo: str = "",
    public: bool = False,
):
    if mode == "preflight":
        print(
            json.dumps(
                {
                    "mode": mode,
                    "paid_run_started": False,
                    "model": MODEL_ID,
                    "volume": VOLUME_NAME,
                    "run_id": run_id,
                    "variant": variant,
                    "variants": VARIANTS,
                    "smoke": f"{VARIANTS[variant]['gpu']}, 1 optimizer step, batch 1, accumulation 1, max_length 256, 45 minute timeout",
                    "train": f"{VARIANTS[variant]['gpu']}, {max_steps} steps, 2 hour timeout",
                    "eval": f"{hardware}, {eval_n} rows, 1 hour timeout",
                    "merge": "CPU streaming merge of latest LoRA adapter",
                    "sample_rejection": f"1x {hardware}, {sample_prompts} fresh prompts x {samples_per_prompt} samples at temperature {temperature}, verifier-filtered, curriculum {curriculum}, 90 minute timeout, saturation gate {SATURATION_SOLVED_RATE}, minimum {MIN_REJECTION_SOLVED} unique solved prompts",
                    "train_stage2": f"{VARIANTS[variant]['gpu'] if variant in VARIANTS else variant}, rejection rows x2 plus equal gold replay, LR 5e-05, at most {MAX_STAGE2_STEPS} steps, requires merged stage1 and ready rejection gate",
                    "eval_stage2": f"1x {hardware}, {eval_n} rows, same greedy protocol as eval-trained",
                    "upload_hf": "CPU upload of merged-stage9 if present else merged-moonshot if present else merged-stage8 if present else merged-stage7 if present else merged-stage4 if present else merged-stage3 if present else merged-stage2 model and synthetic dataset to HF, private unless --public",
                    "sample_rejection_stage3": f"1x {hardware}, {sample_prompts} fresh prompts x {samples_per_prompt} from merged-stage2, verifier-filtered, 90 minute timeout, gates as stage2",
                    "train_stage3": f"{VARIANTS[variant]['gpu'] if variant in VARIANTS else variant}, selected x2 plus equal replay incl unsolved gold, LR 5e-05, at most {MAX_STAGE3_STEPS} steps",
                    "eval_stage3": f"1x {hardware}, {eval_n} rows, same greedy protocol",
                    "sample_prefix_stage4": f"1x {hardware}, {sample_prompts} fresh prompts x {samples_per_prompt} from merged-stage3 else merged-stage2, full solved plus partial-target prefixes, 90 minute timeout, gates full>={MIN_REJECTION_SOLVED} and partial>={MIN_PREFIX_ROWS}",
                    "train_stage4": f"{VARIANTS[variant]['gpu'] if variant in VARIANTS else variant}, full x2 plus partial weighted by targets hit plus equal replay, LR 5e-05, at most {MAX_STAGE4_STEPS} steps",
                    "eval_stage4": f"1x {hardware}, {eval_n} rows, same greedy protocol",
                    "prepare_stage7": "CPU preference-weighted SFT data from stage4 candidates: chosen x4 when a same-prompt near-miss exists else x2, hard gold x1 capped at chosen count, rejected near-misses excluded; not DPO",
                    "train_stage7": f"{VARIANTS[variant]['gpu'] if variant in VARIANTS else variant}, from merged-stage3, LR 5e-05, at most {MAX_STAGE7_STEPS} steps",
                    "eval_stage7": f"1x {hardware}, {eval_n} rows, same greedy protocol",
                    "merge_stage7": "CPU streaming merge of checkpoint-stage7 adapter onto its declared merged-stage3 base, writing merged-stage7",
                    "sample_stage8": f"1x {hardware}, fresh 1024 prompts x 4 candidates (1 greedy + 3 at temperature 0.7) from merged-stage7, identity-disjoint from known and previously sampled prompts, 90 minute timeout",
                    "prepare_stage8": "CPU preference-weighted SFT data from fresh stage8 candidates: shortest chosen x4 when a same-prompt near-miss hits >=2 targets else x2, hard gold x1 capped at chosen count, rejected near-misses excluded; ready only with >=64 chosen and >=64 pair prompts; not DPO",
                    "train_stage8": f"{VARIANTS[variant]['gpu'] if variant in VARIANTS else variant}, from merged-stage7, LR 5e-05, at most {MAX_STAGE8_STEPS} steps",
                    "eval_stage8": f"1x {hardware}, {eval_n} rows, same greedy protocol; adopted at 98/384, above stage7 95/384",
                    "merge_stage8": "CPU streaming merge of checkpoint-stage8 adapter onto its declared merged-stage7 base, writing merged-stage8",
                    "make_soup78": "CPU equal-weight average of merged-stage7 and merged-stage8 into merged-candidate-soup78; candidate probe only, never an upload preference",
                    "eval_soup78": f"1x {hardware}, {eval_n} rows, same greedy protocol; adopt only above stage8 98/384",
                    "sample_moonshot": f"1x {hardware}, fresh stratified 2048 prompts (small/mid/large 410/819/819) x 4 candidates (1 greedy + 3 at temperature 0.7) from merged-candidate-soup78, identity-disjoint from known and previously sampled prompts, 4 hour timeout",
                    "prepare_moonshot": "CPU stratified preference-weighted SFT data: chosen verifier-solved <=7 steps only; pair weights small/mid/large 1/2/3 times step factor <=6 x2 or 7 x1 capped at 6, non-pair chosen x1, unsolved gold x1 capped at chosen count, rejected near-misses excluded; ready only with >=64 large and >=128 total pair prompts; not DPO",
                    "train_moonshot": f"{VARIANTS[variant]['gpu'] if variant in VARIANTS else variant}, from merged-candidate-soup78, LoRA r64 attention-only, LR 5e-05, at most {MAX_MOONSHOT_STEPS} steps",
                    "eval_moonshot": f"1x {hardware}, {eval_n} rows, same greedy protocol; scored 102/384 above soup78 99/384 and was superseded by stage9 113/384, target above 120/384 not reached",
                    "merge_moonshot": "CPU streaming merge of checkpoint-moonshot adapter onto its declared merged-candidate-soup78 base, writing merged-moonshot",
                    "make_soup_moonshot": "CPU equal-weight average of merged-candidate-soup78 and merged-moonshot into merged-candidate-soup-moonshot; candidate probe only, never an upload preference",
                    "eval_soup_moonshot": f"1x {hardware}, {eval_n} rows, same greedy protocol; scored 96/384 and rejected below moonshot 102/384",
                    "sample_stage9": f"1x {hardware}, fresh stratified 2048 prompts (small/mid/large 410/819/819) x 4 candidates (1 greedy + 3 at temperature 0.7) from merged-moonshot, identity-disjoint from known and previously sampled prompts, 4 hour timeout; adopted at 113/384",
                    "prepare_stage9": "CPU completion-focused preference-weighted SFT data: chosen verifier-solved <=8 steps; pair weights small/mid/large 1/2/3 times step factor <=7 x2 or 8 x1 capped at 6, non-pair chosen x1, unsolved gold x1 capped at chosen count, rejected near-misses excluded; ready only with >=64 large and >=128 total pair prompts; not DPO",
                    "train_stage9": f"{VARIANTS[variant]['gpu'] if variant in VARIANTS else variant}, from merged-moonshot, LoRA r64 attention-only, LR 5e-05, at most {MAX_STAGE9_STEPS} steps",
                    "eval_stage9": f"1x {hardware}, {eval_n} rows, same greedy protocol; adopted at 113/384 above moonshot 102/384",
                    "merge_stage9": "CPU streaming merge of checkpoint-stage9 adapter onto its declared merged-moonshot base, writing merged-stage9; upload-hf then prefers it",
                    "sample_stage10": f"1x {hardware}, fresh stratified 2048 prompts (small/mid/large 410/819/819) x 4 candidates (1 greedy + 3 at temperature 0.7) from merged-stage9, identity-disjoint from known and previously sampled prompts, 4 hour timeout; candidate only, adopt only above stage9 113/384",
                    "prepare_stage10": "CPU completion-focused preference-weighted SFT data: chosen verifier-solved <=8 steps; pair weights small/mid/large 1/2/3 times step factor <=7 x2 or 8 x1 capped at 6, non-pair chosen x1, unsolved gold x1 capped at chosen count, rejected near-misses excluded; ready only with >=64 large and >=128 total pair prompts; not DPO",
                    "train_stage10": f"{VARIANTS[variant]['gpu'] if variant in VARIANTS else variant}, from merged-stage9, LoRA r64 attention-only, LR 5e-05, at most {MAX_STAGE10_STEPS} steps",
                    "eval_stage10": f"1x {hardware}, {eval_n} rows per seed, same greedy protocol; candidate only, adopt only above stage9 113/384",
                    "merge_stage10": "CPU streaming merge of checkpoint-stage10 adapter onto its declared merged-stage9 base, writing merged-candidate-stage10; candidate only, never an upload-hf preference until eval exceeds 113/384",
                    "retries": 0,
                    "max_containers": 1,
                },
                indent=2,
            )
        )
        return
    require_confirm(confirm)
    if variant not in VARIANTS:
        raise ValueError(f"variant must be one of {sorted(VARIANTS)}")
    if hardware not in {"B200", "H200"}:
        raise ValueError("hardware must be B200 or H200")
    evaluate = evaluate_b200 if hardware == "B200" else evaluate_h200
    if mode == "smoke":
        result = SMOKE_FUNCTIONS[variant].remote(confirm, f"{run_id}-smoke", seed)
    elif mode == "train":
        result = TRAIN_FUNCTIONS[variant].remote(confirm, run_id, seed, max_steps)
    elif mode == "eval-base":
        result = evaluate.remote(confirm, run_id, seed, eval_n, "base", seeds)
    elif mode == "eval-trained":
        result = evaluate.remote(confirm, run_id, seed, eval_n, "latest", seeds)
    elif mode == "eval-adapter":
        result = evaluate.remote(confirm, run_id, seed, eval_n, "adapter", seeds)
    elif mode == "eval-merged":
        result = evaluate.remote(confirm, run_id, seed, eval_n, "merged", seeds)
    elif mode == "sample-rejection":
        sampler = sample_rejection_b200 if hardware == "B200" else sample_rejection_h200
        result = sampler.remote(confirm, run_id, seed, sample_prompts, samples_per_prompt, temperature, curriculum)
    elif mode == "train-stage2":
        if variant not in TRAIN_STAGE2_FUNCTIONS:
            raise ValueError("train-stage2 requires a LoRA variant")
        result = TRAIN_STAGE2_FUNCTIONS[variant].remote(confirm, run_id, seed, max_steps)
    elif mode == "eval-stage2":
        result = evaluate.remote(confirm, run_id, seed, eval_n, "stage2", seeds)
    elif mode == "sample-rejection-stage3":
        sampler = sample_rejection_stage3_b200 if hardware == "B200" else sample_rejection_stage3_h200
        result = sampler.remote(confirm, run_id, seed, sample_prompts, samples_per_prompt, temperature, curriculum)
    elif mode == "train-stage3":
        if variant not in TRAIN_STAGE3_FUNCTIONS:
            raise ValueError("train-stage3 requires a LoRA variant")
        result = TRAIN_STAGE3_FUNCTIONS[variant].remote(confirm, run_id, seed, max_steps)
    elif mode == "eval-stage3":
        result = evaluate.remote(confirm, run_id, seed, eval_n, "stage3", seeds)
    elif mode == "sample-prefix-stage4":
        sampler = sample_prefix_stage4_b200 if hardware == "B200" else sample_prefix_stage4_h200
        result = sampler.remote(confirm, run_id, seed, sample_prompts, samples_per_prompt, temperature, curriculum)
    elif mode == "train-stage4":
        if variant not in TRAIN_STAGE4_FUNCTIONS:
            raise ValueError("train-stage4 requires a LoRA variant")
        result = TRAIN_STAGE4_FUNCTIONS[variant].remote(confirm, run_id, seed, max_steps)
    elif mode == "eval-stage4":
        result = evaluate.remote(confirm, run_id, seed, eval_n, "stage4", seeds)
    elif mode == "merge":
        result = merge_adapter.remote(confirm, run_id)
    elif mode == "merge-stage2":
        result = merge_adapter.remote(confirm, run_id, "checkpoint-stage2", "merged-stage2")
    elif mode == "merge-stage3":
        result = merge_adapter.remote(confirm, run_id, "checkpoint-stage3", "merged-stage3")
    elif mode == "merge-stage4":
        result = merge_adapter.remote(confirm, run_id, "checkpoint-stage4", "merged-stage4")
    elif mode == "upload-hf":
        if not model_repo or not dataset_repo:
            raise ValueError("upload-hf requires --model-repo owner/name and --dataset-repo owner/name.")
        result = upload_hf.remote(confirm, run_id, model_repo, dataset_repo, public)
    elif mode == "diagnose-eval":
        result = diagnose_eval.remote(confirm, run_id)
    elif mode == "prepare-stage5":
        result = prepare_stage5.remote(confirm, run_id)
    elif mode == "train-stage5":
        if variant not in TRAIN_STAGE5_FUNCTIONS:
            raise ValueError("train-stage5 requires lora-ep2 or lora-ep2-b200")
        result = TRAIN_STAGE5_FUNCTIONS[variant].remote(confirm, run_id, seed, max_steps)
    elif mode == "eval-stage5":
        result = evaluate.remote(confirm, run_id, seed, eval_n, "stage5", seeds)
    elif mode == "prepare-stage6":
        result = prepare_stage6.remote(confirm, run_id)
    elif mode == "train-stage6":
        if variant not in TRAIN_STAGE6_FUNCTIONS:
            raise ValueError("train-stage6 requires lora-ep2 or lora-ep2-b200")
        result = TRAIN_STAGE6_FUNCTIONS[variant].remote(confirm, run_id, seed, max_steps)
    elif mode == "eval-stage6":
        result = evaluate.remote(confirm, run_id, seed, eval_n, "stage6", seeds)
    elif mode == "prepare-stage7":
        result = prepare_stage7.remote(confirm, run_id)
    elif mode == "train-stage7":
        if variant not in TRAIN_STAGE7_FUNCTIONS:
            raise ValueError("train-stage7 requires lora-ep2 or lora-ep2-b200")
        result = TRAIN_STAGE7_FUNCTIONS[variant].remote(confirm, run_id, seed, max_steps)
    elif mode == "eval-stage7":
        result = evaluate.remote(confirm, run_id, seed, eval_n, "stage7", seeds)
    elif mode == "merge-stage7":
        result = merge_adapter.remote(confirm, run_id, "checkpoint-stage7", "merged-stage7", "merged-stage3")
    elif mode == "sample-stage8":
        sampler = sample_stage8_b200 if hardware == "B200" else sample_stage8_h200
        result = sampler.remote(confirm, run_id, seed, sample_prompts, samples_per_prompt, temperature, curriculum)
    elif mode == "prepare-stage8":
        result = prepare_stage8.remote(confirm, run_id)
    elif mode == "train-stage8":
        if variant not in TRAIN_STAGE8_FUNCTIONS:
            raise ValueError("train-stage8 requires lora-ep2 or lora-ep2-b200")
        result = TRAIN_STAGE8_FUNCTIONS[variant].remote(confirm, run_id, seed, max_steps)
    elif mode == "eval-stage8":
        result = evaluate.remote(confirm, run_id, seed, eval_n, "stage8", seeds)
    elif mode == "merge-stage8":
        result = merge_adapter.remote(confirm, run_id, "checkpoint-stage8", "merged-stage8", "merged-stage7")
    elif mode == "make-soup345":
        result = make_soup345.remote(confirm, run_id)
    elif mode == "eval-soup345":
        result = evaluate.remote(confirm, run_id, seed, eval_n, "soup345", seeds)
    elif mode == "make-soup78":
        result = make_soup78.remote(confirm, run_id)
    elif mode == "eval-soup78":
        result = evaluate.remote(confirm, run_id, seed, eval_n, "soup78", seeds)
    elif mode == "sample-moonshot":
        sampler = sample_moonshot_b200 if hardware == "B200" else sample_moonshot_h200
        result = sampler.remote(confirm, run_id, seed, sample_prompts, samples_per_prompt, temperature, curriculum)
    elif mode == "prepare-moonshot":
        result = prepare_moonshot.remote(confirm, run_id)
    elif mode == "train-moonshot":
        if variant not in TRAIN_MOONSHOT_FUNCTIONS:
            raise ValueError("train-moonshot requires lora-ep2 or lora-ep2-b200")
        result = TRAIN_MOONSHOT_FUNCTIONS[variant].remote(confirm, run_id, seed, max_steps)
    elif mode == "eval-moonshot":
        result = evaluate.remote(confirm, run_id, seed, eval_n, "moonshot", seeds)
    elif mode == "merge-moonshot":
        result = merge_adapter.remote(confirm, run_id, "checkpoint-moonshot", "merged-moonshot", "merged-candidate-soup78")
    elif mode == "make-soup-moonshot":
        result = make_soup_moonshot.remote(confirm, run_id)
    elif mode == "eval-soup-moonshot":
        result = evaluate.remote(confirm, run_id, seed, eval_n, "soup-moonshot", seeds)
    elif mode == "sample-stage9":
        sampler = sample_stage9_b200 if hardware == "B200" else sample_stage9_h200
        result = sampler.remote(confirm, run_id, seed, sample_prompts, samples_per_prompt, temperature, curriculum)
    elif mode == "prepare-stage9":
        result = prepare_stage9.remote(confirm, run_id)
    elif mode == "train-stage9":
        if variant not in TRAIN_STAGE9_FUNCTIONS:
            raise ValueError("train-stage9 requires lora-ep2 or lora-ep2-b200")
        result = TRAIN_STAGE9_FUNCTIONS[variant].remote(confirm, run_id, seed, max_steps)
    elif mode == "eval-stage9":
        result = evaluate.remote(confirm, run_id, seed, eval_n, "stage9", seeds)
    elif mode == "merge-stage9":
        result = merge_adapter.remote(confirm, run_id, "checkpoint-stage9", "merged-stage9", "merged-moonshot")
    elif mode == "sample-stage10":
        sampler = sample_stage10_b200 if hardware == "B200" else sample_stage10_h200
        result = sampler.remote(confirm, run_id, seed, sample_prompts, samples_per_prompt, temperature, curriculum)
    elif mode == "prepare-stage10":
        result = prepare_stage10.remote(confirm, run_id)
    elif mode == "train-stage10":
        if variant not in TRAIN_STAGE10_FUNCTIONS:
            raise ValueError("train-stage10 requires lora-ep2 or lora-ep2-b200")
        result = TRAIN_STAGE10_FUNCTIONS[variant].remote(confirm, run_id, seed, max_steps)
    elif mode == "eval-stage10":
        result = evaluate.remote(confirm, run_id, seed, eval_n, "stage10", seeds)
    elif mode == "merge-stage10":
        result = merge_adapter.remote(confirm, run_id, "checkpoint-stage10", "merged-candidate-stage10", "merged-stage9")
    else:
        raise ValueError("mode must be preflight, smoke, train, eval-base, eval-trained, eval-adapter, eval-merged, sample-rejection, train-stage2, eval-stage2, merge, merge-stage2, sample-rejection-stage3, train-stage3, eval-stage3, merge-stage3, sample-prefix-stage4, train-stage4, eval-stage4, merge-stage4, upload-hf, diagnose-eval, prepare-stage5, train-stage5, eval-stage5, prepare-stage6, train-stage6, eval-stage6, prepare-stage7, train-stage7, eval-stage7, merge-stage7, sample-stage8, prepare-stage8, train-stage8, eval-stage8, merge-stage8, make-soup345, eval-soup345, make-soup78, eval-soup78, sample-moonshot, prepare-moonshot, train-moonshot, eval-moonshot, merge-moonshot, make-soup-moonshot, eval-soup-moonshot, sample-stage9, prepare-stage9, train-stage9, eval-stage9, merge-stage9, sample-stage10, prepare-stage10, train-stage10, eval-stage10, or merge-stage10")
    print(json.dumps(result, indent=2))
