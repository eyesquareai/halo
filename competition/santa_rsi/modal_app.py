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


def prepare_files(run_id, seed, train_count, eval_count, max_steps, variant="full-ep8", smoke=False):
    from santa_synthetic import generate_dataset, write_eval_jsonl, write_train_jsonl

    directory = run_dir(run_id)
    data_dir = directory / "data"
    checkpoint_dir = directory / "checkpoint"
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
    train_rows, eval_rows = generate_dataset(seed, train_count, eval_count)
    train_path = data_dir / "train.jsonl"
    eval_path = data_dir / "eval.jsonl"
    write_train_jsonl(train_rows, train_path)
    write_eval_jsonl(eval_rows, eval_path)
    pad_token = "<" + "pad>"
    max_length = 256 if smoke else 512
    batch_size = 1 if smoke else 2
    accumulation = 1 if smoke else 32 // spec["ep"]
    warmup_steps = 0 if smoke else 5
    save_strategy = "steps" if not smoke or spec["peft"] else "no"
    config = f"""model_name_or_path: {MODEL_ID}
model_revision: {MODEL_REVISION}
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
learning_rate: {"1.0e-04" if spec["peft"] else "1.0e-05"}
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
    config_path = directory / "gemma4-santa-synthetic-sft.yaml"
    config_path.write_text(config, encoding="utf-8")
    manifest = {
        "run_id": run_id,
        "model": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "seed": seed,
        "train_rows": train_count,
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
    (directory / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return directory, config_path, manifest


def train_impl(run_id, seed, train_count, eval_count, max_steps, variant="full-ep8", smoke=False):
    if max_steps < 1 or max_steps > MAX_TRAIN_STEPS:
        raise ValueError(f"max_steps must be between 1 and {MAX_TRAIN_STEPS}.")
    started = time.time()
    directory, config_path, manifest = prepare_files(
        run_id, seed, train_count, eval_count, max_steps, variant, smoke
    )
    volume.commit()
    command = [
        "torchrun",
        f"--nproc_per_node={VARIANTS[variant]['ep']}",
        "scripts/training/sft.py",
        str(config_path),
    ]
    (directory / "train-command.json").write_text(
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
    (directory / "train-result.json").write_text(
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


def latest_checkpoint(run_id):
    checkpoint_dir = run_dir(run_id) / "checkpoint"
    merged = run_dir(run_id) / "merged"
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


def evaluate_impl(
    confirm: str,
    run_id: str = "santa-rsi-v1",
    seed: int = 42,
    eval_n: int = 128,
    model_path: str = "latest",
):
    require_confirm(confirm)
    if eval_n < 1 or eval_n > MAX_EVAL_ROWS:
        raise ValueError(f"eval_n must be between 1 and {MAX_EVAL_ROWS}.")
    import torch
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    from santa_synthetic import generate_dataset, verify_answer

    directory = run_dir(run_id)
    _, eval_rows = generate_dataset(seed, 8192, max(eval_n, 256))
    eval_rows = eval_rows[:eval_n]
    resolved_model = MODEL_ID if model_path == "base" else str(latest_checkpoint(run_id))
    if model_path not in {"base", "latest"}:
        resolved_model = model_path
    adapter_config = Path(resolved_model) / "adapter_config.json"
    base_model = MODEL_ID if adapter_config.exists() else resolved_model
    tokenizer = AutoTokenizer.from_pretrained(resolved_model if (Path(resolved_model) / "tokenizer_config.json").exists() else base_model)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForImageTextToText.from_pretrained(
        base_model,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map="auto",
    )
    if adapter_config.exists():
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, resolved_model)
    model.eval()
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
    label = "base" if model_path == "base" else "trained"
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
    return result


@app.function(image=blackwell_image, gpu="B200", volumes={"/mnt/halo": volume}, secrets=[hf_secret], timeout=60 * 60, retries=0, max_containers=1)
def evaluate_b200(confirm: str, run_id: str, seed: int, eval_n: int, model_path: str):
    return evaluate_impl(confirm, run_id, seed, eval_n, model_path)


@app.function(image=hopper_image, gpu="H200", volumes={"/mnt/halo": volume}, secrets=[hf_secret], timeout=60 * 60, retries=0, max_containers=1)
def evaluate_h200(confirm: str, run_id: str, seed: int, eval_n: int, model_path: str):
    return evaluate_impl(confirm, run_id, seed, eval_n, model_path)


@app.function(image=hopper_image, cpu=8, memory=65536, volumes={"/mnt/halo": volume}, secrets=[hf_secret], timeout=2 * 60 * 60, retries=0, max_containers=1)
def merge_adapter(confirm: str, run_id: str):
    require_confirm(confirm)
    directory = run_dir(run_id)
    checkpoint = latest_checkpoint(run_id)
    if not (checkpoint / "adapter_config.json").exists():
        raise ValueError(f"Latest checkpoint is not a LoRA adapter: {checkpoint}")
    merged = directory / "merged"
    command = ["python", "scripts/after_training/merge_peft_adapters.py", "--adapter_dir", str(checkpoint), "--output_dir", str(merged), "--streaming", "--base_revision", MODEL_REVISION]
    subprocess.run(command, cwd="/workspace", check=True)
    if not (merged / "config.json").exists():
        raise FileNotFoundError(f"Merged checkpoint has no config.json: {merged}")
    volume.commit()
    return {"run_id": run_id, "adapter": str(checkpoint), "merged": str(merged), "status": "complete"}


@app.local_entrypoint()
def main(
    mode: str = "preflight",
    confirm: str = "",
    run_id: str = "santa-rsi-v1",
    seed: int = 42,
    max_steps: int = 120,
    eval_n: int = 128,
    variant: str = "full-ep8",
    hardware: str = "B200",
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
        result = evaluate.remote(confirm, run_id, seed, eval_n, "base")
    elif mode == "eval-trained":
        result = evaluate.remote(confirm, run_id, seed, eval_n, "latest")
    elif mode == "merge":
        result = merge_adapter.remote(confirm, run_id)
    else:
        raise ValueError("mode must be preflight, smoke, train, eval-base, eval-trained, or merge")
    print(json.dumps(result, indent=2))
