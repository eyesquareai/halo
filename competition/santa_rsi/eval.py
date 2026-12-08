import argparse
import json
import time
from pathlib import Path

from santa_synthetic import generate_dataset, generate_split, verify_answer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--eval-n", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    if args.eval_n < 1 or args.eval_n > 256:
        parser.error("--eval-n must be between 1 and 256")

    import torch
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    train_rows, _ = generate_dataset(42, 8192, 0)
    seen = {row["identity"] for row in train_rows}
    eval_rows = generate_split(args.seed + 100000, 256, seen)[: args.eval_n]
    adapter_config = Path(args.model) / "adapter_config.json"
    base_model = args.model
    if adapter_config.exists():
        base_model = json.loads(adapter_config.read_text(encoding="utf-8"))["base_model_name_or_path"]
    else:
        try:
            from huggingface_hub import hf_hub_download
            downloaded = hf_hub_download(args.model, "adapter_config.json")
            base_model = json.loads(Path(downloaded).read_text(encoding="utf-8"))["base_model_name_or_path"]
            adapter_config = Path(downloaded)
        except Exception:
            pass
    tokenizer = AutoTokenizer.from_pretrained(args.model if (Path(args.model) / "tokenizer_config.json").exists() else base_model)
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
        model = PeftModel.from_pretrained(model, args.model)
    model.eval()
    records = []
    started = time.time()
    for offset in range(0, len(eval_rows), args.batch_size):
        batch = eval_rows[offset : offset + args.batch_size]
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
    result = {
        "model": args.model,
        "seed": args.seed,
        "eval_rows": len(records),
        "solved": sum(record["solved"] for record in records),
        "solved_rate": sum(record["solved"] for record in records) / len(records),
        "exact": sum(record["exact"] for record in records),
        "exact_rate": sum(record["exact"] for record in records) / len(records),
        "elapsed_seconds": round(time.time() - started, 3),
        "decoding": "greedy",
        "records": records,
    }
    print(json.dumps(result))


if __name__ == "__main__":
    main()
