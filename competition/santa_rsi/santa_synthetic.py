import json
import random
import re
from pathlib import Path

STEP_RE = re.compile(
    r"^STEP(\d+):\s*R(\d+)\s*=\s*R(\d+)\s*([+\-*/])\s*R(\d+)\s*=\s*(-?\d+)\s*$"
)


def apply_op(left, op, right):
    if op == "+":
        return left + right
    if op == "-":
        return left - right
    if op == "*":
        return left * right
    if right == 0 or left % right != 0:
        return None
    return left // right


def make_puzzle(rng, step_count=6, target_count=3, start_count=3, max_value=5000):
    starts = [rng.randint(2, 20) for _ in range(start_count)]
    registers = list(starts)
    steps = []
    for step_index in range(step_count):
        for _ in range(200):
            left_index = rng.randrange(len(registers))
            right_index = rng.randrange(len(registers))
            op = rng.choices(["+", "-", "*", "/"], weights=[3, 2, 3, 1])[0]
            value = apply_op(registers[left_index], op, registers[right_index])
            if value is None or value <= 1 or value > max_value:
                continue
            if value in registers:
                continue
            dest = len(registers)
            registers.append(value)
            steps.append(
                f"STEP{step_index + 1}: R{dest} = R{left_index} {op} "
                f"R{right_index} = {value}"
            )
            break
        else:
            return None
    if (step_count, target_count, start_count) == (6, 3, 3):
        targets = [registers[5], registers[7], registers[8]]
    else:
        targets = registers[-target_count:]
    if len(set(targets)) != target_count:
        return None
    starts_text = ", ".join(f"R{index}={value}" for index, value in enumerate(starts))
    targets_text = ", ".join(str(value) for value in targets)
    prompt = (
        "Solve this synthetic register puzzle. "
        f"Starts: {starts_text}. "
        f"Targets: {targets_text}. "
        "Use at most 8 steps. Each step must use existing registers and "
        "one of + - * /. Division must be exact. "
        "Reply only with lines in this form: "
        "STEP1: R3 = R0 + R1 = value. End with DONE."
    )
    answer = "\n".join(steps + ["DONE"])
    return {
        "starts": starts,
        "targets": targets,
        "prompt": prompt,
        "answer": answer,
        "identity": f"{starts}|{targets}",
    }


def generate_split(seed, count, seen):
    rng = random.Random(seed)
    rows = []
    while len(rows) < count:
        puzzle = make_puzzle(rng)
        if puzzle is None or puzzle["identity"] in seen:
            continue
        seen.add(puzzle["identity"])
        rows.append(puzzle)
    return rows


def generate_dataset(seed, train_count, eval_count):
    seen = set()
    train = generate_split(seed, train_count, seen)
    evaluation = generate_split(seed + 100000, eval_count, seen)
    return train, evaluation


def write_train_jsonl(rows, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(
                json.dumps(
                    {
                        "prompt": [
                            {"role": "user", "content": row["prompt"]},
                            {"role": "assistant", "content": row["answer"]},
                        ]
                    }
                )
                + "\n"
            )


def write_eval_jsonl(rows, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")


def verify_answer(starts, targets, text):
    registers = {index: value for index, value in enumerate(starts)}
    lines = [line.strip() for line in text.strip().splitlines() if line.strip()]
    if not lines or lines[-1] != "DONE":
        return False
    step_lines = lines[:-1]
    if not step_lines or len(step_lines) > 8:
        return False
    for expected_step, line in enumerate(step_lines, start=1):
        match = STEP_RE.match(line)
        if match is None:
            return False
        step, dest, left_index, op, right_index, claimed = match.groups()
        if int(step) != expected_step:
            return False
        dest = int(dest)
        left_index = int(left_index)
        right_index = int(right_index)
        claimed = int(claimed)
        if dest in registers or dest > 15:
            return False
        if left_index not in registers or right_index not in registers:
            return False
        value = apply_op(registers[left_index], op, registers[right_index])
        if value is None or value != claimed:
            return False
        registers[dest] = value
    values = set(registers.values())
    return all(target in values for target in targets)


def generate_curriculum(seed, count, seen, hard_fraction=0.3):
    if not 0 <= hard_fraction <= 1:
        raise ValueError("hard_fraction must be between 0 and 1")
    rng = random.Random(seed)
    rows = []
    while len(rows) < count:
        hard = rng.random() < hard_fraction
        puzzle = (
            make_puzzle(rng, step_count=7, target_count=4, start_count=4, max_value=10000)
            if hard
            else make_puzzle(rng)
        )
        if puzzle is None or puzzle["identity"] in seen:
            continue
        seen.add(puzzle["identity"])
        puzzle["curriculum"] = "hard" if hard else "standard"
        rows.append(puzzle)
    return rows


def known_identities(train_seed=42, train_count=8192, eval_seeds=(42, 43, 44), eval_count=256):
    train_rows, _ = generate_dataset(train_seed, train_count, eval_count)
    seen = {row["identity"] for row in train_rows}
    for seed in eval_seeds:
        _, eval_rows = generate_dataset(seed, train_count, eval_count)
        seen.update(row["identity"] for row in eval_rows)
    return seen


def select_rejection_rows(prompt_rows, candidates_by_prompt):
    if len(prompt_rows) != len(candidates_by_prompt):
        raise ValueError("prompt_rows and candidates_by_prompt must have the same length")
    selected = []
    for row, candidates in zip(prompt_rows, candidates_by_prompt):
        solved = []
        seen_answers = set()
        for candidate in candidates:
            answer = candidate.strip()
            if answer in seen_answers:
                continue
            seen_answers.add(answer)
            if verify_answer(row["starts"], row["targets"], answer):
                solved.append(answer)
        if not solved:
            continue
        answer = min(solved, key=lambda text: (len(text.splitlines()), text))
        selected.append({**row, "answer": answer, "source": "verifier_rejection"})
    return selected


def build_stage2_rows(selected_rows, replay_rows, seed):
    replay = [{**row, "source": row.get("source", "gold_replay")} for row in replay_rows[: 2 * len(selected_rows)]]
    rows = [dict(row) for row in selected_rows] * 2 + replay
    random.Random(seed).shuffle(rows)
    return rows
