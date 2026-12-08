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


def make_puzzle(rng):
    starts = [rng.randint(2, 20) for _ in range(3)]
    registers = list(starts)
    steps = []
    for step_index in range(6):
        for _ in range(200):
            left_index = rng.randrange(len(registers))
            right_index = rng.randrange(len(registers))
            op = rng.choices(["+", "-", "*", "/"], weights=[3, 2, 3, 1])[0]
            value = apply_op(registers[left_index], op, registers[right_index])
            if value is None or value <= 1 or value > 5000:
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
    targets = [registers[5], registers[7], registers[8]]
    if len(set(targets)) != 3:
        return None
    prompt = (
        "Solve this synthetic register puzzle. "
        f"Starts: R0={starts[0]}, R1={starts[1]}, R2={starts[2]}. "
        f"Targets: {targets[0]}, {targets[1]}, {targets[2]}. "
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
