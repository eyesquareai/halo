import argparse
import json
import sys

from santa_synthetic import generate_dataset


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("seed", type=int)
    parser.add_argument("count", type=int)
    args = parser.parse_args()
    train_rows, _ = generate_dataset(args.seed, args.count, 0)
    for row in train_rows:
        record = {
            "prompt": [
                {"role": "user", "content": row["prompt"]},
                {"role": "assistant", "content": row["answer"]},
            ]
        }
        sys.stdout.write(json.dumps(record) + "\n")


if __name__ == "__main__":
    main()
