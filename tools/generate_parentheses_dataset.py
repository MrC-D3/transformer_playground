#!/usr/bin/env python3
"""Generate balanced-parentheses classification datasets.

Each file contains an equal number of valid and invalid sequences. Invalid
examples are created by flipping one parenthesis in a valid sequence, making
them deliberately close to the positive examples.
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path


def is_balanced(sequence: str) -> bool:
    balance = 0
    for character in sequence:
        balance += 1 if character == "(" else -1
        if balance < 0:
            return False
    return balance == 0


def random_balanced(rng: random.Random, max_pairs: int) -> str:
    """Generate a non-empty Dyck-1 sequence with at most max_pairs pairs."""

    pair_count = rng.randint(1, max_pairs)

    def build(pairs: int) -> str:
        if pairs == 0:
            return ""
        inside_pairs = rng.randint(0, pairs - 1)
        after_pairs = pairs - 1 - inside_pairs
        return "(" + build(inside_pairs) + ")" + build(after_pairs)

    return build(pair_count)


def generate_split(
    rng: random.Random,
    size: int,
    max_pairs: int,
    used: set[str],
) -> list[tuple[int, str]]:
    if size <= 0 or size % 2 != 0:
        raise ValueError("la dimensione del dataset deve essere positiva e pari")

    positive_count = size // 2
    positives: list[str] = []
    attempts = 0
    while len(positives) < positive_count:
        attempts += 1
        if attempts > positive_count * 1000:
            raise RuntimeError("impossibile generare abbastanza esempi positivi unici")
        candidate = random_balanced(rng, max_pairs)
        if candidate in used:
            continue
        used.add(candidate)
        positives.append(candidate)

    negatives: list[str] = []
    attempts = 0
    while len(negatives) < positive_count:
        attempts += 1
        if attempts > positive_count * 1000:
            raise RuntimeError("impossibile generare abbastanza esempi negativi unici")
        source = rng.choice(positives)
        index = rng.randrange(len(source))
        replacement = ")" if source[index] == "(" else "("
        candidate = source[:index] + replacement + source[index + 1 :]
        if candidate in used or is_balanced(candidate):
            continue
        used.add(candidate)
        negatives.append(candidate)

    examples = [(1, word) for word in positives]
    examples.extend((0, word) for word in negatives)
    rng.shuffle(examples)
    return examples


def write_dataset(path: Path, examples: list[tuple[int, str]]) -> None:
    with path.open("w", encoding="ascii") as output:
        output.write(f"{len(examples)}\n")
        for label, sequence in examples:
            output.write(f"{label} {sequence}\n")


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="genera dataset bilanciati per classificare parentesi bilanciate"
    )
    parser.add_argument("--output-dir", type=Path, default=Path("datasets"))
    parser.add_argument("--train-size", type=int, default=20_000)
    parser.add_argument("--validation-size", type=int, default=4_000)
    parser.add_argument("--test-size", type=int, default=4_000)
    parser.add_argument(
        "--max-pairs",
        type=int,
        default=16,
        help="numero massimo di coppie per sequenza (lunghezza massima 2*valore)",
    )
    parser.add_argument(
        "--prefix",
        default="parentheses_",
        help="prefisso dei tre file generati",
    )
    parser.add_argument("--seed", type=int, default=20261003)
    return parser.parse_args()


def main() -> None:
    arguments = parse_arguments()
    if arguments.max_pairs <= 0:
        raise SystemExit("--max-pairs deve essere positivo")

    output_dir: Path = arguments.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    used: set[str] = set()

    splits = (
        (f"{arguments.prefix}training_set.txt", arguments.train_size, 0),
        (f"{arguments.prefix}validation_set.txt", arguments.validation_size, 1),
        (f"{arguments.prefix}test_set.txt", arguments.test_size, 2),
    )
    for filename, size, split_offset in splits:
        rng = random.Random(arguments.seed + split_offset)
        examples = generate_split(rng, size, arguments.max_pairs, used)
        write_dataset(output_dir / filename, examples)
        positive_count = sum(label == 1 for label, _ in examples)
        negative_count = len(examples) - positive_count
        maximum_length = max(len(sequence) for _, sequence in examples)
        print(
            f"{filename}: {len(examples)} esempi "
            f"({positive_count} positivi, {negative_count} negativi), "
            f"lunghezza massima {maximum_length}"
        )


if __name__ == "__main__":
    main()
