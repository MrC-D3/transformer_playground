#!/usr/bin/env python3
"""Generate a heterogeneous benchmark for balanced-parentheses classifiers."""

from __future__ import annotations

import argparse
import random
from pathlib import Path
from typing import Callable

from generate_parentheses_dataset import is_balanced, write_dataset


PositiveGenerator = Callable[[random.Random, int], str]
NegativeGenerator = Callable[[random.Random, str], str]


def balanced_exact(rng: random.Random, pairs: int) -> str:
    if pairs == 0:
        return ""
    inside = rng.randint(0, pairs - 1)
    after = pairs - 1 - inside
    return "(" + balanced_exact(rng, inside) + ")" + balanced_exact(rng, after)


def random_balanced(rng: random.Random, max_pairs: int) -> str:
    return balanced_exact(rng, rng.randint(1, max_pairs))


def flat_balanced(rng: random.Random, max_pairs: int) -> str:
    """Generate a sequence whose blocks have depth at most two."""

    remaining = rng.randint(1, max_pairs)
    blocks: list[str] = []
    while remaining:
        if remaining == 1 or rng.random() < 0.65:
            blocks.append("()")
            remaining -= 1
        else:
            blocks.append(rng.choice(["(())", "()()"]))
            remaining -= 2
    rng.shuffle(blocks)
    return "".join(blocks)


def deeply_nested(rng: random.Random, max_pairs: int) -> str:
    pairs = rng.randint(1, max_pairs)
    if pairs == 1:
        return "()"
    depth = rng.randint(max(2, pairs // 2), pairs)
    inside = balanced_exact(rng, pairs - depth)
    return "(" * depth + inside + ")" * depth


def flip_once(_rng: random.Random, source: str) -> str:
    index = _rng.randrange(len(source))
    replacement = ")" if source[index] == "(" else "("
    return source[:index] + replacement + source[index + 1 :]


def premature_close(_rng: random.Random, source: str) -> str:
    """Close before opening: the first character becomes a closing parenthesis."""

    return ")" + source[1:]


def unfinished_open(_rng: random.Random, source: str) -> str:
    """Leave an opening parenthesis unmatched at the end."""

    return source[:-1] + "("


def multiple_errors(rng: random.Random, source: str) -> str:
    for _ in range(100):
        indexes = rng.sample(range(len(source)), k=min(2, len(source)))
        characters = list(source)
        for index in indexes:
            characters[index] = ")" if characters[index] == "(" else "("
        candidate = "".join(characters)
        if not is_balanced(candidate):
            return candidate
    raise RuntimeError("impossibile generare un esempio con più errori")


def generate_split(
    rng: random.Random,
    size: int,
    max_pairs: int,
    positive_generator: PositiveGenerator,
    negative_generator: NegativeGenerator,
    used: set[str],
) -> list[tuple[int, str]]:
    if size <= 0 or size % 2 != 0:
        raise ValueError("la dimensione deve essere positiva e pari")

    target = size // 2
    positives: list[str] = []
    attempts = 0
    while len(positives) < target:
        attempts += 1
        if attempts > target * 5000:
            raise RuntimeError("impossibile generare abbastanza positivi unici")
        candidate = positive_generator(rng, max_pairs)
        if candidate in used or not is_balanced(candidate):
            continue
        used.add(candidate)
        positives.append(candidate)

    negatives: list[str] = []
    attempts = 0
    while len(negatives) < target:
        attempts += 1
        if attempts > target * 5000:
            raise RuntimeError("impossibile generare abbastanza negativi unici")
        source = rng.choice(positives)
        candidate = negative_generator(rng, source)
        if candidate in used or is_balanced(candidate):
            continue
        used.add(candidate)
        negatives.append(candidate)

    examples = [(1, sequence) for sequence in positives]
    examples.extend((0, sequence) for sequence in negatives)
    rng.shuffle(examples)
    return examples


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="genera una suite eterogenea per parentesi bilanciate"
    )
    parser.add_argument("--output-dir", type=Path, default=Path("datasets"))
    parser.add_argument("--size-per-split", type=int, default=4000)
    parser.add_argument("--max-pairs", type=int, default=16)
    parser.add_argument("--seed", type=int, default=20261006)
    return parser.parse_args()


def category_generators() -> tuple[tuple[str, PositiveGenerator, NegativeGenerator], ...]:
    return (
        ("iid", lambda rng, limit: random_balanced(rng, limit), flip_once),
        ("deep", deeply_nested, flip_once),
        ("flat", flat_balanced, flip_once),
        ("mixed", lambda rng, limit: balanced_exact(rng, rng.randint(1, limit)), flip_once),
        ("premature_error", lambda rng, limit: random_balanced(rng, limit), premature_close),
        ("unfinished_error", lambda rng, limit: random_balanced(rng, limit), unfinished_open),
        ("multiple_errors", lambda rng, limit: random_balanced(rng, limit), multiple_errors),
    )


def main() -> None:
    arguments = parse_arguments()
    if arguments.max_pairs <= 0:
        raise SystemExit("--max-pairs deve essere positivo")

    output_dir: Path = arguments.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    used: set[str] = set()
    categories = category_generators()
    all_examples: list[tuple[int, str]] = []
    for offset, (name, positive_generator, negative_generator) in enumerate(categories):
        examples = generate_split(
            random.Random(arguments.seed + offset),
            arguments.size_per_split,
            arguments.max_pairs,
            positive_generator,
            negative_generator,
            used,
        )
        write_dataset(output_dir / f"parentheses_benchmark_{name}_test_set.txt", examples)
        all_examples.extend(examples)
        print(
            f"{name}: {len(examples)} esempi "
            f"({sum(label == 1 for label, _ in examples)} positivi, "
            f"{sum(label == 0 for label, _ in examples)} negativi), "
            f"lunghezza massima {max(len(sequence) for _, sequence in examples)}"
        )

    random.Random(arguments.seed + len(categories)).shuffle(all_examples)
    write_dataset(output_dir / "parentheses_benchmark_all_test_set.txt", all_examples)
    print(
        f"all: {len(all_examples)} esempi "
        f"({sum(label == 1 for label, _ in all_examples)} positivi, "
        f"{sum(label == 0 for label, _ in all_examples)} negativi), "
        f"lunghezza massima {max(len(sequence) for _, sequence in all_examples)}"
    )


if __name__ == "__main__":
    main()
