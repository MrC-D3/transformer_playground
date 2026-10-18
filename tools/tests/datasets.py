#!/usr/bin/env python3
"""Generator invariants and independent audit of the committed datasets."""

from collections import Counter
from contextlib import redirect_stdout
from io import StringIO
from itertools import product
from pathlib import Path
import random
import json
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))

from generate_parentheses_dataset import (  # noqa: E402
    SequencePool, augment_flat_splits, balance_deep_additions, flat_block_sequences, generate_split,
    maximum_depth, read_dataset, reinforce_coverage, reinforce_deep, reinforce_swap_pairs,
    structural_group, swap_partners, write_dataset,
)
from analyze_parentheses_errors import Record, benchmark_categories, print_targets, separate_seen
from compare_oversampling import middle_examples


def oracle(sequence: str) -> tuple[int, str, str]:
    """Independent stack oracle, including the earliest unmatched closing."""
    stack = []
    first = None
    for index, character in enumerate(sequence, 1):
        if character == "(":
            stack.append(character)
        elif stack:
            stack.pop()
        elif first is None:
            first = index
    valid = first is None and not stack
    group = "valid" if valid else (
        "equal" if sequence.count("(") == sequence.count(")") else "unequal"
    )
    bucket = "valid" if valid else "end"
    if first is not None:
        bucket = "early" if first / len(sequence) <= 0.25 else (
            "middle" if first / len(sequence) <= 0.75 else "late"
        )
    return int(valid), group, bucket


class DatasetTests(unittest.TestCase):
    def test_middle_oversampling_selector(self) -> None:
        manifest = [json.loads(line) for line in
                    (ROOT / "datasets/parentheses_swap_pairs.jsonl").read_text().splitlines()]
        training = read_dataset(ROOT / "datasets/parentheses_training_set.txt")
        selected = middle_examples(manifest, training)
        self.assertEqual(len(selected), 1280)
        self.assertEqual(len(set(s for _, s in selected)),1280)
        self.assertEqual(sum(label for label,_ in selected),640)
        self.assertTrue(set(selected) <= set(training))
        self.assertEqual(Counter((y,len(s)) for y,s in selected),
                         {(y,n):80 for y in (0,1) for n in range(18,33,2)})
        for y,s in selected:
            self.assertEqual(oracle(s)[1:], ('valid','valid') if y else ('equal','middle'))
        self.assertEqual(selected, middle_examples(manifest, training))
        with self.assertRaises(ValueError):
            middle_examples(manifest, [])
        with self.assertRaises(ValueError):
            middle_examples(manifest+manifest, training)

    def assert_split(self, examples: list[tuple[int, str]], original_ratios: bool = True) -> None:
        counts = Counter()
        lengths = {group: Counter() for group in ("valid", "equal", "unequal")}
        for label, sequence in examples:
            expected, group, bucket = oracle(sequence)
            self.assertEqual(label, expected)
            self.assertEqual(structural_group(sequence), (group, bucket))
            self.assertLessEqual(len(sequence), 32)
            counts[group, bucket] += 1
            lengths[group][len(sequence)] += 1
        self.assertEqual(len({s for _, s in examples}), len(examples))
        if not original_ratios:
            return
        self.assertEqual(sum(lengths["valid"].values()), len(examples) // 2)
        self.assertEqual(sum(lengths["equal"].values()), len(examples) // 4)
        self.assertEqual(lengths["equal"], lengths["unequal"])
        self.assertEqual(lengths["valid"], Counter({k: 2 * v for k, v in lengths["equal"].items()}))
        for group, buckets in (
            ("equal", ("early", "middle", "late")),
            ("unequal", ("early", "middle", "late", "end")),
        ):
            values = [counts[group, bucket] for bucket in buckets]
            self.assertLessEqual(max(values) - min(values), 1)

    def test_exact_sampler_against_exhaustive_enumeration(self) -> None:
        for length in range(2, 11, 2):
            cells = {}
            for characters in product("()", repeat=length):
                sequence = "".join(characters)
                _, group, bucket = oracle(sequence)
                cells.setdefault((group, bucket), []).append(sequence)
            for (group, bucket), sequences in cells.items():
                pool = SequencePool(length, group, bucket)
                self.assertEqual(pool.total, len(sequences))
                for rank, sequence in enumerate(sequences):
                    self.assertEqual(pool.rank(sequence), rank)
                    self.assertEqual(pool.unrank(rank), sequence)
                # Exercise exclusions, exhausted pools and draws near saturation.
                pool.removed = list(range(0, len(sequences), 3))
                expected = set(sequences) - {sequences[i] for i in pool.removed}
                rng = random.Random(17)
                actual = {pool.draw(rng) for _ in range(pool.remaining)}
                self.assertEqual(actual, expected)
                self.assertEqual(pool.remaining, 0)

    def test_generation_and_exclusions(self) -> None:
        used = set()
        first = generate_split(random.Random(12), 240, 8, used)
        second = generate_split(random.Random(13), 120, 8, used)
        self.assert_split(first)
        self.assert_split(second)
        self.assertFalse({s for _, s in first} & {s for _, s in second})
        self.assertEqual(first, generate_split(random.Random(12), 240, 8, set()))

    def test_shallow_sampler(self) -> None:
        for length in range(2, 11, 2):
            expected = []
            for characters in product("()", repeat=length):
                s = "".join(characters)
                if oracle(s)[0] and maximum_depth(s) <= 2:
                    expected.append(s)
            pool = SequencePool(length, "valid", "valid", max_depth=2)
            self.assertEqual(pool.total, len(expected))
            self.assertEqual([pool.unrank(i) for i in range(pool.total)], expected)
            self.assertEqual([pool.rank(s) for s in expected], list(range(len(expected))))
            blocks = flat_block_sequences(length)
            self.assertEqual(len(blocks), len(set(blocks)))
            self.assertTrue(set(blocks) <= set(expected))

    def test_shallow_violations_sampler(self) -> None:
        for length in range(2, 11, 2):
            for bucket in ("early", "middle", "late"):
                expected = []
                for characters in product("()", repeat=length):
                    s = "".join(characters)
                    _, group, actual_bucket = oracle(s)
                    balance = 0
                    minimum = 0
                    for c in s:
                        balance += 1 if c == "(" else -1
                        minimum = min(minimum, balance)
                    if group == "equal" and bucket == actual_bucket and minimum >= -2:
                        expected.append(s)
                pool = SequencePool(length, "equal", bucket, min_balance=-2)
                self.assertEqual(pool.total, len(expected))
                self.assertEqual([pool.unrank(i) for i in range(pool.total)], expected)
                self.assertEqual([pool.rank(s) for s in expected], list(range(len(expected))))

    def test_exact_depth_sampler(self) -> None:
        for length in range(2, 11, 2):
            for depth in range(1, length // 2 + 2):
                expected = ["".join(chars) for chars in product("()", repeat=length)
                            if oracle("".join(chars))[0]
                            and maximum_depth("".join(chars)) == depth]
                pool = SequencePool(length, "valid", "valid", max_depth=depth, min_depth=depth)
                self.assertEqual(pool.total, len(expected))
                self.assertEqual([pool.unrank(i) for i in range(pool.total)], expected)
                self.assertEqual([pool.rank(s) for s in expected], list(range(len(expected))))

    def test_deep_reinforcement(self) -> None:
        base = [[(1, "()")], [(0, ")(")], [(1, "(())")]]
        excluded = {"(((())))"}
        result = reinforce_deep(base, excluded, max_pairs=4, min_depth=2, counts=(4, 2))
        self.assertEqual(result, reinforce_deep(base, excluded, max_pairs=4,
                                               min_depth=2, counts=(4, 2)))
        self.assertEqual(result[2], base[2])
        seen = set(excluded)
        for i, split in enumerate(result):
            self.assert_split(split, original_ratios=False)
            self.assertEqual([row for row in split if row in base[i]], base[i])
            additions = set(split) - set(base[i])
            self.assertTrue(all(label == 1 and maximum_depth(s) >= 2 for label, s in additions))
            self.assertFalse(seen & {s for _, s in split})
            seen.update(s for _, s in split)
        # Depth 4 has a single valid string, already excluded: no duplication.
        self.assertFalse(any(maximum_depth(s) == 4 for split in result for _, s in split))
        self.assertTrue(any(maximum_depth(s) == 3 for _, s in result[1]))
        for kwargs in ({"counts": (0, 0)}, {"counts": (-1, 1)}, {"min_depth": 17}):
            with self.assertRaises(ValueError):
                reinforce_deep(base, excluded, **kwargs)
        with self.assertRaises(ValueError):
            reinforce_deep(base, {"()"})

    def test_exact_negative_depth_and_balance(self) -> None:
        for length in range(2, 9, 2):
            rows = ["".join(chars) for chars in product("()", repeat=length)]
            for depth in range(1, length // 2 + 1):
                for group, final, buckets in (("equal", 0, ("early", "middle", "late")),
                                              ("unequal", -2, ("early", "middle", "late")),
                                              ("unequal", 2, ("end",))):
                    for bucket in buckets:
                        expected = [s for s in rows if oracle(s)[1:] == (group, bucket)
                                    and maximum_depth(s) == depth
                                    and s.count("(") - s.count(")") == final]
                        pool = SequencePool(length, group, bucket, min_depth=depth,
                                            max_depth=depth, final_balance=final)
                        self.assertEqual(pool.total, len(expected))
                        self.assertEqual([pool.unrank(i) for i in range(pool.total)], expected)
                        self.assertEqual([pool.rank(s) for s in expected], list(range(len(expected))))

    def test_matched_deep_negatives(self) -> None:
        base = [[(1, "()")], [(0, ")(")], [(1, "(())")]]
        excluded = {"(((())))"}
        deep = reinforce_deep(base, excluded, max_pairs=4, min_depth=2, counts=(4, 2))
        result = balance_deep_additions(base, deep, excluded)
        self.assertEqual(result, balance_deep_additions(base, deep, excluded))
        self.assertEqual(result[2], base[2])
        seen = set(excluded)
        for i, split in enumerate(result):
            self.assert_split(split, original_ratios=False)
            self.assertEqual([row for row in split if row in deep[i]], deep[i])
            pos = set(deep[i]) - set(base[i])
            neg = set(split) - set(deep[i])
            self.assertEqual(Counter((len(s), maximum_depth(s)) for _, s in pos),
                             Counter((len(s), maximum_depth(s)) for _, s in neg))
            self.assertTrue(all(y == 0 and s.count("(")-s.count(")") in (-2, 0, 2) for y, s in neg))
            self.assertFalse(seen & {s for _, s in split})
            seen.update(s for _, s in split)
        # Impossible matched cells must fail, not silently relax constraints.
        blocked = {"".join(chars) for n in (4, 6, 8) for chars in product("()", repeat=n)
                   if not oracle("".join(chars))[0]}
        with self.assertRaises(ValueError):
            balance_deep_additions([[], [], []], [[(1, "((()))")], [], []], blocked)

    def test_coverage(self) -> None:
        result = reinforce_coverage([[], [], []], {"()", "(())"}, set(),
                                    max_pairs=8, short_max_pairs=5, hard_counts=(20, 20))
        self.assertEqual(result, reinforce_coverage([[], [], []], {"()", "(())"}, set(),
                                                    max_pairs=8, short_max_pairs=5, hard_counts=(20, 20)))
        self.assertEqual(result[2], [])
        self.assertFalse({s for _, s in result[0]} & {s for _, s in result[1]})
        for split in result[:2]:
            self.assert_split(split, original_ratios=False)
            for length in range(6, 17, 2):
                self.assertTrue(any(label and len(s) == length for label, s in split))
                self.assertTrue(any(not label and len(s) == length for label, s in split))
        for length in (2, 4):
            self.assertEqual({s for _, s in result[0] if len(s) == length},
                             {"".join(chars) for chars in product("()", repeat=length)})
            self.assertFalse(any(len(s) == length for _, s in result[1]))
        with self.assertRaises(ValueError):
            reinforce_coverage([[], [], []], set(), {"()"})
        with self.assertRaises(ValueError):
            reinforce_coverage([[], [], []], set(), set(), hard_counts=(1, 0))

    def assert_swap_manifest(self, splits, manifest) -> None:
        assigned = {name: set(splits[i]) for i, name in enumerate(("training", "validation"))}
        used = set()
        for pair in manifest:
            positive, negative = pair["positive"], pair["negative"]
            self.assertEqual(oracle(positive)[0], 1)
            self.assertEqual(oracle(negative)[1:], ("equal", pair["first_violation"]))
            self.assertEqual(len(positive), pair["length"])
            self.assertEqual(len(positive), len(negative))
            self.assertEqual(maximum_depth(positive), maximum_depth(negative))
            self.assertEqual(maximum_depth(positive), pair["max_prefix_balance"])
            differences = [i + 1 for i, (a, b) in enumerate(zip(positive, negative)) if a != b]
            self.assertEqual(differences, pair["swap_positions_1based"])
            self.assertEqual(len(differences), 2)
            i, j = (k - 1 for k in differences)
            chars = list(positive)
            chars[i], chars[j] = chars[j], chars[i]
            self.assertEqual("".join(chars), negative)
            self.assertIn((1, positive), assigned[pair["split"]])
            self.assertIn((0, negative), assigned[pair["split"]])
            self.assertFalse({positive, negative} & used)
            used.update((positive, negative))

    def test_swap_partners_exhaustive(self) -> None:
        for n in range(2, 9, 2):
            for chars in product("()", repeat=n):
                positive = "".join(chars)
                if not oracle(positive)[0]:
                    continue
                for bucket in ("early", "middle", "late"):
                    expected = set()
                    for i in range(n):
                        for j in range(i+1, n):
                            candidate = list(positive)
                            candidate[i], candidate[j] = candidate[j], candidate[i]
                            s = "".join(candidate)
                            if oracle(s)[1:] == ("equal", bucket) and maximum_depth(s) == maximum_depth(positive):
                                expected.add(s)
                    actual = {s for s, _, _ in swap_partners(positive, bucket, set(), random.Random(7))}
                    self.assertEqual(actual, expected)
                    self.assertEqual(list(swap_partners(positive, bucket, actual, random.Random(7))), [])

    def test_swap_reinforcement(self) -> None:
        base = [[(1, "()")], [(0, ")(")], [(1, "(())")]]
        result, manifest = reinforce_swap_pairs(base, {"()()()()()"}, (10, 12), (3, 1))
        self.assertEqual((result, manifest), reinforce_swap_pairs(base, {"()()()()()"}, (10, 12), (3, 1)))
        self.assert_swap_manifest(result, manifest)
        self.assertEqual(result[2], base[2])
        self.assertEqual(Counter((p["split"], p["length"], p["first_violation"]) for p in manifest),
                         {(name,n,b): count for name,count in (("training",3),("validation",1))
                          for n in (10,12) for b in ("early","middle","late")})
        for before, after in zip(base,result):
            self.assertEqual([row for row in after if row in before],before)
        for kwargs in ({"lengths": (2,)}, {"lengths": (9,)}, {"counts": (0,0)}):
            with self.assertRaises(ValueError):
                reinforce_swap_pairs(base, set(), **kwargs)

    def test_evaluation_partitions_and_categories(self) -> None:
        rows = read_dataset(ROOT / "datasets/parentheses_benchmark_all_test_set.txt")
        records = [Record(s, label, label, len(s), 0, 0, None, "valid") for label, s in rows]
        categories = benchmark_categories(records)
        self.assertEqual(len(categories), 7)
        self.assertTrue(all(len(items) == 4000 for items in categories.values()))
        seen = {s for _, s in rows[:100]}
        overlapping, independent = separate_seen(records, seen)
        self.assertEqual(len(overlapping), 100)
        self.assertEqual(len(independent), 27900)
        self.assertFalse({r.sequence for r in independent} & seen)
        with self.assertRaises(ValueError):
            benchmark_categories(records[:-1])
        output = StringIO()
        with redirect_stdout(output):
            print_targets("test", {"empty": [], "perfect": records[:1]}, 97)
        self.assertIn("NON MISURABILE", output.getvalue())
        self.assertIn("OK", output.getvalue())

    def test_flat_augmentation(self) -> None:
        used = set()
        base = [generate_split(random.Random(40+i), 120, 8, used) for i in range(3)]
        result = augment_flat_splits(base, [48, 16, 0], set(), (14, 16))
        self.assertEqual(result, augment_flat_splits(base, [48, 16, 0], set(), (14, 16)))
        self.assertEqual(result[2], base[2])
        seen = set()
        for before, after, count in zip(base, result, (48, 16, 0)):
            self.assert_split(after)
            self.assertTrue(set(before) <= set(after))
            self.assertEqual(len(after), len(before) + 2 * count)
            added = set(after) - set(before)
            self.assertEqual(sum(label for label, _ in added), count)
            self.assertTrue(all(maximum_depth(s) <= 2 for label, s in added if label))
            self.assertTrue(all(len(s) in (14, 16) for _, s in added))
            current = {s for _, s in after}
            self.assertFalse(seen & current)
            seen.update(current)
        with self.assertRaises(ValueError):
            augment_flat_splits(base, [3, 0, 0], set(), (14, 16))
        with self.assertRaises(ValueError):
            augment_flat_splits(base, [48, 16, 0], {base[0][0][1]}, (14, 16))

    def test_impossible_parameters(self) -> None:
        for size, pairs in ((0, 8), (6, 8), (4, 0), (4, 1)):
            with self.assertRaises(ValueError):
                generate_split(random.Random(1), size, pairs, set())

    def test_cli_reproducibility_and_no_partial_replacement(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            excluded = root / "excluded.txt"
            write_dataset(excluded, [(1, "()"), (0, ")(")])
            command = [
                sys.executable, str(ROOT / "tools/generate_parentheses_dataset.py"),
                "--output-dir", str(root), "--train-size", "240",
                "--validation-size", "120", "--test-size", "120",
                "--max-pairs", "8", "--exclude", str(excluded),
                "--flat-train-positives", "0", "--flat-validation-positives", "0",
            ]
            subprocess.run(command, check=True, capture_output=True)
            paths = sorted(root.glob("parentheses_*.txt"))
            original = [path.read_bytes() for path in paths]
            seen = {"()", ")("}
            for path in paths:
                examples = read_dataset(path)
                self.assert_split(examples)
                sequences = {s for _, s in examples}
                self.assertFalse(seen & sequences)
                seen.update(sequences)
            subprocess.run(command, check=True, capture_output=True)
            self.assertEqual(original, [path.read_bytes() for path in paths])
            failed = subprocess.run(command + ["--deep", "--coverage"], capture_output=True)
            self.assertNotEqual(failed.returncode, 0)
            self.assertEqual(original, [path.read_bytes() for path in paths])
            failed = subprocess.run(command + ["--test-size", "3"], capture_output=True)
            self.assertNotEqual(failed.returncode, 0)
            self.assertEqual(original, [path.read_bytes() for path in paths])

    def test_committed_splits(self) -> None:
        excluded = {s for _, s in read_dataset(ROOT / "datasets/parentheses_benchmark_all_test_set.txt")}
        used = set(excluded)
        base = [generate_split(random.Random(20261003+i), size, 16, used)
                for i, size in enumerate((20000, 4000, 4000))]
        reproduced = augment_flat_splits(base, [1600, 320, 0], excluded)
        flat_base = reproduced
        deep = reinforce_deep(flat_base, excluded)
        balanced = balance_deep_additions(flat_base, deep, excluded)
        seen_deep = set(excluded)
        for offset, (name, size) in enumerate((("training", 28672), ("validation", 5734), ("test", 4000))):
            actual = balanced[offset]
            self.assertEqual(len(actual), size)
            self.assertEqual(actual, balanced[offset])
            self.assert_split(actual, original_ratios=name == "test")
            original_rows = set(flat_base[offset])
            self.assertEqual([row for row in actual if row in original_rows], flat_base[offset])
            self.assertFalse({s for _, s in actual} & seen_deep)
            seen_deep.update(s for _, s in actual)
            self.assertEqual(sum(y for y, _ in actual), len(actual)//2)
            deep_rows = set(deep[offset])
            self.assertEqual([row for row in actual if row in deep_rows], deep[offset])
            negatives = set(actual) - deep_rows
            additions = deep_rows - set(flat_base[offset])
            self.assertTrue(all(label == 1 for label, _ in additions))
            self.assertTrue(all(label == 0 and s.count("(")-s.count(")") in (-2, 0, 2)
                                for label, s in negatives))
            self.assertEqual(Counter((len(s), maximum_depth(s)) for _, s in additions),
                             Counter((len(s), maximum_depth(s)) for _, s in negatives))
            if offset < 2:
                expected = {d: (400, 80)[offset] for d in range(8, 14)}
                expected.update({14: (320, 64)[offset], 15: (16, 3)[offset]})
                self.assertEqual(Counter(maximum_depth(s) for _, s in additions), expected)
        swapped, manifest = reinforce_swap_pairs(balanced, excluded)
        self.assert_swap_manifest(swapped, manifest)
        self.assertEqual(len(manifest), 2304)
        saved_manifest = [json.loads(line) for line in
                          (ROOT / "datasets/parentheses_swap_pairs.jsonl").read_text().splitlines()]
        self.assertEqual(manifest, saved_manifest)
        self.assertEqual(Counter((p["split"],p["length"],p["first_violation"]) for p in manifest),
                         {(name,n,b): count for name,count in (("training",80),("validation",16))
                          for n in range(18,33,2) for b in ("early","middle","late")})
        seen = set(excluded)
        for i,(name,size) in enumerate((("training",32512),("validation",6502),("test",4000))):
            actual = read_dataset(ROOT / f"datasets/parentheses_{name}_set.txt")
            self.assertEqual(actual, swapped[i])
            self.assertEqual(len(actual),size)
            self.assert_split(actual, original_ratios=name=="test")
            self.assertEqual(sum(y for y,_ in actual),size//2)
            original = set(balanced[i])
            self.assertEqual([r for r in actual if r in original],balanced[i])
            self.assertFalse(seen & {s for _,s in actual})
            seen.update(s for _,s in actual)
            added = set(actual)-original
            self.assertEqual(Counter((len(s),maximum_depth(s)) for y,s in added if y==1),
                             Counter((len(s),maximum_depth(s)) for y,s in added if y==0))
        # The optional coverage recipe remains reproducible and checked, even
        # though these larger splits are no longer the active files.
        reproduced = reinforce_coverage(flat_base, excluded, set())
        seen = set()
        for offset, (name, expected) in enumerate((("training", 29888), ("validation", 5928), ("test", 4000))):
            examples = reproduced[offset]
            self.assertEqual(len(examples), expected)
            self.assert_split(examples, original_ratios=name == "test")
            sequences = {s for _, s in examples}
            self.assertFalse(seen & sequences)
            self.assertEqual(examples, reproduced[offset])
            self.assertTrue(set(flat_base[offset]) <= set(examples))
            self.assertTrue(all(len(s) <= 16 for s in sequences & excluded))
            if name != "test":
                for length in range(6, 33, 2):
                    self.assertTrue(any(label and len(s) == length for label, s in examples))
                    self.assertTrue(any(not label and len(s) == length for label, s in examples))
                additions = set(examples) - set(flat_base[offset])
                hard = [s for label, s in additions if not label and len(s) >= 18]
                expected_per_length = 300 if name == "training" else 60
                self.assertEqual(Counter(map(len, hard)), {n: expected_per_length for n in range(18, 33, 2)})
                self.assertEqual(Counter(oracle(s)[2] for s in hard),
                                 {"early": 2 * expected_per_length, "middle": 4 * expected_per_length,
                                  "late": 2 * expected_per_length})
                for s in hard:
                    self.assertEqual(oracle(s)[1], "equal")
                    balance = 0
                    for c in s:
                        balance += 1 if c == "(" else -1
                        self.assertGreaterEqual(balance, -2)
            else:
                self.assertEqual(examples, base[offset])
            seen.update(sequences)


if __name__ == "__main__":
    unittest.main()
