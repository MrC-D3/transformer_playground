#!/usr/bin/env python3
"""Generate balanced-parentheses classification datasets.

Base files contain 50% valid sequences, 25% invalid sequences with equal
counts, and 25% invalid sequences with unequal counts. Optional coverage
reinforcement adds short examples and more equal-count negatives. Sampling
is without replacement; short benchmark overlap is explicitly regression-only.
Alternative deep reinforcement adds only valid sequences with exact depth
quotas, preserving strict exclusions and all previous examples.
The swap-pairs recipe retains balanced deep reinforcement and adds auditable
valid/invalid pairs differing only by a swap of two opposite parentheses.
"""

from __future__ import annotations

import argparse
import json
from bisect import bisect_right, insort
from collections import Counter
from functools import lru_cache
from itertools import product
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


PREFIX_BUCKETS = ("early", "middle", "late")
UNEQUAL_BUCKETS = (*PREFIX_BUCKETS, "end")
HISTORICAL_BENCHMARK = (
    Path(__file__).resolve().parents[1]
    / "datasets/parentheses_benchmark_all_test_set.txt"
)


def position_bucket(position: int, length: int) -> str:
    if 4 * position <= length:
        return "early"
    return "middle" if 4 * position <= 3 * length else "late"


def structural_group(sequence: str) -> tuple[str, str]:
    balance = 0
    first = None
    for position, character in enumerate(sequence, 1):
        balance += 1 if character == "(" else -1
        if balance < 0 and first is None:
            first = position_bucket(position, len(sequence))
    if first is None and balance == 0:
        return "valid", "valid"
    return ("equal" if balance == 0 else "unequal", first or "end")


class SequencePool:
    """Count and sample one (length, counts, first-violation) cell exactly.

    Dynamic programming counts completions of a prefix. Lexicographic ranks
    let us exclude existing strings and draw uniformly without replacement,
    even when a short-length cell is almost exhausted. No enumeration of 2**L
    strings and no potentially unbounded rejection loop are needed.
    """

    def __init__(self, length: int, group: str, bucket: str, max_depth: int | None = None,
                 min_balance: int | None = None, min_depth: int = 0,
                 final_balance: int | None = None) -> None:
        self.length = length
        self.group = group
        self.bucket = bucket
        self.max_depth = max_depth
        self.min_balance = min_balance
        self.min_depth = min_depth
        self.final_balance = final_balance
        self.removed: list[int] = []

        @lru_cache(maxsize=None)
        def completions(position: int, balance: int, violated: bool, reached: bool) -> int:
            if position == length:
                if not reached or (final_balance is not None and balance != final_balance):
                    return 0
                if group == "valid":
                    return int(balance == 0 and not violated)
                if group == "equal":
                    return int(balance == 0 and violated)
                return int(balance != 0 and (violated if bucket != "end" else not violated))
            return sum(
                completions(position + 1, balance + delta, violated or balance + delta < 0,
                            reached or balance + delta >= min_depth)
                for delta in (1, -1)
                if self.allowed(position + 1, balance + delta, violated)
            )

        self.completions = completions
        self.total = completions(0, 0, False, min_depth <= 0)

    def allowed(self, position: int, balance: int, violated: bool) -> bool:
        if self.min_balance is not None and balance < self.min_balance:
            return False
        if self.max_depth is not None and balance > self.max_depth:
            return False
        if balance < 0 and not violated:
            return position_bucket(position, self.length) == self.bucket
        return True

    def opening_count(self, position: int, balance: int, violated: bool, reached: bool) -> int:
        if not self.allowed(position + 1, balance + 1, violated):
            return 0
        return self.completions(position + 1, balance + 1, violated or balance + 1 < 0,
                                reached or balance + 1 >= self.min_depth)

    def rank(self, sequence: str) -> int:
        rank = balance = 0
        violated = False
        reached = self.min_depth <= 0
        for position, character in enumerate(sequence):
            if character == ")":
                rank += self.opening_count(position, balance, violated, reached)
            balance += 1 if character == "(" else -1
            violated |= balance < 0
            reached |= balance >= self.min_depth
        return rank

    def unrank(self, rank: int) -> str:
        characters: list[str] = []
        balance = 0
        violated = False
        reached = self.min_depth <= 0
        for position in range(self.length):
            openings = self.opening_count(position, balance, violated, reached)
            if rank < openings:
                characters.append("(")
                balance += 1
            else:
                rank -= openings
                characters.append(")")
                balance -= 1
            violated |= balance < 0
            reached |= balance >= self.min_depth
        return "".join(characters)

    @property
    def remaining(self) -> int:
        return self.total - len(self.removed)

    def draw(self, rng: random.Random) -> str:
        # Find the k-th rank not present in the sorted exclusion list.
        index = rng.randrange(self.remaining)
        low, high = index, index + len(self.removed)
        while low < high:
            middle = (low + high) // 2
            if middle + 1 - bisect_right(self.removed, middle) >= index + 1:
                high = middle
            else:
                low = middle + 1
        insort(self.removed, low)
        return self.unrank(low)


def generate_split(
    rng: random.Random,
    size: int,
    max_pairs: int,
    used: set[str],
) -> list[tuple[int, str]]:
    if size <= 0 or size % 4 != 0:
        raise ValueError("la dimensione deve essere positiva e multipla di 4")
    if max_pairs <= 0:
        raise ValueError("max_pairs deve essere positivo")

    groups = [("valid", "valid")]
    groups += [("equal", bucket) for bucket in PREFIX_BUCKETS]
    groups += [("unequal", bucket) for bucket in UNEQUAL_BUCKETS]
    pools = {
        (length, group, bucket): SequencePool(length, group, bucket)
        for length in range(2, 2 * max_pairs + 1, 2)
        for group, bucket in groups
    }
    for sequence in sorted(used):
        key = (len(sequence), *structural_group(sequence))
        if key in pools:
            pool = pools[key]
            pool.removed.append(pool.rank(sequence))
    for pool in pools.values():
        pool.removed.sort()

    examples: list[tuple[int, str]] = []
    for index in range(size // 4):
        equal_bucket = PREFIX_BUCKETS[index % len(PREFIX_BUCKETS)]
        unequal_bucket = UNEQUAL_BUCKETS[index % len(UNEQUAL_BUCKETS)]
        available = [
            length for length in range(2, 2 * max_pairs + 1, 2)
            if pools[length, "valid", "valid"].remaining >= 2
            and pools[length, "equal", equal_bucket].remaining
            and pools[length, "unequal", unequal_bucket].remaining
        ]
        if not available:
            raise ValueError(
                "esempi unici insufficienti per le quote e le lunghezze richieste; "
                "ridurre le dimensioni o aumentare --max-pairs"
            )
        length = rng.choice(available)
        for group, bucket in (
            ("valid", "valid"), ("valid", "valid"),
            ("equal", equal_bucket), ("unequal", unequal_bucket),
        ):
            sequence = pools[length, group, bucket].draw(rng)
            examples.append((int(group == "valid"), sequence))

    used.update(sequence for _, sequence in examples)
    rng.shuffle(examples)
    return examples


def maximum_depth(sequence: str) -> int:
    balance = depth = 0
    for character in sequence:
        balance += 1 if character == "(" else -1
        depth = max(depth, balance)
    return depth


def flat_block_sequences(length: int) -> list[str]:
    """All concatenations of () and (()) of a given length (a small family)."""
    if length == 0:
        return [""]
    return [
        block + suffix
        for block in ("()", "(())") if len(block) <= length
        for suffix in flat_block_sequences(length - len(block))
    ]


def augment_flat_splits(
    splits: list[list[tuple[int, str]]],
    positive_counts: list[int],
    excluded: set[str],
    lengths: tuple[int, ...] = (26, 28, 30, 32),
    seed: int = 20261005,
) -> list[list[tuple[int, str]]]:
    """Append shallow positives and matched negatives, preserving all old rows.

    Negatives retain the equal/unequal-count mixture and first-violation quotas.
    Each length receives the same number of additions. At most half the new
    positives belong to ()/(()) blocks; scarce block examples are allocated
    proportionally across splits before drawing, so training cannot exhaust
    the validation quota. The other positives have depth <= 2 but are outside
    that narrow family. Non-augmented splits are returned unchanged.
    """
    if len(splits) != len(positive_counts):
        raise ValueError("serve una quota per ogni split")
    if not lengths or len(set(lengths)) != len(lengths) or any(n <= 0 or n % 2 for n in lengths):
        raise ValueError("le lunghezze devono essere positive, pari e distinte")
    if any(n < 0 or n % (2 * len(lengths)) for n in positive_counts):
        raise ValueError("i positivi flat aggiunti devono essere multipli di 2 * numero lunghezze")
    used = set(excluded)
    for split in splits:
        sequences = {sequence for _, sequence in split}
        if len(sequences) != len(split) or sequences & used:
            raise ValueError("duplicati o sovrapposizioni negli split di partenza")
        used.update(sequences)
    if not any(positive_counts):
        return [list(split) for split in splits]

    rng = random.Random(seed)
    result = [list(split) for split in splits]
    # Counts per length; one quartet adds two positives and two negatives.
    quartets = [n // (2 * len(lengths)) for n in positive_counts]
    offsets = [sum(label == 0 and structural_group(s)[0] == "equal" for label, s in split)
               for split in splits]
    for length in lengths:
        all_blocks = set(flat_block_sequences(length))
        blocks = sorted(all_blocks - used)
        rng.shuffle(blocks)
        budget = min(len(blocks), sum(quartets))
        shares = [budget * n // sum(quartets) for n in quartets]
        # Largest remainder allocation, deterministic ties by split index.
        order = sorted(range(len(splits)), key=lambda i: (-(budget * quartets[i] % sum(quartets)), i))
        for i in order[:budget - sum(shares)]:
            shares[i] += 1

        shallow = SequencePool(length, "valid", "valid", max_depth=2)
        shallow.removed = sorted({
            shallow.rank(s) for s in used | all_blocks
            if len(s) == length and is_balanced(s) and maximum_depth(s) <= 2
        })
        if shallow.remaining < 2 * sum(quartets) - budget:
            raise ValueError(f"positivi flat unici insufficienti alla lunghezza {length}")
        negatives = {
            (group, bucket): SequencePool(length, group, bucket)
            for group, buckets in (("equal", PREFIX_BUCKETS), ("unequal", UNEQUAL_BUCKETS))
            for bucket in buckets
        }
        for sequence in sorted(used):
            group = structural_group(sequence)
            if len(sequence) == length and group in negatives:
                pool = negatives[group]
                pool.removed.append(pool.rank(sequence))
        for pool in negatives.values():
            pool.removed.sort()
        for i, count in enumerate(quartets):
            for j in range(count):
                positives = [blocks.pop() if j < shares[i] else shallow.draw(rng), shallow.draw(rng)]
                additions = [(1, s) for s in positives]
                for group, buckets in (("equal", PREFIX_BUCKETS), ("unequal", UNEQUAL_BUCKETS)):
                    bucket = buckets[offsets[i] % len(buckets)]
                    pool = negatives[group, bucket]
                    if pool.remaining == 0:
                        raise ValueError(f"negativi {group}/{bucket} esauriti alla lunghezza {length}")
                    additions.append((0, pool.draw(rng)))
                offsets[i] += 1
                result[i].extend(additions)
                used.update(sequence for _, sequence in additions)
    for i, count in enumerate(positive_counts):
        if count:
            random.Random(seed + i + 1).shuffle(result[i])
    return result


def available_pool(length: int, group: str, bucket: str, used: set[str],
                   **constraints: int) -> SequencePool:
    pool = SequencePool(length, group, bucket, **constraints)
    for sequence in used:
        if len(sequence) != length or structural_group(sequence) != (group, bucket):
            continue
        balance = 0
        balances = []
        for character in sequence:
            balance += 1 if character == "(" else -1
            balances.append(balance)
        if pool.max_depth is not None and max(balances) > pool.max_depth:
            continue
        if pool.min_balance is not None and min(balances) < pool.min_balance:
            continue
        if max(balances) < pool.min_depth:
            continue
        if pool.final_balance is not None and balance != pool.final_balance:
            continue
        pool.removed.append(pool.rank(sequence))
    pool.removed.sort()
    return pool


def reinforce_deep(
    splits: list[list[tuple[int, str]]], excluded: set[str],
    max_pairs: int = 16, min_depth: int = 8,
    counts: tuple[int, int] = (400, 80), seed: int = 20261017,
) -> list[list[tuple[int, str]]]:
    """Add only valid sequences, stratified by exact maximum depth.

    Counts are caps per depth, not guaranteed quotas. Scarce pools are shared
    proportionally between training and validation before any draws. Lengths
    rotate while available; no rejection sampling, duplication or test reuse.
    """
    if len(splits) != 3 or not 1 <= min_depth <= max_pairs:
        raise ValueError("servono tre split e 1 <= profondità minima <= max_pairs")
    if len(counts) != 2 or any(n < 0 for n in counts) or sum(counts) == 0:
        raise ValueError("quote deep non negative, con somma positiva, richieste")
    used = set(excluded)
    for split in splits:
        sequences = {s for _, s in split}
        if len(sequences) != len(split) or sequences & used:
            raise ValueError("duplicati o sovrapposizioni negli split di partenza")
        used.update(sequences)
    result = [list(split) for split in splits]
    rng = random.Random(seed)
    for depth in range(min_depth, max_pairs + 1):
        pools = [available_pool(length, "valid", "valid", used,
                                max_depth=depth, min_depth=depth)
                 for length in range(2 * depth, 2 * max_pairs + 1, 2)]
        budget = min(sum(counts), sum(pool.remaining for pool in pools))
        shares = [budget * n // sum(counts) for n in counts]
        order = sorted(range(2), key=lambda i: (-(budget * counts[i] % sum(counts)), i))
        for i in order[:budget - sum(shares)]:
            shares[i] += 1
        selected = []
        while len(selected) < budget:
            for pool in pools:
                if pool.remaining and len(selected) < budget:
                    selected.append((1, pool.draw(rng)))
        rng.shuffle(selected)
        result[0].extend(selected[:shares[0]])
        result[1].extend(selected[shares[0]:])
        used.update(s for _, s in selected)
    # Preserve the order of the existing examples; merge additions throughout
    # each split rather than appending a positive-only tail to online SGD.
    for i in range(2):
        added = result[i][len(splits[i]):]
        merge_rng = random.Random(seed + i + 1)
        merge_rng.shuffle(added)
        slots = set(merge_rng.sample(range(len(result[i])), len(added)))
        old_iter, new_iter = iter(splits[i]), iter(added)
        result[i] = [next(new_iter) if j in slots else next(old_iter)
                     for j in range(len(result[i]))]
    return result


def balance_deep_additions(
    base: list[list[tuple[int, str]]], deep: list[list[tuple[int, str]]],
    excluded: set[str], seed: int = 20271017,
) -> list[list[tuple[int, str]]]:
    """Match every added deep positive with a negative of identical length/depth.

    Preserve the positive-only experiment exactly as a subsequence. Negative
    families alternate among final balances 0, -2, +2 when feasible. Prefix
    violation buckets are balanced within each cell/family; +2 includes only
    unfinished strings without a negative prefix. Exhaustion raises before
    the CLI writes any dataset, rather than silently weakening the match.
    """
    if len(base) != 3 or len(deep) != 3 or deep[2] != base[2]:
        raise ValueError("servono tre split e test invariato")
    used = set(excluded)
    demands = []
    for before, after in zip(base, deep):
        original = set(before)
        sequences = {s for _, s in after}
        if len(sequences) != len(after) or sequences & used or not original <= set(after):
            raise ValueError("split sovrapposti o esempi precedenti mancanti")
        used.update(sequences)
        added = set(after) - original
        if any(label != 1 for label, _ in added):
            raise ValueError("il rinforzo di partenza deve contenere solo nuovi positivi")
        demands.append(Counter((len(s), maximum_depth(s)) for _, s in added))
    additions: list[list[tuple[int, str]]] = [[], [], []]
    rng = random.Random(seed)
    for length, depth in sorted(set(demands[0]) | set(demands[1])):
        families = []
        for group, final, buckets in (("equal", 0, PREFIX_BUCKETS),
                                      ("unequal", -2, PREFIX_BUCKETS),
                                      ("unequal", 2, ("end",))):
            families.append([available_pool(length, group, bucket, used,
                                             max_depth=depth, min_depth=depth,
                                             final_balance=final) for bucket in buckets])
        required = sum(demand[length, depth] for demand in demands)
        if sum(p.remaining for family in families for p in family) < required:
            raise ValueError(f"negativi unici insufficienti: lunghezza {length}, profondità {depth}")
        family_counts = [0] * len(families)
        bucket_counts = [[0] * len(family) for family in families]
        selected = []
        for _ in range(required):
            available = [f for f, family in enumerate(families) if any(p.remaining for p in family)]
            f = min(available, key=lambda f: (family_counts[f], f))
            b = min((b for b, p in enumerate(families[f]) if p.remaining),
                    key=lambda b: (bucket_counts[f][b], b))
            sequence = families[f][b].draw(rng)
            selected.append((0, sequence))
            used.add(sequence)
            family_counts[f] += 1
            bucket_counts[f][b] += 1
        # Share the same mixture: training must not exhaust scarce families
        # before validation gets any examples from them.
        rng.shuffle(selected)
        split_at = demands[0][length, depth]
        additions[0].extend(selected[:split_at])
        additions[1].extend(selected[split_at:])
    result = [list(split) for split in deep]
    for i in range(2):
        merge_rng = random.Random(seed + i + 1)
        merge_rng.shuffle(additions[i])
        size = len(deep[i]) + len(additions[i])
        slots = set(merge_rng.sample(range(size), len(additions[i])))
        old_iter, new_iter = iter(deep[i]), iter(additions[i])
        result[i] = [next(new_iter) if j in slots else next(old_iter) for j in range(size)]
    return result


def swap_partners(positive: str, bucket: str, used: set[str], rng: random.Random):
    """Yield invalid swaps preserving length, counts and maximum prefix balance."""
    depth = maximum_depth(positive)
    positions = [(i, j) for i, c in enumerate(positive) if c == "("
                 for j in range(i + 1, len(positive)) if positive[j] == ")"]
    rng.shuffle(positions)
    for i, j in positions:
        chars = list(positive)
        chars[i], chars[j] = chars[j], chars[i]
        negative = "".join(chars)
        if (negative not in used and structural_group(negative) == ("equal", bucket)
                and maximum_depth(negative) == depth):
            yield negative, i, j


def reinforce_swap_pairs(
    splits: list[list[tuple[int, str]]], excluded: set[str],
    lengths: tuple[int, ...] = tuple(range(18, 33, 2)),
    counts: tuple[int, int] = (80, 16), seed: int = 20261018,
) -> tuple[list[list[tuple[int, str]]], list[dict]]:
    """Add matched pairs per length and first-violation bucket; retain provenance.

    Each source and its corrupted partner belong to the same split. Each cell
    first builds a shared pool of pairs and only then allocates to train/val.
    Existing rows/order, test and strict exclusions are preserved.
    """
    if (len(splits) != 3 or len(counts) != 2 or any(n < 0 for n in counts)
            or sum(counts) == 0 or not lengths or len(set(lengths)) != len(lengths)
            or any(n < 2 or n % 2 for n in lengths)):
        raise ValueError("split, quote o lunghezze swap non validi")
    used = set(excluded)
    for split in splits:
        sequences = {s for _, s in split}
        if len(sequences) != len(split) or sequences & used:
            raise ValueError("duplicati o sovrapposizioni negli split di partenza")
        used.update(sequences)
    additions: list[list[tuple[int, str]]] = [[], [], []]
    manifest = []
    rng = random.Random(seed)
    for length in lengths:
        positives = available_pool(length, "valid", "valid", used)
        if positives.remaining < 3 * sum(counts):
            raise ValueError(f"positivi unici insufficienti per le coppie swap a lunghezza {length}")
        for bucket in PREFIX_BUCKETS:
            pairs = []
            attempts = 0
            while len(pairs) < sum(counts):
                if not positives.remaining or attempts >= 10000:
                    raise ValueError(f"coppie swap insufficienti a lunghezza {length}/{bucket}")
                attempts += 1
                positive = positives.draw(rng)
                partner = next(swap_partners(positive, bucket, used, rng), None)
                if partner is None:
                    continue
                negative, i, j = partner
                used.update((positive, negative))
                pairs.append((positive, negative, i, j))
            rng.shuffle(pairs)
            for index, (positive, negative, i, j) in enumerate(pairs):
                split_index = 0 if index < counts[0] else 1
                additions[split_index].extend(((1, positive), (0, negative)))
                manifest.append({
                    "split": ("training", "validation")[split_index],
                    "positive": positive, "negative": negative,
                    "length": length, "max_prefix_balance": maximum_depth(positive),
                    "first_violation": bucket, "swap_positions_1based": [i + 1, j + 1],
                })
    result = [list(split) for split in splits]
    for i in range(2):
        merge_rng = random.Random(seed + i + 1)
        merge_rng.shuffle(additions[i])
        size = len(splits[i]) + len(additions[i])
        slots = set(merge_rng.sample(range(size), len(additions[i])))
        old_iter, new_iter = iter(splits[i]), iter(additions[i])
        result[i] = [next(new_iter) if j in slots else next(old_iter) for j in range(size)]
    return result, manifest


def reinforce_coverage(
    splits: list[list[tuple[int, str]]],
    benchmark: set[str],
    protected: set[str],
    max_pairs: int = 16,
    short_max_pairs: int = 8,
    hard_counts: tuple[int, int] = (300, 60),
    seed: int = 20261006,
) -> list[list[tuple[int, str]]]:
    """Preserve all rows; add short examples and shallow prefix violations.

    Benchmark overlap is intentionally allowed ONLY for short coverage.
    Protected exclusions and the three split boundaries are always respected.
    The test split is never changed. Tiny lengths <= 4 are regression-only:
    put their complete truth tables in training, not in validation.
    """
    if len(splits) != 3 or not 2 <= short_max_pairs <= max_pairs:
        raise ValueError("servono tre split e 2 <= short_max_pairs <= max_pairs")
    if len(hard_counts) != 2 or any(n < 0 or n % 20 for n in hard_counts):
        raise ValueError("le quote hard per lunghezza devono essere multipli di 20")
    if any(hard_counts) and short_max_pairs == max_pairs:
        raise ValueError("nessuna lunghezza disponibile per il rinforzo hard")
    result = [list(split) for split in splits]
    used = set(protected)
    for split in splits:
        sequences = {s for _, s in split}
        if len(sequences) != len(split) or used & sequences:
            raise ValueError("split sovrapposti o in conflitto con esclusioni protette")
        used.update(sequences)
    rng = random.Random(seed)
    for length in range(2, 2 * short_max_pairs + 1, 2):
        if length <= 4:
            for characters in product("()", repeat=length):
                sequence = "".join(characters)
                if sequence not in used:
                    result[0].append((int(is_balanced(sequence)), sequence))
                    used.add(sequence)
            # A protected/held-out tiny example must not be silently leaked.
            if not any(label == 1 and len(s) == length for label, s in result[0]):
                raise ValueError(f"nessun positivo di training disponibile a lunghezza {length}")
            continue
        positives = available_pool(length, "valid", "valid", used)
        validation_count = min(64, max(1, positives.remaining // 5)) if positives.remaining >= 2 else 0
        train_count = min(512, positives.remaining - validation_count)
        if not train_count or not validation_count:
            raise ValueError(f"copertura training/validation impossibile a lunghezza {length}")
        negative_pools = {
            (group, bucket): available_pool(length, group, bucket, used)
            for group, buckets in (("equal", PREFIX_BUCKETS), ("unequal", UNEQUAL_BUCKETS))
            for bucket in buckets
        }
        for i, count in enumerate((train_count, validation_count)):
            taken = Counter()
            for index in range(count):
                positive = positives.draw(rng)
                preferred = "equal" if index % 2 == 0 else "unequal"
                candidates = [key for key, pool in negative_pools.items()
                              if key[0] == preferred and pool.remaining]
                if not candidates:
                    raise ValueError(f"negativi {preferred} esauriti a lunghezza {length}")
                key = min(candidates, key=lambda key: (taken[key], key[1]))
                negative = negative_pools[key].draw(rng)
                taken[key] += 1
                result[i].extend(((1, positive), (0, negative)))
                used.update((positive, negative))

    # From here on the historic benchmark is excluded again. Never derive
    # training labels or sample choices from model mistakes on a test set.
    used.update(benchmark)
    buckets = ("early", "middle", "middle", "late")
    for length in range(2 * short_max_pairs + 2, 2 * max_pairs + 1, 2):
        positives = available_pool(length, "valid", "valid", used)
        shallow = available_pool(length, "valid", "valid", used, max_depth=2)
        negatives = {bucket: available_pool(length, "equal", bucket, used, min_balance=-2)
                     for bucket in PREFIX_BUCKETS}
        if shallow.remaining < sum(hard_counts) // 5:
            raise ValueError(f"positivi piatti insufficienti nel rinforzo hard a lunghezza {length}")
        flat_draws = [shallow.draw(rng) for _ in range(sum(hard_counts) // 5)]
        positives.removed = sorted(positives.removed + [positives.rank(s) for s in flat_draws])
        for i, count in enumerate(hard_counts):
            for index in range(count):
                if index % 5 != 0 and positives.remaining == 0:
                    raise ValueError(f"positivi esauriti a lunghezza {length}")
                positive = flat_draws.pop() if index % 5 == 0 else positives.draw(rng)
                negative_pool = negatives[buckets[index % 4]]
                if negative_pool.remaining == 0:
                    raise ValueError(f"negativi hard esauriti a lunghezza {length}")
                negative = negative_pool.draw(rng)
                result[i].extend(((1, positive), (0, negative)))
                used.update((positive, negative))
    for i in (0, 1):
        random.Random(seed + i + 1).shuffle(result[i])
    return result


def read_dataset(path: Path) -> list[tuple[int, str]]:
    lines = path.read_text(encoding="ascii").splitlines()
    if not lines or int(lines[0]) != len(lines) - 1:
        raise ValueError(f"conteggio esempi non valido: {path}")
    examples: list[tuple[int, str]] = []
    seen: set[str] = set()
    for line in lines[1:]:
        label_text, sequence = line.split()
        label = int(label_text)
        if not sequence or set(sequence) - {"(", ")"}:
            raise ValueError(f"caratteri non validi: {path}")
        if label not in (0, 1) or label != int(is_balanced(sequence)):
            raise ValueError(f"etichetta non valida: {path}")
        if sequence in seen:
            raise ValueError(f"sequenza duplicata: {path}")
        seen.add(sequence)
        examples.append((label, sequence))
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
    parser.add_argument("--flat-train-positives", type=int, default=1600,
                        help="positivi flat da aggiungere al training, con altrettanti negativi")
    parser.add_argument("--flat-validation-positives", type=int, default=320,
                        help="positivi flat da aggiungere alla validation, con altrettanti negativi")
    parser.add_argument("--flat-min-pairs", type=int, default=13)
    parser.add_argument("--flat-seed", type=int, default=20261005)
    parser.add_argument("--coverage", action="store_true",
                        help="aggiunge copertura breve e negativi a conteggi uguali con violazioni poco profonde")
    parser.add_argument("--short-max-pairs", type=int, default=8)
    parser.add_argument("--hard-train-per-length", type=int, default=300)
    parser.add_argument("--hard-validation-per-length", type=int, default=60)
    parser.add_argument("--coverage-seed", type=int, default=20261006)
    parser.add_argument("--deep", action="store_true",
                        help="aggiunge solo positivi stratificati per profondità, senza overlap")
    parser.add_argument("--deep-balanced", action="store_true",
                        help="aggiunge positivi deep e negativi abbinati per lunghezza/profondità")
    parser.add_argument("--deep-min-depth", type=int, default=8)
    parser.add_argument("--deep-train-per-depth", type=int, default=400)
    parser.add_argument("--deep-validation-per-depth", type=int, default=80)
    parser.add_argument("--deep-seed", type=int, default=20261017)
    parser.add_argument("--swap-pairs", action="store_true",
                        help="riproduce deep-balanced e aggiunge coppie positivo/negativo da swap")
    parser.add_argument("--swap-min-pairs", type=int, default=9)
    parser.add_argument("--swap-train-per-cell", type=int, default=80)
    parser.add_argument("--swap-validation-per-cell", type=int, default=16)
    parser.add_argument("--swap-seed", type=int, default=20261018)
    parser.add_argument(
        "--exclude", type=Path, action="append",
        help="dataset da escludere (ripetibile); default: benchmark storico del repository",
    )
    return parser.parse_args()


def main() -> None:
    arguments = parse_arguments()
    if arguments.max_pairs <= 0:
        raise SystemExit("--max-pairs deve essere positivo")
    if sum((arguments.deep, arguments.deep_balanced, arguments.coverage, arguments.swap_pairs)) > 1:
        raise SystemExit("--deep, --deep-balanced, --swap-pairs e --coverage sono esperimenti alternativi")

    output_dir: Path = arguments.output_dir
    used: set[str] = set()
    protected: set[str] = set()
    for path in arguments.exclude if arguments.exclude is not None else [HISTORICAL_BENCHMARK]:
        sequences = {sequence for _, sequence in read_dataset(path)}
        used.update(sequences)
        if path.resolve() != HISTORICAL_BENCHMARK.resolve():
            protected.update(sequences)
    print(f"Sequenze escluse: {len(used)}")
    excluded = set(used)

    splits = (
        (f"{arguments.prefix}training_set.txt", arguments.train_size, 0),
        (f"{arguments.prefix}validation_set.txt", arguments.validation_size, 1),
        (f"{arguments.prefix}test_set.txt", arguments.test_size, 2),
    )
    # Generate everything before replacing any file, so impossible quotas do
    # not leave a mixture of old and new splits.
    generated = []
    for filename, size, split_offset in splits:
        rng = random.Random(arguments.seed + split_offset)
        examples = generate_split(rng, size, arguments.max_pairs, used)
        generated.append((filename, examples))
    flat_counts = [arguments.flat_train_positives, arguments.flat_validation_positives, 0]
    if any(flat_counts):
        augmented = augment_flat_splits(
            [examples for _, examples in generated], flat_counts, excluded,
            tuple(range(2 * arguments.flat_min_pairs, 2 * arguments.max_pairs + 1, 2)),
            arguments.flat_seed,
        )
        generated = [(name, examples) for (name, _), examples in zip(generated, augmented)]
    if arguments.deep or arguments.deep_balanced or arguments.swap_pairs:
        deep = reinforce_deep(
            [examples for _, examples in generated], excluded,
            arguments.max_pairs, arguments.deep_min_depth,
            (arguments.deep_train_per_depth, arguments.deep_validation_per_depth),
            arguments.deep_seed,
        )
        for i, name in enumerate(("training", "validation")):
            before = set(generated[i][1])
            added = [s for label, s in deep[i] if (label, s) not in before]
            print(f"Deep {name}: aggiunti {len(added)} positivi; profondità: "
                  f"{dict(sorted(Counter(maximum_depth(s) for s in added).items()))}")
        if arguments.deep_balanced or arguments.swap_pairs:
            deep = balance_deep_additions([examples for _, examples in generated], deep,
                                         excluded, arguments.deep_seed + 10000)
            for i, name in enumerate(("training", "validation")):
                before = set(generated[i][1])
                added = [s for label, s in deep[i] if label == 0 and (label, s) not in before]
                print(f"Deep {name}: aggiunti {len(added)} negativi abbinati; gruppi: "
                      f"{dict(sorted(Counter(structural_group(s) for s in added).items()))}")
        generated = [(name, examples) for (name, _), examples in zip(generated, deep)]
    swap_manifest = None
    if arguments.swap_pairs:
        swapped, swap_manifest = reinforce_swap_pairs(
            [examples for _, examples in generated], excluded,
            tuple(range(2 * arguments.swap_min_pairs, 2 * arguments.max_pairs + 1, 2)),
            (arguments.swap_train_per_cell, arguments.swap_validation_per_cell), arguments.swap_seed,
        )
        generated = [(name, examples) for (name, _), examples in zip(generated, swapped)]
        print(f"Coppie swap: {len(swap_manifest)}; stessa lunghezza/profondità, Hamming distance 2")
    if arguments.coverage:
        benchmark = {s for _, s in read_dataset(HISTORICAL_BENCHMARK)}
        covered = reinforce_coverage(
            [examples for _, examples in generated], benchmark, protected,
            arguments.max_pairs, arguments.short_max_pairs,
            (arguments.hard_train_per_length, arguments.hard_validation_per_length),
            arguments.coverage_seed,
        )
        generated = [(name, examples) for (name, _), examples in zip(generated, covered)]
        for i, name in enumerate(("training", "validation")):
            overlap = sum(s in benchmark for _, s in covered[i])
            print(f"ATTENZIONE: {name}: {overlap} casi brevi condivisi col benchmark storico; "
                  "contarli solo come regressione, non come test indipendente.")
    output_dir.mkdir(parents=True, exist_ok=True)
    if swap_manifest is not None:
        with (output_dir / f"{arguments.prefix}swap_pairs.jsonl").open("w", encoding="ascii") as output:
            for pair in swap_manifest:
                output.write(json.dumps(pair, sort_keys=True) + "\n")
    for filename, examples in generated:
        write_dataset(output_dir / filename, examples)
        positive_count = sum(label == 1 for label, _ in examples)
        negative_count = len(examples) - positive_count
        maximum_length = max(len(sequence) for _, sequence in examples)
        print(
            f"{filename}: {len(examples)} esempi "
            f"({positive_count} positivi, {negative_count} negativi), "
            f"lunghezza massima {maximum_length}"
        )
        counts = Counter(structural_group(sequence) for _, sequence in examples)
        for (group, bucket), count in sorted(counts.items()):
            print(f"  {group}/{bucket}: {count}")
        positives = [s for label, s in examples if label]
        shallow = [s for s in positives if maximum_depth(s) <= 2]
        print(f"  positivi flat: {len(shallow)}/{len(positives)}")
        print(f"  flat per lunghezza: {dict(sorted(Counter(map(len, shallow)).items()))}")


if __name__ == "__main__":
    main()
