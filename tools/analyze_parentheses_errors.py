#!/usr/bin/env python3
"""Analyze classifier errors by structural properties of each sequence."""

from __future__ import annotations

import argparse
import re
import subprocess
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path


PREDICTION = re.compile(
    r"^Parola: (?P<sequence>\S+), target: (?P<target>[01]), "
    r"predizione: (?P<prediction>[01])$"
)


@dataclass
class Record:
    sequence: str
    target: int
    prediction: int
    length: int
    maximum_depth: int
    final_balance: int
    first_violation: int | None
    violation_bucket: str

    @property
    def correct(self) -> bool:
        return self.target == self.prediction


def read_dataset_size(path: Path) -> int:
    with path.open("r", encoding="ascii") as source:
        return int(source.readline().strip())


def structural_properties(sequence: str) -> tuple[int, int, int | None, str]:
    balance = 0
    maximum_depth = 0
    first_violation: int | None = None
    for index, character in enumerate(sequence, start=1):
        balance += 1 if character == "(" else -1
        maximum_depth = max(maximum_depth, balance)
        if balance < 0 and first_violation is None:
            first_violation = index

    if first_violation is not None:
        relative_position = first_violation / len(sequence)
        if relative_position <= 0.25:
            bucket = "early"
        elif relative_position <= 0.75:
            bucket = "middle"
        else:
            bucket = "late"
    elif balance > 0:
        bucket = "end"
    else:
        bucket = "valid"
    return maximum_depth, balance, first_violation, bucket


def run_predictions(binary: Path, dataset: Path, limit: int | None) -> list[Record]:
    command = [str(binary), "predict", str(dataset)]
    if limit is not None:
        command.extend(("--limit", str(limit)))
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise RuntimeError(result.stdout + result.stderr)

    records: list[Record] = []
    for line in result.stdout.splitlines():
        match = PREDICTION.match(line)
        if not match:
            continue
        sequence = match.group("sequence")
        maximum_depth, final_balance, first_violation, bucket = structural_properties(
            sequence
        )
        records.append(
            Record(
                sequence=sequence,
                target=int(match.group("target")),
                prediction=int(match.group("prediction")),
                length=len(sequence),
                maximum_depth=maximum_depth,
                final_balance=final_balance,
                first_violation=first_violation,
                violation_bucket=bucket,
            )
        )

    expected = read_dataset_size(dataset)
    if limit is not None:
        expected = min(expected, limit)
    if len(records) != expected:
        raise RuntimeError(
            f"predizioni non riconosciute: attese {expected}, trovate {len(records)}"
        )
    return records


def accuracy(records: list[Record]) -> str:
    correct = sum(record.correct for record in records)
    return f"{correct}/{len(records)} = {100 * correct / len(records):.2f}%"


def print_group(title: str, groups: dict[str, list[Record]]) -> None:
    print(f"\n{title}")
    print("gruppo\tesempi\terror\taccuratezza")
    for name, records in groups.items():
        errors = sum(not record.correct for record in records)
        print(f"{name}\t{len(records)}\t{errors}\t{accuracy(records)}")


def write_errors(path: Path, records: list[Record]) -> None:
    with path.open("w", encoding="ascii") as output:
        output.write(
            "target\tprediction\tlength\tmax_depth\tfinal_balance\t"
            "first_violation\tviolation_bucket\tsequence\n"
        )
        for record in records:
            first_violation = (
                str(record.first_violation)
                if record.first_violation is not None
                else "-"
            )
            output.write(
                f"{record.target}\t{record.prediction}\t{record.length}\t"
                f"{record.maximum_depth}\t{record.final_balance}\t"
                f"{first_violation}\t{record.violation_bucket}\t"
                f"{record.sequence}\n"
            )


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--errors-output", type=Path)
    return parser.parse_args()


def main() -> None:
    arguments = parse_arguments()
    if arguments.limit is not None and arguments.limit <= 0:
        raise SystemExit("--limit deve essere positivo")

    records = run_predictions(arguments.binary, arguments.dataset, arguments.limit)
    print(f"Dataset: {arguments.dataset}")
    print(f"Esempi analizzati: {len(records)}")
    print(f"Accuratezza: {accuracy(records)}")

    confusion = Counter((record.target, record.prediction) for record in records)
    print("\nConfusion matrix")
    print(f"  veri positivi:  {confusion[(1, 1)]}")
    print(f"  veri negativi:  {confusion[(0, 0)]}")
    print(f"  falsi positivi: {confusion[(0, 1)]}")
    print(f"  falsi negativi: {confusion[(1, 0)]}")

    by_length: dict[str, list[Record]] = defaultdict(list)
    for record in records:
        by_length[str(record.length)].append(record)
    print_group(
        "Per lunghezza",
        dict(sorted(by_length.items(), key=lambda item: int(item[0]))),
    )

    invalid = [record for record in records if record.target == 0]
    by_violation: dict[str, list[Record]] = defaultdict(list)
    for record in invalid:
        by_violation[record.violation_bucket].append(record)
    print_group(
        "Sequenze negative per prima violazione",
        {
            bucket: by_violation[bucket]
            for bucket in ("early", "middle", "late", "end")
            if bucket in by_violation
        },
    )

    by_depth: dict[str, list[Record]] = defaultdict(list)
    for record in records:
        if record.maximum_depth <= 2:
            bucket = "0-2"
        elif record.maximum_depth <= 5:
            bucket = "3-5"
        elif record.maximum_depth <= 7:
            bucket = "6-7"
        else:
            bucket = "8+"
        by_depth[bucket].append(record)
    print_group(
        "Per profondità massima",
        {
            bucket: by_depth[bucket]
            for bucket in ("0-2", "3-5", "6-7", "8+")
            if bucket in by_depth
        },
    )

    errors = [record for record in records if not record.correct]
    print(f"\nErrori totali: {len(errors)}")
    if arguments.errors_output is not None:
        write_errors(arguments.errors_output, errors)
        print(f"Dettaglio errori salvato in: {arguments.errors_output}")


if __name__ == "__main__":
    main()
