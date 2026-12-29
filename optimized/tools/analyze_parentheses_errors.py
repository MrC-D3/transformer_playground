#!/usr/bin/env python3
"""Analyze classifier errors by structural properties of each sequence."""

from __future__ import annotations

import argparse
import random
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


def run_predictions(binary: Path, dataset: Path, limit: int | None,
                    model_dir: Path | None = None) -> list[Record]:
    command = [str(binary), "predict", str(dataset)]
    if limit is not None:
        command.extend(("--limit", str(limit)))
    if model_dir is not None:
        command.extend(("--model-dir", str(model_dir)))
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
    if not records:
        return "N/D (0 esempi)"
    correct = sum(record.correct for record in records)
    return f"{correct}/{len(records)} = {100 * correct / len(records):.2f}%"


def separate_seen(records: list[Record], seen: set[str]) -> tuple[list[Record], list[Record]]:
    return ([r for r in records if r.sequence in seen],
            [r for r in records if r.sequence not in seen])


def benchmark_categories(records: list[Record]) -> dict[str, list[Record]]:
    from generate_parentheses_benchmark import category_generators, generate_split
    by_sequence = {r.sequence: r for r in records}
    if len(records) != 28000 or len(by_sequence) != 28000:
        raise ValueError("--benchmark-categories richiede il benchmark storico completo di 28.000 esempi")
    used: set[str] = set()
    groups = {}
    for offset, (name, positive, negative) in enumerate(category_generators()):
        examples = generate_split(random.Random(20261006 + offset), 4000, 16,
                                  positive, negative, used)
        if any(s not in by_sequence or by_sequence[s].target != label for label, s in examples):
            raise ValueError("il dataset non coincide con il benchmark storico; categorie non attribuite")
        groups[name] = [by_sequence[s] for _, s in examples]
    if used != set(by_sequence):
        raise ValueError("benchmark storico non riconosciuto")
    return groups


def print_targets(title: str, groups: dict[str, list[Record]], threshold: float) -> None:
    print(f"\n{title} — obiettivo {threshold:g}%")
    for name, items in groups.items():
        if not items:
            status = "NON MISURABILE"
        else:
            status = "OK" if 100 * sum(r.correct for r in items) / len(items) >= threshold else "SOTTO SOGLIA"
        print(f"{name}\t{accuracy(items)}\t{status}")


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
    parser.add_argument("--model-dir", type=Path,
                        help="directory dei checkpoint da valutare, passata al programma C++")
    parser.add_argument("--errors-output", type=Path)
    parser.add_argument("--seen", type=Path, action="append", default=[],
                        help="training/validation da escludere dalle misure indipendenti (ripetibile)")
    parser.add_argument("--benchmark-categories", action="store_true",
                        help="ricostruisce in memoria le sette categorie del benchmark storico")
    parser.add_argument("--target-accuracy", type=float, default=97.0)
    return parser.parse_args()


def main() -> None:
    arguments = parse_arguments()
    if arguments.limit is not None and arguments.limit <= 0:
        raise SystemExit("--limit deve essere positivo")
    if not 0 <= arguments.target_accuracy <= 100:
        raise SystemExit("--target-accuracy deve essere tra 0 e 100")

    records = run_predictions(arguments.binary, arguments.dataset, arguments.limit, arguments.model_dir)
    print(f"Dataset: {arguments.dataset}")
    print(f"Esempi analizzati: {len(records)}")
    print(f"Accuratezza grezza / regressione: {accuracy(records)}")
    categories = benchmark_categories(records) if arguments.benchmark_categories else {}
    if categories:
        print_targets("Categorie: regressione, inclusi eventuali esempi visti", categories,
                      arguments.target_accuracy)
    if arguments.seen:
        from generate_parentheses_dataset import read_dataset
        seen = {s for path in arguments.seen for _, s in read_dataset(path)}
        overlapping, records = separate_seen(records, seen)
        print(f"\nEsempi presenti nei file --seen: {len(overlapping)}; {accuracy(overlapping)}")
        print(f"Esempi non presenti nei file --seen: {len(records)}; {accuracy(records)}")
        print("Indipendenza da training/validation verificata solo rispetto ai file indicati; "
              "un benchmark già usato nelle decisioni non è un test vergine.")
        if categories:
            print_targets("Categorie: esclusi training/validation indicati",
                          {name: separate_seen(items, seen)[1] for name, items in categories.items()},
                          arguments.target_accuracy)
    else:
        print("ATTENZIONE: indipendenza non verificata; passare --seen per training e validation.")

    hard = [r for r in records if r.target == 0 and r.final_balance == 0]
    print_targets("Diagnostica strutturale (stessa selezione del report seguente)", {
        "validi": [r for r in records if r.target == 1],
        "invalidi/conteggi_diversi": [r for r in records if r.target == 0 and r.final_balance != 0],
        "invalidi/conteggi_uguali": hard,
        **{f"invalidi/conteggi_uguali/{bucket}": [r for r in hard if r.violation_bucket == bucket]
           for bucket in ("early", "middle", "late")},
    }, arguments.target_accuracy)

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
