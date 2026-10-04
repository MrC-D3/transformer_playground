#!/usr/bin/env python3
"""Benchmark training + validation in temporary directories, preserving real models."""

import argparse
import platform
import resource
import statistics
import subprocess
import tempfile
import time
from pathlib import Path


def positive_int(text):
    value = int(text)
    if value <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return value


def measure(binary, training, validation, limit, epochs):
    with tempfile.TemporaryDirectory(prefix="transformer_benchmark_") as directory:
        # The reference version required models/ to exist beforehand.
        (Path(directory) / "models").mkdir()
        command = [str(binary), "train", str(training), "--validation", str(validation),
                   "--limit", str(limit), "--epochs", str(epochs), "--patience", str(epochs + 1)]
        before = resource.getrusage(resource.RUSAGE_CHILDREN)
        start = time.perf_counter()
        result = subprocess.run(command, cwd=directory, capture_output=True, text=True)
        elapsed = time.perf_counter() - start
        after = resource.getrusage(resource.RUSAGE_CHILDREN)
        if result.returncode:
            raise RuntimeError(result.stdout + result.stderr)
        cpu = after.ru_utime + after.ru_stime - before.ru_utime - before.ru_stime
        return elapsed, cpu


def main():
    project = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("--reference", type=Path, help="optional previous executable, built with comparable flags")
    parser.add_argument(
        "--training",
        type=Path,
        default=project / "datasets/parentheses_training_set.txt",
    )
    parser.add_argument(
        "--validation",
        type=Path,
        default=project / "datasets/parentheses_validation_set.txt",
    )
    parser.add_argument("--limit", type=positive_int, default=20000)
    parser.add_argument("--epochs", type=positive_int, default=2)
    parser.add_argument("--repeats", type=positive_int, default=3)
    args = parser.parse_args()
    binaries = [("optimized", args.binary.resolve())]
    if args.reference:
        binaries.insert(0, ("reference", args.reference.resolve()))
    training, validation = args.training.resolve(), args.validation.resolve()
    for path in [training, validation] + [binary for _, binary in binaries]:
        if not path.is_file():
            parser.error("file not found: " + str(path))
    print(platform.platform(), platform.machine(), flush=True)
    print("Limit per file: {}, epochs: {}, repetitions: {}".format(
        args.limit, args.epochs, args.repeats), flush=True)
    timings = {name: [] for name, _ in binaries}
    # Interleave runs to reduce bias from machine load or thermal drift.
    for repeat in range(args.repeats):
        for name, binary in binaries:
            elapsed, cpu = measure(binary, training, validation, args.limit, args.epochs)
            timings[name].append((elapsed, cpu))
            print("{} #{}: wall {:.3f}s, CPU {:.3f}s".format(name, repeat + 1, elapsed, cpu), flush=True)
    medians = {}
    for name, runs in timings.items():
        wall = statistics.median(run[0] for run in runs)
        cpu = statistics.median(run[1] for run in runs)
        medians[name] = (wall, cpu)
        print("{} median: wall {:.3f}s, CPU {:.3f}s".format(name, wall, cpu))
    if args.reference:
        print("Speedup: wall {:.2f}x, CPU {:.2f}x".format(
            medians["reference"][0] / medians["optimized"][0],
            medians["reference"][1] / medians["optimized"][1]))


if __name__ == "__main__":
    main()
