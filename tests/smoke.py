#!/usr/bin/env python3
"""Exercise the CLI and checkpoints without changing project datasets or models."""

import math
import subprocess
import sys
import tempfile
from pathlib import Path

BINARY = Path(sys.argv[1]).resolve()


def run(directory, *arguments, success=True):
    result = subprocess.run([str(BINARY), *arguments], cwd=directory, capture_output=True, text=True)
    if (result.returncode == 0) != success:
        raise AssertionError(result.stdout + result.stderr)
    return result.stdout + result.stderr


def fixture(directory):
    directory.mkdir()
    datasets = directory / "datasets"
    datasets.mkdir()
    for name, content in {
        "training_set.txt": "4\n1 casa\n0 cxsa\n1 gatto\n0 gxtto\n",
        "validation_set.txt": "4\n1 libro\n0 lxbro\n1 mare\n0 mxre\n",
        "test_set.txt": "2\n1 pane\n0 pxne\n",
        "parentheses_training_set.txt":
            "4\n1 casa\n0 cxsa\n1 gatto\n0 gxtto\n",
        "parentheses_validation_set.txt":
            "4\n1 libro\n0 lxbro\n1 mare\n0 mxre\n",
        "parentheses_test_set.txt": "2\n1 pane\n0 pxne\n",
    }.items():
        (datasets / name).write_text(content, encoding="ascii")


def metadata(path):
    lines = path.read_text().splitlines()
    assert lines[:2] == ["MINI_TRANSFORMER_CHAR_ENCODER_V13", "METADATA"]
    values = lines[2].split()
    assert all(math.isfinite(float(value)) for value in values)
    return int(values[0]), int(values[1]), float(values[2]), float(values[3]), int(values[4])


def main():
    with tempfile.TemporaryDirectory(prefix="transformer_tests_") as temporary:
        root = Path(temporary)
        continuous, resumed, curriculum, early, multiple = [
            root / name for name in ("continuous", "resumed", "curriculum", "early", "multiple")
        ]
        for directory in (continuous, resumed, curriculum, early, multiple):
            fixture(directory)
        validation = ("--validation", "datasets/validation_set.txt", "--patience", "10")

        # Empty clone: missing model errors, then automatic models/ creation.
        run(resumed, "predict", success=False)
        run(resumed, "train", "--resume", "--limit", "1", success=False)
        run(continuous, "train", "--epochs", "3", *validation)
        run(resumed, "train", "--epochs", "2", *validation)
        output = run(resumed, "train", "--epochs", "1", "--resume", *validation)
        assert "Inizio Epoca #3." in output
        for filename in ("transformer_model.txt", "transformer_model_latest.txt"):
            assert (continuous / "models" / filename).read_bytes() == (resumed / "models" / filename).read_bytes()
        assert metadata(resumed / "models/transformer_model_latest.txt")[0] == 3

        # Curriculum resume loads the previous best weights and starts a fresh
        # validation/patience phase instead of reusing its historical score.
        (curriculum / "datasets/training_set.txt").write_text("1\n1 casa\n")
        (curriculum / "datasets/validation_set.txt").write_text("1\n0 casa\n")
        run(curriculum, "train", "--epochs", "2", "--patience", "10", *validation)
        assert metadata(curriculum / "models/transformer_model.txt")[0] < metadata(
            curriculum / "models/transformer_model_latest.txt")[0]
        output = run(curriculum, "train", "--epochs", "1", "--curriculum-resume", *validation)
        assert "Curriculum resume:" in output
        assert "(epoca 1)" in output
        assert "ultima epoca completata (2)" in output
        assert "Ripristinati i pesi dell'epoca migliore: 3" in output
        assert "Ripristinati i pesi del modello migliore precedente" not in output
        assert metadata(curriculum / "models/transformer_model_latest.txt")[0] == 3
        assert metadata(curriculum / "models/transformer_model.txt")[0] == 3

        # Multi-file input + limit is applied per file, also to validation.
        output = run(multiple, "train", "datasets/training_set.txt", "datasets/training_set.txt",
                     "--validation", "datasets/validation_set.txt", "--limit", "2",
                     "--epochs", "5", "--learning-rate", "0.001", "--momentum", "0.8",
                     "--loss-threshold", "10")
        assert "Esempi di training caricati: 4" in output
        assert "Esempi di validation caricati: 2" in output
        assert "Arresto anticipato: training loss" in output
        assert metadata(multiple / "models/transformer_model_latest.txt")[0] == 1
        output = run(multiple, "predict", "--limit", "1", "--quiet")
        assert "Esempi di test caricati: 1" in output and "Parola:" not in output
        assert "Accuratezza:" in output

        for arguments in [("--limit", "0"), ("--limit", "-1"), ("--epochs", "-1"),
                          ("--limit", "abc"), ("--limit",), ("--loss-threshold", "nan"),
                          ("--learning-rate", "0"), ("--learning-rate", "-0.1"),
                          ("--learning-rate", "nan"), ("--learning-rate",),
                          ("--momentum", "-0.1"), ("--momentum", "1"),
                          ("--momentum", "nan"), ("--momentum",),
                          ("--resume", "--curriculum-resume")]:
            run(multiple, "train", *arguments, success=False)

        # Intentional conflicting labels force validation to worsen, exercising
        # early stopping and preservation of the earlier best model.
        (early / "datasets/training_set.txt").write_text("1\n1 casa\n")
        (early / "datasets/validation_set.txt").write_text("1\n0 casa\n")
        output = run(early, "train", "--epochs", "10", "--validation", "datasets/validation_set.txt", "--patience", "1")
        assert "la validation loss non migliora" in output
        best = metadata(early / "models/transformer_model.txt")
        latest = metadata(early / "models/transformer_model_latest.txt")
        assert best[0] < latest[0] and best[3] < latest[3]

        # V2 compatibility (same parameter layout, without metadata/state).
        best_path = multiple / "models/transformer_model.txt"
        lines = best_path.read_text().splitlines()
        legacy_lines = []
        skip = 0
        for line in lines[3:]:
            if line == "RELATIVE_POSITION_BIAS":
                skip = 2  # vector size and vector values
                continue
            if skip:
                skip -= 1
                continue
            legacy_lines.append(line)
        best_path.write_text("MINI_TRANSFORMER_CHAR_ENCODER_V2\n" +
                             "\n".join(legacy_lines) + "\n")
        run(multiple, "predict", "--limit", "1", "--quiet")

        # Without validation, latest and best must agree.
        run(multiple, "train", "--limit", "2", "--epochs", "1")
        assert (multiple / "models/transformer_model.txt").read_bytes() == (multiple / "models/transformer_model_latest.txt").read_bytes()
        assert not list(multiple.glob("models/*.tmp"))
    print("CLI, limit, validation, early stopping, resume, V2/V13 and checkpoint tests OK")


if __name__ == "__main__":
    main()
