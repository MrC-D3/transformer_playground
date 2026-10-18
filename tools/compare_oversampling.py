#!/usr/bin/env python3
"""Compare x1/x2 middle-swap sampling from identical weights, without overwrites."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

from analyze_parentheses_errors import run_predictions, benchmark_categories
from generate_parentheses_dataset import read_dataset, write_dataset, structural_group, maximum_depth


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def middle_examples(manifest, training):
    rows = set(training)
    result, seen = [], set()
    for pair in manifest:
        if pair['split'] != 'training' or pair['first_violation'] != 'middle':
            continue
        positive, negative = pair['positive'], pair['negative']
        differences = [i + 1 for i, (a, b) in enumerate(zip(positive, negative)) if a != b]
        if (len(positive) != len(negative) or len(differences) != 2
                or differences != pair['swap_positions_1based']
                or structural_group(positive) != ('valid', 'valid')
                or structural_group(negative) != ('equal', 'middle')
                or maximum_depth(positive) != maximum_depth(negative)
                or (1, positive) not in rows or (0, negative) not in rows
                or {positive, negative} & seen):
            raise ValueError('invalid or duplicated training pair in manifest')
        seen.update((positive, negative))
        result.extend(((1, positive), (0, negative)))
    if not result:
        raise ValueError('no middle training pairs')
    return result


def summarize(rows):
    return {'correct': sum(r.correct for r in rows), 'total': len(rows),
            'false_positive': sum(r.target == 0 and r.prediction == 1 for r in rows),
            'false_negative': sum(r.target == 1 and r.prediction == 0 for r in rows)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binary', type=Path, default=Path('build/m1-float/transformer_encoder'))
    parser.add_argument('--source-model-dir', type=Path, default=Path('models/experiment_two_heads_swap'))
    parser.add_argument('--training', type=Path, default=Path('datasets/parentheses_training_set.txt'))
    parser.add_argument('--validation', type=Path, default=Path('datasets/parentheses_validation_set.txt'))
    parser.add_argument('--test', type=Path, default=Path('datasets/parentheses_test_set.txt'))
    parser.add_argument('--benchmark', type=Path, default=Path('datasets/parentheses_benchmark_all_test_set.txt'))
    parser.add_argument('--manifest', type=Path, default=Path('datasets/parentheses_swap_pairs.jsonl'))
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--patience', type=int, default=10)
    parser.add_argument('--shuffle-seed', type=int, default=20261018)
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    if min(args.epochs, args.patience, args.shuffle_seed) <= 0:
        parser.error('epochs, patience and shuffle-seed must be positive')
    binary = args.binary.resolve()
    source = (args.source_model_dir / 'transformer_model.txt').resolve()
    source_hash = digest(source)
    initial_epoch = int(source.read_text().splitlines()[2].split()[0])
    manifest = [json.loads(line) for line in args.manifest.read_text().splitlines()]
    training = read_dataset(args.training)
    selected = middle_examples(manifest, training)
    datasets = {name: getattr(args, name).resolve() for name in ('training', 'validation', 'test', 'benchmark')}
    seen = set()
    for name, path in datasets.items():
        rows = read_dataset(path)
        sequences = {s for _, s in rows}
        if len(sequences) != len(rows) or sequences & seen:
            raise ValueError(f'duplicates or overlap in {name}')
        seen.update(sequences)
    if args.output_dir is None:
        parent = Path('build/experiments')
        parent.mkdir(parents=True, exist_ok=True)
        output = Path(tempfile.mkdtemp(prefix='oversampling.', dir=parent)).resolve()
    else:
        output = args.output_dir.resolve()
        output.mkdir(parents=True, exist_ok=False)
    selector = output / 'middle_training_examples.txt'
    write_dataset(selector, selected)
    shutil.copy2(source, output / 'source_model.txt')
    config = {'source': str(source), 'source_sha256': source_hash, 'source_epoch': initial_epoch,
              'binary_sha256': digest(binary), 'dataset_hashes': {name: digest(path) for name, path in datasets.items()},
              'manifest_sha256': digest(args.manifest), 'selector_sha256': digest(selector),
              'selected_pairs': len(selected)//2, 'training_size': len(training),
              'updates_per_epoch': {'1': len(training), '2': len(training)+len(selected)},
              'shuffle_seed': args.shuffle_seed, 'epochs_cap': args.epochs, 'patience': args.patience,
              'learning_rate': 0.003, 'momentum': 0.9,
              'note': 'Same initial best weights, reset Momentum/history, unweighted validation. '
                      'Different updates per epoch; same shuffle algorithm, not identical permutations.'}
    (output / 'config.json').write_text(json.dumps(config, indent=2)+'\n')
    print(f'OUTPUT {output}; selected {len(selected)} examples ({len(selected)//2} pairs)', flush=True)
    if args.prepare_only:
        return

    def evaluate(directory):
        records = {name: run_predictions(binary, path, None, directory) for name, path in datasets.items()}
        results = {name: summarize(rows) for name, rows in records.items()}
        categories = benchmark_categories(records['benchmark'])
        results['categories'] = {name: summarize(rows) for name, rows in categories.items()}
        for name in ('training', 'validation'):
            pairs = [p for p in manifest if p['split'] == name and p['first_violation'] == 'middle']
            positives, negatives = {p['positive'] for p in pairs}, {p['negative'] for p in pairs}
            for label, sequences in (('positive', positives), ('negative', negatives)):
                results[f'{name}_middle_swap_{label}'] = summarize([r for r in records[name] if r.sequence in sequences])
        equal = [r for r in records['benchmark'] if r.target == 0 and r.final_balance == 0]
        results['benchmark_equal'] = summarize(equal)
        for bucket in ('early', 'middle', 'late'):
            results[f'benchmark_equal_{bucket}'] = summarize([r for r in equal if r.violation_bucket == bucket])
        return results

    baseline = evaluate(source.parent)
    (output / 'baseline.json').write_text(json.dumps(baseline, indent=2)+'\n')

    def run(factor):
        directory = output / f'factor_{factor}'
        directory.mkdir()
        for filename in ('transformer_model.txt', 'transformer_model_latest.txt'):
            shutil.copy2(output / 'source_model.txt', directory / filename)
        command = [str(binary), 'train', str(args.training.resolve()), '--validation', str(args.validation.resolve()),
                   '--model-dir', str(directory), '--curriculum-resume', '--epochs', str(args.epochs),
                   '--patience', str(args.patience), '--learning-rate', '0.003', '--momentum', '0.9',
                   '--oversample', str(selector), '--oversample-factor', str(factor),
                   '--shuffle-seed', str(args.shuffle_seed)]
        (directory / 'command.json').write_text(json.dumps(command, indent=2)+'\n')
        with (directory / 'training.log').open('w') as log:
            with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) as process:
                for line in process.stdout:
                    log.write(line)
                    log.flush()
                    if line.startswith(('Fine Epoca', 'Arresto anticipato', 'Ripristinati')):
                        print(f'x{factor} {line.strip()}', flush=True)
                if process.wait():
                    raise RuntimeError(f'training x{factor} failed; see {directory}')
        latest = (directory / 'transformer_model_latest.txt').read_text().splitlines()[2].split()
        best = (directory / 'transformer_model.txt').read_text().splitlines()[2].split()
        completed = int(latest[0])-initial_epoch
        result = {'factor': factor, 'completed_additional_epochs': completed,
                  'best_epoch': int(best[0]), 'best_validation_loss': float(best[3]),
                  'updates_total': completed*config['updates_per_epoch'][str(factor)],
                  'updates_to_best': (int(best[0])-initial_epoch)*config['updates_per_epoch'][str(factor)],
                  'metrics': evaluate(directory)}
        (directory / 'result.json').write_text(json.dumps(result, indent=2)+'\n')
        return result

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(run, (1, 2)))
    if digest(source) != source_hash or any(digest(datasets[name]) != value for name, value in config['dataset_hashes'].items()):
        raise RuntimeError('original source or datasets changed during experiment')
    (output / 'report.json').write_text(json.dumps({'config': config, 'baseline': baseline, 'runs': results}, indent=2)+'\n')
    print(f'FINISHED {output / "report.json"}; original model and datasets unchanged', flush=True)


if __name__ == '__main__':
    main()
