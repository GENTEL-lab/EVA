#!/usr/bin/env python3
"""Reproduce EVA-1.4B protein benchmarks with paired RNA and explicit encoding settings."""
import argparse
import ast
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import sys

REPOSITORY = Path(__file__).resolve().parents[1]
ROOT = REPOSITORY / "examples/reproduction/benchmark/protein_14b"


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read_csv(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_fasta(path):
    rows = []
    for line in path.read_text().splitlines():
        if line.startswith('>'):
            rows.append([line[1:], ''])
        elif line.strip():
            if not rows:
                raise ValueError(f'Missing FASTA header: {path}')
            rows[-1][1] += line.strip()
    return rows


def ranks(values):
    order = sorted(range(len(values)), key=values.__getitem__)
    result = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i + 1
        while j < len(order) and values[order[j]] == values[order[i]]:
            j += 1
        for k in order[i:j]:
            result[k] = (i + j - 1) / 2.0
        i = j
    return result


def spearman(x, y):
    # Pearson correlation of average ranks, including tied scores.
    a, b = ranks(x), ranks(y)
    center = (len(a) - 1) / 2.0
    a = [v - center for v in a]
    b = [v - center for v in b]
    denominator = math.sqrt(sum(v*v for v in a) * sum(v*v for v in b))
    if not denominator:
        raise ValueError('Cannot score constant ranks')
    return sum(v*w for v, w in zip(a, b)) / denominator


def load_inputs(manifest):
    frozen = json.loads((ROOT / 'checksums.json').read_text())
    for filename, expected in frozen.items():
        if sha(ROOT / filename) != expected:
            raise ValueError(f'Checksum mismatch: {filename}')
    samples = read_csv(ROOT / 'data/samples.csv')
    names = {d['dataset'] for d in manifest['datasets']}
    if {r['dataset'] for r in samples} != names:
        raise ValueError('Unexpected or missing datasets in samples.csv')
    result = {}
    for d in manifest['datasets']:
        name = d['dataset']
        rows = [r for r in samples if r['dataset'] == name]
        public = REPOSITORY / 'examples/notebooks/prediction/data/protein'
        aa = read_fasta(public / 'fasta' / f'{name}.fasta')
        rna = read_fasta(public / 'rna' / f'{name}.fasta')
        if not (len(rows) == len(aa) == len(rna) == d['n']):
            raise ValueError(f'Row-count mismatch: {name}')
        ids = [r['id'] for r in rows]
        fasta_ids = [r['fasta_id'] for r in rows]
        if (len(set(ids)) != len(ids) or len(set(fasta_ids)) != len(fasta_ids)
                or fasta_ids != [x[0] for x in aa] or fasta_ids != [x[0] for x in rna]):
            raise ValueError(f'Sample identity/order mismatch: {name}')
        codons = manifest['codon_maps_observed_in_inputs'][d['encoding']]
        for i, (row, (_, protein), (_, nucleotide)) in enumerate(zip(rows, aa, rna)):
            if int(row['order_0based']) != i or not math.isfinite(float(row['DMS_score'])):
                raise ValueError(f'Invalid order/label: {name}:{i}')
            if ''.join(codons[a] for a in protein) != nucleotide:
                raise ValueError(f'Protein/RNA mismatch: {name}:{i}')
        for relative, expected in d['evaluation_files'].items():
            if sha(REPOSITORY / relative) != expected:
                raise ValueError(f'Evaluation input checksum mismatch: {relative}')
        public_labels = json.loads((public / 'label' / f'{name}_intensities.json').read_text())['intensities']
        if len(public_labels) != len(rows) or any(abs(float(v)-float(r['DMS_score'])) > 1e-12 for v,r in zip(public_labels,rows)):
            raise ValueError(f'Evaluation label mismatch: {name}')
        result[name] = (rows, [s for _, s in rna])
    return result


def evaluate(manifest, inputs, predictions, selected):
    lookup = {(r['dataset'], r['id']): float(r['model_score']) for r in predictions}
    expected = {(name, r['id']) for name in selected for r in inputs[name][0]}
    if len(lookup) != len(predictions) or set(lookup) != expected:
        raise ValueError('Predictions have missing, extra, or duplicate sample IDs')
    if not all(math.isfinite(x) for x in lookup.values()):
        raise ValueError('Nonfinite model scores')
    metrics = []
    for d in manifest['datasets']:
        name = d['dataset']
        if name not in selected:
            continue
        rows, _ = inputs[name]
        rho = spearman([lookup[name, r['id']] for r in rows],
                       [float(r['DMS_score']) for r in rows])
        metrics.append(dict(dataset=name, n=len(rows), spearman=rho,
                            spearman_abs=abs(rho), published_spearman=d['published_spearman'],
                            difference=rho-d['published_spearman']))
    summary = dict(datasets=len(metrics), n=sum(r['n'] for r in metrics),
                   mean_signed=sum(r['spearman'] for r in metrics)/len(metrics),
                   mean_absolute=sum(r['spearman_abs'] for r in metrics)/len(metrics),
                   maximum_absolute_difference=max(abs(r['difference']) for r in metrics))
    return metrics, summary


def scoring_source(manifest):
    """Extract the verified scoring function without importing the model runtime."""
    worker = REPOSITORY / manifest['scoring_worker']['path']
    if sha(worker) != manifest['scoring_worker']['sha256']:
        raise ValueError('Historical scoring-worker checksum mismatch')
    tree = ast.parse(worker.read_text())
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
              and n.name == manifest['scoring_worker']['function'])
    source = ast.unparse(fn)
    # Same values and Python summation order, without a GPU synchronization per token.
    start = source.index('        token_log_probs = []')
    end = source.index("        if reduce_method == 'mean':", start)
    source = source[:start] + (
        '        token_log_probs = log_probs[i, :seq_len-1].gather(1, '
        'batch_input_ids[i, 1:seq_len].unsqueeze(1)).squeeze(1).tolist()\n'
    ) + source[end:]
    if hashlib.sha256(source.encode()).hexdigest() != manifest['scoring_worker']['adapted_function_sha256']:
        raise ValueError('Adapted scoring function does not match the verified reproduction')
    return source


def load_scorer(manifest):
    import torch
    import torch.nn.functional as F
    from typing import List
    namespace = dict(torch=torch, F=F, List=List, sys=sys)
    exec(compile(scoring_source(manifest), manifest['scoring_worker']['path'], 'exec'), namespace)
    return namespace[manifest['scoring_worker']['function']]


def encoding_configuration(manifest, selected):
    return [dict(dataset=d['dataset'], encoding=d['encoding'],
                 codon_map=manifest['codon_maps_observed_in_inputs'][d['encoding']],
                 lineage_and_type_prefix=manifest['prefixes'][d['encoding']])
            for d in manifest['datasets'] if d['dataset'] in selected]


def main():
    parser = argparse.ArgumentParser(description=__doc__, epilog=(
        'Uses supplied RNA FASTAs, validated against fixed most_frequent codon maps: '
        'Human for ProteinGym and E. coli for DomainOne, with matching lineage and mRNA tags. '
        'The upstream evaluator default first is not used. '
        'Run config to inspect settings, verify to check stored results, or score for new GPU inference.'))
    parser.add_argument('command', choices=['config', 'verify', 'score'])
    parser.add_argument('--eva-code', type=Path, default=REPOSITORY / 'examples/reproduction/benchmark/upstream/eva_checkpoint_model', help='Historical code directory containing model/ and usage/')
    parser.add_argument('--checkpoint', type=Path, help='Directory containing model_weights.pt, config.json and tokenizer files')
    parser.add_argument('--output', type=Path, help='New output directory for inference or verification results')
    parser.add_argument('--dataset', action='append', help='Run a named assay (repeatable); default: all 20')
    args = parser.parse_args()
    manifest = json.loads((ROOT / 'manifest.json').read_text())
    inputs = load_inputs(manifest)
    scoring_source(manifest)
    selected = args.dataset or list(inputs)
    if len(set(selected)) != len(selected) or set(selected) - set(inputs):
        parser.error('Unknown or duplicate dataset')
    configuration = encoding_configuration(manifest, selected)
    if args.command == 'config':
        print(json.dumps(configuration, indent=2))
        return 0
    if args.command == 'verify':
        predictions = [r for r in read_csv(ROOT / 'results/predictions.csv') if r['dataset'] in selected]
    else:
        if not args.checkpoint or not args.output:
            parser.error('score requires --checkpoint and --output')
        for rel, expected in manifest['model_code_sha256'].items():
            if sha(args.eva_code / rel) != expected:
                raise ValueError(f'Model-code mismatch: {rel}; use the pinned repository commit')
        if sha(args.checkpoint / 'model_weights.pt') != manifest['weights_sha256']:
            raise ValueError('Checkpoint weights do not match the verified checkpoint')
        for rel, expected in manifest['checkpoint_files_sha256'].items():
            if sha(args.checkpoint / rel) != expected:
                raise ValueError(f'Checkpoint configuration/tokenizer mismatch: {rel}')
        # Never overwrite a previous run, and do not change batch size or sample order.
        args.output.mkdir(parents=True, exist_ok=False)
        for key, value in dict(RANK='0', WORLD_SIZE='1', LOCAL_RANK='0',
                               MASTER_ADDR='localhost', MASTER_PORT='29683',
                               CUDA_LAUNCH_BLOCKING='1').items():
            os.environ.setdefault(key, value)
        sys.path.insert(0, str(args.eva_code.resolve()))
        import torch
        from usage.usage_helpers import load_model
        compute_batch_likelihood_fast = load_scorer(manifest)
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA GPU required for this BF16 reproduction')
        model, tokenizer, _ = load_model(str(args.checkpoint.resolve()), device='cuda:0')
        model.config.use_cache = False
        predictions = []
        with (args.output / 'predictions.csv').open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=['dataset', 'id', 'model_score'])
            writer.writeheader()
            for d in manifest['datasets']:
                name = d['dataset']
                if name not in selected:
                    continue
                rows, rna = inputs[name]
                prefix = manifest['prefixes'][d['encoding']]
                for i in range(0, len(rows), manifest['batch_size']):
                    sequences = [prefix + s for s in rna[i:i+manifest['batch_size']]]
                    values = compute_batch_likelihood_fast(model, tokenizer, sequences, 'cuda:0', 'mean')
                    for row, value in zip(rows[i:i+len(values)], values):
                        if not math.isfinite(value):
                            raise ValueError(f'Nonfinite score: {name}:{row["id"]}')
                        result = dict(dataset=name, id=row['id'], model_score=value)
                        predictions.append(result)
                        writer.writerow(result)
                    f.flush()
                    print(f'{name}: {min(i+len(values), len(rows))}/{len(rows)}', flush=True)
        import importlib.metadata
        versions = {p: importlib.metadata.version(p) for p in manifest['reproduced_environment']}
        run = dict(datasets=selected, encoding_configuration=configuration,
                   batch_size=manifest['batch_size'],
                   weights_sha256=manifest['weights_sha256'], environment=versions,
                   device=torch.cuda.get_device_name(0), manifest_sha256=sha(ROOT/'manifest.json'))
        (args.output / 'run.json').write_text(json.dumps(run, indent=2)+'\n')
    metrics, summary = evaluate(manifest, inputs, predictions, selected)
    summary['execution_status'] = 'STORED_RESULTS_VERIFIED' if args.command == 'verify' else 'INFERENCE_COMPLETED'
    summary['comparison_status'] = 'MATCH' if summary['maximum_absolute_difference'] <= 1e-12 else 'DIFFERENCE'
    if args.output:
        if args.command == 'verify':
            args.output.mkdir(parents=True, exist_ok=False)
        write_csv(args.output / 'metrics.csv', metrics)
        (args.output / 'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    print(json.dumps(summary, indent=2))
    return 0 if summary['comparison_status'] == 'MATCH' else 2


if __name__ == '__main__':
    raise SystemExit(main())
