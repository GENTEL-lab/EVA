#!/usr/bin/env python3
"""Compute per-sequence mean valid DMS labels. Python 3, standard library only."""
import argparse
import hashlib
import json
import math
import statistics
import urllib.parse
import urllib.request
from pathlib import Path

REPO = 'rouskinlab/human_mRNA'
REVISION = 'd2fcead39c6d53121c78341525c122fa9e2d90d0'


def sha256(raw):
    return hashlib.sha256(raw).hexdigest()


def download(url):
    request = urllib.request.Request(url, headers={'User-Agent': 'rouskin-labels/1.0'})
    with urllib.request.urlopen(request, timeout=120) as response:
        return response.read()


def parse(raw):
    def unique_keys(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f'Duplicate JSON key: {key}')
            result[key] = value
        return result
    data = json.loads(raw, object_pairs_hook=unique_keys)
    if not isinstance(data, dict) or not data:
        raise ValueError('Expected a nonempty JSON object keyed by sequence ID')
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, help='Local source JSON; omit to download from Hugging Face')
    parser.add_argument('--revision', default=REVISION, help='HF revision (default: verified pinned commit)')
    parser.add_argument('--order-reference', type=Path, help='Source-format JSON defining output ID order; verifies ID set and sequences')
    parser.add_argument('--output', type=Path, default=Path('Rouskin_2024_mRNA_intensities.json'))
    args = parser.parse_args()
    if args.input:
        raw = args.input.read_bytes()
        source = {'type': 'local', 'path': str(args.input.resolve())}
    else:
        rev = urllib.parse.quote(args.revision, safe='')
        info = json.loads(download(f'https://huggingface.co/api/datasets/{REPO}/revision/{rev}'))
        commit = info['sha']
        url = f'https://huggingface.co/datasets/{REPO}/resolve/{commit}/data.json'
        raw = download(url)
        source = {'type': 'huggingface', 'repo': REPO, 'revision': commit, 'file': 'data.json', 'url': url}
    data = parse(raw)
    ids = list(data)
    order_info = {'type': 'source_insertion_order'}
    if args.order_reference:
        reference_raw = args.order_reference.read_bytes()
        reference = parse(reference_raw)
        if set(reference) != set(data):
            raise ValueError('Source and order reference have different ID sets')
        for key in reference:
            if reference[key]['sequence'] != data[key]['sequence']:
                raise ValueError(f'Sequence mismatch against order reference: {key}')
        ids = list(reference)
        order_info = {'type': 'reference_insertion_order', 'path': str(args.order_reference.resolve()), 'sha256': sha256(reference_raw)}

    labels, valid_counts = [], []
    for key in ids:
        row = data[key]
        seq, dms = row['sequence'], row['dms']
        if not isinstance(seq, str) or not isinstance(dms, list) or len(seq) != len(dms):
            raise ValueError(f'Invalid sequence/DMS lengths for {key}')
        if any(isinstance(x, bool) or not isinstance(x, (int, float)) for x in dms):
            raise ValueError(f'Non-numeric DMS value for {key}')
        # Retain real zero values; exclude negative sentinels and nonfinite values.
        values = [x for x in dms if math.isfinite(x) and x >= 0]
        if not values:
            raise ValueError(f'No valid DMS measurements for {key}; no label generated')
        labels.append(statistics.mean(values))
        valid_counts.append(len(values))

    payload = {
        'dataset_name': 'Rouskin_2024_mRNA',
        'num_sequences': len(labels),
        'intensities': labels,
        'source': 'https://huggingface.co/datasets/rouskinlab/human_mRNA',
        'description': 'Mean DMS reactivity per RNA sequence, excluding missing values and retaining zero values, in the original sequence order.'
    }
    output_raw = (json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + '\n').encode('utf-8')
    manifest = {
        'source': source, 'source_sha256': sha256(raw), 'ordering': order_info,
        'label_definition': 'Arithmetic mean of finite, nonnegative DMS reactivities for each sequence; zeros retained; no trimming, weighting, or further normalization.',
        'interpretation': 'Mean normalized DMS reactivity across measured sites of the supplied RNA region; a proxy for chemical accessibility, not an unpaired-base probability.',
        'num_sequences': len(labels), 'valid_sites_min': min(valid_counts),
        'valid_sites_max': max(valid_counts), 'valid_sites_total': sum(valid_counts),
        'label_min': min(labels),
        'label_max': max(labels),
        'sequence_ids': ids,
        'output_sha256': sha256(output_raw), 'script_sha256': sha256(Path(__file__).read_bytes()),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(output_raw)
    manifest_path = args.output.with_suffix('.manifest.json')
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(f'Wrote {len(labels)} labels: {args.output.resolve()}')
    print(f'Provenance: {manifest_path.resolve()}')
    print(f'Source SHA256: {sha256(raw)}')


if __name__ == '__main__':
    main()
