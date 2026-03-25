'''
################        IMPORTANT           ################
TO RUN: python3 -m Evaluation_Code.mergeResults
'''

import json
import glob
import os
from pathlib import Path
from collections import defaultdict


# ═══════════════════════════════════════════════════════════════════════
# Configuration
# ═══════════════════════════════════════════════════════════════════════

our_json_folder = "outputs/json"
mpnn_json_folder = "outputs/ProteinMPNN_data"
output_dir = "outputs/merged"
output_filename = "merged_results.json"


# ═══════════════════════════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════════════════════════

def load_all_entries(folder):
    files = sorted(glob.glob(os.path.join(folder, "*.json")))
    entries = {}

    for fp in files:
        try:
            with open(fp) as f:
                data = json.load(f)
        except (json.JSONDecodeError, IOError) as e:
            print(f"  Skipping {fp}: {e}")
            continue

        for entry in data.get('detailed_results', []):
            name = entry.get('protein_name', '')
            if not name:
                continue

            if name in entries:
                if len(json.dumps(entry)) > len(json.dumps(entries[name])):
                    entries[name] = entry
            else:
                entries[name] = entry

    print(f"  Loaded {len(entries)} protein(s) from {len(files)} file(s) in {folder}")
    return entries


def merge_entries(our_entries, mpnn_entries):
    all_names = set(our_entries.keys()) | set(mpnn_entries.keys())
    print(f"\n  Proteins in our results: {len(our_entries)}")
    print(f"  Proteins in MPNN results: {len(mpnn_entries)}")
    print(f"  Overlap: {len(set(our_entries.keys()) & set(mpnn_entries.keys()))}")
    print(f"  Total unique: {len(all_names)}")

    SEQUENCE_FIELDS = {
        'native_sequence', 'sampled_sequence', 'refined_sequence',
        'native_designed', 'sampled_designed',
        'mpnn_native_sequence', 'mpnn_sampled_sequence', 'mpnn_refined_sequence',
        'mpnn_native_designed', 'mpnn_sampled_designed',
    }

    merged = []
    matched = 0
    our_only = 0
    mpnn_only = 0

    for name in sorted(all_names):
        our = our_entries.get(name)
        mpnn = mpnn_entries.get(name)

        if our and mpnn:
            row = dict(our)
            for key, val in mpnn.items():
                if key == 'protein_name':
                    continue
                row[f'mpnn_{key}'] = val
            matched += 1
        elif our:
            row = dict(our)
            our_only += 1
        else:
            row = {'protein_name': name}
            for key, val in mpnn.items():
                if key == 'protein_name':
                    continue
                row[f'mpnn_{key}'] = val
            mpnn_only += 1

        for key in list(row.keys()):
            if key in SEQUENCE_FIELDS and isinstance(row[key], str):
                row[key] = row[key].replace('X', '')

        merged.append(row)

    print(f"\n  Matched (both sources): {matched}")
    print(f"  Our model only: {our_only}")
    print(f"  MPNN only: {mpnn_only}")

    return merged


# ═══════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════

def run_merge():
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    print("Loading our model's results...")
    our_entries = load_all_entries(our_json_folder)

    print("\nLoading ProteinMPNN results...")
    mpnn_entries = load_all_entries(mpnn_json_folder)

    print("\nMerging...")
    merged = merge_entries(our_entries, mpnn_entries)

    summary = {
        'num_proteins': len(merged),
        'num_matched': sum(1 for r in merged if 'sampled_sequence' in r and 'mpnn_sampled_sequence' in r),
        'num_our_model_only': sum(1 for r in merged if 'sampled_sequence' in r and 'mpnn_sampled_sequence' not in r),
        'num_mpnn_only': sum(1 for r in merged if 'sampled_sequence' not in r and 'mpnn_sampled_sequence' in r),
        'our_source': our_json_folder,
        'mpnn_source': mpnn_json_folder,
    }

    output_file = out_path / output_filename
    with open(output_file, 'w') as f:
        json.dump({
            'summary': summary,
            'detailed_results': merged,
        }, f, indent=2, default=str)

    print(f"\nSaved merged results to: {output_file}")
    print(f"  Total proteins: {summary['num_proteins']}")
    print(f"  Both models: {summary['num_matched']}")

    if merged:
        first = merged[0]
        print(f"\n  Preview of first entry ({first['protein_name']}):")
        print(f"    Fields: {sorted(first.keys())}")


if __name__ == "__main__":
    run_merge()