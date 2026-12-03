'''
################        IMPORTANT           ################
TO RUN: python3 -m Evaluation_Code.generateGraphs
'''

import json
import torch
import numpy as np
from pathlib import Path

from Evaluation_Code.esmfoldWrapper import esmfold_predictor
from Evaluation_Code.computeAccuracies import (
    compute_rmsd_after_alignment, compute_tm_score, compute_gdt_ts,
    compute_per_residue_relative_errors, analyze_sequence_quality
)
from Evaluation_Code.plottingFunctions import plot_per_residue_accuracy


# ═══════════════════════════════════════════════════════════════════════════
# Configuration
# ═══════════════════════════════════════════════════════════════════════════

json_path = "outputs/json/7rrf_A_evaluation.json"
output_dir = "outputs/analysis"
device = "cuda" if torch.cuda.is_available() else "cpu"


# ═══════════════════════════════════════════════════════════════════════════
# Core analysis
# ═══════════════════════════════════════════════════════════════════════════

def fold_and_compute_metrics(seq, native_ca, esmfold, native_len):

    if not seq or len(seq) < 10:
        return None

    coords_full, plddt = esmfold.predict_structure(seq)
    if coords_full is None or plddt is None:
        return None

    folded_len = coords_full.shape[0]
    compare_len = min(native_len, folded_len)

    if compare_len < 5:
        print(f"    Warning: only {compare_len} residues to compare, skipping")
        return None

    pred_ca = coords_full[:compare_len, 1, :].cpu()
    ref_ca = native_ca[:compare_len]
    mask = torch.ones(1, compare_len)

    rmsd = compute_rmsd_after_alignment(
        pred_ca.unsqueeze(0), ref_ca.unsqueeze(0), mask)[0].item()
    tm = compute_tm_score(
        pred_ca.unsqueeze(0), ref_ca.unsqueeze(0), mask)[0].item()
    gdt = compute_gdt_ts(
        pred_ca.unsqueeze(0), ref_ca.unsqueeze(0), mask)[0].item()
    per_res_errors, mean_err, median_err = compute_per_residue_relative_errors(
        pred_ca.unsqueeze(0), ref_ca.unsqueeze(0), mask)

    plddt_len = min(compare_len, plddt.shape[0])
    quality = analyze_sequence_quality(seq[:compare_len])

    return {
        'rmsd': rmsd,
        'tm_score': tm,
        'gdt_ts': gdt,
        'plddt': plddt[:plddt_len].mean().item(),
        'mean_distance_error': mean_err[0].item(),
        'median_distance_error': median_err[0].item(),
        'per_residue_errors': per_res_errors[0, :compare_len].cpu().numpy(),
        'compare_len': compare_len,
        'max_repeat': quality['max_repeat'],
        'diversity_ratio': quality['diversity_ratio'],
        'pred_ca': pred_ca,
    }


def compute_sequence_accuracy(seq, native_seq):
    L = min(len(seq), len(native_seq))
    correct = sum(1 for i in range(L) if seq[i] == native_seq[i])
    return correct / L if L > 0 else 0.0


def analyze_protein(protein_data, esmfold, native_ca, native_len, plot_dir):

    name = protein_data['protein_name']
    native_seq = protein_data['native_sequence']
    pred_seq = protein_data['sampled_sequence']
    refined_seq = protein_data.get('refined_sequence', None)

    results = {'protein_name': name, 'sequence_length': native_len}

    print(f"\n  Folding native sequence")
    native_metrics = fold_and_compute_metrics(native_seq, native_ca, esmfold, native_len)
    if native_metrics:
        results['native'] = {
            'sequence_accuracy': 1.0,
            'rmsd': native_metrics['rmsd'],
            'tm_score': native_metrics['tm_score'],
            'gdt_ts': native_metrics['gdt_ts'],
            'plddt': native_metrics['plddt'],
            'mean_distance_error': native_metrics['mean_distance_error'],
            'median_distance_error': native_metrics['median_distance_error'],
            'max_repeat': native_metrics['max_repeat'],
            'diversity_ratio': native_metrics['diversity_ratio'],
        }

    print(f"  Folding predicted sequence")
    pred_metrics = fold_and_compute_metrics(pred_seq, native_ca, esmfold, native_len)
    if pred_metrics:
        results['predicted'] = {
            'sequence_accuracy': compute_sequence_accuracy(pred_seq, native_seq),
            'rmsd': pred_metrics['rmsd'],
            'tm_score': pred_metrics['tm_score'],
            'gdt_ts': pred_metrics['gdt_ts'],
            'plddt': pred_metrics['plddt'],
            'mean_distance_error': pred_metrics['mean_distance_error'],
            'median_distance_error': pred_metrics['median_distance_error'],
            'max_repeat': pred_metrics['max_repeat'],
            'diversity_ratio': pred_metrics['diversity_ratio'],
        }

    refined_metrics = None
    if refined_seq:
        print(f"  Folding refined sequence")
        refined_metrics = fold_and_compute_metrics(refined_seq, native_ca, esmfold, native_len)
        if refined_metrics:
            results['refined'] = {
                'sequence_accuracy': compute_sequence_accuracy(refined_seq, native_seq),
                'rmsd': refined_metrics['rmsd'],
                'tm_score': refined_metrics['tm_score'],
                'gdt_ts': refined_metrics['gdt_ts'],
                'plddt': refined_metrics['plddt'],
                'mean_distance_error': refined_metrics['mean_distance_error'],
                'median_distance_error': refined_metrics['median_distance_error'],
                'max_repeat': refined_metrics['max_repeat'],
                'diversity_ratio': refined_metrics['diversity_ratio'],
            }

    if pred_metrics:
        cmp_len = pred_metrics['compare_len']
        plot_native = native_seq[:cmp_len]
        plot_pred = pred_seq[:cmp_len]
        plot_errors = pred_metrics['per_residue_errors'][:cmp_len]

        plot_refined_seq = None
        plot_refined_errors = None
        if refined_metrics:
            ref_cmp = refined_metrics['compare_len']
            shared_len = min(cmp_len, ref_cmp)
            plot_native = native_seq[:shared_len]
            plot_pred = pred_seq[:shared_len]
            plot_errors = pred_metrics['per_residue_errors'][:shared_len]
            plot_refined_seq = refined_seq[:shared_len]
            plot_refined_errors = refined_metrics['per_residue_errors'][:shared_len]

        plot_per_residue_accuracy(
            sample_idx=0,
            true_seq=plot_native,
            pred_seq=plot_pred,
            distance_errors=plot_errors,
            refined_seq=plot_refined_seq,
            refined_errors=plot_refined_errors,
            save_dir=plot_dir,
            protein_name=name,
        )
        print(f"  Plot saved to {plot_dir}/")

    return results


def format_comparison_table(all_results):

    metrics_order = [
        ('sequence_accuracy', 'Seq Accuracy', '{:.4f}'),
        ('rmsd', 'RMSD (Å)', '{:.2f}'),
        ('tm_score', 'TM-score', '{:.3f}'),
        ('gdt_ts', 'GDT-TS', '{:.2f}'),
        ('plddt', 'pLDDT', '{:.4f}'),
        ('mean_distance_error', 'Mean Dist Err (Å)', '{:.2f}'),
        ('median_distance_error', 'Median Dist Err (Å)', '{:.2f}'),
        ('max_repeat', 'Max Repeat', '{:d}'),
        ('diversity_ratio', 'Diversity Ratio', '{:.3f}'),
    ]

    table_data = []
    lines = []

    for result in all_results:
        name = result['protein_name']
        seq_len = result['sequence_length']
        lines.append(f"\n{'═' * 80}")
        lines.append(f"  {name}  (length: {seq_len})")
        lines.append(f"{'═' * 80}")

        header = f"{'Metric':<22} {'Native':>12} {'Predicted':>12}"
        has_refined = 'refined' in result
        if has_refined:
            header += f" {'Refined':>12} {'Improvement':>12}"
        lines.append(header)
        lines.append("-" * len(header))

        row_data = {'protein_name': name, 'sequence_length': seq_len}

        for key, label, fmt in metrics_order:
            native_val = result.get('native', {}).get(key, None)
            pred_val = result.get('predicted', {}).get(key, None)
            refined_val = result.get('refined', {}).get(key, None) if has_refined else None

            native_str = fmt.format(native_val) if native_val is not None else 'N/A'
            pred_str = fmt.format(pred_val) if pred_val is not None else 'N/A'

            line = f"{label:<22} {native_str:>12} {pred_str:>12}"

            if has_refined:
                refined_str = fmt.format(refined_val) if refined_val is not None else 'N/A'
                line += f" {refined_str:>12}"

                if pred_val is not None and refined_val is not None and key not in ('max_repeat', 'diversity_ratio'):
                    if key in ('rmsd', 'mean_distance_error', 'median_distance_error'):
                        imp = pred_val - refined_val
                    elif key in ('tm_score', 'gdt_ts', 'plddt', 'sequence_accuracy'):
                        imp = refined_val - pred_val
                    else:
                        imp = 0.0
                    sign = '+' if imp >= 0 else ''
                    line += f" {sign}{imp:>11.3f}"
                else:
                    line += f" {'':>12}"

            lines.append(line)

            row_data[f'native_{key}'] = native_val
            row_data[f'predicted_{key}'] = pred_val
            if has_refined:
                row_data[f'refined_{key}'] = refined_val

        table_data.append(row_data)

    return '\n'.join(lines), table_data


# ═══════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════

def run_analysis(json_path, output_dir, device):

    output_dir = Path(output_dir)
    plot_dir = output_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading results from {json_path}...")
    with open(json_path) as f:
        data = json.load(f)

    proteins = data.get('detailed_results', [])
    if not proteins:
        print("No detailed_results found in JSON.")
        return

    print(f"Found {len(proteins)} protein(s)")
    print(f"Loading ESMFold on {device}...")
    esmfold = esmfold_predictor(device=device)

    all_results = []

    for i, protein in enumerate(proteins):
        name = protein.get('protein_name', f'sample_{i}')
        native_seq = protein['native_sequence']
        native_len = len(native_seq)

        print(f"\n{'=' * 60}")
        print(f"Analyzing [{i+1}/{len(proteins)}]: {name} (native length {native_len})")
        print(f"{'=' * 60}")

        print(f"  Folding native sequence for reference coordinates...")
        native_coords_full, _ = esmfold.predict_structure(native_seq)
        if native_coords_full is None:
            print(f"  ERROR: Could not fold native sequence, skipping {name}")
            continue

        ref_len = min(native_len, native_coords_full.shape[0])
        native_ca = native_coords_full[:ref_len, 1, :].cpu()

        result = analyze_protein(protein, esmfold, native_ca, ref_len, str(plot_dir))
        all_results.append(result)

    if not all_results:
        print("No proteins were successfully analyzed.")
        return

    table_str, table_data = format_comparison_table(all_results)

    print("\n\n" + "=" * 80)
    print("COMPARISON TABLE")
    print("=" * 80)
    print(table_str)

    table_path = output_dir / "comparison_table.txt"
    with open(table_path, 'w') as f:
        f.write("SEQUENCE ANALYSIS COMPARISON TABLE\n")
        f.write(f"Source: {json_path}\n\n")
        f.write(table_str)
    print(f"\nTable saved to {table_path}")

    results_path = output_dir / "analysis_results.json"
    with open(results_path, 'w') as f:
        json.dump({
            'source_json': str(json_path),
            'num_proteins': len(all_results),
            'results': table_data,
        }, f, indent=2, default=str)
    print(f"Results saved to {results_path}")


if __name__ == "__main__":
    run_analysis(json_path, output_dir, device)
