'''
################        IMPORTANT           ################
TO RUN: python3 -m Evaluation_Code.generateAggregateWeighted
'''

import json
import glob
import os
import torch
import numpy as np
from pathlib import Path
from collections import defaultdict

from Evaluation_Code.esmfoldWrapper import esmfold_predictor
from Evaluation_Code.computeAccuracies import (
    compute_rmsd_after_alignment, compute_tm_score, compute_gdt_ts,
    compute_per_residue_relative_errors, analyze_sequence_quality
)


# ═══════════════════════════════════════════════════════════════════════════
# Configuration
# ═══════════════════════════════════════════════════════════════════════════

json_folder = "outputs/json"
mpnn_json_folder = "outputs/ProteinMPNN_data"
weighted_json_folder = "outputs/outputs_Weighted"
chunks_folder = "evaluation_chunks"
output_dir = "outputs/aggregate"
device = "cuda" if torch.cuda.is_available() else "cpu"


# ═══════════════════════════════════════════════════════════════════════════
# Crystal structure loading
# ═══════════════════════════════════════════════════════════════════════════

def load_crystal_coords_lookup(chunks_folder):
    """
    Load all crystal CA coordinates from evaluation chunk JSONs.
    Returns dict mapping "proteinId_chainId" -> numpy array [L, 3] of CA coords.
    """
    files = sorted(glob.glob(os.path.join(chunks_folder, "*.json")))
    if not files:
        print(f"WARNING: No chunk files found in {chunks_folder}")
        return {}

    lookup = {}
    for fp in files:
        try:
            with open(fp) as f:
                data = json.load(f)
        except (json.JSONDecodeError, IOError) as e:
            print(f"  Skipping chunk {fp}: {e}")
            continue

        for protein_id, chains in data.items():
            for chain_id, chain_data in chains.items():
                seq = chain_data.get("sequence", [])
                coords_list = chain_data.get("coordinates", [])
                if not seq or not coords_list:
                    continue

                L = len(seq)
                ca_coords = np.zeros((L, 3), dtype=np.float32)
                for i, res in enumerate(coords_list[:L]):
                    ca_coords[i] = np.array(res.get("CA", [0.0, 0.0, 0.0]))

                key = f"{protein_id}_{chain_id}"
                lookup[key] = ca_coords

    print(f"Loaded crystal coordinates for {len(lookup)} chains from {len(files)} chunk file(s)")
    return lookup


# ═══════════════════════════════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════════════════════════════

def sequence_accuracy(seq, native_seq):
    """Per-residue identity over overlapping region."""
    L = min(len(seq), len(native_seq))
    if L == 0:
        return 0.0
    return sum(1 for i in range(L) if seq[i] == native_seq[i]) / L


def fold_and_compare(seq, crystal_ca, esmfold):
    """
    Fold a sequence with ESMFold and compare to crystal CA coordinates.
    Returns dict of metrics or None on failure.
    """
    if not seq or len(seq) < 10:
        return None

    coords_full, plddt = esmfold.predict_structure(seq)
    if coords_full is None or plddt is None:
        return None

    crystal_len = crystal_ca.shape[0]
    folded_len = coords_full.shape[0]
    compare_len = min(crystal_len, folded_len)

    if compare_len < 5:
        return None

    pred_ca = coords_full[:compare_len, 1, :].cpu()
    ref_ca = torch.tensor(crystal_ca[:compare_len], dtype=torch.float32)
    mask = torch.ones(1, compare_len)

    rmsd = compute_rmsd_after_alignment(
        pred_ca.unsqueeze(0), ref_ca.unsqueeze(0), mask)[0].item()
    tm = compute_tm_score(
        pred_ca.unsqueeze(0), ref_ca.unsqueeze(0), mask)[0].item()
    gdt = compute_gdt_ts(
        pred_ca.unsqueeze(0), ref_ca.unsqueeze(0), mask)[0].item()
    _, mean_err, median_err = compute_per_residue_relative_errors(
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
        'max_repeat': quality['max_repeat'],
        'diversity_ratio': quality['diversity_ratio'],
    }


def load_all_proteins(json_folder):
    """Load all protein entries from all JSON files in the folder."""
    files = sorted(glob.glob(os.path.join(json_folder, "*.json")))
    if not files:
        print(f"No JSON files found in {json_folder}")
        return []

    proteins = []
    seen = set()

    for fp in files:
        try:
            with open(fp) as f:
                data = json.load(f)
        except (json.JSONDecodeError, IOError) as e:
            print(f"  Skipping {fp}: {e}")
            continue

        for entry in data.get('detailed_results', []):
            name = entry.get('protein_name', '')
            native = entry.get('native_sequence', '')

            key = (name, native)
            if key in seen:
                continue
            seen.add(key)

            proteins.append({
                'entry': entry,
                'source_file': os.path.basename(fp),
            })

    return proteins


def load_mpnn_lookup(mpnn_json_folder):
    """
    Load ProteinMPNN results into a dict keyed by protein_name.
    Reads mpnn_sampled_sequence (from merged format) or sampled_sequence.
    """
    files = sorted(glob.glob(os.path.join(mpnn_json_folder, "*.json")))
    if not files:
        print(f"No MPNN JSON files found in {mpnn_json_folder}")
        return {}

    lookup = {}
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

            mpnn_seq = (entry.get('mpnn_sampled_sequence') or
                        entry.get('sampled_sequence') or '')

            mpnn_seq = mpnn_seq.replace('X', '')

            if mpnn_seq:
                lookup[name] = mpnn_seq

    print(f"Loaded MPNN sequences for {len(lookup)} protein(s) from {len(files)} file(s)")
    return lookup


def load_weighted_lookup(weighted_json_folder):
    """
    Load weighted refinement results into a dict keyed by protein_name.
    Reads refined_sequence (or sampled_sequence) from the weighted evaluation JSONs.
    If multiple attempts exist for the same protein, keeps the best (lowest mean_distance_error).
    """
    files = sorted(glob.glob(os.path.join(weighted_json_folder, "*.json")))
    if not files:
        print(f"No weighted JSON files found in {weighted_json_folder}")
        return {}

    lookup = {}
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

            weighted_seq = (entry.get('refined_sequence') or
                            entry.get('sampled_sequence') or '')
            weighted_seq = weighted_seq.replace('X', '')
            native_seq = (entry.get('native_sequence') or '').replace('X', '')

            if weighted_seq:
                new_err = entry.get('refined_mean_distance_error', float('inf'))
                if name in lookup:
                    if new_err < lookup[name]['mean_distance_error']:
                        lookup[name] = {
                            'sequence': weighted_seq,
                            'native_sequence': native_seq,
                            'mean_distance_error': new_err,
                        }
                else:
                    lookup[name] = {
                        'sequence': weighted_seq,
                        'native_sequence': native_seq,
                        'mean_distance_error': new_err,
                    }

    print(f"Loaded weighted sequences for {len(lookup)} protein(s) from {len(files)} file(s)")
    return lookup


def compute_aggregate(values):
    """Compute summary stats for a list of numbers."""
    if not values:
        return {'mean': None, 'median': None, 'min': None, 'max': None, 'std': None, 'count': 0}
    arr = np.array(values)
    return {
        'mean': float(np.mean(arr)),
        'median': float(np.median(arr)),
        'min': float(np.min(arr)),
        'max': float(np.max(arr)),
        'std': float(np.std(arr)),
        'count': len(arr),
    }


# ═══════════════════════════════════════════════════════════════════════════
# Metric definitions
# ═══════════════════════════════════════════════════════════════════════════

METRIC_NAMES = [
    'sequence_accuracy', 'rmsd', 'tm_score', 'gdt_ts', 'plddt',
    'mean_distance_error', 'median_distance_error', 'max_repeat', 'diversity_ratio',
]

METRIC_LABELS = {
    'sequence_accuracy': 'Seq Accuracy',
    'rmsd': 'RMSD (Å)',
    'tm_score': 'TM-score',
    'gdt_ts': 'GDT-TS',
    'plddt': 'pLDDT',
    'mean_distance_error': 'Mean Dist Err (Å)',
    'median_distance_error': 'Median Dist Err (Å)',
    'max_repeat': 'Max Repeat',
    'diversity_ratio': 'Diversity Ratio',
}

HIGHER_IS_BETTER = {'sequence_accuracy', 'tm_score', 'gdt_ts', 'plddt', 'diversity_ratio'}


# ═══════════════════════════════════════════════════════════════════════════
# Plotting
# ═══════════════════════════════════════════════════════════════════════════

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

TYPE_COLORS = {
    'esmfold_native': '#7FB3D8',
    'predicted': '#F5C77E',
    'refined': '#8DC99F',
    'mpnn_predicted': '#C9A0C9',
    'weighted_refined': '#F2A1A1',
}
TYPE_LABELS_SHORT = {
    'esmfold_native': 'ESMFold Native',
    'predicted': 'Predicted',
    'refined': 'Refined',
    'mpnn_predicted': 'ProteinMPNN',
    'weighted_refined': 'Weighted Refined',
}

PLOT_METRICS = [
    ('rmsd', 'RMSD (Å)', False),
    ('tm_score', 'TM-score', True),
    ('gdt_ts', 'GDT-TS', True),
    ('plddt', 'pLDDT', True),
    ('mean_distance_error', 'Mean Distance Error (Å)', False),
    ('sequence_accuracy', 'Sequence Accuracy', True),
]


def _generate_comparison_plots(collectors, active_types, per_protein, plot_dir):
    """Generate all comparison graphs."""
    print(f"\nGenerating comparison plots in {plot_dir}/...")

    _plot_grouped_bar(collectors, active_types, plot_dir)

    _plot_per_protein_bars(per_protein, active_types, plot_dir)

    _plot_box_plots(collectors, active_types, plot_dir)

    if 'predicted' in active_types and 'refined' in active_types:
        _plot_scatter_improvement(per_protein, plot_dir)

    print(f"  All plots saved to {plot_dir}/\n")


def _plot_grouped_bar(collectors, active_types, plot_dir):
    """Grouped bar chart of mean values for each metric across sequence types."""
    metrics_to_plot = [(k, l, h) for k, l, h in PLOT_METRICS if collectors.get(active_types[0], {}).get(k)]
    if not metrics_to_plot:
        return

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    axes = axes.flatten()

    for idx, (key, label, higher_better) in enumerate(metrics_to_plot):
        if idx >= len(axes):
            break
        ax = axes[idx]

        means = []
        stds = []
        labels = []
        colors = []
        for t in active_types:
            vals = collectors[t].get(key, [])
            if vals:
                means.append(np.mean(vals))
                stds.append(np.std(vals))
            else:
                means.append(0)
                stds.append(0)
            labels.append(TYPE_LABELS_SHORT.get(t, t))
            colors.append(TYPE_COLORS.get(t, '#999999'))

        x = np.arange(len(labels))
        bars = ax.bar(x, means, yerr=stds, color=colors, edgecolor='black',
                      linewidth=0.8, capsize=5, alpha=0.85)

        for bar, mean in zip(bars, means):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                    f'{mean:.3f}', ha='center', va='bottom', fontsize=9, fontweight='bold')

        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=10)
        ax.set_ylabel(label, fontsize=11)
        ax.set_title(label, fontsize=12, fontweight='bold')
        ax.grid(axis='y', alpha=0.3)

        direction = '↑ better' if higher_better else '↓ better'
        ax.text(0.98, 0.98, direction, transform=ax.transAxes, fontsize=9,
                ha='right', va='top', color='gray', style='italic')

    for idx in range(len(metrics_to_plot), len(axes)):
        axes[idx].set_visible(False)

    plt.suptitle('Mean Metrics Comparison (vs Crystal Structure)', fontsize=14, fontweight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(plot_dir / 'mean_comparison.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: mean_comparison.png")


def _plot_box_plots(collectors, active_types, plot_dir):
    """Box plots showing distribution of each metric across sequence types."""
    metrics_to_plot = [(k, l, h) for k, l, h in PLOT_METRICS if collectors.get(active_types[0], {}).get(k)]
    if not metrics_to_plot:
        return

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    axes = axes.flatten()

    for idx, (key, label, higher_better) in enumerate(metrics_to_plot):
        if idx >= len(axes):
            break
        ax = axes[idx]

        data = []
        labels = []
        colors = []
        for t in active_types:
            vals = collectors[t].get(key, [])
            if vals:
                data.append(vals)
                labels.append(TYPE_LABELS_SHORT.get(t, t))
                colors.append(TYPE_COLORS.get(t, '#999999'))

        if not data:
            ax.set_visible(False)
            continue

        bp = ax.boxplot(data, tick_labels=labels, patch_artist=True, widths=0.5)
        for patch, color in zip(bp['boxes'], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)

        ax.set_ylabel(label, fontsize=11)
        ax.set_title(label, fontsize=12, fontweight='bold')
        ax.grid(axis='y', alpha=0.3)

        direction = '↑ better' if higher_better else '↓ better'
        ax.text(0.98, 0.98, direction, transform=ax.transAxes, fontsize=9,
                ha='right', va='top', color='gray', style='italic')

    for idx in range(len(metrics_to_plot), len(axes)):
        axes[idx].set_visible(False)

    plt.suptitle('Metric Distributions (vs Crystal Structure)', fontsize=14, fontweight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(plot_dir / 'box_plots.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: box_plots.png")


def _plot_per_protein_bars(per_protein, active_types, plot_dir):
    """Side-by-side bars for each protein on key metrics."""
    key_metrics = [('rmsd', 'RMSD (Å)'), ('tm_score', 'TM-score'), ('mean_distance_error', 'Mean Dist Err (Å)'), ('plddt', 'pLDDT')]

    n_proteins = len(per_protein)
    if n_proteins == 0:
        return

    fig, axes = plt.subplots(len(key_metrics), 1, figsize=(max(10, n_proteins * 1.5), 4 * len(key_metrics)))
    if len(key_metrics) == 1:
        axes = [axes]

    protein_names = [row['protein_name'][:15] for row in per_protein]

    for ax, (key, label) in zip(axes, key_metrics):
        x = np.arange(n_proteins)
        width = 0.8 / len(active_types)

        for j, t in enumerate(active_types):
            vals = [row.get(f'{t}_{key}', 0) or 0 for row in per_protein]
            offset = (j - len(active_types) / 2 + 0.5) * width
            ax.bar(x + offset, vals, width, label=TYPE_LABELS_SHORT.get(t, t),
                   color=TYPE_COLORS.get(t, '#999'), edgecolor='black', linewidth=0.5, alpha=0.85)

        ax.set_xticks(x)
        ax.set_xticklabels(protein_names, rotation=45, ha='right', fontsize=9)
        ax.set_ylabel(label, fontsize=11)
        ax.set_title(label, fontsize=12, fontweight='bold')
        ax.legend(fontsize=9)
        ax.grid(axis='y', alpha=0.3)

    plt.suptitle('Per-Protein Metric Comparison', fontsize=14, fontweight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(plot_dir / 'per_protein_comparison.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: per_protein_comparison.png")


def _plot_scatter_improvement(per_protein, plot_dir):
    """Scatter plots: predicted vs refined for key metrics, with diagonal line."""
    key_metrics = [('rmsd', 'RMSD (Å)', False), ('tm_score', 'TM-score', True),
                   ('mean_distance_error', 'Mean Dist Err (Å)', False), ('plddt', 'pLDDT', True)]

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes = axes.flatten()

    for ax, (key, label, higher_better) in zip(axes, key_metrics):
        pred_vals = []
        ref_vals = []
        names = []
        for row in per_protein:
            pv = row.get(f'predicted_{key}')
            rv = row.get(f'refined_{key}')
            if pv is not None and rv is not None:
                pred_vals.append(pv)
                ref_vals.append(rv)
                names.append(row['protein_name'][:10])

        if not pred_vals:
            ax.set_visible(False)
            continue

        pred_vals = np.array(pred_vals)
        ref_vals = np.array(ref_vals)

        ax.scatter(pred_vals, ref_vals, c=TYPE_COLORS['refined'], edgecolor='black',
                   s=60, alpha=0.8, zorder=3)

        lims = [min(pred_vals.min(), ref_vals.min()), max(pred_vals.max(), ref_vals.max())]
        margin = (lims[1] - lims[0]) * 0.05
        lims = [lims[0] - margin, lims[1] + margin]
        ax.plot(lims, lims, 'k--', alpha=0.4, label='No change')

        if higher_better:
            ax.fill_between(lims, lims, [lims[1], lims[1]], alpha=0.08, color='green', label='Improved')
        else:
            ax.fill_between(lims, [lims[0], lims[0]], lims, alpha=0.08, color='green', label='Improved')

        ax.set_xlabel(f'Predicted {label}', fontsize=11)
        ax.set_ylabel(f'Refined {label}', fontsize=11)
        ax.set_title(f'{label}: Predicted vs Refined', fontsize=12, fontweight='bold')
        ax.legend(fontsize=9)
        ax.grid(alpha=0.3)
        ax.set_xlim(lims)
        ax.set_ylim(lims)

        if higher_better:
            n_improved = np.sum(ref_vals > pred_vals)
        else:
            n_improved = np.sum(ref_vals < pred_vals)
        ax.text(0.02, 0.98, f'{n_improved}/{len(pred_vals)} improved',
                transform=ax.transAxes, fontsize=10, va='top',
                bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.8))

    plt.suptitle('Refinement Improvement (points in green = improved)', fontsize=14, fontweight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(plot_dir / 'refinement_scatter.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: refinement_scatter.png")


# ═══════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════

def run_aggregate(json_folder, mpnn_json_folder, weighted_json_folder, chunks_folder, output_dir, device):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading crystal coordinates from {chunks_folder}...")
    crystal_lookup = load_crystal_coords_lookup(chunks_folder)

    print(f"\nScanning {json_folder} for evaluation JSON files...")
    all_proteins = load_all_proteins(json_folder)
    if not all_proteins:
        print("No proteins found.")
        return

    print(f"Found {len(all_proteins)} unique protein(s) across all files\n")

    print(f"Loading ProteinMPNN results from {mpnn_json_folder}...")
    mpnn_lookup = load_mpnn_lookup(mpnn_json_folder)

    print(f"Loading weighted refinement results from {weighted_json_folder}...")
    weighted_lookup = load_weighted_lookup(weighted_json_folder)

    print(f"Loading ESMFold on {device}...")
    esmfold = esmfold_predictor(device=device)

    per_protein = []
    collectors = {
        'esmfold_native': defaultdict(list),
        'predicted': defaultdict(list),
        'refined': defaultdict(list),
        'mpnn_predicted': defaultdict(list),
        'weighted_refined': defaultdict(list),
    }

    for i, prot in enumerate(all_proteins):
        entry = prot['entry']
        name = entry.get('protein_name', f'protein_{i}')
        native_seq = entry.get('native_sequence', '')
        pred_seq = entry.get('sampled_sequence', '')
        refined_seq = entry.get('refined_sequence', '')
        native_len = len(native_seq)

        print(f"[{i+1}/{len(all_proteins)}] {name} (length {native_len})")

        crystal_ca = crystal_lookup.get(name)

        if crystal_ca is None:
            for lookup_key in crystal_lookup:
                if lookup_key.startswith(name) or name.startswith(lookup_key):
                    crystal_ca = crystal_lookup[lookup_key]
                    print(f"  Matched crystal coords via partial key: {lookup_key}")
                    break

        if crystal_ca is None:
            print(f"  WARNING: No crystal coordinates found for {name}, skipping")
            continue

        print(f"  Crystal structure: {crystal_ca.shape[0]} residues")

        row = {
            'protein_name': name,
            'sequence_length': native_len,
            'source': prot['source_file'],
            'reference': 'crystal_structure',
        }

        if native_seq:
            print(f"  Folding native with ESMFold (baseline)...")
            native_metrics = fold_and_compare(native_seq, crystal_ca, esmfold)
            if native_metrics:
                native_metrics['sequence_accuracy'] = 1.0
                for key in METRIC_NAMES:
                    val = native_metrics.get(key)
                    if val is not None:
                        row[f'esmfold_native_{key}'] = val
                        collectors['esmfold_native'][key].append(val)

        if pred_seq:
            print(f"  Folding predicted sequence...")
            pred_metrics = fold_and_compare(pred_seq, crystal_ca, esmfold)
            if pred_metrics:
                pred_metrics['sequence_accuracy'] = sequence_accuracy(pred_seq, native_seq)
                for key in METRIC_NAMES:
                    val = pred_metrics.get(key)
                    if val is not None:
                        row[f'predicted_{key}'] = val
                        collectors['predicted'][key].append(val)

        if refined_seq:
            print(f"  Folding refined sequence...")
            ref_metrics = fold_and_compare(refined_seq, crystal_ca, esmfold)
            if ref_metrics:
                ref_metrics['sequence_accuracy'] = sequence_accuracy(refined_seq, native_seq)
                for key in METRIC_NAMES:
                    val = ref_metrics.get(key)
                    if val is not None:
                        row[f'refined_{key}'] = val
                        collectors['refined'][key].append(val)

        mpnn_seq = mpnn_lookup.get(name)
        if mpnn_seq is None:
            for mpnn_key in mpnn_lookup:
                if mpnn_key.startswith(name) or name.startswith(mpnn_key):
                    mpnn_seq = mpnn_lookup[mpnn_key]
                    print(f"  Matched MPNN sequence via partial key: {mpnn_key}")
                    break

        if mpnn_seq:
            mpnn_len = len(mpnn_seq)
            if mpnn_len == native_len:
                print(f"  Folding MPNN predicted sequence (length {mpnn_len})...")
                mpnn_metrics = fold_and_compare(mpnn_seq, crystal_ca, esmfold)
                if mpnn_metrics:
                    mpnn_metrics['sequence_accuracy'] = sequence_accuracy(mpnn_seq, native_seq)
                    for key in METRIC_NAMES:
                        val = mpnn_metrics.get(key)
                        if val is not None:
                            row[f'mpnn_predicted_{key}'] = val
                            collectors['mpnn_predicted'][key].append(val)
            else:
                print(f"  Skipping MPNN: length mismatch (MPNN={mpnn_len}, native={native_len})")
        else:
            print(f"  No MPNN sequence found for {name}")

        weighted_data = weighted_lookup.get(name)
        if weighted_data is None:
            for w_key in weighted_lookup:
                if w_key.startswith(name) or name.startswith(w_key):
                    weighted_data = weighted_lookup[w_key]
                    print(f"  Matched weighted sequence via partial key: {w_key}")
                    break

        if weighted_data:
            weighted_seq = weighted_data['sequence']
            weighted_len = len(weighted_seq)
            print(f"  Folding weighted refined sequence (length {weighted_len})...")
            weighted_metrics = fold_and_compare(weighted_seq, crystal_ca, esmfold)
            if weighted_metrics:
                weighted_metrics['sequence_accuracy'] = sequence_accuracy(weighted_seq, native_seq)
                for key in METRIC_NAMES:
                    val = weighted_metrics.get(key)
                    if val is not None:
                        row[f'weighted_refined_{key}'] = val
                        collectors['weighted_refined'][key].append(val)
        else:
            print(f"  No weighted sequence found for {name}")

        per_protein.append(row)
        print(f"  Done\n")

    # ═══════════════════════════════════════════════════════════════════════
    # Second pass
    # ═══════════════════════════════════════════════════════════════════════
    processed_names = {row['protein_name'] for row in per_protein}
    weighted_only = {name: data for name, data in weighted_lookup.items()
                     if name not in processed_names}

    if weighted_only:
        print(f"\n{'='*60}")
        print(f"Processing {len(weighted_only)} weighted-only protein(s)...")
        print(f"{'='*60}\n")

        for name, w_data in weighted_only.items():
            weighted_seq = w_data['sequence']
            native_seq = w_data.get('native_sequence', '')
            native_len = len(native_seq) if native_seq else len(weighted_seq)

            print(f"[weighted-only] {name} (length {len(weighted_seq)})")

            crystal_ca = crystal_lookup.get(name)
            if crystal_ca is None:
                for lookup_key in crystal_lookup:
                    if lookup_key.startswith(name) or name.startswith(lookup_key):
                        crystal_ca = crystal_lookup[lookup_key]
                        print(f"  Matched crystal coords via partial key: {lookup_key}")
                        break

            if crystal_ca is None:
                print(f"  WARNING: No crystal coordinates found for {name}, skipping")
                continue

            print(f"  Crystal structure: {crystal_ca.shape[0]} residues")

            row = {
                'protein_name': name,
                'sequence_length': native_len,
                'source': 'weighted_only',
                'reference': 'crystal_structure',
            }

            if native_seq:
                print(f"  Folding native with ESMFold (baseline)...")
                native_metrics = fold_and_compare(native_seq, crystal_ca, esmfold)
                if native_metrics:
                    native_metrics['sequence_accuracy'] = 1.0
                    for key in METRIC_NAMES:
                        val = native_metrics.get(key)
                        if val is not None:
                            row[f'esmfold_native_{key}'] = val
                            collectors['esmfold_native'][key].append(val)

            print(f"  Folding weighted refined sequence...")
            weighted_metrics = fold_and_compare(weighted_seq, crystal_ca, esmfold)
            if weighted_metrics:
                weighted_metrics['sequence_accuracy'] = sequence_accuracy(weighted_seq, native_seq) if native_seq else 0.0
                for key in METRIC_NAMES:
                    val = weighted_metrics.get(key)
                    if val is not None:
                        row[f'weighted_refined_{key}'] = val
                        collectors['weighted_refined'][key].append(val)

            per_protein.append(row)
            print(f"  Done\n")

    if not per_protein:
        print("No proteins were successfully analyzed.")
        return

    # ═══════════════════════════════════════════════════════════════════════
    # Build aggregate stats
    # ═══════════════════════════════════════════════════════════════════════
    aggregate = {}
    for seq_type in ['esmfold_native', 'predicted', 'refined', 'mpnn_predicted', 'weighted_refined']:
        aggregate[seq_type] = {}
        for key in METRIC_NAMES:
            aggregate[seq_type][key] = compute_aggregate(collectors[seq_type][key])

    # ═══════════════════════════════════════════════════════════════════════
    # Print aggregate table
    # ═══════════════════════════════════════════════════════════════════════
    n = len(per_protein)
    active_types = [t for t in ['esmfold_native', 'predicted', 'refined', 'mpnn_predicted', 'weighted_refined'] if collectors[t]]

    print("=" * 100)
    print(f"AGGREGATE STATISTICS  ({n} proteins, reference: crystal structure)")
    print("=" * 100)

    TYPE_LABELS = {
        'esmfold_native': 'ESMFold Native',
        'predicted': 'Predicted',
        'refined': 'Refined',
        'mpnn_predicted': 'ProteinMPNN',
        'weighted_refined': 'Weighted Refined',
    }

    header = f"{'Metric':<22} {'Stat':<8}"
    for t in active_types:
        header += f" {TYPE_LABELS.get(t, t):>15}"
    if 'predicted' in active_types and 'refined' in active_types:
        header += f" {'Pred→Ref':>12}"
    print(header)
    print("-" * len(header))

    for key in METRIC_NAMES:
        for stat in ['mean', 'median', 'min', 'max', 'std']:
            label = METRIC_LABELS[key] if stat == 'mean' else ''
            line = f"{label:<22} {stat:<8}"
            for t in active_types:
                val = aggregate[t][key].get(stat)
                if val is not None:
                    if key in ('max_repeat',):
                        line += f" {val:>15.0f}"
                    else:
                        line += f" {val:>15.4f}"
                else:
                    line += f" {'N/A':>15}"

            if 'predicted' in active_types and 'refined' in active_types and stat == 'mean':
                pred_mean = aggregate['predicted'][key].get('mean')
                ref_mean = aggregate['refined'][key].get('mean')
                if pred_mean is not None and ref_mean is not None and key not in ('max_repeat',):
                    if key in HIGHER_IS_BETTER:
                        imp = ref_mean - pred_mean
                    else:
                        imp = pred_mean - ref_mean
                    sign = '+' if imp >= 0 else ''
                    line += f" {sign}{imp:>11.4f}"
                else:
                    line += f" {'':>12}"
            elif 'predicted' in active_types and 'refined' in active_types:
                line += f" {'':>12}"

            print(line)
        print()

    # ═══════════════════════════════════════════════════════════════════════
    # Per-protein detail table
    # ═══════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 100)
    print("PER-PROTEIN DETAIL")
    print("=" * 100)

    detail_header = f"{'Protein':<20} {'Len':>4} {'Type':<10} {'SeqAcc':>8} {'RMSD':>8} {'TM':>8} {'GDT':>8} {'pLDDT':>8} {'MeanErr':>8} {'MaxRep':>7} {'DivR':>7}"
    print(detail_header)
    print("-" * len(detail_header))

    for row in per_protein:
        name = row['protein_name'][:19]
        slen = row.get('sequence_length', 0)
        for seq_type in active_types:
            prefix = f'{seq_type}_'
            if f'{prefix}rmsd' not in row:
                continue

            def g(k, prefix=prefix):
                return row.get(f'{prefix}{k}', None)

            sa = f"{g('sequence_accuracy'):.4f}" if g('sequence_accuracy') is not None else 'N/A'
            rm = f"{g('rmsd'):.2f}" if g('rmsd') is not None else 'N/A'
            tm = f"{g('tm_score'):.3f}" if g('tm_score') is not None else 'N/A'
            gd = f"{g('gdt_ts'):.2f}" if g('gdt_ts') is not None else 'N/A'
            pl = f"{g('plddt'):.4f}" if g('plddt') is not None else 'N/A'
            me = f"{g('mean_distance_error'):.2f}" if g('mean_distance_error') is not None else 'N/A'
            mr = f"{g('max_repeat'):.0f}" if g('max_repeat') is not None else 'N/A'
            dr = f"{g('diversity_ratio'):.3f}" if g('diversity_ratio') is not None else 'N/A'

            print(f"{name:<20} {slen:>4} {seq_type:<10} {sa:>8} {rm:>8} {tm:>8} {gd:>8} {pl:>8} {me:>8} {mr:>7} {dr:>7}")
        print()

    # ═══════════════════════════════════════════════════════════════════════
    # Generate comparison graphs
    # ═══════════════════════════════════════════════════════════════════════
    plot_dir = output_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    _generate_comparison_plots(collectors, active_types, per_protein, plot_dir)

    # ═══════════════════════════════════════════════════════════════════════
    # Save
    # ═══════════════════════════════════════════════════════════════════════
    table_path = output_dir / "aggregate_stats.txt"
    with open(table_path, 'w') as f:
        f.write(f"AGGREGATE STATISTICS ({n} proteins, reference: crystal structure)\n")
        f.write(f"Source: {json_folder}\n")
        f.write(f"Crystal coords: {chunks_folder}\n\n")
        f.write(header + "\n")
        f.write("-" * len(header) + "\n")
        for key in METRIC_NAMES:
            for stat in ['mean', 'median', 'min', 'max', 'std']:
                label = METRIC_LABELS[key] if stat == 'mean' else ''
                line = f"{label:<22} {stat:<8}"
                for t in active_types:
                    val = aggregate[t][key].get(stat)
                    if val is not None:
                        if key in ('max_repeat',):
                            line += f" {val:>15.0f}"
                        else:
                            line += f" {val:>15.4f}"
                    else:
                        line += f" {'N/A':>15}"
                f.write(line + "\n")
            f.write("\n")
    print(f"Table saved to {table_path}")

    json_path = output_dir / "aggregate_stats.json"
    with open(json_path, 'w') as f:
        json.dump({
            'num_proteins': n,
            'source_folder': json_folder,
            'chunks_folder': chunks_folder,
            'reference': 'crystal_structure',
            'aggregate': aggregate,
            'per_protein': per_protein,
        }, f, indent=2, default=str)
    print(f"JSON saved to {json_path}")


if __name__ == "__main__":
    run_aggregate(json_folder, mpnn_json_folder, weighted_json_folder, chunks_folder, output_dir, device)