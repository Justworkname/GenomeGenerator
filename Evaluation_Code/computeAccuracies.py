'''
Summary of code:
This file contains all structural and sequence accuracy metrics used during evaluation.

Functions:
- compute_per_residue_accuracy: per-residue and per-amino-acid sequence accuracy
- analyze_sequence_quality: checks for repeated amino acids and diversity
- compute_rmsd_after_alignment: RMSD after Kabsch superposition
- compute_tm_score: TM-score (fold similarity)
- compute_gdt_ts: GDT-TS (fraction of residues under distance cutoffs)
- compute_per_residue_relative_errors: displacement-based per-residue errors
'''

import torch
import numpy as np
from Model_code.dataLoader2 import idx_to_aa

# ═══════════════════════════════════════════════════════════════════════════
# Kabsch alignment (shared by all structural metrics)
# ═══════════════════════════════════════════════════════════════════════════

def _kabsch_align(pred, true):
    
    H = torch.matmul(pred.T, true)
    U, S, Vt = torch.linalg.svd(H)
    d = torch.det(torch.matmul(Vt.T, U.T))
    Vt[-1, :] *= torch.sign(d)
    R = torch.matmul(Vt.T, U.T)
    return torch.matmul(pred, R)


def _align_and_get_distances(pred, true):
    
    pred_centered = pred - pred.mean(dim=0, keepdim=True)
    true_centered = true - true.mean(dim=0, keepdim=True)
    pred_aligned = _kabsch_align(pred_centered, true_centered)
    return torch.norm(pred_aligned - true_centered, dim=-1)


# ═══════════════════════════════════════════════════════════════════════════
# Sequence metrics
# ═══════════════════════════════════════════════════════════════════════════

def compute_per_residue_accuracy(pred_tokens, true_tokens, mask):
    
    valid_mask = mask.bool()
    pred_valid = pred_tokens[valid_mask]
    true_valid = true_tokens[valid_mask]
    
    correct = (pred_valid == true_valid).float()
    accuracy = correct.mean().item()
    
    per_aa_accuracy = {}
    for aa_idx in range(21):
        aa_positions = (true_valid == aa_idx)
        if aa_positions.sum() > 0:
            aa_name = idx_to_aa.get(aa_idx, 'UNK')
            per_aa_accuracy[aa_name] = correct[aa_positions].mean().item()
    
    return accuracy, per_aa_accuracy


def analyze_sequence_quality(pred_seq):
    
    if len(pred_seq) == 0:
        return {'max_repeat': 0, 'diversity_ratio': 0.0}
    
    max_repeat = 1
    current_repeat = 1
    for i in range(1, len(pred_seq)):
        if pred_seq[i] == pred_seq[i-1]:
            current_repeat += 1
            max_repeat = max(max_repeat, current_repeat)
        else:
            current_repeat = 1
    
    return {
        'max_repeat': max_repeat,
        'diversity_ratio': len(set(pred_seq)) / len(pred_seq),
    }


# ═══════════════════════════════════════════════════════════════════════════
# Structural metrics
# ═══════════════════════════════════════════════════════════════════════════

def compute_rmsd_after_alignment(coords_pred, coords_true, mask):

    B = coords_pred.shape[0]
    rmsds = []
    
    for b in range(B):
        valid = mask[b].bool()
        pred = coords_pred[b, valid]
        true = coords_true[b, valid]
        
        if len(pred) < 3:
            rmsds.append(float('inf'))
            continue
        
        distances = _align_and_get_distances(pred, true)
        rmsds.append(torch.sqrt((distances**2).mean()).item())
    
    return torch.tensor(rmsds, device=coords_pred.device)


def compute_tm_score(coords_pred, coords_true, mask):

    B = coords_pred.shape[0]
    tm_scores = []
    
    for b in range(B):
        valid = mask[b].bool()
        pred = coords_pred[b, valid]
        true = coords_true[b, valid]
        
        if len(pred) < 3:
            tm_scores.append(0.0)
            continue
        
        L_target = len(pred)
        d0 = 1.24 * (L_target - 15)**(1/3) - 1.8 if L_target > 15 else 0.5
        
        distances = _align_and_get_distances(pred, true)
        tm = (1 / (1 + (distances / d0)**2)).sum() / L_target
        tm_scores.append(tm.item())
    
    return torch.tensor(tm_scores, device=coords_pred.device)


def compute_gdt_ts(coords_pred, coords_true, mask, thresholds=[1.0, 2.0, 4.0, 8.0]):
    B = coords_pred.shape[0]
    gdt_scores = []
    
    for b in range(B):
        valid = mask[b].bool()
        pred = coords_pred[b, valid]
        true = coords_true[b, valid]
        
        if len(pred) < 3:
            gdt_scores.append(0.0)
            continue
        
        distances = _align_and_get_distances(pred, true)
        fractions = [(distances < t).float().mean().item() for t in thresholds]
        gdt_scores.append(100 * np.mean(fractions))
    
    return torch.tensor(gdt_scores, device=coords_pred.device)


def compute_per_residue_relative_errors(coords_pred, coords_true, mask):
    B, L, _ = coords_pred.shape
    device = coords_pred.device

    per_residue_errors = torch.full((B, L), float('inf'), device=device)
    mean_errors = []
    median_errors = []

    for b in range(B):
        valid = mask[b].bool()
        pred = coords_pred[b, valid]
        true = coords_true[b, valid]

        if len(pred) < 3:
            mean_errors.append(float('inf'))
            median_errors.append(float('inf'))
            continue

        # Center
        pred_c = pred - pred.mean(dim=0, keepdim=True)
        true_c = true - true.mean(dim=0, keepdim=True)

        # Kabsch on CPU for numerical stability
        H = (pred_c.T @ true_c).float().cpu()
        U, S, Vt = torch.linalg.svd(H)
        d = torch.linalg.det(Vt.T @ U.T).item()
        sign_matrix = torch.diag(torch.tensor([1.0, 1.0, d], dtype=torch.float32))
        R = (Vt.T @ sign_matrix @ U.T).to(device)
        pred_aligned = pred_c @ R.T

        errors = torch.norm(pred_aligned - true_c, dim=-1)  # [num_valid]

        valid_indices = torch.where(valid)[0]
        per_residue_errors[b, valid_indices] = errors
        mean_errors.append(errors.mean().item())
        median_errors.append(errors.median().item())

    return (per_residue_errors,
            torch.tensor(mean_errors, device=device),
            torch.tensor(median_errors, device=device))