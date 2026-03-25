import torch
import torch.nn.functional as F
from Model_code.dataLoader2 import UNK_IDX

# Lots of loss calculations

def label_smoothing_loss(log_probs, targets, mask, smoothing=0.1):
    V = log_probs.size(-1)
    smooth_value = smoothing / (V - 1)

    true_dist = torch.full_like(log_probs, smooth_value)
    true_dist.scatter_(2, targets.unsqueeze(-1), 1.0 - smoothing)

    loss = (-true_dist * log_probs).sum(dim=-1)  # [B, L]
    return (loss * mask).sum() / (mask.sum() + 1e-8)


def repetition_penalty_loss(log_probs, mask, window_size=3, penalty_strength=1.0):
    probs = torch.exp(log_probs)  # [B, L, 21]
    device = log_probs.device

    total_penalty = torch.tensor(0.0, device=device)
    num_windows = 0

    for offset in range(1, window_size):
        probs_shifted = torch.roll(probs, shifts=-offset, dims=1)
        same_aa_prob = (probs * probs_shifted).sum(dim=-1)  # [B, L]

        valid_mask = mask.clone()
        valid_mask[:, -offset:] = 0

        total_penalty = total_penalty + (same_aa_prob * valid_mask).sum()
        num_windows += valid_mask.sum()

    if num_windows > 0:
        return penalty_strength * total_penalty / (num_windows + 1e-8)
    return torch.tensor(0.0, device=device)


def diversity_penalty_loss(log_probs, mask, min_unique_ratio=0.15):
    B = log_probs.size(0)
    device = log_probs.device
    pred_aa = torch.argmax(log_probs, dim=-1)

    total_loss = torch.tensor(0.0, device=device)
    for b in range(B):
        valid = mask[b] > 0
        if valid.sum() == 0:
            continue
        seq_aa = pred_aa[b, valid]
        unique_aa = torch.unique(seq_aa[seq_aa != UNK_IDX])
        diversity = len(unique_aa) / (len(seq_aa) + 1e-8)
        if diversity < min_unique_ratio:
            total_loss = total_loss + (min_unique_ratio - diversity) ** 2

    return total_loss / B if B > 0 else torch.tensor(0.0, device=device)

def contact_map_loss(log_probs, coords, mask, cutoff=8.0):
    device = log_probs.device
    ca_coords = coords[:, :, 1, :]  # [B, L, 3]
    B, L, _ = ca_coords.shape

    dists = torch.cdist(ca_coords, ca_coords)  # [B, L, L]
    contacts = (dists < cutoff).float()

    mask_2d = mask.unsqueeze(2) * mask.unsqueeze(1)
    eye = torch.eye(L, device=device).unsqueeze(0).expand(B, -1, -1)
    contacts = contacts * mask_2d * (1 - eye)

    probs = torch.exp(log_probs)
    exp_hydro = torch.matmul(probs, _get_hydrophobicity(device))
    pred_contacts = exp_hydro.unsqueeze(2) * exp_hydro.unsqueeze(1)

    loss = F.mse_loss(pred_contacts, contacts, reduction='none')
    return (loss * mask_2d).sum() / (mask_2d.sum() + 1e-8)

# ALA, CYS, ASP, GLU, PHE
# GLY, HIS, ILE, LYS, LEU
# MET, ASN, PRO, GLN, ARG
# SER, THR, VAL, TRP, TYR
# UNK

def _get_hydrophobicity(device):
    raw = torch.tensor([
        1.8, 2.5, -3.5, -3.5, 2.8,
        -0.4, -3.2, 4.5, -3.9, 3.8,
        1.9, -3.5, -1.6, -3.5, -4.5,
        -0.8, -0.7, 4.2, -0.9, -1.3,
        0.0
    ], device=device)
    return (raw + 4.5) / 9.0


def _get_helix_propensity(device):
    return torch.tensor([
        1.42, 0.70, 1.01, 1.51, 1.13,
        0.57, 1.00, 1.08, 1.16, 1.21,
        1.45, 0.67, 0.57, 1.11, 0.70,
        0.77, 0.83, 1.06, 1.08, 0.69,
        1.00
    ], device=device) / 1.45


def _get_sheet_propensity(device):
    return torch.tensor([
        0.83, 1.19, 0.54, 0.37, 1.38,
        0.75, 0.87, 1.60, 0.74, 1.30,
        1.05, 0.89, 0.55, 1.10, 0.93,
        0.75, 1.19, 1.70, 1.37, 1.47,
        1.00
    ], device=device) / 1.70

# Structure loss

def structural_loss_from_coords(log_probs, true_coords, mask):
    
    device = log_probs.device
    probs = torch.exp(log_probs)

    exp_helix = torch.matmul(probs, _get_helix_propensity(device))
    exp_sheet = torch.matmul(probs, _get_sheet_propensity(device))
    exp_hydro = torch.matmul(probs, _get_hydrophobicity(device))

    ca_coords = true_coords[:, :, 1, :]
    B, L, _ = ca_coords.shape

    curvature = torch.zeros(B, L, device=device)
    if L > 2:
        v1 = ca_coords[:, 1:-1, :] - ca_coords[:, :-2, :]
        v2 = ca_coords[:, 2:, :] - ca_coords[:, 1:-1, :]
        cos_angle = (F.normalize(v1, dim=-1) * F.normalize(v2, dim=-1)).sum(dim=-1)
        curvature[:, 1:-1] = 1.0 - cos_angle

    compactness = torch.zeros(B, L, device=device)
    for i in range(L):
        dists = torch.norm(ca_coords - ca_coords[:, i:i+1, :], dim=-1)
        nearby = (dists < 10.0) & (dists > 0.1)
        compactness[:, i] = nearby.float().sum(dim=-1) / L

    losses = []

    turn_pos = (curvature > 0.3).float() * mask
    if turn_pos.sum() > 0:
        losses.append(((exp_helix + exp_sheet) * turn_pos).sum() / (turn_pos.sum() + 1e-8))

    straight_pos = (curvature < 0.1).float() * mask
    if straight_pos.sum() > 0:
        losses.append(((1.0 - exp_helix - exp_sheet) * straight_pos).sum() / (straight_pos.sum() + 1e-8))

    buried_pos = (compactness > 0.15).float() * mask
    if buried_pos.sum() > 0:
        losses.append(((1.0 - exp_hydro) * buried_pos).sum() / (buried_pos.sum() + 1e-8))

    exposed_pos = (compactness < 0.08).float() * mask
    if exposed_pos.sum() > 0:
        losses.append((exp_hydro * exposed_pos).sum() / (exposed_pos.sum() + 1e-8))

    return sum(losses) / len(losses) if losses else torch.tensor(0.0, device=device)