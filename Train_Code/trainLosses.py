import torch
import torch.nn.functional as F
import torch.utils.checkpoint as checkpoint
from Model_code.dataLoader2 import UNK_IDX

GNN_TO_ESM_IDS = [
        0,   # ALA → A (ESMFold id 0)
        4,   # CYS → C (ESMFold id 4)
        3,   # ASP → D (ESMFold id 3)
        6,   # GLU → E (ESMFold id 6)
        13,  # PHE → F (ESMFold id 13)
        7,   # GLY → G (ESMFold id 7)
        8,   # HIS → H (ESMFold id 8)
        9,   # ILE → I (ESMFold id 9)
        11,  # LYS → K (ESMFold id 11)
        10,  # LEU → L (ESMFold id 10)
        12,  # MET → M (ESMFold id 12)
        2,   # ASN → N (ESMFold id 2)
        14,  # PRO → P (ESMFold id 14)
        5,   # GLN → Q (ESMFold id 5)
        1,   # ARG → R (ESMFold id 1)
        15,  # SER → S (ESMFold id 15)
        16,  # THR → T (ESMFold id 16)
        19,  # VAL → V (ESMFold id 19)
        17,  # TRP → W (ESMFold id 17)
        18,  # TYR → Y (ESMFold id 18)
        20,  # UNK → X (ESMFold id 20)
    ]


def label_smoothing_loss(log_probs, targets, mask, smoothing=0.1):
    V = log_probs.size(-1)
    smooth_value = smoothing / (V - 1)
    true_dist = torch.full_like(log_probs, smooth_value)
    true_dist.scatter_(2, targets.unsqueeze(-1), 1.0 - smoothing)
    loss = (-true_dist * log_probs).sum(dim=-1)
    return (loss * mask).sum() / (mask.sum() + 1e-8)


def repetition_penalty_loss(log_probs, mask, window_size=3, penalty_strength=1.0):
    probs = torch.exp(log_probs)
    device = log_probs.device
    total_penalty = torch.tensor(0.0, device=device)
    num_windows = 0
    for offset in range(1, window_size):
        probs_shifted = torch.roll(probs, shifts=-offset, dims=1)
        same_aa_prob = (probs * probs_shifted).sum(dim=-1)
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
    ca_coords = coords[:, :, 1, :]
    B, L, _ = ca_coords.shape
    dists = torch.cdist(ca_coords, ca_coords)
    contacts = (dists < cutoff).float()
    mask_2d = mask.unsqueeze(2) * mask.unsqueeze(1)
    eye = torch.eye(L, device=device).unsqueeze(0).expand(B, -1, -1)
    contacts = contacts * mask_2d * (1 - eye)
    probs = torch.exp(log_probs)
    exp_hydro = torch.matmul(probs, _get_hydrophobicity(device))
    pred_contacts = exp_hydro.unsqueeze(2) * exp_hydro.unsqueeze(1)
    loss = F.mse_loss(pred_contacts, contacts, reduction='none')
    return (loss * mask_2d).sum() / (mask_2d.sum() + 1e-8)


def _get_hydrophobicity(device):
    raw = torch.tensor([
        1.8, 2.5, -3.5, -3.5, 2.8,
       -0.4, -3.2,  4.5, -3.9,  3.8,
        1.9, -3.5, -1.6, -3.5, -4.5,
       -0.8, -0.7,  4.2, -0.9, -1.3,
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


# ─────────────────────────────────────────────────────────────────────────────
# Gumbel-Softmax ESMFold loss  (run every N steps — expensive, and now actually
# differentiable: gradients flow from the RMSD back into the GNN's log_probs.
# ESMFold's own weights never get gradients or updates — requires_grad=False
# is set once in esmfold_predictor.__init__ — but its activations must stay
# in the autograd graph for this loss to teach the GNN anything.)
#
# How it works:
#   1. log_probs (B, L, 21) from the GNN decoder
#   2. Add Gumbel noise → softmax → soft one-hot ŷ (kept in the graph)
#   3. Project ŷ into ESMFold's fp16 token embedding space (GPU)
#   4. Run ESMFold forward (gradient-checkpointed) to get predicted Cα coords
#   5. Kabsch-align predicted vs reference coords → per-residue RMSD
#   6. Hard-residue-weighted RMSD is the loss; backprop flows all the way
#      back through ESMFold's activations into the GNN
# ─────────────────────────────────────────────────────────────────────────────

def get_esmfold_reference_coords(true_tokens, mask, esmfold_model, device):
    """
    Run ESMFold on the true sequences to get reference coordinates.
    Runs in fp16 on GPU. All sequences in the batch are processed together.

    Returns:
        ref_coords: (B, L, 4, 3) float32 on device
    """
    B, L = true_tokens.shape
    ref_coords = torch.zeros(B, L, 4, 3, device=device, dtype=torch.float32)

    with torch.no_grad():
        for b in range(B):
            valid_len = int(mask[b].sum().item())
            if valid_len < 3:
                continue

            # Convert GNN tokens → ESMFold token IDs
            gnn_tokens = true_tokens[b, :valid_len].cpu().tolist()
            esm_token_ids = torch.tensor(
                [GNN_TO_ESM_IDS[t] if t < len(GNN_TO_ESM_IDS) else 24
                 for t in gnn_tokens],
                dtype=torch.long, device=device
            )

            cls_id = torch.tensor([0], device=device)
            eos_id = torch.tensor([2], device=device)
            input_ids = torch.cat([cls_id, esm_token_ids, eos_id]).unsqueeze(0)
            attn_mask = torch.ones_like(input_ids)

            try:
                with torch.autocast(device_type=device.type, dtype=torch.float16):
                    output = esmfold_model(
                        input_ids=input_ids,
                        attention_mask=attn_mask,
                    )

                positions = output["positions"]
                if positions.ndim == 5:
                    positions = positions[-1]   # final recycle: (1, L, num_atoms, 3)

                out_len = positions.shape[1]
                copy_len = min(out_len, valid_len, L)
                num_atoms = min(positions.shape[2], 4)
                ref_coords[b, :copy_len, :num_atoms, :] = positions[0, :copy_len, :num_atoms, :].float()

            except Exception as e:
                print(f"  ESMFold reference prediction failed for sequence {b}: {e}")
                continue

    return ref_coords   # (B, L, 4, 3) float32


def gumbel_esmfold_loss(log_probs, true_coords, mask, esmfold_model,
                        tau=1.0, hard_mining_beta=2.0,
                        use_esmfold_reference=False, true_tokens=None,
                        use_checkpoint=True):
    """
    Differentiable structural loss via Gumbel-Softmax + ESMFold (GPU fp16).

    Args:
        log_probs:          (B, L, 21)   — GNN decoder output (log probabilities, float32)
        true_coords:        (B, L, 4, 3) — crystal / ESMFold reference coordinates
        mask:               (B, L)       — 1 for valid residues, 0 for padding
        esmfold_model:      EsmForProteinFolding in fp16 on GPU
        tau:                Gumbel-Softmax temperature
        hard_mining_beta:   exponent for hard residue upweighting
        use_esmfold_reference: if True, recompute reference coords from true_tokens via ESMFold
        true_tokens:        (B, L) required when use_esmfold_reference=True
        use_checkpoint:     if True, gradient-checkpoint the ESMFold trunk()
                             forward pass to control memory now that it's
                             part of the backward graph. The ESM-2 encoder
                             checkpoints itself internally, per layer (see
                             esmfoldWrapper.py) — no separate flag needed
                             for it, and it must not be wrapped in another
                             outer checkpoint here (see note below).

    Returns:
        loss:               scalar RMSD (float32)
        per_residue_rmsd:   (B, L) float32 — per-residue RMSD, 0 for padded positions
    """
    device = log_probs.device
    B, L, V = log_probs.shape

    # ── Optional: recompute reference coords from true sequences ─────────────
    if use_esmfold_reference:
        assert true_tokens is not None, "true_tokens required when use_esmfold_reference=True"
        print("  Computing ESMFold reference coords for true sequences...")
        true_coords = get_esmfold_reference_coords(true_tokens, mask, esmfold_model, device)

    # ── Step 1: Gumbel-Softmax → soft one-hot (float32 on GPU) ───────────────
    u = torch.zeros_like(log_probs).uniform_().clamp(1e-8, 1 - 1e-8)
    gumbel_noise = -torch.log(-torch.log(u))
    soft_onehot = F.softmax((log_probs + gumbel_noise) / tau, dim=-1)  # (B, L, 21) float32

    # ── Step 2: Crop to valid length — saves O(L²) attention compute ─────────
    max_valid_len = int(mask.sum(dim=1).max().item())
    soft_onehot = soft_onehot[:, :max_valid_len, :]     # (B, T, 21)
    mask_crop   = mask[:, :max_valid_len]               # (B, T)
    true_coords_crop = true_coords[:, :max_valid_len]   # (B, T, 4, 3)
    T = max_valid_len

    # ── Step 3: Project into ESMFold's fp16 token embedding space ────────────
    # NOTE: no .detach() here — this is the whole point of the Gumbel-Softmax
    # trick. Detaching soft_onehot silently turns this entire loss into a dead
    # branch: it still costs a full ESMFold forward, but contributes zero
    # gradient to the GNN.
    esm_embed = esmfold_model.esm.embeddings.word_embeddings.weight  # (esm_vocab, esm_dim) fp16
    esm_vocab_size, esm_dim = esm_embed.shape

    mapping = torch.zeros(V, esm_vocab_size, device=device, dtype=torch.float16)
    for gnn_idx, esm_idx in enumerate(GNN_TO_ESM_IDS):
        if esm_idx < esm_vocab_size:
            mapping[gnn_idx, esm_idx] = 1.0

    soft_onehot_fp16 = soft_onehot.half()          # kept in graph — no detach
    soft_esm_vocab   = soft_onehot_fp16 @ mapping           # (B, T, esm_vocab)
    soft_embeddings  = soft_esm_vocab @ esm_embed            # (B, T, esm_dim) fp16

    # ── Step 4: Add CLS/EOS and run ESMFold encoder ──────────────────────────
    cls_embed = esm_embed[0:1, :].unsqueeze(0).expand(B, -1, -1)   # (B, 1, esm_dim)
    eos_embed = esm_embed[2:3, :].unsqueeze(0).expand(B, -1, -1)   # (B, 1, esm_dim)
    full_embeddings = torch.cat([cls_embed, soft_embeddings, eos_embed], dim=1)  # (B, T+2, esm_dim)
    attn_mask = torch.ones(B, T + 2, dtype=torch.long, device=device)

    # NOTE: no torch.no_grad() here. esmfold_model's own parameters already
    # have requires_grad=False, so nothing about its weights gets a gradient
    # or gets updated — but activations must stay in the graph so RMSD can
    # backprop into the GNN's log_probs.
    #
    # NOTE: no outer checkpoint.checkpoint() around this call anymore. The
    # ESM-2 encoder now does its own real per-layer checkpointing internally
    # (see esmfoldWrapper.py's monkeypatched EsmEncoder.forward) — wrapping
    # this whole call in a second, outer checkpoint nested it inside itself,
    # which triggered a torch._dynamo/checkpoint interaction that corrupted
    # head_mask across the checkpoint boundary ("only integer tensors of a
    # single element can be converted to an index" inside eager_attention_
    # forward's `attn_weights * head_mask`). The inner per-layer
    # checkpointing already gives strictly better memory savings than this
    # outer wrap did, so removing it is a pure improvement, not a tradeoff.
    with torch.autocast(device_type=device.type, dtype=torch.float16):
        esm_output = esmfold_model.esm(
            input_ids=None,
            attention_mask=attn_mask,
            inputs_embeds=full_embeddings,
        )
    sequence_repr = esm_output.last_hidden_state[:, 1:-1, :]  # (B, T, esm_dim) fp16

    # Combine ESM layers → sequence features
    num_layers = esmfold_model.esm_s_combine.shape[0]
    s = sequence_repr.float().unsqueeze(2).expand(-1, -1, num_layers, -1)  # (B, T, num_layers, esm_dim)
    esm_s = (esmfold_model.esm_s_combine.float().softmax(0)
             .unsqueeze(0).unsqueeze(0).unsqueeze(-1) * s).sum(2)          # (B, T, esm_dim)
    seq_feats = esmfold_model.esm_s_mlp(esm_s.half()).float()              # (B, T, c_s) float32

    # Trunk — predicts 3D structure
    c_z = esmfold_model.config.esmfold_config.trunk.pairwise_state_dim
    pair_feats = torch.zeros(B, T, T, c_z, device=device, dtype=torch.float32)
    true_aa = torch.full((B, T), 5, dtype=torch.long, device=device)
    residx     = torch.arange(T, device=device).unsqueeze(0).expand(B, -1)
    mask_f     = mask_crop.float()

    # no_recycles=0 -> exactly 1 pass through the trunk (with gradients).
    # Passing None (the original default) falls back to
    # esmfold_model.config.max_recycles, which for facebook/esmfold_v1 is 4 —
    # i.e. 4x the trunk's forward compute/memory per call for refinement
    # passes that training doesn't need (only the *last* recycle even keeps
    # gradients internally; the rest run under their own no_grad()).
    if use_checkpoint:
        trunk_output = checkpoint.checkpoint(
            esmfold_model.trunk, seq_feats, pair_feats, true_aa, residx, mask_f, 0,
            use_reentrant=False,
        )
    else:
        trunk_output = esmfold_model.trunk(
            seq_feats, pair_feats, true_aa, residx, mask_f, 0,
        )

    # ── Step 5: Extract predicted Cα coords ──────────────────────────────────
    pred_coords = trunk_output["positions"]
    if pred_coords.ndim == 5:
        pred_coords = pred_coords[-1]   # final recycle: (B, T, num_atoms, 3)

    pred_ca = pred_coords[:, :, 1, :].float()           # (B, T, 3)
    true_ca = true_coords_crop[:, :, 1, :].float()      # (B, T, 3)

    # ── Step 6: Kabsch-align and compute hard-residue-weighted RMSD ──────────
    loss, per_residue_rmsd_crop = _kabsch_rmsd_loss(
        pred_ca, true_ca, mask_crop, hard_mining_beta=hard_mining_beta
    )

    # Pad per_residue_rmsd back to original length L for the training loop
    per_residue_rmsd = torch.zeros(B, L, device=device, dtype=torch.float32)
    per_residue_rmsd[:, :T] = per_residue_rmsd_crop

    return loss, per_residue_rmsd


def _kabsch_rmsd_loss(pred_ca, true_ca, mask, hard_mining_beta=2.0):
    """
    Kabsch-aligned RMSD with hard residue mining.

    Returns:
        loss:               scalar — hard-residue-weighted mean RMSD
        per_residue_rmsd:   (B, L) — per-residue RMSD (0 for padded positions)
    """
    device = pred_ca.device
    B, L, _ = pred_ca.shape

    pred_ca = pred_ca.float()
    true_ca = true_ca.float()
    mask    = mask.float()

    per_residue_rmsd = torch.zeros(B, L, device=device, dtype=torch.float32)
    total_loss  = torch.tensor(0.0, device=device, dtype=torch.float32)
    valid_count = 0

    for b in range(B):
        valid = mask[b] > 0
        if valid.sum() < 3:
            continue

        p = pred_ca[b, valid]
        t = true_ca[b, valid]

        if not torch.isfinite(p).all() or not torch.isfinite(t).all():
            continue

        # Kabsch alignment
        p_c = p - p.mean(dim=0, keepdim=True)
        t_c = t - t.mean(dim=0, keepdim=True)

        H           = (p_c.T @ t_c).float().cpu()
        U, S, Vt    = torch.linalg.svd(H)
        d           = torch.linalg.det(Vt.T @ U.T).float()
        sign_matrix = torch.diag(torch.tensor([1.0, 1.0, d.item()], dtype=torch.float32))
        R           = (Vt.T @ sign_matrix @ U.T).to(device)
        p_aligned   = p_c @ R.T

        per_res_sq  = ((p_aligned - t_c) ** 2).sum(dim=-1)
        per_res_err = torch.sqrt(per_res_sq + 1e-8)

        per_residue_rmsd[b, valid] = per_res_err.detach()

        # Hard residue mining — upweight high-error residues
        weights = per_res_err.detach().pow(hard_mining_beta)
        weights = weights / (weights.sum() + 1e-8)
        weighted_loss = (weights * per_res_err).sum() / 10.0

        total_loss  = total_loss + weighted_loss
        valid_count += 1

    if valid_count == 0:
        return torch.tensor(0.0, device=device, dtype=torch.float32), per_residue_rmsd

    return total_loss / valid_count, per_residue_rmsd