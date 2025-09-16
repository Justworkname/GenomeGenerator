import torch
import torch.nn.functional as F
from dataLoader import idx_to_aa, UNK_IDX, zero_start_coords

# -------------------------
# Convert token indices to one-hot
# -------------------------
def tokens_to_onehot(seq, num_classes=21):
    """
    Convert [B, L] token indices to one-hot encoding [B, L, num_classes].
    """
    B, L = seq.shape
    onehot = torch.zeros(B, L, num_classes, device=seq.device)
    onehot.scatter_(2, seq.unsqueeze(-1), 1)
    return onehot.float()

# -------------------------
# Generate sequences conditioned on coordinates
# -------------------------
@torch.no_grad()
def generate_sequences(model, cond_coords, noise_schedule, num_seqs=5, steps=100, temperature=1.0, top_k=None):
    """
    Generate sequences from coordinates using iterative denoising.
    cond_coords: [num_seqs_total, seq_len, 9]
    increase steps to increase model accuracy aat the cost of compute
    """
    model.eval()
    device = next(model.parameters()).device
    generated = []

    # Take first num_seqs sequences from cond_coords
    batch_coords = cond_coords[:num_seqs].to(device)
    batch_coords = zero_start_coords(batch_coords)  # set first residue at origin

    B, L, _ = batch_coords.shape

    # Initialize sequences with UNK tokens
    seq = torch.full((B, L), UNK_IDX, dtype=torch.long, device=device)

    # Mask valid positions (positions with any real coordinates)
    valid_mask = (batch_coords.abs().sum(dim=-1) > 0).long()

    # Use final timestep for generation
    T = noise_schedule.timesteps
    t_gen = torch.full((B,), T - 1, device=device, dtype=torch.long)

    for _ in range(steps):
        x_onehot = tokens_to_onehot(seq, num_classes=21)
        logits = model(x_onehot, batch_coords, t=t_gen) / max(1e-8, temperature)

        # Optional top-k filtering
        if top_k is not None:
            top_k_val = min(top_k, logits.size(-1))
            values, _ = torch.topk(logits, k=top_k_val, dim=-1)
            kth = values[..., -1, None]
            logits = torch.where(logits < kth, torch.full_like(logits, float("-inf")), logits)

        probs = F.softmax(logits, dim=-1)
        seq = torch.argmax(probs, dim=-1)

        # Mask out invalid positions
        seq = seq * valid_mask + UNK_IDX * (1 - valid_mask)

    # Convert to amino acid sequences
    for i in range(B):
        seq_np = seq[i].cpu().numpy()
        aa_seq = [idx_to_aa.get(int(idx), "UNK") for idx in seq_np]
        generated.append(aa_seq)

    return generated

# -------------------------
# Evaluation
# -------------------------
def evaluate(model, dataloader, noise_schedule, num_batches=10, steps=100, top_k=None, device=None):
    """
    Evaluate model by generating sequences conditioned on coordinates
    and computing per-residue accuracy against ground-truth sequences.
    """
    device = device or next(model.parameters()).device
    model.eval()
    accuracies = []

    batch_iter = iter(dataloader)  # infinite generator

    for _ in range(num_batches):
        x_tokens, cond_coords = next(batch_iter)
        x_tokens, cond_coords = x_tokens.to(device), cond_coords.to(device)

        # Generate predicted sequences
        generated_seqs = generate_sequences(
            model, cond_coords, noise_schedule,
            num_seqs=x_tokens.size(0), steps=steps, top_k=top_k
        )

        # Compare predicted sequences to ground truth
        for i, gen_seq in enumerate(generated_seqs):
            true_seq = [idx_to_aa.get(int(idx), "UNK") for idx in x_tokens[i].cpu().numpy()]
            mask = [aa != "UNK" for aa in true_seq]
            if sum(mask) == 0:
                continue
            correct = sum(1 for t, g, m in zip(true_seq, gen_seq, mask) if m and t == g)
            accuracies.append(correct / sum(mask))

    avg_accuracy = sum(accuracies) / len(accuracies) if accuracies else 0.0
    print(f"Average accuracy over {len(accuracies)} sequences: {avg_accuracy:.4f}")
    return avg_accuracy
