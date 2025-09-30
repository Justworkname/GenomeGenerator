import torch
import torch.nn.functional as F
from dataLoader import idx_to_aa, UNK_IDX, aa_to_idx

# -------------------------
# Convert token indices to one-hot
# -------------------------
def tokens_to_onehot(seq, num_classes=21):
    B, L = seq.shape
    onehot = torch.zeros(B, L, num_classes, device=seq.device)
    onehot.scatter_(2, seq.unsqueeze(-1), 1)
    return onehot.float()


# -------------------------
# Generate a single sequence conditioned on features (feats)
# -------------------------
@torch.no_grad()
def generate_sequence(model, feat, x_token=None, seed_n=3, temperature=1.0, top_k=None, return_logits=False):
    """
    Generate a single sequence from feats.
    The first `seed_n` residues are fixed to ground truth if x_token is provided.
    """
    model.eval()
    device = next(model.parameters()).device
    L = feat.shape[0]

    # Initialize input sequence
    seq_init = torch.full((1, L), UNK_IDX, dtype=torch.long, device=device)

    # Seed first `seed_n` residues with ground truth if provided
    if x_token is not None:
        seq_init[:, :seed_n] = x_token[:seed_n].unsqueeze(0)

    # Convert to one-hot
    x_onehot = tokens_to_onehot(seq_init, num_classes=21)

    # Forward pass
    logits = model(x_onehot, feat.unsqueeze(0)) / max(1e-8, temperature)

    # Optional top-k filtering
    if top_k is not None:
        top_k_val = min(top_k, logits.size(-1))
        values, _ = torch.topk(logits, k=top_k_val, dim=-1)
        kth = values[..., -1, None]
        logits = torch.where(logits < kth, torch.full_like(logits, float("-inf")), logits)

    # Sample most likely token
    probs = F.softmax(logits, dim=-1)
    seq = torch.argmax(probs, dim=-1).squeeze(0)

    # Overwrite first `seed_n` residues with ground truth
    if x_token is not None:
        seq[:seed_n] = x_token[:seed_n]

    # Convert to amino acids
    seq_np = seq.cpu().numpy()
    aa_seq = [idx_to_aa.get(int(idx), "UNK") for idx in seq_np]

    if return_logits:
        return aa_seq, logits.squeeze(0)
    return aa_seq


# -------------------------
# Evaluation
# -------------------------
def evaluate(model, dataloader, num_batches=10, seed_n=3, top_k=None, device=None):
    """
    Evaluate model by generating sequences conditioned on feats
    and computing per-residue accuracy against ground-truth sequences.
    """
    device = device or next(model.parameters()).device
    model.eval()
    accuracies = []
    batch_iter = iter(dataloader)
    printed = False

    for _ in range(num_batches):
        # unpack all three values (mask is currently unused here)
        x_tokens, feats, mask = next(batch_iter)
        x_tokens, feats, mask = x_tokens.to(device), feats.to(device), mask.to(device)

        for i in range(x_tokens.size(0)):
            feat_i = feats[i]
            x_token_i = x_tokens[i]
            mask_i = mask[i]

            gen_seq, logits_i = generate_sequence(
                model,
                feat_i,
                x_token=x_token_i,
                seed_n=seed_n,
                top_k=top_k,
                return_logits=True
            )

            # Compare predicted sequences to ground truth
            gen_idx = torch.tensor([aa_to_idx.get(aa, UNK_IDX) for aa in gen_seq], device=device)
            true_idx = x_token_i
            # respect mask (only compute accuracy on valid positions)
            valid_mask = (true_idx != UNK_IDX) & (mask_i == 1)
            if valid_mask.sum() == 0:
                continue
            correct = (gen_idx[valid_mask] == true_idx[valid_mask]).sum().item()
            accuracy = correct / valid_mask.sum().item()
            accuracies.append(accuracy)

            if not printed:
                print(f"\n=== Sequence {i+1} ===")
                print("Predicted sequence (first 50 residues):")
                print(" ".join(gen_seq[:50]))
                print("\nGround-truth sequence (first 50 residues):")
                true_seq_aa = [idx_to_aa.get(int(idx), "UNK") for idx in true_idx]
                print(" ".join(true_seq_aa[:50]))
                print("\nFeats (first 10 residues):")
                print(feat_i[:10])
                print("\nLogits for first 10 residues (top 5 tokens):")
                topk_values, topk_indices = torch.topk(logits_i[:10], 5, dim=-1)
                for j in range(10):
                    print(f"Residue {j+1}:")
                    for val, idx in zip(topk_values[j], topk_indices[j]):
                        print(f"  {idx_to_aa.get(int(idx), 'UNK')}: {val.item():.4f}")
                printed = True

    avg_accuracy = sum(accuracies) / len(accuracies) if accuracies else 0.0
    print(f"Average accuracy over {len(accuracies)} sequences: {avg_accuracy:.4f}")
    return avg_accuracy

def evaluate_chain(model, dataloader, num_batches=10, seed_n=3, num_passes=3, device=None):
    """
    Chain-style evaluation with multiple passes.
    - Seed the first `seed_n` residues
    - Loop over positions sequentially, feeding predictions back
    - Repeat for `num_passes`
    """
    device = device or next(model.parameters()).device
    model.eval()
    accuracies = []
    batch_iter = iter(dataloader)

    for _ in range(num_batches):
        x_tokens, feats, mask = next(batch_iter)
        x_tokens, feats, mask = x_tokens.to(device), feats.to(device), mask.to(device)
        B, L = x_tokens.shape

        for i in range(B):
            feat_i = feats[i]
            x_token_i = x_tokens[i]
            mask_i = mask[i]

            # Initialize sequence with seeds
            seq_cur = torch.full((1, L), UNK_IDX, dtype=torch.long, device=device)
            seq_cur[0, :seed_n] = x_token_i[:seed_n]

            mask_bool = mask_i.bool().unsqueeze(0)

            for _ in range(num_passes):
                for pos in range(seed_n, L):
                    # Forward pass
                    x_onehot = F.one_hot(seq_cur, num_classes=21).float()
                    logits = model(x_onehot, feat_i.unsqueeze(0))  # [1, L, 21]

                    # Predict current position
                    logits_pos = logits[0, pos, :]
                    pred = torch.argmax(F.softmax(logits_pos, dim=-1)).unsqueeze(0)

                    # Feed prediction back
                    seq_cur[0, pos] = pred

            # Compute accuracy
            gen_idx = seq_cur[0]
            valid_mask = (x_token_i != UNK_IDX) & (mask_i == 1)
            correct = (gen_idx[valid_mask] == x_token_i[valid_mask]).sum().item()
            accuracy = correct / valid_mask.sum().item()
            accuracies.append(accuracy)

            # Optionally print first sequence
            if i == 0:
                gen_seq = [idx_to_aa[int(idx)] for idx in gen_idx.cpu()]
                true_seq = [idx_to_aa[int(idx)] for idx in x_token_i.cpu()]
                print("\nPredicted sequence (first 50):", " ".join(gen_seq[:50]))
                print("Ground-truth sequence (first 50):", " ".join(true_seq[:50]))

    avg_accuracy = sum(accuracies) / len(accuracies)
    print(f"Average accuracy over {len(accuracies)} sequences: {avg_accuracy:.4f}")
    return avg_accuracy