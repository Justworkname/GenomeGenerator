import torch
import torch.nn.functional as F
from torch.optim import Adam
from dataLoader import UNK_IDX, idx_to_aa

def train_with_seed(
    model,
    dataloader,
    num_steps=1000,
    step_size=100,
    lr=1e-4,
    save_path="diffusion_model.pt",
    device="cpu",
    hard_weight=0.5,
    print_step=1100,
    start_fraction=1.0,
    min_fraction=0.05,
    warmup_steps=0,
    num_passes=1,
):
    """
    Trains the model in a chain-like left-to-right prediction style:
      - Each pass generates all positions
      - One forward per pass (not per position)
      - Loss is applied per unseeded position
      - Predictions can be fed back into the sequence
    """

    optimizer = Adam(model.parameters(), lr=lr)
    model.to(device)
    model.train()

    for step in range(num_steps):
        # ------------------------
        # Compute seed fraction with warmup
        # ------------------------
        if step < warmup_steps:
            frac_seed = start_fraction
        else:
            progress = (step - warmup_steps) / max(1, (num_steps - warmup_steps))
            frac_seed = max(min_fraction, start_fraction * (1 - progress))

        # Load batch
        x_tokens, feats, mask = next(dataloader)
        x_tokens, feats, mask = (
            x_tokens.to(device),
            feats.to(device),
            mask.to(device),
        )
        B, L = x_tokens.shape
        mask = mask.bool()

        # Compute number of residues to seed
        seq_lengths = mask.sum(dim=1).long()
        current_seed_per_seq = torch.ceil(frac_seed * seq_lengths.float()).long()

        # Initialize with UNKs and seed ground truth
        seq_init = torch.full_like(x_tokens, UNK_IDX)
        for i in range(B):
            n_seed = current_seed_per_seq[i].item()
            if n_seed > 0:
                seq_init[i, :n_seed] = x_tokens[i, :n_seed]

        # ------------------------
        # Chain-style generation with passes
        # ------------------------
        total_loss = 0.0
        total_acc = 0.0
        count = 0

        seq_cur = seq_init.clone()

        for _ in range(num_passes):
            # ONE forward per pass
            x_onehot = F.one_hot(seq_cur, num_classes=21).float()
            logits = model(x_onehot, feats)  # [B, L, 21]
            pred_all = logits.argmax(dim=-1)

            for pos in range(L):
                mask_pos = mask[:, pos] & (seq_init[:, pos] == UNK_IDX)
                if mask_pos.sum() == 0:
                    continue

                logits_pos = logits[mask_pos, pos, :]  # [N, 21]
                targets_pos = x_tokens[mask_pos, pos]  # [N]

                ce_loss = F.cross_entropy(logits_pos, targets_pos)

                acc = (pred_all[mask_pos, pos] == targets_pos).float().mean()
                hard_loss = 1.0 - acc

                loss = ce_loss + hard_weight * hard_loss

                total_loss += loss
                total_acc += acc.item()
                count += 1

                # Teacher forcing: feed back predictions
                seq_cur[mask_pos, pos] = pred_all[mask_pos, pos].detach()

        if count > 0:
            total_loss = total_loss / count
            total_acc = total_acc / count
        else:
            continue

        # ------------------------
        # Optimize
        # ------------------------
        optimizer.zero_grad()
        total_loss.backward()
        optimizer.step()

        # ------------------------
        # Logging
        # ------------------------
        if step % step_size == 0:
            avg_seed_frac = (
                (current_seed_per_seq.float() / seq_lengths.float()).mean().item()
            )
            print(
                f"[Step {step}/{num_steps}] CE+Hard Loss: {total_loss.item():.6f} | "
                f"Acc: {total_acc:.4f} | Avg Seed Fraction: {avg_seed_frac:.3f}"
            )

        if step == print_step:
            print(f"\n=== Model Inputs at Step {step} ===")
            print("feats shape:", feats.shape)
            for i in range(min(3, B)):
                pred_seq = [idx_to_aa.get(int(idx), "UNK") for idx in seq_cur[i]]
                true_seq = [idx_to_aa.get(int(idx), "UNK") for idx in x_tokens[i]]
                print(f"\n--- Sequence {i+1} ---")
                print("Predicted (first 50 residues):")
                print(" ".join(pred_seq[:50]))
                print("Actual    (first 50 residues):")
                print(" ".join(true_seq[:50]))

    torch.save(model.state_dict(), save_path)
    print(f"Model saved to {save_path}")

def train_chain(model, dataloader, num_steps=1000, step_size=100,
                        lr=1e-4, save_path="diffusion_model.pt", device="cpu",
                        hard_weight=0.1, print_step=1000,
                        num_passes=1, seed_n=3, num_stack=4):
    """
    Same as train_chain, but stacks `num_stack` batches from dataloader per step.
    """
    optimizer = Adam(model.parameters(), lr=lr)
    model.to(device)
    model.train()

    for step in range(num_steps):
        sequences, feats_list, masks_list = [], [], []

        # ------------------------
        # Stack multiple batches
        # ------------------------
        for _ in range(num_stack):
            x_tokens, feats, mask = next(dataloader)
            x_tokens, feats, mask = x_tokens.to(device), feats.to(device), mask.to(device)

            # Filter out sequences with no valid tokens
            valid_seq = (x_tokens != UNK_IDX).any(dim=1)
            if valid_seq.sum() == 0:
                continue

            sequences.append(x_tokens[valid_seq])
            feats_list.append(feats[valid_seq])
            masks_list.append(mask[valid_seq])

        if len(sequences) == 0:
            continue  # no valid sequences in this step

        # Concatenate along batch dimension
        x_tokens = torch.cat(sequences, dim=0)
        feats = torch.cat(feats_list, dim=0)
        mask = torch.cat(masks_list, dim=0)
        B, L = x_tokens.shape
        mask_bool = mask.bool()

        # Initialize sequence with UNK + first `seed_n` residues
        seq_cur = torch.full_like(x_tokens, UNK_IDX)
        seq_cur[:, :seed_n] = x_tokens[:, :seed_n]

        total_loss = 0.0
        total_acc = 0.0
        count = 0

        # Chain-style generation
        for _ in range(num_passes):
            x_onehot = F.one_hot(seq_cur, num_classes=21).float()
            logits = model(x_onehot, feats)  # [B, L, 21]

            for pos in range(seed_n, L):
                logits_pos = logits[:, pos, :]
                targets_pos = x_tokens[:, pos]
                mask_pos = mask_bool[:, pos] & (seq_cur[:, pos] == UNK_IDX)

                if mask_pos.sum() == 0:
                    continue

                ce_loss = F.cross_entropy(logits_pos[mask_pos], targets_pos[mask_pos])
                pred_pos = logits_pos.argmax(dim=-1)
                acc = (pred_pos[mask_pos] == targets_pos[mask_pos]).float().mean()
                hard_loss = 1.0 - acc

                loss = ce_loss + hard_weight * hard_loss
                total_loss += loss
                total_acc += acc.item()
                count += 1

                # Teacher forcing
                seq_cur[mask_pos, pos] = pred_pos[mask_pos].detach()

        if count > 0:
            total_loss = total_loss / count
            total_acc = total_acc / count
        else:
            continue

        # Optimize
        optimizer.zero_grad()
        total_loss.backward()
        optimizer.step()

        # Logging
        if step % step_size == 0:
            print(f"[Step {step}/{num_steps}] CE+Hard Loss: {total_loss.item():.6f} | "
                  f"Acc: {total_acc:.4f} | Seeded Residues: {seed_n} | Stacked Batches: {num_stack}")

        if step == print_step:
            print(f"\n=== Model Inputs at Step {step} ===")
            print("feats shape:", feats.shape)
            for i in range(min(3, B)):
                pred_seq = [idx_to_aa.get(int(idx), "UNK") for idx in seq_cur[i]]
                true_seq = [idx_to_aa.get(int(idx), "UNK") for idx in x_tokens[i]]
                print(f"\n--- Sequence {i+1} ---")
                print("Predicted (first 50 residues):")
                print(" ".join(pred_seq[:50]))
                print("Actual    (first 50 residues):")
                print(" ".join(true_seq[:50]))

    torch.save(model.state_dict(), save_path)
    print(f"Model saved to {save_path}")
