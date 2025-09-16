# source geneVenv/bin/activate
import torch
import json
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
import glob
import os
import random

# ------------------------
# 0. Device
# ------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ------------------------
# 1. (Simple) Discrete Noise Schedule Utilities
# ------------------------
class DiscreteNoiseSchedule:
    """
    Defines probabilities of corruption at each timestep t in [0..T].
    We use two ops per position:
      - with prob p_mask[t] -> set to UNK (mask)
      - with prob p_rand[t] -> replace with random AA
      - else keep original
    p_mask and p_rand grow with t (more noise for larger t).
    """
    def __init__(self, timesteps=1000, mask_start=0.0, mask_end=0, rand_start=0.0, rand_end=0):
        self.timesteps = timesteps
        self.p_mask = torch.linspace(mask_start, mask_end, timesteps)  # fraction masked at t
        self.p_rand = torch.linspace(rand_start, rand_end, timesteps)  # fraction replaced by random AA

    def corruption_step(self, x0_indices, t):
        """
        Corrupt x0 according to schedule at timestep t (0-based index).
        x0_indices: [B, L] long tensor of true tokens.
        returns x_t_indices: [B, L] long tensor.
        """
        B, L = x0_indices.shape
        p_mask = float(self.p_mask[t])
        p_rand = float(self.p_rand[t])

        rand = torch.rand_like(x0_indices.float())
        x_t = x0_indices.clone()

        # Apply random replacement
        rand_replace_mask = rand < p_rand
        if rand_replace_mask.any():
            # sample random tokens from 0..20 (inclusive)
            random_tokens = torch.randint(0, 21, size=(B, L), device=x0_indices.device)
            x_t = torch.where(rand_replace_mask, random_tokens, x_t)

        # Apply masking (UNK)
        mask_mask = (rand >= p_rand) & (rand < (p_rand + p_mask))
        if mask_mask.any():
            x_t = torch.where(mask_mask, torch.full_like(x_t, UNK_IDX), x_t)

        return x_t

# ------------------------
# 2. AdaLN-Zero + Transformer block (unchanged, minor fixes)
# ------------------------
class AdaLNZero(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.norm = nn.LayerNorm(dim, elementwise_affine=False)
        self.gamma = nn.Linear(dim, dim)
        self.beta = nn.Linear(dim, dim)
        nn.init.zeros_(self.gamma.weight)
        nn.init.zeros_(self.gamma.bias)
        nn.init.zeros_(self.beta.weight)
        nn.init.zeros_(self.beta.bias)

    def forward(self, x, cond):
        # cond: [B, dim]
        x_norm = self.norm(x)
        gamma = self.gamma(cond).unsqueeze(1)  # [B, 1, dim]
        beta = self.beta(cond).unsqueeze(1)    # [B, 1, dim]
        return x_norm * (1 + gamma) + beta

class TransformerBlock(nn.Module):
    def __init__(self, dim, heads=4):
        super().__init__()
        self.attn = nn.MultiheadAttention(embed_dim=dim, num_heads=heads, batch_first=True)
        self.ff = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Linear(dim * 4, dim)
        )
        self.norm1 = AdaLNZero(dim)
        self.norm2 = AdaLNZero(dim)

    def forward(self, x, cond):
        # Attention
        h = self.attn(x, x, x)[0]  # [batch, seq_len, dim]
        x = x + self.norm1(h, cond)
        # Feed-forward
        h = self.ff(x)
        x = x + self.norm2(h, cond)
        return x
####### Zeroing 
def zero_start_coords(coords):
    """
    coords: [B, L, 9] absolute coordinates
    Returns: [B, L, 9] coordinates zeroed relative to first residue
    """
    return coords - coords[:, 0:1, :]  # broadcast subtraction
# ------------------------
# 3. Diffusion Transformer
# ------------------------
class DiffusionTransformer(nn.Module):
    def __init__(self, seq_len, dim, depth, T=1000):
        super().__init__()
        self.dim = dim
        self.seq_len = seq_len

        self.input_proj = nn.Linear(21, dim)
        self.pos_emb = nn.Embedding(seq_len, dim)

        # per-residue conditioning
        self.cond_proj_per_residue = nn.Sequential(
            nn.Linear(9, dim),
            nn.ReLU(),
            nn.Linear(dim, dim)
        )

        # timestep embedding (sinusoidal or learned)
        self.time_emb = nn.Embedding(T, dim)

        self.transformer_blocks = nn.ModuleList([TransformerBlock(dim) for _ in range(depth)])
        self.out = nn.Linear(dim, 21)

    def forward(self, x_onehot, cond_coords, t):
        B, L, _ = x_onehot.shape
        assert L == self.seq_len

        # token embedding
        x = self.input_proj(x_onehot)

        # positional embedding
        pos_ids = torch.arange(L, device=x.device).unsqueeze(0).expand(B, L)
        x = x + self.pos_emb(pos_ids)

        # conditioning embedding
        cond_emb = self.cond_proj_per_residue(cond_coords)  # [B,L,dim]
        x = x + cond_emb

        # timestep embedding (broadcast to seq_len)
        t_emb = self.time_emb(t).unsqueeze(1)  # [B,1,dim]
        x = x + t_emb

        # transformer
        cond_global = cond_emb.mean(dim=1)  # keep global conditioning
        for block in self.transformer_blocks:
            x = block(x, cond_global)

        logits = self.out(x)  # [B,L,21]
        return logits


# ------------------------
# 4. Data + helpers
# ------------------------
aa_to_idx = {
    "ALA": 0, "CYS": 1, "ASP": 2, "GLU": 3, "PHE": 4,
    "GLY": 5, "HIS": 6, "ILE": 7, "LYS": 8, "LEU": 9,
    "MET": 10, "ASN": 11, "PRO": 12, "GLN": 13, "ARG": 14,
    "SER": 15, "THR": 16, "VAL": 17, "TRP": 18, "TYR": 19,
    "UNK": 20
}
idx_to_aa = {v: k for k, v in aa_to_idx.items()}
UNK_IDX = aa_to_idx["UNK"]

seq_len = 1000
batch_size = 8

def seq_to_padded_indices(seq, max_len=seq_len):
    indices = [aa_to_idx.get(res, aa_to_idx["UNK"]) for res in seq]
    if len(indices) >= max_len:
        return np.array(indices[:max_len])
    else:
        return np.pad(indices, (0, max_len - len(indices)), constant_values=aa_to_idx["UNK"])

def batch_generator(files, batch_size=batch_size, seq_len=seq_len):
    """
    Yields (token_indices [B,L] long, coords [B,L,9] float).
    """
    sequences, coords = [], []
    for file_path in files:
        with open(file_path) as f:
            data = json.load(f)
        for chains in data.values():
            for chain_data in chains.values():
                sequences.append(seq_to_padded_indices(chain_data["sequence"], seq_len))
                # Flatten coordinates for N, CA, C atoms per residue
                coord_list = []
                for res in chain_data["coordinates"]:
                    res_coords = []
                    for atom in ["N", "CA", "C"]:
                        res_coords.extend(res.get(atom, [0.0, 0.0, 0.0]))
                    coord_list.append(res_coords)
                while len(coord_list) < seq_len:
                    coord_list.append([0.0]*9)
                coords.append(coord_list[:seq_len])

                if len(sequences) == batch_size:
                    toks = torch.tensor(np.stack(sequences), dtype=torch.long)
                    crds = torch.tensor(np.stack(coords), dtype=torch.float32)
                    yield toks, crds
                    sequences, coords = [], []
    # leftover: yield partial batch (optional)
    if len(sequences) > 0:
        toks = torch.tensor(np.stack(sequences), dtype=torch.long)
        crds = torch.tensor(np.stack(coords), dtype=torch.float32)
        yield toks, crds

# ------------------------
# 5. Instantiate model, optimizer, criterion, noise schedule
# ------------------------
dim = 512
depth = 6
model = DiffusionTransformer(seq_len=seq_len, dim=dim, depth=depth).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
# ignore UNK in CE (we treat UNK as padding / unknown)
criterion = nn.CrossEntropyLoss(ignore_index=UNK_IDX)
noise_schedule = DiscreteNoiseSchedule(timesteps=1000, mask_end=0, rand_end=0)

# ------------------------
# 6. Training loop (predict x0 from noisy x_t)
# ------------------------
chunk_folder = "extracted_chunks"
pattern = os.path.join(chunk_folder, "extracted_proteins_chunk_*.json")
all_files = sorted(glob.glob(pattern))
batch_iter = batch_generator(all_files, batch_size=batch_size, seq_len=seq_len)

losses = []
num_steps = 10000

for step in range(num_steps):
    # -----------------------------
    # 1. Load a batch
    # -----------------------------
    try:
        x_tokens, coord_tensor = next(batch_iter)
    except StopIteration:
        batch_iter = batch_generator(all_files, batch_size=batch_size, seq_len=seq_len)
        x_tokens, coord_tensor = next(batch_iter)

    x_tokens = x_tokens.to(device)           # [B, L]
    coord_tensor = coord_tensor.to(device)   # [B, L, 9]
    coord_tensor = zero_start_coords(coord_tensor)
    B, L = x_tokens.shape

    # -----------------------------
    # 2. Sample timestep t
    # -----------------------------
    T = noise_schedule.timesteps
    noise_schedule = DiscreteNoiseSchedule(timesteps=1000)
    noise_schedule.p_mask = noise_schedule.p_mask.to(device)
    noise_schedule.p_rand = noise_schedule.p_rand.to(device)
    t = torch.randint(0, T, (B,), device=device)  # each sequence can have its own timestep


    # -----------------------------
    # 3. Vectorized corruption
    # -----------------------------
    p_mask = noise_schedule.p_mask[t].to(device)   # [B]
    p_rand = noise_schedule.p_rand[t].to(device)   # [B]

    rand = torch.rand((B, L), device=device)

    # start from clean tokens
    x_t = x_tokens.clone()

    # random replacement
    rand_replace_mask = rand < p_rand.unsqueeze(1)        # [B, L]
    random_tokens = torch.randint(0, 21, size=(B, L), device=device)
    x_t = torch.where(rand_replace_mask, random_tokens, x_t)

    # masking (UNK)
    mask_mask = (rand >= p_rand.unsqueeze(1)) & (rand < (p_rand + p_mask).unsqueeze(1))
    x_t = torch.where(mask_mask, torch.full_like(x_t, UNK_IDX), x_t)

    # -----------------------------
    # 4. One-hot and forward pass
    # -----------------------------
    x_t_onehot = F.one_hot(x_t, num_classes=21).float()
    logits = model(x_t_onehot, coord_tensor, t)   # [B, L, 21]

    # -----------------------------
    # 5. Loss
    # -----------------------------
    logits_flat = logits.view(-1, 21)
    targets = x_tokens.view(-1)
    loss = criterion(logits_flat, targets)

    # discourage UNK everywhere
    probs = F.softmax(logits, dim=-1)
    unk_prob = probs[..., UNK_IDX].mean()
    loss = loss + 0.5 * unk_prob

    # -----------------------------
    # 6. Backward + update
    # -----------------------------
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    losses.append(float(loss.item()))

    # -----------------------------
    # 7. Logging
    # -----------------------------
    if step % 100 == 0:
        pred_top1 = probs.argmax(dim=-1)  # [B,L]
        unique_tokens = torch.unique(pred_top1).cpu().numpy()
        print(f"[{step}/{num_steps}] "
              f"loss={loss.item():.6f} "
              f"unk_prob={unk_prob.item():.4f} "
              f"unique_pred_tokens_count={len(unique_tokens)}")

# -----------------------------
# Save model + loss curve
# -----------------------------
torch.save(model.state_dict(), "dit_model.pt")

plt.plot(losses)
plt.xlabel("Step")
plt.ylabel("Loss")
plt.title("Training Loss Over Time")
plt.savefig("loss_curve.png")

# ------------------------
# 7. Generation (iterative denoising predicting x0 each step)
# ------------------------
def tokens_to_onehot(seq, num_classes=21):
    batch_size, seq_len_local = seq.shape
    onehot = torch.zeros(batch_size, seq_len_local, num_classes, device=seq.device)
    onehot.scatter_(2, seq.unsqueeze(-1), 1)
    return onehot.float()

@torch.no_grad()
def generate_sequences(model, cond_coords, num_seqs=5, steps=100, temperature=1.0, top_k=None):
    """
    Batch generation by iterative denoising with UNK masking past valid coordinates.
    
    cond_coords: [num_seqs_total, seq_len, 9]
    """
    model.eval()
    device = next(model.parameters()).device
    generated = []

    # select first num_seqs sequences
    batch_coords = cond_coords[:num_seqs].to(device)  # [B, L, 9]

    # ---------------------------
    # Zero coordinates relative to first residue
    # ---------------------------
    batch_coords = batch_coords - batch_coords[:, 0:1, :]  # broadcast subtraction

    B, L, _ = batch_coords.shape

    # initialize sequences with UNK
    seq = torch.full((B, L), UNK_IDX, dtype=torch.long, device=device)

    # valid positions mask (positions with any real coordinates)
    valid_mask = (batch_coords.abs().sum(dim=-1) > 0).long()  # [B, L]

    # Use final timestep for generation (fully denoised)
    T = noise_schedule.timesteps
    t_gen = torch.full((B,), T - 1, device=device, dtype=torch.long)

    for s in range(steps):
        x_onehot = tokens_to_onehot(seq, num_classes=21)  # [B, L, 21]

        # pass timestep t_gen to model
        logits = model(x_onehot, batch_coords, t=t_gen)   # [B, L, 21]
        logits = logits / max(1e-8, temperature)

        if top_k is not None:
            top_k_val = min(top_k, logits.size(-1))
            values, _ = torch.topk(logits, k=top_k_val, dim=-1)
            kth = values[..., -1, None]
            logits = torch.where(logits < kth, torch.full_like(logits, float("-inf")), logits)

        probs = F.softmax(logits, dim=-1)  # [B, L, 21]
        seq = torch.argmax(probs, dim=-1)

        # mask positions beyond valid coordinates
        seq = seq * valid_mask + UNK_IDX * (1 - valid_mask)

    # convert to amino acid sequences
    for i in range(B):
        seq_np = seq[i].cpu().numpy()
        aa_seq = [idx_to_aa.get(int(idx), "UNK") for idx in seq_np]
        generated.append(aa_seq)

    return generated




# Example generate (assumes you have cond_coords to use; adapt as needed)
# load model weights if you saved earlier:
print("Start Loading")
model.load_state_dict(torch.load("dit_model.pt", map_location=device))
model.to(device)
model.eval()

num_seqs_to_generate = 5
cond_coords = coord_tensor[:num_seqs_to_generate]       # [3, seq_len, 9]
true_seqs = x_tokens[:num_seqs_to_generate]          # [3, seq_len]
print("Start Generating")
# Generate sequences conditioned on coordinates
artificial_sequences = generate_sequences(model, cond_coords, num_seqs=num_seqs_to_generate, steps=1000)

# === Evaluation over 10k samples ===
target_samples = 100
batch_size = 32   # adjust based on your GPU memory
steps = 1000
accuracies = []

num_collected = 0

while num_collected < target_samples:
    try:
        x_tokens, coord_tensor = next(batch_iter)
    except StopIteration:
        # restart generator when exhausted
        batch_iter = batch_generator(all_files, batch_size=batch_size, seq_len=seq_len)
        x_tokens, coord_tensor = next(batch_iter)

    cond_coords = coord_tensor.to(device)
    true_seqs = x_tokens.to(device)
    print("Batch Generated")
    # Generate predicted sequences
    artificial_sequences = generate_sequences(
        model, cond_coords, num_seqs=batch_size, steps=steps
    )

    # Evaluate each sequence in batch
    for i, gen_seq in enumerate(artificial_sequences):
        true_seq = [idx_to_aa.get(int(idx), "UNK") for idx in true_seqs[i].cpu().numpy()]

        mask = [aa != "UNK" for aa in true_seq]
        if sum(mask) == 0:
            continue
        correct = sum(1 for t, g, m in zip(true_seq, gen_seq, mask) if m and t == g)
        accuracies.append(correct / sum(mask))

    num_collected = len(accuracies)

    if num_collected % 500 == 0:
        avg_acc = sum(accuracies) / len(accuracies)
        print(f"Progress: {num_collected} sequences evaluated, avg accuracy={avg_acc:.4f}")

# Final result
avg_accuracy = sum(accuracies) / len(accuracies)
print(f"\nAverage accuracy over {len(accuracies)} sequences: {avg_accuracy:.4f}")


# Generate sequences conditioned on coordinates
artificial_sequences = generate_sequences(
    model, cond_coords, num_seqs=num_seqs_to_generate, steps=1000
)

accuracies = []

for i, gen_seq in enumerate(artificial_sequences):
    # Ground-truth amino acids
    true_seq = [idx_to_aa.get(int(idx), "UNK") for idx in true_seqs[i].cpu().numpy()]

    # Mask to ignore UNK positions
    mask = [aa != "UNK" for aa in true_seq]
    if sum(mask) == 0:
        continue  # skip sequences with no known tokens
    correct = sum(1 for t, g, m in zip(true_seq, gen_seq, mask) if m and t == g)
    accuracies.append(correct / sum(mask))

# Compute overall average accuracy
if len(accuracies) > 0:
    avg_accuracy = sum(accuracies) / len(accuracies)
    print(f"Average accuracy over {len(accuracies)} sequences: {avg_accuracy:.4f}")
else:
    print("No sequences with valid ground-truth tokens to compute accuracy.")
###########################################
# from sequence_coordinate_converter import predict_structure
# esmfold_accuracies = []

# three_to_one = {
#     "ALA": "A", "CYS": "C", "ASP": "D", "GLU": "E",
#     "PHE": "F", "GLY": "G", "HIS": "H", "ILE": "I",
#     "LYS": "K", "LEU": "L", "MET": "M", "ASN": "N",
#     "PRO": "P", "GLN": "Q", "ARG": "R", "SER": "S",
#     "THR": "T", "VAL": "V", "TRP": "W", "TYR": "Y",
#     "UNK": "X"  # Unknown residues
# }

# def three_to_one_seq(three_letter_seq):
#     return "".join(three_to_one.get(res, "X") for res in three_letter_seq)

# def chunk_sequence(seq, chunk_size=100, overlap=10):
#     """Split sequence into overlapping chunks to save memory."""
#     chunks = []
#     start = 0
#     while start < len(seq):
#         end = min(len(seq), start + chunk_size)
#         chunks.append(seq[start:end])
#         if end == len(seq):
#             break
#         start += chunk_size - overlap
#     return chunks

# for i, gen_seq in enumerate(artificial_sequences):
#     gen_seq = three_to_one_seq(gen_seq)

#     # Skip sequences with only unknown residues
#     if all(res == "X" for res in gen_seq):
#         print(f"Sequence {i} skipped because it contains only unknown residues.")
#         continue

#     # Handle long sequences by chunking
#     if len(gen_seq) > 100:
#         chunks = chunk_sequence(gen_seq, chunk_size=100, overlap=10)
#         all_coords = []
#         for c in chunks:
#             with torch.no_grad(), torch.cuda.amp.autocast(dtype=torch.float16):
#                 coords, plddt = predict_structure(c)
#             if coords is None:
#                 continue
#             all_coords.append(coords[0, :, 1, :].cpu().numpy())
#         if not all_coords:
#             continue
#         coords = np.vstack(all_coords)
#     else:
#         with torch.no_grad(), torch.cuda.amp.autocast(dtype=torch.float16):
#             coords, plddt = predict_structure(gen_seq)
#         if coords is None:
#             continue
#         coords = coords[0, :, 1, :].cpu().numpy()  # shape [num_residues, 3]

#     # Ground-truth coordinates
#     true_coords = cond_coords[i]
#     if hasattr(true_coords, "cpu"):
#         true_coords = true_coords.cpu().numpy()
#     true_coords = np.array(true_coords).reshape(-1, 3)

#     # Align both to first residue
#     coords -= coords[0:1, :]
#     true_coords -= true_coords[0:1, :]

#     # Trim to shorter length
#     min_len = min(coords.shape[0], true_coords.shape[0])
#     coords = coords[:min_len]
#     true_coords = true_coords[:min_len]

#     # Compute RMSD
#     rmsd = np.sqrt(np.mean((true_coords - coords) ** 2))
#     esmfold_accuracies.append(rmsd)

# if len(esmfold_accuracies) > 0:
#     avg_rmsd = sum(esmfold_accuracies) / len(esmfold_accuracies)
#     print(f"Average RMSD over {len(esmfold_accuracies)} sequences: {avg_rmsd:.4f}")
# else:
#     print("No sequences with valid coordinates for ESMFold RMSD calculation.")