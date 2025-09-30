import torch
import torch.nn as nn

# ------------------------
# Adaptive LayerNorm Zero
# ------------------------
class ConditionalArch(nn.Module):
    """
    Adaptive LayerNorm-Zero block for conditioning transformer activations.
    Implements x_norm * (1 + gamma(cond)) + beta(cond), where gamma and beta
    are learnable functions of a conditioning vector.
    """
    def __init__(self, dim: int):
        super().__init__()
        self.norm = nn.LayerNorm(dim, elementwise_affine=False)
        self.gamma = nn.Linear(dim, dim)
        self.beta = nn.Linear(dim, dim)

        # Init so it behaves like standard LN at first
        nn.init.zeros_(self.gamma.weight)
        nn.init.zeros_(self.gamma.bias)
        nn.init.zeros_(self.beta.weight)
        nn.init.zeros_(self.beta.bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        x_norm = self.norm(x)
        gamma = self.gamma(cond).unsqueeze(1)
        beta = self.beta(cond).unsqueeze(1)
        return x_norm * (1 + gamma) + beta


# ------------------------
# Transformer Block
# ------------------------
class TransformerBlock(nn.Module):
    """
    Transformer block with:
    - Multi-head self-attention
    - Feedforward layer
    - ConditionalArch conditioning
    """
    def __init__(self, dim: int, heads: int = 4):
        super().__init__()
        self.attn = nn.MultiheadAttention(embed_dim=dim, num_heads=heads, batch_first=True)
        self.ff = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Linear(dim * 4, dim)
        )
        self.norm1 = ConditionalArch(dim)
        self.norm2 = ConditionalArch(dim)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h = self.attn(x, x, x)[0]
        x = x + self.norm1(h, cond)
        h = self.ff(x)
        x = x + self.norm2(h, cond)
        return x


# ------------------------
# Diffusion Transformer (Zero-noise version)
# ------------------------
class DiffusionTransformer(nn.Module):
    """
    Transformer for protein sequence generation (zero-noise training).
    Input: one-hot tokens, distance+angle conditioning.
    """
    def __init__(self, seq_len: int, dim: int, depth: int):
        super().__init__()
        self.seq_len = seq_len

        # Token embedding
        self.input_proj = nn.Linear(21, dim)

        # Positional embeddings
        self.pos_emb = nn.Embedding(seq_len, dim)

        # Conditioning: distance+angle -> dim
        self.cond_proj_per_residue = nn.Sequential(
            nn.Linear(4, dim),  # distances + angles
            nn.ReLU(),
            nn.Linear(dim, dim)
        )

        # Transformer blocks
        self.transformer_blocks = nn.ModuleList([TransformerBlock(dim) for _ in range(depth)])

        # Output projection
        self.out = nn.Linear(dim, 21)

    def forward(self, x_onehot: torch.Tensor, cond_feats: torch.Tensor) -> torch.Tensor:
        B, L, _ = x_onehot.shape
        assert L == self.seq_len, "Sequence length mismatch"

        # Token + position embeddings
        x = self.input_proj(x_onehot)
        pos_ids = torch.arange(L, device=x.device).unsqueeze(0).expand(B, L)
        x = x + self.pos_emb(pos_ids)

        # Conditioning features
        cond_emb = self.cond_proj_per_residue(cond_feats)
        x = x + cond_emb

        # Global conditioning
        cond_global = cond_emb.mean(dim=1)
        for block in self.transformer_blocks:
            x = block(x, cond_global)

        return self.out(x)
