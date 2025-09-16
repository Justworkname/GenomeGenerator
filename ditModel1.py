import torch
import torch.nn as nn

# ------------------------
# Adaptive LayerNorm Zero
# ------------------------
class AdaLNZero(nn.Module):
    """
    Adaptive LayerNorm-Zero block for conditioning transformer activations.
    Implements x_norm * (1 + gamma(cond)) + beta(cond), where gamma and beta
    are learnable functions of a conditioning vector.
    """
    def __init__(self, dim: int):
        super().__init__()
        # Standard LayerNorm without learnable affine parameters
        self.norm = nn.LayerNorm(dim, elementwise_affine=False)
        
        # Linear layers to compute adaptive gamma and beta from conditioning vector
        self.gamma = nn.Linear(dim, dim)
        self.beta = nn.Linear(dim, dim)
        
        # Initialize gamma and beta weights/biases to zero (so initially behaves like standard LayerNorm)
        nn.init.zeros_(self.gamma.weight)
        nn.init.zeros_(self.gamma.bias)
        nn.init.zeros_(self.beta.weight)
        nn.init.zeros_(self.beta.bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        """
        x: [B, L, dim] activations to normalize
        cond: [B, dim] conditioning vector (e.g., global sequence embedding)
        """
        # Normalize input activations
        x_norm = self.norm(x)

        # Compute per-sequence scaling and shifting vectors
        gamma = self.gamma(cond).unsqueeze(1)  # [B, 1, dim]
        beta = self.beta(cond).unsqueeze(1)    # [B, 1, dim]

        # Apply adaptive LayerNorm
        return x_norm * (1 + gamma) + beta


# ------------------------
# Transformer Block
# ------------------------
class TransformerBlock(nn.Module):
    """
    Single Transformer block with:
    - Multi-head self-attention
    - Feedforward layer
    - AdaLNZero conditioning after attention and feedforward
    """
    def __init__(self, dim: int, heads: int = 4):
        super().__init__()
        # Multi-head self-attention layer
        self.attn = nn.MultiheadAttention(embed_dim=dim, num_heads=heads, batch_first=True)
        
        # Feedforward network: dim -> 4*dim -> dim
        self.ff = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Linear(dim * 4, dim)
        )
        
        # AdaLNZero normalization layers
        self.norm1 = AdaLNZero(dim)  # after attention
        self.norm2 = AdaLNZero(dim)  # after feedforward

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        """
        x: [B, L, dim] input sequence embeddings
        cond: [B, dim] global conditioning vector
        """
        # Self-attention
        h = self.attn(x, x, x)[0]  # attention output
        x = x + self.norm1(h, cond)  # residual + AdaLN conditioning
        
        # Feedforward
        h = self.ff(x)
        x = x + self.norm2(h, cond)  # residual + AdaLN conditioning
        
        return x


# ------------------------
# Diffusion Transformer
# ------------------------
class DiffusionTransformer(nn.Module):
    """
    Diffusion Transformer for protein sequence generation.
    Combines token embeddings, positional embeddings, residue-level
    coordinate conditioning (plan on swapping to distances and angles), timestep embeddings, and a stack of
    Transformer blocks.
    """
    def __init__(self, seq_len: int, dim: int, depth: int, T: int = 1000):
        super().__init__()
        self.seq_len = seq_len

        # Input projection: one-hot tokens (21 classes) -> model dimension
        self.input_proj = nn.Linear(21, dim)

        # Learnable positional embeddings for sequence positions
        self.pos_emb = nn.Embedding(seq_len, dim)

        # Residue-wise coordinate conditioning: 9 coordinates -> dim
        self.cond_proj_per_residue = nn.Sequential(
            nn.Linear(9, dim),
            nn.ReLU(),
            nn.Linear(dim, dim)
        )

        # Timestep embeddings for diffusion timesteps
        self.time_emb = nn.Embedding(T, dim)

        # Transformer stack
        self.transformer_blocks = nn.ModuleList([TransformerBlock(dim) for _ in range(depth)])

        # Output projection back to 21 amino acid classes
        self.out = nn.Linear(dim, 21)

    def forward(self, x_onehot: torch.Tensor, cond_coords: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """
        x_onehot: [B, L, 21] one-hot encoded input tokens
        cond_coords: [B, L, 9] residue-level conditioning coordinates
        t: [B] diffusion timestep indices
        """
        B, L, _ = x_onehot.shape
        assert L == self.seq_len, "Input sequence length does not match model sequence length"

        # ---------------------------
        # Token embedding + positional embedding
        # ---------------------------
        x = self.input_proj(x_onehot)  # project one-hot tokens -> dim
        pos_ids = torch.arange(L, device=x.device).unsqueeze(0).expand(B, L)
        x = x + self.pos_emb(pos_ids)  # add positional embeddings

        # ---------------------------
        # Residue-level coordinate conditioning
        # ---------------------------
        cond_emb = self.cond_proj_per_residue(cond_coords)  # [B, L, dim]
        x = x + cond_emb

        # ---------------------------
        # Timestep embedding
        # ---------------------------
        t_emb = self.time_emb(t).unsqueeze(1)  # [B, 1, dim]
        x = x + t_emb

        # ---------------------------
        # Global conditioning: mean over residues
        # ---------------------------
        cond_global = cond_emb.mean(dim=1)  # [B, dim]
        # Transformer block
        for block in self.transformer_blocks:
            x = block(x, cond_global)

        # Output 21 class prediction
        return self.out(x)  # [B, L, 21]
