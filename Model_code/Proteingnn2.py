'''
Summary:
GNN-based protein sequence design model (Based on ProteinMPNN)

Architecture:
- ProteinFeatures: extracts edge features from backbone coordinates using
  k-nearest neighbors, RBF distance encoding, and positional embeddings.
- EncLayer: bidirectional message-passing encoder (structure → node features)
- DecLayer: autoregressive decoder (node features → sequence probabilities)

NOTE on sequence conditioning (modified from the original ProteinMPNN-style
teacher-forced decoder):
  The decoder no longer has access to the ground-truth sequence S at any
  point. Instead it decodes positions one at a time, in a random order, and
  feeds back its OWN predicted amino acid (as a soft, probability-weighted
  embedding — not the true token) for already-decoded positions when
  predicting the remaining ones. This keeps the model fully differentiable
  end-to-end while removing any dependence on the input sequence, and keeps
  the autoregressive property that each residue's prediction is informed by
  what the model itself has already decided for other residues.
'''

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

# K nearest neighbor

def gather_nodes(nodes, neighbor_idx):
    B, N, C = nodes.shape
    K = neighbor_idx.shape[-1]
    neighbors_flat = neighbor_idx.reshape(B, -1).unsqueeze(-1).expand(-1, -1, C)
    return torch.gather(nodes, 1, neighbors_flat).view(B, N, K, C)

#concatenate nodes and features

def cat_neighbors_nodes(h_nodes, h_neighbors, E_idx):
    h_nodes = gather_nodes(h_nodes, E_idx)
    return torch.cat([h_neighbors, h_nodes], -1)

class PositionalEncodings(nn.Module):
    def __init__(self, num_embeddings, max_relative_feature=32):
        super().__init__()
        self.max_relative_feature = max_relative_feature
        self.linear = nn.Linear(2 * max_relative_feature + 1 + 1, num_embeddings)

    def forward(self, offset, mask):
        d = torch.clip(offset + self.max_relative_feature, 0, 2 * self.max_relative_feature)
        d = d * mask + (1 - mask) * (2 * self.max_relative_feature + 1)
        d_onehot = F.one_hot(d.long(), 2 * self.max_relative_feature + 1 + 1)
        return self.linear(d_onehot.float())


class PositionWiseFeedForward(nn.Module):
    def __init__(self, num_hidden, num_ff):
        super().__init__()
        self.W_in = nn.Linear(num_hidden, num_ff, bias=True)
        self.W_out = nn.Linear(num_ff, num_hidden, bias=True)
        self.act = nn.GELU()

    def forward(self, h_V):
        return self.W_out(self.act(self.W_in(h_V)))

# RBF encoding, heard this helps with distingushing small distances

class RBFEncoding(nn.Module):
    def __init__(self, num_rbf=16, D_min=2., D_max=22.):
        super().__init__()
        self.num_rbf = num_rbf
        self.D_min = D_min
        self.D_max = D_max

    def forward(self, D):
        D_mu = torch.linspace(self.D_min, self.D_max, self.num_rbf, device=D.device)
        D_mu = D_mu.view(1, 1, 1, -1)
        D_sigma = (self.D_max - self.D_min) / self.num_rbf
        return torch.exp(-((D.unsqueeze(-1) - D_mu) / D_sigma) ** 2)

# Non structural model

class ProteinFeatures(nn.Module):
    def __init__(self, edge_features, node_features, num_positional_embeddings=16,
                 num_rbf=16, top_k=30, augment_eps=0., use_local_frame=True):
        super().__init__()
        self.top_k = top_k
        self.augment_eps = augment_eps
        self.use_local_frame = use_local_frame

        self.embeddings = PositionalEncodings(num_positional_embeddings)
        self.rbf = RBFEncoding(num_rbf)

        self.edge_embedding = nn.Linear(num_positional_embeddings + num_rbf, edge_features, bias=False)
        self.norm_edges = nn.LayerNorm(edge_features)

    def _align_to_local_frame(self, X, mask):
        B, L, _, _ = X.shape
        device = X.device
        X_aligned = X.clone()

        for b in range(B):
            valid = torch.where(mask[b] > 0)[0]
            if len(valid) < 2:
                continue

            C1 = X[b, valid[0], 2, :].clone()
            C2 = X[b, valid[1], 2, :].clone() - C1
            N1 = X[b, valid[0], 0, :].clone() - C1

            X_aligned[b] = X_aligned[b] - C1.view(1, 1, 3)

            v = C2 / (torch.norm(C2) + 1e-8)
            x_axis = torch.tensor([1.0, 0.0, 0.0], device=device)
            rot_axis = torch.cross(v, x_axis, dim=-1)
            rot_norm = torch.norm(rot_axis)

            if rot_norm > 1e-6:
                rot_axis = rot_axis / rot_norm
                cos_a = torch.dot(v, x_axis).clamp(-1.0, 1.0)
                angle = torch.acos(cos_a)

                K = torch.tensor([
                    [0, -rot_axis[2], rot_axis[1]],
                    [rot_axis[2], 0, -rot_axis[0]],
                    [-rot_axis[1], rot_axis[0], 0]
                ], device=device)
                R = torch.eye(3, device=device) + torch.sin(angle) * K + (1 - torch.cos(angle)) * K @ K

                flat = X_aligned[b].reshape(-1, 3)
                X_aligned[b] = (flat @ R.T).reshape(L, 4, 3)
                N1 = R @ N1

            if torch.abs(N1[2]) > 1e-6 or N1[1] < 0:
                angle_x = -torch.atan2(N1[2], N1[1])
                cos_x, sin_x = torch.cos(angle_x), torch.sin(angle_x)
                R_x = torch.tensor([
                    [1, 0, 0],
                    [0, cos_x, -sin_x],
                    [0, sin_x, cos_x]
                ], device=device)

                flat = X_aligned[b].reshape(-1, 3)
                X_aligned[b] = (flat @ R_x.T).reshape(L, 4, 3)

        return X_aligned

    def _knn(self, X, mask, eps=1e-6):
        mask_2D = mask.unsqueeze(1) * mask.unsqueeze(2)
        dX = X.unsqueeze(1) - X.unsqueeze(2)
        D = mask_2D * torch.sqrt((dX ** 2).sum(3) + eps)
        D_max, _ = D.max(-1, keepdim=True)
        D_adjust = D + (1. - mask_2D) * D_max
        return torch.topk(D_adjust, min(self.top_k, X.shape[1]), dim=-1, largest=False)

    def forward(self, X, mask, residue_idx, chain_labels):

        if self.use_local_frame:
            X = self._align_to_local_frame(X, mask)

        if self.training and self.augment_eps > 0:
            X = X + self.augment_eps * torch.randn_like(X)

        Ca = X[:, :, 1, :]
        D_neighbors, E_idx = self._knn(Ca, mask)

        RBF = self.rbf(D_neighbors)

        offset = residue_idx[:, :, None] - residue_idx[:, None, :]
        offset_gathered = torch.gather(offset, 2, E_idx)

        d_chains = ((chain_labels[:, :, None] - chain_labels[:, None, :]) == 0).long()
        E_chains = torch.gather(d_chains, 2, E_idx)

        E_pos = self.embeddings(offset_gathered, E_chains)
        E = self.norm_edges(self.edge_embedding(torch.cat((E_pos, RBF), -1)))

        return E, E_idx

class EncLayer(nn.Module):
    def __init__(self, num_hidden, num_in, dropout=0.1, scale=30):
        super().__init__()
        self.scale = scale

        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(num_hidden)
        self.norm2 = nn.LayerNorm(num_hidden)
        self.norm3 = nn.LayerNorm(num_hidden)

        self.W1 = nn.Linear(num_hidden + num_in, num_hidden)
        self.W2 = nn.Linear(num_hidden, num_hidden)
        self.W3 = nn.Linear(num_hidden, num_hidden)

        self.W11 = nn.Linear(num_hidden + num_in, num_hidden)
        self.W12 = nn.Linear(num_hidden, num_hidden)
        self.W13 = nn.Linear(num_hidden, num_hidden)

        self.act = nn.GELU()
        self.dense = PositionWiseFeedForward(num_hidden, num_hidden * 4)

    def forward(self, h_V, h_E, E_idx, mask_V=None, mask_attend=None):

        h_EV = cat_neighbors_nodes(h_V, h_E, E_idx)
        h_V_exp = h_V.unsqueeze(-2).expand(-1, -1, h_EV.size(-2), -1)
        h_message = self.W3(self.act(self.W2(self.act(self.W1(torch.cat([h_V_exp, h_EV], -1))))))

        if mask_attend is not None:
            h_message = mask_attend.unsqueeze(-1) * h_message

        h_V = self.norm1(h_V + self.dropout1(h_message.sum(-2) / self.scale))
        h_V = self.norm2(h_V + self.dropout2(self.dense(h_V)))

        if mask_V is not None:
            h_V = mask_V.unsqueeze(-1) * h_V


        h_EV = cat_neighbors_nodes(h_V, h_E, E_idx)
        h_V_exp = h_V.unsqueeze(-2).expand(-1, -1, h_EV.size(-2), -1)
        h_message = self.W13(self.act(self.W12(self.act(self.W11(torch.cat([h_V_exp, h_EV], -1))))))
        h_E = self.norm3(h_E + self.dropout3(h_message))

        return h_V, h_E

class DecLayer(nn.Module):
    def __init__(self, num_hidden, num_in, dropout=0.1, scale=30):
        super().__init__()
        self.scale = scale

        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(num_hidden)
        self.norm2 = nn.LayerNorm(num_hidden)

        self.W1 = nn.Linear(num_hidden + num_in, num_hidden)
        self.W2 = nn.Linear(num_hidden, num_hidden)
        self.W3 = nn.Linear(num_hidden, num_hidden)
        self.act = nn.GELU()
        self.dense = PositionWiseFeedForward(num_hidden, num_hidden * 4)

    def forward(self, h_V, h_E, mask_V=None, mask_attend=None):
        h_V_exp = h_V.unsqueeze(-2).expand(-1, -1, h_E.size(-2), -1)
        h_message = self.W3(self.act(self.W2(self.act(self.W1(torch.cat([h_V_exp, h_E], -1))))))

        if mask_attend is not None:
            h_message = mask_attend * h_message

        h_V = self.norm1(h_V + self.dropout1(h_message.sum(-2) / self.scale))
        h_V = self.norm2(h_V + self.dropout2(self.dense(h_V)))

        if mask_V is not None:
            h_V = mask_V.unsqueeze(-1) * h_V

        return h_V

# Model with node features, allowing structural awarness

class AdvancedProteinGraphNet(nn.Module):
    def __init__(self, num_letters=21, node_features=128, edge_features=128,
                 hidden_dim=128, num_encoder_layers=3, num_decoder_layers=3,
                 vocab=21, k_neighbors=30, augment_eps=0.1, dropout=0.1,
                 use_local_frame=True):
        super().__init__()
        self.hidden_dim = hidden_dim

        self.features = ProteinFeatures(
            edge_features, node_features, top_k=k_neighbors,
            augment_eps=augment_eps, use_local_frame=use_local_frame
        )

        self.W_e = nn.Linear(edge_features, hidden_dim)
        self.W_s = nn.Embedding(vocab, hidden_dim)

        self.encoder_layers = nn.ModuleList([
            EncLayer(hidden_dim, hidden_dim * 2, dropout=dropout)
            for _ in range(num_encoder_layers)
        ])
        self.decoder_layers = nn.ModuleList([
            DecLayer(hidden_dim, hidden_dim * 3, dropout=dropout)
            for _ in range(num_decoder_layers)
        ])

        self.W_out = nn.Linear(hidden_dim, num_letters)

        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(self, X, mask, residue_idx, chain_encoding_all):
        '''
        Sequence-free, soft-autoregressive forward pass.

        No ground-truth sequence is ever read by the model. Positions are
        decoded one at a time in a random order; at each step the model
        feeds back a soft (probability-weighted) embedding of its OWN
        prediction for every position decoded so far, then predicts the
        next position in the order. This is fully differentiable, so
        gradients flow from later positions' losses back through the
        predicted-embedding feedback into earlier positions' weights.

        Returns:
            log_probs: (B, L, num_letters) — same shape/semantics as before.
        '''
        device = X.device
        B, L = mask.shape

        E, E_idx = self.features(X, mask, residue_idx, chain_encoding_all)

        h_V = torch.zeros(E.shape[0], E.shape[1], self.hidden_dim, device=device)
        h_E = self.W_e(E)

        mask_attend_enc = gather_nodes(mask.unsqueeze(-1), E_idx).squeeze(-1)
        mask_attend_enc = mask.unsqueeze(-1) * mask_attend_enc

        for layer in self.encoder_layers:
            h_V, h_E = layer(h_V, h_E, E_idx, mask, mask_attend_enc)

        # h_V at this point is purely structural — no sequence information
        # has entered yet. It persists and accumulates through the
        # sequential decoding loop below.

        mask_size = E_idx.shape[1]

        # Random decoding order per batch element (same role as before: a
        # randomized residue evaluation order). Padded positions are
        # naturally pushed to the back since mask multiplies the random key.
        decoding_order = torch.argsort(
            (mask + 0.0001) * torch.abs(torch.randn(mask.shape, device=device))
        )  # (B, L) — decoding_order[:, t] gives the position decoded at step t

        # rank[b, i] = the step at which position i is decoded for batch b
        rank = torch.zeros_like(decoding_order)
        rank.scatter_(1, decoding_order, torch.arange(L, device=device).unsqueeze(0).expand(B, -1))

        # Soft sequence embedding, built up incrementally. Starts at zero
        # everywhere (nothing decoded yet) — analogous to the old h_EX
        # "not yet decoded" placeholder, except now this is also what
        # already-decoded positions receive (a soft predicted embedding,
        # never the true h_S).
        #
        # NOTE: h_S_soft and logits_out are rebuilt out-of-place every step
        # (additive one-hot blend, not in-place scatter_) because both feed
        # into the autograd graph of later steps. In-place mutation of a
        # tensor that autograd needs for an earlier backward computation
        # raises a "modified by an inplace operation" error — out-of-place
        # reconstruction avoids this while giving the identical result.
        h_S_soft = torch.zeros(B, L, self.hidden_dim, device=device)
        logits_out = torch.zeros(B, L, self.W_out.out_features, device=device)

        pos_arange = torch.arange(L, device=device).view(1, L).expand(B, -1)  # (B, L)

        for t in range(L):
            cur_pos = decoding_order[:, t]  # (B,) — which position each batch row decodes this step

            # "decoded so far" = positions with rank < t (i.e. already predicted)
            decoded_mask = (rank < t).float()  # (B, L)

            h_ES = cat_neighbors_nodes(h_S_soft, h_E, E_idx)
            h_EX = cat_neighbors_nodes(torch.zeros_like(h_S_soft), h_E, E_idx)
            h_EXV = cat_neighbors_nodes(h_V, h_EX, E_idx)

            mask_attend = torch.gather(decoded_mask.unsqueeze(1).expand(-1, L, -1), 2, E_idx).unsqueeze(-1)
            mask_1D = mask.view(B, L, 1, 1)
            mask_bw = mask_1D * mask_attend
            mask_fw = mask_1D * (1. - mask_attend)

            h_EXV_fw = mask_fw * h_EXV

            h_V_step = h_V
            for layer in self.decoder_layers:
                h_ESV = cat_neighbors_nodes(h_V_step, h_ES, E_idx)
                h_ESV = mask_bw * h_ESV + h_EXV_fw
                h_V_step = layer(h_V_step, h_ESV, mask)

            h_V = h_V_step  # persist accumulated state across decoding steps

            step_logits = self.W_out(h_V)  # (B, L, num_letters) — only cur_pos is meaningful this step

            # Gather the logits at each batch row's current position
            cur_pos_exp = cur_pos.view(B, 1, 1).expand(-1, 1, step_logits.size(-1))
            picked_logits = torch.gather(step_logits, 1, cur_pos_exp).squeeze(1)  # (B, num_letters)

            # one-hot mask of which sequence position is "cur_pos" for each batch row
            is_cur_pos = (pos_arange == cur_pos.unsqueeze(1)).float()  # (B, L)

            # Write picked_logits into logits_out at cur_pos, out-of-place
            logits_out = logits_out + is_cur_pos.unsqueeze(-1) * picked_logits.unsqueeze(1)

            # Soft predicted embedding fed back in for future steps
            picked_probs = F.softmax(picked_logits, dim=-1)              # (B, num_letters)
            picked_soft_embed = picked_probs @ self.W_s.weight           # (B, hidden_dim)

            # Only write the soft embedding for batch rows where cur_pos is
            # an actual valid (non-padded) residue, to avoid polluting state
            # with padding-position predictions.
            valid_step = torch.gather(mask, 1, cur_pos.unsqueeze(1)).squeeze(1)  # (B,)
            h_S_soft = h_S_soft + is_cur_pos.unsqueeze(-1) * (picked_soft_embed * valid_step.unsqueeze(-1)).unsqueeze(1)

        return F.log_softmax(logits_out, dim=-1)