import os
import json
import glob
from typing import Generator, Tuple, List
import numpy as np
import torch

# ========================
# 1. Amino Acid Vocabulary
# ========================
# Maps 3-letter amino acid codes to integer indices and vice versa.
aa_to_idx = {
    "ALA": 0, "CYS": 1, "ASP": 2, "GLU": 3, "PHE": 4,
    "GLY": 5, "HIS": 6, "ILE": 7, "LYS": 8, "LEU": 9,
    "MET": 10, "ASN": 11, "PRO": 12, "GLN": 13, "ARG": 14,
    "SER": 15, "THR": 16, "VAL": 17, "TRP": 18, "TYR": 19,
    "UNK": 20  # Unknown or masked residue
}
idx_to_aa = {v: k for k, v in aa_to_idx.items()}  # Reverse mapping
UNK_IDX = aa_to_idx["UNK"]  # Constant for unknown token

# ========================
# 2. Utilities
# ========================

def seq_to_padded_indices(seq: str, max_len: int) -> np.ndarray:
    """
    Convert an amino acid sequence to integer indices.
    Pads with UNK_IDX if shorter than max_len or truncates if longer.
    
    Args:
        seq: Amino acid sequence string
        max_len: Desired sequence length

    Returns:
        indices: [max_len] np.ndarray of integers
    """
    indices = [aa_to_idx.get(res, UNK_IDX) for res in seq[:max_len]]
    if len(indices) < max_len:
        indices += [UNK_IDX] * (max_len - len(indices))
    return np.array(indices)


def load_chain(chain_data: dict, seq_len: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    Convert a chain to token indices and geometric features:
    - distance to next CA atom
    - XY-plane angle
    - YZ-plane angle
    - XZ-plane angle
    
    Returns:
        seq_indices: [seq_len] int array
        features: [seq_len, 4] float array
            - features[:, 0] = distance to next CA
            - features[:, 1] = XY-plane angle (degrees)
            - features[:, 2] = YZ-plane angle (degrees)
            - features[:, 3] = XZ-plane angle (degrees)
    """
    # Convert amino acid sequence to indices
    seq_indices = seq_to_padded_indices(chain_data["sequence"], seq_len)

    # Extract CA coordinates
    CA_coords = []
    for res in chain_data["coordinates"]:
        ca = res.get("CA", [0.0, 0.0, 0.0])
        CA_coords.append(np.array(ca))
    
    # Pad to seq_len
    while len(CA_coords) < seq_len:
        CA_coords.append(np.zeros(3))
    CA_coords = np.stack(CA_coords[:seq_len])  # [seq_len, 3]

    # Initialize feature array
    features = np.zeros((seq_len, 4))

    for i in range(seq_len - 1):
        delta = CA_coords[i+1] - CA_coords[i]
        dx, dy, dz = delta

        # Distance
        dist = np.linalg.norm(delta)

        # XY-plane angle (radians, normalized to [0, 2π])
        xy_angle = np.arctan2(dy, dx) % (2 * np.pi)

        # YZ-plane angle (radians, normalized to [0, 2π])
        yz_angle = np.arctan2(dz, dy) % (2 * np.pi)

        # XZ-plane angle (radians, normalized to [0, 2π])
        xz_angle = np.arctan2(dz, dx) % (2 * np.pi)

        features[i] = np.array([dist, xy_angle, yz_angle, xz_angle])

    # Last residue has no next CA
    features[-1] = np.zeros(4)

    return seq_indices, features



# ========================
# 3. Batch Generator
# ========================

# Updated batch_generator
def batch_generator(files, batch_size, max_len=1000):
    sequences, features, masks = [], [], []

    for file_path in files:
        with open(file_path) as f:
            data = json.load(f)
        for chains in data.values():
            for chain_data in chains.values():
                seq = chain_data["sequence"]
                if len(seq) == 0:
                    continue  # skip zero-length sequences

                # Truncate or pad sequence
                seq_len = min(len(seq), max_len)
                seq_indices, feat = load_chain(chain_data, seq_len)

                # Mask of valid residues
                mask = np.ones(seq_len, dtype=np.float32)

                if seq_len < max_len:
                    pad_len = max_len - seq_len
                    seq_indices = np.pad(seq_indices, (0, pad_len), constant_values=UNK_IDX)
                    feat = np.pad(feat, ((0, pad_len), (0, 0)), constant_values=0.0)
                    mask = np.pad(mask, (0, pad_len), constant_values=0.0)

                sequences.append(seq_indices)
                features.append(feat)
                masks.append(mask)

                if len(sequences) == batch_size:
                    yield torch.tensor(np.stack(sequences), dtype=torch.long), \
                          torch.tensor(np.stack(features), dtype=torch.float32), \
                          torch.tensor(np.stack(masks), dtype=torch.float32)
                    sequences, features, masks = [], [], []

    if sequences:
        yield torch.tensor(np.stack(sequences), dtype=torch.long), \
              torch.tensor(np.stack(features), dtype=torch.float32), \
              torch.tensor(np.stack(masks), dtype=torch.float32)


# ========================
# 5. Data Loader
# ========================

def get_dataloader(seq_len=1000, batch_size=8, chunk_folder="extracted_chunks",
                   pattern="extracted_proteins_chunk_*.json"):
    files = sorted(glob.glob(os.path.join(chunk_folder, pattern)))
    while True:
        yield from batch_generator(files, batch_size, seq_len)