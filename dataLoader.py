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


def load_chain(chain_data: dict, seq_len: int) -> Tuple[np.ndarray, List[List[float]]]:
    """
    Converts one chain from JSON data to token indices and flattened coordinates.
    
    Args:
        chain_data: Dict with "sequence" and "coordinates"
        seq_len: Max sequence length
    
    Returns:
        seq_indices: [seq_len] integer indices
        coords: [seq_len, 9] float list of backbone coordinates (N, CA, C per residue)
        N : the amide nitrogen atom.
        CA : the alpha carbon atom (central carbon of the amino acid).
        C : the carbonyl carbon atom.
        only really need to use one of these, unless we later decide tto care about orientation. but for now i am using all 3 as it will get changed later anyways.
    """
    # Convert amino acid sequence to indices
    seq_indices = seq_to_padded_indices(chain_data["sequence"], seq_len)

    # Flatten coordinates for each residue
    coord_list = []
    for res in chain_data["coordinates"]:
        res_coords = []
        for atom in ["N", "CA", "C"]:  # Backbone atoms
            res_coords.extend(res.get(atom, [0.0, 0.0, 0.0]))  # Use [0,0,0] if missing
        coord_list.append(res_coords)

    # Pad coordinates if sequence is shorter than seq_len
    while len(coord_list) < seq_len:
        coord_list.append([0.0] * 9)

    return seq_indices, coord_list[:seq_len]  # Trim to seq_len if longer


# ========================
# 3. Batch Generator
# ========================

def batch_generator(files: List[str], batch_size: int, seq_len: int) -> Generator[Tuple[torch.Tensor, torch.Tensor], None, None]:
    """
    Infinite generator that yields batches of sequences and coordinates.
    
    Args:
        files: List of JSON file paths
        batch_size: Number of sequences per batch
        seq_len: Length to pad/truncate sequences

    Yields:
        x_tokens: [B, L] long tensor of amino acid indices
        coords: [B, L, 9] float tensor of coordinates
    """
    sequences, coords = [], []

    for file_path in files:
        with open(file_path) as f:
            data = json.load(f)
        for chains in data.values():
            for chain_data in chains.values():
                seq_indices, coord_list = load_chain(chain_data, seq_len)
                sequences.append(seq_indices)
                coords.append(coord_list)

                if len(sequences) == batch_size:
                    # Yield batch as torch tensors
                    yield torch.tensor(np.stack(sequences), dtype=torch.long), \
                          torch.tensor(np.stack(coords), dtype=torch.float32)
                    sequences, coords = [], []

    # Yield any leftover partial batch
    if sequences:
        yield torch.tensor(np.stack(sequences), dtype=torch.long), \
              torch.tensor(np.stack(coords), dtype=torch.float32)


# ========================
# 4. Coordinate Utility
# ========================

def zero_start_coords(coords: torch.Tensor) -> torch.Tensor:
    """
    Shift all coordinates so the first residue is at the origin.
    
    Args:
        coords: [B, L, 9] tensor of residue coordinates

    Returns:
        coords_zeroed: [B, L, 9] tensor with first residue at origin
    """
    return coords - coords[:, 0:1, :]  # Broadcast subtraction


# ========================
# 5. Data Loader
# ========================

def get_dataloader(seq_len: int, batch_size: int, chunk_folder: str = "extracted_chunks",
                   pattern: str = "extracted_proteins_chunk_*.json") -> Generator[Tuple[torch.Tensor, torch.Tensor], None, None]:
    """
    Returns an infinite generator of batches for training/evaluation.
    
    Args:
        seq_len: Length to pad/truncate sequences
        batch_size: Number of sequences per batch
        chunk_folder: Folder containing JSON data chunks
        pattern: File name pattern to match

    Returns:
        Generator yielding [x_tokens, coords] batches
    """
    files = sorted(glob.glob(os.path.join(chunk_folder, pattern)))
    while True:
        yield from batch_generator(files, batch_size, seq_len)
