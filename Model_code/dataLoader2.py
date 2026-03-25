'''
Summary of code:
This file handles loading protein structure data from JSON chunks and producing
batches of sequences, backbone coordinates, and masks for training and evaluation.
It is also contains some utility functions for procesing data.
'''

import os
import json
import glob
import random
import numpy as np
import torch

THREE_TO_ONE = {
    'ALA': 'A', 'CYS': 'C', 'ASP': 'D', 'GLU': 'E', 'PHE': 'F',
    'GLY': 'G', 'HIS': 'H', 'ILE': 'I', 'LYS': 'K', 'LEU': 'L',
    'MET': 'M', 'ASN': 'N', 'PRO': 'P', 'GLN': 'Q', 'ARG': 'R',
    'SER': 'S', 'THR': 'T', 'VAL': 'V', 'TRP': 'W', 'TYR': 'Y',
}
aa_to_idx = {
    "ALA": 0, "CYS": 1, "ASP": 2, "GLU": 3, "PHE": 4,
    "GLY": 5, "HIS": 6, "ILE": 7, "LYS": 8, "LEU": 9,
    "MET": 10, "ASN": 11, "PRO": 12, "GLN": 13, "ARG": 14,
    "SER": 15, "THR": 16, "VAL": 17, "TRP": 18, "TYR": 19,
    "UNK": 20
}
idx_to_aa = {v: k for k, v in aa_to_idx.items()}
UNK_IDX = aa_to_idx["UNK"]


def seq_to_padded_indices(seq, max_len):
    indices = [aa_to_idx.get(res, UNK_IDX) for res in seq[:max_len]]
    if len(indices) < max_len:
        indices += [UNK_IDX] * (max_len - len(indices))
    return np.array(indices)


# For more accurate uses, this should be removed and replacd with the actual oxygen, when loading the data I didnt load the Oxygen positions and used this
# as a make shift cover for when i eventually grab the oxygen data, but then i didn't get to it.

def estimate_oxygen_position(N, CA, C):
    CA_C = C - CA
    CA_C_norm = CA_C / (np.linalg.norm(CA_C) + 1e-8)
    C_N = N - C
    C_N_norm = C_N / (np.linalg.norm(C_N) + 1e-8)
    O_dir = C_N_norm - np.dot(C_N_norm, CA_C_norm) * CA_C_norm
    O_dir = O_dir / (np.linalg.norm(O_dir) + 1e-8)
    return C + 1.23 * O_dir

# Main loading and extracting function for sequence data

def load_chain(chain_data, seq_len, chain_id=None):
    seq = chain_data["sequence"]
    actual_len = min(len(seq), seq_len)
    seq_indices = seq_to_padded_indices(seq, seq_len)

    backbone_coords = np.zeros((seq_len, 4, 3), dtype=np.float32)
    for i, res in enumerate(chain_data["coordinates"][:actual_len]):
        N = np.array(res.get("N", [0.0, 0.0, 0.0]))
        CA = np.array(res.get("CA", [0.0, 0.0, 0.0]))
        C = np.array(res.get("C", [0.0, 0.0, 0.0]))

        backbone_coords[i, 0] = N
        backbone_coords[i, 1] = CA
        backbone_coords[i, 2] = C

        if "O" in res:
            backbone_coords[i, 3] = np.array(res["O"])
        elif not (np.allclose(N, 0.0) or np.allclose(CA, 0.0) or np.allclose(C, 0.0)):
            backbone_coords[i, 3] = estimate_oxygen_position(N, CA, C)

    mask = np.zeros(seq_len, dtype=np.float32)
    mask[:actual_len] = 1.0

    if chain_id is not None:
        residue_idx = np.zeros(seq_len, dtype=np.int32)
        residue_idx[:actual_len] = 100 * chain_id + np.arange(actual_len)
        chain_encoding = np.full(seq_len, chain_id, dtype=np.int32)
        return seq_indices, backbone_coords, mask, residue_idx, chain_encoding

    return seq_indices, backbone_coords, mask

def _build_batch(sequences, coords_list, masks, residue_indices=None, chain_encodings=None):
    batch = (
        torch.tensor(np.stack(sequences), dtype=torch.long),
        torch.tensor(np.stack(coords_list), dtype=torch.float32),
        torch.tensor(np.stack(masks), dtype=torch.float32),
    )
    if residue_indices is not None:
        batch += (
            torch.tensor(np.stack(residue_indices), dtype=torch.long),
            torch.tensor(np.stack(chain_encodings), dtype=torch.long),
        )
    return batch

# Load all valid chains from the list of JSON files

def batch_generator(files, batch_size, max_len=1000, include_chain_info=False, include_names=False):
    all_chains = []
    chain_counter = 0

    for file_path in files:
        with open(file_path) as f:
            data = json.load(f)

        for protein_id, chains in data.items():
            for chain_id, chain_data in chains.items():
                if len(chain_data["sequence"]) == 0:
                    continue

                if include_chain_info:
                    result = load_chain(chain_data, max_len, chain_counter)
                    seq_indices, backbone, mask, res_idx, chain_enc = result
                else:
                    seq_indices, backbone, mask = load_chain(chain_data, max_len)
                    res_idx, chain_enc = None, None

                if np.all(seq_indices == UNK_IDX):
                    continue
                if np.allclose(backbone[:int(mask.sum())], 0.0):
                    continue

                all_chains.append({
                    'seq': seq_indices, 'coords': backbone, 'mask': mask,
                    'res_idx': res_idx, 'chain_enc': chain_enc,
                    'name': (protein_id, chain_id),
                })
                chain_counter += 1

    print(f"  Total valid chains loaded: {len(all_chains)}")

    random.shuffle(all_chains)

    sequences, coords_list, masks = [], [], []
    residue_indices, chain_encodings = [], []
    names_list = []

    for chain in all_chains:
        sequences.append(chain['seq'])
        coords_list.append(chain['coords'])
        masks.append(chain['mask'])
        names_list.append(chain['name'])
        print(f"  Loaded: {chain['name'][0]} chain {chain['name'][1]} (length {int(chain['mask'].sum())})")

        if include_chain_info:
            residue_indices.append(chain['res_idx'])
            chain_encodings.append(chain['chain_enc'])

        if len(sequences) == batch_size:
            batch = _build_batch(
                sequences, coords_list, masks,
                residue_indices if include_chain_info else None,
                chain_encodings if include_chain_info else None,
            )
            yield (batch, names_list) if include_names else batch
            sequences, coords_list, masks, names_list = [], [], [], []
            if include_chain_info:
                residue_indices, chain_encodings = [], []

    if sequences:
        batch = _build_batch(
            sequences, coords_list, masks,
            residue_indices if include_chain_info else None,
            chain_encodings if include_chain_info else None,
        )
        yield (batch, names_list) if include_names else batch


def get_dataloader(seq_len=1000, batch_size=8, chunk_folder="extracted_chunks",
                   pattern="extracted_proteins_chunk_*.json", max_files=16,
                   include_chain_info=False, include_names=False):
    files = sorted(glob.glob(os.path.join(chunk_folder, pattern)))[:max_files]
    print(f"Loading {len(files)} chunk files...")
    if not files:
        raise FileNotFoundError(f"No files found matching pattern: {pattern}")
    random.shuffle(files)
    while True:
        yield from batch_generator(files, batch_size, seq_len, include_chain_info, include_names)


class DataLoaderWrapper:
    def __init__(self, seq_len=1000, batch_size=16, chunk_folder="extracted_chunks",
                 pattern="extracted_proteins_chunk_00020.json", max_files=16,
                 include_chain_info=False, include_names=False):
        self.seq_len = seq_len
        self.batch_size = batch_size
        self.chunk_folder = chunk_folder
        self.pattern = pattern
        self.max_files = max_files
        self.include_chain_info = include_chain_info
        self.include_names = include_names
        self.reset()

    def reset(self):
        self.generator = get_dataloader(
            self.seq_len, self.batch_size, self.chunk_folder,
            self.pattern, self.max_files, self.include_chain_info, self.include_names
        )

    def __iter__(self):
        return self

    def __next__(self):
        try:
            return next(self.generator)
        except StopIteration:
            self.reset()
            return next(self.generator)

# Testing code

if __name__ == "__main__":
    loader = DataLoaderWrapper(seq_len=128, batch_size=8, chunk_folder="evaluation_chunks",
                               max_files=1, include_chain_info=True, include_names=True)
    (seq, coords, mask, res_idx, chain_enc), names = next(loader)
    print(f"Seq: {seq.shape}, Coords: {coords.shape}, Mask: {mask.shape}")
    print(f"Residue idx: {res_idx.shape}, Chain enc: {chain_enc.shape}")
    print(f"Names: {names}")