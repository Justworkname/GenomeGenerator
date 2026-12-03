'''
pdbDataLoader.py
================
Drop-in replacement for DataLoaderWrapper that reads raw PDB files instead of
JSON chunk files. Designed to slot directly into runEvaluateRepeat.py with a
one-line swap.

Matches dataLoader2.py exactly in:
  - aa_to_idx / UNK_IDX mapping (3-letter codes, UNK=20)
  - coordinate tensor shape  [seq_len, 4, 3]  →  N=0, CA=1, C=2, O=3
  - oxygen estimation fallback (same function as dataLoader2.py)
  - batch tuple:  (x_tokens, coords, mask, residue_idx, chain_encoding)
  - yield format: (batch, names)  where names = [(protein_id, chain_id), ...]

Usage — replace DataLoaderWrapper in runEvaluateRepeat.py:

    from pdbDataLoader import PDBDataLoaderWrapper

    dataloader = PDBDataLoaderWrapper(
        pdb_dir="evaluation_pdb",   # folder with .pdb / .ent files
        seq_len=128,
        batch_size=1,
        max_files=None,             # None = all files
        include_chain_info=True,
        include_names=True,
        chain_id=None,              # None = all chains; "A" = chain A only
    )
'''

import os
import glob
import random
import numpy as np
import torch
from pathlib import Path
from typing import Optional, List, Tuple, Dict

# ── index tables — must match dataLoader2.py exactly ────────────────────────
aa_to_idx = {
    "ALA": 0, "CYS": 1, "ASP": 2, "GLU": 3, "PHE": 4,
    "GLY": 5, "HIS": 6, "ILE": 7, "LYS": 8, "LEU": 9,
    "MET": 10, "ASN": 11, "PRO": 12, "GLN": 13, "ARG": 14,
    "SER": 15, "THR": 16, "VAL": 17, "TRP": 18, "TYR": 19,
    "UNK": 20
}
idx_to_aa = {v: k for k, v in aa_to_idx.items()}
UNK_IDX   = aa_to_idx["UNK"]   # 20

# Backbone atom order: index 0=N, 1=CA, 2=C, 3=O
BACKBONE_ATOMS = ['N', 'CA', 'C', 'O']


# ── oxygen fallback — identical to dataLoader2.py ────────────────────────────
def estimate_oxygen_position(N, CA, C):
    CA_C      = C - CA
    CA_C_norm = CA_C / (np.linalg.norm(CA_C) + 1e-8)
    C_N       = N - C
    C_N_norm  = C_N / (np.linalg.norm(C_N) + 1e-8)
    O_dir     = C_N_norm - np.dot(C_N_norm, CA_C_norm) * CA_C_norm
    O_dir     = O_dir / (np.linalg.norm(O_dir) + 1e-8)
    return C + 1.23 * O_dir


# ── PDB parser ────────────────────────────────────────────────────────────────
def _parse_pdb(pdb_path: str, chain_id_filter: Optional[str] = None) -> Dict[str, dict]:
    """
    Parse a PDB file into a dict keyed by chain ID.

    Each value:
        {
            'residues' : list of (res_seq_num, ins_code, three_letter_aa),
            'atoms'    : dict (chain, res_seq, ins_code) -> {atom_name: np.ndarray [3]}
        }

    Only standard ATOM records are read (plus MSE HETATM mapped to MET).
    Non-standard residues are skipped.
    Alternate locations: only the first occurrence of each atom is kept.
    """
    raw_atoms: Dict[tuple, Dict[str, np.ndarray]] = {}
    res_order: List[tuple] = []
    res_name_map: Dict[tuple, str] = {}

    with open(pdb_path, 'r') as fh:
        for line in fh:
            is_atom   = line.startswith('ATOM  ')
            is_hetatm = line.startswith('HETATM')
            if not (is_atom or is_hetatm):
                continue

            res_name_raw = line[17:20].strip()

            # For HETATM, only accept MSE (selenomethionine) mapped to MET
            if is_hetatm and res_name_raw != 'MSE':
                continue

            atom_name = line[12:16].strip()
            if atom_name not in BACKBONE_ATOMS:
                continue

            chain = line[21].strip()
            if chain_id_filter is not None and chain != chain_id_filter:
                continue

            res_name = 'MET' if res_name_raw == 'MSE' else res_name_raw
            if res_name not in aa_to_idx:
                continue

            try:
                res_seq  = int(line[22:26].strip())
                ins_code = line[26].strip()   # insertion code (often blank)
                x = float(line[30:38])
                y = float(line[38:46])
                z = float(line[46:54])
            except ValueError:
                continue

            key = (chain, res_seq, ins_code)
            if key not in raw_atoms:
                raw_atoms[key] = {}
                res_order.append(key)
                res_name_map[key] = res_name

            # Keep first occurrence only (ignores alternate location codes)
            if atom_name not in raw_atoms[key]:
                raw_atoms[key][atom_name] = np.array([x, y, z], dtype=np.float32)

    # ── group by chain, require at least N + CA + C ───────────────────────
    chains: Dict[str, dict] = {}
    for key in res_order:
        chain, res_seq, ins_code = key
        atom_dict = raw_atoms[key]

        if not all(a in atom_dict for a in ('N', 'CA', 'C')):
            continue   # incomplete backbone — skip

        if chain not in chains:
            chains[chain] = {'residues': [], 'atoms': {}}
        chains[chain]['residues'].append((res_seq, ins_code, res_name_map[key]))
        chains[chain]['atoms'][key] = atom_dict

    return chains


# ── build tensors for one chain — mirrors load_chain() in dataLoader2.py ─────
def _chain_to_tensors(chain_id: str, chain_data: dict,
                      seq_len: int, chain_counter: int) -> Optional[tuple]:
    """
    Returns (seq_indices, backbone_coords, mask, residue_idx, chain_encoding)
    as numpy arrays, or None if the chain has fewer than 10 valid residues.
    """
    residues = chain_data['residues']   # list of (res_seq, ins_code, three_letter)
    atoms    = chain_data['atoms']      # (chain, res_seq, ins_code) -> {atom: xyz}
    L        = len(residues)

    if L < 10:
        return None

    actual_len = min(L, seq_len)

    # ── token indices ─────────────────────────────────────────────────────
    seq_indices = np.full(seq_len, UNK_IDX, dtype=np.int64)
    for i, (_, _, three_letter) in enumerate(residues[:actual_len]):
        seq_indices[i] = aa_to_idx.get(three_letter, UNK_IDX)

    # ── backbone coordinates [seq_len, 4, 3] ─────────────────────────────
    backbone_coords = np.zeros((seq_len, 4, 3), dtype=np.float32)

    for i, (res_seq, ins_code, _) in enumerate(residues[:actual_len]):
        key      = (chain_id, res_seq, ins_code)
        ad       = atoms.get(key, {})
        if not ad:
            continue

        N  = ad.get('N',  np.zeros(3, dtype=np.float32))
        CA = ad.get('CA', np.zeros(3, dtype=np.float32))
        C  = ad.get('C',  np.zeros(3, dtype=np.float32))

        backbone_coords[i, 0] = N    # index 0 = N
        backbone_coords[i, 1] = CA   # index 1 = CA  (used for RMSD/TM-score)
        backbone_coords[i, 2] = C    # index 2 = C

        if 'O' in ad:
            backbone_coords[i, 3] = ad['O']
        elif not (np.allclose(N, 0.0) or np.allclose(CA, 0.0) or np.allclose(C, 0.0)):
            # Same fallback as dataLoader2.py
            backbone_coords[i, 3] = estimate_oxygen_position(N, CA, C)

    # ── mask ──────────────────────────────────────────────────────────────
    mask = np.zeros(seq_len, dtype=np.float32)
    mask[:actual_len] = 1.0

    # ── residue_idx and chain_encoding — mirrors dataLoader2.py ──────────
    residue_idx    = np.zeros(seq_len, dtype=np.int32)
    chain_encoding = np.full(seq_len, chain_counter, dtype=np.int32)
    residue_idx[:actual_len] = 100 * chain_counter + np.arange(actual_len)

    return seq_indices, backbone_coords, mask, residue_idx, chain_encoding


# ── batch builder — mirrors _build_batch() in dataLoader2.py ─────────────────
def _build_batch(samples: list) -> tuple:
    sequences, coords_list, masks = [], [], []
    residue_indices, chain_encodings = [], []

    for seq, coords, mask, res_idx, chain_enc in samples:
        sequences.append(seq)
        coords_list.append(coords)
        masks.append(mask)
        residue_indices.append(res_idx)
        chain_encodings.append(chain_enc)

    return (
        torch.tensor(np.stack(sequences),       dtype=torch.long),
        torch.tensor(np.stack(coords_list),     dtype=torch.float32),
        torch.tensor(np.stack(masks),           dtype=torch.float32),
        torch.tensor(np.stack(residue_indices), dtype=torch.long),
        torch.tensor(np.stack(chain_encodings), dtype=torch.long),
    )


# ── main wrapper class ────────────────────────────────────────────────────────
class DataLoaderWrapper:
    """
    Drop-in replacement for DataLoaderWrapper that reads raw PDB files.

    Parameters
    ----------
    pdb_dir : str
        Folder containing .pdb or .ent files.
    seq_len : int
        Pad / truncate all chains to this length.
    batch_size : int
        Chains per batch (keep at 1 for evaluation to avoid OOM).
    max_files : int or None
        Cap on the number of PDB files loaded. None = all files.
    include_chain_info : bool
        Kept for API compatibility — chain info is always included.
    include_names : bool
        If True (default), yield (batch, names); else yield batch.
    shuffle : bool
        Shuffle chains before each full pass.
    chain_id : str or None
        If set, load only this chain from every file (e.g. "A").
    """

    def __init__(
        self,
        chunk_folder: str,
        seq_len: int = 128,
        batch_size: int = 1,
        max_files: Optional[int] = None,
        include_chain_info: bool = True,
        include_names: bool = True,
        shuffle: bool = True,
        chain_id: Optional[str] = None,
    ):
        self.seq_len       = seq_len
        self.batch_size    = batch_size
        self.include_names = include_names
        self.shuffle       = shuffle

        chunk_folder = Path(chunk_folder)
        if not chunk_folder.exists():
            raise FileNotFoundError(f"PDB directory not found: {chunk_folder}")

        files = sorted(chunk_folder.glob('*.pdb')) + sorted(chunk_folder.glob('*.ent'))
        if not files:
            raise FileNotFoundError(f"No .pdb/.ent files found in {chunk_folder}")
        if max_files is not None:
            files = files[:max_files]

        print(f"[PDBDataLoaderWrapper] Found {len(files)} PDB file(s) in {chunk_folder}")

        # ── parse all files into a flat list of chains ────────────────────
        self._samples: List[dict] = []
        chain_counter = 0

        for fpath in files:
            protein_id = fpath.stem
            try:
                parsed_chains = _parse_pdb(str(fpath), chain_id_filter=chain_id)
            except Exception as e:
                print(f"  WARNING: could not parse {fpath.name}: {e}")
                continue

            for cid, chain_data in parsed_chains.items():
                result = _chain_to_tensors(cid, chain_data, seq_len, chain_counter)
                if result is None:
                    print(f"  Skipping {protein_id} chain {cid} "
                          f"(< 10 residues after backbone filtering)")
                    continue

                seq_indices, backbone_coords, mask, res_idx, chain_enc = result
                actual_len = int(mask.sum())

                # Same sanity checks as dataLoader2.py batch_generator
                if np.all(seq_indices == UNK_IDX):
                    print(f"  Skipping {protein_id} chain {cid} (all UNK tokens)")
                    continue
                if np.allclose(backbone_coords[:actual_len], 0.0):
                    print(f"  Skipping {protein_id} chain {cid} (all-zero coords)")
                    continue

                self._samples.append({
                    'tensors': (seq_indices, backbone_coords, mask, res_idx, chain_enc),
                    'name':    (protein_id, cid),
                })
                chain_counter += 1

        if not self._samples:
            raise RuntimeError(
                "No valid chains found. Verify your PDB files contain standard "
                "ATOM records with N, CA, C backbone atoms for known residues.")

        print(f"[PDBDataLoaderWrapper] Loaded {len(self._samples)} valid chain(s)")

        self._idx = 0
        if self.shuffle:
            random.shuffle(self._samples)

    # ── iterator protocol — infinite wrap-around, same as DataLoaderWrapper ─
    def __iter__(self):
        return self

    def __next__(self):
        if self._idx >= len(self._samples):
            self._idx = 0
            if self.shuffle:
                random.shuffle(self._samples)

        batch_samples, batch_names = [], []
        while len(batch_samples) < self.batch_size and self._idx < len(self._samples):
            entry = self._samples[self._idx]
            batch_samples.append(entry['tensors'])
            batch_names.append(entry['name'])
            self._idx += 1

        batch = _build_batch(batch_samples)

        if self.include_names:
            return batch, batch_names
        return batch

    def __len__(self):
        """Total number of chains (not batches)."""
        return len(self._samples)


# ── quick smoke-test: python pdbDataLoader.py <chunk_folder> ──────────────────────
if __name__ == "__main__":
    import sys
    chunk_folder = sys.argv[1] if len(sys.argv) > 1 else "evaluation_pdb"

    loader = PDBDataLoaderWrapper(
        chunk_folder=chunk_folder,
        seq_len=128,
        batch_size=1,
        include_chain_info=True,
        include_names=True,
    )

    (seq, coords, mask, res_idx, chain_enc), names = next(loader)
    print(f"\nSeq shape:          {seq.shape}        dtype={seq.dtype}")
    print(f"Coords shape:       {coords.shape}   dtype={coords.dtype}")
    print(f"Mask shape:         {mask.shape}      dtype={mask.dtype}")
    print(f"Residue idx shape:  {res_idx.shape}   dtype={res_idx.dtype}")
    print(f"Chain enc shape:    {chain_enc.shape}  dtype={chain_enc.dtype}")
    print(f"Names:              {names}")
    print(f"Valid residues:     {int(mask[0].sum())}")
    print(f"First 5 tokens:     {seq[0, :5].tolist()}  "
          f"(ALA=0 GLY=5 MET=10 etc.)")
    print(f"N  coords [res 0]:  {coords[0, 0, 0, :].tolist()}")
    print(f"CA coords [res 0]:  {coords[0, 0, 1, :].tolist()}")
    print(f"C  coords [res 0]:  {coords[0, 0, 2, :].tolist()}")
    print(f"O  coords [res 0]:  {coords[0, 0, 3, :].tolist()}")