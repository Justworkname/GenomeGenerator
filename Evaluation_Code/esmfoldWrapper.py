'''
Honestly this might get deprecated, and I have no idea how to deal with that.
'''

import torch
from transformers import EsmForProteinFolding, EsmTokenizer
from Model_code.dataLoader2 import UNK_IDX, idx_to_aa, THREE_TO_ONE

class esmfold_predictor:
    def __init__(self, device="cpu"):
        print("Loading ESMFold model...")
        self.tokenizer = EsmTokenizer.from_pretrained("facebook/esmfold_v1")
        self.model = EsmForProteinFolding.from_pretrained("facebook/esmfold_v1")
        self.model.eval()
        self.model.to(device)
        self.device = device

    def indices_to_sequence(self, indices):
        seq = []
        for idx in indices:
            idx_int = int(idx)
            if idx_int == UNK_IDX:
                continue
            three_letter = idx_to_aa.get(idx_int, 'UNK')
            seq.append(THREE_TO_ONE.get(three_letter, 'X'))
        return ''.join(seq)

    @torch.no_grad()
    def predict_structure(self, sequence):

        if len(sequence) == 0 or len(sequence) > 400:
            return None, None

        try:
            inputs = self.tokenizer(sequence, return_tensors="pt", add_special_tokens=False)
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            outputs = self.model(**inputs)

            coords = outputs.positions
            if coords.ndim == 5:
                coords = coords[0, 0]
            elif coords.ndim == 4:
                coords = coords[0]

            plddt = outputs.plddt
            if plddt.ndim > 1:
                plddt = plddt[0]

            return coords, plddt
        except Exception:
            return None, None