'''
Honestly this might get deprecated, and I have no idea how to deal with that.
'''
import types
import torch
import torch.utils.checkpoint as checkpoint
from transformers import EsmForProteinFolding, EsmTokenizer
from transformers.modeling_outputs import BaseModelOutputWithCrossAttentions
from Model_code.dataLoader2 import UNK_IDX, idx_to_aa, THREE_TO_ONE


def _layerwise_checkpointed_encoder_forward(
    self, hidden_states, attention_mask=None, head_mask=None,
    encoder_hidden_states=None, encoder_attention_mask=None, **kwargs,
):
    """
    Drop-in replacement for EsmEncoder.forward — copied verbatim (signature
    and loop body, confirmed against the actual installed transformers
    source) except each transformer layer is wrapped in its own
    torch.utils.checkpoint.checkpoint() call.

    Why this is needed: this installed version of EsmEncoder sets a
    self.gradient_checkpointing flag in __init__ but never actually checks it
    in forward() — so calling the standard HF .gradient_checkpointing_enable()
    API silently does nothing here. Wrapping the whole esm(...) call in a
    single outer checkpoint only saves memory around that call — internally,
    its backward still has to recompute and hold activations for all ~30+
    layers at once, which is the likely actual peak-memory moment.
    Checkpointing per layer bounds that peak to roughly one layer's
    activations at a time, at the cost of extra recompute.

    Only this submodule's forward is replaced — EsmModel.forward (embeddings,
    attention-mask extension, everything else) is untouched.
    """
    for i, layer_module in enumerate(self.layer):
        layer_head_mask = head_mask[i] if head_mask is not None else None
        if hidden_states.requires_grad:
            hidden_states = checkpoint.checkpoint(
                lambda hs, lhm=layer_head_mask: layer_module(
                    hs,
                    attention_mask=attention_mask,
                    head_mask=lhm,
                    encoder_hidden_states=encoder_hidden_states,
                    encoder_attention_mask=encoder_attention_mask,
                    **kwargs,
                ),
                hidden_states,
                use_reentrant=False,
            )
        else:
            hidden_states = layer_module(
                hidden_states,
                attention_mask=attention_mask,
                head_mask=layer_head_mask,
                encoder_hidden_states=encoder_hidden_states,
                encoder_attention_mask=encoder_attention_mask,
                **kwargs,
            )

    if self.emb_layer_norm_after:
        hidden_states = self.emb_layer_norm_after(hidden_states)

    return BaseModelOutputWithCrossAttentions(last_hidden_state=hidden_states)


class esmfold_predictor:
    def __init__(self, device="cuda", use_layerwise_checkpoint=True, trunk_chunk_size=64):
        print("Loading ESMFold model...")
        self.tokenizer = EsmTokenizer.from_pretrained("facebook/esmfold_v1")
        self.model = EsmForProteinFolding.from_pretrained(
            "facebook/esmfold_v1",
            low_cpu_mem_usage=True,
        )
        self.model = self.model.half()
        self.model.eval()
        self.model.to(device)
        self.device = device
        for param in self.model.parameters():
            param.requires_grad = False

        # Real per-layer gradient checkpointing for the ESM-2 backbone — see
        # docstring above for why this can't just use HF's built-in API here.
        if use_layerwise_checkpoint:
            self.model.esm.encoder.forward = types.MethodType(
                _layerwise_checkpointed_encoder_forward, self.model.esm.encoder
            )

        # Chunks the trunk's triangular self-attention along the sequence
        # dimension — official memory lever from EsmFoldingTrunk.set_chunk_size,
        # trades speed for roughly O(L) instead of O(L^2) memory in that part.
        # Lower = less memory, more recompute passes. None disables chunking.
        if trunk_chunk_size is not None:
            self.model.trunk.set_chunk_size(trunk_chunk_size)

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
            with torch.autocast(self.device, dtype=torch.float16):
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
        except Exception as e:
            import traceback
            traceback.print_exc()
            raise