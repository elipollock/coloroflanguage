"""Thin wrapper around a Hugging Face causal LM that exposes residual-stream activations.

hidden_states[L] is the residual stream *entering* block L (TransformerLens: blocks.L.hook_resid_pre);
the last entry is the output of the final block. A BOS token is always prepended, because
position 0 behaves very differently from every other position and SAEs are trained with it.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from .config import MODELS


@dataclass
class TokenStates:
    pieces: list[str]        # text slice per token; "".join(pieces) == the (truncated) input
    states: np.ndarray       # [n_tokens, n_layers + 1, d_model], BOS removed


class LM:
    def __init__(self, name: str = "gpt2", device: str | None = None):
        self.name = name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        repo = MODELS.get(name, name)
        self.tok = AutoTokenizer.from_pretrained(repo)
        self.model = AutoModel.from_pretrained(repo, dtype=torch.float32).to(self.device).eval()
        self.bos = self.tok.bos_token_id
        if self.bos is None:
            raise ValueError(f"{name} has no BOS token")
        cfg = self.model.config
        self.max_tokens = min(2048, getattr(cfg, "n_positions", None) or getattr(cfg, "max_position_embeddings", 1024))

    def _encode(self, text: str, max_tokens: int | None = None):
        enc = self.tok(text, add_special_tokens=False, return_offsets_mapping=True)
        ids, offsets = enc["input_ids"], enc["offset_mapping"]
        limit = (max_tokens or self.max_tokens) - 1
        return ids[:limit], offsets[:limit]

    @torch.no_grad()
    def _run(self, batch_ids: list[list[int]]) -> tuple[torch.Tensor, list[int]]:
        """Run a batch (BOS prepended, right padded). Returns [B, layers+1, T, d] and lengths."""
        lens = [len(x) + 1 for x in batch_ids]
        T = max(lens)
        inp = torch.full((len(batch_ids), T), self.bos, dtype=torch.long)
        mask = torch.zeros((len(batch_ids), T), dtype=torch.long)
        for i, x in enumerate(batch_ids):
            inp[i, 1 : len(x) + 1] = torch.tensor(x, dtype=torch.long)
            mask[i, : len(x) + 1] = 1
        out = self.model(
            input_ids=inp.to(self.device), attention_mask=mask.to(self.device), output_hidden_states=True
        )
        return torch.stack(out.hidden_states, dim=1).float().cpu(), lens

    def last_token_states(self, texts: list[str], batch_size: int = 64) -> np.ndarray:
        """Residual stream at the final token of each text: [n_texts, n_layers + 1, d_model]."""
        chunks = []
        for i in range(0, len(texts), batch_size):
            ids = [self._encode(t)[0] for t in texts[i : i + batch_size]]
            hs, lens = self._run(ids)
            chunks.append(torch.stack([hs[b, :, n - 1] for b, n in enumerate(lens)]).numpy())
        return np.concatenate(chunks)

    def token_states(self, text: str, max_tokens: int | None = None) -> TokenStates:
        """Residual stream at every token of one text."""
        ids, offsets = self._encode(text, max_tokens)
        if not ids:
            return TokenStates([], np.zeros((0, 0, 0), dtype=np.float32))
        hs, _ = self._run([ids])
        # Slice the original text so whitespace travels with the token that follows it
        # and the pieces concatenate back to the input exactly.
        pieces, prev = [], 0
        for _, end in offsets:
            end = max(end, prev)
            pieces.append(text[prev:end])
            prev = end
        return TokenStates(pieces, hs[0, :, 1:].transpose(0, 1).numpy())
