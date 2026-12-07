"""Gemma causal next-exon pointer decoders for BOS and candidate prefixes."""

import torch
from torch import nn
from torch.nn import functional as F
from transformers import Gemma2Config, Gemma2Model

from .structure import CandidateContextOverflow, best_paths, orient


def exon_summary(values, intervals):
    """Gather first, last and mean encoder vectors and log length per exon."""
    bounds = torch.as_tensor(intervals, device=values.device, dtype=torch.long).reshape(-1, 2)
    start, end = bounds.unbind(dim=-1)
    prefix = F.pad(values.float().cumsum(dim=0), (0, 0, 1, 0))
    lengths = end - start
    means = ((prefix[end] - prefix[start]) / lengths[:, None]).to(values.dtype)
    return torch.cat((values[start], values[end - 1], means, lengths.float().log1p()[:, None].to(values.dtype)), dim=-1)


class ExonPointer(nn.Module):
    width = 768

    def __init__(self, encoder_width, config, candidate_prefix):
        super().__init__()
        self.context = int(config["context"])
        self.candidate_prefix = candidate_prefix
        self.exon_embedding = nn.Linear(3 * encoder_width + 1, self.width)
        self.bos = nn.Embedding(1, self.width)
        self.gen = nn.Embedding(1, self.width) if candidate_prefix else None
        heads = int(config["num_attention_heads"])
        if self.context < 1 or self.width % heads or (self.width // heads) % 2:
            raise ValueError("Invalid pointer context or Gemma attention dimensions")
        model_config = Gemma2Config(
            vocab_size=1,
            hidden_size=self.width,
            intermediate_size=int(config["intermediate_size"]),
            num_hidden_layers=4,
            num_attention_heads=heads,
            num_key_value_heads=heads,
            head_dim=self.width // heads,
            max_position_embeddings=self.context,
            sliding_window=self.context,
            query_pre_attn_scalar=self.width // heads,
            use_cache=False,
            attn_implementation="eager",
        )
        self.decoder = Gemma2Model(model_config)
        # Inputs are learned BOS/GEN vectors or exon embeddings.
        self.decoder.embed_tokens = nn.Identity()

    def embed(self, values, candidates, strand):
        genomic = tuple(orient(exon, len(values), strand) for exon in candidates)
        return self.exon_embedding(exon_summary(values, genomic))

    def prefix(self, keys):
        bos = self.bos.weight.to(keys.dtype)
        if self.gen is None:
            return bos
        return torch.cat((bos, keys, self.gen.weight.to(keys.dtype)), dim=0)

    def _decode(self, embeddings):
        length = embeddings.shape[-2]
        if length > self.context:
            raise CandidateContextOverflow(f"Decoder needs {length} positions with context {self.context}")
        return self.decoder(inputs_embeds=embeddings, use_cache=False, return_dict=True).last_hidden_state

    @staticmethod
    def _valid(bounds, previous_end, first):
        return bounds[:, 0] == first if previous_end is None else bounds[:, 0] > previous_end

    def teacher_forced(self, keys, candidates, references):
        """Average supervised steps per isoform, then average the isoforms."""
        prefix = self.prefix(keys)
        bounds = torch.as_tensor(candidates, dtype=torch.long, device=keys.device)
        indices = {interval: index for index, interval in enumerate(candidates)}
        losses, predictions = [], []
        for chain in references:
            target = torch.tensor([indices[exon] for exon in chain], dtype=torch.long, device=keys.device)
            history = keys.index_select(0, target[:-1])
            queries = self._decode(torch.cat((prefix, history), dim=0).unsqueeze(0))[0, len(prefix) - 1:]
            logits = (queries @ keys.T).float()
            allowed = bounds[:, 0][None, :] > bounds[target[:-1], 1][:, None]
            allowed = torch.cat(((bounds[:, 0] == chain[0][0])[None, :], allowed), dim=0)
            allowed &= bounds[:, 1][None, :] <= chain[-1][1]
            if not bool(allowed.gather(1, target[:, None]).all()):
                raise ValueError("A reference exon violates the teacher-forced coordinate mask")
            logits = logits.masked_fill(~allowed, -torch.inf)
            losses.append(F.cross_entropy(logits, target))
            predictions.append(tuple(candidates[index] for index in logits.argmax(dim=1).tolist()))
        return torch.stack(losses).mean(), predictions

    def beam_search(self, keys, candidates, terminals, k):
        if k < 1:
            raise ValueError("top_k must be positive")
        if not candidates or terminals is None:
            return []
        first, last = terminals
        bounds = torch.as_tensor(candidates, dtype=torch.long, device=keys.device)
        prefix = self.prefix(keys)
        if len(prefix) > self.context:
            raise CandidateContextOverflow(f"Decoder prefix needs {len(prefix)} positions with context {self.context}")
        unfinished = [(0.0, ())]
        complete = []
        while unfinished:
            proposals = []
            for score, indices in unfinished:
                previous_end = candidates[indices[-1]][1] if indices else None
                allowed = self._valid(bounds, previous_end, first) & (bounds[:, 1] <= last)
                if not bool(allowed.any()):
                    continue
                history = keys[list(indices)] if indices else keys[:0]
                query = self._decode(torch.cat((prefix, history), dim=0).unsqueeze(0))[0, -1]
                logits = (keys @ query).float().masked_fill(~allowed, -torch.inf)
                scores = torch.log_softmax(logits, dim=-1)
                terminal = bounds[:, 1] == last
                for pool, mask in ((complete, allowed & terminal), (proposals, allowed & ~terminal)):
                    eligible = mask.nonzero().flatten()
                    order = torch.argsort(scores[eligible], descending=True, stable=True)[:k]
                    for index in eligible[order].tolist():
                        pool.append((score + float(scores[index]), indices + (index,)))
            complete = best_paths(complete, k)
            unfinished = best_paths(proposals, k)
            if len(complete) == k and unfinished and unfinished[0][0] < complete[-1][0]:
                break
        return [(score, tuple(candidates[index] for index in path)) for score, path in complete]
