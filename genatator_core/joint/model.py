"""One ModernGENA encoder with separate joint finding and annotation heads."""

from dataclasses import dataclass
from functools import partial

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from genatator_core.gpt_models import expand_bpe_states_to_nucleotides
from genatator_core.unet import UNET1DSegmentationHead, run_unet_in_chunks_single_sample

from .encoder import JointEncoder
from .junction import JunctionHead
from .pointer import ExonPointer
from .structure import candidate_exons, graph_chains, orient, reference_structure, selected_sites


class EncoderContextOverflow(ValueError):
    """The span needs more BPE positions than its encoder window."""


def binary_loss(logits, targets, mask=None):
    if mask is not None:
        logits, targets = logits[mask.bool()], targets[mask.bool()]
    if logits.numel():
        return F.binary_cross_entropy_with_logits(logits.float(), targets.float())
    return None


class JointFindingModel(nn.Module):
    objectives = ("edge", "region")

    def __init__(self, config, tokenizer):
        super().__init__()
        self.encoder = JointEncoder(config)
        width = self.encoder.hidden_size
        self.edge_head = nn.Linear(width, 4)
        self.region_head = nn.Linear(width, 2)

    def finding(self, batch):
        hidden = self.encoder(batch["input_ids"], batch["attention_mask"], batch.get("token_type_ids"))
        return {"edge": self.edge_head(hidden), "region": self.region_head(hidden)}

    def forward(self, **batch):
        return self.finding(batch)

    def finding_losses(self, outputs, batch):
        labels = batch["labels"]
        mask = batch["labels_mask"]
        losses = {
            "edge": binary_loss(outputs["edge"], labels[..., :4], mask),
            "region": binary_loss(outputs["region"], labels[..., 4:], mask),
        }
        return {name: loss for name, loss in losses.items() if loss is not None}


@dataclass
class SpanPrediction:
    nucleotide_states: torch.Tensor
    transcript_type: torch.Tensor
    sites: torch.Tensor
    filling: torch.Tensor


@dataclass
class SegmentationSupervision:
    losses: dict
    site_targets: object
    filling_targets: object
    inserted_candidates: int
    conditional_chains: list
    candidate_count: int = 0
    longest_reference: int = 0
    decoder_positions: int = 0


class JointSpanModel(JointFindingModel):
    """Expand a single encoder pass and retain its CLS state for transcript type."""

    def __init__(self, config, tokenizer):
        super().__init__(config, tokenizer)
        self.variant = config["variant"]
        self.nucleotide_embedding = nn.Embedding(len(tokenizer), self.encoder.hidden_size)
        self.cls = tokenizer.cls_token_id
        if self.cls is None:
            raise ValueError("Joint transcript classification requires the ModernGENA CLS token")

    def _span_states(self, tokens, allow_long):
        device = self.type_head.weight.device
        ids = tokens.input_ids.to(device)
        content = tokens.content.to(device)
        important = content[0].nonzero().flatten()
        count = important.numel()
        limit = self.encoder.limit
        if ids.shape[1] > limit and not allow_long:
            raise EncoderContextOverflow(f"Span has {ids.shape[1]} BPE positions. Training context is {limit}.")
        if count == 0:
            raise ValueError("Span has no content BPE tokens")
        begin, end = int(important[0]), int(important[-1]) + 1
        if count != end - begin:
            raise ValueError("Expected ModernGENA framing tokens outside the BPE content")
        capacity = limit - (ids.shape[1] - count)
        if capacity <= 0:
            raise ValueError("No BPE content fits after accounting for special tokens")

        if self.encoder.kind == "amt" and ids.shape[1] > limit:
            # AMT keeps the existing recurrent encoder over the complete span.
            # Its own segment positions and carry state remain native.
            recurrent = self.encoder.backbone.encode_hidden(input_ids=ids, attention_mask=torch.ones_like(ids))
            hidden = recurrent[:, content[0]]
            cls_indices = (ids == self.cls).nonzero()
            if cls_indices.shape[0] != 1:
                raise ValueError("Expected one ModernGENA CLS token in the span")
            cls = recurrent[0, cls_indices[0, 1]]
        else:
            state_chunks, cls_chunks = [], []
            for offset in range(0, count, capacity):
                stop = min(offset + capacity, count)
                frame = torch.cat((ids[:, :begin], ids[:, begin + offset:begin + stop], ids[:, end:]), dim=1)
                position = torch.arange(offset, offset + frame.shape[1], device=device).unsqueeze(0)
                hidden = self.encoder(frame, torch.ones_like(frame), position_ids=position if count > capacity else None)
                state_chunks.append(hidden[:, begin:begin + stop - offset])
                cls_mask = (frame == self.cls).nonzero()
                if cls_mask.shape[0] != 1:
                    raise ValueError("Expected one ModernGENA CLS token per window")
                cls_chunks.append(hidden[0, cls_mask[0, 1]])
            hidden = torch.cat(state_chunks, dim=1)
            cls = torch.stack(cls_chunks).mean(dim=0)
        nucleotide_ids = tokens.nucleotide_ids.to(device).unsqueeze(0)
        expanded, valid = expand_bpe_states_to_nucleotides(
            token_hidden=hidden,
            token_content_mask=torch.ones_like(hidden[..., 0], dtype=torch.bool),
            embedding_repeater=tokens.repeater.to(device).unsqueeze(0),
            letter_level_tokens=nucleotide_ids,
            letter_level_attention_mask=torch.ones_like(nucleotide_ids, dtype=torch.bool),
            letter_level_labels_mask=None,
            nucleotide_embedding=self.nucleotide_embedding,
            context="joint transcript",
        )
        if not bool(valid.all()):
            raise ValueError("The encoder did not cover the complete genomic span")
        return expanded, cls


class JointTranscriptModel(JointSpanModel):
    def __init__(self, config, tokenizer):
        super().__init__(config, tokenizer)
        width = self.encoder.hidden_size
        self.unet = UNET1DSegmentationHead(width * 2, width * 2, output_channels_list=config.get("unet_channels"))
        self.unet_chunk_size = config["unet_chunk_size"]
        self.activation = nn.SiLU()
        self.site_head = nn.Linear(width * 2, 4)
        self.exon_intron_filling = config.get("exon_intron_filling", False)
        self.filling_head = nn.Linear(width * 2, 2 if self.exon_intron_filling else 1)
        self.type_head = nn.Linear(width, 1)
        if self.variant == "junction":
            encoder_config = self.encoder.backbone.config if self.encoder.kind == "plain" else self.encoder.backbone.encoder_config
            self.junction = JunctionHead(width, encoder_config.global_rope_theta)
            self.pointer = None
        elif self.variant in {"bos_decoder", "prefix_decoder"}:
            self.junction = None
            self.pointer = ExonPointer(width, config["decoder"], self.variant == "prefix_decoder")
            self.reference_only = config["decoder"].get("reference_only_supervision", False)
        else:
            raise ValueError(f"Unknown joint transcript variant {self.variant!r}")
        final = "junction" if self.junction is not None else "decoder"
        self.objectives = (*JointFindingModel.objectives, "transcript_type", "splice_site", "exon_filling", final)

    def span(self, tokens, *, allow_long, checkpoint_chunks=False):
        expanded, cls = self._span_states(tokens, allow_long)
        # Only the stateless U-Net is recomputed. AMT memory advances once.
        unet = partial(checkpoint, self.unet, use_reentrant=False) if checkpoint_chunks else self.unet
        refined = run_unet_in_chunks_single_sample(
            expanded, unet=unet, activation_fn=self.activation, chunk_size=self.unet_chunk_size,
        )
        # The two-track model classifies the U-Net output directly.
        features = refined[0] if self.exon_intron_filling else (expanded + refined)[0]
        return SpanPrediction(
            nucleotide_states=expanded[0, :, self.encoder.hidden_size:],
            transcript_type=self.type_head(cls).squeeze(),
            sites=self.site_head(features),
            filling=self.filling_head(features).squeeze(-1),
        )

    @staticmethod
    def _predicted_candidates(output, strand, threshold, capacity=None):
        sites = selected_sites(output.sites.detach().float().sigmoid().cpu().numpy(), strand, threshold)
        # Candidate generation still uses the exon probability alone.
        exon = output.filling[:, 0] if output.filling.ndim == 2 else output.filling
        filling = exon.detach().float().sigmoid().cpu().numpy()
        exons = candidate_exons(sites, filling, strand, capacity=capacity)
        return sites, exons

    def segmentation_losses(self, output, group, threshold):
        strand = group.metadata.strand
        length = len(group.dna)
        chains = tuple(reference.exons for reference in group.references)
        sites, filling, reference_sites, junctions = reference_structure(chains, length, strand)
        offset = 0 if strand == "+" else 2
        device = output.sites.device
        filling_labels = torch.from_numpy(filling).to(device)
        if self.exon_intron_filling:
            filling_labels = torch.stack((filling_labels, 1 - filling_labels), dim=-1)
        losses = {
            "splice_site": binary_loss(output.sites[:, offset:offset + 2], torch.from_numpy(sites[:, offset:offset + 2]).to(device)),
            "exon_filling": binary_loss(output.filling, filling_labels),
        }
        label = group.transcript_type
        if label is not None:
            losses["transcript_type"] = binary_loss(output.transcript_type, output.transcript_type.new_tensor(label))
        inserted, conditional = 0, []
        candidate_count = longest_reference = decoder_positions = 0
        if self.junction is not None:
            supervised = self.junction.supervised_loss(output.nucleotide_states, reference_sites, junctions, strand)
            if supervised is not None:
                losses["junction"] = supervised
        else:
            reference_chains = tuple(tuple(sorted(orient(exon, length, strand) for exon in chain if exon[1] <= length)) for chain in chains)
            if not any(reference_chains):
                return SegmentationSupervision(losses, sites, filling, inserted, conditional)
            capacity = None
            if self.pointer.candidate_prefix:
                capacity = self.pointer.context - 1 - max(map(len, reference_chains))
            reference_exons = {exon for chain in reference_chains for exon in chain}
            if self.reference_only:
                candidates = tuple(sorted(reference_exons))
            else:
                _, predicted = self._predicted_candidates(output, strand, threshold, capacity)
                candidates = tuple(sorted(set(predicted) | reference_exons))
                inserted = len(reference_exons.difference(predicted))
            candidate_count = len(candidates)
            longest_reference = max(map(len, reference_chains))
            decoder_positions = longest_reference + (candidate_count + 1 if self.pointer.candidate_prefix else 0)
            keys = self.pointer.embed(output.nucleotide_states, candidates, strand)
            losses["decoder"], predicted_chains = self.pointer.teacher_forced(keys, candidates, tuple(chain for chain in reference_chains if chain))
            decoded = iter(predicted_chains)
            conditional = [
                tuple(sorted(orient(exon, length, strand) for exon in next(decoded))) if chain else ()
                for chain in reference_chains
            ]
        return SegmentationSupervision(
            losses, sites, filling, inserted, conditional, candidate_count, longest_reference, decoder_positions,
        )

    def generate_chains(self, output, strand, threshold, k):
        capacity = None
        if self.pointer is not None and self.pointer.candidate_prefix:
            capacity = self.pointer.context - 2
        sites, candidates = self._predicted_candidates(output, strand, threshold, capacity)
        if not candidates or sites.terminals is None:
            return []
        values = output.nucleotide_states
        if self.junction is not None:
            score = self.junction.scoring_function(values, sites, strand)
            ordered = graph_chains(candidates, sites, score, k)
        else:
            keys = self.pointer.embed(values, candidates, strand)
            ordered = self.pointer.beam_search(keys, candidates, sites.terminals, k)
        return [(score, tuple(sorted(orient(exon, len(values), strand) for exon in chain))) for score, chain in ordered]


class JointSegmentationModel(JointSpanModel):
    """Classify individual transcripts without site proposals or exon assembly."""

    variants = ("unet", "gemma")
    objectives = ("edge", "region", "transcript_type", "segmentation")

    def __init__(self, config, tokenizer):
        super().__init__(config, tokenizer)
        width = self.encoder.hidden_size
        self.type_head = nn.Linear(width, 1)
        if self.variant == "unet":
            self.unet = UNET1DSegmentationHead(width * 2, width * 2, output_channels_list=config.get("unet_channels"))
            self.unet_chunk_size = config["unet_chunk_size"]
            self.activation = nn.SiLU()
            self.fc = nn.Linear(width * 2, 5)
        else:
            from genatator_core.gpt_head import T5GemmaSegmentationHead

            self.gpt_head = T5GemmaSegmentationHead(encoder_dim=width * 2, **config["gpt"])

    def segment(self, tokens, targets=None, *, checkpoint_chunks=False):
        expanded, cls = self._span_states(tokens, allow_long=targets is None)
        type_logit = self.type_head(cls).squeeze()
        # The compact span contains only bases covered by retained BPE tokens.
        labels = None if targets is None else targets.labels.to(expanded.device, non_blocking=True)[None]
        if self.variant == "unet":
            unet = partial(checkpoint, self.unet, use_reentrant=False) if checkpoint_chunks else self.unet
            z = run_unet_in_chunks_single_sample(
                expanded, unet=unet, activation_fn=self.activation, chunk_size=self.unet_chunk_size,
            )
            logits = self.fc(z)
            if labels is not None:
                loss = binary_loss(logits, labels)
        else:
            mask = torch.ones(expanded.shape[:2], dtype=torch.bool, device=expanded.device)
            loss, logits = self.gpt_head(expanded, nucleotide_mask=mask, labels=labels)
        losses = {}
        if targets is not None:
            losses["segmentation"] = loss
            if targets.transcript_type is not None:
                losses["transcript_type"] = binary_loss(type_logit, type_logit.new_tensor(targets.transcript_type))
        return logits[0], type_logit, losses

    def forward(self, source, item, *, checkpoint_chunks=False):
        if source == "finding":
            return self.finding_losses(self.finding(item), item)
        targets, tokens = item
        return self.segment(tokens, targets, checkpoint_chunks=checkpoint_chunks)[2]


def build_joint_model(config, tokenizer):
    if config["variant"] in JointSegmentationModel.variants:
        return JointSegmentationModel(config, tokenizer)
    if config["variant"] == "finding":
        return JointFindingModel(config, tokenizer)
    return JointTranscriptModel(config, tokenizer)
