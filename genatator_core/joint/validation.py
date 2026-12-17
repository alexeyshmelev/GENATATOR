"""Existing metric contracts for named heads and supplied-span validation."""

from collections import defaultdict
from types import SimpleNamespace

import numpy as np
import torch
import torch.distributed as dist

from genatator_core.cds_heuristic import infer_cds_with_benchmark_heuristic
from genatator_core.intervals import f1_from_counts, interval_counts
from genatator_core.metrics_training import (
    SEGMENTATION_CLASS_INDEX,
    _safe_binary_roc_auc,
    segmentation_interval_predictions,
    finding_edge_pr_auc_metrics,
    finding_region_pr_auc_metrics,
    transcript_type_accuracy,
)

from .data import TranscriptTargets, training_span
from .structure import runs


SITE_NAMES = ("donor+", "acceptor+", "donor-", "acceptor-")


def tensor_batch(item, device):
    return {name: value.unsqueeze(0).to(device) for name, value in item.items() if isinstance(value, torch.Tensor)}


def label_track(intervals, length):
    result = np.zeros(length, dtype=np.int8)
    for start, end in intervals:
        result[start:min(end, length)] = 1
    return result


def cds_for_chain(dna, chain, strand, is_lnc):
    if is_lnc or not chain:
        return ()
    complete_exons = runs(label_track(chain, len(dna)))
    return infer_cds_with_benchmark_heuristic(
        sequence=dna, interval_start=0, exons=complete_exons, strand=strand,
    )


def type_metrics(logits, targets):
    if not targets:
        return {"accuracy": None}
    return transcript_type_accuracy(SimpleNamespace(predictions=np.array(logits), label_ids=np.array(targets)))


def _empty_counts():
    return np.zeros(3, dtype=np.int64)


class ValidationMetrics:
    def __init__(self):
        self.finding_scores = defaultdict(list)
        self.finding_labels = defaultdict(list)
        self.sites = [[] for _ in SITE_NAMES]
        self.site_targets = [[] for _ in SITE_NAMES]
        self.counts = defaultdict(_empty_counts)
        self.transcript_types = []
        self.transcript_type_targets = []
        self.losses = defaultdict(list)
        self.inserted = 0
        self.cropped = 0
        self.chain_count = 0
        self.decoder_geometry = [0, 0, 0]

    def add_losses(self, losses):
        for name, loss in losses.items():
            self.losses[name].append(float(loss))

    def add_finding(self, outputs, batch):
        mask = batch["labels_mask"][0].bool()
        labels = batch["labels"][0, mask].detach().float().cpu().numpy()
        for name, channels in (("edge", slice(0, 4)), ("region", slice(4, 6))):
            self.finding_scores[name].append(outputs[name][0, mask].detach().float().cpu().numpy())
            self.finding_labels[name].append(labels[:, channels])

    def add_transcript(self, logits, type_logit, losses, targets):
        self.add_losses(losses)
        if targets.transcript_type is not None:
            self.transcript_types.append(float(type_logit))
            self.transcript_type_targets.append(targets.transcript_type)
        scores = logits.float().cpu().numpy()
        labels = targets.labels.cpu().numpy()
        for name, index in SEGMENTATION_CLASS_INDEX.items():
            decoded = segmentation_interval_predictions(scores, name)
            self.counts[f"segmentation/interval_f1_{name}"] += interval_counts(labels[:, index] >= 0.5, decoded)

    def add_segmentation(self, model, output, supervision, group, threshold, top_k):
        self.add_losses(supervision.losses)
        self.inserted += supervision.inserted_candidates
        geometry = (supervision.candidate_count, supervision.longest_reference, supervision.decoder_positions)
        self.decoder_geometry = [max(old, new) for old, new in zip(self.decoder_geometry, geometry, strict=True)]
        self.cropped += len(group.dna) < group.metadata.end - group.metadata.start
        self.chain_count += len(group.references)
        strand = group.metadata.strand
        offset = 0 if strand == "+" else 2
        scores = output.sites.float().sigmoid().cpu().numpy()
        for channel in (offset, offset + 1):
            self.sites[channel].append(scores[:, channel])
            self.site_targets[channel].append(supervision.site_targets[:, channel])
        logits = output.filling.float()
        if logits.ndim == 2:
            exon, intron = logits.unbind(dim=-1)
            filling = (exon > intron).cpu().numpy()
        else:
            filling = (logits.sigmoid() >= 0.5).cpu().numpy()
        self.counts["exon_filling/union_interval_f1"] += interval_counts(supervision.filling_targets.astype(np.int8), filling)
        is_lnc = bool(output.transcript_type >= 0)
        if group.transcript_type is not None:
            self.transcript_types.append(float(output.transcript_type))
            self.transcript_type_targets.append(group.transcript_type)

        if model.junction is not None:
            ranked = model.generate_chains(output, strand, threshold, top_k)
            chains = [ranked[0][1] if ranked else ()] * len(group.references)
        else:
            chains = supervision.conditional_chains or [()] * len(group.references)
        length = len(group.dna)
        for reference, chain in zip(group.references, chains, strict=True):
            for name, actual, predicted in (
                ("exon", reference.exons, chain),
                ("cds", reference.cds, cds_for_chain(group.dna, chain, strand, is_lnc)),
            ):
                self.counts[f"segmentation/interval_f1_{name}"] += interval_counts(
                    label_track(actual, length), label_track(predicted, length),
                )

    def merge(self, other):
        """Pool observations in dataset order before computing any AUC or F1."""
        for field in ("finding_scores", "finding_labels", "losses"):
            for name, values in getattr(other, field).items():
                getattr(self, field)[name].extend(values)
        for field in ("sites", "site_targets"):
            for dest, values in zip(getattr(self, field), getattr(other, field), strict=True):
                dest.extend(values)
        for name, counts in other.counts.items():
            self.counts[name] += counts
        self.transcript_types.extend(other.transcript_types)
        self.transcript_type_targets.extend(other.transcript_type_targets)
        self.inserted += other.inserted
        self.cropped += other.cropped
        self.chain_count += other.chain_count
        self.decoder_geometry = [max(a, b) for a, b in zip(self.decoder_geometry, other.decoder_geometry, strict=True)]

    def result(self):
        result = {f"loss/{name}": float(np.mean(values)) for name, values in self.losses.items()}
        for name, calculate in (("edge", finding_edge_pr_auc_metrics), ("region", finding_region_pr_auc_metrics)):
            if self.finding_scores[name]:
                scores = np.concatenate(self.finding_scores[name])
                labels = np.concatenate(self.finding_labels[name])
                result.update({f"{name}/{key}": value for key, value in calculate(
                    SimpleNamespace(predictions=scores[None], label_ids=labels[None])
                ).items()})
        if self.finding_scores["edge"] and self.finding_scores["region"]:
            for name in ("roc_auc", "pr_auc"):
                result[f"finding/mean_{name}"] = (4 * result[f"edge/mean_{name}"] + 2 * result[f"region/mean_{name}"]) / 6
        defined = []
        for name, logits, targets in zip(SITE_NAMES, self.sites, self.site_targets, strict=True):
            known = np.concatenate(targets) if targets else np.empty(0)
            value = None
            if known.size and np.any(known > 0) and np.any(known == 0):
                value = _safe_binary_roc_auc(known, np.concatenate(logits))
                defined.append(value)
            if self.chain_count:
                result[f"splice_site/roc_auc_{name}"] = value
        result.update({name: float(f1_from_counts(*counts)) for name, counts in self.counts.items()})
        if self.transcript_type_targets or self.chain_count:
            result["transcript_type/accuracy"] = type_metrics(self.transcript_types, self.transcript_type_targets)["accuracy"]
        if self.chain_count:
            result["splice_site/mean_roc_auc"] = float(np.mean(defined)) if defined else None
            result["segmentation/reference_candidates_inserted"] = self.inserted
            result["segmentation/cropped_spans"] = self.cropped
            result["segmentation/evaluated_chains"] = self.chain_count
            if self.decoder_geometry[1]:
                result.update(dict(zip(
                    ("decoder/max_candidates", "decoder/max_reference_exons", "decoder/max_positions"),
                    self.decoder_geometry, strict=True,
                )))
        return result


def _shard(dataset, rank, world):
    """Disjoint contiguous slices. Never pad with a repeated validation example."""
    for index in range(len(dataset) * rank // world, len(dataset) * (rank + 1) // world):
        yield dataset[index]


@torch.no_grad()
def validate(model, datasets, dataset_config, tokenizer, nucleotide, device, settings, *, group=None):
    rank, world = (dist.get_rank(group), dist.get_world_size(group)) if group is not None else (0, 1)
    metrics = ValidationMetrics()
    finding, segmentation = datasets
    model.eval()
    for item in _shard(finding, rank, world):
        batch = tensor_batch(item, device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=settings["bf16"]):
            outputs = model.finding(batch)
            metrics.add_losses(model.finding_losses(outputs, batch))
        metrics.add_finding(outputs, batch)
    finding.release_finding_cache()
    if segmentation is not None:
        for span in _shard(segmentation, rank, world):
            cropped, tokens = training_span(span, dataset_config["segmentation"], tokenizer, nucleotide)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=settings["bf16"]):
                if isinstance(cropped, TranscriptTargets):
                    metrics.add_transcript(*model.segment(tokens, cropped), cropped)
                    continue
                output = model.span(tokens, allow_long=False)
                supervised = model.segmentation_losses(output, cropped, settings["splice_site_threshold"])
                metrics.add_segmentation(model, output, supervised, cropped, settings["splice_site_threshold"], settings["top_k"])
    if world > 1:
        shards = [None] * world if rank == 0 else None
        dist.gather_object(metrics, shards, dst=0, group=group)
        if rank != 0:
            return None
        metrics = shards[0]
        for shard in shards[1:]:
            metrics.merge(shard)
    return metrics.result()
