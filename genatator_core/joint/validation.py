"""Existing metric contracts for named heads and supplied-span validation."""

from collections import defaultdict
from types import SimpleNamespace

import numpy as np
import torch

from genatator_core.cds_heuristic import infer_cds_with_benchmark_heuristic
from genatator_core.intervals import f1_from_counts, interval_counts
from genatator_core.metrics_training import (
    _safe_binary_roc_auc,
    finding_edge_pr_auc_metrics,
    finding_region_pr_auc_metrics,
    transcript_type_accuracy,
)

from .data import training_span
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


class ValidationMetrics:
    def __init__(self):
        self.finding_scores = defaultdict(list)
        self.finding_labels = defaultdict(list)
        self.sites = [[] for _ in SITE_NAMES]
        self.site_targets = [[] for _ in SITE_NAMES]
        self.counts = defaultdict(lambda: np.zeros(3, dtype=np.int64))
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
        filling = (output.filling.float().sigmoid().cpu().numpy() >= 0.5).astype(np.int8)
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
        if self.chain_count:
            result["splice_site/mean_roc_auc"] = float(np.mean(defined)) if defined else None
            result["transcript_type/accuracy"] = type_metrics(self.transcript_types, self.transcript_type_targets)["accuracy"]
            result["segmentation/reference_candidates_inserted"] = self.inserted
            result["segmentation/cropped_spans"] = self.cropped
            result["segmentation/evaluated_chains"] = self.chain_count
            if self.decoder_geometry[1]:
                result.update(dict(zip(
                    ("decoder/max_candidates", "decoder/max_reference_exons", "decoder/max_positions"),
                    self.decoder_geometry, strict=True,
                )))
        return result


@torch.no_grad()
def validate(model, datasets, dataset_config, tokenizer, nucleotide, device, settings):
    metrics = ValidationMetrics()
    finding, segmentation = datasets
    model.eval()
    for item in finding:
        batch = tensor_batch(item, device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=settings["bf16"]):
            outputs = model.finding(batch)
            metrics.add_losses(model.finding_losses(outputs, batch))
        metrics.add_finding(outputs, batch)
    finding.release_finding_cache()
    if segmentation is not None:
        for group in segmentation:
            cropped, tokens = training_span(group, dataset_config["segmentation"], tokenizer, nucleotide)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=settings["bf16"]):
                output = model.span(tokens, allow_long=False)
                supervised = model.segmentation_losses(output, cropped, settings["splice_site_threshold"])
                metrics.add_segmentation(model, output, supervised, cropped, settings["splice_site_threshold"], settings["top_k"])
    return metrics.result()
