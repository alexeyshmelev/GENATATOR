"""Standalone joint inference using the same checkpoint in both annotation stages."""

import argparse
import logging
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from finding.infer import (
    _finalize_store,
    compute_pooled_roc_auc,
    compute_whole_chromosome_pr_auc,
    ensure_tracks,
    project_sample_logits,
)
from genatator_core.config import load_json
from genatator_core.data import GenatatorCollator
from genatator_core.evaluate_gff import evaluate_annotation
from genatator_core.gff import write_finding_gff, write_segmentation_gff
from genatator_core.infer_common import prepare_tokenizers
from genatator_core.metrics_training import EDGE_CLASS_NAMES, REGION_CLASS_NAMES
from genatator_core.model_builders import build_model, load_finetuned_weights
from genatator_core.postprocess import pair_intervals
from genatator_core.run_management import FINDING_POSTPROCESS_DEFAULTS, atomic_save_json

from .data import datasets_from_config, tokenize_span
from .validation import cds_for_chain, type_metrics


logger = logging.getLogger(__name__)


def prediction_settings(config):
    settings = dict(config["inference"])
    if int(settings.get("batch_size", 1)) != 1:
        raise ValueError("Joint inference requires batch size one")
    if int(settings["top_k"]) < 1:
        raise ValueError("top_k must be positive")
    threshold = settings["splice_site_threshold"]
    if not isinstance(threshold, (float, int)) or not 0 < threshold < 1:
        raise ValueError("splice_site_threshold must be between zero and one")
    return settings


def finding_tracks(model, dataset, device, bf16):
    tracks, truth = {}, {}
    coverage = {
        key: dataset.finding_store.span(key)[0] + max(dataset.windows[i][2] for i in indices)
        for key, indices in dataset.finding_window_groups.items()
    }
    batches = DataLoader(dataset, batch_size=1, num_workers=0, collate_fn=GenatatorCollator())
    for batch in batches:
        inputs = {key: value.to(device) for key, value in batch.items() if isinstance(value, torch.Tensor)}
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
            output = model.finding(inputs)
        probabilities = torch.cat((output["edge"], output["region"]), dim=-1).float().sigmoid().cpu().numpy()
        crop = project_sample_logits(probabilities, "bpe", batch, 0, "finding_edge", False)
        meta = batch["metadata"][0]
        key = (meta.genome, meta.chrom)
        start = meta.start + int(batch["local_start"][0])
        end = start + len(crop)
        span_end = coverage[key]
        ensure_tracks(tracks, key, span_end, 6)
        sums, counts = tracks[key]
        valid = np.isfinite(crop)
        sums[:, start:end] += np.where(valid, crop, 0).T
        counts[:, start:end] += valid.T
        if "truth_labels" in batch:
            target = np.asarray(batch["truth_labels"][0], dtype=np.float32)
            ensure_tracks(truth, key, span_end, 6)
            values, support = truth[key]
            values[:, start:start + len(target)] += target.T
            support[:, start:start + len(target)] += 1
    return _finalize_store(tracks), _finalize_store(truth)


def paired_loci(tracks, overrides=None):
    if len({genome for genome, _ in tracks}) != 1:
        raise ValueError("Genome GFF output requires a single assembly")
    post = {**FINDING_POSTPROCESS_DEFAULTS, **(overrides or {})}
    for (genome, chrom), values in sorted(tracks.items()):
        predictions = np.nan_to_num(values, nan=0.0)
        pairs = pair_intervals(
            predictions[:4], predictions[4:], chrom=chrom,
            window_size=post["interval_window_size"], max_pairs_per_seed=post["max_pairs_per_seed"],
            prob_threshold=post["prob_threshold"], zero_fraction_drop_threshold=post["zero_fraction_drop_threshold"],
            lp_frac=post["low_pass_fraction"], pk_prom=post["peak_prominence"],
            pk_dist=post["peak_distance"], pk_height=post["peak_height"],
            progress_every=post["pairing_progress_every"], log=logger,
        )
        for pair in pairs:
            yield (genome, chrom), pair


def _locus_records(model, dna, locus, locus_index, tokenizer, nucleotide, device, settings):
    tokens = tokenize_span(dna, tokenizer, nucleotide)
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=settings["bf16"]):
        output = model.span(tokens, allow_long=True)
        chains = model.generate_chains(output, locus["strand"], settings["splice_site_threshold"], settings["top_k"])
    is_lnc = bool(output.transcript_type >= 0)
    if not chains:
        logger.info("No complete exon chain for %s:%d-%d %s", locus["chrom"], locus["start"], locus["end"], locus["strand"])
    records = []
    for index, (_, chain) in enumerate(chains, 1):
        first, last = chain[0][0], chain[-1][1]
        cds = cds_for_chain(dna, chain, locus["strand"], is_lnc)
        records.append({
            **locus,
            "start": locus["start"] + first,
            "end": locus["start"] + last,
            "gene_id": f"GENATATOR_gene_{locus_index}",
            "transcript_id": f"GENATATOR_tx_{locus_index}_{index}",
            "transcript_type": "lnc_RNA" if is_lnc else "mRNA",
            "exons": [(lo - first, hi - first) for lo, hi in chain],
            "cds": [(lo - first, hi - first) for lo, hi in cds],
        })
    return records


def _finding_metrics(tracks, truth):
    metrics = {}
    for name, part, channels in (
        ("edge", slice(0, 4), EDGE_CLASS_NAMES),
        ("region", slice(4, 6), REGION_CLASS_NAMES),
    ):
        prob = {key: value[part] for key, value in tracks.items()}
        truth_part = {key: value[part] for key, value in truth.items()}
        metrics[name] = {
            "pr_auc": compute_whole_chromosome_pr_auc(prob, truth_part, channels),
            "roc_auc": compute_pooled_roc_auc(prob, truth_part, channels),
        }
    return metrics


@torch.no_grad()
def run(config, mode, checkpoint=None):
    finding_only = config["model"]["variant"] == "finding"
    if mode not in (-1, 0, 1, 2):
        raise ValueError("Modes: -1 full annotation, 0 finding, 1 transcript type, 2 segmentation")
    if finding_only and mode != 0:
        raise ValueError("The two-head model supports only mode 0 (gene finding).")
    settings = prediction_settings(config)
    device = torch.device(settings["device"])
    model_config = dict(config["model"], family="gpt", backbone_kind="moderngena")
    tokenizer, nucleotide = prepare_tokenizers(model_config, task="segmentation")
    model = build_model({"model": dict(model_config, family="joint"), "_tokenizer": tokenizer}, task="joint")
    checkpoint = checkpoint or settings.get("checkpoint_path")
    if not checkpoint:
        raise ValueError("Use a training-generated config or pass --checkpoint.")
    load_finetuned_weights(model, checkpoint)
    model = model.to(device).eval()
    finding, groups, _ = datasets_from_config(config["datasets"], tokenizer, nucleotide, finding_only=mode in (-1, 0), segmentation_only=mode in (1, 2))
    metrics, records = {}, []
    if mode in (-1, 0):
        tracks, truth = finding_tracks(model, finding, device, settings["bf16"])
        metrics.update(_finding_metrics(tracks, truth))
        loci = list(paired_loci(tracks, config.get("postprocess")))
        metrics["finding_intervals"] = len(loci)
        if mode == 0:
            records = [locus for _, locus in loci]
        else:
            for index, (key, locus) in enumerate(loci, 1):
                start, end, _ = finding.finding_store.span(key)
                if not start <= locus["start"] < locus["end"] <= end:
                    raise ValueError(f"Finding interval outside materialized forward chromosome data: {locus}")
                dna, _, _, _ = finding.finding_store.get_slice(key, locus["start"] - start, locus["end"] - start)
                records.extend(_locus_records(model, dna, locus, index, tokenizer, nucleotide, device, settings))
        finding.release_finding_cache()
    else:
        typed, logits, targets = [], [], []
        for index, group in enumerate(groups, 1):
            meta = group.metadata
            if mode == 2:
                locus = {"chrom": meta.chrom, "strand": meta.strand, "start": meta.start, "end": meta.end}
                records.extend(_locus_records(model, group.dna, locus, index, tokenizer, nucleotide, device, settings))
            else:
                tokens = tokenize_span(group.dna, tokenizer, nucleotide)
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=settings["bf16"]):
                    _, cls = model._span_states(tokens, allow_long=True)
                    logit = model.type_head(cls).squeeze()
                typed.append({"gene_id": meta.gene_id, "chrom": meta.chrom, "start": meta.start,
                              "end": meta.end, "strand": meta.strand, "transcript_type": "lnc_RNA" if logit >= 0 else "mRNA"})
                if group.transcript_type is not None:
                    logits.append(float(logit))
                    targets.append(group.transcript_type)
        if mode == 1:
            metrics.update(type_metrics(logits, targets))
            atomic_save_json({"transcripts": typed}, settings["output_types"])
    if mode in (-1, 0, 2):
        path = settings["output_gff"]
        if mode == 0:
            write_finding_gff(records, path)
        else:
            write_segmentation_gff(records, path, coordinate_mode="genome", merge_gene_records=True)
        metrics["output_transcripts"] = len(records)
        if records and settings.get("true_gff"):
            metrics["annotation"] = evaluate_annotation(path, settings["true_gff"], output_json=None, k_values=settings.get("k_values", [0, 50, 100, 250, 500]), use_strand=True)
    atomic_save_json(metrics, settings["metrics_json"])
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--mode", type=int, choices=(-1, 0, 1, 2))
    parser.add_argument("--checkpoint")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    config = load_json(args.config)
    mode = args.mode if args.mode is not None else int(config["inference"]["mode"])
    run(config, mode, args.checkpoint)


if __name__ == "__main__":
    main()
