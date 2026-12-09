"""Run a joint model from FASTA, with one resident checkpoint per GPU."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from datetime import timedelta
import hashlib
import json
import logging
import os
from pathlib import Path
import time

from Bio import SeqIO
from filelock import FileLock
import numpy as np
import torch
import torch.distributed as dist

from genatator_core.config import load_json
from genatator_core.gff import write_finding_gff, write_segmentation_gff
from genatator_core.infer_common import prepare_tokenizers
from genatator_core.model_builders import build_model, load_finetuned_weights
from genatator_core.run_management import atomic_save_json
from genatator_core.utils import reverse_complement

from .decoding import locus_records, prediction_settings
from .genome_output import final_records
from .genome_tracks import CHANNELS, find_intervals, reconstruct, track_metrics, window_plan
from .structure import CandidateContextOverflow


LOG = logging.getLogger(__name__)


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 2**20), b""):
            digest.update(chunk)
    return digest.hexdigest()


@contextmanager
def ranks(device_name):
    world = int(os.environ.get("WORLD_SIZE", "1"))
    device = torch.device(device_name)
    if world > 1:
        dist.init_process_group("gloo", timeout=timedelta(hours=12))
    try:
        if device.type == "cuda":
            if world > 1:
                device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
            elif device.index is None:
                device = torch.device("cuda", torch.cuda.current_device())
            torch.cuda.set_device(device)
        yield (dist.get_rank() if world > 1 else 0), world, device
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def barrier():
    if dist.is_initialized():
        dist.barrier()


def window_tokens(tokenizer, dna, window, context, gap_token_id):
    start, end, reverse = window
    sequence = dna[start:end]
    if reverse:
        sequence = reverse_complement(sequence)
    encoding = tokenizer(
        sequence, return_tensors="pt", return_offsets_mapping=True, add_special_tokens=True,
        truncation=True, max_length=context, padding="max_length", return_attention_mask=True,
        return_token_type_ids="token_type_ids" in tokenizer.model_input_names, verbose=False,
    )
    offsets = encoding.pop("offset_mapping")[0].numpy().copy()
    if gap_token_id is not None:
        ids = encoding["input_ids"][0].numpy()
        gaps = np.flatnonzero(ids[1:] == gap_token_id) + 1
        offsets[gaps, 0] = offsets[gaps - 1, 1]
    return encoding, offsets


def write_array(path, writer):
    partial = path.with_suffix(path.suffix + ".partial")
    with partial.open("wb") as handle:
        writer(handle)
    os.replace(partial, path)


def predict_windows(cache, plan, dna, model, tokenizer, settings, rank, world, device, context):
    gap_token_id = settings.get("finding_gap_token_id", 5)
    pending = [index for index in range(rank, len(plan), world) if not (cache / f"{index:06d}.npz").is_file()]

    def prepare(index):
        return window_tokens(tokenizer, dna, plan[index], context, gap_token_id)

    # Keep one next window tokenizing while the current one runs on the GPU.
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(prepare, pending[0]) if pending else None
        for ordinal, index in enumerate(pending):
            tokens, offsets = future.result()
            next_index = ordinal + 1
            if next_index < len(pending):
                future = pool.submit(prepare, pending[next_index])
            inputs = {key: value.to(device) for key, value in tokens.items()}
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=settings["bf16"]):
                output = model.finding(inputs)
            scores = torch.cat((output["edge"], output["region"]), dim=-1)[0].float().sigmoid().cpu().numpy()
            if scores.shape != (len(offsets), len(CHANNELS)) or not np.isfinite(scores).all():
                raise ValueError(f"Unexpected joint finding scores for window {index}")
            path = cache / f"{index:06d}.npz"
            write_array(path, lambda handle: np.savez(handle, offsets=offsets, scores=scores))
            if ordinal % 100 == 0 or next_index == len(pending):
                LOG.info("Rank %d finding windows %d/%d", rank, next_index, len(pending))


def assemble_tracks(path, cache, plan, length):
    def read_window(index):
        with np.load(cache / f"{index:06d}.npz", allow_pickle=False) as data:
            return data["offsets"], data["scores"]

    partial = path.with_suffix(".npy.partial")
    output = np.lib.format.open_memmap(partial, mode="w+", dtype=np.float32, shape=(len(CHANNELS), length))
    reconstruct(length, plan, read_window, output)
    output.flush()
    del output
    os.replace(partial, path)


def predict_loci(folder, loci, dna, model, tokenizer, nucleotide, settings, rank, world, device):
    # Balance long spans across GPUs. The final output retains canonical interval order.
    order = sorted(range(len(loci)), key=lambda index: (-(loci[index]["end"] - loci[index]["start"]), index))
    indices = order[rank::world]
    for ordinal, index in enumerate(indices, 1):
        path = folder / f"{index:07d}.json"
        if path.is_file():
            continue
        locus = loci[index]
        sequence = dna[locus["start"]:locus["end"]]
        reason = None
        try:
            records = locus_records(model, sequence, locus, index + 1, tokenizer, nucleotide, device, settings)
            if not records:
                reason = "no_complete_chain"
        except CandidateContextOverflow as error:
            LOG.warning("Decoder context exceeded at %s: %s", locus, error)
            records, reason = [], "decoder_context_overflow"
        atomic_save_json({"records": records, "reason": reason}, path)
        if ordinal % 100 == 0 or ordinal == len(indices):
            LOG.info("Rank %d transcript spans %d/%d", rank, ordinal, len(indices))


def chromosome_run(record, folder, model, tokenizer, nucleotide, settings, finding, postprocess,
                   rank, world, device, finding_only, reference):
    dna = str(record.seq).upper()
    if not dna:
        raise ValueError(f"Empty FASTA record {record.id}")
    context = int(finding["max_bpe_tokens"])
    if context > model.encoder.limit:
        raise ValueError(f"Finding context {context} exceeds encoder context {model.encoder.limit}")
    plan = window_plan(
        len(dna), context, float(finding.get("average_bpe_token_length", 9.0)),
        float(finding.get("overlap", 0.5)), float(settings.get("max_genomic_chunk_ratio", 1.5)),
        bool(settings.get("finding_drop_last", False)),
    )
    windows = folder / "windows"
    windows.mkdir(parents=True, exist_ok=True)
    probability_path = folder / "finding-probabilities.npy"
    if not probability_path.exists():
        predict_windows(windows, plan, dna, model, tokenizer, settings, rank, world, device, context)
    barrier()
    if rank == 0 and not probability_path.exists():
        assemble_tracks(probability_path, windows, plan, len(dna))
    barrier()
    intervals_path = folder / "intervals.json"
    if rank == 0 and not intervals_path.exists():
        scores = np.load(probability_path, mmap_mode="r", allow_pickle=False)
        loci, total, options = find_intervals(scores, record.id, postprocess, finding_only=finding_only)
        atomic_save_json({"retained": loci, "candidates": total, "settings": options}, intervals_path)
        LOG.info("Chromosome %s retained %d of %d candidate spans", record.id, len(loci), total)
    barrier()
    interval_report = load_json(intervals_path)
    loci = interval_report["retained"]
    if not finding_only:
        annotations = folder / "transcripts"
        annotations.mkdir(exist_ok=True)
        predict_loci(annotations, loci, dna, model, tokenizer, nucleotide, settings, rank, world, device)
    barrier()
    if rank != 0:
        return None, None
    reasons = Counter()
    if finding_only:
        records = loci
    else:
        prefilter = []
        for index in range(len(loci)):
            result = load_json(annotations / f"{index:07d}.json")
            prefilter.extend(result["records"])
            if result["reason"]:
                reasons[result["reason"]] += 1
        records = list(final_records(prefilter))
    report = {
        "bases": len(dna), "windows": len(plan), "candidates": interval_report["candidates"],
        "retained": len(loci), "transcripts": len(records), "rejections": dict(reasons),
        "probabilities": str(probability_path), "postprocess": interval_report["settings"],
    }
    if reference is not None and finding_only:
        scores = np.load(probability_path, mmap_mode="r", allow_pickle=False)
        report["finding_auc"] = track_metrics(reference, record.id, scores)
    return records, report


@torch.inference_mode()
def run(config, fasta, output_dir, checkpoint, reference):
    settings = prediction_settings(config)
    finding_only = config["model"]["variant"] == "finding"
    checkpoint = checkpoint or settings.get("checkpoint_path")
    if not checkpoint:
        raise ValueError("Use a training-generated config or pass --checkpoint")
    checkpoint = Path(checkpoint).resolve(strict=True)
    weights = checkpoint
    if checkpoint.is_dir():
        safetensors = checkpoint / "model.safetensors"
        weights = safetensors if safetensors.is_file() else checkpoint / "pytorch_model.bin"
    started = time.monotonic()
    output_dir.mkdir(parents=True, exist_ok=True)
    with ranks(settings["device"]) as (rank, world, device), (
        FileLock(output_dir / ".inference.lock", timeout=0) if rank == 0 else nullcontext()
    ):
        identity_file = output_dir / "inputs.json"
        if rank == 0:
            identity = {
                "schema": 1, "fasta": str(fasta), "fasta_sha256": file_hash(fasta),
                "checkpoint": str(checkpoint), "weights_sha256": file_hash(weights),
                "model": config["model"], "finding": config["datasets"]["finding"],
                "inference": settings, "postprocess": config.get("postprocess", {}),
                "reference": {"path": str(reference), "sha256": file_hash(reference)} if reference else None,
                "source_sha256": {name: file_hash(Path(__file__).with_name(name)) for name in
                                  ("genome.py", "genome_tracks.py", "genome_output.py", "decoding.py")},
            }
            if identity_file.exists() and load_json(identity_file) != identity:
                raise ValueError("This output directory belongs to a different FASTA, model or configuration")
            atomic_save_json(identity, identity_file)
        barrier()
        output = output_dir / "predictions.gff"
        summary_path = output_dir / "summary.json"
        if summary_path.is_file():
            summary = load_json(summary_path)
            if file_hash(output) != summary["gff_sha256"]:
                raise ValueError("The completed GFF does not match the saved receipt")
            return summary
        model_config = dict(config["model"], family="gpt", backbone_kind="moderngena")
        tokenizer, nucleotide = prepare_tokenizers(model_config, task="segmentation")
        model = build_model({"model": dict(model_config, family="joint"), "_tokenizer": tokenizer}, task="joint")
        load_finetuned_weights(model, str(checkpoint))
        model.to(device).eval()
        predictions, chromosomes = [], {}
        seen = set()
        for ordinal, record in enumerate(SeqIO.parse(str(fasta), "fasta")):
            if record.id in seen:
                raise ValueError(f"Duplicate FASTA identifier {record.id}")
            seen.add(record.id)
            data, report = chromosome_run(
                record, output_dir / f"chromosome-{ordinal:05d}", model, tokenizer, nucleotide,
                settings, config["datasets"]["finding"], config.get("postprocess", {}),
                rank, world, device, finding_only, reference,
            )
            if rank == 0:
                predictions.extend(data)
                chromosomes[record.id] = report
        if not seen:
            raise ValueError("No FASTA records")
        if rank != 0:
            return None
        staging = output.with_suffix(".gff.partial")
        if finding_only:
            write_finding_gff(predictions, staging)
        else:
            write_segmentation_gff(predictions, staging, coordinate_mode="genome", merge_gene_records=True)
        os.replace(staging, output)
        summary = {
            "complete": True, "mode": "finding" if finding_only else "annotation", "world_size": world,
            "gff": str(output), "gff_sha256": file_hash(output), "chromosomes": chromosomes,
            "wall_seconds": time.monotonic() - started,
        }
        atomic_save_json(summary, summary_path)
        LOG.info("Finished %s with %d records in %.1f s", output, len(predictions), summary["wall_seconds"])
        return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="Training-generated evaluation_config.json")
    parser.add_argument("--fasta", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--reference", type=Path, help="Optional same-assembly GFF for finding AUC/AP")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    run(load_json(args.config), args.fasta.resolve(strict=True), args.output_dir.resolve(),
        args.checkpoint, args.reference.resolve(strict=True) if args.reference else None)


if __name__ == "__main__":
    main()
