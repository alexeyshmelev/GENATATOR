"""Joint index over the native finding and transcript datasets."""

from collections import defaultdict
from dataclasses import dataclass, replace
import hashlib
from itertools import groupby
import json
import logging
import os
from pathlib import Path
from typing import NamedTuple

from filelock import FileLock
import numpy as np
import pyarrow.parquet as pq
import torch

from genatator_core.config import is_local
from genatator_core.data import (
    DirectParquetTranscriptIndex,
    GenatatorDataset,
    _chrom_aliases,
    _repo_parquet_files,
    channel_indices,
    load_dataset_auto,
    nucleotide_ids,
    parse_metadata,
    repeater_from_offsets,
    resolve_dataset_lengths,
)
from genatator_core.run_management import atomic_save_json

from .structure import Chain, runs


logger = logging.getLogger(__name__)
HUMAN_FINDING = {"hg38", "GCF_009914755.1_T2T-CHM13v2.0"}
HUMAN_SEGMENTATION = {"GCF_009914755.1"}
INDEX_VERSION = 2


def _json_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _manifest(paths):
    manifest = []
    for value in sorted(set(paths)):
        path = Path(value).resolve()
        stat = path.stat()
        manifest.append((str(path), stat.st_size, stat.st_mtime_ns))
    return manifest


def _dataset_genomes(config, allowed, context):
    genomes = set(config.get("genomes", []))
    # Only an explicit empty training filter selects the multispecies split.
    multispecies = config.get("split") == "train" and config.get("genomes") == [] and (
        context == "Finding" or config.get("config_name") == "train-multi-specie"
    )
    if not multispecies and (not genomes or not genomes <= allowed):
        raise ValueError(f"{context} requires an explicit verified human assembly filter, got {sorted(genomes)}")
    if config.get("reverse_complement") or config.get("random_crop"):
        raise ValueError(f"{context} requires forward DNA and stable crops")
    return genomes


def _type_label(value):
    name = value.lower().replace("-", "_")
    if name == "mrna":
        return 0
    if name in {"lnc_rna", "lncrna", "long_noncoding", "long_non_coding"}:
        return 1
    return None


@dataclass
class Reference:
    transcript_id: str
    exons: Chain
    cds: Chain
    transcript_type: int | None


@dataclass
class TranscriptGroup:
    metadata: object
    dna: str
    references: tuple[Reference, ...]

    @property
    def transcript_type(self):
        labels = {reference.transcript_type for reference in self.references if reference.transcript_type is not None}
        if len(labels) > 1:
            raise ValueError(f"Transcript type differs between isoforms of {self.metadata.gene_id}")
        return next(iter(labels), None)


@dataclass
class SpanTokens:
    input_ids: torch.Tensor
    content: torch.Tensor
    repeater: torch.Tensor
    nucleotide_ids: torch.Tensor

    @property
    def length(self):
        return self.input_ids.shape[1]


def tokenize_span(dna, tokenizer, nucleotide_tokenizer, *, max_positions=None) -> SpanTokens:
    settings = {} if max_positions is None else {"max_length": max_positions}
    encoded = tokenizer(
        dna, add_special_tokens=True, truncation=max_positions is not None,
        return_attention_mask=True, return_offsets_mapping=True, verbose=False, **settings,
    )
    offsets = encoded["offset_mapping"]
    attention = encoded["attention_mask"]
    length = max(end for start, end in offsets) if max_positions is not None else len(dna)
    if length <= 0:
        raise ValueError("Span has no BPE-covered DNA")
    dna = dna[:length]
    repeater = repeater_from_offsets(offsets, attention, length)
    if len(repeater) != len(dna) or np.any(repeater < 0):
        raise ValueError("BPE offsets leave an uncovered nucleotide in the forward span")
    return SpanTokens(
        torch.tensor([encoded["input_ids"]], dtype=torch.long),
        torch.tensor([[a < b and active for (a, b), active in zip(offsets, attention, strict=True)]], dtype=torch.bool),
        torch.tensor(repeater, dtype=torch.long),
        torch.from_numpy(nucleotide_ids(dna, nucleotide_tokenizer, len(dna))),
    )


class TranscriptTargets(NamedTuple):
    labels: torch.Tensor
    transcript_type: int | None


def training_span(group, config, tokenizer, nucleotide_tokenizer):
    lengths = resolve_dataset_lengths(dict(config, model_family="bpe_gpt"), "segmentation")
    sequence = str(group["dna_sequence"]).upper() if isinstance(group, dict) else group.dna
    dna = sequence[:lengths["_resolved_max_nucleotides"]]
    tokens = tokenize_span(dna, tokenizer, nucleotide_tokenizer, max_positions=lengths["_resolved_max_tokens"])
    if isinstance(group, dict):
        meta = parse_metadata(group["metadata"])
        labels = torch.as_tensor(group["labels"][:tokens.nucleotide_ids.numel()], dtype=torch.float32)
        if labels.shape != (tokens.nucleotide_ids.numel(), 5):
            raise ValueError(f"Unaligned nucleotide labels for {meta.transcript_id}")
        return TranscriptTargets(labels, _type_label(meta.transcript_type)), tokens
    cropped = group.dna[:tokens.nucleotide_ids.numel()]
    return TranscriptGroup(group.metadata, cropped, group.references), tokens


def materialize_groups(index, allowed):
    groups = defaultdict(list)
    counters = defaultdict(int)
    by_file = groupby(enumerate(index.selected_indices), key=lambda entry: int(entry[1][0]))
    for file_index, entries in by_file:
        # The native transcript cache guarantees one row per row group.
        with pq.ParquetFile(index.files[file_index]) as parquet:
            rows = parquet.read(columns=["metadata"], use_threads=False)["metadata"]
        for index_row, (_, row_group, row) in entries:
            if row != 0:
                raise ValueError("Joint index requires one cached transcript per row group")
            meta = parse_metadata(rows[int(row_group)].as_py())
            if not meta.genome or (allowed and meta.genome not in allowed) or meta.strand not in ("+", "-") or not meta.chrom or not 1 <= meta.start <= meta.end:
                raise ValueError(f"Unexpected segmentation assembly, strand or coordinates: {meta}")
            identity = meta.gene_id or meta.transcript_id
            if not identity:
                raise ValueError("A transcript has neither gene nor transcript identity")
            key = (meta.genome, meta.chrom, identity, meta.strand, meta.start, meta.end)
            groups[key].append(index_row)
            counters[meta.genome] += 1
    logger.info("Verified segmentation assemblies %s across %d grouped spans", dict(counters), len(groups))
    return list(groups.values())


class GroupedTranscripts:
    def __init__(self, raw, groups):
        self.raw, self.groups = raw, groups

    def __len__(self):
        return len(self.groups)

    def __getitem__(self, index):
        dna, meta, references = None, None, []
        for number in self.groups[index]:
            row = self.raw[number]
            current = parse_metadata(row["metadata"])
            # The segmentation dataset card defines one-based inclusive bounds.
            # Joint outputs and genome slices use zero-based half-open coordinates.
            current = replace(current, start=current.start - 1)
            sequence = str(row["dna_sequence"]).upper()
            if dna is None:
                dna, meta = sequence, current
            if sequence != dna or current.end - current.start != len(dna):
                raise ValueError(f"Grouped isoform DNA or coordinates differ at {current.transcript_id}")
            labels = np.asarray(row["labels"], dtype=np.float32)
            if labels.shape != (len(dna), 5):
                raise ValueError(f"Unexpected segmentation label geometry at {current.transcript_id}")
            exons = runs(labels[:, 1] >= 0.5)
            if not exons:
                raise ValueError(f"Annotated exons and terminal roles are missing for {current.transcript_id}")
            references.append(Reference(current.transcript_id, exons, runs(labels[:, 4] >= 0.5), _type_label(current.transcript_type)))
        return TranscriptGroup(meta, dna, tuple(references))


def _finding_paths(dataset):
    if dataset.finding_store is None:
        raise ValueError("Joint finding requires the native chromosome index and store")
    return [
        str(block["parquet_path"])
        for blocks in dataset.finding_store.groups.values()
        for block in blocks
    ]


def _validated_index(cache, fingerprint, finding, raw):
    if not cache.is_file():
        return None
    try:
        index = json.loads(cache.read_text())
        groups = index["groups"]
        if index["fingerprint"] != fingerprint or index["finding_windows"] != (len(finding) if finding is not None else 0):
            return None
        if index["group_hash"] != _json_hash(groups):
            return None
        flat = sorted(row for group in groups for row in group)
        if flat != list(range(len(raw) if raw is not None else 0)) or any(not group for group in groups):
            return None
        return index
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _select_remote_finding_files(config, assemblies):
    ref = config["path"]
    if not assemblies or is_local(ref) or config.get("data_files") or ref != "AIRI-Institute/genatator-gene-finding-dataset":
        return
    files = _repo_parquet_files(ref, config)
    descriptors = [Path(name).stem.split("__", maxsplit=2) for name in files]
    if not descriptors or any(len(parts) != 3 for parts in descriptors):
        return
    chroms = set().union(*(_chrom_aliases(chrom) for chrom in config.get("chromosomes", [])))
    subset = [
        name for name, (genome, chrom, _) in zip(files, descriptors, strict=True)
        if genome in assemblies and (not chroms or _chrom_aliases(chrom) & chroms)
    ]
    if not subset:
        raise ValueError(f"No remote finding blocks match {sorted(assemblies)} and {sorted(chroms)}")
    config["data_files"] = subset


def datasets_from_config(config, tokenizer, nucleotide_tokenizer, *, finding_only, segmentation_only=False, per_transcript=False):
    finding = None
    finding_config = None
    if not segmentation_only:
        finding_config = dict(config["finding"], model_family="bpe")
        finding_assemblies = _dataset_genomes(finding_config, HUMAN_FINDING, "Finding")
        targets = channel_indices("finding_edge", finding_config) + channel_indices("finding_region", finding_config)
        finding_config["target_indices"] = targets
        _select_remote_finding_files(finding_config, finding_assemblies)
        finding = GenatatorDataset(finding_config, "finding_edge", tokenizer, for_inference=not per_transcript)
        found = {key[0] for key in finding.finding_window_groups}
        if not found or (finding_assemblies and not found <= finding_assemblies):
            raise ValueError(f"Finding loader selected unexpected assemblies {sorted(found)}")
        logger.info("Verified finding assemblies %s across %d windows", sorted(found), len(finding))

    segmentation_config = config.get("segmentation") if not finding_only else None
    raw, allowed = None, None
    if not finding_only:
        allowed = _dataset_genomes(segmentation_config, HUMAN_SEGMENTATION, "Segmentation")
        raw = load_dataset_auto(dict(segmentation_config, _task="segmentation"))
        if not isinstance(raw, DirectParquetTranscriptIndex) or not len(raw):
            raise ValueError("Joint segmentation requires the native direct parquet index and labeled transcripts")

    identity = {
        "version": INDEX_VERSION,
        "finding": finding_config,
        "finding_files": _manifest(_finding_paths(finding)) if finding is not None else [],
        "segmentation": segmentation_config,
        "segmentation_files": _manifest(raw.files) if raw is not None else [],
        "tokenizer": hashlib.sha256(tokenizer.backend_tokenizer.to_str().encode()).hexdigest(),
        "nucleotide_tokenizer": hashlib.sha256(nucleotide_tokenizer.backend_tokenizer.to_str().encode()).hexdigest(),
        "group_by": ["assembly", "chromosome", "gene", "strand", "start", "end"],
    }
    if per_transcript:
        # Keep the native row order and each transcript's own five label tracks.
        identity["group_by"] = None
        return finding, raw, _json_hash(identity)
    fingerprint = _json_hash(identity)
    root = Path(os.environ.get("GENATATOR_CACHE_DIR", Path.home() / ".cache/genatator")).expanduser() / "joint_indexes"
    root.mkdir(parents=True, exist_ok=True)
    cache = root / f"{fingerprint}.json"
    with FileLock(str(cache) + ".lock"):
        index = _validated_index(cache, fingerprint, finding, raw)
        if index is None:
            groups = materialize_groups(raw, allowed) if raw is not None else []
            index = {"fingerprint": fingerprint, "finding_windows": len(finding) if finding is not None else 0, "groups": groups, "group_hash": _json_hash(groups)}
            atomic_save_json(index, cache)
        logger.info("Joint index %s has %d finding windows and %d transcript spans", cache, index["finding_windows"], len(index["groups"]))
    return finding, GroupedTranscripts(raw, index["groups"]) if raw is not None else None, fingerprint
