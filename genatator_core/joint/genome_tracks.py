"""Reconstruct strand-specific joint tracks and apply the existing finding rules."""

from pathlib import Path

import numpy as np

from genatator_core.metrics_training import EDGE_CLASS_NAMES, REGION_CLASS_NAMES
from genatator_core.postprocess import (
    filter_intervals_by_intragenic_bool,
    find_tss_polya_pairs_from_peak_indices,
    peak_finding_indices,
)
from genatator_core.run_management import FINDING_POSTPROCESS_DEFAULTS


CHANNELS = (*EDGE_CLASS_NAMES, *REGION_CLASS_NAMES)
RC_CHANNELS = (1, 0, 3, 2, 5, 4)
GLOBAL_CHUNK_SIZE = 70_000_000


def window_plan(length, context, average_token_length, overlap, extension_ratio, drop_last):
    """Use the released pipeline's dataset-style starts and extra BPE context."""
    width = max(1, int(context * average_token_length))
    extension = max(0, int(width * extension_ratio) - width)
    stride = max(1, width - int(overlap * width))
    count = max(1, (length - stride if drop_last else length) // stride)
    windows = [(i * stride, min(i * stride + width, length)) for i in range(count)]
    if not drop_last and windows[-1][1] < length:
        windows.append((windows[-1][1], length))
    return [(lo, min(hi + extension, length), rc) for rc in (False, True) for lo, hi in windows]


def update_track(track, offsets, scores, window):
    """Apply the released NaN overwrite and pairwise slice-mean rules."""
    start, end, reverse = window
    if len(scores) > 2:
        offsets = offsets[1:-1]
        scores = scores[1:-1]
    lo, hi = offsets.T
    valid = hi > lo
    lo, hi, scores = lo[valid], hi[valid], scores[valid]
    left, right = (end - hi, end - lo) if reverse else (start + lo, start + hi)
    left = np.clip(left, 0, track.shape[1])
    right = np.clip(right, 0, track.shape[1])
    size = right - left
    # Bucketing by width preserves the per-token float32 mean. Nonoverlapping
    # token spans can be updated together without changing read-after-write order.
    order = np.argsort(left, kind="stable")
    if np.any(left[order][1:] < right[order][:-1]):
        for a, b, values in zip(left, right, scores, strict=True):
            if a == b:
                continue
            current = track[:, a:b]
            means = current.mean(axis=1).astype(np.float64)
            update = np.where(np.isnan(current).any(axis=1), values, (means + values) * 0.5)
            track[:, a:b] = update[:, None]
        return
    for width in np.unique(size):
        if width <= 0:
            continue
        indices = np.flatnonzero(size == width)
        positions = left[indices, None] + np.arange(width)
        current = track[:, positions]
        means = current.mean(axis=2).astype(np.float64)
        values = scores[indices].T
        update = np.where(np.isnan(current).any(axis=2), values, (means + values) * 0.5)
        track[:, positions] = update[:, :, None]


def reconstruct(length, plan, read_window, result):
    """Read results in genomic window order irrespective of GPU completion order."""
    orientations = np.full((2, len(CHANNELS), length), np.nan, dtype=np.float32)
    for index, window in enumerate(plan):
        offsets, scores = read_window(index)
        update_track(orientations[int(window[2])], offsets, scores, window)
    for lo in range(0, length, 1 << 20):
        sl = slice(lo, lo + (1 << 20))
        forward, reverse = np.nan_to_num(orientations[:, :, sl], nan=0.0, copy=False)
        result[:, sl] = 0.5 * (forward + reverse[list(RC_CHANNELS)])


def find_intervals(tracks, chrom, config, *, finding_only):
    """Apply the appropriate existing boundary convention for each output mode."""
    options = dict(FINDING_POSTPROCESS_DEFAULTS)
    if not finding_only:
        options["peak_prominence"] = 0.10
    options.update(config)
    length = tracks.shape[1]
    boundaries = [[], [], [], []]
    for lo in range(0, length, GLOBAL_CHUNK_SIZE):
        chunk = tracks[[0, 2, 1, 3], lo:lo + GLOBAL_CHUNK_SIZE]
        peaks = peak_finding_indices(
            chunk, options["low_pass_fraction"], options["peak_prominence"],
            options["peak_distance"], options["peak_height"], coordinate_offset=lo,
        )
        for values, block in zip(boundaries, peaks, strict=True):
            values.append(block)
    positions = [np.concatenate(values) for values in boundaries]
    pairs = find_tss_polya_pairs_from_peak_indices(
        *positions, sequence_length=length, chrom_name=chrom, window_size=options["interval_window_size"],
        k=options["max_pairs_per_seed"], progress_every=options["pairing_progress_every"],
    )
    if not finding_only:
        # The published complete-annotation pipeline slices [left_peak, right_peak).
        # The existing finding-only scorer uses the inclusive right peak (+1).
        for pair in pairs:
            pair["end"] -= 1
    filtered = filter_intervals_by_intragenic_bool(
        pairs, tracks[4] > options["prob_threshold"], tracks[5] > options["prob_threshold"],
        options["zero_fraction_drop_threshold"],
    )
    return filtered, len(pairs), options


def reference_targets(path: Path, chrom: str, length: int):
    """Derive exact-site and union-region targets from annotated chr20 transcripts."""
    target = np.zeros((len(CHANNELS), length), dtype=np.bool_)
    references = 0
    with path.open() as handle:
        for line in handle:
            if line.startswith("#") or not line.strip():
                continue
            seqid, _, kind, first, last, _, strand, _, _ = line.rstrip("\n").split("\t", 8)
            if seqid != chrom or kind not in {"mRNA", "lnc_RNA"} or strand not in {"+", "-"}:
                continue
            lo, hi = int(first) - 1, int(last)
            if not 0 <= lo < hi <= length:
                raise ValueError(f"Reference interval {seqid}:{first}-{last} exceeds the FASTA bounds")
            if strand == "+":
                target[0, lo] = target[2, hi - 1] = True
                target[4, lo:hi] = True
            else:
                target[1, hi - 1] = target[3, lo] = True
                target[5, lo:hi] = True
            references += 1
    if not references:
        raise ValueError(f"No mRNA or lnc_RNA annotation for {chrom} in {path}")
    return target


def binary_auc(truth, scores, block_size=1 << 20):
    """Compute exact tie-aware ROC-AUC and average precision with bounded sorts."""
    records = []
    for lo in range(0, len(scores), block_size):
        block = scores[lo:lo + block_size]
        flags = truth[lo:lo + block_size]
        values, inverse, counts = np.unique(block, return_inverse=True, return_counts=True)
        positive = np.bincount(inverse[flags], minlength=len(values))
        records.append((values, counts, positive))
    values, counts, positive = (np.concatenate(items) for items in zip(*records, strict=True))
    distinct, inverse = np.unique(values, return_inverse=True)
    total = np.zeros(len(distinct), dtype=np.int64)
    positives = np.zeros_like(total)
    np.add.at(total, inverse, counts)
    np.add.at(positives, inverse, positive)
    negatives = total - positives
    p, n = int(positives.sum()), int(negatives.sum())
    if not p or not n:
        return {"roc_auc": None, "pr_auc": None}
    auc = np.dot(positives, negatives.cumsum() - 0.5 * negatives) / (p * n)
    precision = positives[::-1].cumsum() / total[::-1].cumsum()
    ap = np.dot(positives[::-1], precision) / p
    return {"roc_auc": float(auc), "pr_auc": float(ap)}


def track_metrics(path, chrom, tracks):
    truth = reference_targets(path, chrom, tracks.shape[1])
    return {name: binary_auc(truth[i], tracks[i]) for i, name in enumerate(CHANNELS)}
