"""Exon candidates, reference labels and exact junction graph search."""

from bisect import bisect_left
from dataclasses import dataclass
from itertools import groupby

import numpy as np


Interval = tuple[int, int]
Chain = tuple[Interval, ...]


def orient(interval: Interval, length: int, strand: str) -> Interval:
    """Map a half-open local interval between genomic and transcript order."""
    if strand not in ("+", "-"):
        raise ValueError(f"Unknown strand {strand!r}")
    start, end = interval
    if not 0 <= start < end <= length:
        raise ValueError(f"Interval {interval} is outside a span of {length} bases")
    return (start, end) if strand == "+" else (length - end, length - start)


def runs(mask) -> tuple[Interval, ...]:
    changes = np.flatnonzero(np.diff(np.asarray(mask, dtype=np.int8), prepend=0, append=0))
    return tuple(zip(changes[::2].tolist(), changes[1::2].tolist()))


@dataclass(frozen=True)
class Sites:
    acceptors: tuple[int, ...]
    donors: tuple[int, ...]

    @property
    def terminals(self) -> tuple[int, int] | None:
        if not self.acceptors or not self.donors:
            return None
        return self.acceptors[0], self.donors[-1] + 1


def reference_structure(chains: tuple[Chain, ...], length: int, strand: str):
    """Return site channels in genomic order, filling and transcript-order sites."""
    donors, acceptors, positives = set(), set(), set()
    target = np.zeros((length, 4), dtype=np.float32)
    filling = np.zeros(length, dtype=np.float32)
    channel = 0 if strand == "+" else 2
    for chain in chains:
        ordered = tuple(sorted(chain, reverse=strand == "-"))
        boundaries = []
        for lo, hi in ordered:
            if not 0 <= lo < hi:
                raise ValueError(f"Invalid annotated exon {(lo, hi)}")
            if lo < length:
                filling[lo:min(hi, length)] = 1
            g_donor, g_acceptor = (hi - 1, lo) if strand == "+" else (lo, hi - 1)
            donor = g_donor if strand == "+" else length - 1 - g_donor
            acceptor = g_acceptor if strand == "+" else length - 1 - g_acceptor
            boundaries.append((donor, acceptor))
            if 0 <= g_donor < length:
                donors.add(donor)
                target[g_donor, channel] = 1
            if 0 <= g_acceptor < length:
                acceptors.add(acceptor)
                target[g_acceptor, channel + 1] = 1
        for upstream, downstream in zip(boundaries, boundaries[1:]):
            donor, acceptor = upstream[0], downstream[1]
            if acceptor <= donor + 1:
                raise ValueError(f"Annotated exons do not delimit a positive intron: {donor}, {acceptor}")
            if 0 <= donor < length and 0 <= acceptor < length:
                positives.add((donor, acceptor))
    return target, filling, Sites(tuple(sorted(acceptors)), tuple(sorted(donors))), positives


def selected_sites(probabilities, strand: str, threshold: float) -> Sites:
    if not 0 < threshold < 1:
        raise ValueError("splice_site_threshold must be between zero and one")
    if strand not in ("+", "-"):
        raise ValueError(f"Unknown strand {strand!r}")
    offset = 0 if strand == "+" else 2
    scores = probabilities if strand == "+" else probabilities[::-1]
    return Sites(
        tuple(np.flatnonzero(scores[:, offset + 1] >= threshold).tolist()),
        tuple(np.flatnonzero(scores[:, offset] >= threshold).tolist()),
    )


class CandidateContextOverflow(ValueError):
    """A complete candidate prefix or reference history exceeds the decoder context."""


def candidate_exons(sites: Sites, filling, strand: str, *, capacity=None) -> tuple[Interval, ...]:
    """Pair sites within each contiguous filling run, including both endpoints."""
    if strand not in ("+", "-"):
        raise ValueError(f"Unknown strand {strand!r}")
    oriented = filling if strand == "+" else filling[::-1]
    ranges = []
    count = 0
    for lo, hi in runs(np.asarray(oriented) >= 0.5):
        acceptor_begin = bisect_left(sites.acceptors, lo)
        acceptor_end = bisect_left(sites.acceptors, hi)
        donor_end = bisect_left(sites.donors, hi)
        for start in sites.acceptors[acceptor_begin:acceptor_end]:
            donor_begin = bisect_left(sites.donors, start)
            count += donor_end - donor_begin
            ranges.append((start, donor_begin, donor_end))
    if capacity is not None and count > capacity:
        raise CandidateContextOverflow(f"Selected {count} candidate exons. Prefix capacity is {capacity} with framing and history reserved.")
    return tuple((start, sites.donors[index] + 1) for start, begin, end in ranges for index in range(begin, end))


def best_paths(entries, k: int):
    """Stable score order with a deterministic coordinate order for ties."""
    return sorted(entries, key=lambda entry: (-entry[0], entry[1]))[:k]


def graph_chains(candidates: tuple[Interval, ...], sites: Sites, score_acceptor, k: int):
    """Exact forward top K with one score per valid donor–acceptor pair.

    Paths sharing their final donor have the same possible next edges, so only
    the best K of those paths can contribute to the best K complete chains.
    """
    if k < 1:
        raise ValueError("top_k must be positive")
    terminal = sites.terminals
    if terminal is None or not candidates:
        return []
    first, last = terminal
    by_donor = {}
    groups = {start: tuple(exons) for start, exons in groupby(sorted(set(candidates)), key=lambda exon: exon[0])}
    for start in sites.acceptors:
        # d + 1 < a is required for a nonempty half-open intron.
        valid_donors = sites.donors[:bisect_left(sites.donors, start - 1)]
        scores = score_acceptor(valid_donors, start) if valid_donors else ()
        if start not in groups:
            continue
        if start == first:
            incoming = [(0.0, ())]
        else:
            incoming = best_paths(
                ((score + float(edge), chain)
                 for donor, edge in zip(valid_donors, scores, strict=True)
                 for score, chain in by_donor.get(donor, ())),
                k,
            )
        for exon in groups[start]:
            donor = exon[1] - 1
            paths = [(score, chain + (exon,)) for score, chain in incoming]
            by_donor[donor] = best_paths((*by_donor.get(donor, ()), *paths), k)
    return by_donor.get(last - 1, [])
