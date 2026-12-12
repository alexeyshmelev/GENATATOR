"""Shared free-running decoding of a supplied sequence span."""

import logging

import torch

from .data import tokenize_span
from .validation import cds_for_chain


logger = logging.getLogger(__name__)


def prediction_settings(config):
    settings = dict(config["inference"])
    settings.setdefault("top_k", 1)
    if int(settings.get("batch_size", 1)) != 1:
        raise ValueError("Joint inference requires batch size one")
    if int(settings["top_k"]) < 1:
        raise ValueError("top_k must be positive")
    threshold = settings["splice_site_threshold"]
    if not isinstance(threshold, (float, int)) or not 0 < threshold < 1:
        raise ValueError("splice_site_threshold must be between zero and one")
    return settings


def locus_records(model, dna, locus, locus_index, tokenizer, nucleotide, device, settings):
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
