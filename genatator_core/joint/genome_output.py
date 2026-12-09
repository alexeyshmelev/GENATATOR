"""Apply the released terminal-variant and overlapping-gene output rules."""

from itertools import groupby


def group_key(record):
    return record["chrom"], record["strand"], record["transcript_type"]


def overlapping_groups(records):
    ordered = sorted(records, key=lambda row: (*group_key(row), row["start"], row["end"]))
    for _, strand_records in groupby(ordered, key=group_key):
        group = []
        end = -1
        for record in strand_records:
            if group and record["start"] > end:
                yield group
                group = []
            end = max(end, record["end"]) if group else record["end"]
            group.append(record)
        if group:
            yield group


def absolute_segments(record, name):
    return tuple((record["start"] + lo, record["start"] + hi) for lo, hi in record[name])


def internal_structure_key(record):
    exons = absolute_segments(record, "exons")
    if len(exons) == 1:
        return (1,)
    return len(exons), exons[0][1], exons[-1][0], exons[1:-1]


def longest_terminal_variants(records):
    for group in overlapping_groups(records):
        best = {}
        for record in group:
            key = internal_structure_key(record)
            previous = best.get(key)
            if previous is None or record["end"] - record["start"] > previous["end"] - previous["start"]:
                best[key] = record
        yield from best.values()


def final_records(records):
    unique = {}
    for record in longest_terminal_variants(records):
        key = (*group_key(record), absolute_segments(record, "exons"), absolute_segments(record, "cds"))
        unique.setdefault(key, record)

    for gene_index, group in enumerate(overlapping_groups(unique.values()), 1):
        gene = f"GENATATOR_gene_{gene_index:06d}"
        for tx_index, record in enumerate(group, 1):
            phases = {}
            elapsed = 0
            for lo, hi in sorted(record["cds"], reverse=record["strand"] == "-"):
                phases[(lo, hi)] = (3 - elapsed % 3) % 3
                elapsed += hi - lo
            yield dict(record, gene_id=gene, transcript_id=f"{gene}.t{tx_index}", cds_phases=phases)
