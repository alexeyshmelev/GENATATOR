"""Strand-specific donor–acceptor compatibility on encoder nucleotide states."""

import torch
from torch import nn
from torch.nn import functional as F


class JunctionHead(nn.Module):
    width = 768

    def __init__(self, encoder_width, rope_theta):
        super().__init__()
        self.donor = nn.ModuleList(nn.Linear(encoder_width, self.width) for _ in range(2))
        self.acceptor = nn.ModuleList(nn.Linear(encoder_width, self.width) for _ in range(2))
        self.rope_theta = rope_theta

    def _project(self, values, sites, projection, strand):
        positions = torch.as_tensor(sites, dtype=torch.long, device=values.device)
        genomic = positions if strand == "+" else values.shape[0] - 1 - positions
        encoded = projection(values.index_select(0, genomic))
        frequencies = self.rope_theta ** (-torch.arange(0, self.width, 2, device=values.device).float() / self.width)
        angles = positions.float()[:, None] * frequencies
        left, right = encoded.float().chunk(2, dim=-1)
        cosine, sine = angles.cos(), angles.sin()
        return torch.cat((left * cosine - right * sine, right * cosine + left * sine), dim=-1).to(encoded.dtype)

    def project_sites(self, values, sites, strand):
        strand_index = 0 if strand == "+" else 1
        return (
            self._project(values, sites.donors, self.donor[strand_index], strand),
            self._project(values, sites.acceptors, self.acceptor[strand_index], strand),
        )

    def supervised_loss(self, values, sites, positives, strand):
        if not sites.donors or not sites.acceptors:
            return None
        donors, acceptors = self.project_sites(values, sites, strand)
        logits = donors @ acceptors.T
        donor_indices = {site: i for i, site in enumerate(sites.donors)}
        acceptor_indices = {site: i for i, site in enumerate(sites.acceptors)}
        target = torch.zeros_like(logits)
        for donor, acceptor in positives:
            target[donor_indices[donor], acceptor_indices[acceptor]] = 1
        return F.binary_cross_entropy_with_logits(logits.float(), target.float())

    def scoring_function(self, values, sites, strand):
        donors, acceptors = self.project_sites(values, sites, strand)
        acceptor_indices = {site: i for i, site in enumerate(sites.acceptors)}

        def score(ordered_donors, acceptor):
            # Valid donors are a prefix of the sorted site list.
            key = acceptors[acceptor_indices[acceptor]]
            return F.logsigmoid((donors[:len(ordered_donors)] @ key).float()).cpu().tolist()

        return score
