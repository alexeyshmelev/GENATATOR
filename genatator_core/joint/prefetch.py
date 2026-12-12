"""Prepare marked joint batches ahead of the CUDA training loop."""

from copy import deepcopy
import os

import torch
from torch.utils.data import DataLoader, Dataset

from .data import training_span


class JointSamples(Dataset):
    """Use the original sample constructors entirely on the CPU."""

    def __init__(self, finding, segmentation, config, tokenizer, nucleotide):
        self.finding = finding
        self.segmentation = segmentation
        self.config = config
        self.tokenizer = tokenizer
        self.nucleotide = nucleotide

    def __getitem__(self, assignment):
        source, index = assignment
        if source == "finding":
            item = {key: value for key, value in self.finding[index].items() if isinstance(value, torch.Tensor)}
        else:
            item = training_span(self.segmentation[index], self.config["segmentation"], self.tokenizer, self.nucleotide)
        return assignment, item


def _unchanged_rows(rows):
    return rows


def _worker_setup(_worker_id):
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    torch.set_num_threads(1)


class UpdateAssignments:
    def __init__(self, sampler):
        # Prefetch may advance this copy. Only a consumed update advances the
        # sampler saved in a training checkpoint.
        self.sampler = deepcopy(sampler)
        self.stopped = False

    def __iter__(self):
        while not self.stopped:
            yield list(self.sampler.update())


class JointBatchLoader:
    def __init__(self, sampler, datasets, device, workers, prefetch_factor):
        self.sampler = sampler
        self.device = device
        self.pin_memory = device.type == "cuda"
        self.assignments = UpdateAssignments(sampler)
        self.loader = DataLoader(
            datasets, batch_sampler=self.assignments, collate_fn=_unchanged_rows,
            num_workers=workers, multiprocessing_context="spawn", prefetch_factor=prefetch_factor,
            pin_memory=self.pin_memory, worker_init_fn=_worker_setup,
            generator=torch.Generator().manual_seed(0),
        )
        self.batches = iter(self.loader)

    def next_batch(self):
        rows = next(self.batches)
        assignments = list(self.sampler.update())
        # PyTorch's pin-memory traverser converts tuples to Python lists.
        if [tuple(row[0]) for row in rows] != assignments:
            raise RuntimeError("An asynchronous joint batch does not match the sampler")
        examples = []
        for (source, _), item in rows:
            if source == "finding":
                item = {name: value.unsqueeze(0).to(self.device, non_blocking=self.pin_memory) for name, value in item.items()}
            examples.append((source, item))
        return examples

    def close(self, *, drain=True):
        self.assignments.stopped = True
        outstanding, self.batches = self.batches, None
        if drain and outstanding is not None:
            # Finish batches already sent to workers. The saved sampler only
            # counts optimizer updates consumed through next_batch().
            for _ in outstanding:
                pass
