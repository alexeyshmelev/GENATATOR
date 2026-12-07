"""Reproducible shuffled streams for one encoder sample per rank."""

import torch


class ShuffledStream:
    def __init__(self, size, seed):
        if size < 1:
            raise ValueError("A participating dataset has no samples")
        self.size = size
        self.generator = torch.Generator()
        self.generator.manual_seed(seed)
        self.order = torch.randperm(size, generator=self.generator)
        self.epoch = self.cursor = 0

    def take(self, used):
        if len(used) >= self.size:
            raise ValueError("A dataset has fewer samples than its per-update global allocation")
        while True:
            if self.cursor == self.size:
                self.order = torch.randperm(self.size, generator=self.generator)
                self.cursor = 0
                self.epoch += 1
            index = int(self.order[self.cursor])
            self.cursor += 1
            if index not in used:
                used.add(index)
                return index

    def state_dict(self):
        return {
            "size": self.size, "epoch": self.epoch, "cursor": self.cursor,
            "order": self.order, "generator": self.generator.get_state(),
        }

    def load_state_dict(self, state):
        if self.size != state["size"]:
            raise ValueError("Dataset size changed since the sampler checkpoint")
        self.epoch = state["epoch"]
        self.cursor = state["cursor"]
        self.order = state["order"].cpu()
        self.generator.set_state(state["generator"].cpu())


class JointSampler:
    """Every rank advances the same global schedule and consumes its own slot."""

    def __init__(self, sizes, seed, rank, world, accumulation):
        if "finding" not in sizes or not 0 <= rank < world or accumulation < 1:
            raise ValueError("Invalid joint sampler setup")
        self.datasets = tuple(sizes)
        self.streams = {name: ShuffledStream(size, seed + offset) for offset, (name, size) in enumerate(sizes.items())}
        self.rank, self.world, self.accumulation = rank, world, accumulation
        self.slots = 0

    def update(self):
        used = {name: set() for name in self.datasets}
        for _ in range(self.accumulation):
            for rank in range(self.world):
                name = self.datasets[self.slots % len(self.datasets)]
                index = self.streams[name].take(used[name])
                self.slots += 1
                if rank == self.rank:
                    yield name, index

    def state_dict(self):
        return {"slots": self.slots, "world": self.world, "accumulation": self.accumulation,
                "streams": {name: loader.state_dict() for name, loader in self.streams.items()}}

    def load_state_dict(self, state):
        if state["world"] != self.world or state["accumulation"] != self.accumulation:
            raise ValueError("Exact resume requires the same world size and accumulation")
        if state["streams"].keys() != self.streams.keys():
            raise ValueError("Participating datasets changed since the sampler checkpoint")
        self.slots = state["slots"]
        for name, stream in self.streams.items():
            stream.load_state_dict(state["streams"][name])
