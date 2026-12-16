"""One CUDA graph for the exact even-length SDPA local forward."""
import torch


def _attention(q, k, v, bias, causal):
    return torch.ops.aten._efficient_attention_forward(
        q, k, v, bias, None, None, None, None, 0.1, 2 if causal else 0, True,
        window_size=129 if causal else None,
    )


class ParallelHeads:
    def __init__(self, q, k, v, bias):
        _, heads, length, width = q.shape
        assert length % 2 == 0 and length > 128 and width == 64
        self.inputs = [x.contiguous().clone() for x in (q, k, v)]
        self.bias = torch.empty_strided(bias.shape, bias.stride(), dtype=bias.dtype, device=bias.device)
        self.bias.copy_(bias)
        self.out = torch.empty_like(self.inputs[0])
        self.lse = q.new_empty((1, heads, length), dtype=torch.float32)
        self.graph = torch.cuda.CUDAGraph()
        capture = torch.cuda.Stream()
        capture.wait_stream(torch.cuda.current_stream())
        workers = [torch.cuda.Stream() for _ in range(heads)]

        def compute():
            first = None
            for i, worker in enumerate(workers):
                worker.wait_stream(capture)
                with torch.cuda.stream(worker):
                    qi, ki, vi = (x[:, i].unsqueeze(2) for x in self.inputs)
                    # A prefix with 64 fewer queries and bottom-right
                    # anchoring sees exactly [row-64, row+64]. The last 64
                    # rows retain their native explicit mask. Each prefix
                    # and tail consumes an integer number of Philox groups.
                    for region, causal in [(slice(None, -64), True), (slice(-64, None), False)]:
                        result = _attention(qi[:, region], ki, vi, self.bias[:, :, region], causal)
                        if first is None:
                            first = result[2:4]
                        self.out[:, i, region].copy_(result[0].squeeze(2))
                        n = result[0].size(1)
                        self.lse[:, i, region].copy_(result[1][:, 0, :n])
            for worker in workers:
                capture.wait_stream(worker)
            return first

        with torch.random.fork_rng(devices=[q.device.index]):
            with torch.cuda.stream(capture):
                compute()
            with torch.cuda.graph(self.graph, stream=capture):
                self.random = compute()
        torch.cuda.current_stream().wait_stream(capture)

    def __call__(self, q, k, v, bias):
        for target, source in zip(self.inputs, (q, k, v)):
            target.copy_(source)
        self.bias.copy_(bias)
        self.graph.replay()
        return self.out.clone(), self.lse.clone(), *(t.clone() for t in self.random)


class LocalForward:
    """Share at most two captured head plans across layers of a single encoder."""

    def __init__(self):
        self.plans = {}

    def __call__(self, q, k, v, bias):
        with torch.cuda.device(q.device):
            key = (q.shape, q.device, bias.stride(), torch.cuda.current_stream().cuda_stream)
            if key not in self.plans:
                if len(self.plans) == 2:
                    self.plans.pop(next(iter(self.plans)))
                self.plans[key] = ParallelHeads(q, k, v, bias)
            return self.plans[key](q, k, v, bias)
