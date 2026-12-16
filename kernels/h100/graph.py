"""One fixed-shape CUDA replay per inference component, with fresh output storage."""

from types import MethodType

import torch

from .backbone import dense_capture


def _copy_result(value):
    if isinstance(value, torch.Tensor):
        return value.clone()
    if isinstance(value, tuple):
        return tuple(_copy_result(t) for t in value)
    if isinstance(value, dict):
        result = type(value)()
        for k, v in value.items():
            result[k] = _copy_result(v)
        return result
    return value


class _Replay:
    """Capture only after the same call shape has repeated. Never cache predictions."""

    def __init__(self, module):
        self.module = module
        self.key = None
        self.graph = None
        self.replays = 0

    def clear(self):
        self.graph = self.key = self.result = self.inputs = None

    # PyTorch 2.5 registers RNG offset tensors at graph creation. These must
    # remain writable when a future training capture runs outside inference mode.
    @torch.inference_mode(False)
    @torch.no_grad()
    def __call__(self, run, args, identity):
        device = args[0].device
        stream = torch.cuda.current_stream(device)
        key = (
            identity,
            tuple((x.shape, x.dtype, x.stride()) for x in args),
            device,
            stream.cuda_stream,
            torch.is_inference_mode_enabled(),
            torch.is_autocast_enabled(),
            torch.get_autocast_dtype("cuda"),
            torch.get_float32_matmul_precision(),
            next(self.module.parameters()).data_ptr(),
        )
        if key != self.key:
            self.clear()
            self.key = key
            return run(*args)
        if self.graph is None:
            self.inputs = tuple(x.clone() for x in args)
            capture = torch.cuda.Stream(device=device)
            capture.wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.autocast(
                "cuda",
                enabled=torch.is_autocast_enabled(),
                dtype=torch.get_autocast_dtype("cuda"),
                cache_enabled=False,
            ):
                with torch.cuda.stream(capture):
                    run(*self.inputs)
                with torch.cuda.graph(graph, stream=capture):
                    self.result = run(*self.inputs)
            stream.wait_stream(capture)
            self.graph = graph
        else:
            for dst, src in zip(self.inputs, args, strict=True):
                dst.copy_(src)
        self.graph.replay()
        self.replays += 1
        return _copy_result(self.result)


def _eligible(module, x):
    return (
        not module.training
        and not torch.is_grad_enabled()
        and x is not None
        and x.is_cuda
        and x.size(0) == 1
        and not torch.cuda.is_current_stream_capturing()
    )


def _plain(self, *args, **kwargs):
    ids, mask = kwargs.get("input_ids"), kwargs.get("attention_mask")
    if (
        args
        or not _eligible(self, ids)
        or mask is None
        or kwargs.get("inputs_embeds") is not None
        or kwargs.get("position_ids") is not None
        or kwargs.get("output_attentions")
        or kwargs.get("return_dict") is not True
        or not bool((mask == 1).all())
    ):
        return self._h100_forward(*args, **kwargs)
    hidden = bool(kwargs.get("output_hidden_states", False))
    flash = self.config._attn_implementation == "flash_attention_2"

    def run(x, valid):
        # Pre-unpad the B1 dense case. The HF helper normally reads max_length
        # from a CUDA scalar, which is not allowed during stream capture.
        if flash:
            n = x.size(1)
            cu = torch.arange(2, dtype=torch.int32, device=x.device) * n
            out = self._h100_forward(
                input_ids=x.view(-1),
                attention_mask=valid,
                cu_seqlens=cu,
                max_seqlen=n,
                batch_size=1,
                seq_len=n,
                output_hidden_states=hidden,
                return_dict=True,
            )
            if out.last_hidden_state.ndim == 2:
                out["last_hidden_state"] = out.last_hidden_state.unsqueeze(0)
            return out
        return self._h100_forward(
            input_ids=x, attention_mask=valid, output_hidden_states=hidden, return_dict=True
        )

    token = dense_capture.set(True)
    try:
        with torch.cuda.device(ids.device):
            return self._h100_replay(run, (ids, mask), (hidden, flash))
    finally:
        dense_capture.reset(token)


def _amt(self, *args, **kwargs):
    ids, mask = kwargs.get("input_ids"), kwargs.get("attention_mask")
    if args or not _eligible(self, ids) or mask is None or len(kwargs) != 2:
        return self._h100_forward(*args, **kwargs)
    # The complete recurrence resets state before and after each request.
    # A partially padded batch uses native masks throughout the graph.
    dense = bool((mask == 1).all())
    token = dense_capture.set(dense)
    try:
        with torch.cuda.device(ids.device):
            return self._h100_replay(
                lambda x, m: self._h100_forward(input_ids=x, attention_mask=m), (ids, mask), dense
            )
    finally:
        dense_capture.reset(token)


def _unet(self, x):
    if not _eligible(self, x) or x.size(-1) != self._h100_chunk:
        return self._h100_forward(x)
    with torch.cuda.device(x.device):
        return self._h100_replay(self._h100_forward, (x,), None)


def _pad(self, attention_mask, dtype=float):
    if attention_mask.ndim != 2 or self.use_sink or not self.num_mem_tokens:
        return self._h100_pad(attention_mask, dtype=dtype)
    return torch.nn.functional.pad(attention_mask.to(dtype), (0, self.num_mem_tokens), value=1)


def _zero(self):
    # Match the sequence wrapper's state dtype. Allocate on the destination
    # directly instead of doing a synchronous CPU-to-GPU copy each segment.
    ref = next(self.layer.parameters())
    self.first_seg, self.seg_num = True, 0
    self.W_mem = ref.new_zeros((1, self.n_heads, self.d_key // self.n_heads, self.d_model // self.n_heads))
    if self.use_denom:
        self.z = ref.new_zeros((1, self.n_heads, self.d_key // self.n_heads))


def _clear(module, incompatible):
    module._h100_replay.clear()


def _bind(module, method):
    module._h100_forward = module.forward
    module._h100_replay = _Replay(module)
    module.forward = MethodType(method, module)
    module.register_load_state_dict_post_hook(_clear)


def install_graph(model, chunk_size):
    from genatator_core.backbones import HiddenStateBackbone
    from genatator_core.unet import UNET1DSegmentationHead

    for module in model.modules():
        if isinstance(module, HiddenStateBackbone):
            _bind(module._encoder(), _plain)
        elif isinstance(module, UNET1DSegmentationHead):
            module._h100_chunk = chunk_size
            _bind(module, _unet)
        elif type(module).__name__ == "AssociativeRecurrentWrapper":
            cell = module.memory_cell
            if (
                cell.act_on
                or cell.attend_to_previous_input
                or cell.use_sink
                or module.rmt_config.get("sliding_window")
            ):
                continue
            cell._h100_pad = cell.pad_attention_mask
            cell.pad_attention_mask = MethodType(_pad, cell)
            for layer in cell.get_layers():
                if not getattr(layer, "_genatator_fp32_associative_memory", False):
                    layer.zero_mem = MethodType(_zero, layer)
            _bind(module, _amt)
    return model
