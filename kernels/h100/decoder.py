"""Opt-in inference graphs for GENATATOR decoders with Transformers 4.57.6.

Only a single shape and stream are retained per head. Input features, token
history, scores, and K/V caches are initialized anew for every request.
"""

from types import MethodType

import torch

from . import gpt2


def _new_cache(self, *, device, dtype):
    from transformers.cache_utils import (
        DynamicCache,
        EncoderDecoderCache,
        SlidingWindowCache,
    )

    cache = SlidingWindowCache(
        config=self.decoder.config,
        max_batch_size=1,
        max_cache_len=self.context_size,
        device=device,
        dtype=dtype,
    )
    return EncoderDecoderCache(cache, DynamicCache())


def _refresh_cache(self, past_key_values):
    from transformers.cache_utils import DynamicCache, EncoderDecoderCache

    return EncoderDecoderCache(past_key_values.self_attention_cache, DynamicCache())


def install_cache_compatibility(model):
    """Adapt only the two obsolete keyword cache constructors for a native baseline."""
    from genatator_core.gpt_head import T5GemmaSegmentationHead

    for head in model.modules():
        if type(head) is T5GemmaSegmentationHead:
            head._new_generation_cache = MethodType(_new_cache, head)
            head._refresh_cross_attention_cache = MethodType(_refresh_cache, head)
    return model


def _capture(step):
    # A cached AMP cast from the caller may expire when its autocast scope
    # exits. Capture the casts from live weights inside the graph instead.
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.autocast(
        "cuda",
        enabled=torch.is_autocast_enabled(),
        dtype=torch.get_autocast_dtype("cuda"),
        cache_enabled=False,
    ):
        with torch.cuda.stream(stream):
            for _ in range(3):
                step()
        with torch.cuda.graph(graph, stream=stream):
            step()
    torch.cuda.current_stream().wait_stream(stream)
    return graph


def _signature(module, tensor):
    return (
        tensor.shape,
        tensor.device,
        tensor.dtype,
        torch.cuda.current_stream().cuda_stream,
        torch.is_autocast_enabled(),
        torch.get_autocast_dtype("cuda"),
        torch.is_inference_mode_enabled(),
        torch.get_float32_matmul_precision(),
        tuple(t.data_ptr() for t in module.parameters()),
        tuple(t.data_ptr() for t in module.buffers()),
    )


class _Generation:
    """Capture one append and, if needed, one sliding-window step."""

    def __init__(self, head, projected):
        from genatator_core.gpt_head import GPT2SegmentationHead
        from transformers.cache_utils import Cache, EncoderDecoderCache, StaticLayer

        self.head = head
        self.gpt2 = type(head) is GPT2SegmentationHead
        self.length = projected.size(1)
        self.context = head.context_size
        self.span = min(self.length, head.cross_attention_span)
        self.encoder = projected.clone()
        self.pos = torch.ones(1, device=projected.device, dtype=torch.long)
        self.last = torch.full_like(self.pos, self.context - 1)
        self.local = torch.arange(self.context, device=projected.device)
        self.offsets = torch.arange(self.span, device=projected.device)
        fresh, first = self._prefill(projected)
        self.previous = first.argmax(-1)
        self.output = first.new_empty((1, self.length, first.size(-1)))
        size = min(self.context, self.length)
        self.mask = projected.new_zeros((1, 1, 1, size))
        if hasattr(StaticLayer, "lazy_initialization"):
            layers = [StaticLayer(size) for _ in fresh.self_attention_cache.layers]
            for layer, source in zip(layers, fresh.self_attention_cache.layers):
                layer.lazy_initialization(source.keys)
            self_cache = Cache(layers=layers)
        else:
            # Transformers 4.55 allocates its static layers at construction.
            from transformers.cache_utils import StaticCache

            self_cache = StaticCache(
                config=head.decoder.config, max_batch_size=1, max_cache_len=size,
                device=projected.device, dtype=projected.dtype,
            )
        self.cache = EncoderDecoderCache(self_cache, fresh.cross_attention_cache)
        if self.gpt2 and self.length > self.context:
            self.window = projected.new_zeros((1, self.context, projected.size(-1)))
        self.cross = []
        if not self.gpt2 and self.length > self.span:
            for layer in head.decoder.layers:
                for proj in (layer.cross_attn.k_proj, layer.cross_attn.v_proj):
                    self.cross.append(proj(projected))
        self._reset(projected, fresh, first)
        if self.gpt2 and gpt2.supports(self):
            self.append = _capture(lambda: gpt2.append(self))
        else:
            self.append = _capture(lambda: self._step(False))
        if self.length > self.context:
            self.pos.fill_(self.context)
            self.shift = _capture(lambda: self._step(True))

    def _prefill(self, projected):
        head = self.head
        cache = head._new_generation_cache(device=projected.device, dtype=projected.dtype)
        pos = torch.zeros_like(self.pos)
        mask = (
            None
            if self.gpt2
            else head._bounded_generation_self_attention_mask(
                filled_length=1,
                cache_length=self.context,
                device=projected.device,
                dtype=projected.dtype,
            )
        )
        result = head.decoder(
            inputs_embeds=head._bos_embedding(device=projected.device).to(projected.dtype),
            position_ids=pos[None],
            cache_position=pos,
            attention_mask=mask,
            encoder_hidden_states=projected[:, : self.span],
            encoder_attention_mask=head._unmasked_cross_attention(),
            past_key_values=cache,
            use_cache=True,
        )
        return result.past_key_values, head.classifier(result.last_hidden_state)

    def _reset(self, projected, fresh, first):
        self.encoder.copy_(projected)
        self.pos.fill_(1)
        self.previous.copy_(first.argmax(-1))
        self.output[:, :1].copy_(first)
        self.mask.fill_(torch.finfo(self.mask.dtype).min)
        self.mask[..., 0] = 0
        if self.gpt2 and self.length > self.context:
            self.window[:, :1].copy_(self.head._bos_embedding(device=projected.device))
        for dst, src in zip(self.cache.self_attention_cache.layers, fresh.self_attention_cache.layers):
            for target, source in ((dst.keys, src.keys), (dst.values, src.values)):
                target.zero_()
                target[:, :, :1].copy_(source[:, :, :1])
        for dst, src in zip(self.cache.cross_attention_cache.layers, fresh.cross_attention_cache.layers):
            dst.keys.copy_(src.keys)
            dst.values.copy_(src.values)
        if self.cross:
            for i, layer in enumerate(self.head.decoder.layers):
                self.cross[2 * i].copy_(layer.cross_attn.k_proj(projected))
                self.cross[2 * i + 1].copy_(layer.cross_attn.v_proj(projected))

    def _indices(self):
        # The last full encoder slice stays anchored at the right boundary.
        return self.offsets + (self.pos - self.context + 1).clamp(max=self.length - self.span)

    def _shift_cache(self):
        for layer in self.cache.self_attention_cache.layers:
            for t in (layer.keys, layer.values):
                t.copy_(t.roll(-1, dims=2))
        if self.cross:
            indices = self._indices()
            for i, layer in enumerate(self.cache.cross_attention_cache.layers):
                for j, t in enumerate((layer.keys, layer.values)):
                    values = self.cross[2 * i + j].index_select(1, indices)
                    t.copy_(values.view(1, self.span, -1, t.size(-1)).transpose(1, 2))

    def _gemma(self, token, shifted):
        if shifted:
            self._shift_cache()
        return self.head.decoder(
            inputs_embeds=token,
            attention_mask={"sliding_attention": self.mask},
            position_ids=self.pos[None],
            cache_position=self.last if shifted else self.pos,
            encoder_hidden_states=self.encoder[:, : self.span],
            encoder_attention_mask=self.head._unmasked_cross_attention(),
            past_key_values=self.cache,
            use_cache=True,
        ).last_hidden_state

    def _gpt2(self, token, shifted):
        decoder = self.head.decoder
        encoder = self.encoder[:, : self.span]
        if shifted:
            # Learned positions change for every retained input, invalidating
            # every self-attention layer. Rebuild the complete causal window.
            self.window.copy_(torch.cat((self.window[:, 1:], token), dim=1))
            if self.span < self.length:
                encoder = self.encoder.index_select(1, self._indices())
            token = self.window
        elif self.length > self.context:
            self.window.index_copy_(1, self.pos, token)
        positions = self.local if shifted else self.pos
        hidden = decoder.drop(token + decoder.wpe(positions[None]))
        for block in decoder.h:
            hidden = block(
                hidden,
                past_key_values=None if shifted else self.cache,
                cache_position=positions,
                attention_mask=None if shifted else self.mask,
                encoder_hidden_states=encoder,
                use_cache=not shifted,
            )[0]
        return decoder.ln_f(hidden)[:, -1:]

    def _step(self, shifted):
        token = self.head.label_embedding(self.previous).to(self.encoder.dtype)
        if self.head.add_encoder_to_decoder_input:
            token = token + self.encoder.index_select(1, self.pos - 1)
        if not shifted:
            self.mask.index_fill_(-1, self.pos, 0)
        hidden = self._gpt2(token, shifted) if self.gpt2 else self._gemma(token, shifted)
        logits = self.head.classifier(hidden)
        self.output.index_copy_(1, self.pos, logits)
        self.previous.copy_(logits.argmax(-1))
        self.pos.add_(1)

    def predict(self, projected):
        self._reset(projected, *self._prefill(projected))
        for _ in range(1, min(self.length, self.context)):
            self.append.replay()
        for _ in range(self.context, self.length):
            self.shift.replay()
        return self.output.clone()


def _eligible(module, tensor):
    return (
        tensor.is_cuda
        and not torch.is_grad_enabled()
        and not module.training
        and not torch.cuda.is_current_stream_capturing()
    )


def _generate_single(self, projected_encoder):
    x = projected_encoder
    if (
        not _eligible(self, x)
        or x.ndim != 3
        or x.size(0) != 1
        or min(x.size(1), self.context_size) < 5
        or (self.context_size < x.size(1) < self.context_size + 4)
        or self.decoder.config._attn_implementation != "sdpa"
    ):
        return self._h100_native_generation(x)
    with torch.cuda.device(x.device), torch.inference_mode(False), torch.no_grad():
        signature = (
            _signature(self, x),
            self.context_size,
            self.cross_attention_span,
            self.add_encoder_to_decoder_input,
        )
        if self._h100_generation is None or self._h100_generation[0] != signature:
            generation = getattr(self, "_generation_class", _Generation)
            self._h100_generation = signature, generation(self, x)
        return self._h100_generation[1].predict(x)


class _Pointer:
    """Replay the native causal Gemma2 decoder on a right-padded input."""

    def __init__(self, pointer, keys, capacity):
        self.keys = keys.clone()
        self.inputs = keys.new_zeros((1, capacity, keys.size(1)))
        self.last = torch.zeros(1, device=keys.device, dtype=torch.long)
        self.allowed = torch.ones(keys.size(0), dtype=torch.bool, device=keys.device)
        self.scores = keys.new_empty(keys.size(0), dtype=torch.float32)
        # Both attention types see the full causal triangle within context.
        mask = keys.new_full((1, 1, capacity, capacity), torch.finfo(keys.dtype).min).triu_(1)
        # Keep a strong reference to graph inputs allocated before capture.
        self.masks = {"full_attention": mask, "sliding_attention": mask}

        def step():
            hidden = pointer.decoder(
                inputs_embeds=self.inputs,
                attention_mask=self.masks,
                use_cache=False,
                return_dict=True,
            ).last_hidden_state
            query = hidden.index_select(1, self.last)[0, 0]
            logits = (self.keys @ query).float().masked_fill(~self.allowed, -torch.inf)
            self.scores.copy_(logits.log_softmax(dim=-1))

        self.graph = _capture(step)

    def search(self, pointer, keys, candidates, terminals):
        from genatator_core.joint.structure import CandidateContextOverflow

        first, last = terminals
        bounds = torch.as_tensor(candidates, device=keys.device, dtype=torch.long)
        prefix = pointer.prefix(keys)
        self.keys.copy_(keys)
        self.inputs.zero_()
        self.inputs[0, : len(prefix)].copy_(prefix)
        score, path, complete = 0.0, (), None
        while True:
            end = candidates[path[-1]][1] if path else None
            eligible = [
                i
                for i, (a, b) in enumerate(candidates)
                if (a == first if end is None else a > end) and b <= last
            ]
            if not eligible:
                break
            length = len(prefix) + len(path)
            if length > pointer.context:
                raise CandidateContextOverflow(
                    f"Decoder needs {length} positions with context {pointer.context}"
                )
            if path:
                self.inputs[0, length - 1].copy_(keys[path[-1]])
            self.last.fill_(length - 1)
            self.allowed.copy_(pointer._valid(bounds, end, first) & (bounds[:, 1] <= last))
            self.graph.replay()
            # One host transfer replaces nonzero, sorting, and individual
            # scalar reads. Iterate in candidate order for stable score ties.
            scores = self.scores.tolist()
            following = None
            for index in eligible:
                proposal = (score + scores[index], path + (index,))
                if candidates[index][1] == last:
                    if (
                        complete is None
                        or proposal[0] > complete[0]
                        or (proposal[0] == complete[0] and proposal[1] < complete[1])
                    ):
                        complete = proposal
                elif following is None or proposal[0] > following[0]:
                    following = proposal
            if following is None or (complete is not None and following[0] < complete[0]):
                break
            score, path = following
        if complete is None:
            return []
        return [(complete[0], tuple(candidates[i] for i in complete[1]))]


def _beam_search(self, keys, candidates, terminals, k):
    prefix_length = len(candidates) + 2 if self.candidate_prefix else 1
    if (
        k != 1
        or not candidates
        or terminals is None
        or not _eligible(self, keys)
        or prefix_length > self.context
        or len(keys) != len(candidates)
        or self.decoder.config._attn_implementation != "eager"
    ):
        return self._h100_native_beam(keys, candidates, terminals, k)
    with torch.cuda.device(keys.device), torch.inference_mode(False), torch.no_grad():
        capacity = min(self.context, prefix_length + len(candidates) - 1)
        signature = (_signature(self, keys), capacity)
        if self._h100_pointer is None or self._h100_pointer[0] != signature:
            self._h100_pointer = signature, _Pointer(self, keys, capacity)
        return self._h100_pointer[1].search(self, keys, candidates, terminals)


def install_decoder(model):
    """Enable instance-local generation graphs. Labeled calls retain native autograd."""
    from genatator_core.gpt_head import GPT2SegmentationHead, T5GemmaSegmentationHead
    from genatator_core.joint.pointer import ExonPointer

    install_cache_compatibility(model)
    for head in model.modules():
        if type(head) in (T5GemmaSegmentationHead, GPT2SegmentationHead):
            if not hasattr(head, "_h100_native_generation"):
                if type(head) is GPT2SegmentationHead:
                    gpt2.install(head)
                head._h100_native_generation = head._generate_single
                head._h100_generation = None
                head._generate_single = MethodType(_generate_single, head)
        elif type(head) is ExonPointer and not hasattr(head, "_h100_native_beam"):
            head._h100_native_beam = head.beam_search
            head._h100_pointer = None
            head.beam_search = MethodType(_beam_search, head)
    return model
