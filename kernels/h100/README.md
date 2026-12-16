# H100 model decorators

These opt-in bindings target the GENATATOR ModernGENA Base and Large models on NVIDIA H100 (SM90). Leave the flag out for normal execution. The original [A100 bindings](../README.md) remain available separately.

## Select the binding

Add `"speed_decorator": "h100"` inside the existing `model` object of a training or evaluation JSON. Keep the existing backbone, encoder, task and decoder parameters. In a paired finding evaluation, put the flag inside each selected stage's `model` object. Generated evaluation configs inherit this field. Use a fresh output directory for a new experiment.

Run the existing entry point from the checkout root. For example, after saving a copy of the Large AMT junction config with the flag enabled, run

```bash
python -m genatator_core.joint.train --config /path/to/junction-h100.json
```

For direct Python use, `kernels.h100.h100(config=model_config, task=task)` decorates a factory that returns the original model. The JSON route applies it once in the model builder. The returned object retains its original model class, trainable parameters and checkpoint keys. The decorator leaves optimizer choice and arithmetic to the original trainer or custom training loop.

## Environment

The tested Linux environment uses Python 3.11, PyTorch 2.5.1+cu121, Transformers 4.57.6, flash-attn 2.6.3 and CUDA 12.1. Use a compatible host compiler, CUDA headers and `nvcc`. Set `CUDA_HOME` to the toolkit directory if necessary. The first call compiles the bundled CUDA sources for SM90 under `${XDG_CACHE_HOME:-~/.cache}/genatator/h100`. A lock prevents multiple ranks building the same library simultaneously. No binary or cache is required from the original host.

For the synthetic timing runs we set `TORCHDYNAMO_DISABLE=1` for both paths and `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`. The binding disables ModernBERT's nested dynamic MLP compiler on the decorated model. Timings cover warmed calls, including the requested heads, loss, backward, clipping and AdamW for training. They exclude installation, model loading, capture and compilation.

## Execution and limits

- The BF16 and FP32 GELU gate rounds the activation before multiplying by its gate. The SDPA path combines query and key rotation and returns interleaved projection gradients. The native rotary tables and position offsets are unchanged. AMT differentiates its signed feature map in the original concatenation and roll order.
- Inference tiles read overlapping portions of the original key and value arrays. Each query retains its complete local neighborhood. Global layers remain dense. For BF16 this path requires an unpadded input with at least 2,048 positions and a configured local window of 128.
- Local attention training retains the native efficient forward, attention dropout and CUDA generator advancement. An SM90 tensor-core backward evaluates the three potentially nonzero 64-column tiles per 64-query block. It uses the original normalization, key mask and Philox counters, with FP32 partial sums and BF16 gradients. Floating-point reduction order can differ from a repeated native backward. This path targets PyTorch 2.5.1 efficient SDPA with 12 or 16 heads of width 64, radius 64, 0.1 dropout and 2,048 through 8,192 positions including memory tokens. Captured training reads the seed and offset generated on the device on each replay. Other cases retain the PyTorch backward. PyTorch's efficient attention ABI and Philox indexing are version-specific.
- Inference graphs capture repeated shapes for the encoder and full-size U-Net chunks. The U-Net still runs one sample and one chunk at a time. GPT-2 and T5Gemma use dedicated generation graphs. In Transformers 4.57.6, the T5Gemma cache constructors use positional arguments. Joint BOS and AMT prefix pointers support top-1 search. Plain prefix models keep native variable-length beam search after a score difference on a long synthetic input. All larger beams use native code.
- Training uses a forward graph and a separate backward graph for eligible repeated shapes. Each gradient replay receives fresh upstream derivatives and returns independent storage. The existing per-task normalization, Nash-MTL solver and clipping remain in the original trainer. The previous forced fused AdamW override was removed after it changed validation outputs across repeated updates. Resuming a checkpoint can still restore the optimizer options saved by that experiment.
- GPT-2 generation fuses FP32 input assembly and recording of each two-class prediction on the 256-wide unshifted append path. The FP32 NewGELU kernel handles single-token width 1,024 during evaluation. Other layouts keep the previous operations.
- At 8,192 or 5,898 positions, the local training path can capture the native efficient forward on parallel CUDA streams. Each head computes a 129-key band anchored to the last key for its prefix, then uses the original explicit mask for the last 64 queries. The sequence lengths preserve the original Philox groups. Global attention stays dense. Other sizes keep the single dense forward. This specialization uses the same PyTorch 2.5.1 dispatch checks as the local backward.
- Encoder training replay supports up to 8,192 plain positions with Flash Attention 2 and 4,096 otherwise. AMT replay is limited to 2,048 data positions and two segments. Repeated segments share BF16 casts through temporary references to the original FP32 weight storage. Independent gradient buffers preserve the alignment used in native clipping. A prior packed-gradient experiment changed deterministic held-out predictions after repeated updates. Distributed single-task training bypasses encoder training replay. Joint training retains its ordinary rank reductions.
- Use one serial caller per model instance, batch size one, FP32 parameters and the original config's autocast setting. Graph replay supports first-order training. Keep parameter storage and model structure fixed. Load new values with the ordinary state-dict API. For higher-order derivatives, parameter replacement or unsupported hardware, omit the flag.
- New shapes can require preparation and the first call can be slower. Use production-length measurements when estimating throughput. A short synthetic test does not predict full-chromosome performance.


## Numerical scope

Synthetic output and gradient checks establish local behavior. They do not establish validation quality after a full training run. Keep native controls and validate a new run before considering a production change. The optimized gradients, optimizer updates and longer trajectories are not guaranteed bitwise identical.

For the indexing and reduction conventions in the supported build, see the PyTorch 2.5.1 [efficient attention forward](https://github.com/pytorch/pytorch/blob/v2.5.1/aten/src/ATen/native/transformers/cuda/mem_eff_attention/kernel_forward.h) and [backward](https://github.com/pytorch/pytorch/blob/v2.5.1/aten/src/ATen/native/transformers/cuda/mem_eff_attention/kernel_backward.h).
