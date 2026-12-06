# Opt-in A100 kernels

Use the repository's normal GPT segmentation evaluation configuration.
Set `dataset.full_transcript_chunks` to `true` and provide your dataset and
checkpoint paths. Run from the repository root with PyTorch 2.5.1 for CUDA 12.1
and Transformers 4.55.4. For example, to enable the Base ModernGENA T5Gemma
decoder on the first visible NVIDIA A100:

```bash
CUDA_VISIBLE_DEVICES=0 python -m kernels.infer_decoder \
  --profile moderngena_base_gpt --config path/to/evaluation_config.json
```

Choose the profile that matches the config. The launcher uses the native encoder,
dataset reader, output decoder, GFF writer and evaluator. It prepares the
optimized autoregressive decoder as inputs arrive and reuses graphs for matching
lengths. The log reports how many rows used the optimized and native routes.

Decoder bindings cover Base and Large ModernGENA Plain, RMT and AMT with
T5Gemma. Base Plain GPT-2 supports both short and shifted generation. Base AMT
GPT-2 uses the optimized decoder within its context window. Admission also checks
the installed software, precision and model settings.

The Python bindings support prepared classifier and U-Net inference and the
qualified full encoder and decoder plans. Use `kernels.decorators` for the
fourteen transcript classifiers, `kernels.decorators.unet` for U-Net, and
`kernels.decorators.decoders` for autoregressive segmentation. Use
`binding.prepare(model, rows)` while the model is in evaluation mode and keep
the weights, device, stream and configuration fixed until the plan closes.
Each prediction from a prepared plan owns its CPU output. The original serial
batch-size-one U-Net loop handles nucleotide segmentation.

CUDA leaves compile on first use with CUDA 12.1 `nvcc`. Set `CUDA_HOME` if
the toolkit is outside `PATH` and `/usr/local/cuda`. The loader finds
CUDA libraries in the PyTorch environment or toolkit. It caches builds below
`${XDG_CACHE_HOME:-~/.cache}/genatator/a100/`. The decoder's Triton kernels
compile through the installed PyTorch and Triton runtime.

Qualified Large Plain and Large RMT classifier training can opt into AdamW
through `binding.trainer_options(model, args)` when constructing its Trainer.
Regular inference and training commands use the native path. The optimized
paths target A100 (SM80).
