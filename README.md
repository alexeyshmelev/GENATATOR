# GENATATOR

GENATATOR trains models to find genes, classify transcripts and predict exon structure from DNA. A **joint model** can annotate a FASTA file with one checkpoint. **Single-task models** let you train and evaluate individual stages independently.

| Goal | Start here | Result |
| --- | --- | --- |
| Annotate an assembly or chromosome | [FASTA to GFF3](#annotate-a-fasta-file) | Stranded transcripts, exons and inferred mRNA coding sequences |
| Train one model for multiple tasks | [Finding and exon assembly](experiments/joint_models/README.md) or [direct segmentation](#joint-models-with-direct-segmentation) | Shared ModernGENA encoder with task-specific heads |
| Locate transcript boundaries | [Finding configs](finding/configs/) | Four start/end tracks and two intragenic tracks from separate models |
| Segment known transcripts | [Segmentation configs](segmentation/configs/) | Nucleotide predictions and transcript-relative GFF3 |
| Distinguish mRNA from lncRNA | [Transcript type configs](transcript_type/configs/) | Transcript probabilities, classes and accuracy |

## Installation

Run the examples from the checkout root on Linux. Use a CUDA-capable GPU for the supplied training configs. The [eight Large AMT finding and assembly configs](experiments/joint_models/large_amt_multispecies_200k/) enable the [H100 kernels](kernels/h100/README.md) by default. They require an SM90 GPU, the CUDA 12 toolkit and `nvcc`. The two [direct segmentation configs](experiments/joint_segmentation/) use A100s. Remove `model.speed_decorator` to use native PyTorch on other GPUs.

```bash
git clone https://github.com/alexeyshmelev/GENATATOR.git
cd GENATATOR
conda create -n genatator python=3.11 pip -y
conda activate genatator
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt transformers==4.57.6 datasets==5.0.0 numpy==1.26.4
python -m pip install setuptools wheel packaging ninja einops
python -m pip install flash-attn==2.6.3 --no-build-isolation
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.device_count())"
python -m genatator_core.joint.train --help
```

- PyTorch is installed separately. If a CUDA extension builds from source, provide a compatible CUDA toolkit with `nvcc` and a C++ compiler. For Caduceus, also install compatible `causal-conv1d` and `mamba-ssm` builds.
- The checkout contains code and configs. Model weights, tokenizers, datasets and reference GFFs are external. Only use trusted model sources and checkpoints. Some configs allow Hugging Face model code and legacy PyTorch checkpoint loading.
- For gated Hub resources, authenticate with `hf auth login`. For offline use, stage the model, tokenizer, AMT files, dataset revisions and any required evaluation modules first. Point model paths at local snapshots or use a populated Hugging Face cache.

### Data and caches

The configs select the [finding dataset](https://huggingface.co/datasets/AIRI-Institute/genatator-gene-finding-dataset) and [transcript dataset](https://huggingface.co/datasets/AIRI-Institute/genatator-gene-segmentation-dataset). The first launch builds the relevant Parquet indexes and transcript caches before training. Use a writable directory with space for the selected splits. A shared path lets ranks reuse the same files.

```bash
export HF_HOME="$HOME/.cache/huggingface"
export GENATATOR_CACHE_DIR="$HOME/.cache/genatator"
```

## Train a model

Choose **one** command. The first trains the human ModernGENA Base junction model on one GPU. The second runs the multispecies Large AMT version with Nash-MTL on two H100 GPUs on one host. Set the process count to the number of GPUs allocated to the job.

```bash
python -m genatator_core.joint.train --config experiments/joint_models/junction_train.json
```

```bash
torchrun --standalone --nproc-per-node=2 --module genatator_core.joint.train \
  --config experiments/joint_models/large_amt_multispecies_200k/junction-nash.json
```

These are full training runs. For a short trial, copy the JSON, choose a fresh `training.output_dir` and lower `max_steps`, `eval_steps`, `save_steps` and `warmup_steps` together. A shorter schedule still prepares the datasets and runs validation.

### Joint models with direct segmentation

Use the [U-Net](experiments/joint_segmentation/unet.json) or [T5Gemma](experiments/joint_segmentation/gemma.json) config. Both start from pretrained ModernGENA Large. Each rank processes one example per update. The global sampler alternates finding windows (edge and region losses) with status-1 transcripts (segmentation and known transcript type). Each task contributes its global mean loss. These variants use ordinary backpropagation and omit `nash_mtl`.

```bash
torchrun --standalone --nproc-per-node=3 --module genatator_core.joint.train \
  --config experiments/joint_segmentation/unet.json
torchrun --standalone --nproc-per-node=4 --module genatator_core.joint.train \
  --config experiments/joint_segmentation/gemma.json
```

Both configs use 22,222 encoder positions, AMT segments of 8,172 BPE tokens plus 20 memory tokens and 8,192-base segmentation chunks. Training is multispecies. Validation uses human chr20 and selects checkpoints by exact exon interval F1 per transcript, pooled over the split.

- U-Net predicts 5′ UTR, exon, intron, 3′ UTR and CDS. Validation compares exon with intron and CDS with intron and both UTR tracks.
- T5Gemma predicts exon or intron at 100 offsets. Labeled validation uses teacher forcing and scores the first offset. Free generation feeds back its own first-offset prediction. The GFF path infers mRNA CDS with the existing heuristic. The standalone validation CDS field is not a measure of that heuristic.

The `a100` decorator uses BF16, SM80, CUDA 12 and `nvcc`. For the optimized T5Gemma generation path, use PyTorch 2.5.1, Triton 3.1.0 and **Transformers 4.55.4** in the installation command above. Dense global attention during training uses FlashAttention with the original 10% dropout. Its random masks can differ at the same seed. Evaluation disables dropout.

### Standalone DNA decoder

The [24 decoder configs](experiments/decoder_only) train T5Gemma from scratch on all multispecies isoforms. Each config selects 8,192 or 32,768 bases, 2/4/6/8 layers, and width 256/512/768. Run from the repository root with the dataset available locally or through Hugging Face.

```bash
torchrun --standalone --nproc-per-node=2 --module segmentation.train \
  --config experiments/decoder_only/gemma_8192_d256_l2.json
```

With `backbone_kind=decoder_only`, the built-in `dna5` tokenizer maps A/C/G/T/N to 0–4. The causal decoder adds the previous label embedding (BOS at the crop start) to the current base embedding. Each layer cross-attends to the same nucleotide embeddings with aligned rotary positions. A crop of C labels sees up to C + `encoder_lookahead` bases from its start (2C in the grid). Only the first C positions provide labels. At transcript ends, the memory stops at the last real base. Offset 1 predicts the current label and the other 99 predict successive labels. Loss averages valid predictions within each transcript, then across the batch. Right padding never contributes.

Set `model.speed_decorator` to `decoder_cuda` for the fused multi-offset Triton loss, or omit it for standard PyTorch. The configs use four transcripts per GPU at 8,192 bases and two at 32,768. CUDA batches shorter than 4,096 positions are padded internally to stabilize BF16 logits. Padding is removed before scoring. Validation uses one transcript per GPU.

Runs use `runs/decoder_dna/`, up to 10,000,000 updates and patience of 1,000 validations. Training crops long transcripts at random with a 500-base end margin. Teacher-forced validation uses the first context of each status-1 human chr20 transcript and scores first-offset exon interval F1. Separate GFF inference feeds back predicted labels.

### Single-task commands

Each line launches a separate experiment. The JSON field `task` selects the objective. For distributed training, replace `python -m` with `torchrun --standalone --nproc-per-node=4 --module` and adjust the process count.

```bash
python -m finding.train --config finding/configs/long_human_mrna_lncrna/edge_moderngena_base_plain.json
python -m finding.train --config finding/configs/long_human_mrna_lncrna/region_moderngena_base_plain.json
python -m segmentation.train --config segmentation/configs/moderngena_base_unet.json
python -m transcript_type.train --config transcript_type/configs/short_human/moderngena_base_plain.json
```

### Outputs and restart

Each launch creates a timestamped directory under `training.output_dir`. Keep the saved `training_config.json` with the run. Use the run-level `evaluation_config.json` for the selected model or a checkpoint's own config for that step. Joint training writes these at checkpoint time, along with `validation/step-N.json` at each evaluation and TensorBoard events under `tensorboard/`.

With `automatic_restart: true`, the launcher checks the immediately preceding run under the same output directory. If the effective config matches apart from `training.patience`, it resumes from the newest complete checkpoint there. The current config sets the patience limit. The checkpoint retains the number of consecutive validations without improvement. To start fresh, set `automatic_restart` to `false` and `resume_from_checkpoint` to `null`. An explicit checkpoint takes precedence. Joint resume also requires the same data, GPU count and accumulation.

```bash
python -m genatator_core.joint.train --config experiments/joint_models/junction_train.json \
  --resume-from-checkpoint /path/to/run/checkpoint-5000
```

## Annotate a FASTA file

Use a trained **joint** checkpoint. Replace the three paths below. The evaluation config supplies the model, weights and window settings. The command supplies the FASTA and destination. This workflow reads sequence directly and needs no labeled dataset.

```bash
python -m genatator_core.joint.genome \
  --config /path/to/run/evaluation_config.json \
  --fasta /path/to/assembly.fa \
  --output-dir /path/to/annotation
```

For parallel inference, use `torchrun --standalone --nproc-per-node=4 --module genatator_core.joint.genome` with the same arguments. To override the saved weights, add `--checkpoint /path/to/checkpoint-N`. When moving a run to another machine, also check the model and tokenizer paths in the JSON.

Read `predictions.gff` and `summary.json` first. The destination also contains `inputs.json`, chromosome probability arrays and intermediate results. Rerun the same command to reuse completed work. Choose a new directory when inputs or settings change. A finding-only checkpoint produces candidate spans. Full models also predict transcript type and exon chains, then infer CDS with the [repository heuristic](genatator_core/cds_heuristic.py).

## Evaluate on a dataset

Training validation, inference on supplied transcript spans and whole-genome annotation answer different questions. In particular, decoder validation uses reference history. See [joint evaluation modes](experiments/joint_models/README.md#evaluation-and-inference) before comparing scores.

| Command with the matching evaluation config | What to check first |
| --- | --- |
| `python -m genatator_core.joint.infer --config /path/to/evaluation_config.json` | Select `--mode` for full annotation, finding, typing or exon assembly. |
| `python -m finding.infer --config /path/to/evaluation_config.json` | Complete both stages as described below. The paired run writes a GFF, metrics JSON and per-channel AUC CSV. |
| `python -m segmentation.infer --config /path/to/evaluation_config.json` | Check transcript coordinates and reference. For GPT with multiple visible GPUs, use `torchrun --standalone --nproc-per-node=gpu --module segmentation.infer`. |
| `python -m transcript_type.infer --config /path/to/evaluation_config.json` | Check the split and classification threshold. This writes a TSV and accuracy JSON. |

**Pairing separate finding models.** Copy the generated config. The trained stage is filled in. Replace the other stage's `model` with its complete model block, replace the length placeholder key and value with the matching dataset length fields, and set its `inference.checkpoint_path`. Keep both `model.checkpoint_path` fields null. Alternatively, start from a [complete pair template](experiments/small_finding_evaluation_v1/evaluation_config.json) and supply both checkpoints. Both stages must use the same assembly and chromosomes.

**References.** Set `inference.true_gff` to a matching reference for GFF scoring, or `null` to skip it. The example `datasets/chr20.gff` is a local path you must supply. Generated single-task finding configs use the T2T chr20 test split. Generated segmentation and transcript-type configs use all selected human chr20 validation isoforms. Check assembly IDs, coordinate conventions and filters before comparing results. [GFF metrics](genatator_core/evaluate_gff.py) and standalone transcript accuracy use Hugging Face Evaluate.

## Configuration reference

Use a checked-in JSON close to the desired architecture. Single-task training uses `train_dataset` and `eval_dataset`. Joint training uses `train` and `validation`, each with `finding` and, for full models, `segmentation`. Generated evaluation configs use their own schema.

| Field | Meaning and choices |
| --- | --- |
| `seed`, `training.output_dir`, `training.custom_prefix` | Random seed, parent directory and optional run name prefix. Use separate directories for independent experiments. |
| `model.backbone_kind`, `backbone_path`, `tokenizer_path` | Single-task backbones are `gena`, `moderngena` or `caduceus`. Match the checkpoint and tokenizer. Joint models use ModernGENA. |
| `model.family` | Single-task choices are `plain`, `caduceus`, `unet`, `rmt`, `amt` and segmentation-only `gpt`. Use a matching template for the task. |
| Dataset `path`, `revision`, `config_name`, `split` | Dataset location, pinned snapshot, named subset and split. Preserve the exact dataset spelling, including `train-multi-specie`. |
| `genomes`, `chromosomes`, `statuses` | Filter by assembly, sequence ID and transcript status. Empty genome or chromosome lists normally mean all. Joint validation requires explicit human assemblies. Omit `statuses` for all isoforms, use `[1]` for representative transcripts. |
| `max_bpe_tokens`, `average_bpe_token_length`, `max_nucleotides` | For byte-pair encoding (BPE), token count × mean bases per token estimates the DNA window. For nucleotide models, set the length directly in bases. |
| `overlap`, `target_group` | Overlap is a fraction from 0 inclusive to 1 exclusive. `primary` includes mRNA and lncRNA, `mrna` selects mRNA alone. |
| `loader`, `parquet_batch_size`, `crop_margin`, `random_crop` | `direct_parquet` indexes transcript rows in read batches. For random crops, the margin limits how close to the end a crop may start. Joint crops must be deterministic. |

### Training controls

All fields in this table belong to `training`. The [single-task validator](genatator_core/train_common.py) checks model and dataset combinations.

| Fields | Effect |
| --- | --- |
| `per_device_train_batch_size`, `per_device_eval_batch_size`, `gradient_accumulation_steps` | Only the standalone DNA decoder supports training batches above one. Validation uses one sample per rank. Samples per step = ranks × training batch size × accumulation steps. |
| `max_steps`, `learning_rate`, `lr_scheduler_type`, `warmup_steps` | Optimizer update limit, learning rate, scheduler and warmup duration. The templates use `constant_with_warmup`. |
| `weight_decay`, `max_grad_norm`, `bf16`, `fp16` | Weight decay, gradient clipping and precision. Joint training accepts BF16 or FP32. Keep `fp16` off for joint runs. |
| `logging_steps`, `eval_steps`, `save_steps` | Intervals measured in optimizer steps. Joint runs also save at validation. For single-task logging, check `logging_interval` if present. |
| `metric_for_best_model`, `patience` | Selection metric and allowed consecutive validations without improvement. Single-task templates use `mean_roc_auc`, `interval_f1_exon` or `accuracy`. |
| `dataloader_num_workers` | CPU workers per rank. Single-task finding uses zero. Large AMT joint configs use three per rank and read indexed training windows. |
| `save_total_limit`, `save_safetensors`, `load_best_model_at_end`, `greater_is_better` | Single-task Trainer options for retention, serialization, restoring the best model and comparison direction. |

### Model and inference options

- **Finding** supports Caduceus, plain BPE, U-Net, RMT with U-Net and AMT with or without U-Net. It uses edge channels `TSS+`, `TSS-`, `PolyA+`, `PolyA-` and region channels `intragenic+`, `intragenic-`. See [peak and region filters](experiments/joint_models/README.md#finding-parameters).
- **Segmentation** uses Caduceus or a nucleotide head over GENA or ModernGENA. U-Net processes `unet_chunk_size` bases per chunk. For AMT with U-Net set `use_unet` to `true`. Direct heads expose 5′ UTR, exon, intron, 3′ UTR and CDS tracks. [GPT heads](segmentation/README.md) predict exon versus intron. They always run forward and call the CDS heuristic. For other heads, `inference.use_reverse_complement` and `inference.use_cds_heuristic` default to `true`.
- **Transcript type** supports plain, Caduceus, RMT and AMT classifiers. `inference.threshold` defaults to 0.5. Probabilities at or above the threshold predict lncRNA.
- **Memory** uses `model.rmt` or `model.amt`. RMT's `segment_size` includes memory. AMT's excludes `num_mem_tokens`. Standard GENA AMT uses 502 + 10 positions and standard ModernGENA AMT uses 1,004 + 20. The [long joint configs](experiments/joint_models/large_amt_multispecies_200k/) use 8,172 + 20. Plain GENA has a 512-position limit per backbone call. Segmentation adapters can encode successive chunks.

## Repository map

| Path | Contents |
| --- | --- |
| [genatator_core/](genatator_core/) | Model builders, data loaders, samplers, training, metrics, postprocessing, GFF writers and run management |
| [genatator_core/joint/](genatator_core/joint/) | Joint encoder, heads, losses, sampling, validation and FASTA inference |
| [finding/](finding/), [segmentation/](segmentation/), [transcript_type/](transcript_type/) | Single-task entry points and training configs |
| [experiments/](experiments/) | [Joint models](experiments/joint_models/), [edge × region comparisons](experiments/massive_gene_finding_evaluation/), GPT sweeps and other experiment configs |
| [kernels/](kernels/README.md) | [H100 acceleration](kernels/h100/README.md) and separate A100 profiles |
| [tests/](tests/), [smoke_tests/](smoke_tests/) | Regression tests and smoke checks |
