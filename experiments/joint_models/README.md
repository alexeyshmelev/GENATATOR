# Joint ModernGENA experiments

One encoder predicts transcript boundaries and intragenic coverage. A full model reuses that encoder on each candidate span to classify the transcript and assemble exon chains. All commands below run from the [repository root](../../README.md#installation).

## Choose a configuration

| `model.variant` | Output | Human Base | Multispecies Large AMT |
| --- | --- | --- | --- |
| `finding` | Two finding heads only | [Train](finding_train.json) | [Baseline](large_amt_multispecies_200k/finding-baseline.json) · [Nash](large_amt_multispecies_200k/finding-nash.json) |
| `junction` | Full annotation with donor–acceptor scoring | [Train](junction_train.json) | [Baseline](large_amt_multispecies_200k/junction-baseline.json) · [Nash](large_amt_multispecies_200k/junction-nash.json) |
| `bos_decoder` | Full annotation with a next-exon pointer starting from BOS | [Train](bos_decoder_train.json) | [Baseline](large_amt_multispecies_200k/bos_decoder-baseline.json) · [Nash](large_amt_multispecies_200k/bos_decoder-nash.json) |
| `prefix_decoder` | Full annotation with a candidate prefix before generation | [Train](prefix_decoder_train.json) | [Baseline](large_amt_multispecies_200k/prefix_decoder-baseline.json) · [Nash](large_amt_multispecies_200k/prefix_decoder-nash.json) |

The human configs use a plain encoder and Nash-MTL. Each Large pair changes only `nash_mtl.enabled` and output paths. The encoder, data and training schedule match within a pair.

```bash
torchrun --standalone --nproc-per-node=2 --module genatator_core.joint.train \
  --config experiments/joint_models/large_amt_multispecies_200k/prefix_decoder-nash.json
```

The current Large AMT runs request two H100 GPUs, 40 CPUs and 450 GiB of RAM per job. All eight configs set `model.speed_decorator` to `"h100"`. See the [H100 requirements](../../kernels/h100/README.md). Omit this field for native execution. For a single GPU use `python -m genatator_core.joint.train --config ...`. Changing the rank count changes the global batch.

### Encoder and data

| Setting | Human Base | Multispecies Large AMT |
| --- | --- | --- |
| `model.encoder` | `plain` | `amt` |
| `model.encoder_context` and all train/validation `max_bpe_tokens` | 8,192 BPE positions | 22,222 BPE positions |
| `model.amt.segment_size` + `num_mem_tokens` | Inactive | 8,172 data + 20 memory = 8,192 positions |
| `model.unet_chunk_size` | 8,192 nucleotides | 8,192 nucleotides |
| Training filters | Human finding and `train-human` transcripts | All training assemblies and `train-multi-specie` transcripts |
| Validation filters | Human chr20 | Same human chr20 splits |

**Window length.** Set every training and validation token limit to the same value as `model.encoder_context`. With `average_bpe_token_length: 9.0`, 22,222 × 9 gives a nominal 199,998 bases. Actual coverage depends on tokenization. AMT carries memory across segments. The per-segment sum cannot exceed 8,192. `d_mem` sets the memory projection size and `use_denom` controls normalization.

**Assemblies.** Finding validation uses `hg38` / `chr20`. Transcript validation uses `val-human` on `GCF_009914755.1` / `NC_060944.1`. The two assemblies have different coordinates. Joint multispecies training requires an explicit `genomes: []` on the training split. Keep the validation filters explicit. The transcript loader groups isoforms by locus and retains all statuses.

**Offline replication.** Dataset revisions are in the JSON. For the original Large AMT model snapshots, use [ModernGENA Large](https://huggingface.co/AIRI-Institute/moderngena-large/tree/01de8202d4cf5e79d87d3e4f71f3e51ae923392b) for both `model.backbone_path` and `model.tokenizer_path`, and [ARMT](https://huggingface.co/irodkin/armt-neox-tiny/tree/17666956c85daed01ab450022298788b05e97223) for `model.amt.amt_repo_id`. The checked-in configs use Hub IDs. To pin those exact model revisions, supply local snapshot directories.

### Training and validation

- **Sampling.** The finding model sees only finding windows. Full models alternate shuffled finding windows and transcript groups across the global update. With two ranks and two accumulation steps there are two examples of each kind per update. Each example contributes losses only for its own tasks. The sampler avoids duplicate indices within an update.
- **Loading.** The Large configs enable `train.finding.finding_window_reads` to read only intersecting Parquet blocks. `training.dataloader_num_workers` sets CPU workers per rank (zero for synchronous loading). `dataloader_prefetch_factor` defaults to one batch per worker. Checkpoints track consumed assignments.
- **Task means.** Each task divides by its own number of supervised examples across all ranks and accumulation steps. The trainer checks the expected tasks against the actual losses on each sample. The baseline sums the normalized losses and calls backward once per supervised microbatch. This preserves task weighting. BF16 rounding can differ from differentiating each loss separately. Nash-MTL still differentiates each task independently.
- **Nash-MTL.** With `nash_mtl.enabled: true`, the trainer keeps a separate FP32 gradient sum per task for the encoder only. It averages each globally before computing pairwise dot products. The existing Newton solver finds positive weights satisfying `(GᵀG)α = 1/α`, where columns of G are task gradients with respect to encoder parameters. Each update uses fresh weights. A failed solve logs `nash/fallback` and uses an unweighted sum. See [Navon et al., §3.3 and Appendix C](https://proceedings.mlr.press/v162/navon22a.html).
- **Other gradients.** The baseline accumulates all tasks directly into one FP32 gradient per parameter. Both modes use this ordinary sum of task means for everything outside the encoder, including the U-Net. The trainer clips the final combined gradients before AdamW.
- **Memory.** `training.checkpoint_unet_chunks` defaults to `false`. The six full Large configs enable it to recompute each U-Net chunk during backward. This leaves recurrent AMT state, batch size, sampling and validation unchanged. For variable lengths the GIGA launcher also sets `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` before starting PyTorch.
- **Distributed validation.** Each GPU evaluates a disjoint slice of each validation dataset. Rank zero pools predictions and labels on the CPU before computing AUCs and combines interval counts before computing F1. Multi-GPU training requires Gloo for CPU communication. Both process groups use PyTorch’s default timeouts.
- **Selection.** Finding uses a learning rate of 1e-5 and `finding/mean_roc_auc` across six channels. Full models use 5e-5 and `segmentation/interval_f1_exon`. The latter compares exact exon intervals inside supplied spans. Filling F1 instead compares contiguous runs of predicted exonic bases.
- **Restart.** Use the [run and checkpoint rules](../../README.md#outputs-and-restart). Resume with the same rank count, accumulation and dataset fingerprints. Each checkpoint stores the model, optimizer, scheduler, sampler and per-rank random states. Large AMT runs save every 1,250 updates, including between validations. Only validation can select a new best model.

### Exon and intron filling

The six full Large AMT configs set `model.exon_intron_filling` to `true`. The splice-site and filling heads classify the activated U-Net output directly. The two filling channels predict exon and intron. The exon target is the union of exonic bases across isoforms sharing a span. The intron target is its complement. Both channels contribute to one mean binary cross-entropy loss.

The filling interval metric counts a base as exonic when the exon score strictly exceeds the intron score. Ties count as intron. Candidate generation keeps the existing 0.5 exon probability cutoff. For a previous single-channel checkpoint, use its original config without `exon_intron_filling` to retain the residual path and one-channel classifier.

### What the decoder sees

Training and validation crop each transcript group to the first encoder window. The pointer loss uses complete reference exons in that window. Splice-site and exon-filling supervision use the visible annotation.

Both pointer decoders use four Gemma 2 layers of width 768. `model.decoder.context` budgets 512 positions for BOS or 1,024 for the prefix model. The latter must fit the candidate list, framing and exon history. `num_attention_heads` and `intermediate_size` set attention heads and feed-forward width.

With `model.decoder.reference_only_supervision: true` (Large AMT), the training and validation pointer table contains reference exons only. When false or omitted (human Base), the table combines predicted candidates with any missing reference exons. Both use teacher forcing. **Decoder validation F1 is conditional on reference history and candidates.** Junction validation uses the highest-ranked chain from predicted sites inside the supplied span.

## Evaluation and inference

For a new assembly, use [FASTA to GFF3](../../README.md#annotate-a-fasta-file). For a configured dataset, use the generated evaluation JSON. The checked-in `*_infer.json` templates match the Base models and need `--checkpoint`. Keep separate output paths when comparing modes.

```bash
python -m genatator_core.joint.infer --config /path/to/run/evaluation_config.json --mode 2
```

| `inference.mode` or `--mode` | Input | Result |
| --- | --- | --- |
| `-1` | Labeled chromosome windows | Finding, then full annotation on predicted spans |
| `0` | Labeled chromosome windows | Candidate intervals and finding metrics. The only supported mode for `finding` |
| `1` | Supplied transcript groups | Type predictions in `output_types` and accuracy |
| `2` | Supplied transcript groups | Generated exon chains and heuristic CDS in `output_gff` |

Both inference entry points accept `--checkpoint` to override `inference.checkpoint_path`. Keep `inference.batch_size` at 1. `inference.device` and `bf16` control inference execution. Dataset inference writes `metrics_json` and can score a GFF against `true_gff`. FASTA inference takes `--output-dir` and writes its own files. With a finding-only checkpoint, `--reference` adds per-channel ROC-AUC and average precision against a same-assembly GFF.

**Free-running assembly.** Both paths use the model's own exon candidates. Plain long-span inference offsets rotary positions across successive windows. AMT uses its recurrent encoder. The model collects candidates across the span before assembly, predicts one type per span and calls the CDS heuristic for each mRNA chain.

- `inference.splice_site_threshold` defaults to 0.5 and must be strictly between 0 and 1. All bases in a candidate exon must meet the fixed 0.5 filling cutoff.
- `inference.top_k` is a positive integer, default **1**. It limits ranked chains per span. Junction search ranks sums of log junction probabilities, so a single-exon chain has score zero. Pointer models use beam search. A span may yield fewer chains, including none.
- FASTA inference records spans without complete chains and decoder context overflows in the run summary. Check these counts when interpreting the GFF.

## Finding parameters

Set overrides in the top-level `postprocess` object. FASTA inference combines overlapping windows on both strands, swaps strand channels for the reverse complement, smooths boundary tracks with an FFT, pairs peaks and filters intervals by intragenic support. Dataset inference uses forward windows. The defaults differ by entry point.

| Key | Default | Meaning |
| --- | --- | --- |
| `low_pass_fraction` | 0.05 | Frequency cutoff for smoothing |
| `peak_prominence` | 0.10 for full FASTA annotation, 0.15 for finding-only FASTA and dataset evaluation | Minimum prominence of a start or end peak |
| `peak_distance`, `peak_height` | 50 bases, `null` | Minimum separation and optional minimum height |
| `interval_window_size`, `max_pairs_per_seed` | 2,000,000 bases, 10 | Search range and pairing limit per seed |
| `prob_threshold` | 0.5 | Intragenic probability must exceed this value for a base to count |
| `zero_fraction_drop_threshold` | 0.01 | Maximum fraction without support. The default requires at least 99% supported bases. |

Full FASTA annotation excludes the right peak from the span. Finding-only FASTA includes it. The [implementation](../../genatator_core/joint/genome_tracks.py) records the effective settings alongside the retained intervals.
