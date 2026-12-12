# Segmentation on supplied transcripts

Use [these configs](configs/) when transcript spans are known. For a raw chromosome, start with [joint FASTA inference](../README.md#annotate-a-fasta-file). Single-task GPT decoders predict a class at each nucleotide. Joint pointer decoders select whole exon intervals.

| Head | Example | Predictions |
| --- | --- | --- |
| U-Net | [ModernGENA Base](configs/moderngena_base_unet.json) | 5′ UTR, exon, intron, 3′ UTR and CDS |
| Caduceus | [Caduceus PS](configs/caduceus_ps_middle_loss.json) | The same five tracks at nucleotide resolution |
| T5Gemma | [ModernGENA Base AMT](configs/moderngena_base_amt_gpt.json) | Exon or intron |
| GPT-2 | [ModernGENA Base AMT](configs/moderngena_base_amt_gpt2.json) | Exon or intron |

## Run an experiment

From the checkout root, choose the GPU count for training. After a checkpoint is saved, point inference at the generated evaluation config.

```bash
torchrun --standalone --nproc-per-node=4 --module segmentation.train \
  --config segmentation/configs/moderngena_base_amt_gpt.json
```

```bash
torchrun --standalone --nproc-per-node=gpu --module segmentation.infer \
  --config /path/to/run/evaluation_config.json
```

For GPT inference, launch one rank per visible GPU. Each transcript stays on one rank. Rank 0 restores the original order and writes the GFF. With a single visible GPU, or for a non-GPT head, use `python -m segmentation.infer --config /path/to/run/evaluation_config.json`.

Generated configs use `dataset.full_transcript_chunks: true` to reassemble long transcripts before GFF output. The default `inference.coordinate_mode` is `transcript`. Use a matching transcript-relative reference in `inference.true_gff` or set it to `null`. For GPT, `inference.num_transcripts` selects all rows (`-1`) or the first positive number of filtered rows. Scoring a subset against a chromosome-wide reference counts omitted transcripts as missing.

## How GPT uses the labels

A decoder initialized from scratch attends to DNA encoder states. BPE encoders expand each token state across the bases it covers and add nucleotide identity features. Caduceus already returns nucleotide states. The internal classes are intron (0) and exon (1). They occupy slots 2 and 1 of the public five-track output. The CDS heuristic runs on predicted mRNA exons at inference.

Training and training-time validation use teacher forcing. Every decoder chunk begins with a beginning-of-sequence vector (BOS). If `add_encoder_to_decoder_input` is enabled, the previous target embedding is combined with the previous DNA state. For a four-base chunk, the primary head sees this alignment.

| Position | Decoder input | Target |
| --- | --- | --- |
| 0 | BOS | y₀ |
| 1 | embedding(y₀) + E₀ | y₁ |
| 2 | embedding(y₁) + E₁ | y₂ |
| 3 | embedding(y₂) + E₂ | y₃ |

Here E is a DNA-derived state and y is a reference class. Cross-attention can read downstream DNA within its window. At inference each predicted class feeds the next step. This makes teacher-forced validation F1 and free-running inference F1 distinct measurements. GPT runs in the forward orientation only.

## Parameters under `model.gpt`

| Field | Meaning |
| --- | --- |
| `decoder_type` | `t5gemma` (default) or `gpt2` |
| `context_size`, `encoder_lookahead` | Positive decoder context and nonnegative extra DNA positions. Cross-attention sees up to their sum. |
| `num_decoder_layers` | 2–8 for T5Gemma, 2–4 for GPT-2 |
| `decoder_hidden_size`, `decoder_intermediate_size` | Decoder and feed-forward widths. Hidden size must divide evenly across attention heads. |
| `num_attention_heads`, `num_key_value_heads` | Query and key/value heads. Set them equal for GPT-2. |
| `max_position_embeddings` | For GPT-2, match `context_size`. Positions restart within the sliding window. |
| `dropout_rate`, `attention_dropout` | Residual and attention dropout probabilities |
| `multi_token_prediction` | Positive number of offset classifiers. Head 1 predicts the current class and head 2 the next. Loss averages valid position–offset pairs. Metrics and generation use head 1. |

See the [decoder implementation](../genatator_core/gpt_head.py) and the [multi-token prediction experiments](../experiments/first_gpt_model_experiments/).
