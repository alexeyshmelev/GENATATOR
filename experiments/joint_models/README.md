# Joint ModernGENA models

Train one configuration from the repository root:

```bash
python -m genatator_core.joint.train --config experiments/joint_models/junction_train.json
python -m genatator_core.joint.train --config experiments/joint_models/bos_decoder_train.json
python -m genatator_core.joint.train --config experiments/joint_models/prefix_decoder_train.json
python -m genatator_core.joint.train --config experiments/joint_models/finding_train.json
```

For distributed runs, launch the same module through
`torchrun --standalone --nproc_per_node=<ranks> --module`. Each GPU processes
one encoder sample per microbatch. The three full models alternate shuffled
finding and segmentation examples. Two microbatches per rank give an equal
global mixture in each update for any world size. The finding-only model
samples finding windows. Checkpoints retain the optimizer, scheduler, sampler
and rank-specific RNG states. Resume with
`--resume-from-checkpoint /path/to/checkpoint-N` and the same data,
accumulation and world size.

The full configs use a learning rate of 5e-5 and select checkpoints by exon
interval F1. The finding config uses the finding baseline's learning rate
of 1e-5 and selects by the mean ROC-AUC across its six channels. All four
enable Nash-MTL. The solver uses the Nash bargaining equation on globally
averaged per-task encoder gradients. The head-specific gradients are ordinary
gradients of the per-task means. With `nash_mtl.enabled=false`, the shared
encoder uses their unweighted sum. The log records the encoder scales and
reports a fallback if the bargaining equation cannot be solved. This does
not change the class balance inside a task.

All four default to plain ModernGENA Base. Set both `backbone_path` and
`tokenizer_path` to the corresponding ModernGENA Large checkpoint to use
Large. Switch `model.encoder` to `amt` for the native recurrent wrapper.
A plain call has up to 8,192 BPE positions including framing tokens.
AMT uses 1,004 data positions plus 20 memory positions per full segment.
Training uses the existing first-window segmentation crop and supervises
complete reference exons in that window for the pointer loss. Site and
filling supervision still uses the annotated boundaries and exonic bases
visible in the crop.

The human segmentation split retains all isoforms. It does not apply the
representative-only status filter. The dataset's one-based inclusive span
metadata is converted to the zero-based half-open coordinates used by joint
inference and GFF generation.

The decoder variants use four causal Gemma 2 layers at width 768. The BOS
decoder starts with 512 positions, and the candidate-prefix decoder starts
with 1,024 positions. BOS predicts the first exon in the BOS variant.
GEN predicts the first exon after the candidate prefix in the prefix variant.
Both average the supervised steps of each isoform, then average the isoforms
in the group. The config field `model.decoder.context` controls the position
budget. If the full prefix and history cannot fit, the run reports the
overflow.

## Whole-genome inference from FASTA

Run from the GENATATOR checkout in its installed environment with a local
joint checkpoint and the generated evaluation config.

```bash
python -m genatator_core.joint.genome \
  --config /path/to/checkpoint/evaluation_config.json \
  --fasta /path/to/assembly.fa \
  --output-dir /path/to/annotation-run
```

For parallel inference, use one process per GPU.

```bash
torchrun --standalone --nproc-per-node=4 --module genatator_core.joint.genome \
  --config /path/to/checkpoint/evaluation_config.json \
  --fasta /path/to/assembly.fa \
  --output-dir /path/to/annotation-run
```

Both finding heads run in a single forward pass for each overlapping window.
The pipeline reconstructs the six channels in window order, then averages
forward and reverse-complement scores with strand channels exchanged.
FFT smoothing, peak pairing, and intragenic filtering produce candidate spans.
The finding-only model writes those spans to GFF3. The other models reuse the
same resident checkpoint on each retained span for transcript typing, predicted
splice-site and exon-filling candidates, and free-running exon assembly. The
existing CDS heuristic annotates mRNA chains. Each mode uses its existing peak
and boundary convention. Finding-only defaults to 0.15 prominence and full
annotation defaults to 0.10. The default region filter requires 99% coverage
above 0.5. Generated config overrides still apply.

The output directory contains the GFF3, input hashes, a run summary, and
chromosome-level probability arrays. Per-window and per-span results are saved
atomically. Rerunning the same configuration in the same directory resumes
from those files. Supply a separate output directory when changing an input or
setting. The summary records spans with no complete chain and spans that exceed
the decoder's context. Finding-only inference accepts `--reference` to score
per-channel ROC-AUC and average precision against exact sites and merged
transcript spans from a same-assembly GFF.

## Inference on configured datasets

Use the generated `evaluation_config.json` in the run directory to evaluate
the selected checkpoint. The matching checked-in `*_infer.json` can also be
used with `--checkpoint`. Dataset sources and output paths can be set in
either config.

```bash
python -m genatator_core.joint.infer --config /path/to/evaluation_config.json --mode -1
```

| Mode | Output |
| --- | --- |
| `-1` | Full annotation from chromosome windows and the same checkpoint's own exon candidates |
| `0` | Joint edge and region finding, with the original peak and interval filtering |
| `1` | Transcript type for each supplied span |
| `2` | Generated exon chains and CDS calls for supplied spans |

The finding-only model supports mode `0`. The default splice-site and exon
filling thresholds are 0.5. Candidate exons need complete filling between
their selected sites. In long plain inference, consecutive encoder windows
keep continuous rotary positions. The native AMT wrapper carries recurrent
memory across the span with its original positional behavior. In either
case the model assembles exon candidates across the whole span before
junction search or decoder generation.

The model predicts exon and intron structure and one transcript type per
span. The repository CDS heuristic runs for each predicted mRNA chain.
There are no learned UTR or CDS tracks. Decoder validation during training
uses reference histories and reports how many reference exons were inserted
into the candidate table. Its exon and heuristic CDS interval F1 are
conditional on that supervision. Junction validation uses the highest-ranked
chain from predicted sites in the supplied span. Filling F1 compares
binary union runs. Splice-site ROC-AUC reports undefined channels when one
class is absent.

The junction search sums log junction probabilities and ranks complete
chains exactly under that rule. A single-exon chain has an empty sum of zero,
so it can rank ahead of a multi-exon chain. Decoder inference uses approximate
beam search. The default `top_k` is 2 in both cases.
