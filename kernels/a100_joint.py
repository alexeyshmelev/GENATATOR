"""SM80 execution for the joint AMT segmentation models."""

from types import MethodType

import torch
import torch.nn.functional as F

from .h100.amt import install_amt
from .h100.backbone import install_backbone
from .h100.decoder import install_decoder
from .h100.graph import install_graph


def _teacher_forward(self, encoder_embeddings, *, nucleotide_mask, labels=None, **options):
    """Project every MTP offset in one GEMM. Preserve cross-chunk targets."""
    if labels is None or options or len(labels) != 1 or not bool(nucleotide_mask.all()):
        return self._original_forward(
            encoder_embeddings, nucleotide_mask=nucleotide_mask, labels=labels, **options,
        )
    self._validate_inputs(encoder_embeddings, nucleotide_mask, labels, None)
    targets = self._categorical_targets(labels, nucleotide_mask)
    projected = self.encoder_projection(encoder_embeddings)
    hidden = torch.cat(list(self._teacher_hidden_chunks(projected, targets)), dim=1)
    weights = torch.cat([layer.weight for layer in self.classifiers])
    biases = torch.cat([layer.bias for layer in self.classifiers])
    k = self.multi_token_prediction
    logits = F.linear(hidden, weights, biases).view(1, targets.size(1), k, 2)
    future = F.pad(targets, (0, k - 1), value=-100).unfold(1, k, 1)
    # Avoid PyTorch's single-block 2-D NLL reduction on millions of pairs.
    errors = F.cross_entropy(logits.reshape(-1, 2).float(), future.reshape(-1), reduction="none")
    offsets = min(k, targets.size(1))
    pairs = offsets * targets.size(1) - offsets * (offsets - 1) // 2
    loss = errors.sum() / pairs
    first = self._five_track_compatibility_logits(logits[:, :, 0])
    return loss, first.to(encoder_embeddings.dtype)


def accelerate(model, config, task):
    """Bind instance-local kernels while retaining native parameter and checkpoint names."""
    if task != "joint" or config["encoder"] != "amt" or config["variant"] not in ("unet", "gemma"):
        raise ValueError("The A100 joint binding requires AMT with a U-Net or Gemma head")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (8, 0):
        raise RuntimeError("model.speed_decorator=a100 requires a CUDA SM80 GPU")
    for block in model.modules():
        if type(block).__name__ == "ModernBertModel":
            block.config.reference_compile = False
            block._flash_dense_training = True
    install_backbone(model)
    install_amt(model)
    install_graph(model, config.get("unet_chunk_size", 8192))
    if config["variant"] == "gemma":
        install_decoder(model)
        import transformers

        head = model.gpt_head
        if transformers.__version__ == "4.55.4" and torch.__version__.split("+")[0] == "2.5.1":
            from .a100_gemma import install

            install(head)
        head._original_forward = head.forward
        head.forward = MethodType(_teacher_forward, head)
    return model
