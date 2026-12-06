"""Run native segmentation inference with a selected decoder enabled."""

import argparse
from contextlib import ExitStack
import logging
import sys
from unittest.mock import patch

import torch

from genatator_core import infer_common
from kernels.selected.core import method
from kernels.selected.generation_api import DECODER_PROFILES, DecoderCache
from segmentation import infer

logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Native segmentation evaluation JSON")
    parser.add_argument("--profile", required=True, choices=DECODER_PROFILES)
    args = parser.parse_args()
    native_logits = infer_common.model_logits_for_inference
    decoder_cache = None
    optimized = 0
    native = 0

    def logits(model, batch, *, task, model_cfg):
        nonlocal decoder_cache, optimized, native
        if task != "segmentation" or model_cfg.get("family") != "gpt":
            raise ValueError("The decoder entry point requires a GPT segmentation config.")
        if decoder_cache is None:
            decoder_cache = DecoderCache(model, args.profile)
            if not decoder_cache.eligible:
                logger.warning("Profile %s is outside its qualified decoder settings. Using native inference.", args.profile)
        if not decoder_cache.eligible:
            native += 1
            return native_logits(model, batch, task=task, model_cfg=model_cfg)

        def generate(_head, projected):
            nonlocal optimized, native
            selected = decoder_cache.select(projected)
            if selected is None:
                native += 1
                return decoder_cache.native_generate(projected)
            result = selected.predict(projected)
            optimized += 1
            return result

        with torch.autocast("cuda", enabled=False), method(model.gpt_head, "_generate_single", generate):
            return native_logits(model, batch, task=task, model_cfg=model_cfg)

    with ExitStack() as stack:
        stack.enter_context(patch.object(infer_common, "model_logits_for_inference", logits))
        stack.enter_context(patch.object(sys, "argv", [sys.argv[0], "--config", args.config]))
        try:
            infer.main()
        finally:
            if decoder_cache is not None:
                decoder_cache.close()
    logger.info("Decoder %s processed %d optimized and %d native rows", args.profile, optimized, native)


if __name__ == "__main__":
    main()
