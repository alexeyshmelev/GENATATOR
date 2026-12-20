"""Train a joint ModernGENA model with the native data and checkpoint formats."""

import argparse
import copy
import logging
import os
from pathlib import Path
import random
import shutil
import tempfile
import time

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.tensorboard import SummaryWriter
from transformers import get_scheduler

from genatator_core.config import load_json
from genatator_core.infer_common import prepare_tokenizers
from genatator_core.model_builders import build_model, load_finetuned_weights
from genatator_core.run_management import (
    atomic_save_json, create_training_run, is_complete_trainer_checkpoint, newest_complete_checkpoint,
)
from genatator_core.torch_compat import trusted_torch_load
from genatator_core.utils import set_seed

from .data import datasets_from_config
from .infer import prediction_settings
from .model import JointSegmentationModel
from .nash import JointGradients
from .prefetch import JointBatchLoader, JointSamples
from .sampling import JointSampler
from .validation import tensor_batch, validate


logger = logging.getLogger(__name__)


def runtime(config):
    rank, world = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
    device = torch.device(config.get("device", "cuda"))
    if device.type == "cuda":
        device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
        torch.cuda.set_device(device)
    validation_group = None
    if world > 1:
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo")
        # Pool validation arrays on the host without allocating GPU staging buffers.
        validation_group = dist.new_group(backend="gloo") if device.type == "cuda" else dist.group.WORLD
    return device, rank, world, validation_group


def rng_state(device):
    algorithm, words, index, gaussian, cached = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": (algorithm, words.tolist(), index, gaussian, cached),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
    }


def restore_rng(state, device):
    random.setstate(state["python"])
    algorithm, words, index, gaussian, cached = state["numpy"]
    np.random.set_state((algorithm, np.asarray(words, dtype=np.uint32), index, gaussian, cached))
    torch.set_rng_state(state["torch"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(state["cuda"], device)


def inference_config(config, checkpoint, directory):
    prediction = copy.deepcopy(config["inference"])
    prediction["checkpoint_path"] = str(checkpoint)
    prediction["output_gff"] = str(directory / "predictions.gff")
    prediction["output_types"] = str(directory / "transcript_types.json")
    prediction["metrics_json"] = str(directory / "metrics.json")
    return {
        "model": copy.deepcopy(config["model"]),
        "datasets": copy.deepcopy(config["validation"]),
        "inference": prediction,
        "postprocess": copy.deepcopy(config.get("postprocess", {})),
    }


def _joint_checkpoint(path):
    """Only rotate complete joint saves. Leave partial saves and linked paths alone."""
    return (
        path.resolve() == path
        and (path / "joint_state.pt").is_file()
        and is_complete_trainer_checkpoint(path)
    )


def _resume_history(run_dir, checkpoint, state, protected=None):
    """Only continue rotation when resuming the latest save under the same output root."""
    if checkpoint.parent.parent != run_dir.parent or newest_complete_checkpoint(checkpoint.parent) != checkpoint:
        state.pop("retained_checkpoints", None)
        state.pop("protected_checkpoint", None)
        if protected:
            raise ValueError("Only continuations from the latest local checkpoint can pin a previous save")
        return
    if "retained_checkpoints" not in state:
        # Older joint checkpoints predate rotation. Do not scan sibling runs.
        state["retained_checkpoints"] = [
            str(p) for p in checkpoint.parent.glob("checkpoint-*") if _joint_checkpoint(p)
        ]
    if protected:
        pinned = str(Path(protected).expanduser().resolve())
        if pinned not in state["retained_checkpoints"] or not _joint_checkpoint(Path(pinned)):
            raise ValueError("training.protected_checkpoint must be a complete checkpoint in this run")
        state["protected_checkpoint"] = pinned


def _plan_retention(checkpoint, state):
    """Keep the latest and best, then fill the three slots by recency unless one is pinned."""
    previous = {
        p for p in map(Path, state.get("retained_checkpoints", ()))
        if p.parent.parent == checkpoint.parent.parent and _joint_checkpoint(p)
    }
    keep = {checkpoint}
    for key in ("best_model_checkpoint", "protected_checkpoint"):
        if state.get(key) and Path(state[key]) in previous:
            keep.add(Path(state[key]))
    recent = sorted(previous, key=lambda p: int(p.name.split("-")[1]), reverse=True)
    for path in recent:
        if len(keep) >= 3:
            break
        keep.add(path)
    return sorted(map(str, keep)), previous - keep


def save_checkpoint(config, run_dir, model, optimizer, scheduler, sampler, state, fingerprints, rank, world, device):
    local_rng = rng_state(device)
    if dist.is_initialized():
        states = [None] * world if rank == 0 else None
        dist.gather_object(local_rng, states, dst=0)
    else:
        states = [local_rng]
    checkpoint = run_dir / f"checkpoint-{state['global_step']}"
    if rank == 0:
        stage = Path(tempfile.mkdtemp(prefix=".joint-checkpoint-", dir=run_dir))
        torch.save(model.state_dict(), stage / "pytorch_model.bin")
        torch.save(optimizer.state_dict(), stage / "optimizer.pt")
        torch.save(scheduler.state_dict(), stage / "scheduler.pt")
        torch.save({"sampler": sampler.state_dict(), "rng": states, "fingerprints": fingerprints}, stage / "joint_state.pt")
        retained, obsolete = _plan_retention(checkpoint, state)
        atomic_save_json(dict(state, retained_checkpoints=retained), stage / "trainer_state.json")
        atomic_save_json(inference_config(config, checkpoint, checkpoint / "evaluation"), stage / "evaluation_config.json")
        stage.rename(checkpoint)
        state["retained_checkpoints"] = retained
        chosen = Path(state["best_model_checkpoint"]) if state["best_model_checkpoint"] else checkpoint
        atomic_save_json(inference_config(config, chosen, run_dir / "evaluation"), run_dir / "evaluation_config.json")
        logger.info("Saved complete joint checkpoint %s", checkpoint)
        for path in obsolete:
            try:
                # Never remove additional user files or evaluation outputs.
                if {p.name for p in path.iterdir()} != {p.name for p in checkpoint.iterdir()}:
                    logger.warning("Skipping checkpoint with different contents: %s", path)
                    continue
                shutil.rmtree(path)
                logger.info("Removed old joint checkpoint %s", path)
            except OSError:
                logger.warning("Could not remove old joint checkpoint %s", path, exc_info=True)
    if dist.is_initialized():
        dist.barrier()
    return checkpoint


def load_checkpoint(checkpoint, model, optimizer, scheduler, sampler, fingerprints, rank, device):
    saved = trusted_torch_load(checkpoint / "joint_state.pt", map_location="cpu")
    if saved["fingerprints"] != fingerprints:
        raise ValueError("Training or validation data changed since this joint checkpoint")
    load_finetuned_weights(model, str(checkpoint))
    optimizer.load_state_dict(trusted_torch_load(checkpoint / "optimizer.pt", map_location="cpu"))
    scheduler.load_state_dict(trusted_torch_load(checkpoint / "scheduler.pt", map_location="cpu"))
    sampler.load_state_dict(saved["sampler"])
    restore_rng(saved["rng"][rank], device)
    return load_json(checkpoint / "trainer_state.json")


def optimizer_for(model, options):
    decay, unregularized = [], []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        target = unregularized if name.endswith(".bias") or "norm" in name.lower() else decay
        target.append(parameter)
    return torch.optim.AdamW(
        [{"params": decay, "weight_decay": options["weight_decay"]}, {"params": unregularized, "weight_decay": 0.0}],
        lr=options["learning_rate"],
    )


def log_scalars(writer, prefix, values, step):
    for name, value in values.items():
        if value is not None:
            writer.add_scalar(f"{prefix}/{name}", value, step)


def supervised_tasks(source, item, variant):
    """Count labels before backward so each task uses its global sample mean."""
    if source == "finding":
        return {"edge", "region"} if item["labels_mask"].bool().any() else set()
    group, _ = item
    tasks = {"splice_site", "exon_filling"}
    if group.transcript_type is not None:
        tasks.add("transcript_type")
    # The crop starts at zero. Both junction endpoints and a decoder target
    # require at least one complete reference exon in this window.
    if any(hi <= len(group.dna) for ref in group.references for _, hi in ref.exons):
        tasks.add("junction" if variant == "junction" else "decoder")
    return tasks


def train_update(model, examples, config, settings, device):
    options = config["training"]
    tasks = [supervised_tasks(source, item, config["model"]["variant"]) for source, item in examples]
    gradients = JointGradients(model, tasks, enabled=config["nash_mtl"]["enabled"])
    decoder_positions = 0
    for (source, item), expected in zip(examples, tasks, strict=True):
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bool(options["bf16"])):
            if source == "finding":
                output = model.finding(item)
                losses = model.finding_losses(output, item)
            else:
                group, tokens = item
                output = model.span(tokens, allow_long=False, checkpoint_chunks=options.get("checkpoint_unet_chunks", False))
                supervised = model.segmentation_losses(output, group, settings["splice_site_threshold"])
                decoder_positions = max(decoder_positions, supervised.decoder_positions)
                losses = supervised.losses
                del supervised
        if losses.keys() != expected:
            raise RuntimeError(f"Expected supervision for {expected}, got {list(losses)}")
        gradients.add(losses)
        del losses, output
    log = gradients.apply()
    if "decoder" in model.objectives:
        maximum = torch.tensor(decoder_positions, device=device)
        if dist.is_initialized():
            dist.all_reduce(maximum, op=dist.ReduceOp.MAX)
        log["decoder/max_positions"] = int(maximum)
    return log


def segmentation_update(model, examples, options, device):
    """Sum task means, with one ordinary backward per supervised microbatch."""
    names = JointSegmentationModel.objectives
    tasks = []
    for source, item in examples:
        if source == "finding":
            tasks.append(("edge", "region"))
        elif item[0].transcript_type is None:
            tasks.append(("segmentation",))
        else:
            tasks.append(("transcript_type", "segmentation"))
    counts = torch.tensor([sum(k in row for row in tasks) for k in names], device=device)
    world = 1
    if dist.is_initialized():
        dist.all_reduce(counts)
        world = dist.get_world_size()
    # DDP averages across ranks, including ranks with no labels for this head.
    counts = dict(zip(names, counts.tolist()))
    sums = torch.zeros(len(names), device=device)
    for (source, item), expected in zip(examples, tasks):
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=options["bf16"]):
            losses = model(source, item, checkpoint_chunks=options.get("checkpoint_unet_chunks", False))
        if losses.keys() != set(expected):
            raise ValueError(f"Expected {expected}, got {list(losses)}")
        sum(loss * (world / counts[name]) for name, loss in losses.items()).backward()
        for name, loss in losses.items():
            sums[names.index(name)] += loss.detach()
    if dist.is_initialized():
        dist.all_reduce(sums)
    return {f"loss/{k}": total / counts[k] for k, total in zip(names, sums.tolist()) if counts[k]}


def train(config, path):
    options = config["training"]
    if options["per_device_train_batch_size"] != 1 or options["per_device_eval_batch_size"] != 1:
        raise ValueError("Joint training and validation require one encoder sample per GPU")
    if options.get("fp16"):
        raise ValueError("Use the configured BF16 autocast or FP32 for joint gradient collection.")
    per_transcript = config["model"]["variant"] in JointSegmentationModel.variants
    if per_transcript and "nash_mtl" in config:
        raise ValueError("U-Net and Gemma use ordinary backpropagation. Omit nash_mtl.")
    if not per_transcript and not isinstance(config["nash_mtl"]["enabled"], bool):
        raise ValueError("nash_mtl.enabled must be a Boolean")
    if not isinstance(options.get("checkpoint_unet_chunks", False), bool):
        raise ValueError("training.checkpoint_unet_chunks must be a Boolean")
    device, rank, world, validation_group = runtime(options)
    seed = int(config["seed"])
    set_seed(seed)
    settings = prediction_settings(config)
    finding_only = config["model"]["variant"] == "finding"
    model_config = dict(config["model"], family="gpt", backbone_kind="moderngena")
    tokenizer, nucleotide = prepare_tokenizers(model_config, task="segmentation")
    data_options = [config["train"], config["validation"]]
    for split in data_options:
        for part in split.values():
            if int(part["max_bpe_tokens"]) != int(config["model"]["encoder_context"]):
                raise ValueError("Dataset BPE positions and the joint encoder context must agree")
    loaded = [
        datasets_from_config(split, tokenizer, nucleotide, finding_only=finding_only, per_transcript=per_transcript)
        for split in data_options
    ]
    (finding, segmentation, tr_fingerprint), (val_finding, val_segmentation, va_fingerprint) = loaded
    fingerprints = [tr_fingerprint, va_fingerprint]
    sizes = {"finding": len(finding)}
    if segmentation is not None:
        sizes["segmentation"] = len(segmentation)
    accumulation = int(options["gradient_accumulation_steps"])
    sampler = JointSampler(sizes, seed, rank, world, accumulation)
    logger.info("Joint update uses %d global samples (%d ranks × %d microbatches), datasets %s", world * accumulation, world, accumulation, sizes)

    model = build_model({"model": dict(model_config, family="joint"), "_tokenizer": tokenizer}, task="joint").to(device)
    optimizer = optimizer_for(model, options)
    scheduler = get_scheduler(
        options["lr_scheduler_type"], optimizer,
        num_warmup_steps=int(options["warmup_steps"]), num_training_steps=int(options["max_steps"]),
    )
    plan = create_training_run(config, config_path=path)
    directory = plan.run_dir
    writer = SummaryWriter(str(directory / "tensorboard")) if rank == 0 else None
    state = {"global_step": 0, "best_metric": None, "best_model_checkpoint": None, "without_improvement": 0}
    if rank == 0:
        atomic_save_json(config, directory / "training_config.json")
    if plan.resume_from_checkpoint is not None:
        state = load_checkpoint(plan.resume_from_checkpoint, model, optimizer, scheduler, sampler, fingerprints, rank, device)
        if rank == 0:
            _resume_history(directory, plan.resume_from_checkpoint, state, options.get("protected_checkpoint"))
            logger.info("Resumed joint training from %s at step %d", plan.resume_from_checkpoint, state["global_step"])
    else:
        # Model initialization is identical on each replica. Dropout RNG is per rank.
        set_seed(seed + rank)

    train_model = model
    if per_transcript and world > 1:
        # Different ranks can have different active heads. Keep the unwrapped
        # model for validation and checkpoint keys.
        train_model = torch.nn.parallel.DistributedDataParallel(
            model, device_ids=[device.index] if device.type == "cuda" else None,
            find_unused_parameters=True, gradient_as_bucket_view=True,
        )
    workers = int(options.get("dataloader_num_workers", 0))
    loader = None
    samples = JointSamples(finding, segmentation, config["train"], tokenizer, nucleotide)
    if workers:
        loader = JointBatchLoader(sampler, samples, device, workers, int(options.get("dataloader_prefetch_factor", 1)))
        logger.info("Preparing joint samples with %d CPU workers per rank", workers)
    try:
        for step in range(state["global_step"] + 1, int(options["max_steps"]) + 1):
            start = time.perf_counter()
            model.train()
            optimizer.zero_grad(set_to_none=True)
            if loader is not None:
                examples = loader.next_batch()
            else:
                examples = []
                for assignment in sampler.update():
                    (source, _), item = samples[assignment]
                    examples.append((source, tensor_batch(item, device) if source == "finding" else item))
            if per_transcript:
                log = segmentation_update(train_model, examples, options, device)
            else:
                log = train_update(model, examples, config, settings, device)
            del examples
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), float(options["max_grad_norm"]), error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            state["global_step"] = step
            if writer and (step % options["logging_steps"] == 0 or step == 1):
                log.update(gradient_norm=float(norm), seconds=time.perf_counter() - start, learning_rate=scheduler.get_last_lr()[0])
                log_scalars(writer, "train", log, step)
                logger.info("Step %d %s", step, {key: round(value, 6) for key, value in log.items()})

            evaluated = step % options["eval_steps"] == 0 or step == options["max_steps"]
            stop = False
            if evaluated:
                logger.info("Starting validation at step %d on rank %d of %d", step, rank, world)
                metrics = validate(
                    model, (val_finding, val_segmentation), config["validation"], tokenizer,
                    nucleotide, device, settings, group=validation_group,
                )
            if evaluated and rank == 0:
                log_scalars(writer, "validation", metrics, step)
                atomic_save_json(metrics, directory / "validation" / f"step-{step}.json")
                metric = metrics[options["metric_for_best_model"]]
                if metric is not None and (state["best_metric"] is None or metric > state["best_metric"]):
                    state.update(best_metric=metric, best_model_checkpoint=str(directory / f"checkpoint-{step}"), without_improvement=0)
                elif metric is not None:
                    state["without_improvement"] += 1
                stop = state["without_improvement"] >= options["patience"]
                logger.info("Validation step %d selected metric %s", step, metric)
            if evaluated or step % options["save_steps"] == 0:
                save_checkpoint(config, directory, model, optimizer, scheduler, sampler, state, fingerprints, rank, world, device)
            if evaluated and dist.is_initialized():
                flag = torch.tensor(stop, device=device)
                dist.broadcast(flag, src=0)
                stop = bool(flag)
            if stop:
                break
    finally:
        if loader is not None:
            loader.close(drain=False)
        if writer:
            writer.close()
        if dist.is_initialized():
            dist.destroy_process_group()
    return directory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--resume-from-checkpoint", type=Path)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    config = load_json(args.config)
    if args.resume_from_checkpoint:
        config["training"]["resume_from_checkpoint"] = str(args.resume_from_checkpoint)
    train(config, args.config)


if __name__ == "__main__":
    main()
