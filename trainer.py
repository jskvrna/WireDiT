"""Training loop shared by ``train.py`` (stage 1 / Building3D) and ``train_stage2.py``.

DDP through torchrun (``--batch_size`` is per rank), bf16 autocast (fp16 with a GradScaler),
optional torch.compile, AdamW with a linear warmup and cosine decay to zero, a NaN rollback to an
in-memory snapshot (with an LR back-off), periodic inline evaluation that keeps the best
checkpoint, and resumable checkpoints that embed the full option set as ``args``.
"""
from __future__ import annotations

import argparse
import copy
import math
import multiprocessing as mp
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch._dynamo
import torch._inductor.config as inductor_config
import torch.distributed as dist
from torch.distributed.algorithms.ddp_comm_hooks import default_hooks as ddp_default_hooks
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Subset
from torch.utils.data.distributed import DistributedSampler

from building3d.data import drop_isolated
from building3d.metrics import Counts, roof_frame, score_building
from config_utils import add_options, load_config, resolve_options

# (dest, type, config key) for the options both training scripts share.
COMMON_OPTIONS = [
    ("cache_dir", str, "paths.cache_dir"),
    ("ckpt_dir", str, "paths.ckpt_dir"),
    ("split", str, "data.split"),
    ("exclude_ids", str, "data.exclude_ids"),
    ("d_model", int, "model.d_model"),
    ("n_heads", int, "model.n_heads"),
    ("n_layers", int, "model.n_layers"),
    ("d_ff", int, "model.d_ff"),
    ("n_pool", int, "model.n_pool"),
    ("n_encoder_full_layers", int, "model.n_encoder_full_layers"),
    ("n_encoder_pool_cross_layers", int, "model.n_encoder_pool_cross_layers"),
    ("n_encoder_pool_layers", int, "model.n_encoder_pool_layers"),
    ("k_verts", int, "model.k_verts"),
    ("n_pts", int, "model.n_pts"),
    ("sanitize", bool, "model.sanitize"),
    ("loss_flow_weight", float, "loss.flow_weight"),
    ("loss_endpoint_weight", float, "loss.endpoint_weight"),
    ("loss_validity_weight", float, "loss.validity_weight"),
    ("loss_edge_weight", float, "loss.edge_weight"),
    ("loss_huber_beta", float, "loss.huber_beta"),
    ("loss_flow_norm", str, "loss.flow_norm"),
    ("loss_endpoint_norm", str, "loss.endpoint_norm"),
    ("focal_gamma", float, "loss.focal_gamma"),
    ("focal_alpha", float, "loss.focal_alpha"),
    ("real_slot_weight", float, "loss.real_slot_weight"),
    ("null_slot_weight", float, "loss.null_slot_weight"),
    ("batch_size", int, "train.batch_size"),
    ("lr", float, "train.lr"),
    ("n_epochs", int, "train.n_epochs"),
    ("grad_clip", float, "train.grad_clip"),
    ("amp", str, "train.amp"),
    ("compile", bool, "train.compile"),
    ("num_workers", int, "train.num_workers"),
    ("prefetch_factor", int, "train.prefetch_factor"),
    ("jitter_sigma", float, "train.jitter_sigma"),
    ("noise_sigma_xyz", float, "train.noise_sigma_xyz"),
    ("init_from_scene", bool, "train.init_from_scene"),
    ("scene_init_jitter", float, "train.scene_init_jitter"),
    ("snapshot_every", int, "train.snapshot_every"),
    ("max_rollbacks", int, "train.max_rollbacks"),
    ("rollback_recovery_window", int, "train.rollback_recovery_window"),
    ("rollback_lr_decay", float, "train.rollback_lr_decay"),
    ("check_finite_every", int, "train.check_finite_every"),
    ("save_every", int, "train.save_every"),
    ("log_every", int, "train.log_every"),
    ("eval_n", int, "eval.n"),
    ("eval_every", int, "eval.every"),
    ("eval_split", str, "eval.split"),
    ("eval_batch_size", int, "eval.batch_size"),
    ("eval_metric_workers", int, "eval.metric_workers"),
    ("select_metric", str, "eval.select_metric"),
    ("n_sample_steps", int, "eval.n_sample_steps"),
    ("validity_thresh", float, "eval.validity_thresh"),
]
SELECT_METRICS = ("hss", "b3d_mean_f1")
WARMUP_START_FACTOR = 1e-3


def parse_args(description: str, options: list, argv=None) -> argparse.Namespace:
    """Options from ``--config`` overridden by flags, plus the run-control flags."""
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--config", required=True)
    add_options(p, options)
    p.add_argument("--resume", default=None, help="Continue a run from one of its checkpoints")
    p.add_argument("--finetune", default=None, help="Start from these weights with a fresh schedule")
    p.add_argument("--eval_only", default=None, help="Run the inline evaluation of this checkpoint and exit")
    p.add_argument("--wandb_project", default=None, help="Log to this Weights & Biases project (rank 0)")
    args = p.parse_args(argv)
    resolve_options(args, load_config(args.config), options, nullable={"exclude_ids"})
    if args.amp not in ("bf16", "fp16", "off"):
        raise ValueError(f"amp must be bf16, fp16 or off, got {args.amp!r}")
    if args.select_metric not in SELECT_METRICS:
        raise ValueError(f"select_metric must be one of {SELECT_METRICS}, got {args.select_metric!r}")
    if sum(x is not None for x in (args.resume, args.finetune, args.eval_only)) > 1:
        raise ValueError("--resume, --finetune and --eval_only are mutually exclusive")
    if args.eval_only and args.eval_n <= 0:
        raise ValueError("--eval_only needs --eval_n > 0 scenes")
    return args


def loss_kwargs(args) -> dict:
    return {k: getattr(args, k) for k in (
        "loss_flow_weight", "loss_endpoint_weight", "loss_validity_weight", "loss_edge_weight", "loss_huber_beta",
        "loss_flow_norm", "loss_endpoint_norm", "focal_gamma", "focal_alpha", "real_slot_weight",
        "null_slot_weight")}


def unwrap(m: torch.nn.Module) -> torch.nn.Module:
    """Strip torch.compile and DDP wrappers."""
    m = getattr(m, "_orig_mod", m)
    return m.module if isinstance(m, DDP) else m


def _hss(job: tuple) -> tuple[float, float, float]:
    """(vertex F1, edge IoU, HSS) of one scene; CPU only, so safe in a forked worker."""
    from hoho2025.metric_helper import hss
    r = hss(*job)
    return float(r.f1), float(r.iou), float(r.hss)


@torch.no_grad()
def evaluate(model, dataset, collate, args, device, rank: int, world: int, b3d: bool) -> dict:
    """HSS (S23DR metric) and, for Building3D caches, the Building3D metrics (building3d/metrics.py,
    on the prediction without unconnected vertices, as building3d.eval) on the first ``eval_n`` scenes
    of ``dataset``. Collective under DDP: every rank must call it."""
    n = min(len(dataset), args.eval_n)
    loader = DataLoader(Subset(dataset, range(rank, n, world)), batch_size=args.eval_batch_size, shuffle=False,
                        num_workers=0, collate_fn=collate)
    inner = unwrap(model)
    model.eval()
    jobs, counts = [], Counts()
    for batch in loader:
        gpu = {k: v.to(device) for k, v in batch.items() if torch.is_tensor(v)}
        preds = inner.predict_wireframes(gpu, args.n_sample_steps, args.validity_thresh, 0.5, args.amp == "bf16")
        for b, (verts, edges, _) in enumerate(preds):
            gt_v, gt_e = np.asarray(batch["wf_vertices_raw"][b]), np.asarray(batch["wf_edges_raw"][b])
            jobs.append((verts, [tuple(e) for e in edges.tolist()], gt_v, gt_e))
            if b3d:
                # The roof frame of the cached (resampled) cloud; building3d.eval uses the raw file.
                pts = (batch["scene_xyz"][b].double() * batch["bbox_scale"][b].double()
                       + batch["bbox_center"][b].double()).numpy()
                counts = counts + score_building(*drop_isolated(verts, edges), gt_v, gt_e, *roof_frame(pts))
    with ProcessPoolExecutor(max_workers=args.eval_metric_workers, mp_context=mp.get_context("fork")) as pool:
        scores = list(pool.map(_hss, jobs))
    model.train()

    if world > 1:
        gathered = [None] * world
        dist.all_gather_object(gathered, (scores, counts))
        scores = [s for g in gathered for s in g[0]]
        counts = sum((g[1] for g in gathered), Counts())
    f1, iou, hss = np.asarray(scores).reshape(-1, 3).mean(axis=0) if scores else (0.0, 0.0, 0.0)
    out = {"n_scenes": len(scores), "vert_f1": float(f1), "edge_iou": float(iou), "hss": float(hss)}
    if b3d:
        m = counts.metrics()
        out |= {f"b3d_{k}": v for k, v in m.items()} | {"b3d_mean_f1": 0.5 * (m["CF1"] + m["EF1"])}
    return out


def _save(path: Path, state: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def run(args, model, train_set, eval_set, collate, b3d: bool) -> None:
    """Train ``model`` (built from ``args``, not yet on a device) on ``train_set``; evaluate on
    ``eval_set`` every ``eval_every`` epochs when ``eval_n > 0``."""
    rank, world, local_rank = (int(os.environ[k]) for k in ("RANK", "WORLD_SIZE", "LOCAL_RANK")) \
        if "RANK" in os.environ else (0, 1, 0)
    is_main = rank == 0

    def log(msg: str) -> None:
        if is_main:
            print(msg, flush=True)

    if world > 1:
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl")
        device = torch.device(f"cuda:{local_rank}")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_float32_matmul_precision("high")
    model = model.to(device)
    log(f"[train] device {device}, world {world}, {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M params")

    start_step = start_epoch = 0
    resume = None
    if args.resume or args.finetune or args.eval_only:
        ckpt = torch.load(args.resume or args.finetune or args.eval_only, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model"], strict=True)
        if args.resume:
            resume, start_step, start_epoch = ckpt, ckpt["step"], ckpt["epoch"]
        log(f"[train] loaded weights (step {ckpt['step']}, epoch {ckpt['epoch']})")
    if args.eval_only:
        metrics = evaluate(model, eval_set, collate, args, device, rank, world, b3d)
        log("[eval] " + "  ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in metrics.items()))
        if world > 1:
            dist.destroy_process_group()
        return

    if world > 1:
        model = DDP(model, device_ids=[local_rank], gradient_as_bucket_view=True, bucket_cap_mb=200)
        if args.amp == "bf16":
            model.register_comm_hook(state=None, hook=ddp_default_hooks.bf16_compress_hook)
    if args.compile:
        # Inductor's peak-memory reordering recurses too deep on the encoder graph; dynamic shapes
        # avoid per-shape recompiles.
        sys.setrecursionlimit(50000)
        inductor_config.reorder_for_peak_memory = False
        torch._dynamo.config.cache_size_limit = 256
        model = torch.compile(model, dynamic=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4, fused=device.type == "cuda")
    amp_on = args.amp != "off" and device.type == "cuda"
    amp_dtype = torch.bfloat16 if args.amp == "bf16" else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=amp_on and amp_dtype == torch.float16)

    sampler = DistributedSampler(train_set, num_replicas=world, rank=rank, shuffle=True, drop_last=True) \
        if world > 1 else None
    loader = DataLoader(train_set, batch_size=args.batch_size, collate_fn=collate, sampler=sampler,
                        shuffle=sampler is None, num_workers=args.num_workers,
                        persistent_workers=args.num_workers > 0,
                        prefetch_factor=args.prefetch_factor if args.num_workers > 0 else None,
                        pin_memory=device.type == "cuda", drop_last=True)
    steps_per_epoch = math.ceil(len(train_set) / (args.batch_size * world))
    total_steps = args.n_epochs * steps_per_epoch
    warmup_steps = min(1000, max(1, total_steps // 100))

    def lr_factor(step: int) -> float:
        """Linear warmup from WARMUP_START_FACTOR, then cosine to zero (stateless, so resuming
        only needs the step)."""
        if step < warmup_steps:
            return WARMUP_START_FACTOR + (1.0 - WARMUP_START_FACTOR) * step / warmup_steps
        progress = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)
    if resume is not None:
        optimizer.load_state_dict(resume["optimizer"])
        if scaler.is_enabled():
            scaler.load_state_dict(resume["scaler"])
        scheduler.base_lrs = [args.lr for _ in optimizer.param_groups]
        scheduler.last_epoch = start_step
        for g in optimizer.param_groups:
            g["lr"] = args.lr * lr_factor(start_step)
        scheduler._last_lr = [g["lr"] for g in optimizer.param_groups]
    log(f"[train] {len(train_set)} samples, global batch {args.batch_size * world}, {steps_per_epoch} steps/epoch, "
        f"{total_steps} steps, warmup {warmup_steps}")

    ckpt_dir = Path(args.ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_path = ckpt_dir / "best.ckpt"
    best = float("-inf")
    if args.resume and best_path.exists():  # a resume must not overwrite a better best.ckpt
        prior = torch.load(best_path, map_location="cpu", weights_only=True)
        if prior["select_metric"] != args.select_metric:
            raise ValueError(f"{best_path} was selected on {prior['select_metric']}, not {args.select_metric}")
        best = prior["best_score"]

    wandb_run = None
    if args.wandb_project and is_main:
        try:
            import wandb
        except ImportError as exc:
            raise SystemExit("--wandb_project needs the wandb package (uv pip install wandb)") from exc
        wandb_run = wandb.init(project=args.wandb_project, name=ckpt_dir.name, config=vars(args))

    def state(step: int, epoch: int) -> dict:
        s = {"step": step, "epoch": epoch, "model": unwrap(model).state_dict(), "optimizer": optimizer.state_dict(),
             "scheduler": scheduler.state_dict(), "args": vars(args)}
        if scaler.is_enabled():
            s["scaler"] = scaler.state_dict()
        return s

    def any_rank(flag: bool) -> bool:
        if world == 1:
            return flag
        t = torch.tensor([float(flag)], device=device)
        dist.all_reduce(t)
        return t.item() > 0

    def snapshot_now(step: int, lr_scale: float) -> dict:
        return {"step": step, "lr_scale": lr_scale, "model": copy.deepcopy(model.state_dict()),
                "optimizer": copy.deepcopy(optimizer.state_dict()),
                "scheduler": copy.deepcopy(scheduler.state_dict()),
                "scaler": copy.deepcopy(scaler.state_dict()) if scaler.is_enabled() else None}

    step, lr_scale = start_step, 1.0
    snapshot = snapshot_now(step, lr_scale)
    n_rollbacks, last_rollback = 0, -(10 ** 9)

    def rollback(reason: str) -> None:
        """Restore the snapshot and decay the LR; abort after ``max_rollbacks`` consecutive ones."""
        nonlocal n_rollbacks, last_rollback, lr_scale
        n_rollbacks, last_rollback = n_rollbacks + 1, step
        if n_rollbacks > args.max_rollbacks:
            raise RuntimeError(f"more than {args.max_rollbacks} consecutive rollbacks (last: {reason} at step {step})")
        model.load_state_dict(snapshot["model"])
        optimizer.load_state_dict(snapshot["optimizer"])
        scheduler.load_state_dict(snapshot["scheduler"])
        if scaler.is_enabled():
            scaler.load_state_dict(snapshot["scaler"])
        lr_scale = snapshot["lr_scale"] * args.rollback_lr_decay
        scheduler.base_lrs = [b * args.rollback_lr_decay for b in scheduler.base_lrs]
        for g in optimizer.param_groups:
            g["lr"] *= args.rollback_lr_decay
        log(f"[train] rollback #{n_rollbacks} at step {step} ({reason}) to step {snapshot['step']}, "
            f"lr scale {lr_scale:.3g}")

    model.train()
    t0, loss_acc = time.perf_counter(), 0.0
    for epoch in range(start_epoch, args.n_epochs):
        if sampler is not None:
            sampler.set_epoch(epoch)
        for batch in loader:
            batch = {k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v for k, v in batch.items()}
            bad = [k for k, v in batch.items() if torch.is_tensor(v) and v.is_floating_point()
                   and not torch.isfinite(v).all()]
            if any_rank(bool(bad)):  # every rank skips the same step, so DDP stays in lockstep
                log(f"[train] step {step}: non-finite input on some rank ({bad} here), batch skipped on all ranks")
                continue

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_on):
                loss = model(batch)
            if any_rank(not torch.isfinite(loss).item()):
                rollback("non-finite loss")
                continue
            check = args.check_finite_every > 0 and (step + 1) % args.check_finite_every == 0
            if scaler.is_enabled():
                # fp16: an overflowing gradient is the GradScaler's business (skip + back-off), not a
                # divergence, so it does not trigger a rollback.
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                if args.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                if check and any_rank(any(p.grad is not None and not torch.isfinite(p.grad).all()
                                          for p in model.parameters())):
                    rollback("non-finite gradient")
                    continue
                if args.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                optimizer.step()
            if check and any_rank(any(not torch.isfinite(p).all() for p in model.parameters())):
                rollback("non-finite parameter")
                continue
            scheduler.step()
            step += 1
            if n_rollbacks and step - last_rollback > args.rollback_recovery_window:
                n_rollbacks = 0
            if args.snapshot_every > 0 and step % args.snapshot_every == 0:
                snapshot = snapshot_now(step, lr_scale)

            loss_acc += loss.item()
            if step % args.log_every == 0:
                lr = scheduler.get_last_lr()[0]
                log(f"epoch {epoch}/{args.n_epochs} step {step}/{total_steps} | loss {loss_acc / args.log_every:.4f} "
                    f"lr {lr:.2e} | {time.perf_counter() - t0:.0f}s")
                if wandb_run is not None:
                    wandb_run.log({"train/loss": loss_acc / args.log_every, "train/lr": lr, "train/epoch": epoch},
                                  step=step)
                loss_acc, t0 = 0.0, time.perf_counter()
            if step % args.save_every == 0:
                if is_main:
                    _save(ckpt_dir / f"step_{step:06d}.pt", state(step, epoch))
                if world > 1:
                    dist.barrier()

        if args.eval_n > 0 and args.eval_every > 0 and (epoch + 1) % args.eval_every == 0:
            metrics = evaluate(model, eval_set, collate, args, device, rank, world, b3d)
            log(f"[eval] epoch {epoch} step {step} " + "  ".join(
                f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in metrics.items()))
            if wandb_run is not None:
                wandb_run.log({f"eval/{k}": v for k, v in metrics.items()}, step=step)
            score = metrics[args.select_metric]
            if is_main and score > best:
                best = score
                _save(best_path, state(step, epoch) | {"best_score": best, "select_metric": args.select_metric})
                log(f"[train] new best {args.select_metric}={best:.4f}")
            if world > 1:
                dist.barrier()

    if is_main:
        _save(ckpt_dir / "final.pt", state(step, args.n_epochs - 1))
        log(f"[train] done: {step} steps")
        if wandb_run is not None:
            wandb_run.finish()
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()
