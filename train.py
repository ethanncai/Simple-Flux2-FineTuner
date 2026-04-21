#!/usr/bin/env python3
"""DeepSpeed ZeRO-2 bf16 training for FLUX.2 Klein 4B (cached latents + text, no text encoder)."""

from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import deepspeed
import torch
import torch.distributed as dist
from safetensors.torch import save_file
from torch.utils.data import DataLoader, DistributedSampler

_REPO_ROOT = Path(__file__).resolve().parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from model.sampling import batched_prc_img  # noqa: E402
from utils.training.data import CachedLatentsDataset, load_train_config  # noqa: E402
from utils.loading import load_flow_model  # noqa: E402
from utils.lora_utils import (  # noqa: E402
    apply_lora,
    is_lora_enabled,
    lora_section,
    set_backbone_activation_checkpointing,
    trainable_parameters,
)


def _apply_repo_env() -> None:
    env_path = _REPO_ROOT / "env"
    if not env_path.is_file():
        return
    try:
        contents = env_path.read_text(encoding="utf-8")
    except OSError:
        return
    for line in contents.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].strip()
        if "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        if key and key not in os.environ:
            os.environ[key] = value


def _collate_batch(batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
    z = torch.stack([b["z"] for b in batch])
    ctx = torch.stack([b["ctx"] for b in batch])
    ctx_ids = torch.stack([b["ctx_ids"] for b in batch])
    return {"z": z, "ctx": ctx, "ctx_ids": ctx_ids}


def _forward_loss(
    model: torch.nn.Module,
    batch: dict[str, torch.Tensor],
    guidance_value: float,
) -> torch.Tensor:
    z0 = batch["z"]
    b = z0.shape[0]
    device = z0.device
    model_dtype = z0.dtype
    noise = torch.randn_like(z0)
    t = torch.rand(b, device=device, dtype=torch.float32)
    t_exp = t.to(dtype=model_dtype).view(b, 1, 1, 1)
    x_t = (1.0 - t_exp) * z0 + t_exp * noise
    target_v = noise - z0

    xt_img, xt_ids = batched_prc_img(x_t)
    v_img, v_ids = batched_prc_img(target_v)
    if not torch.equal(xt_ids, v_ids):
        raise RuntimeError("packing mismatch between x_t and target velocity")

    ctx = batch["ctx"]
    ctx_ids = batch["ctx_ids"]
    guidance = torch.full((b,), guidance_value, device=device, dtype=model_dtype)

    pred = model(
        xt_img,
        xt_ids,
        timesteps=t,
        ctx=ctx,
        ctx_ids=ctx_ids,
        guidance=guidance,
    )
    return torch.nn.functional.mse_loss(pred.float(), v_img.float())


def _patch_ds_config(
    ds_cfg: dict[str, Any],
    train_cfg: dict[str, Any],
    world_size: int,
) -> None:
    micro = int(train_cfg["per_device_train_batch_size"])
    grad_accum = int(train_cfg["gradient_accumulation_steps"])
    ds_cfg["train_micro_batch_size_per_gpu"] = micro
    ds_cfg["gradient_accumulation_steps"] = grad_accum
    ds_cfg["train_batch_size"] = micro * world_size * grad_accum
    ds_cfg["gradient_clipping"] = float(train_cfg["max_grad_norm"])
    lr = float(train_cfg["learning_rate"])
    wd = float(train_cfg["weight_decay"])
    ds_cfg["optimizer"] = {
        "type": "AdamW",
        "params": {
            "lr": lr,
            "betas": [0.9, 0.999],
            "eps": 1e-8,
            "weight_decay": wd,
        },
    }
    ds_cfg["scheduler"] = {
        "type": "WarmupLR",
        "params": {
            "warmup_min_lr": 0,
            "warmup_max_lr": lr,
            "warmup_num_steps": int(train_cfg["warmup_steps"]),
        },
    }


def _save_safetensors(model: torch.nn.Module, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sd = model.state_dict()
    cpu_sd = {k: v.detach().cpu().contiguous() for k, v in sd.items()}
    save_file(cpu_sd, str(path))


def _timestamped_output_dir(base: Path, rank: int) -> Path:
    """Append ``_YYYYMMDD_HHMMSS`` to ``base`` name; same path on all ranks."""
    obj_list: list[str | None] = [None]
    if rank == 0:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        obj_list[0] = str((base.parent / f"{base.name}_{stamp}").resolve())
    dist.broadcast_object_list(obj_list, src=0)
    if obj_list[0] is None:
        raise RuntimeError("broadcast_object_list failed for output_dir")
    return Path(obj_list[0])


def main() -> None:
    parser = argparse.ArgumentParser(description="DeepSpeed FLUX.2 Klein 4B training")
    parser.add_argument(
        "--config",
        type=Path,
        default=_REPO_ROOT / "config" / "train_config.json",
        help="Training hyperparameters JSON (default: config/train_config.json)",
    )
    # Injected by `deepspeed` / torch.distributed launcher (required for argparse).
    parser.add_argument(
        "--local_rank",
        "--local-rank",
        type=int,
        default=-1,
        help=argparse.SUPPRESS,
    )
    parser = deepspeed.add_config_arguments(parser)
    args = parser.parse_args()

    _apply_repo_env()
    train_cfg = load_train_config(args.config.resolve())

    local_rank = args.local_rank if args.local_rank >= 0 else int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    # Bind this rank to its GPU for NCCL (avoids "device unknown" / flaky TCPStore heartbeats).
    os.environ.setdefault("TORCH_NCCL_ASYNC_ERROR_HANDLING", "1")
    if not dist.is_initialized():
        dist.init_process_group(backend="nccl", device_id=device)
    rank = dist.get_rank()
    world_size = dist.get_world_size()

    seed = int(train_cfg.get("seed", 42))
    torch.manual_seed(seed + rank)

    dataset_root = Path(train_cfg["dataset_root"]).expanduser().resolve()
    image_extensions = list(
        train_cfg.get(
            "image_extensions",
            [".jpg", ".jpeg", ".png", ".webp", ".JPG", ".JPEG", ".PNG", ".WEBP"],
        )
    )
    pin_mem = bool(train_cfg.get("dataloader_pin_memory", False))
    save_ds_ckpt = bool(train_cfg.get("save_deepspeed_checkpoint", True))

    output_dir = Path(train_cfg["output_dir"])
    if not output_dir.is_absolute():
        output_dir = (_REPO_ROOT / output_dir).resolve()
    output_dir = _timestamped_output_dir(output_dir, rank)
    if rank == 0:
        output_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(args.config.resolve(), output_dir / "train_config.json")
        print(f"[train] output_dir={output_dir}", flush=True)
    dist.barrier()

    ds_config_path = args.deepspeed_config or os.environ.get("DEEPSPEED_CONFIG")
    if not ds_config_path:
        ds_config_path = str(_REPO_ROOT / "config" / "ds_config.json")
    ds_path = Path(ds_config_path)
    if not ds_path.is_absolute():
        ds_path = (_REPO_ROOT / ds_path).resolve()
    if not ds_path.is_file():
        raise FileNotFoundError(f"DeepSpeed config not found: {ds_path}")
    ds_config_path = str(ds_path)
    with open(ds_path, encoding="utf-8") as f:
        ds_cfg = json.load(f)
    _patch_ds_config(ds_cfg, train_cfg, world_size)

    # DeepSpeed: cannot pass both CLI --deepspeed_config (file) and config=<dict> to initialize().
    args.deepspeed_config = None

    base_ckpt = train_cfg.get("base_checkpoint")
    if base_ckpt:
        base_ckpt = str(Path(base_ckpt).expanduser().resolve())
    model = load_flow_model(
        debug_mode=False,
        device=device,
        checkpoint_path=base_ckpt,
        weight_dtype=torch.bfloat16,
        init_from_meta=False,
    )
    use_lora = is_lora_enabled(train_cfg)
    if use_lora:
        model = apply_lora(model, lora_section(train_cfg), rank)
        if rank == 0:
            print("[train] LoRA enabled (adapter checkpoints under output_dir/lora/)", flush=True)

    activation_checkpointing = bool(train_cfg.get("activation_checkpointing", True))
    set_backbone_activation_checkpointing(model, activation_checkpointing)
    if rank == 0:
        print(f"[train] activation_checkpointing={activation_checkpointing}", flush=True)

    dataset = CachedLatentsDataset(dataset_root, image_extensions)
    sampler = DistributedSampler(dataset, shuffle=True, seed=seed)
    micro = int(train_cfg["per_device_train_batch_size"])
    loader = DataLoader(
        dataset,
        batch_size=micro,
        sampler=sampler,
        num_workers=int(train_cfg.get("num_workers", 0)),
        pin_memory=pin_mem,
        collate_fn=_collate_batch,
        drop_last=True,
    )

    if use_lora:
        ds_params = trainable_parameters(model)
        n_train = sum(p.numel() for p in ds_params)
        if rank == 0:
            print(f"[train] DeepSpeed optimizing {n_train} LoRA parameter elements", flush=True)
    else:
        ds_params = model.parameters()

    model_engine, _, _, _ = deepspeed.initialize(
        args=args,
        model=model,
        model_parameters=ds_params,
        config=ds_cfg,
    )
    if rank == 0:
        print(
            f"[train] dataloader_pin_memory={pin_mem} save_deepspeed_checkpoint={save_ds_ckpt}",
            flush=True,
        )

    guidance_value = float(train_cfg.get("guidance_value", 1.0))
    save_steps = int(train_cfg["save_steps"])
    max_steps_cfg = train_cfg.get("max_steps")
    max_steps = int(max_steps_cfg) if max_steps_cfg is not None else None
    num_epochs = int(train_cfg["num_train_epochs"])

    global_step = 0
    should_stop = False
    micro_step = 0
    gc_interval = int(train_cfg.get("host_gc_collect_interval", 50))

    for epoch in range(num_epochs):
        if should_stop:
            break
        sampler.set_epoch(epoch)
        for batch in loader:
            micro_step += 1
            for k in batch:
                batch[k] = batch[k].to(
                    device=device,
                    dtype=torch.bfloat16 if k != "ctx_ids" else torch.long,
                )

            loss = _forward_loss(model_engine, batch, guidance_value)
            loss_val = loss.detach().item()
            bad_loss = torch.tensor(
                0 if torch.isfinite(loss.detach()).all().item() else 1,
                device=device,
                dtype=torch.int32,
            )
            dist.all_reduce(bad_loss, op=dist.ReduceOp.MAX)
            if bad_loss.item() != 0:
                if rank == 0:
                    print("[train] abort: non-finite loss on at least one rank", flush=True)
                raise RuntimeError("non-finite loss")

            model_engine.backward(loss)
            model_engine.step()
            del loss, batch
            if gc_interval > 0 and micro_step % gc_interval == 0:
                gc.collect()

            if model_engine.is_gradient_accumulation_boundary():
                global_step += 1
                if rank == 0:
                    lr = model_engine.optimizer.param_groups[0]["lr"]
                    print(
                        f"step={global_step} epoch={epoch} loss={loss_val:.6f} lr={lr:.2e}",
                        flush=True,
                    )

                if save_steps > 0 and global_step % save_steps == 0:
                    tag = f"step_{global_step}"
                    ck_dir = output_dir / "deepspeed_ckpt"
                    dist.barrier()
                    if save_ds_ckpt:
                        model_engine.save_checkpoint(str(ck_dir), tag=tag)
                    dist.barrier()
                    if rank == 0:
                        if use_lora:
                            lora_dir = output_dir / "lora" / tag
                            model_engine.module.save_pretrained(str(lora_dir))
                            msg = f"[save] LoRA adapter {lora_dir}"
                            if save_ds_ckpt:
                                msg += f" + DeepSpeed {ck_dir}/{tag}"
                            print(msg, flush=True)
                        else:
                            st_path = output_dir / "safetensors" / f"flux_{tag}.safetensors"
                            _save_safetensors(model_engine.module, st_path)
                            if save_ds_ckpt:
                                print(
                                    f"[save] DeepSpeed {ck_dir}/{tag} safetensors {st_path}",
                                    flush=True,
                                )
                            else:
                                print(f"[save] safetensors only {st_path}", flush=True)

                if max_steps is not None and global_step >= max_steps:
                    should_stop = True
                    break

    ck_dir = output_dir / "deepspeed_ckpt"
    dist.barrier()
    if save_ds_ckpt:
        model_engine.save_checkpoint(str(ck_dir), tag="final")
    dist.barrier()
    if rank == 0:
        if use_lora:
            lora_final = output_dir / "lora" / "final"
            model_engine.module.save_pretrained(str(lora_final))
            msg = f"[save] final LoRA adapter {lora_final}"
            if save_ds_ckpt:
                msg += f" + DeepSpeed {ck_dir}/final"
            print(msg, flush=True)
        else:
            st_path = output_dir / "safetensors" / "flux_final.safetensors"
            _save_safetensors(model_engine.module, st_path)
            if save_ds_ckpt:
                print(
                    f"[save] final DeepSpeed {ck_dir}/final safetensors {st_path}",
                    flush=True,
                )
            else:
                print(f"[save] final safetensors only {st_path}", flush=True)

    dist.barrier()


def _main() -> None:
    try:
        main()
    finally:
        if dist.is_available() and dist.is_initialized():
            try:
                dist.destroy_process_group()
            except Exception:
                pass


if __name__ == "__main__":
    _main()
