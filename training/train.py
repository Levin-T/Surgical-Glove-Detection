"""LoRA finetune of WiLoR on our labeled sessions (gloved + bare). The detector is not touched.

Run from the project folder on the Jetson (WiLoR lives outside the repo):
    PYTHONPATH=$HOME/WiLoR:$HOME/wilor_deps:$PWD .venv/bin/python -m training.train --run lora_r16
    ... -m training.train --run smoke --max-steps 50 --limit 2000   (quick check: speed and that the loss goes down)
Results go to outputs/wilor_lora/<run>/: best.pt (only LoRA + head weights), log.csv, config.yaml.
"""
import argparse
import csv
import math
import os
import random
import shutil
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from training.dataset import GloveHandDataset, split_sessions
from training.lora import add_lora, lora_parameters, trainable_state

ROOT = Path(__file__).resolve().parent.parent
WILOR = Path.home() / "WiLoR"
OUTPUT = ROOT / "outputs" / "wilor_lora"
HEAD_MODULES = ("refine_net.", "backbone.pose_emb.", "backbone.shape_emb.", "backbone.cam_emb.",
                "backbone.decpose.", "backbone.decshape.", "backbone.deccam.", "backbone.last_norm.")


def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)


def load_pretrained():
    """WiLoR as the demo loads it. Its config uses paths relative to its own folder, so we change into it."""
    from wilor.models import load_wilor
    cwd = os.getcwd()
    os.chdir(WILOR)
    model, cfg = load_wilor("./pretrained_models/wilor_final.ckpt", "./pretrained_models/model_config.yaml")
    os.chdir(cwd)
    return model, cfg


def run_backbone_in_bf16(model):
    """The ViT is almost all of the compute: run it in bfloat16, keep MANO and the losses in float32."""
    forward = model.backbone.forward

    def wrapped(x):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = forward(x)
        return tuple({k: v.float() for k, v in o.items()} if isinstance(o, dict) else o.float() for o in out)

    model.backbone.forward = wrapped


def prepare(model, config):
    """Adds LoRA to the ViT blocks and freezes everything except LoRA and the small heads.
    The model stays in eval mode (BatchNorm in the RefineNet keeps its statistics); only dropout and drop path train."""
    lora = config["lora"]
    count = add_lora(model.backbone.blocks, lora["targets"], lora["rank"], lora["alpha"], lora["dropout"])
    for name, p in model.named_parameters():
        p.requires_grad = name.startswith(HEAD_MODULES)
    for p in lora_parameters(model):
        p.requires_grad = True
    model.eval()
    drop_scale = config["train"]["drop_path"] / 0.55
    for m in model.modules():
        if type(m).__name__ == "DropPath":
            m.drop_prob = (m.drop_prob or 0.0) * drop_scale
            m.train()
        elif isinstance(m, torch.nn.Dropout) and m.p > 0:
            m.train()
    return count


def to_device(batch, device):
    if isinstance(batch, dict):
        return {k: to_device(v, device) for k, v in batch.items()}
    return batch.to(device, non_blocking=True) if isinstance(batch, torch.Tensor) else batch


def errors(batch, out):
    """Per hand: mean 2D error in pixels of the original image, and wrist-relative 3D error (MPJPE) in mm."""
    pixels = (out["pred_keypoints_2d"] - batch["keypoints_2d"][:, :, :2]).norm(dim=-1).mean(1) * batch["box_size"]
    pred = out["pred_keypoints_3d"] - out["pred_keypoints_3d"][:, :1]
    truth = batch["keypoints_3d"][:, :, :3] - batch["keypoints_3d"][:, :1, :3]
    return pixels, (pred - truth).norm(dim=-1).mean(1) * 1000


@torch.no_grad()
def validate(model, loader, gloved, device):
    """Mean errors over the val set, overall and for gloved / bare hands. Dropout and drop path are off here."""
    switched = [m for m in model.modules() if m.training]
    for m in switched:
        m.eval()
    pixels, mm, index = [], [], []
    for batch in loader:
        batch = to_device(batch, device)
        out = model.forward_step(batch, train=False)
        p, e = errors(batch, out)
        pixels.append(p.cpu())
        mm.append(e.cpu())
        index.append(batch["index"].cpu())
    for m in switched:
        m.train()
    pixels, mm, index = torch.cat(pixels).numpy(), torch.cat(mm).numpy(), torch.cat(index).numpy()
    glove = gloved[index]
    result = {"val_2d": pixels.mean(), "val_mpjpe": mm.mean(), "val_2d_gloved": pixels[glove].mean(),
              "val_2d_bare": pixels[~glove].mean(), "val_mpjpe_gloved": mm[glove].mean(), "val_mpjpe_bare": mm[~glove].mean(),
              "val_2d_over_100px": 100 * (pixels > 100).mean()}
    return {k: float(v) for k, v in result.items()}


def train(args):
    config = load_config(args.config)
    for item in args.set:
        key, value = item.split("=")
        section = config["loss_weights"] if key.isupper() else config["train"]
        section[key] = float(value) if "." in value or "e" in value else int(value)
    t = config["train"]
    random.seed(t["seed"])
    np.random.seed(t["seed"])
    torch.manual_seed(t["seed"])
    device = "cuda"
    output = OUTPUT / args.run
    output.mkdir(parents=True, exist_ok=True)
    shutil.copy(args.config, output / "config.yaml")

    model, cfg = load_pretrained()
    model.cfg.defrost()
    for name, weight in config.get("loss_weights", {}).items():
        model.cfg.LOSS_WEIGHTS[name] = weight
    model.cfg.freeze()
    print("loss weights:", dict(model.cfg.LOSS_WEIGHTS), flush=True)
    model = model.to(device)
    count = prepare(model, config)
    run_backbone_in_bf16(model)
    n_lora = sum(p.numel() for p in lora_parameters(model))
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"LoRA on {count} layers: {n_lora / 1e6:.2f}M LoRA weights, {n_train / 1e6:.2f}M trainable in total", flush=True)

    train_files, val_files, test_files = split_sessions(config)
    print("train:", [p.stem for p in train_files], "\nval:", [p.stem for p in val_files],
          "\ntest (not used here):", [p.stem for p in test_files], flush=True)
    train_set = GloveHandDataset(train_files, config["data"]["train_step"], cfg, config, train=True)
    val_set = GloveHandDataset(val_files, config["data"]["val_step"], cfg, config, train=False)
    gloved = np.array(["_gloved_" in name for name in val_set.images])
    if args.limit:
        train_set = torch.utils.data.Subset(train_set, np.random.permutation(len(train_set))[:args.limit])
        keep = np.random.permutation(len(val_set))[:max(args.limit // 5, 64)]
        val_set = torch.utils.data.Subset(val_set, keep)
    print(f"{len(train_set)} train hands, {len(val_set)} val hands", flush=True)
    loader_args = {"batch_size": t["batch_size"], "num_workers": t["workers"], "pin_memory": True, "persistent_workers": True}
    train_loader = torch.utils.data.DataLoader(train_set, shuffle=True, drop_last=True, **loader_args)
    val_loader = torch.utils.data.DataLoader(val_set, shuffle=False, **loader_args)

    head = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith(HEAD_MODULES)]
    optimizer = torch.optim.AdamW([{"params": lora_parameters(model), "lr": t["lr_lora"]},
                                   {"params": head, "lr": t["lr_head"]}], weight_decay=t["weight_decay"])
    total = t["epochs"] * len(train_loader)
    if args.max_steps:
        total = min(total, args.max_steps)

    def schedule(step):
        if step < t["warmup_steps"]:
            return (step + 1) / t["warmup_steps"]
        return 0.5 * (1 + math.cos(math.pi * min(1.0, (step - t["warmup_steps"]) / max(1, total - t["warmup_steps"]))))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
    params = [p for p in model.parameters() if p.requires_grad]

    log = open(output / "log.csv", "a", newline="")
    writer = None
    start = time.time()
    baseline = validate(model, val_loader, gloved, device)
    print(f"epoch 0 (pretrained): {baseline}", flush=True)
    best, bad_epochs, step = baseline["val_2d"], 0, 0
    torch.save({"lora": config["lora"], "weights": trainable_state(model), "epoch": 0, "val": baseline}, output / "best.pt")
    for epoch in range(1, t["epochs"] + 1):
        running, seen, tick = 0.0, 0, time.time()
        for batch in train_loader:
            batch = to_device(batch, device)
            out = model.forward_step(batch, train=True)
            loss = model.compute_loss(batch, out, train=True)
            if not torch.isfinite(loss):
                raise ValueError(f"loss is {loss.item()} at step {step}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, t["grad_clip"])
            optimizer.step()
            scheduler.step()
            step += 1
            running += loss.item()
            seen += 1
            if step % 50 == 0:
                speed = 50 * t["batch_size"] / (time.time() - tick)
                left = (total - step) * t["batch_size"] / speed / 3600
                print(f"{time.strftime('%H:%M:%S')} epoch {epoch} step {step}/{total} loss {running / seen:.4f} "
                      f"{speed:.1f} img/s, ~{left:.1f} h left", flush=True)
                tick = time.time()
            if args.max_steps and step >= args.max_steps:
                break
        result = validate(model, val_loader, gloved, device)
        row = {"epoch": epoch, "step": step, "train_loss": running / max(seen, 1), "minutes": (time.time() - start) / 60, **result}
        if writer is None:
            writer = csv.DictWriter(log, fieldnames=list(row))
            writer.writeheader()
        writer.writerow(row)
        log.flush()
        print(f"epoch {epoch}: {row}", flush=True)
        state = {"lora": config["lora"], "weights": trainable_state(model), "epoch": epoch, "val": result}
        torch.save(state, output / "last.pt")
        if result["val_2d"] < best:
            best, bad_epochs = result["val_2d"], 0
            torch.save(state, output / "best.pt")
        else:
            bad_epochs += 1
        if bad_epochs >= t["patience"] or (args.max_steps and step >= args.max_steps):
            break
    print(f"done: best val 2D error {best:.2f} px (pretrained {baseline['val_2d']:.2f} px)", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True, help="name of the output folder under outputs/wilor_lora/")
    parser.add_argument("--config", default=str(ROOT / "configs" / "training.yaml"))
    parser.add_argument("--max-steps", type=int, default=0, help="stop early (for a quick check)")
    parser.add_argument("--set", nargs="*", default=[], help="override train settings, e.g. --set warmup_steps=100")
    parser.add_argument("--limit", type=int, default=0, help="use only this many random train hands (for a quick check)")
    train(parser.parse_args())
