"""A small LoRA implementation for the Linear layers of WiLoR's ViT backbone (no extra dependency needed)."""
import math

import torch
from torch import nn


class LoRALinear(nn.Module):
    """Wraps a frozen nn.Linear and adds a trainable low-rank update: y = W x + (alpha / rank) * B A x."""

    def __init__(self, base, rank, alpha, dropout):
        super().__init__()
        self.base = base
        self.scale = alpha / rank
        self.down = nn.Linear(base.in_features, rank, bias=False)
        self.up = nn.Linear(rank, base.out_features, bias=False)
        self.dropout = nn.Dropout(dropout)
        nn.init.kaiming_uniform_(self.down.weight, a=math.sqrt(5))
        nn.init.zeros_(self.up.weight)  # starts as the unchanged pretrained layer
        self.down.to(base.weight.device)
        self.up.to(base.weight.device)

    def forward(self, x):
        return self.base(x) + self.up(self.down(self.dropout(x))) * self.scale


def add_lora(module, targets, rank, alpha, dropout):
    """Replaces every nn.Linear whose attribute name is in targets (e.g. qkv, proj) below module. Returns how many."""
    count = 0
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Linear) and name in targets:
            setattr(module, name, LoRALinear(child, rank, alpha, dropout))
            count += 1
        else:
            count += add_lora(child, targets, rank, alpha, dropout)
    return count


def lora_parameters(model):
    return [p for n, p in model.named_parameters() if ".down." in n or ".up." in n]


def trainable_state(model):
    """The weights that the finetune changes (LoRA and the trained heads), to save them without the frozen 600M."""
    names = {n for n, p in model.named_parameters() if p.requires_grad}
    return {n: t.detach().cpu() for n, t in model.state_dict().items() if n in names}


def load_finetune(model, path, targets_default=("qkv", "proj")):
    """Adds the LoRA layers described in the checkpoint to a pretrained WiLoR and loads the finetuned weights."""
    checkpoint = torch.load(path, map_location="cpu")
    lora = checkpoint["lora"]
    add_lora(model.backbone, lora.get("targets", targets_default), lora["rank"], lora["alpha"], 0.0)
    missing, unexpected = model.load_state_dict(checkpoint["weights"], strict=False)
    if unexpected:
        raise ValueError(f"unexpected weights in {path}: {unexpected[:5]}")
    return model
