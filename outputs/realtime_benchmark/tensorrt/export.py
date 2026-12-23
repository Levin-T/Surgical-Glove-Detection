"""Exports WiLoR (LoRA r16 merged into the weights) and the YOLO hand detector for TensorRT.

Steps:
  1. merge the LoRA update into the base Linear weights (W + alpha/rank * B A) and check that the merged model gives
     the same output as the LoRA model
  2. ONNX export (FP32 weights) of (a) the ViT backbone only and (b) the full WiLoR forward (backbone + RefineNet +
     MANO) with a dynamic batch of 1..4 hands
  3. TensorRT FP16 engines with trtexec (logs next to the engines)
  4. YOLO detector -> TensorRT FP16 engine via ultralytics, fixed 384x640 input (the letterbox size PyTorch uses for
     1280x720 frames)

Run from the project folder on the Jetson:
    PYTHONPATH=$HOME/WiLoR:$HOME/wilor_deps:$PWD:$PWD/outputs/realtime_benchmark/tensorrt/pylib \
        .venv/bin/python outputs/realtime_benchmark/tensorrt/export.py [backbone|full|yolo ...]
"""
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "outputs" / "realtime_benchmark" / "tensorrt"
ENGINES = OUT / "engines"
TRTEXEC = "/usr/src/tensorrt/bin/trtexec"
FINETUNE = ROOT / "outputs" / "wilor_lora" / "lora_r16" / "best.pt"
MAX_HANDS = 4


def merge_lora(module):
    """Replaces every LoRALinear below module by a plain nn.Linear with W + scale * up @ down. Returns how many."""
    from training.lora import LoRALinear
    count = 0
    for name, child in list(module.named_children()):
        if isinstance(child, LoRALinear):
            base = child.base
            with torch.no_grad():
                delta = (child.up.weight.float() @ child.down.weight.float()) * child.scale
                base.weight.copy_((base.weight.float() + delta).to(base.weight.dtype))
            setattr(module, name, base)
            count += 1
        else:
            count += merge_lora(child)
    return count


def load_merged():
    """The finetuned WiLoR with LoRA merged, on the GPU in FP32, plus the predictor (for the detector and cfg)."""
    from training.evaluate import Predictor
    predictor = Predictor(0.1, FINETUNE)
    model = predictor.model.eval()
    x = torch.randn(2, 3, 256, 256, device="cuda")
    with torch.no_grad():
        before = model({"img": x})
        n = merge_lora(model)
        after = model({"img": x})
    diff = (before["pred_keypoints_3d"] - after["pred_keypoints_3d"]).abs().max().item()
    print(f"merged {n} LoRA layers, max 3D keypoint change {diff * 1000:.4f} mm", flush=True)
    return predictor, model


class BackboneOnnx(nn.Module):
    """The ViT backbone as WiLoR calls it (the 256x256 crop cut to 256x192), with flat tensor outputs."""

    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone

    def forward(self, img):
        params, cam, feats, img_feat = self.backbone(img[:, :, :, 32:-32])
        return (params["global_orient"], params["hand_pose"], params["betas"], cam,
                feats["hand_pose"], feats["betas"], feats["cam"], img_feat)


BACKBONE_OUTPUTS = ["global_orient", "hand_pose", "betas", "pred_cam", "feat_hand_pose", "feat_betas", "feat_cam",
                    "img_feat"]


class FullOnnx(nn.Module):
    """The whole WiLoR forward, returning only what the pipeline uses: pred_cam and the 21 3D keypoints."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, img):
        out = self.model({"img": img})
        return out["pred_cam"], out["pred_keypoints_3d"]


def cross_last(a, b, dim=-1):
    """torch.cross written out on the last axis: the ONNX exporter fails on torch.cross without dim (it lowers it
    to roll with dim=None). WiLoR's rot6d_to_rotmat calls it on (N, 3) tensors, so dim=-1 is the intended axis."""
    a0, a1, a2 = a.unbind(-1)
    b0, b1, b2 = b.unbind(-1)
    return torch.stack([a1 * b2 - a2 * b1, a2 * b0 - a0 * b2, a0 * b1 - a1 * b0], dim=-1)


torch.cross = cross_last  # export only: this script never runs inference with the original


def export_onnx(module, path, outputs):
    path.parent.mkdir(parents=True, exist_ok=True)
    x = torch.randn(2, 3, 256, 256, device="cuda")
    start = time.time()
    with torch.no_grad():
        torch.onnx.export(module, (x,), str(path), input_names=["img"], output_names=outputs, opset_version=17,
                          dynamic_axes={"img": {0: "batch"}, **{o: {0: "batch"} for o in outputs}}, dynamo=False,
                          external_data=True)
    print(f"onnx {path.name} in {time.time() - start:.0f} s", flush=True)
    import onnx
    onnx.checker.check_model(str(path))  # path form: works with external data


def build_engine(onnx_path, engine_path, extra=()):
    cmd = [TRTEXEC, f"--onnx={onnx_path}", f"--saveEngine={engine_path}", "--fp16",
           "--minShapes=img:1x3x256x256", "--optShapes=img:2x3x256x256", f"--maxShapes=img:{MAX_HANDS}x3x256x256",
           "--memPoolSize=workspace:4096", "--skipInference", *extra]
    if "--stronglyTyped" in extra:
        cmd.remove("--fp16")  # strongly typed: precisions come from the ONNX, builder flags are not allowed
    log = engine_path.with_suffix(".log")
    start = time.time()
    with open(log, "w") as f:
        f.write(" ".join(cmd) + "\n")
        f.flush()
        code = subprocess.call(cmd, stdout=f, stderr=subprocess.STDOUT)
    print(f"trtexec {engine_path.name}: exit {code} in {time.time() - start:.0f} s (log {log.name})", flush=True)
    if code != 0:
        raise RuntimeError(f"trtexec failed for {onnx_path}, see {log}")


def export_yolo(predictor):
    """YOLO detector: ONNX via ultralytics, engine via trtexec, then ultralytics' metadata header in front of it.

    The input is fixed to 288x512: the model was trained with imgsz 512, and PyTorch letterboxes a 1280x720 frame
    to 288x512 (a first attempt at 384x640 gave visibly smaller boxes and 1.8 px / p95 235 px keypoint deviation).
    Ultralytics' own format="engine" is not used because it insists on pip-installing tensorrt-cu13>=10.15 into the
    venv (the system has 10.13; engines must be built and run with the same version).
    """
    import json
    import onnx
    from ultralytics import YOLO
    work = ENGINES / "detector.pt"
    shutil.copy(ROOT / "models" / "detector.pt", work)  # ultralytics writes next to the .pt: keep it out of models/
    onnx_path = Path(YOLO(str(work)).export(format="onnx", imgsz=(288, 512), batch=1, simplify=True))
    raw = ENGINES / "detector_raw.engine"
    cmd = [TRTEXEC, f"--onnx={onnx_path}", f"--saveEngine={raw}", "--fp16", "--memPoolSize=workspace:4096",
           "--skipInference"]
    start = time.time()
    with open(ENGINES / "detector_fp16.log", "w") as f:
        code = subprocess.call(cmd, stdout=f, stderr=subprocess.STDOUT)
    print(f"trtexec detector: exit {code} in {time.time() - start:.0f} s", flush=True)
    if code != 0:
        raise RuntimeError("trtexec failed for the detector, see engines/detector_fp16.log")
    meta = {p.key: p.value for p in onnx.load(str(onnx_path), load_external_data=False).metadata_props}
    import ast
    for key in ("imgsz", "names", "stride", "batch", "kpt_shape"):
        if key in meta:
            meta[key] = ast.literal_eval(meta[key])
    meta["half"] = True
    header = json.dumps(meta).encode()
    (ENGINES / "detector.engine").write_bytes(len(header).to_bytes(4, "little", signed=True) + header + raw.read_bytes())
    print("yolo engine written, imgsz", meta.get("imgsz"), flush=True)


def main():
    targets = sys.argv[1:] or ["backbone", "full", "yolo"]
    ENGINES.mkdir(parents=True, exist_ok=True)
    cwd = os.getcwd()
    predictor, model = load_merged()
    os.chdir(cwd)
    if "backbone" in targets:
        export_onnx(BackboneOnnx(model.backbone).eval(), ENGINES / "backbone" / "backbone.onnx", BACKBONE_OUTPUTS)
    if "full" in targets:
        export_onnx(FullOnnx(model).eval(), ENGINES / "full" / "full.onnx", ["pred_cam", "pred_keypoints_3d"])
    del model, predictor.model
    torch.cuda.empty_cache()
    if "backbone" in targets:
        build_engine(ENGINES / "backbone" / "backbone.onnx", ENGINES / "backbone_fp16.engine")
    if "full" in targets:
        build_engine(ENGINES / "full" / "full.onnx", ENGINES / "full_fp16.engine")
    if "yolo" in targets:
        export_yolo(predictor)


if __name__ == "__main__":
    main()
