"""Benchmark of the pipeline with TensorRT engines, one variant per process (for clean memory numbers).

Variants:
  torch_fp32      PyTorch FP32 everywhere (accuracy reference only)
  torch_fp16      the PyTorch reference (WiLoR autocast FP16 + YOLO half), as in ../benchmark.py
  trt_backbone    ViT backbone as TensorRT FP16 engine, rest of WiLoR in PyTorch FP16, YOLO PyTorch half
  trt_full        whole WiLoR (backbone + RefineNet + MANO) as one TensorRT FP16 engine, YOLO PyTorch half
  trt_full_yolo   as trt_full, plus the YOLO detector as TensorRT FP16 engine
  trt_lean        as trt_full_yolo, but the PyTorch WiLoR is never loaded (only its config): the memory a pure
                  TensorRT deployment needs, without the freed-but-not-returned PyTorch weights

Same 135 frames, warmup and stage timing as ../benchmark.py (it is imported from there). Memory is measured three
ways, because Thor has unified memory and TensorRT allocations are invisible to torch.cuda.*:
  - torch allocator: torch.cuda.max_memory_allocated / memory_reserved (only PyTorch tensors)
  - CUDA device view: cudaMemGetInfo (total - free), which on Jetson is the system-wide used memory
  - /proc/meminfo MemTotal - MemAvailable (system-wide), sampled every 20 ms in a thread for the peak
All system-wide numbers are given relative to the baseline taken right at process start (before CUDA init).

Run from the project folder on the Jetson:
    PYTHONPATH=$HOME/WiLoR:$HOME/wilor_deps:$PWD:$PWD/outputs/realtime_benchmark/tensorrt/pylib \
        .venv/bin/python outputs/realtime_benchmark/tensorrt/bench_trt.py <variant>
"""
import json
import os
import sys
import threading
import time
from pathlib import Path

import numpy as np


def meminfo_used_gb():
    values = {}
    with open("/proc/meminfo") as f:
        for line in f:
            key, rest = line.split(":", 1)
            values[key] = int(rest.split()[0])
    return (values["MemTotal"] - values["MemAvailable"]) / 1e6


BASELINE = meminfo_used_gb()  # before torch and CUDA are loaded

import torch  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "outputs" / "realtime_benchmark"))
OUT = ROOT / "outputs" / "realtime_benchmark" / "tensorrt"
ENGINES = OUT / "engines"


class Sampler:
    """Samples system-wide used memory every 20 ms to get the peak of a phase."""

    def __init__(self):
        self.peak = 0.0
        self.values = []
        self.running = True
        self.thread = threading.Thread(target=self.loop, daemon=True)
        self.thread.start()

    def loop(self):
        while self.running:
            v = meminfo_used_gb()
            self.values.append(v)
            self.peak = max(self.peak, v)
            time.sleep(0.02)

    def reset(self):
        self.peak = 0.0
        self.values = []

    def stop(self):
        self.running = False
        self.thread.join()


def snapshot(label):
    torch.cuda.synchronize()
    free, total = torch.cuda.mem_get_info()
    row = {"label": label, "system_used_gb": meminfo_used_gb() - BASELINE, "cuda_used_gb": (total - free) / 1e9,
           "torch_allocated_gb": torch.cuda.memory_allocated() / 1e9,
           "torch_reserved_gb": torch.cuda.memory_reserved() / 1e9}
    print("mem", json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)
    return row


class TRTModule:
    """A TensorRT engine called with torch tensors on torch's current CUDA stream."""

    def __init__(self, path):
        import tensorrt as trt
        self.trt = trt
        logger = trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(logger)
        self.engine = self.runtime.deserialize_cuda_engine(Path(path).read_bytes())
        self.context = self.engine.create_execution_context()
        self.inputs, self.outputs = [], []
        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            if self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                self.inputs.append(name)
            else:
                self.outputs.append(name)
        self.device_memory = self.engine.device_memory_size_v2
        self.file_size = Path(path).stat().st_size

    def dtype(self, name):
        return {self.trt.float32: torch.float32, self.trt.float16: torch.float16,
                self.trt.int32: torch.int32, self.trt.int64: torch.int64}[self.engine.get_tensor_dtype(name)]

    def __call__(self, *args):
        for name, x in zip(self.inputs, args):
            x = x.to(self.dtype(name)).contiguous()
            self.context.set_input_shape(name, tuple(x.shape))
            self.context.set_tensor_address(name, x.data_ptr())
        outs = {}
        for name in self.outputs:
            out = torch.empty(tuple(self.context.get_tensor_shape(name)), dtype=self.dtype(name), device="cuda")
            self.context.set_tensor_address(name, out.data_ptr())
            outs[name] = out
        self.keep = args  # inputs must live until the stream has run
        self.context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        return outs


class TRTBackbone(torch.nn.Module):
    """Drop-in for model.backbone: takes the 256x192 crop and returns WiLoR's backbone tuple."""

    def __init__(self, engine):
        super().__init__()
        self.engine = engine

    def forward(self, x):
        # the engine was exported with the 32:-32 cut inside: pad back to 256 wide (the padding is never read)
        img = torch.nn.functional.pad(x, (32, 32))
        o = self.engine(img)
        params = {"global_orient": o["global_orient"], "hand_pose": o["hand_pose"], "betas": o["betas"]}
        feats = {"hand_pose": o["feat_hand_pose"], "betas": o["feat_betas"], "cam": o["feat_cam"]}
        return params, o["pred_cam"], feats, o["img_feat"]


class LeanPredictor:
    """What run_frame needs from the predictor (cfg, detector, model, device, threshold), without loading WiLoR."""

    def __init__(self):
        from wilor.configs import get_config
        from ultralytics import YOLO
        wilor_dir = Path.home() / "WiLoR"
        cwd = os.getcwd()
        os.chdir(wilor_dir)
        cfg = get_config("./pretrained_models/model_config.yaml", update_cachedir=True)
        os.chdir(cwd)
        cfg.defrost()
        cfg.MODEL.BBOX_SHAPE = [192, 256]  # as load_wilor sets it for the ViT backbone
        cfg.freeze()
        self.cfg = cfg
        self.device = "cuda"
        self.min_confidence = 0.1
        self.detector = YOLO(str(ENGINES / "detector.engine"), task="pose")
        self.model = TRTWiLoR(TRTModule(ENGINES / "full_fp16.engine"))


class TRTWiLoR:
    """Drop-in for predictor.model in benchmark.run_frame: returns pred_cam and pred_keypoints_3d."""

    def __init__(self, engine):
        self.engine = engine

    def __call__(self, batch):
        o = self.engine(batch["img"])
        return {"pred_cam": o["pred_cam"], "pred_keypoints_3d": o["pred_keypoints_3d"]}


def merge_lora_inplace(model):
    sys.path.insert(0, str(OUT))
    from export import merge_lora
    return merge_lora(model)


def main():
    import benchmark as bm
    from training.evaluate import Predictor
    variant = sys.argv[1]
    frames = bm.load_frames()
    print(f"{variant}: {len(frames)} frames", flush=True)
    sampler = Sampler()
    mem = {"baseline_system_gb": BASELINE}
    torch.cuda.init()
    mem["cuda_init"] = snapshot("cuda_init")
    holder = {}
    engines = {}

    cwd = os.getcwd()
    if variant == "trt_lean":
        predictor = LeanPredictor()
        engines["full"] = predictor.model.engine
    else:
        predictor = Predictor(0.1, bm.ROOT / "outputs" / "wilor_lora" / "lora_r16" / "best.pt")
    os.chdir(cwd)
    torch.backends.cudnn.benchmark = True
    if variant in ("torch_fp16", "torch_fp32"):
        merge_lora_inplace(predictor.model)  # same math as the engines, and no LoRA branch in the timing
        bm.make_backbone_hooks(predictor.model, holder)
    elif variant == "trt_backbone":
        engines["backbone"] = TRTModule(ENGINES / "backbone_fp16.engine")
        predictor.model.backbone = TRTBackbone(engines["backbone"])
        bm.make_backbone_hooks(predictor.model, holder)
    elif variant == "trt_lean":
        pass
    elif variant in ("trt_full", "trt_full_yolo"):
        engines["full"] = TRTModule(ENGINES / "full_fp16.engine")
        predictor.model = TRTWiLoR(engines["full"])
    else:
        raise ValueError(variant)
    if variant == "trt_full_yolo":
        from ultralytics import YOLO
        detector = YOLO(str(ENGINES / "detector.engine"), task="pose")
        predictor.detector = detector
    import gc
    gc.collect()
    torch.cuda.empty_cache()
    mem["after_load"] = snapshot("after_load")
    mem["engines"] = {k: {"device_memory_gb": e.device_memory / 1e9, "file_gb": e.file_size / 1e9}
                      for k, e in engines.items()}

    dtype, half = (torch.float32, False) if variant == "torch_fp32" else (torch.float16, True)
    timer = bm.Timer()
    holder["timer"] = timer
    for image in frames[:bm.WARMUP]:
        bm.run_frame(predictor, image, timer, dtype, half)
    timer.times = {}
    torch.cuda.reset_peak_memory_stats()
    sampler.reset()
    hands, pixels = [], []
    for image in frames:
        out = bm.run_frame(predictor, image, timer, dtype, half)
        hands.append(out if isinstance(out, int) else out[0])
        pixels.append(None if isinstance(out, int) else out[1].numpy())
    mem["steady"] = snapshot("steady")
    mem["peak_system_used_gb"] = sampler.peak - BASELINE
    mem["median_system_used_gb"] = float(np.median(sampler.values)) - BASELINE
    mem["peak_torch_allocated_gb"] = torch.cuda.max_memory_allocated() / 1e9
    sampler.stop()
    row = bm.summarize(timer, hands)
    row["memory"] = mem
    print(variant, json.dumps({k: (round(v["median"], 1) if isinstance(v, dict) and "median" in v else v)
                               for k, v in row.items() if k != "memory"}), flush=True)
    (OUT / "results").mkdir(exist_ok=True)
    (OUT / "results" / f"{variant}.json").write_text(json.dumps(row, indent=2))
    np.save(OUT / "results" / f"{variant}_pixels.npy", np.array(pixels, dtype=object), allow_pickle=True)


if __name__ == "__main__":
    main()
