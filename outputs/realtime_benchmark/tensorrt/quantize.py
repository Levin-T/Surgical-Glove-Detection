"""Post-training quantization of WiLoR's ViT (LoRA merged) with NVIDIA ModelOpt, then ONNX + TensorRT engine.

Why: the full WiLoR engine takes 9.3 ms GPU time for 2 hands and is bound by reading its 1.27 GB of FP16 weights
(about 137 GB/s). FP8 weights halve that. Only the Linear layers of the ViT blocks are quantized (qkv, proj, fc1,
fc2); patch embedding, token decoders, RefineNet and MANO stay FP16.

Calibration: hand crops from the training subjects (subjA, subjB, gloved and bare), never from the subjC test frames.

Run from the project folder on the Jetson:
    PYTHONPATH=$HOME/WiLoR:$HOME/wilor_deps:$PWD:$PWD/outputs/realtime_benchmark/tensorrt/pylib \
        .venv/bin/python outputs/realtime_benchmark/tensorrt/quantize.py [fp8|int8_sq] [n_calibration_frames]
"""
import copy
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(OUT))
CALIB_SESSIONS = ["2026-11-02_subjA_gloved_open", "2026-11-02_subjA_gloved_pinch", "2026-11-02_subjA_bare_open",
                  "2026-11-02_subjB_gloved_tap", "2026-11-02_subjB_bare_instrument", "2026-11-02_subjB_gloved_open"]


def calibration_crops(n_frames):
    """Real WiLoR input crops: detector engine + GPU crop on frames of the training subjects."""
    from bench_trt import ENGINES
    from fast_pipeline import Pipeline, upload, wilor_config
    pipe = Pipeline(ENGINES / "detector.engine", ENGINES / "full_fp16.engine", wilor_config())
    per_folder = max(1, n_frames // (len(CALIB_SESSIONS) * 3))
    crops = []
    for session in CALIB_SESSIONS:
        for cam in ["cam0", "cam1", "cam2"]:
            folder = ROOT / "data" / "raw" / session / cam / "color"
            if not folder.exists():
                continue
            names = sorted(folder.glob("*.png"))
            for name in names[:: max(1, len(names) // per_folder)][:per_folder]:
                image = cv2.imread(str(name))
                hands = pipe.detect(image)
                if hands:
                    sides = list(hands)
                    img, _, _ = pipe.crop_gpu(upload(image), [hands[s] for s in sides], [s == "right" for s in sides])
                    crops.append(img)
    crops = torch.cat(crops)
    print(f"{len(crops)} calibration crops", flush=True)
    del pipe
    return crops


def quant_config(mode):
    import modelopt.torch.quantization as mtq
    base = {"fp8": mtq.FP8_DEFAULT_CFG, "int8_sq": mtq.INT8_SMOOTHQUANT_CFG, "nvfp4": mtq.W4A16_NVFP4_CFG}[mode]  # nvfp4: weight-only, activations stay FP16
    cfg = copy.deepcopy(base)
    quant = cfg["quant_cfg"]
    # quantize only the transformer blocks of the ViT
    for pattern in ["*patch_embed*", "*pose_emb*", "*shape_emb*", "*cam_emb*", "*decpose*", "*decshape*", "*deccam*"]:
        if isinstance(quant, dict):
            quant[pattern] = {"enable": False}
        else:
            quant.append({"quantizer_name": pattern, "enable": False})
    return cfg


def postprocess_nvfp4(onnx_path):
    """The torch export writes TRT_FP4QDQ placeholder nodes that TensorRT cannot parse; ModelOpt's exporter turns
    them into FP4 weights + two-level DequantizeLinear. Returns the path of the processed model."""
    import onnx
    from modelopt.onnx.export.nvfp4_exporter import NVFP4QuantExporter
    model = NVFP4QuantExporter.process_model(onnx.load(str(onnx_path)))
    out = onnx_path.with_name(onnx_path.stem + "_trt.onnx")
    onnx.save(model, str(out), save_as_external_data=True, location=out.name + ".data")
    print("nvfp4 postprocessed", out, flush=True)
    return out


def main():
    import modelopt.torch.quantization as mtq
    from export import FullOnnx, build_engine, export_onnx, load_merged
    mode = sys.argv[1] if len(sys.argv) > 1 else "fp8"
    if mode == "nvfp4_post":  # only redo the ONNX post-processing and the engine build
        from export import build_engine
        path = postprocess_nvfp4(OUT / "engines" / "full_nvfp4" / "full_nvfp4.onnx")
        build_engine(path, OUT / "engines" / "full_nvfp4.engine", ["--stronglyTyped"])
        return
    n_frames = int(sys.argv[2]) if len(sys.argv) > 2 else 128
    engines = OUT / "engines"
    crops = calibration_crops(n_frames)
    cwd = os.getcwd()
    predictor, model = load_merged()
    os.chdir(cwd)
    del predictor.detector

    def forward_loop(backbone):
        with torch.no_grad():
            for i in range(0, len(crops), 8):
                backbone(crops[i:i + 8][:, :, :, 32:-32])

    start = time.time()
    mtq.quantize(model.backbone, quant_config(mode), forward_loop)
    print(f"quantized ({mode}) in {time.time() - start:.0f} s", flush=True)
    mtq.print_quant_summary(model.backbone) if hasattr(mtq, "print_quant_summary") else None
    with torch.no_grad():
        x = crops[:2]
        print("pred_cam check", model({"img": x})["pred_cam"].float().cpu().numpy().round(3).tolist(), flush=True)
    onnx_path = engines / f"full_{mode}" / f"full_{mode}.onnx"
    if mode == "nvfp4":
        # FP4 needs a strongly typed network, so the ONNX itself must be FP16
        onnx_path.parent.mkdir(parents=True, exist_ok=True)
        model = model.half()
        outputs = ["pred_cam", "pred_keypoints_3d"]
        with torch.no_grad():
            torch.onnx.export(FullOnnx(model).eval(), (crops[:2].half(),), str(onnx_path), input_names=["img"],
                              output_names=outputs, opset_version=17, dynamo=False, external_data=True,
                              dynamic_axes={"img": {0: "batch"}, **{o: {0: "batch"} for o in outputs}})
        print("onnx exported", flush=True)
        onnx_path = postprocess_nvfp4(onnx_path)
        extra = ["--stronglyTyped"]
    else:
        export_onnx(FullOnnx(model).eval(), onnx_path, ["pred_cam", "pred_keypoints_3d"])
        extra = ["--fp8"] if mode == "fp8" else ["--int8"]
    del model
    torch.cuda.empty_cache()
    build_engine(onnx_path, engines / f"full_{mode}.engine", extra)


if __name__ == "__main__":
    main()
