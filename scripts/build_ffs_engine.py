#!/usr/bin/env python3
"""Fast-FoundationStereo ONNX -> fp16 TensorRT engine for ess_depth_node (depth_backend: ffs).

TensorRT 11 runs the types the ONNX states and has no --fp16, so the ONNX is converted first with NVIDIA AutoCast:
  python3 -m venv --system-site-packages ~/ac_venv && ~/ac_venv/bin/pip install nvidia-modelopt lief polygraphy onnx-graphsurgeon
  ~/ac_venv/bin/python build_ffs_engine.py MODEL.onnx OUT.engine --pair LEFT.png RIGHT.png [trtexec options]

MODEL.onnx has a fixed input size: Fast-FoundationStereo/scripts/make_single_onnx.py --height 384 --width 640 --batch 1.
Batch 1 is enough: a batch of 3 takes three times as long, and the node runs its cameras one after the other.
Needs about 25 GB of memory for a few minutes. An engine only loads in the TensorRT version that built it.
"""
import argparse
import os
import subprocess
import tempfile

import cv2
import numpy as np
import onnx
import onnxruntime as ort
from modelopt.onnx.autocast import convert_to_mixed_precision
from onnx import numpy_helper

FP16_TINY = 6.1e-5  # smallest normal fp16


def raise_floors(model):
    """Floors against 0/0 (1e-12) become 0 in fp16, and the image border NaN. Feature lengths are far above 1e-4."""
    tensors = list(model.graph.initializer)
    tensors += [a.t for n in model.graph.node if n.op_type == "Constant" for a in n.attribute if a.name == "value"]
    for t in tensors:
        if t.data_type == onnx.TensorProto.FLOAT:
            v = numpy_helper.to_array(t)
            if v.size == 1 and 0 < abs(v.item()) < FP16_TINY:
                t.CopyFrom(numpy_helper.from_array(np.full(v.shape, 1e-4, np.float32), t.name))


def load_input(path, b, h, w):
    gray = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    assert gray is not None, f"cannot read {path}"
    g = cv2.resize(gray, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    # The same normalization as ffs_depth_backend.cpp.
    x = np.stack([(g - m) / s for m, s in zip((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])
    return np.repeat(x[None], b, 0).astype(np.float32)


def disparity(path, inputs):
    opt = ort.SessionOptions()
    opt.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL  # fused layers have no fp16 CPU version
    return ort.InferenceSession(path, opt, providers=["CPUExecutionProvider"]).run(None, inputs)[0]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("onnx")
    p.add_argument("engine")
    p.add_argument("--pair", nargs=2, required=True, help="a rectified stereo pair, for value ranges and the check")
    args, trtexec_options = p.parse_known_args()

    model = onnx.load(args.onnx)
    b, _, h, w = (d.dim_value for d in model.graph.input[0].type.tensor_type.shape.dim)
    assert min(b, h, w) > 0, "the ONNX needs a fixed input size"
    inputs = {n: load_input(f, b, h, w) for n, f in zip(("left_image", "right_image"), args.pair)}
    raise_floors(model)
    with tempfile.TemporaryDirectory() as tmp:
        floors, calib, fp16 = (os.path.join(tmp, f) for f in ("floors.onnx", "calib.npz", "fp16.onnx"))
        onnx.save(model, floors)
        np.savez(calib, **inputs)
        onnx.save(convert_to_mixed_precision(floors, calibration_data=calib, keep_io_types=True), fp16)
        err = np.abs(disparity(fp16, inputs) - disparity(args.onnx, inputs))
        median, p99 = np.percentile(err, (50, 99))
        print(f"fp16 against fp32 disparity: median {median:.3f} px, 99 % within {p99:.3f} px", flush=True)
        if not (median < 0.1 and p99 < 1.0):  # NaN fails too
            raise SystemExit("the fp16 model is wrong, no engine built")
        subprocess.run(
            ["trtexec", f"--onnx={fp16}", f"--saveEngine={args.engine}", "--skipInference", *trtexec_options],
            check=True)


if __name__ == "__main__":
    main()
