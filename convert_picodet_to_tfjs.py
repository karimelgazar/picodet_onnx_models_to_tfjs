#!/usr/bin/env python3
"""Convert PicoDet ONNX to TFJS and defuse HardSwish fused convs.

This script replicates the conversion pipeline:
1) Strip initializers from ONNX inputs
2) Expose pre-NMS outputs (boxes + scores)
3) Make input shapes static
4) Convert to TensorFlow SavedModel via onnx2tf
5) Convert to TFJS GraphModel
6) Rewrite _FusedConv2D+HardSwish into primitive ops for backend compatibility

Requirements (installed in the active environment):
- onnx
- numpy
- onnx2tf (CLI)
- tensorflowjs (CLI)
- tensorflow

Usage:
  python convert_picodet_to_tfjs.py \
    --onnx picodet_s_416_lcnet_postprocessed.onnx \
    --out webapp/model
"""

from __future__ import annotations

import argparse
import base64
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import onnx
from onnx import helper

DEFAULT_SCALE_SHAPE = [1, 2]


def run(cmd: list[str], cwd: Path | None = None) -> None:
    print("+", " ".join(cmd))
    subprocess.run(cmd, check=True, cwd=str(cwd) if cwd else None)


def strip_initializer_inputs(src: Path, dst: Path) -> None:
    model = onnx.load(str(src))
    init_names = {i.name for i in model.graph.initializer}
    keep_inputs = [i for i in model.graph.input if i.name not in init_names]
    model.graph.ClearField("input")
    model.graph.input.extend(keep_inputs)
    onnx.save(model, str(dst))


def set_outputs(src: Path, dst: Path, output_names: list[str]) -> None:
    model = onnx.load(str(src))
    model.graph.ClearField("output")
    for name in output_names:
        vi = helper.ValueInfoProto()
        vi.name = name
        model.graph.output.append(vi)
    onnx.save(model, str(dst))


def parse_shape_overrides(items: list[str]) -> dict[str, list[int]]:
    overrides: dict[str, list[int]] = {}
    for item in items:
        if ":" not in item:
            raise ValueError(f"Invalid --input-shape value: {item}")
        name, dims_str = item.split(":", 1)
        dims = [int(d) for d in dims_str.split(",") if d.strip()]
        overrides[name] = dims
    return overrides


def detect_pre_nms_outputs(model: onnx.ModelProto) -> list[str] | None:
    # PicoDet postprocessed ONNX typically contains a NonMaxSuppression node.
    # Use its first two inputs (boxes, scores) as pre-NMS outputs.
    for node in reversed(model.graph.node):
        if node.op_type == "NonMaxSuppression":
            if len(node.input) >= 2:
                return [node.input[0], node.input[1]]
    return None


def make_inputs_static(src: Path, dst: Path, overrides: dict[str, list[int]]) -> None:
    model = onnx.load(str(src))

    def set_dim(tensor, dims):
        tt = tensor.type.tensor_type
        del tt.shape.dim[:]
        for d in dims:
            dim = tt.shape.dim.add()
            dim.dim_value = int(d)

    for i in model.graph.input:
        if i.name in overrides:
            set_dim(i, overrides[i.name])
            continue

        # Infer dims from existing shape
        tt = i.type.tensor_type
        dims = []
        for idx, d in enumerate(tt.shape.dim):
            val = d.dim_value
            if val > 0:
                dims.append(val)
            else:
                # Dynamic dimension
                if idx == 0:
                    dims.append(1)  # batch -> 1
                else:
                    dims.append(None)

        if any(v is None for v in dims):
            # Special-case scale_factor if present
            if "scale" in i.name and len(dims) == 2:
                dims = DEFAULT_SCALE_SHAPE
            else:
                raise ValueError(
                    f"Input '{i.name}' has dynamic dims. "
                    f"Provide --input-shape {i.name}:dim0,dim1,..."
                )

        set_dim(i, dims)

    # Clear inferred value info to avoid shape conflicts
    model.graph.ClearField("value_info")
    for o in model.graph.output:
        del o.type.tensor_type.shape.dim[:]

    onnx.save(model, str(dst))


def load_scalar_weights(model_dir: Path, manifest) -> dict[str, float]:
    weights = {}
    for group in manifest:
        data = b"".join((model_dir / p).read_bytes() for p in group["paths"])
        offset = 0
        for w in group["weights"]:
            name = w["name"]
            dtype = w["dtype"]
            shape = w["shape"]
            size = int(np.prod(shape)) if shape else 1
            if dtype == "float32":
                dt = np.float32
            elif dtype == "int32":
                dt = np.int32
            elif dtype == "int64":
                dt = np.int64
            else:
                # Unknown dtype; skip safely
                offset += size
                continue

            byte_len = size * np.dtype(dt).itemsize
            raw = data[offset : offset + byte_len]
            offset += byte_len

            if size == 1 and dtype == "float32":
                val = float(np.frombuffer(raw, dtype=dt)[0])
                weights[name] = val
    return weights


def find_const_name(nodes, scalar_weights: dict[str, float], target: float, tol: float = 1e-5) -> str:
    const_nodes = {n["name"] for n in nodes if n.get("op") == "Const"}
    candidates = [name for name, val in scalar_weights.items() if abs(val - target) <= tol]
    for name in candidates:
        if name in const_nodes:
            return name
    raise RuntimeError(f"Could not find Const node for scalar value ~{target}.")


def decode_fused_ops(node) -> list[str]:
    fused = node.get("attr", {}).get("fused_ops", {}).get("list", {}).get("s", [])
    return [base64.b64decode(s).decode("utf-8") for s in fused]


def make_unique(base: str, used: set[str]) -> str:
    if base not in used:
        used.add(base)
        return base
    i = 1
    while f"{base}_{i}" in used:
        i += 1
    name = f"{base}_{i}"
    used.add(name)
    return name


def defuse_fused_hardswish(model_json: Path) -> int:
    model_dir = model_json.parent
    with model_json.open() as f:
        m = json.load(f)

    nodes = m["modelTopology"]["node"]
    scalar_weights = load_scalar_weights(model_dir, m["weightsManifest"])

    const_three = find_const_name(nodes, scalar_weights, 3.0)
    const_one_six = find_const_name(nodes, scalar_weights, 1.0 / 6.0)

    used_names = {n["name"] for n in nodes}
    new_nodes = []
    replaced = 0

    for n in nodes:
        if n.get("op") == "_FusedConv2D":
            fused_ops = decode_fused_ops(n)
            if "_FusedHardSwish" in fused_ops:
                inputs = n.get("input", [])
                if len(inputs) < 3:
                    raise RuntimeError(f"Unexpected inputs for {n['name']}: {inputs}")

                inp, filt, bias = inputs[0], inputs[1], inputs[2]
                attr = n.get("attr", {})
                T = attr.get("T", {"type": "DT_FLOAT"})
                data_format = attr.get("data_format", {"s": "TkhXQw=="})
                strides = attr.get("strides", {"list": {"i": ["1", "1", "1", "1"]}})
                padding = attr.get("padding", {"s": "U0FNRQ=="})
                dilations = attr.get("dilations", {"list": {"i": ["1", "1", "1", "1"]}})
                explicit_paddings = attr.get("explicit_paddings", {"list": {}})

                base = n["name"]
                conv_name = make_unique(base + "/conv", used_names)
                bias_name = make_unique(base + "/bias", used_names)
                add_name = make_unique(base + "/hs_add", used_names)
                relu_name = make_unique(base + "/hs_relu6", used_names)
                mul_name = make_unique(base + "/hs_mul", used_names)
                out_name = base  # preserve original output name

                conv = {
                    "name": conv_name,
                    "op": "Conv2D",
                    "input": [inp, filt],
                    "attr": {
                        "T": T,
                        "data_format": data_format,
                        "strides": strides,
                        "padding": padding,
                        "dilations": dilations,
                        "explicit_paddings": explicit_paddings,
                    },
                }
                bias_add = {
                    "name": bias_name,
                    "op": "BiasAdd",
                    "input": [conv_name, bias],
                    "attr": {
                        "T": T,
                        "data_format": data_format,
                    },
                }
                add3 = {
                    "name": add_name,
                    "op": "AddV2",
                    "input": [bias_name, const_three],
                    "attr": {"T": T},
                }
                relu6 = {
                    "name": relu_name,
                    "op": "Relu6",
                    "input": [add_name],
                    "attr": {"T": T},
                }
                mul = {
                    "name": mul_name,
                    "op": "Mul",
                    "input": [bias_name, relu_name],
                    "attr": {"T": T},
                }
                out = {
                    "name": out_name,
                    "op": "Mul",
                    "input": [mul_name, const_one_six],
                    "attr": {"T": T},
                }

                new_nodes.extend([conv, bias_add, add3, relu6, mul, out])
                replaced += 1
                continue

        new_nodes.append(n)

    m["modelTopology"]["node"] = new_nodes
    with model_json.open("w") as f:
        json.dump(m, f)

    return replaced


def main() -> int:
    parser = argparse.ArgumentParser(description="Convert PicoDet ONNX to TFJS with HardSwish defuse.")
    parser.add_argument("--onnx", required=True, help="Path to input ONNX model")
    parser.add_argument("--out", required=True, help="Output TFJS directory (will be created/overwritten)")
    parser.add_argument("--keep-build", action="store_true", help="Keep intermediate build files")
    parser.add_argument("--work-dir", default=None, help="Optional working directory")
    parser.add_argument(
        "--outputs",
        nargs=2,
        metavar=("BOXES_NAME", "SCORES_NAME"),
        help="Override output tensor names for boxes and scores",
    )
    parser.add_argument(
        "--input-shape",
        action="append",
        default=[],
        help="Override input shape, e.g. --input-shape image:1,3,640,640",
    )

    args = parser.parse_args()

    onnx_path = Path(args.onnx).resolve()
    out_dir = Path(args.out).resolve()

    work_dir = Path(args.work_dir).resolve() if args.work_dir else Path("_build").resolve()

    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    # Step 1: clean ONNX inputs
    clean_onnx = work_dir / "clean.onnx"
    strip_initializer_inputs(onnx_path, clean_onnx)

    # Step 2: output pre-NMS tensors
    clean_model = onnx.load(str(clean_onnx))
    if args.outputs:
        outputs = list(args.outputs)
    else:
        outputs = detect_pre_nms_outputs(clean_model)
        if outputs is None:
            graph_outputs = [o.name for o in clean_model.graph.output]
            if len(graph_outputs) == 2:
                outputs = graph_outputs
            else:
                raise RuntimeError(
                    "Could not auto-detect pre-NMS outputs. "
                    "Please pass --outputs BOXES_NAME SCORES_NAME."
                )

    no_nms = work_dir / "no_nms.onnx"
    set_outputs(clean_onnx, no_nms, outputs)

    # Step 3: static shapes
    static_onnx = work_dir / "no_nms.static.onnx"
    overrides = parse_shape_overrides(args.input_shape)
    make_inputs_static(no_nms, static_onnx, overrides)

    # Step 4: ONNX -> TF SavedModel
    tf_dir = work_dir / "tf_saved_model"
    run(
        [
            "onnx2tf",
            "-i",
            str(static_onnx),
            "-o",
            str(tf_dir),
            "-osd",
        ]
    )

    # Step 5: TF SavedModel -> TFJS
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    run(
        [
            "tensorflowjs_converter",
            "--input_format=tf_saved_model",
            "--output_format=tfjs_graph_model",
            "--signature_name=serving_default",
            "--saved_model_tags=serve",
            str(tf_dir),
            str(out_dir),
        ]
    )

    # Step 6: defuse fused HardSwish for TFJS backends
    model_json = out_dir / "model.json"
    replaced = defuse_fused_hardswish(model_json)
    print(f"Defused {replaced} fused HardSwish convs.")

    if not args.keep_build:
        shutil.rmtree(work_dir)

    print("Done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
