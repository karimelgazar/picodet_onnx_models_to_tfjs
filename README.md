# PicoDet ONNX ➡️ TFJS

This repo contains a reproducible conversion pipeline and a small webapp demo and browser extensions.

## What this does

- Converts a [PicoDet ONNX model](https://github.com/PaddlePaddle/PaddleDetection/blob/release/2.8.1/configs/picodet/README_en.md#deployment) to a TFJS GraphModel
- Rewrites fused HardSwish convs into primitive ops so TFJS WASM/CPU backends can run the model
- Provides a simple demo webapp that loads the model in the browser


## Convert the model

1. Install uv from [here](https://docs.astral.sh/uv/getting-started/installation/)
2. Convert ONNX to TFJS
```bash
uv run convert_picodet_to_tfjs.py \
  --onnx picodet_onnx_models/picodet_s_416_lcnet_postprocessed.onnx \
  --out ./model
```
3. Copy and Replace `model/` folder in `webapp/`, `browser_extensions/extension/` or `browser_extensions/firefox_extension/` to use the new converted model
```bash
cp -rf model/ webapp/
cp -rf model/ browser_extensions/extension/
cp -rf model/ browser_extensions/firefox_extension/
```

## Run the demo

```bash
uv run python -m http.server 8000
```

Open http://0.0.0.0:8000/web/webapp/ and upload an image.

The UI displays the inference time above the image.

## Notes

- I found that using `WebGL` is much faster than `WASM`.
- The script exposes pre-NMS outputs (`tmp_17`, `concat_4.tmp_0`) and runs NMS in the browser.
- The python script `convert_picodet_to_tfjs.py` accepts any onnx model and auto detect the input shape.
- BUT the webapp and extensions expect `image` input shape `[1, 416, 416, 3]` and `scale_factor` shape `[1, 2]`.
- HardSwish is implemented as `x * relu6(x + 3) / 6` to avoid unsupported fused kernels.
- The speed I got using the tfjs model version from `picodet_onnx_models/picodet_s_416_lcnet_postprocessed.onnx` was around **15ms to 20ms.**