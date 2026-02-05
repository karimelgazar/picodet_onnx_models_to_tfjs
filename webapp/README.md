# Setup

1. Convert the model for Firefox:

```bash
uv run convert_picodet_to_tfjs.py \
  --onnx picodet_onnx_models/picodet_s_416_lcnet_postprocessed.onnx \
  --out webapp/model
```

2. Launch the webapp
```bash
uv run python -m http.server 8000
```
3. Try the app
You can try the app via this link http://0.0.0.0:8000/web/webapp/ and upload an image.
I found that using `WebGL` is much faster than `WASM`.


# Important Note
- The webapp supports only `416x416` models. If you want to support other input size you will have to change the `416` number in this line `const INPUT_SIZE = 416;` in `page.js` file.

- Also I found that using `WebGL` is much faster than `WASM`.
- The speed I got using the tfjs model version from `picodet_onnx_models/picodet_s_416_lcnet_postprocessed.onnx` was around 15ms to 20ms