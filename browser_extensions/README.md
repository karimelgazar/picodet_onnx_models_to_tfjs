
# Chrome extension

An extension version lives in `extension/`. Chrome extensions cannot load remote scripts, so TFJS must be local.

Note: Chrome MV3 blocks `unsafe-eval`, which TFJS uses in its UMD bundle. If Chrome refuses to load the extension due to CSP, use the Firefox extension below.

1. Download TFJS runtime files into `extension/lib/`: `tf.min.js`, `tf-backend-wasm.min.js`, `tfjs-backend-wasm.wasm`.

```bash
cd browser_extensions
npm i @tensorflow/tfjs @tensorflow/tfjs-backend-wasm
cp node_modules/@tensorflow/tfjs/dist/tf.min.js extension/lib/
cp node_modules/@tensorflow/tfjs-backend-wasm/dist/tf-backend-wasm.min.js extension/lib/
cp node_modules/@tensorflow/tfjs-backend-wasm/dist/tfjs-backend-wasm.wasm extension/lib/
rm -rf node_modules package-lock.json package.json
cd ..
```

1. Convert the model to tfjs using the command below
```
```bash
uv run convert_picodet_to_tfjs.py \
  --onnx picodet_onnx_models/picodet_s_416_lcnet_postprocessed.onnx \
  --out browser_extensions/extension/model
```

2. Load the extension: open `chrome://extensions`, enable Developer Mode, then click **Load unpacked** and select the `extension/` folder.
3. Note that this extension on newer versions Chrome as Chrome Manifest V3 blocks unsafe-eval, so the TFJS UMD bundle can’t load there. That’s why the manifest was rejected. I

# Firefox extension

A Firefox-compatible extension lives in `firefox_extension/`.

1. Copy TFJS runtime files into `firefox_extension/lib/`: `tf.min.js`, `tf-backend-wasm.min.js`, `tfjs-backend-wasm.wasm`.

2. Convert the model for Firefox:

```bash
uv run convert_picodet_to_tfjs.py \
  --onnx picodet_onnx_models/picodet_s_416_lcnet_postprocessed.onnx \
  --out browser_extensions/firefox_extension/model
```

3. Load it in Firefox: open `about:debugging#/runtime/this-firefox`, click **Load Temporary Add-on**, and select `firefox_extension/manifest.json`.

# Important Note
The extensions supports only `416x416` models.
If you want to support other input size you will have to change the `416` number in this line `const INPUT_SIZE = 416;` in `page.js` file.

Also I found that using `WebGL` is much faster than `WASM`.
