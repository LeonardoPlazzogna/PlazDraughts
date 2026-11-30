# `web/vendor/` — ONNX Runtime Web, copied in

Three files taken from the npm package [`onnxruntime-web`](https://www.npmjs.com/package/onnxruntime-web)
**version 1.30.0**, unchanged:

| file | what it is |
|---|---|
| `ort.wasm.min.mjs` | the loader, WebAssembly backend only, in its ES-module build, which both the page and the worker where the search runs can import |
| `ort-wasm-simd-threaded.mjs` | the JavaScript glue the loader pulls in |
| `ort-wasm-simd-threaded.wasm` | the runtime itself, about 14 MB |

The files are served with the page, so nothing is fetched from elsewhere at run
time. The `.wasm` file is the threaded build, which ONNX Runtime also uses when
threads are not available: GitHub Pages does not send the COOP/COEP headers that
`SharedArrayBuffer` needs, so it runs single-threaded here.

## License

ONNX Runtime is MIT licensed, © Microsoft Corporation; see
`LICENSE-onnxruntime.txt` next to these files.

## Updating

Download the package and copy the same three files:

```bash
npm pack onnxruntime-web
tar -xzf onnxruntime-web-*.tgz
cp package/dist/ort.wasm.min.mjs package/dist/ort-wasm-simd-threaded.mjs \
   package/dist/ort-wasm-simd-threaded.wasm web/vendor/
```

Then open `web/parity.html`: it checks the browser stack against the PyTorch
reference.
