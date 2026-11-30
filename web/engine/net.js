/**
 * Running a trained network in the page, through ONNX Runtime Web.
 *
 * The only file that knows the network is ONNX run in WebAssembly: the search
 * asks an evaluator for priors and a value. The runtime is the copy in
 * web/vendor/; the model files are written by tools/export_onnx.py, which
 * checks them against PyTorch.
 */
import { encode, IN_PLANES } from "./encoder.js";
import { NetEvaluator } from "./evaluators.js";

const PLANE_VALUES = IN_PLANES * 64;

let ortPromise = null;

/**
 * The runtime, loaded once: the ES-module build, which a page and a module
 * worker can both import. Paths are resolved against this file, not the page;
 * `wasmPaths` must be absolute, since a relative one is resolved against the
 * runtime's own script.
 */
export function loadRuntime(vendorPath = "../vendor/") {
  if (ortPromise) return ortPromise;
  const base = new URL(vendorPath, import.meta.url);
  ortPromise = import(new URL("ort.wasm.min.mjs", base).href).then((mod) => {
    const ort = mod.default ?? mod;
    ort.env.wasm.wasmPaths = base.href;
    // One thread: more would need cross-origin isolation (SharedArrayBuffer),
    // which GitHub Pages does not provide.
    ort.env.wasm.numThreads = 1;
    ort.env.logLevel = "error";
    return ort;
  });
  return ortPromise;
}

/** Opens a model. `url` is a path like "models/runB-c200.onnx". */
export async function createSession(url, { vendorPath = "../vendor/" } = {}) {
  const ort = await loadRuntime(vendorPath);
  const session = await ort.InferenceSession.create(url, {
    executionProviders: ["wasm"],
    graphOptimizationLevel: "all",
  });
  return { ort, session, url };
}

/** The planes of a batch of positions, laid out as the model expects them. */
export function encodeBatch(positions) {
  const planes = new Float32Array(positions.length * PLANE_VALUES);
  positions.forEach((pos, i) => planes.set(encode(pos), i * PLANE_VALUES));
  return planes;
}

/**
 * A runner for NetEvaluator: planes in, policy and value out.
 *
 * The first call pays for warming up the runtime, so callers that care about
 * the first move should run one throwaway batch while the page is still
 * loading.
 */
export function makeRunner({ ort, session }) {
  return async function run(planes, batch) {
    const input = new ort.Tensor("float32", planes, [batch, IN_PLANES, 8, 8]);
    const out = await session.run({ planes: input });
    return { policy: out.policy.data, value: out.value.data };
  };
}

/** Everything at once: an evaluator the search can use. */
export async function createNetEvaluator(url, opts = {}) {
  const ctx = await createSession(url, opts);
  const evaluator = new NetEvaluator(makeRunner(ctx), encodeBatch);
  return { evaluator, ...ctx };
}
