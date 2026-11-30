// Reference outputs for the parity test: 300 positions from seeded random play,
// run through the browser engine of web/ (game.js, net.js: ONNX Runtime Web on
// the same runB-c200.onnx) in headless Chrome. One line per position:
//   turn noProgress board[64] value logits[256]
//   python -m http.server 8765 --directory ../web
//   node tests/reference.mjs http://127.0.0.1:8765 tests/data/reference.txt
import { spawn } from "node:child_process";
import { mkdtempSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
const [base, out] = process.argv.slice(2);
const port = 9361;
const proc = spawn("C:/Program Files/Google/Chrome/Application/chrome.exe", ["--headless=new", `--remote-debugging-port=${port}`,
  `--user-data-dir=${mkdtempSync(path.join(tmpdir(), "ref-"))}`, "about:blank"], { stdio: "ignore" });
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
let t; for (let i = 0; i < 50; i++) { try { t = await (await fetch(`http://127.0.0.1:${port}/json`)).json(); if (t.length) break; } catch {} await sleep(200); }
const ws = new WebSocket(t.find((x) => x.type === "page").webSocketDebuggerUrl); await new Promise((r) => ws.addEventListener("open", r));
let id = 0; const p = new Map();
ws.addEventListener("message", (e) => { const m = JSON.parse(e.data); if (m.id && p.has(m.id)) { p.get(m.id)(m); p.delete(m.id); } });
const send = (method, params = {}) => new Promise((r) => { const k = ++id; p.set(k, r); ws.send(JSON.stringify({ id: k, method, params })); });
await send("Page.enable");
await send("Page.navigate", { url: `${base}/index.html` }); await sleep(2500);
const expr = `(async () => {
  const E = "/engine/";
  const { Position } = await import(E + "game.js");
  const { createSession, makeRunner, encodeBatch } = await import(E + "net.js");
  const ctx = await createSession("/models/runB-c200.onnx", { vendorPath: "/vendor/" });
  const run = makeRunner(ctx);
  let seed = 12345; const rnd = () => (seed = (seed * 1103515245 + 12345) % 2147483648) / 2147483648;
  const positions = []; let pos = new Position();
  while (positions.length < 300) {
    if (pos.isTerminal()) { pos = new Position(); continue; }
    positions.push(pos);
    const moves = pos.legalMoves();
    pos = pos.play(moves[Math.floor(rnd() * moves.length)]);
  }
  const lines = [];
  for (const q of positions) {
    const r = await run(encodeBatch([q]), 1);
    lines.push([q.turn, q.noProgress, ...Array.from(q.board), r.value[0], ...Array.from(r.policy)].join(" "));
  }
  return lines.join(String.fromCharCode(10));
})()`;
const r = await send("Runtime.evaluate", { expression: expr, returnByValue: true, awaitPromise: true });
if (r.result.exceptionDetails) { console.error(JSON.stringify(r.result.exceptionDetails).slice(0, 800)); process.exit(1); }
writeFileSync(out, r.result.result.value + "\n");
console.log("written", out, r.result.result.value.split("\n").length, "positions");
ws.close(); proc.kill();
