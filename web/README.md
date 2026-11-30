# `web/` — the engine that runs in a browser

The rules, the encoder and the search of this project, ported to JavaScript so a
page can play against the trained networks with no server behind it. The network
itself is the same file the Python code trains, converted to ONNX by
[`tools/export_onnx.py`](../tools/export_onnx.py) and run by onnxruntime-web.

`index.html` is a board to play on, against any of the six published networks,
with the search running in a worker so the page stays responsive. `parity.html`
checks that it is the same engine: the same positions through PyTorch and through
this page agree to about 1e-6 on the value and on every prior, and never prefer a
different move.

## Tests

Plain ES modules, with no build step: `node --test` runs the tests with nothing
installed. `package.json` holds one line, `"type": "module"`, and declares no
dependencies.

```bash
node --test web/test/*.test.js
```

## What is checked, and against what

Every expected number comes from the other two implementations:

| test | reference |
|---|---|
| `rules.test.js` | the perft counts of `engine_c/perft.cpp` (1, 7, 49, 302, 1469, 7361, 36473, 177532) and the five positions of `tools/rules_crosscheck.py`, one per Italian capture-priority rule |
| `encoder.test.js` | the plane checksums of `engine_c/encoder_parity.cpp`, on hand-built positions and along a deterministic playout |
| `search_parity.test.js` | the visit counts of `mcts.py` itself, through `test/fixtures/search.json` |
| `search.test.js` | behaviour with a uniform evaluator: it must find a move that ends the game, refuse one that loses, and obey a forced capture |
| `notation.test.js` | the game text, against the format `tools/read_games.py` reads |

With a uniform evaluator and no Dirichlet noise, nothing in the search is random:
the tree is a deterministic function of the rules, the PUCT formula, the leaf
batching and the virtual loss, so the two implementations agree on every visit
count. The fixture is regenerated when the search changes:

```bash
python web/test/fixtures/make_fixtures.py
```

`parity.html` has a reference of its own, `test/fixtures/net.json`: what PyTorch
answers on the same positions, written by `make_net_fixture.py`. It is
regenerated when the published network changes:

```bash
python web/test/fixtures/make_net_fixture.py results/learning_curve
```

## The files

```
engine/board.js       squares, pieces, the 32 dark squares
engine/moves.js       move generation and the capture-priority rules
engine/game.js        Position, transitions, outcome, draw rule
engine/encoder.js     the 7 planes, the 256-slot action space, the priors
engine/evaluators.js  what the search asks: uniform, or a network
engine/mcts.js        flat-tree PUCT search with leaf batching
engine/net.js         the ONNX model, run by ONNX Runtime in WebAssembly
app/worker.js         the engine, kept off the page's thread
app/ui.js             the board, the clicks, the conversation with the worker
app/notation.js       squares 1..32 as the FID numbers them, and the game text
                      of results/games/
index.html            the board
networks.html         what each published network is, and what it measured
parity.html           the end-to-end check against PyTorch
models/               the six networks on the board, their manifest, and the one
                      parity.html checks against
vendor/               ONNX Runtime Web, copied in (see vendor/README.md)
```

## Playing

A move is a PATH, not a pair of squares: two capture chains can start with the
same jump, so a click extends a prefix and the move is played the moment the
prefix is a whole legal move. The board shows which pieces can move, where the
current chain can continue, what the last move touched and what it captured.

The opponent is any of the published networks, from the untrained one to run
B's 200-cycle champion, and the thinking budget goes from 50 to 800 simulations.
A finished game can be saved as a text file in the format of
[`results/games/`](../results/games), which `tools/read_games.py` and
`tools/quiet_material.py` read.

## What it costs to play

A move costs about the number of simulations times the cost of one position: on
a desktop browser, single-threaded, a few milliseconds per position, roughly a
second for a move at 400 simulations. `parity.html` prints the cost per position
measured on the machine it runs on. The first call also loads 14 MB of runtime
and 4.5 MB of weights, which the browser then caches.

The check needs a server, because a page opened from the filesystem cannot fetch
a model:

```bash
python -m http.server 8765 --directory web
# then open http://127.0.0.1:8765/parity.html
```

## The Plaz site

The draughts pages of the [Plaz site](https://leonardoplazzogna.github.io/draughts/play/) run a copy of
`engine/`, of `vendor/` and of the networks in `models/`. The selfchecks workflow
checks every network against the size and the sha256 in `models/models.json`.
