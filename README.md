# Recirculation with a code base in prefill

A small pilot that tries recirculation (Mozer, Siddiqui, Sawyer, Sanyal and Liu, "Recirculation", arXiv:2608.17981) in a document setting: a few functions of a code base sit in prefill, and we score next-token loss on a held-out function that calls them. Recirculation is their method; this repo is an independent re-implementation on a small model.

The 1-page write-up is [note/note.pdf](note/note.pdf).

## Question

Recirculation needs serial prefill. If a code base is in prefill, can we

- cache each function on its own and recirculate only the new text,
- or recirculate one function at a time as a parallel block,

and does the order of the functions change the result?

## Setup

- Model - Qwen3-0.6B. The 28 layers run in float32, the shared embedding and output matrix stay in their stored bfloat16. In bfloat16 throughout, serial and parallel prefill differed by about 0.03 nats on a short text, which is the size of the effects here.
- Recirculation, our reading of the paper's Section 2 - each token is read twice. Pass 1 gives the prediction. In pass 2 the residual stream after layer `dst` becomes `z_dst + alpha * f(z_src)`, where `f` rescales `z_src` to the norm of `z_dst`, and layers `dst` and up run again. The keys and values from pass 2 are what later tokens attend to. Blockwise runs the same two passes on K tokens at once; K = 1 is the serial method.
- Settings - a sweep of 9 settings on three standard library modules that are not in the test set picked `src = 10`, `dst = 4`, `alpha = 0.15` (`results/sweep.json`).
- Data - 8 code bases built from Python 3.14 standard library modules (`data.py`). Each has a held-out function that calls at least two other functions of the module, and 4 context functions (its callees plus other functions). On average 445 context tokens and 154 held-out tokens.
- Orders - every schedule runs with 4 orders of the context functions (as written, reversed, 2 shuffles).

## Schedules

| Name in results | Context | Held-out function |
|---|---|---|
| `plain` | one parallel pass | normal |
| `cached` | each function on its own (it sees only itself), at its final position | normal |
| `cached+rT` | as `cached` | serial recirculation |
| `serial` | serial recirculation | serial recirculation |
| `block+rT` | one recirculation block per function | serial recirculation |
| `block-all` | one recirculation block per function | one recirculation block |
| `filerec+rT` | each function recirculated serially on its own | serial recirculation |
| `no-context` | none | normal |

## Results (pilot)

Mean over 8 code bases and 4 orders, from `results/summary.json`. Plain prefill loss on the held-out function is 1.64 nats per token.

| Schedule | Loss minus plain (nats per token) | Code bases better than plain | Sequential forward calls at question time |
|---|---|---|---|
| `cached` | +0.108 | 0 of 8 | 1 |
| `cached+rT` | +0.117 | 0 of 8 | 308 |
| `filerec+rT` | +0.115 | 0 of 8 | 308 |
| `serial` | +0.002 | 3 of 8 | 1198 |
| `block+rT` | +0.002 | 3 of 8 | 316 |
| `block-all` | -0.007 | 8 of 8 | 10 |
| `no-context` | +0.576 | 0 of 8 | 1 |

![pilot figure](figures/pilot.png)

What we saw

- Functions need to see each other. Caching each one alone cost 0.108 nats per token, and recirculating the new function did not win it back.
- The blockwise schedule with the held-out function as one block gave a small gain (0.007 nats per token, about 0.4% of the loss) on all 8 code bases and in 26 of 32 code base and order pairs, at 10 sequential calls.
- Recirculating the held-out function token by token removed that gain. Full serial recirculation gave no gain on this model (+0.002).
- Order mattered about as much with or without recirculation: the held-out loss moved by 0.057 nats over 4 orders with plain prefill and 0.055 with `block-all`.

Limits - one 0.6B model, 8 code bases, settings tuned for the serial method on 300-token texts, loss as the only quality measure, and no adaptive variant.

## Run it

Needs Python 3.10 or newer, `torch` and `transformers`, and an Apple GPU (MPS); about 3 GB of memory.

    python3 tests/test_engine.py     # parity with the library forward, alpha = 0 checks
    SWEEP_TOKENS=300 python3 sweep.py
    python3 run_pilot.py             # about 40 minutes on a laptop
    python3 analyze.py

The code bases are built from the standard library of the Python that runs `data.py`, so a different Python version gives slightly different functions.

## Files

- `recirc.py` - the forward pass, cache and schedules
- `data.py` - builds the code bases
- `sweep.py`, `run_pilot.py`, `analyze.py` - the runs and the summary
- `results/` - raw per-run numbers (`pilot.json`, `sweep.json`) and `summary.json`
- `note/` - the 1-page write-up

License - MIT.

Made by Aarush Kandukoori
