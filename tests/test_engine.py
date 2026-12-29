"""Checks that the hand-written forward matches the library model, and that the
schedules agree where they should. Run: python3 tests/test_engine.py (needs the model)."""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from recirc import load, Engine, nll

TEXT = "def add(a, b):\n    return a + b\n\n\ndef twice(x):\n    return add(x, x)\n"
_tok = _model = None


def setup():
    global _tok, _model
    if _model is None:
        _tok, _model = load()
    return _tok, _model, Engine(_model)


def test_matches_library():
    """Same weights, all bfloat16: the hand-written forward against the library forward."""
    import gc
    tok, model = load(mixed=False)
    eng = Engine(model)
    ids = tok(TEXT)["input_ids"]
    with torch.no_grad():
        ref = model(torch.tensor([ids], device=eng.dev)).logits.float()
        mine = eng.plain(ids, eng.cache(64), score=True)
    a = nll(ref[:, :-1], ids[1:]).mean().item()
    del model, eng, ref
    gc.collect(); torch.mps.empty_cache()
    assert abs(a - mine.mean().item()) < 0.02, (a, mine.mean().item())


def test_serial_alpha0_equals_parallel():
    tok, model, eng = setup()
    ids = tok(TEXT)["input_ids"]
    with torch.no_grad():
        par = eng.plain(ids, eng.cache(64), score=True)
        ser = eng.recirc_blocks(ids, eng.cache(64), 1, 10, 4, 0.0, score=True)
        blk = eng.recirc_blocks(ids, eng.cache(64), 5, 10, 4, 0.0, score=True)
    assert (par - ser).abs().max().item() < 0.002, (par - ser).abs().max().item()
    assert (par - blk).abs().max().item() < 0.002


def test_recirculation_changes_later_tokens_only():
    tok, model, eng = setup()
    ids = tok(TEXT)["input_ids"]
    with torch.no_grad():
        par = eng.plain(ids, eng.cache(64), score=True)
        rec = eng.recirc_blocks(ids, eng.cache(64), 1, 10, 4, 0.09, score=True)
        one = eng.recirc_blocks(ids, eng.cache(64), len(ids), 10, 4, 0.09, score=True)
    # first prediction has no earlier recirculated state to read
    assert abs(par[0] - rec[0]).item() < 0.002
    assert (par[1:] - rec[1:]).abs().max().item() > 0.01
    # one block holding everything: pass 1 never sees recirculated state, so it equals plain
    assert (par - one).abs().max().item() < 0.002


def test_isolated_window_equals_fresh_read():
    """A function read with lo = its first slot gives the same losses as reading it alone,
    up to the position shift (RoPE is relative, so attention scores match)."""
    tok, model, eng = setup()
    a = tok("x = 1\n\n\n")["input_ids"]
    b = tok(TEXT)["input_ids"]
    with torch.no_grad():
        c = eng.cache(128)
        eng.plain(a, c)
        iso = eng.plain(b, c, lo=len(a), score=True)
        fresh = eng.plain(b, eng.cache(128), score=True)
    assert (iso - fresh).abs().max().item() < 0.01, (iso - fresh).abs().max().item()


if __name__ == "__main__":
    t = time.time(); test_matches_library(); print("library parity ok (bfloat16)")
    setup(); print("load seconds", round(time.time() - t, 1)); t = time.time()
    t1 = time.time(); test_serial_alpha0_equals_parallel(); print("serial and blockwise alpha=0 == parallel ok", round(time.time() - t1, 2), "s")
    test_recirculation_changes_later_tokens_only(); print("recirculation changes later tokens ok")
    test_isolated_window_equals_fresh_read(); print("isolated window ok")
    ids = _tok("def f(x):\n    return x\n" * 40)["input_ids"][:300]
    eng = Engine(_model)
    with torch.no_grad():
        t1 = time.time(); eng.recirc_blocks(ids, eng.cache(400), 1, 10, 4, 0.09, score=True); torch.mps.synchronize()
    print("serial recirculation seconds per token", round((time.time() - t1) / len(ids), 4))
    print("mps driver memory GB", round(torch.mps.driver_allocated_memory() / 1e9, 2))
    print("seconds", round(time.time() - t, 1))
