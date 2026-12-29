"""Document-setting pilot: a code base in prefill, a held-out function scored after it.

Schedules ("arms") for the same token ids:
  plain        whole prefill in one parallel pass, no recirculation
  cached       each function cached on its own (sees only itself), then the target, no recirculation
  serial       paper's method: every token of prefill and target, one at a time, two passes
  cached+rT    cached functions (plain), then the target with serial recirculation
  block+rT     each function is one parallel recirculation block (later functions read earlier
               functions' recirculated state), then the target with serial recirculation
  block-all    same blocks, and the target is one more block (no serial step anywhere)
  filerec+rT   each function recirculated serially on its own (cacheable per file), then the target serially
  no-context   the target alone (reference)
Every arm runs in 4 orders of the functions. Writes results/pilot.json.
"""
import json, os, random, time
import torch
from recirc import load, Engine
from data import build, SEP

OUT = "results/pilot.json"
ARMS = ["serial-a0", "plain", "cached", "serial", "cached+rT", "block+rT", "block-all", "filerec+rT", "no-context"]


def sync():
    if torch.backends.mps.is_available():
        torch.mps.synchronize()


def orders(n, seed):
    base = list(range(n))
    out = [base, base[::-1]]
    rng = random.Random(seed)
    while len(out) < 4:
        p = base[:]
        rng.shuffle(p)
        if p not in out:
            out.append(p)
    return out


def run_arm(eng, arm, units, T, cfg):
    s, d, a = cfg["src"], cfg["dst"], cfg["alpha"]
    if arm == "serial-a0":
        a = 0.0
    n_ctx = sum(map(len, units))
    cache = eng.cache(n_ctx + len(T))
    c0 = dict(eng.counter); sync(); t0 = time.time()
    if arm == "plain":
        eng.plain([t for u in units for t in u], cache)
    elif arm in ("cached", "cached+rT"):
        for u in units:  # each function sees only itself, at its final position
            eng.plain(u, cache, lo=cache.n)
    elif arm in ("serial", "serial-a0"):
        eng.recirc_blocks([t for u in units for t in u], cache, 1, s, d, a)
    elif arm in ("block+rT", "block-all"):
        for u in units:  # one parallel block per function; later ones read earlier recirculated state
            eng.recirc_block(u, cache, s, d, a)
    elif arm == "filerec+rT":
        for u in units:  # each function recirculated serially on its own
            eng.recirc_blocks(u, cache, 1, s, d, a, lo=cache.n)
    sync(); t1 = time.time(); c1 = dict(eng.counter)
    if arm in ("plain", "cached", "no-context"):
        loss = eng.plain(T, cache, score=True)
    elif arm == "block-all":
        loss = eng.recirc_blocks(T, cache, len(T), s, d, a, score=True)
    else:
        loss = eng.recirc_blocks(T, cache, 1, s, d, a, score=True)
    sync(); t2 = time.time(); c2 = dict(eng.counter)
    return {
        "loss": loss.mean().item(),
        "ctx_seconds": t1 - t0, "target_seconds": t2 - t1,
        "ctx_serial_steps": c1["serial_steps"] - c0["serial_steps"],
        "ctx_token_layers": c1["token_layer_steps"] - c0["token_layer_steps"],
        "target_serial_steps": c2["serial_steps"] - c1["serial_steps"],
        "target_token_layers": c2["token_layer_steps"] - c1["token_layer_steps"],
    }


def main():
    cfg = json.load(open("results/sweep.json"))["best"]
    if os.environ.get("ALPHA"):
        cfg["alpha"] = float(os.environ["ALPHA"])
    tok, model = load()
    eng = Engine(model)
    bases = build(tok, n_bases=int(os.environ.get("N_BASES", 8)))
    res = json.load(open(OUT)) if os.path.exists(OUT) else {"config": cfg, "rows": []}
    assert res["config"] == cfg, "config changed; move the old results away first"
    done = {(r["module"], r["order_id"], r["arm"]) for r in res["rows"]}
    with torch.no_grad():
        # warm up kernels so the first timed arm is not penalized
        w = tok("x = 1\n")["input_ids"]
        eng.plain(w, eng.cache(16))
        eng.recirc_blocks(w, eng.cache(16), 1, cfg["src"], cfg["dst"], cfg["alpha"])
        for b in bases:
            unit_ids = [tok(b["unit_src"][u] + SEP)["input_ids"] for u in b["units"]]
            T = tok(b["target_src"])["input_ids"]
            for oi, perm in enumerate(orders(len(unit_ids), b["module"])):
                units = [unit_ids[i] for i in perm]
                for arm in ARMS:
                    if arm == "no-context":
                        units_run = []
                    else:
                        units_run = units
                    if (b["module"], oi, arm) in done or (arm in ("no-context", "serial-a0") and oi > 0):
                        continue
                    r = run_arm(eng, arm, units_run, T, cfg)
                    r.update({"module": b["module"], "target": b["target"], "order_id": oi,
                              "order": [b["units"][i] for i in perm], "arm": arm,
                              "ctx_tokens": sum(map(len, units)), "target_tokens": len(T)})
                    res["rows"].append(r)
                    json.dump(res, open(OUT, "w"), indent=1)
                    print(b["module"], oi, arm, round(r["loss"], 4),
                          round(r["ctx_seconds"] + r["target_seconds"], 2), flush=True)
    print("done", len(res["rows"]))
    print("mps driver memory GB", round(torch.mps.driver_allocated_memory() / 1e9, 2))


if __name__ == "__main__":
    main()
