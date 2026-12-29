"""Pick a layer pair and mixing weight for Qwen3-0.6B on held-out code text (serial recirculation).
Writes results/sweep.json. The tuning modules are never used in the pilot."""
import json, os, sys, time
import torch
from recirc import load, Engine
from data import tuning_texts

CONFIGS = [(s, d, a) for (s, d) in [(10, 4), (12, 6), (15, 8)] for a in (0.05, 0.09, 0.15)]
OUT = "results/sweep.json"


def main(n_tokens=int(os.environ.get("SWEEP_TOKENS", 400))):
    torch.manual_seed(0)
    tok, model = load()
    eng = Engine(model)
    texts = tuning_texts(tok, n_tokens)
    res = json.load(open(OUT)) if os.path.exists(OUT) else {"n_tokens": n_tokens, "rows": []}
    done = {(r["src"], r["dst"], r["alpha"]) for r in res["rows"]}
    with torch.no_grad():
        if "plain" not in res:
            res["plain"], res["serial_alpha0"] = {}, {}
            for t in texts:
                ids = t["ids"]
                res["plain"][t["module"]] = eng.plain(ids, eng.cache(len(ids)), score=True).mean().item()
                res["serial_alpha0"][t["module"]] = eng.recirc_blocks(ids, eng.cache(len(ids)), 1, 10, 4, 0.0, score=True).mean().item()
            json.dump(res, open(OUT, "w"), indent=1)
            print("plain", res["plain"], "serial alpha0", res["serial_alpha0"], flush=True)
        for (s, d, a) in CONFIGS:
            if (s, d, a) in done:
                continue
            t0 = time.time()
            row = {"src": s, "dst": d, "alpha": a, "loss": {}}
            for t in texts:
                ids = t["ids"]
                row["loss"][t["module"]] = eng.recirc_blocks(ids, eng.cache(len(ids)), 1, s, d, a, score=True).mean().item()
            row["seconds"] = time.time() - t0
            res["rows"].append(row)
            json.dump(res, open(OUT, "w"), indent=1)
            print(row, flush=True)
    rel = []
    for r in res["rows"]:
        m = sum(r["loss"][k] - res["plain"][k] for k in res["plain"]) / len(res["plain"])
        rel.append((m, r["src"], r["dst"], r["alpha"]))
    rel.sort()
    res["best"] = {"src": rel[0][1], "dst": rel[0][2], "alpha": rel[0][3], "mean_loss_change": rel[0][0]}
    json.dump(res, open(OUT, "w"), indent=1)
    print("best", res["best"])
    print("mps driver memory GB", round(torch.mps.driver_allocated_memory() / 1e9, 2))


if __name__ == "__main__":
    main()
