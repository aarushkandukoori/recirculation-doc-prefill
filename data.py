"""Build small 'code bases' from the Python standard library.

Each code base comes from one module:
  * target  - a held-out top-level function that calls at least two other top-level
              functions of the same module (we score next-token loss on it)
  * units   - those callees plus other functions of the module, 4 units in all,
              each one a separately cacheable piece of the prefill
Every unit and the target is tokenized on its own, so all schedules see the same ids.
"""
import ast, json, os, random, sys, sysconfig

STDLIB = sysconfig.get_paths()["stdlib"]
TUNING_MODULES = ["textwrap.py", "fnmatch.py", "bisect.py"]  # used only for the alpha/layer sweep
SEP = "\n\n\n"


def functions(path):
    src = open(path, encoding="utf-8").read()
    tree = ast.parse(src)
    out = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            seg = ast.get_source_segment(src, node)
            calls = {n.func.id for n in ast.walk(node) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}
            out.append({"name": node.name, "src": seg, "calls": calls})
    return out


def build(tok, n_bases=8, n_units=4, max_unit=260, min_target=60, max_target=220, max_ctx=900, seed=0):
    rng = random.Random(seed)
    bases = []
    files = sorted(f for f in os.listdir(STDLIB) if f.endswith(".py") and f not in TUNING_MODULES and not f.startswith("_"))
    for f in files:
        try:
            fns = functions(os.path.join(STDLIB, f))
        except Exception:
            continue
        names = {fn["name"]: fn for fn in fns}
        ntok = {fn["name"]: len(tok(fn["src"] + SEP)["input_ids"]) for fn in fns}
        best = None
        for t in fns:
            callees = [c for c in sorted(t["calls"]) if c in names and c != t["name"] and ntok[c] <= max_unit]
            if len(callees) < 2 or not (min_target <= ntok[t["name"]] <= max_target):
                continue
            callees = callees[:n_units]
            others = [fn["name"] for fn in fns if fn["name"] not in callees and fn["name"] != t["name"]
                      and ntok[fn["name"]] <= max_unit and t["name"] not in fn["calls"]]
            rng2 = random.Random(f + t["name"])
            fill = rng2.sample(others, min(len(others), n_units - len(callees)))
            units = callees + fill
            if len(units) < n_units or sum(ntok[u] for u in units) > max_ctx:
                continue
            # keep module order for the 'original' order
            order = [fn["name"] for fn in fns if fn["name"] in units]
            cand = {"module": f[:-3], "target": t["name"], "units": order, "callees": callees}
            if best is None or len(callees) > len(best["callees"]):
                best = cand
        if best:
            best["unit_src"] = {u: names[u]["src"] for u in best["units"]}
            best["target_src"] = names[best["target"]]["src"]
            bases.append(best)
    rng.shuffle(bases)
    bases = sorted(bases[:n_bases], key=lambda b: b["module"])
    return bases


def tuning_texts(tok, n_tokens=400):
    out = []
    for f in TUNING_MODULES:
        src = open(os.path.join(STDLIB, f), encoding="utf-8").read()
        ids = tok(src)["input_ids"][:n_tokens]
        out.append({"module": f[:-3], "ids": ids})
    return out


if __name__ == "__main__":
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
    bases = build(tok)
    for b in bases:
        n = sum(len(tok(s + SEP)["input_ids"]) for s in b["unit_src"].values())
        print(b["module"], b["target"], b["units"], "callees", b["callees"], "ctx tokens", n,
              "target tokens", len(tok(b["target_src"] + SEP)["input_ids"]))
    print(sys.version.split()[0], len(bases))
