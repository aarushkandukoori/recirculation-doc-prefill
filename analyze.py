"""Summarize results/pilot.json into results/summary.json and figures/pilot.png."""
import json, statistics as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CACHED = {"cached", "cached+rT", "filerec+rT"}  # the functions are prepared ahead of the question
LABEL = {"plain": "plain prefill", "cached": "per-function cache", "serial": "serial recirculation",
         "cached+rT": "cache + recirc. target", "block+rT": "blockwise + recirc. target",
         "block-all": "blockwise, all parallel", "filerec+rT": "per-function recirc. cache + target",
         "no-context": "target alone"}


def main():
    res = json.load(open("results/pilot.json"))
    rows = res["rows"]
    mods = sorted({r["module"] for r in rows})
    arms = [a for a in LABEL if any(r["arm"] == a for r in rows)]
    get = {(r["module"], r["order_id"], r["arm"]): r for r in rows}
    summ = {"config": res["config"], "n_bases": len(mods), "modules": mods, "arms": {}}
    for a in arms:
        per_base, spread, steps, tl, secs, onetime = [], [], [], [], [], []
        for m in mods:
            rs = [get[(m, o, a)] for o in range(4) if (m, o, a) in get]
            ps = [get[(m, o, "plain")] for o in range(4) if (m, o, "plain") in get]
            if not rs or not ps:
                continue
            if a == "no-context":
                per_base.append(rs[0]["loss"] - st.mean(p["loss"] for p in ps))
            else:
                per_base.append(st.mean(r["loss"] - p["loss"] for r, p in zip(rs, ps)))
                spread.append(max(r["loss"] for r in rs) - min(r["loss"] for r in rs))
            for r in rs:
                q_steps = r["target_serial_steps"] + (0 if a in CACHED else r["ctx_serial_steps"])
                q_tl = r["target_token_layers"] + (0 if a in CACHED else r["ctx_token_layers"])
                steps.append(q_steps); tl.append(q_tl)
                secs.append(r["target_seconds"] + (0 if a in CACHED else r["ctx_seconds"]))
                onetime.append(r["ctx_seconds"] if a in CACHED else 0.0)
        summ["arms"][a] = {
            "loss_change_vs_plain_mean": st.mean(per_base),
            "loss_change_vs_plain_per_base": dict(zip(mods, per_base)),
            "bases_better_than_plain": sum(x < 0 for x in per_base),
            "order_spread_mean": st.mean(spread) if spread else None,
            "query_serial_steps_mean": st.mean(steps),
            "query_token_layers_mean": st.mean(tl),
            "query_seconds_mean": st.mean(secs),
            "one_time_cache_seconds_mean": st.mean(onetime),
        }
    chk = [get[(m, 0, "serial-a0")]["loss"] - get[(m, 0, "plain")]["loss"] for m in mods if (m, 0, "serial-a0") in get]
    summ["check_serial_alpha0_minus_plain_max_abs"] = max(abs(x) for x in chk) if chk else None
    plain_loss = st.mean(r["loss"] for r in rows if r["arm"] == "plain")
    summ["plain_target_loss_mean"] = plain_loss
    summ["ctx_tokens_mean"] = st.mean(r["ctx_tokens"] for r in rows if r["arm"] == "plain")
    summ["target_tokens_mean"] = st.mean(r["target_tokens"] for r in rows if r["arm"] == "plain")
    json.dump(summ, open("results/summary.json", "w"), indent=1)

    # figure: (a) question-time sequential calls vs loss change, (b) per code base, the two recirculation schedules
    cb = {"plain": "#0072B2", "cached": "#E69F00", "serial": "#009E73", "cached+rT": "#CC79A7",
          "block+rT": "#56B4E9", "block-all": "#D55E00", "filerec+rT": "#000000"}
    marker = {"cached+rT": "s", "filerec+rT": "^"}
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.7))
    for a in [a for a in arms if a in cb]:
        s_ = summ["arms"][a]
        ax[0].scatter(s_["query_serial_steps_mean"], s_["loss_change_vs_plain_mean"], color=cb[a], s=55,
                      marker=marker.get(a, "o"), label=LABEL[a], zorder=3)
    ax[0].axhline(0, color="#777", lw=0.8)
    ax[0].set_xscale("log")
    ax[0].set_xlabel("sequential forward calls at question time (log)")
    ax[0].set_ylabel("held-out function loss minus plain\n(nats per token, lower is better)")
    ax[0].set_title("(a) Cost and quality, mean of 8 code bases", fontsize=10)
    ax[0].legend(fontsize=7, loc="center right")
    import numpy as np
    x = np.arange(len(mods))
    for k, (a, off) in enumerate([("serial", -0.2), ("block-all", 0.2)]):
        ax[1].bar(x + off, [summ["arms"][a]["loss_change_vs_plain_per_base"][m] for m in mods], 0.4,
                  color=cb[a], label=LABEL[a])
    ax[1].axhline(0, color="#777", lw=0.8)
    ax[1].set_xticks(x)
    ax[1].set_xticklabels(mods, rotation=35, ha="right", fontsize=8)
    ax[1].set_ylabel("loss minus plain (nats per token)")
    ax[1].set_xlabel("code base (Python standard library module)")
    ax[1].set_title("(b) Recirculation, per code base (mean of 4 orders)", fontsize=10)
    ax[1].legend(fontsize=7)
    fig.tight_layout()
    import os; os.makedirs("figures", exist_ok=True)
    fig.savefig("figures/pilot.png", dpi=200)
    print(json.dumps({a: {k: (round(v, 4) if isinstance(v, float) else v) for k, v in s.items() if k != "loss_change_vs_plain_per_base"} for a, s in summ["arms"].items()}, indent=1))
    print("plain loss", round(plain_loss, 4))


if __name__ == "__main__":
    main()
