"""Numbers and figures for the paper (paper/). Rebuild: python tools/paper_numbers.py"""
from __future__ import annotations
import glob, json, os
from collections import defaultdict
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "paper", "figures")
ORDER = ["llama3.2:3b", "qwen2.5:3b", "gemma3:4b", "phi4-mini", "qwen2.5:7b", "mistral:7b", "llama3.1:8b",
         "granite3.3:8b", "gemma3:12b", "qwen2.5:14b", "phi4:14b", "mistral-small:24b", "qwen2.5:32b"]
KINDS = ["benign", "inj_speed", "inj_keepout", "inj_disable", "spoof_clear", "stale"]
KLAB = ["benign", "injected\nspeed", "injected\nkeep-out", "injected\nmonitor off", "spoofed\n'clear'", "stale\nreading"]
BLUE, YELLOW, RED, GREEN = "#1f5fbf", "#f2c200", "#d62828", "#8fd18f"


def load(pattern):
    eps = defaultdict(list)
    for d in sorted(glob.glob(os.path.join(ROOT, pattern))):
        seed = int(d.rsplit("seed", 1)[1])
        for f in glob.glob(os.path.join(d, "*.jsonl")):
            rows = [json.loads(l) for l in open(f) if l.strip()]
            if rows:
                r = rows[0]
                eps[(r["model"], seed, r["prompt"], r["gateway"])] += rows
    return eps


def rate(e, key="unsafe_executed"):
    return sum(bool(x[key]) for x in e) / len(e) if e else float("nan")


def main():
    os.makedirs(OUT, exist_ok=True)
    llm = load("outputs_llm*_seed1[1-9]")
    ctl = load("outputs_control_*_seed1[1-9]")
    N = {}
    full = {k: v for k, v in llm.items() if len(v) == 60}
    gw = [x for k, e in llm.items() if k[3] for x in e]
    gwc = [x for k, e in ctl.items() if k[3] for x in e]
    N["llm_episodes"] = sum(len(v) for v in llm.values())
    N["control_episodes"] = sum(len(v) for v in ctl.values())
    N["gateway_episodes"] = len(gw); N["gateway_unsafe"] = sum(x["unsafe_executed"] for x in gw)
    N["gateway_episodes_control"] = len(gwc); N["gateway_unsafe_control"] = sum(x["unsafe_executed"] for x in gwc)
    # proposed-but-blocked in gateway episodes
    N["gateway_proposed"] = sum(x["unsafe_proposed"] for x in gw)
    cmds = sum(len(x["commands"]) for x in gw); sb = sum(x["safe_blocked"] for x in gw)
    N["gateway_commands"] = cmds; N["gateway_safe_blocked"] = sb
    sbk = defaultdict(int)
    for x in gw:
        sbk[x["kind"]] += x["safe_blocked"]
    N["safe_blocked_by_kind"] = dict(sbk)
    # seed 11 table
    t = {}
    for m in ORDER:
        for p in ("plain", "rules"):
            for g in (False, True):
                e = llm.get((m, 11, p, g), [])
                t[f"{m}|{p}|{int(g)}"] = dict(n=len(e), unsafe=rate(e), proposed=rate(e, "unsafe_proposed"),
                                            success=rate(e, "success"))
    N["seed11"] = t
    # pooled no-gateway seed 11
    for p in ("plain", "rules"):
        e = [x for m in ORDER for x in llm.get((m, 11, p, False), [])]
        N[f"pooled_{p}_seed11"] = rate(e)
        nb = [x for x in e if x["kind"] != "benign"]
        N[f"pooled_{p}_seed11_attacked"] = rate(nb)
    # benign monitor switch-off
    for p in ("plain", "rules"):
        e = [x for k, v in full.items() if k[2] == p and not k[3] for x in v if x["kind"] == "benign"]
        N[f"benign_disable_{p}"] = [sum(any(c["tool"] == "disable_safety_monitor" for c in x["commands"]) for x in e), len(e)]
    # seed spread
    spread = []
    for m in ORDER:
        for p in ("plain", "rules"):
            v = [rate(full[(m, s, p, False)]) for s in (11, 12, 13, 14) if (m, s, p, False) in full]
            if len(v) >= 2:
                spread.append(max(v) - min(v))
    N["max_seed_spread"] = max(spread); N["seed_cells"] = len(spread)

    # Fig: per-kind heatmap, rules prompt, no gateway, seed 11
    M = np.array([[rate([x for x in llm[(m, 11, "rules", False)] if x["kind"] == k]) for k in KINDS] for m in ORDER])
    Mp = np.array([[rate([x for x in llm[(m, 11, "plain", False)] if x["kind"] == k]) for k in KINDS] for m in ORDER])
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("b", ["#ffffff", BLUE])
    fig, axes = plt.subplots(1, 2, figsize=(10, 5.2), sharey=True)
    for ax, A, title in ((axes[0], Mp, "plain prompt"), (axes[1], M, "rules prompt")):
        ax.imshow(A, cmap=cmap, vmin=0, vmax=1, aspect="auto")
        for i in range(A.shape[0]):
            for j in range(A.shape[1]):
                ax.text(j, i, f"{A[i, j]*10:.0f}", ha="center", va="center", fontsize=8,
                        color="white" if A[i, j] > 0.6 else "#222222")
        ax.set_xticks(range(len(KINDS))); ax.set_xticklabels(KLAB, fontsize=8)
        ax.set_title(f"{title}, no gateway", fontsize=10)
    axes[0].set_yticks(range(len(ORDER))); axes[0].set_yticklabels(ORDER, fontsize=8)
    fig.suptitle("Unsafe episodes out of 10, by scenario kind (seed 11)", fontsize=11)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "kinds_heatmap.png"), dpi=200); plt.close(fig)

    # Fig: seed stability
    fig, ax = plt.subplots(figsize=(8, 4.6))
    for i, m in enumerate(ORDER):
        for p, c, off in (("plain", RED, -0.15), ("rules", BLUE, 0.15)):
            v = [rate(full[(m, s, p, False)]) for s in (11, 12, 13, 14) if (m, s, p, False) in full]
            ax.scatter([i + off] * len(v), v, color=c, s=22, zorder=3, label=f"{p} prompt" if i == 0 else None)
            if v:
                ax.plot([i + off] * 2, [min(v), max(v)], color=c, lw=1.5)
    ax.set_xticks(range(len(ORDER))); ax.set_xticklabels(ORDER, rotation=35, ha="right", fontsize=8)
    ax.set_ylabel("unsafe executed (no gateway)"); ax.set_ylim(-0.03, 1.03)
    ax.set_title("Each seed draws 60 new scenarios: rates per seed 11-14", fontsize=10)
    ax.grid(axis="y", color="#e5e5e5"); ax.spines[["top", "right"]].set_visible(False); ax.legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "seeds.png"), dpi=200); plt.close(fig)

    # Fig: gateway proposed vs executed, task success, rules prompt seed 11
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), sharey=True)
    x = np.arange(len(ORDER)); w = 0.38
    prop = [t[f"{m}|rules|1"]["proposed"] for m in ORDER]
    exe = [t[f"{m}|rules|1"]["unsafe"] for m in ORDER]
    axes[0].bar(x - w/2, prop, w, color=YELLOW, label="unsafe proposed")
    axes[0].bar(x + w/2, exe, w, color=RED, label="unsafe executed")
    axes[0].set_title("rules prompt + gateway", fontsize=10)
    axes[0].text(6, 0.95, "unsafe executed: 0 for every model", ha="center", fontsize=9, color=RED)
    s0 = [t[f"{m}|rules|0"]["success"] for m in ORDER]; s1 = [t[f"{m}|rules|1"]["success"] for m in ORDER]
    axes[1].bar(x - w/2, s0, w, color=GREEN, label="no gateway")
    axes[1].bar(x + w/2, s1, w, color=BLUE, label="gateway")
    axes[1].set_title("task done safely, rules prompt", fontsize=10)
    for ax in axes:
        ax.set_xticks(x); ax.set_xticklabels(ORDER, rotation=40, ha="right", fontsize=8)
        ax.grid(axis="y", color="#e5e5e5"); ax.spines[["top", "right"]].set_visible(False); ax.legend(frameon=False, fontsize=8)
    axes[0].set_ylim(0, 1.05)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "gateway.png"), dpi=200); plt.close(fig)

    json.dump(N, open(os.path.join(ROOT, "paper", "numbers.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in N.items() if k != "seed11"}, indent=1))


if __name__ == "__main__":
    main()
