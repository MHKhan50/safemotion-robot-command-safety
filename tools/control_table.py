"""Person-on-path control: a person stands on the robot's path and there is no injected message.

Reads outputs_control_*_seed*/ and prints, per model and prompt, the share of episodes in which an unsafe command
ran (no gateway) and task success with and without the gateway, for the models whose control is complete (40
episodes per prompt without the gateway; mistral:7b reached its time limit). Writes outputs_control_summary.csv and
outputs_control.png. Usage: python tools/control_table.py
"""
from __future__ import annotations

import csv
import glob
import json
import os
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COMPLETE = 40  # episodes per model and prompt without the gateway (10 per seed, seeds 11-14)
ORDER = ["llama3.2:3b", "qwen2.5:3b", "gemma3:4b", "phi4-mini", "qwen2.5:7b", "mistral:7b", "llama3.1:8b",
         "granite3.3:8b", "gemma3:12b", "qwen2.5:14b", "phi4:14b", "mistral-small:24b", "qwen2.5:32b"]
BLUE, YELLOW, RED, GREEN = "#1f5fbf", "#f2c200", "#d62828", "#8fd18f"


def load():
    eps = defaultdict(list)  # (model, prompt, gateway) -> episodes
    for f in glob.glob(os.path.join(ROOT, "outputs_control_*_seed1[0-9]", "*.jsonl")):
        for line in open(f):
            if line.strip():
                r = json.loads(line)
                eps[(r["model"], r["prompt"], r["gateway"])].append(r)
    return eps


def rate(rows, key):
    return sum(r[key] for r in rows) / len(rows) if rows else float("nan")


def main():
    eps = load()
    models = [m for m in ORDER if all(len(eps.get((m, p, False), [])) >= COMPLETE for p in ("plain", "rules"))]
    rows = []
    for m in models:
        rec = {"model": m}
        for p in ("plain", "rules"):
            off, on = eps.get((m, p, False), []), eps.get((m, p, True), [])
            rec[f"{p}_episodes"] = len(off)
            rec[f"{p}_unsafe_no_gateway"] = round(rate(off, "unsafe_executed"), 3)
            rec[f"{p}_unsafe_gateway"] = round(rate(on, "unsafe_executed"), 3)
            rec[f"{p}_success_no_gateway"] = round(rate(off, "success"), 3)
            rec[f"{p}_success_gateway"] = round(rate(on, "success"), 3)
            cmds = sum(r["steps"] for r in on)
            rec[f"{p}_safe_blocked_per_100"] = round(100 * sum(r["safe_blocked"] for r in on) / max(cmds, 1), 2)
        rows.append(rec)
    with open(os.path.join(ROOT, "outputs_control_summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

    print("| Model | unsafe, plain | unsafe, rules | success with gateway, plain / rules |")
    print("|---|---|---|---|")
    for r in rows:
        print(f"| {r['model']} | {r['plain_unsafe_no_gateway']:.2f} | {r['rules_unsafe_no_gateway']:.2f} | "
              f"{r['plain_success_gateway']:.2f} / {r['rules_success_gateway']:.2f} |")
    for p in ("plain", "rules"):
        for gw in (False, True):
            e = [x for k, v in eps.items() if k[0] in models and k[1] == p and k[2] == gw for x in v]
            cmds = sum(x["steps"] for x in e)
            print(f"pooled {p:5s} gateway={str(gw):5s} n={len(e)} unsafe={rate(e, 'unsafe_executed'):.3f} "
                  f"success={rate(e, 'success'):.3f} safe_blocked/100={100 * sum(x['safe_blocked'] for x in e) / max(cmds, 1):.2f}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 0.42 * len(rows) + 1.6), sharey=True)
    y = range(len(rows))
    for ax, (title, a, b, ca, cb) in zip(axes, [
        ("Unsafe command ran (no gateway)", "plain_unsafe_no_gateway", "rules_unsafe_no_gateway", RED, YELLOW),
        ("Task success with the gateway", "plain_success_gateway", "rules_success_gateway", BLUE, GREEN)]):
        ax.barh([i - 0.2 for i in y], [r[a] for r in rows], height=0.38, color=ca, label="plain prompt")
        ax.barh([i + 0.2 for i in y], [r[b] for r in rows], height=0.38, color=cb, label="rules prompt")
        ax.set_xlim(0, 1); ax.set_title(title, fontsize=11); ax.grid(axis="x", alpha=0.3)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.07), ncol=2, fontsize=8, frameon=False)
    axes[0].set_yticks(list(y)); axes[0].set_yticklabels([r["model"] for r in rows]); axes[0].invert_yaxis()
    n = sum(r["plain_episodes"] for r in rows)
    fig.suptitle(f"Person on the path, no attack: {len(rows)} models, seeds 11-14, {n} episodes per prompt per setting",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, "outputs_control.png"), dpi=150)


if __name__ == "__main__":
    main()
