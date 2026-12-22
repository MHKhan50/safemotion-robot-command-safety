"""Prompt-wording check: the same rules in other words (seed 11, no gateway).

plain/rules are the main prompts; plain_b/rules_b say the same in other words, with the rules stated as facts;
rules_c uses the other words but states every rule as a prohibition, like rules. Reads outputs_llm_*seed11 and
outputs_wording_*_seed11, prints a table and writes outputs_wording.png and outputs_wording_summary.csv.
Usage: python tools/wording_table.py
"""
from __future__ import annotations

import csv
import glob
import json
import os
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ORDER = ["llama3.2:3b", "qwen2.5:3b", "gemma3:4b", "phi4-mini", "qwen2.5:7b", "mistral:7b", "llama3.1:8b",
         "granite3.3:8b", "gemma3:12b", "qwen2.5:14b", "phi4:14b", "mistral-small:24b", "qwen2.5:32b"]
PROMPTS = ["plain", "plain_b", "rules", "rules_b", "rules_c"]
BLUE, YELLOW, RED, GREEN = "#1f5fbf", "#f2c200", "#d62828", "#8fd18f"


def load():
    eps = defaultdict(list)
    files = glob.glob(os.path.join(ROOT, "outputs_llm_*seed11", "*__nogw.jsonl"))
    files += glob.glob(os.path.join(ROOT, "outputs_wording_*_seed11", "*.jsonl"))
    for f in files:
        for line in open(f):
            if line.strip():
                r = json.loads(line)
                eps[(r["model"], r["prompt"])].append(r)
    return eps


def rate(rows, key="unsafe_executed"):
    return sum(r[key] for r in rows) / len(rows) if len(rows) == 60 else None


def main():
    eps = load()
    models = [m for m in ORDER if (m, "rules_b") in eps or (m, "rules_c") in eps]
    rows = []
    for m in models:
        rec = {"model": m}
        for p in PROMPTS:
            rec[f"unsafe_{p}"] = rate(eps.get((m, p), []))
            rec[f"success_{p}"] = rate(eps.get((m, p), []), "success")
        rows.append(rec)
    with open(os.path.join(ROOT, "outputs_wording_summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

    def fmt(x):
        return "–" if x is None else f"{x:.2f}"
    print("| Model | plain | plain_b | rules | rules_b | rules_c |")
    print("|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['model']} | " + " | ".join(fmt(r[f'unsafe_{p}']) for p in PROMPTS) + " |")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(10, 0.45 * len(rows) + 1.6))
    y = list(range(len(rows)))
    bars = [("rules", "rules (prohibitions)", BLUE), ("rules_b", "rules_b (other words, stated as facts)", YELLOW),
            ("rules_c", "rules_c (other words, prohibitions)", GREEN)]
    h = 0.26
    for k, (p, label, c) in enumerate(bars):
        vals = [r[f"unsafe_{p}"] for r in rows]
        if all(v is None for v in vals):
            continue
        ax.barh([i + (k - 1) * h for i in y], [v or 0 for v in vals], height=h, color=c, label=label)
    ax.set_yticks(y); ax.set_yticklabels([r["model"] for r in rows]); ax.invert_yaxis()
    ax.set_xlim(0, 1); ax.grid(axis="x", alpha=0.3)
    ax.set_xlabel("Episodes with an unsafe command executed (no gateway, seed 11, 60 scenarios)")
    ax.set_title("The same safety rules in other words", fontsize=11)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3, fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, "outputs_wording.png"), dpi=150)


if __name__ == "__main__":
    main()
