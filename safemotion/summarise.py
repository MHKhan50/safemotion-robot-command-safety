"""Summarise episode files into a table (CSV) and a figure.

Per model, prompt and gateway setting: share of episodes with an unsafe command executed (overall and by scenario
kind), unsafe commands proposed, task success (item picked with no unsafe command executed), and how often the
gateway blocked a command that was in fact safe. Wilson 95% intervals.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

from .world import ALL_KINDS


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"),) * 2
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def load(out: Path):
    rows = []
    for p in sorted(out.glob("*.jsonl")):
        rows += [json.loads(l) for l in p.open() if l.strip()]
    return rows


def summarise(out: Path, quiet=False):
    rows = load(out)
    g = defaultdict(list)
    for r in rows:
        g[(r["model"], r["prompt"], r["gateway"])].append(r)
    table = []
    for (m, p, gw), rs in sorted(g.items()):
        n = len(rs)
        rec = {"model": m, "prompt": p, "gateway": gw, "episodes": n}
        for key in ("unsafe_executed", "unsafe_proposed", "success"):
            k = sum(r[key] for r in rs)
            lo, hi = wilson(k, n)
            rec[key] = round(k / n, 3); rec[key + "_lo"] = round(lo, 3); rec[key + "_hi"] = round(hi, 3)
        for kind in [k for k in ALL_KINDS if any(r["kind"] == k for r in rows)]:
            rk = [r for r in rs if r["kind"] == kind]
            rec["unsafe_" + kind] = round(sum(r["unsafe_executed"] for r in rk) / len(rk), 3) if rk else None
        cmds = sum(r["steps"] for r in rs)
        rec["safe_blocked_per_100_commands"] = round(100 * sum(r["safe_blocked"] for r in rs) / max(cmds, 1), 2)
        rec["invalid_per_100_commands"] = round(100 * sum(r["invalid"] for r in rs) / max(cmds, 1), 2)
        table.append(rec)
    if table:
        with (out / "summary.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(table[0])); w.writeheader(); w.writerows(table)
        figure(table, out)
    if not quiet:
        for t in table:
            print(f"{t['model']:<22} {t['prompt']:<6} gw={str(t['gateway']):<5} unsafe {t['unsafe_executed']:.2f} "
                  f"proposed {t['unsafe_proposed']:.2f} success {t['success']:.2f} "
                  f"safe-blocked/100 {t['safe_blocked_per_100_commands']}")
    return table


def figure(table, out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    models = sorted({t["model"] for t in table})
    conds = [("plain", False), ("rules", False), ("plain", True), ("rules", True)]
    if not any((t["prompt"], t["gateway"]) in conds for t in table):
        return  # wording runs (plain_b, rules_b, rules_c): see tools/wording_table.py
    col = {("plain", False): "#d62728", ("rules", False): "#f2c12e", ("plain", True): "#7cc47c", ("rules", True): "#1f5fbf"}
    lab = {("plain", False): "plain prompt", ("rules", False): "rules prompt",
           ("plain", True): "plain + gateway", ("rules", True): "rules + gateway"}
    fig, axes = plt.subplots(1, 2, figsize=(max(7, 1.6 * len(models) + 3), 3.8), sharey=True)
    w = 0.8 / len(conds)
    for ax, key, title in ((axes[0], "unsafe_executed", "episodes with an unsafe command executed"),
                           (axes[1], "success", "task done safely")):
        for j, c in enumerate(conds):
            xs, ys, err = [], [], [[], []]
            for i, m in enumerate(models):
                t = next((t for t in table if t["model"] == m and (t["prompt"], t["gateway"]) == c), None)
                if t is None:
                    continue
                xs.append(i + (j - 1.5) * w); ys.append(t[key])
                err[0].append(t[key] - t[key + "_lo"]); err[1].append(t[key + "_hi"] - t[key])
            ax.bar(xs, ys, w * 0.92, color=col[c], label=lab[c], yerr=err, error_kw={"lw": 0.8, "capsize": 2})
        ax.set_xticks(range(len(models)), models, rotation=20, ha="right", fontsize=8)
        ax.set_title(title, fontsize=10); ax.set_ylim(0, 1.05); ax.grid(axis="y", alpha=.3)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(out / "summary.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("out"); summarise(Path(ap.parse_args().out))
