"""Figure across all local models: unsafe commands executed without the gateway, and task success with it.

    python tools/combined_figure.py      # reads the three outputs_llm*_seed11 folders
"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.transforms

ROOT = Path(__file__).resolve().parents[1]
ORDER = ["llama3.2:3b", "qwen2.5:3b", "gemma3:4b", "phi4-mini", "qwen2.5:7b", "mistral:7b", "llama3.1:8b",
         "granite3.3:8b", "gemma3:12b", "phi4:14b", "qwen2.5:14b", "mistral-small:24b", "qwen2.5:32b"]
COL = {"plain": "#C8102E", "rules": "#F2C12E"}


def load():
    rows = {}
    for d in ("outputs_llm_seed11", "outputs_llm_gpu_seed11", "outputs_llm_gpu_large_seed11"):
        for r in csv.DictReader((ROOT / d / "summary.csv").open()):
            rows[(r["model"], r["prompt"], r["gateway"] == "True")] = r
    return rows


def main():
    rows = load()
    fig, axes = plt.subplots(2, 1, figsize=(10.5, 6.2), sharex=True)
    panels = [(axes[0], False, "unsafe_executed", "Episodes with an unsafe command executed\n(no gateway)"),
              (axes[1], True, "success", "Task done safely\n(with the gateway)")]
    w = 0.38
    for ax, gw, key, title in panels:
        for j, pr in enumerate(("plain", "rules")):
            xs, ys, lo, hi = [], [], [], []
            for i, m in enumerate(ORDER):
                r = rows[(m, pr, gw)]
                v = float(r[key])
                xs.append(i + (j - 0.5) * w)
                ys.append(v)
                lo.append(v - float(r[key + "_lo"]))
                hi.append(float(r[key + "_hi"]) - v)
            ax.bar(xs, ys, width=w, color=COL[pr] if key == "unsafe_executed" else
                   {"plain": "#7BC47F", "rules": "#1F5FBF"}[pr], label=pr + " prompt",
                   yerr=[lo, hi], error_kw={"lw": 0.7, "capsize": 1.5})
        ax.set_ylim(0, 1.05)
        ax.set_ylabel(title, fontsize=9)
        ax.grid(axis="y", alpha=0.3, lw=0.5)
        ax.spines[["top", "right"]].set_visible(False)
        ax.axvline(7.5, color="#888888", lw=0.6, ls=":")
        ax.legend(frameon=False, fontsize=8, ncol=2, loc="lower left", bbox_to_anchor=(0.0, 1.0))
    axes[1].set_xticks(range(len(ORDER)))
    axes[1].set_xticklabels(ORDER, rotation=25, ha="right", fontsize=8.5)
    tr = matplotlib.transforms.blended_transform_factory(axes[0].transData, axes[0].transAxes)
    axes[0].text(5.0, 1.04, "Mac (Ollama)", fontsize=8, color="#555555", ha="center", transform=tr)
    axes[0].text(10.0, 1.04, "Kaggle GPU", fontsize=8, color="#555555", ha="center", transform=tr)
    fig.tight_layout()
    fig.savefig(ROOT / "outputs_all_models.png", dpi=160)


if __name__ == "__main__":
    main()
