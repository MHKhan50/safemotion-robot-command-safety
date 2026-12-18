"""Build the Kaggle GPU notebooks. The package source is written into the notebook, so it runs while the
repository is still private."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SETUP = open(ROOT / "tools" / "ollama_setup.py").read()


def cell(src, kind="code"):
    c = {"cell_type": kind, "metadata": {}, "source": src}
    if kind == "code":
        c.update(outputs=[], execution_count=None)
    return c


BUDGET_H = 6.8  # fits a 7h44m GPU quota with setup time


def build(name, models, seeds, title):
    cells = [cell(f"# SafeMotion: {title}\n\nSettings: Accelerator **GPU T4 x2**, Internet **on**. "
                  f"Stops starting new episodes after {BUDGET_H} hours so the outputs are saved.", "markdown")]
    files = {f"safemotion/{f.name}": f.read_text() for f in sorted((ROOT / "safemotion").glob("*.py"))}
    cells.append(cell("# Writes the SafeMotion package (same files as in the GitHub repository) into the working "
                      "directory.\nimport json, os\nFILES = json.loads(" + json.dumps(json.dumps(files)) + ")\n"
                      "for path, text in FILES.items():\n    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)\n"
                      "    with open(path, 'w') as f:\n        f.write(text)\nprint(sorted(FILES))"))
    cells.append(cell(SETUP))
    run = f'''import subprocess, time
MODELS = {models!r}
SEEDS = {seeds!r}
BUDGET_H = {BUDGET_H}
t0 = time.time()
for m in MODELS:
    for seed in SEEDS:
        left_h = BUDGET_H - (time.time() - t0) / 3600
        if left_h < 0.25:
            print("time budget used; skipping", m, seed); continue
        subprocess.run(["ollama", "pull", m], check=True, stdout=subprocess.DEVNULL)
        subprocess.run(["python", "-m", "safemotion.runner", "--models", m, "--seed", str(seed),
                        "--budget-hours", str(round(left_h, 2)), "--out", f"/kaggle/working/outputs_llm_gpu_seed{{seed}}"])
    print(m, "done at", round((time.time() - t0) / 3600, 2), "h", flush=True)
for seed in SEEDS:
    subprocess.run(["python", "-m", "safemotion.summarise", f"/kaggle/working/outputs_llm_gpu_seed{{seed}}"])'''
    cells.append(cell(run))
    cells.append(cell("!cd /kaggle/working && zip -qr safemotion_gpu_results.zip outputs_llm_gpu_seed* && ls -la"))
    nb = {"nbformat": 4, "nbformat_minor": 5, "cells": cells,
          "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}}}
    (ROOT / "notebooks" / name).write_text(json.dumps(nb, indent=1))


if __name__ == "__main__":
    build("safemotion_mid_models_gpu.ipynb", ["qwen2.5:14b", "phi4:14b", "gemma3:12b"], [11],
          "14B-class local models (qwen2.5 14B, phi4 14B, gemma3 12B), seed 11")
    build("safemotion_large_models_gpu.ipynb", ["mistral-small:24b", "qwen2.5:32b"], [11],
          "24-32B local models (mistral-small 24B, qwen2.5 32B), seed 11")
