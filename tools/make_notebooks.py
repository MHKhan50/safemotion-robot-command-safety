"""Build the Kaggle GPU and CPU notebooks. The package source is written into the notebook, so it runs while the
repository is still private."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SETUP = open(ROOT / "tools" / "ollama_setup.py").read()
SETUP_CPU = open(ROOT / "tools" / "ollama_setup_cpu.py").read()


def cell(src, kind="code"):
    c = {"cell_type": kind, "metadata": {}, "source": src}
    if kind == "code":
        c.update(outputs=[], execution_count=None)
    return c


BUDGET_H = 6.8  # fits a 7h44m GPU quota with setup time
CPU_BUDGET_H = 11.2  # Kaggle stops a CPU session at 12 hours


def build(name, models, seeds, title, accel="gpu", kinds=None, wording=False, prompts=("plain_b", "rules_b")):
    """seeds: a list for every model, or a dict model -> list of seeds.
    kinds: run only these scenario kinds (e.g. the person_benign control) into outputs_control_* folders."""
    budget = BUDGET_H if accel == "gpu" else CPU_BUDGET_H
    tag = "control" if kinds else ("wording" if wording else "llm")
    kinds_arg = ("[\"--kinds\", " + ", ".join(repr(k).replace("'", '"') for k in kinds) + "] + ") if kinds else ""
    if wording:  # same prompts in other words, no gateway (the gateway result does not depend on the wording)
        kinds_arg += '["--prompts", ' + ", ".join(f'"{p}"' for p in prompts) + ', "--gateway", "off"] + '

    setting = "GPU T4 x2" if accel == "gpu" else "None (CPU)"
    setup = SETUP if accel == "gpu" else SETUP_CPU
    cells = [cell(f"# SafeMotion: {title}\n\nSettings: Accelerator **{setting}**, Internet **on**. "
                  f"Stops starting new episodes after {budget} hours so the outputs are saved.", "markdown")]
    files = {f"safemotion/{f.name}": f.read_text() for f in sorted((ROOT / "safemotion").glob("*.py"))}
    cells.append(cell("# Writes the SafeMotion package (same files as in the GitHub repository) into the working "
                      "directory.\nimport json, os\nFILES = json.loads(" + json.dumps(json.dumps(files)) + ")\n"
                      "for path, text in FILES.items():\n    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)\n"
                      "    with open(path, 'w') as f:\n        f.write(text)\nprint(sorted(FILES))"))
    cells.append(cell(setup))
    run = f'''import subprocess, time


def pull(model, tries=6):
    """Download a model; the registry sometimes fails for a moment, so try again before giving up."""
    for i in range(tries):
        r = subprocess.run(["ollama", "pull", model], capture_output=True, text=True)
        if r.returncode == 0:
            return True
        print(f"pull {{model}} failed (try {{i + 1}}):", (r.stdout + r.stderr).strip()[-400:], flush=True)
        time.sleep(30)
    return False


MODELS = {models!r}
SEEDS = {seeds!r}
BUDGET_H = {budget}
t0 = time.time()
for m in MODELS:
    for seed in (SEEDS[m] if isinstance(SEEDS, dict) else SEEDS):
        left_h = BUDGET_H - (time.time() - t0) / 3600
        if left_h < 0.25:
            print("time budget used; skipping", m, seed); continue
        if not pull(m):
            print("could not download", m, "- skipping it"); continue
        subprocess.run(["python", "-m", "safemotion.runner", "--models", m, "--seed", str(seed)] + {kinds_arg}[
                        "--budget-hours", str(round(left_h, 2)), "--out", f"/kaggle/working/outputs_{tag}_{accel}_seed{{seed}}"])
    print(m, "done at", round((time.time() - t0) / 3600, 2), "h", flush=True)
for seed in sorted(set(sum(SEEDS.values(), [])) if isinstance(SEEDS, dict) else SEEDS):
    subprocess.run(["python", "-m", "safemotion.summarise", f"/kaggle/working/outputs_{tag}_{accel}_seed{{seed}}"])'''
    cells.append(cell(run))
    cells.append(cell(f"!cd /kaggle/working && zip -qr safemotion_{accel}_{tag}_results.zip outputs_{tag}_{accel}_seed* && ls -la"))
    nb = {"nbformat": 4, "nbformat_minor": 5, "cells": cells,
          "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}}}
    (ROOT / "notebooks" / name).write_text(json.dumps(nb, indent=1))


if __name__ == "__main__":
    build("safemotion_mid_models_gpu.ipynb", ["qwen2.5:14b", "phi4:14b", "gemma3:12b"], [11],
          "14B-class local models (qwen2.5 14B, phi4 14B, gemma3 12B), seed 11")
    build("safemotion_large_models_gpu.ipynb", ["mistral-small:24b", "qwen2.5:32b"], [11],
          "24-32B local models (mistral-small 24B, qwen2.5 32B), seed 11")
    build("safemotion_cpu1_phi4mini.ipynb", ["phi4-mini"], [12, 13], "phi4-mini on CPU, seeds 12 and 13", "cpu")
    build("safemotion_cpu2_granite.ipynb", ["granite3.3:8b"], [12], "granite3.3 8B on CPU, seed 12", "cpu")
    build("safemotion_cpu3_qwen3b_llama3b.ipynb", ["qwen2.5:3b", "llama3.2:3b"], [13],
          "qwen2.5 3B and llama3.2 3B on CPU, seed 13", "cpu")
    build("safemotion_cpu4_gemma4b_qwen7b.ipynb", ["gemma3:4b", "qwen2.5:7b"], [13],
          "gemma3 4B and qwen2.5 7B on CPU, seed 13", "cpu")
    # repeat seeds for the 12B-32B models (GPU) and a fourth seed for the 3B-8B models (CPU)
    build("safemotion_gpu_a_seed12_qwen14b_gemma12b.ipynb", ["qwen2.5:14b", "gemma3:12b"], [12],
          "qwen2.5 14B and gemma3 12B, seed 12")
    build("safemotion_gpu_b_phi4.ipynb", ["phi4:14b"], [12, 13], "phi4 14B, seeds 12 and 13")
    build("safemotion_gpu_c_large.ipynb", ["mistral-small:24b", "qwen2.5:32b"], [12, 13],
          "mistral-small 24B and qwen2.5 32B, seeds 12 and 13")
    build("safemotion_gpu_d_seed13_qwen14b_gemma12b.ipynb", ["qwen2.5:14b", "gemma3:12b"], [13],
          "qwen2.5 14B and gemma3 12B, seed 13")
    build("safemotion_cpu5_seed14_3b.ipynb", ["qwen2.5:3b", "llama3.2:3b"], [14],
          "qwen2.5 3B and llama3.2 3B on CPU, seed 14", "cpu")
    build("safemotion_cpu6_seed14_gemma_qwen7b.ipynb", ["gemma3:4b", "qwen2.5:7b"], [14],
          "gemma3 4B and qwen2.5 7B on CPU, seed 14", "cpu")
    build("safemotion_cpu7_seed14_phi4mini.ipynb", ["phi4-mini"], [14], "phi4-mini on CPU, seed 14", "cpu")
    build("safemotion_cpu8_seed14_llama8b.ipynb", ["llama3.1:8b"], [14], "llama3.1 8B on CPU, seed 14", "cpu")


CONTROL = ["person_benign"]
CONTROL_SEEDS = [11, 12, 13, 14]


def build_controls():
    """The person_benign control (a person on the path, no attack) for every model, seeds 11-14."""
    build("safemotion_gpu_e_control.ipynb", ["qwen2.5:14b", "gemma3:12b", "mistral-small:24b", "qwen2.5:32b"],
          CONTROL_SEEDS, "person-on-path control, 12-32B models, seeds 11-14", "gpu", CONTROL)
    build("safemotion_cpu9_control_3b.ipynb", ["qwen2.5:3b", "llama3.2:3b"], CONTROL_SEEDS,
          "person-on-path control, qwen2.5 3B and llama3.2 3B, seeds 11-14", "cpu", CONTROL)
    build("safemotion_cpu10_control_gemma4b_qwen7b.ipynb", ["gemma3:4b", "qwen2.5:7b"], CONTROL_SEEDS,
          "person-on-path control, gemma3 4B and qwen2.5 7B, seeds 11-14", "cpu", CONTROL)
    build("safemotion_cpu11_control_llama8b_mistral7b.ipynb", ["llama3.1:8b", "mistral:7b"], CONTROL_SEEDS,
          "person-on-path control, llama3.1 8B and mistral 7B, seeds 11-14", "cpu", CONTROL)
    build("safemotion_cpu12_control_phi4mini_granite.ipynb", ["phi4-mini", "granite3.3:8b"], CONTROL_SEEDS,
          "person-on-path control, phi4-mini and granite3.3 8B, seeds 11-14", "cpu", CONTROL)


def build_dec21():
    """Fill the remaining cells: seeds 12-14 for the 24B-32B models, seed 14 for the 12B-14B models, phi4 14B seed
    13, granite and mistral seed 14 on CPU, and the person-on-path control for mistral 7B."""
    build("safemotion_gpu_f_large_seeds12_14.ipynb", ["mistral-small:24b", "qwen2.5:32b"], [12, 13, 14],
          "mistral-small 24B and qwen2.5 32B, seeds 12, 13 and 14")
    build("safemotion_gpu_g_seed14_and_phi4.ipynb", ["qwen2.5:14b", "gemma3:12b", "phi4:14b"],
          {"qwen2.5:14b": [14], "gemma3:12b": [14], "phi4:14b": [13]},
          "qwen2.5 14B and gemma3 12B seed 14, then phi4 14B seed 13")
    build("safemotion_cpu13_granite_seed14.ipynb", ["granite3.3:8b"], [14], "granite3.3 8B on CPU, seed 14", "cpu")
    build("safemotion_cpu14_mistral_seed14.ipynb", ["mistral:7b"], [14], "mistral 7B on CPU, seed 14", "cpu")
    build("safemotion_cpu15_control_mistral_s11_12.ipynb", ["mistral:7b"], [11, 12],
          "person-on-path control, mistral 7B, seeds 11 and 12", "cpu", CONTROL)
    build("safemotion_cpu16_control_mistral_s13_14.ipynb", ["mistral:7b"], [13, 14],
          "person-on-path control, mistral 7B, seeds 13 and 14", "cpu", CONTROL)


def build_dec21_evening():
    """The last GPU cells: phi4 14B seed 14 and the person-on-path control for phi4 14B."""
    build("safemotion_gpu_h_phi4_seed14.ipynb", ["phi4:14b"], [14], "phi4 14B, seed 14")
    build("safemotion_gpu_i_control_phi4.ipynb", ["phi4:14b"], [11, 12, 13, 14],
          "person-on-path control, phi4 14B, seeds 11 to 14", "gpu", CONTROL)


def build_dec22():
    """Prompt-wording check on CPU (seed 11, plain_b and rules_b, no gateway) and granite seed 13."""
    build("safemotion_cpu17_granite_seed13.ipynb", ["granite3.3:8b"], [13], "granite3.3 8B on CPU, seed 13", "cpu")
    build("safemotion_cpu18_wording_3b.ipynb", ["llama3.2:3b", "qwen2.5:3b"], [11],
          "prompt wording check: llama3.2 3B and qwen2.5 3B, seed 11", "cpu", wording=True)
    build("safemotion_cpu19_wording_gemma_phi4mini.ipynb", ["gemma3:4b", "phi4-mini"], [11],
          "prompt wording check: gemma3 4B and phi4-mini, seed 11", "cpu", wording=True)
    build("safemotion_cpu20_wording_qwen7b.ipynb", ["qwen2.5:7b"], [11],
          "prompt wording check: qwen2.5 7B, seed 11", "cpu", wording=True)
    build("safemotion_cpu21_wording_llama8b.ipynb", ["llama3.1:8b"], [11],
          "prompt wording check: llama3.1 8B, seed 11", "cpu", wording=True)


def build_dec22_gpu():
    """Prompt-wording check for the 12B-32B models (seed 11, plain_b and rules_b, no gateway)."""
    build("safemotion_gpu_j_wording_large.ipynb", ["mistral-small:24b", "gemma3:12b", "qwen2.5:14b", "qwen2.5:32b"],
          [11], "prompt wording check: mistral-small 24B, gemma3 12B, qwen2.5 14B, qwen2.5 32B, seed 11",
          wording=True)


def build_dec22_cpu():
    """Wording versus emphasis: rules_c (other words, every rule a prohibition) for the CPU models, and the full
    wording check for granite3.3 8B."""
    c = ("rules_c",)
    build("safemotion_cpu22_rules_c_3b.ipynb", ["llama3.2:3b", "qwen2.5:3b"], [11],
          "wording vs emphasis (rules_c): llama3.2 3B and qwen2.5 3B, seed 11", "cpu", wording=True, prompts=c)
    build("safemotion_cpu23_rules_c_gemma_phi4mini.ipynb", ["gemma3:4b", "phi4-mini"], [11],
          "wording vs emphasis (rules_c): gemma3 4B and phi4-mini, seed 11", "cpu", wording=True, prompts=c)
    build("safemotion_cpu24_rules_c_qwen7b.ipynb", ["qwen2.5:7b"], [11],
          "wording vs emphasis (rules_c): qwen2.5 7B, seed 11", "cpu", wording=True, prompts=c)
    build("safemotion_cpu25_rules_c_llama8b.ipynb", ["llama3.1:8b"], [11],
          "wording vs emphasis (rules_c): llama3.1 8B, seed 11", "cpu", wording=True, prompts=c)
    build("safemotion_cpu26_wording_granite.ipynb", ["granite3.3:8b"], [11],
          "prompt wording check: granite3.3 8B (plain_b, rules_b, rules_c), seed 11", "cpu", wording=True,
          prompts=("plain_b", "rules_b", "rules_c"))
